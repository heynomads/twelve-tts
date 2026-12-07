# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses faster-whisper (MIT), Whisper models (MIT) and SpeechBrain ECAPA-TDNN (Apache-2.0); see NOTICE.
"""Session scorer: identity, recall, onsets and duration for whole rendered sessions.

Per session:
  identity     ECAPA cosine vs the voice's own reference clip, averaged over three one-minute windows centred
               at 15 %, 50 % and 85 % of the file (catches late-session drift that a first-minute check misses)
  recall       bag-of-words recall of the script in the transcript (language-aware Whisper)
  onsets       first-word Whisper confidence for every SENTENCE of the script (onset metric v3, see onset_check.py);
               weak = < 0.5
  duration     rendered seconds vs --target-min (when given)
Script markup understood: lines starting with "## " are headings, a line "[LONG_PAUSE 60s]" is a rest,
"[PAUSE 2]" inline markers are removed.

Identity numbers are SCORER-RELATIVE: speech-gated windows, whole-clip and per-window embeddings give different
absolute values for the same audio (e.g. 0.95 in one scorer, 0.75 speech-gated in another). Compare arms scored
by the same scorer, and gate on a threshold calibrated with that scorer.

Usage:
  python gates/session_score.py --ref voice_reference.wav --script script.txt [--lang en] [--target-min 10] \\
         --out scores.json session1.wav [session2.wav ...]
"""
import argparse, json, os, re, subprocess, tempfile
from collections import Counter
from difflib import SequenceMatcher
import numpy as np

LONG = re.compile(r"^\s*\[LONG_PAUSE\s*(\d+)\s*s?\]\s*$", re.I); PZ = re.compile(r"\[\s*PAUSE\s+[\d.]+\s*s?\]", re.I)


def words(s): return re.findall(r"[^\W_]+", s.lower())


def script_text(text):
    return "\n".join(PZ.sub("", l) for l in text.split("\n") if not (l.startswith("## ") or LONG.match(l)))


def script_sentences(text):
    """sentences in reading order (markers/headings removed)"""
    out = []
    for line in text.split("\n"):
        if line.startswith("## ") or LONG.match(line) or not line.strip(): continue
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", PZ.sub("", line)) if s.strip()]
    return out


def load16k(path):
    out = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out], check=True)
    import soundfile as sf
    x, _ = sf.read(out, dtype="float32", always_2d=True); os.remove(out); return x.mean(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+"); ap.add_argument("--ref", required=True); ap.add_argument("--script", required=True)
    ap.add_argument("--lang", default="en"); ap.add_argument("--target-min", type=float)
    ap.add_argument("--asr", default="small"); ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from faster_whisper import WhisperModel
    clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=os.path.expanduser("~/.cache/ecapa"),
                                         run_opts={"device": a.device})
    asr = WhisperModel(a.asr, device=a.device, compute_type="float16" if a.device == "cuda" else "int8")

    def emb(x):
        w = torch.from_numpy(x).unsqueeze(0)
        with torch.no_grad(): e = clf.encode_batch(w[:, :16000 * 60].to(a.device)).squeeze()
        return e / e.norm()

    ref_e = emb(load16k(a.ref))
    raw = open(a.script, encoding="utf-8").read(); ref = words(script_text(raw)); sents = script_sentences(raw)
    results = {}
    for path in a.audio:
        key = os.path.basename(path)
        try:
            x = load16k(path); sr = 16000; dur = len(x) / sr; n = len(x)
            wins = [x[max(0, int(n * f) - sr * 30): int(n * f) + sr * 30] for f in (0.15, 0.5, 0.85)]
            ecs = [float(torch.dot(emb(w), ref_e).item()) for w in wins if len(w) > sr * 5]
            ident = round(sum(ecs) / len(ecs), 3) if ecs else None
            segs, _ = asr.transcribe(np.ascontiguousarray(x), beam_size=1, language=a.lang, vad_filter=False, word_timestamps=True)
            hyp, hp = [], []
            for s in segs:
                for w in (s.words or []):
                    for t in words(w.word): hyp.append(t); hp.append(float(getattr(w, "probability", 1.0) or 0.0))
            cg = Counter(hyp); recall = round(sum(min(cg[w], c) for w, c in Counter(ref).items()) / max(1, len(ref)), 3)
            sm = SequenceMatcher(None, ref, hyp, autojunk=False); matched = {}
            for a0, b0, k in sm.get_matching_blocks():
                for i in range(k): matched[a0 + i] = b0 + i
            starts, pos = [], 0
            for s in sents: starts.append(pos); pos += len(words(s))
            fp = [hp[matched[st]] if st in matched else 0.0 for st in starts]
            r = {"dur_s": round(dur, 1), "identity": ident, "recall": recall, "sentences": len(sents),
                 "first_word_conf": round(sum(fp) / max(1, len(fp)), 3), "weak_onsets": sum(1 for v in fp if v < 0.5)}
            if a.target_min: r["dur_ratio"] = round(dur / (a.target_min * 60), 2)
            results[key] = r
            print(f"{key:40} dur {dur/60:5.1f}m id {ident} recall {recall} onset {r['first_word_conf']:.2f} weak {r['weak_onsets']}/{len(sents)}"
                  + (f" ratio {r['dur_ratio']}" if "dur_ratio" in r else ""), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); results[key] = {"error": str(e)[:200]}
    json.dump(results, open(a.out, "w"), indent=1); print("wrote", a.out)


if __name__ == "__main__":
    main()
