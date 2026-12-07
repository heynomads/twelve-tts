# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses faster-whisper (MIT), Whisper models (MIT) and SpeechBrain ECAPA-TDNN (Apache-2.0); see NOTICE.
"""Per-segment screen of rendered sessions/takes: garbage, speaker drift, weak onsets, a clean listening window.

Segments = speech runs between pauses (>= 1.2 s of audio more than 40 dB below the file's loud level), kept
if >= 0.8 s. Per segment: duration, spectral flatness over 0-4 kHz (broadband roar/noise reads high), Whisper
words + mean word probability + first-word probability, ECAPA embedding (segments >= 1.5 s).
Per file:
  garbage segments   flatness > 0.30, OR < 0.5 words/s over > 5 s
  speaker drift      cosine of each segment to the file's median embedding; drift share = segments < 0.55;
                     min consecutive-segment cosine
  weak onsets        segments whose first word has Whisper probability < 0.5
  clean window       best 60-s window after 0:30 with >= 65 % speech, no garbage, no silence > 15 s
  recall             (with --text) word-sequence match of the script against the joined segment transcripts
  identity           (with --refs) ECAPA cosine of the first 2 minutes against every reference clip
File names of the form <voice>__<LANG>__<MM>.<ext> (LANG in ENG/GER/ES) set voice, language and minutes
for gates/screen_verdict.py; otherwise --lang applies and the voice is the file stem.

Usage:
  python gates/session_screen.py --out screen.json [--text script.txt] [--refs refs_dir] [--lang en] take1.wav ...
Requires ffmpeg on PATH. Default device cuda (an A10G screens a 20-min session in about a minute).
"""
import argparse, difflib, glob, json, os, re, subprocess, tempfile
import numpy as np

WLANG = {"ENG": "en", "GER": "de", "ES": "es"}


def load16k(path):
    out = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out], check=True)
    import soundfile as sf
    x, _ = sf.read(out, dtype="float32", always_2d=True); os.remove(out); return x.mean(1)


def flatness(x):
    n = 512; hop = 256; nfr = max(1, (len(x) - n) // hop); win = np.hanning(n); vals = []
    for i in range(nfr):
        p = np.abs(np.fft.rfft(x[i * hop:i * hop + n] * win)) ** 2 + 1e-12; p = p[:129]   # 0-4 kHz
        vals.append(float(np.exp(np.mean(np.log(p))) / np.mean(p)))
    return float(np.mean(vals))


def segments(x, sr=16000, hop=320):
    nf = len(x) // hop
    fr = x[:nf * hop].reshape(nf, hop); db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9); loud = np.percentile(db, 90)
    quiet = db < loud - 40
    segs, start, qrun = [], None, 0
    for i in range(nf):
        if quiet[i]:
            qrun += 1
            if start is not None and qrun >= 60: segs.append((start, i - qrun + 1)); start = None   # 60 x 20 ms = 1.2 s
        else:
            if start is None: start = i
            qrun = 0
    if start is not None: segs.append((start, nf))
    return [(a * hop, b * hop) for a, b in segs if (b - a) * hop / sr >= 0.8]


def clean_window(rows, total):
    best = None
    for w0 in np.arange(30, max(31, total - 60), 5.0):
        w1 = w0 + 60; sp = 0.0; bad = False
        for r in rows:
            s0, s1 = r["t0"], r["t0"] + r["dur"]; ov = max(0.0, min(s1, w1) - max(s0, w0))
            if ov > 0 and r["garbage"]: bad = True
            sp += ov
        if bad: continue
        gaps = []; last = w0
        for r in sorted(rows, key=lambda r: r["t0"]):
            if r["t0"] > w1: break
            if r["t0"] + r["dur"] < w0: continue
            gaps.append(max(0.0, r["t0"] - last)); last = max(last, r["t0"] + r["dur"])
        gaps.append(max(0.0, w1 - last))
        if max(gaps) > 15: continue
        frac = sp / 60
        if frac >= 0.65 and (best is None or frac > best[1]): best = (float(w0), round(frac, 2))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--text", help="script text for recall"); ap.add_argument("--refs", help="dir of reference clips for identity")
    ap.add_argument("--lang", default="en", help="Whisper language when the file name does not carry one")
    ap.add_argument("--asr", default="small"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from faster_whisper import WhisperModel
    clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=os.path.expanduser("~/.cache/ecapa"),
                                         run_opts={"device": a.device})
    asr = WhisperModel(a.asr, device=a.device, compute_type="float16" if a.device == "cuda" else "int8")

    def emb(x):
        with torch.no_grad(): e = clf.encode_batch(torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(a.device)).squeeze()
        return (e / e.norm()).cpu().numpy()

    norm = lambda s: re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()
    ref_words = norm(open(a.text, encoding="utf-8").read()) if a.text else None
    ref_embs = {}
    if a.refs:
        for p in sorted(glob.glob(os.path.join(a.refs, "*"))):
            if p.lower().endswith((".wav", ".mp3", ".flac")): ref_embs[os.path.basename(p)] = emb(load16k(p))
    out = {}
    for path in a.audio:
        stem = os.path.splitext(os.path.basename(path))[0]
        m = re.match(r"^(.+?)__(ENG|GER|ES)__(\d+)$", stem)
        voice, lang, minutes = (m.group(1), m.group(2), int(m.group(3))) if m else (stem, a.lang, None)
        wl = WLANG.get(lang, lang)
        try:
            x = load16k(path); sr = 16000
            rows, embs = [], []
            for s0, s1 in segments(x):
                s = x[s0:s1]; dur = (s1 - s0) / sr
                res, _ = asr.transcribe(np.ascontiguousarray(s), beam_size=1, language=wl, vad_filter=False, word_timestamps=True)
                ws = [w for seg in res for w in (seg.words or [])]; probs = [float(w.probability or 0) for w in ws]
                fl = flatness(s); garbage = (fl > 0.30) or (dur > 5 and len(ws) / dur < 0.5)
                rows.append({"t0": round(s0 / sr, 2), "dur": round(dur, 2), "words": len(ws), "wps": round(len(ws) / dur, 2),
                             "prob": round(float(np.mean(probs)), 3) if probs else 0.0, "first_prob": round(probs[0], 3) if probs else 0.0,
                             "flat": round(fl, 3), "garbage": bool(garbage), "text": " ".join(w.word.strip() for w in ws)})
                embs.append(emb(s) if dur >= 1.5 else None)
            valid = [e for e in embs if e is not None]
            if valid:
                med = np.median(np.stack(valid), 0); med /= np.linalg.norm(med)
                cos_med = [float(np.dot(e, med)) if e is not None else None for e in embs]
                consec = [float(np.dot(valid[i], valid[i + 1])) for i in range(len(valid) - 1)]
            else: cos_med, consec = [None] * len(embs), []
            for r, c in zip(rows, cos_med): r["cos_med"] = None if c is None else round(c, 3)
            weak = sum(1 for r in rows if r["words"] and r["first_prob"] < 0.5)
            o = {"voice": voice, "lang": lang, "min": minutes, "dur_s": round(len(x) / sr, 1), "segments": len(rows),
                 "garbage_segments": sum(r["garbage"] for r in rows), "garbage_s": round(sum(r["dur"] for r in rows if r["garbage"]), 1),
                 "drift_share": round(sum(1 for c in cos_med if c is not None and c < 0.55) / max(1, len(valid)), 3),
                 "min_consec_cos": round(min(consec), 3) if consec else None,
                 "mean_cos_med": round(float(np.mean([c for c in cos_med if c is not None])), 3) if valid else None,
                 "weak_onsets": weak, "mean_first_prob": round(float(np.mean([r["first_prob"] for r in rows if r["words"]])), 3) if any(r["words"] for r in rows) else 0,
                 "clean_window": clean_window(rows, len(x) / sr)}
            if ref_words is not None:   # segment transcripts joined (a full-file pass can OOM on 20-min sessions)
                hyp = norm(" ".join(r["text"] for r in rows))
                matched = sum(bl.size for bl in difflib.SequenceMatcher(a=ref_words, b=hyp, autojunk=False).get_matching_blocks())
                o["asr_recall"] = round(matched / max(1, len(ref_words)), 3)
            if ref_embs:
                ce = emb(x[:sr * 120])   # identity on the first 2 min (a whole 20-min clip can OOM the encoder)
                o["identity"] = {k: round(float(np.dot(ce, v)), 3) for k, v in ref_embs.items()}
            o["rows"] = rows; out[stem] = o
            print(f"{stem:40} segs {o['segments']:3d} garbage {o['garbage_segments']:2d} ({o['garbage_s']:5.1f}s) "
                  f"drift {o['drift_share']:.2f} minCons {o['min_consec_cos']} weak {weak:3d} window {o['clean_window']}"
                  + (f" recall {o['asr_recall']}" if "asr_recall" in o else "") + (f" id {o['identity']}" if "identity" in o else ""), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); out[stem] = {"error": str(e)[:200]}
    json.dump(out, open(a.out, "w"), indent=1); print("wrote", a.out)


if __name__ == "__main__":
    main()
