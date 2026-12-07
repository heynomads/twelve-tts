# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses faster-whisper (MIT) and a Whisper small.en model (MIT); see NOTICE.
"""Onset gate (metric v3): how cleanly does each sentence/chunk START?

Whole-file Whisper ASR with word timestamps; the expected word sequence (all chunks concatenated) is aligned
to the hypothesis with difflib. Per chunk we report whether its first word / first two words were recognised
and, the actual metric, Whisper's per-word CONFIDENCE of the chunk's first word. A first word below 0.5 is a
"weak onset".

Why confidence and not a miss count: the first-word miss count varied by +/-2 between identical renders and
could not see audibly broken first words that ASR still transcribed. First-word confidence tracked the ear
(a human confirmed the flagged sentences were audibly bad), but it is a LOWER BOUND: it caught about half of
the onsets a listener called broken. Compare arms within one run; between runs the default-settings band was
0.50-0.88 mean confidence, 2-13 weak onsets of 28.

Do NOT score trimmed audio with it: confidence is boundary-sensitive (a word right after a hard cut scores
lower even when its samples are untouched) and context-sensitive (a spoken lead-in before the word raises it).

Usage:
  python gates/onset_check.py --script chunks.txt --out onsets.json armA.wav [armB.wav ...]
  chunks.txt: one chunk (sentence or paragraph, in render order) per line.
"""
import argparse, json, re
import numpy as np


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def load16k(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    if sr % 16000 == 0:
        f = sr // 16000; x = x[: len(x) // f * f].reshape(-1, f).mean(1)
    elif sr != 16000:
        t = np.arange(0, len(x), sr / 16000.0); x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def onsets(asr, chunks, audio16k):
    from difflib import SequenceMatcher
    ref, starts = [], []
    for c in chunks:
        starts.append(len(ref)); ref += words(c)
    segs, _ = asr.transcribe(audio16k, beam_size=1, language="en", vad_filter=False, word_timestamps=True)
    hyp, hyp_prob, hyp_start = [], [], []
    for s in segs:
        for w in (s.words or []):
            for t in words(w.word):
                hyp.append(t); hyp_prob.append(float(getattr(w, "probability", 1.0) or 0.0)); hyp_start.append(float(w.start))
    sm = SequenceMatcher(None, ref, hyp, autojunk=False); matched = {}
    for a, b2, n in sm.get_matching_blocks():
        for i in range(n): matched[a + i] = b2 + i
    rows = []; miss1 = 0; miss2 = 0; fp = []
    for k, st in enumerate(starts):
        ok1 = st in matched; ok2 = ok1 and (st + 1) in matched
        miss1 += (not ok1); miss2 += (not ok2)
        prob = hyp_prob[matched[st]] if ok1 else 0.0; fp.append(prob)
        t0 = hyp_start[matched[st]] if ok1 else (hyp_start[matched[st + 1]] - 0.6 if (st + 1) in matched else None)
        rows.append({"chunk": k, "first": ref[st] if st < len(ref) else "", "first_ok": ok1, "first2_ok": ok2,
                     "first_prob": round(prob, 3), "start_s": None if t0 is None else round(t0, 2)})
    first_idx = set(starts)
    nonfirst = [hyp_prob[matched[i]] for i in matched if i not in first_idx]
    return {"hyp_words": len(hyp), "recall_aligned": round(len(matched) / max(1, len(ref)), 3),
            "first_word_missed": miss1, "first_two_missed": miss2,
            "first_word_prob_mean": round(sum(fp) / max(1, len(fp)), 3),
            "first_word_prob_lt05": sum(1 for x in fp if x < 0.5),
            "other_word_prob_mean": round(sum(nonfirst) / max(1, len(nonfirst)), 3),
            "missed_chunks": [r["chunk"] for r in rows if not r["first_ok"]],
            "low_prob_chunks": [(r["chunk"], r["first"], r["first_prob"]) for r in rows if r["first_prob"] < 0.5],
            "first_probs": [r["first_prob"] for r in rows], "starts_s": [r["start_s"] for r in rows]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--script", required=True, help="text file, one chunk per line, in render order")
    ap.add_argument("--out", default="onsets.json")
    ap.add_argument("--model", default="small.en", help="faster-whisper model name or path")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--compute-type", default="int8")
    a = ap.parse_args()
    from faster_whisper import WhisperModel
    asr = WhisperModel(a.model, device=a.device, compute_type=a.compute_type)
    chunks = [l.strip() for l in open(a.script, encoding="utf-8") if l.strip()]
    res = {}
    for path in a.audio:
        res[path] = onsets(asr, chunks, load16k(path))
        v = res[path]
        print(f"{path}: recall {v['recall_aligned']:.3f}  first-word conf {v['first_word_prob_mean']:.3f}  "
              f"weak {v['first_word_prob_lt05']}/{len(chunks)}  other words {v['other_word_prob_mean']:.3f}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1); print("wrote", a.out)


if __name__ == "__main__":
    main()
