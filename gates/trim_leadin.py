# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses faster-whisper (MIT) and a Whisper small.en model (MIT); see NOTICE.
"""Cut a spoken lead-in (e.g. "So." or a warm-up sentence) off every chunk of a rendered session WITHOUT
damaging the first real word.

For each chunk, in script order, find the lead-in's last word followed by the chunk's real first word in the
Whisper word timeline. Then cut INSIDE the pause after the lead-in: walk back from the first word's start to the
last quiet run of >= 80 ms (10-ms RMS below 6 % of the local peak), end the cut --margin before it (default
250 ms), never closer than 150 ms to the first word's start, and apply a 30-ms fade-in at every cut.

The lesson this encodes: never cut at an ASR word-start timestamp. Whisper word starts are +/-100-200 ms and land
after the first consonant; a cut there re-creates the broken onsets the lead-in was meant to prevent (measured:
first-word confidence 0.59 trimmed at the timestamp vs 0.98 untrimmed).

Caveat on that 0.98: it is mostly the recognizer crediting the spoken lead-in as context. Plain renders without a
lead-in scored 0.87 in the same run, and pause-cut trims scored 0.58-0.62 although most first words kept their
untrimmed samples. The onset metric cannot certify trimmed audio; only the ear can.

In production prefer the checker's two-sided alignment (serving/checker/word_check_service.py: cut between
leadin_end_s and first_word_start_s, and re-draw when the lead-in was not heard) or the engine's own token/frame
boundary.

Usage: python gates/trim_leadin.py --script chunks.txt --leadin "So." --out trimmed.wav session.wav
       chunks.txt: one chunk per line (WITHOUT the lead-in), in render order.
"""
import argparse, re
import numpy as np


def tok(w): return re.sub(r"[^a-z']", "", w.lower())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio"); ap.add_argument("--script", required=True); ap.add_argument("--leadin", default="So.")
    ap.add_argument("--margin", type=float, default=0.25, help="seconds kept before the end of the quiet run (v2 used 0.12)")
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="small.en")
    a = ap.parse_args()
    import soundfile as sf
    from faster_whisper import WhisperModel
    x, sr = sf.read(a.audio, dtype="float32", always_2d=True); x = x.mean(1)
    first = [next((tok(w) for w in l.split() if tok(w)), "") for l in open(a.script, encoding="utf-8") if l.strip()]
    lead = [tok(w) for w in a.leadin.split() if tok(w)]; lead_last = lead[-1]
    asr = WhisperModel(a.model, device="cpu", compute_type="int8")
    segs, _ = asr.transcribe(a.audio, beam_size=1, language="en", vad_filter=False, word_timestamps=True)
    W = [(tok(w.word), float(w.start), float(w.end)) for s in segs for w in (s.words or [])]
    cuts = []; k = 0; i = 0
    while i < len(W) - 1 and k < len(first):
        if W[i][0] == lead_last and W[i + 1][0] == first[k]:
            s0 = max(0, i - (len(lead) - 1))          # start of a multi-word lead-in
            cuts.append((max(0.0, W[s0][1] - 0.05), W[i + 1][1])); k += 1; i += 2
        else: i += 1

    def gap_end(lead_start, first_start):
        lo, hi = int(lead_start * sr), int(min(len(x), (first_start + 0.15) * sr)); seg = x[lo:hi]
        if len(seg) < sr // 10: return max(lead_start, first_start - 0.30)
        hop = sr // 100; n = len(seg) // hop
        rms = np.array([np.sqrt(np.mean(seg[j*hop:(j+1)*hop] ** 2)) for j in range(n)]); thr = max(1e-4, rms.max() * 0.06)
        quiet = rms < thr; j = min(n - 1, int((first_start - lead_start) * 100)); end = None
        while j > 0:                       # walk back from the first word's start to the last quiet run
            if quiet[j]:
                m = j
                while m > 0 and quiet[m]: m -= 1
                if j - m >= 8: end = lead_start + (j + 1) / 100.0; break     # >= 80 ms of quiet
                j = m
            j -= 1
        if end is None: return max(lead_start, first_start - 0.30)
        return max(lead_start, min(end - a.margin, first_start - 0.15))

    keep = []; pos = 0.0; log = []
    for k, (c0, c1) in enumerate(cuts):
        first_start = c1; c1 = gap_end(c0 + 0.05, c1)
        # acoustic onset of the first word: first 10-ms frame after the cut above 10 % of the local peak
        seg = x[int(c1 * sr):int((first_start + 0.6) * sr)]; hop = sr // 100
        rms = np.array([np.sqrt(np.mean(seg[j*hop:(j+1)*hop] ** 2)) for j in range(max(1, len(seg) // hop))]); thr = rms.max() * 0.10
        onset = next((j for j, v in enumerate(rms) if v > thr), 0) / 100.0
        log.append((k, first[k], round(first_start - c1, 3), round(onset, 3)))
        keep.append(x[int(pos * sr):int(c0 * sr)]); pos = c1
    print("chunk, first word, whisper_start - cut (s), acoustic onset after cut (s):")
    for row in log: print("  ", row)
    keep.append(x[int(pos * sr):])
    fade = int(0.03 * sr); ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)   # 30 ms fade-in at every cut
    for j in range(1, len(keep)):
        if len(keep[j]) > fade: keep[j][:fade] = keep[j][:fade] * ramp
    y = np.concatenate(keep)
    sf.write(a.out, y, sr, subtype="PCM_16")
    print(f"found {len(cuts)} lead-ins of {len(first)} chunks; {len(x)/sr:.1f} -> {len(y)/sr:.1f} s; wrote {a.out}")


if __name__ == "__main__":
    main()
