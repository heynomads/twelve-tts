# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Mechanical melody ear: pitch movement per clip, and over time inside a clip.

Per clip (or per --window seconds when given):
  travel_st_per_10s  sum of |frame-to-frame pitch change| in semitones per 10 s of voiced speech
                     (YIN, fmin 50 / fmax 200 Hz, hop 10 ms, 9-frame median smoothing, steps >= 4 st dropped)
  f0_std_st          pitch standard deviation in semitones over voiced frames
  voiced_frac, median_f0_hz, (windowed) rms_db
Voiced = RMS above the 40th percentile. fmax 200 Hz suits low voices; raise it for higher voices.

What it is good for: it separated clips a listener called "fast and monotone" (lowest F0 std) from preferred
ones, and windowed travel shows late-take flattening. What it is NOT: a measure of "soul". Pitch statistics
called renders golden-level that a listener still heard as monotone. Use it as a regression alarm, not a judge.

Usage: python gates/melody.py [--window 30] --out melody.json clip1.wav [clip2.mp3 ...]   (needs ffmpeg, librosa)
"""
import argparse, json, os, subprocess, tempfile
import numpy as np


def load16k(path):
    out = tempfile.mktemp(suffix=".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", out], check=True)
    import soundfile as sf
    y, _ = sf.read(out, dtype="float32"); os.remove(out); return y


def stats(y, sr=16000, hop=160):
    import librosa
    from scipy.ndimage import median_filter
    f0 = librosa.yin(y, fmin=50, fmax=200, sr=sr, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0][:len(f0)]; f0 = f0[:len(rms)]
    voiced = rms > max(np.percentile(rms, 40), 1e-4)
    if voiced.sum() < 20: return None
    st = median_filter(12 * np.log2(np.maximum(f0, 1.0) / 100.0), size=9)
    d = np.abs(np.diff(st)); ok = voiced[1:] & voiced[:-1]; d = d[ok]; d = d[d < 4.0]; vsec = ok.sum() * hop / sr
    return {"travel_st_per_10s": round(float(d.sum() / vsec * 10), 1) if vsec > 0.5 else None,
            "f0_std_st": round(float(np.std(st[voiced])), 2), "voiced_frac": round(float(voiced.mean()), 2),
            "median_f0_hz": round(float(np.median(f0[voiced])), 1),
            "rms_db": round(float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+"); ap.add_argument("--window", type=float, default=0.0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for p in a.clips:
        y = load16k(p); sr = 16000
        if a.window > 0:
            n = int(a.window * sr); rows = []
            for i in range(0, max(1, len(y) - n // 2), n):
                seg = y[i:i + n]
                if len(seg) < sr * 5: continue
                s = stats(seg)
                if s: rows.append({"t0": round(i / sr, 1), **s})
            out[p] = rows
        else:
            out[p] = stats(y)
        print(p, json.dumps(out[p])[:200], flush=True)
    json.dump(out, open(a.out, "w"), indent=1); print("wrote", a.out)


if __name__ == "__main__":
    main()
