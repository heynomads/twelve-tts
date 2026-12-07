# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Stitched long training rows, joined with room tone (docs/FINETUNE.md section 2.3). Used by `twelve finetune
train --recipe production` and by tools/build_long_rows.py."""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .text import starts_fresh

FADE_S, ZERO_RUN_S, FLOOR_DBFS = 0.015, 0.050, -66.0


def strip_zero_edges(x):
    nz = np.flatnonzero(x != 0)
    return x[nz[0]: nz[-1] + 1] if len(nz) else x[:0]


def room_tone(x, sr, seconds, rng):
    """`seconds` of the clip's own quietest 50 ms frames, looped; a -66 dBFS noise floor when the clip has none."""
    n = int(seconds * sr)
    h = max(1, int(0.05 * sr)); k = len(x) // h
    if k >= 4:
        fr = x[: k * h].reshape(k, h)
        rms = np.sqrt((fr ** 2).mean(1))
        quiet = fr[np.argsort(rms)[: max(2, k // 10)]]
        if np.sqrt((quiet ** 2).mean()) > 10 ** (-90 / 20):
            tone = np.concatenate([quiet[i % len(quiet)] for i in rng.permutation(max(len(quiet), n // h + 1))])
            return tone[:n].astype(np.float32)
    return (rng.standard_normal(n) * 10 ** (FLOOR_DBFS / 20)).astype(np.float32)


def crossfade_join(parts, sr):
    """Concatenate parts with FADE_S crossfades (equal-power), so no edge is a hard cut."""
    f = int(FADE_S * sr)
    out = parts[0].astype(np.float32)
    w = np.sin(np.linspace(0, np.pi / 2, f)).astype(np.float32) if f > 1 else None
    for p in parts[1:]:
        p = p.astype(np.float32)
        if w is None or len(out) < f or len(p) < f:
            out = np.concatenate([out, p]); continue
        mid = out[-f:] * w[::-1] + p[:f] * w
        out = np.concatenate([out[:-f], mid, p[f:]])
    return out


def longest_zero_run(x):
    z = np.concatenate([[0], (x == 0).astype(np.int8), [0]])
    d = np.diff(z); starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((ends - starts).max()) if len(starts) else 0


def segments(rows, durs, min_s, max_s):
    """Indices of consecutive rows forming 30-90 s segments that start on a fresh thought."""
    out, cur, t = [], [], 0.0
    for i, r in enumerate(rows):
        lang = r.get("language", "English")
        if not cur:
            if starts_fresh(r["text"], lang):
                cur, t = [i], durs[i]
            continue
        if t + durs[i] > max_s:              # would overflow: close here if long enough, else drop and restart
            if t >= min_s:
                out.append(cur)
            cur, t = ([i], durs[i]) if starts_fresh(r["text"], lang) else ([], 0.0)
            continue
        if t >= min_s and starts_fresh(r["text"], lang) and t + durs[i] > (min_s + max_s) / 2:
            out.append(cur); cur, t = [i], durs[i]
            continue
        cur.append(i); t += durs[i]
    if cur and t >= min_s:
        out.append(cur)
    return out


def build(rows, out_dir, min_s=30.0, max_s=90.0, seed=0):
    """Long rows from short rows in reading order (rows with the same "passage", default the audio's folder, form
    one passage). Returns (long_rows, longest exact-zero run in samples, sample rate)."""
    rng = np.random.default_rng(seed); random.seed(seed)
    passages = {}
    for r in rows:
        passages.setdefault(r.get("passage") or str(Path(r["audio"]).parent), []).append(r)
    os.makedirs(out_dir, exist_ok=True)
    long_rows, worst, sr = [], 0, None
    for pid, prs in passages.items():
        audio, psr = [], None
        for r in prs:
            x, s = sf.read(r["audio"], dtype="float32", always_2d=True)
            x = strip_zero_edges(x.mean(axis=1))
            if psr is None:
                psr = s
            elif s != psr:
                raise ValueError(f"mixed sample rates in passage {pid}: {s} vs {psr}")
            audio.append(x)
        sr = sr or psr
        durs = [len(x) / psr for x in audio]
        for seg in segments(prs, durs, min_s, max_s):
            parts = []
            for j, i in enumerate(seg):
                parts.append(audio[i])
                if j < len(seg) - 1:
                    parts.append(room_tone(audio[i], psr, rng.uniform(0.5, 1.0), rng))
            y = crossfade_join(parts, psr)
            run = longest_zero_run(y)
            worst = max(worst, run)
            assert run < ZERO_RUN_S * psr, f"zero run of {run / psr * 1000:.0f} ms in a long row of passage {pid}"
            rid = f"long_{len(long_rows) + 1:06d}"
            path = os.path.join(out_dir, rid + ".wav")
            sf.write(path, y, psr, subtype="PCM_16")
            first = prs[seg[0]]
            row = {"id": rid, "audio": path, "text": " ".join(prs[i]["text"].strip() for i in seg),
                   "language": first.get("language", "English")}
            if first.get("ref_audio"):
                row["ref_audio"] = first["ref_audio"]
            long_rows.append(row)
    return long_rows, worst, sr


def write_mixed(rows, long_rows, out, repeat=2):
    """Short rows (without the "passage" key) plus every long row `repeat` times, as the upstream preparer reads."""
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "passage"}, ensure_ascii=False) + "\n")
        for _ in range(repeat):
            for r in long_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
