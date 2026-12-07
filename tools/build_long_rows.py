# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Build the stitched long rows of the fine-tune recipe (docs/FINETUNE.md section 2.3) from the short rows.

The original builder was not recovered; this is a rebuild from its written specification:
  1. walk each passage in reading order; concatenate consecutive clips into 30-90 s segments; never cross a passage
     boundary, and start a segment only where the text starts a fresh thought (twelve.text.starts_fresh);
  2. the row transcript is the clips' transcripts joined with spaces, in order;
  3. join clips with ROOM TONE, never digital silence: each 0.5-1.0 s gap is filled with the clip's own quietest
     frames (or a noise floor at about -66 dBFS when the clip has none), with 15 ms crossfades; exact-zero runs at
     clip edges are stripped;
  4. assert the output holds no run of exactly-zero samples of 50 ms or more (zero gaps taught a model a silence
     loop: docs/FINETUNE.md section 6.1);
  5. write every long row `--repeat` times (2) next to the short rows.

Input rows (jsonl, upstream prepare_data.py format, in reading order): {"id", "audio", "text", "ref_audio",
"language", optional "passage"}. Rows with the same "passage" value (default: the audio file's parent folder) belong
to one passage.

  python tools/build_long_rows.py rows.jsonl --out-dir long/ --out rows_mixed.jsonl
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twelve.text import starts_fresh  # noqa: E402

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rows")
    ap.add_argument("--out-dir", required=True, help="folder for the long wavs")
    ap.add_argument("--out", required=True, help="mixed rows jsonl: short rows + long rows x --repeat")
    ap.add_argument("--min-s", type=float, default=30.0)
    ap.add_argument("--max-s", type=float, default=90.0)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed); random.seed(a.seed)
    rows = [json.loads(line) for line in open(a.rows, encoding="utf-8") if line.strip()]
    passages = {}
    for r in rows:
        passages.setdefault(r.get("passage") or str(Path(r["audio"]).parent), []).append(r)
    os.makedirs(a.out_dir, exist_ok=True)
    long_rows, worst = [], 0
    for pid, prs in passages.items():
        audio, sr = [], None
        for r in prs:
            x, s = sf.read(r["audio"], dtype="float32", always_2d=True)
            x = strip_zero_edges(x.mean(axis=1))
            if sr is None:
                sr = s
            elif s != sr:
                sys.exit(f"mixed sample rates in passage {pid}: {s} vs {sr}")
            audio.append(x)
        durs = [len(x) / sr for x in audio]
        for seg in segments(prs, durs, a.min_s, a.max_s):
            parts = []
            for j, i in enumerate(seg):
                parts.append(audio[i])
                if j < len(seg) - 1:
                    parts.append(room_tone(audio[i], sr, rng.uniform(0.5, 1.0), rng))
            y = crossfade_join(parts, sr)
            run = longest_zero_run(y)
            worst = max(worst, run)
            assert run < ZERO_RUN_S * sr, f"zero run of {run / sr * 1000:.0f} ms in a long row of passage {pid}"
            rid = f"long_{len(long_rows) + 1:06d}"
            path = os.path.join(a.out_dir, rid + ".wav")
            sf.write(path, y, sr, subtype="PCM_16")
            first = prs[seg[0]]
            long_rows.append({"id": rid, "audio": path, "text": " ".join(prs[i]["text"].strip() for i in seg),
                              "ref_audio": first.get("ref_audio"), "language": first.get("language", "English")})
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "passage"}, ensure_ascii=False) + "\n")
        for _ in range(a.repeat):
            for r in long_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    secs = [sf.info(r["audio"]).duration for r in long_rows]
    print(f"{len(rows)} short rows + {len(long_rows)} long rows x {a.repeat} -> {a.out}; long rows "
          f"{min(secs, default=0):.1f}-{max(secs, default=0):.1f} s; longest exact-zero run {worst / (sr or 1) * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
