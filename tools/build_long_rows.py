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
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twelve.longrows import (FADE_S, FLOOR_DBFS, ZERO_RUN_S, build, crossfade_join, longest_zero_run,  # noqa: E402,F401
                             room_tone, segments, strip_zero_edges, write_mixed)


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
    rows = [json.loads(line) for line in open(a.rows, encoding="utf-8") if line.strip()]
    long_rows, worst, sr = build(rows, a.out_dir, a.min_s, a.max_s, a.seed)
    write_mixed(rows, long_rows, a.out, a.repeat)
    secs = [sf.info(r["audio"]).duration for r in long_rows]
    print(f"{len(rows)} short rows + {len(long_rows)} long rows x {a.repeat} -> {a.out}; long rows "
          f"{min(secs, default=0):.1f}-{max(secs, default=0):.1f} s; longest exact-zero run {worst / (sr or 1) * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
