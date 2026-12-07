# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""CPU tests for the voice-library selection (tools/build_voice_library.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_voice_library as B  # noqa: E402


def _row(i, f0, lock=0.9, like=0.3):
    e = np.zeros(8); e[i % 8] = 1.0
    if i >= 8:                                        # keep embeddings distinct: no accidental duplicates
        e = np.ones(8) / np.sqrt(8) * (1 if i % 2 else -1); e[i % 8] += 0.01; e /= np.linalg.norm(e)
    return {"id": f"c{i:04d}", "f0_hz": f0, "lock_in": lock, "likeness": {"cosine": like}, "emb": list(e)}


def test_spread_takes_one_voice_per_contiguous_pitch_band():
    rows = [_row(i, f0) for i, f0 in enumerate([80, 82, 84, 86, 150, 152, 154, 156])]
    got = B._spread(rows, 2, [])
    assert [r["f0_hz"] for r in got][0] < 90 and [r["f0_hz"] for r in got][1] >= 150


def test_spread_prefers_lock_in_and_avoids_last_resort_likeness():
    rows = [_row(0, 100, lock=0.95, like=0.58), _row(1, 101, lock=0.85, like=0.30)]
    assert B._spread(rows, 1, [])[0]["id"] == "c0001"


def test_spread_skips_duplicates():
    a, b = _row(0, 100), _row(1, 101)
    b["emb"] = a["emb"]
    assert len(B._spread([a, b], 2, [])) == 1


def test_pace_counts_words_over_the_spoken_stretch():
    sr = 48000
    x = np.zeros(sr * 6, np.float32)
    x[sr:sr * 5] = 0.1 * np.random.default_rng(0).standard_normal(sr * 4)      # 4 s of sound inside 6 s
    assert abs(B.pace_wps(x[None], sr, 10) - 2.5) < 0.05


def test_pitch_words():
    assert [B.pitch_word(f) for f in (85, 110, 150, 180, 210)] == ["deep", "low", "middle", "higher", "high"]
