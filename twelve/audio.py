# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Audio helpers: read a reference clip, join takes, set loudness, write wav / mp3 / flac. No torchaudio I/O
(torchaudio 2.9 routes files through torchcodec and FFmpeg libraries that many machines lack)."""
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def read(path):
    """Return ([channels, samples] float32, sample rate)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), int(sr)


def _quiet_len(t, sr, from_end, floor_db=40.0, frame_s=0.005):
    """Samples of near-silence (40 dB under the take's peak) at the start or end of a take."""
    x = np.abs(t).max(axis=0) if t.ndim == 2 else np.abs(t)
    if not x.size:
        return 0
    thr = x.max() * 10 ** (-floor_db / 20)
    loud = np.flatnonzero(x > thr)
    if not loud.size:
        return len(x)
    return int(len(x) - 1 - loud[-1]) if from_end else int(loud[0])


def _fade(t, sr, fade_in_s=0.010, fade_out_s=0.080, min_s=0.005):
    """Raised-cosine fades where a take meets silence (production: never a click at a join). A fade only covers the
    take's own quiet edge (at most fade_in_s / fade_out_s, at least min_s), so a take that ends right on a word keeps
    its last consonant."""
    t = np.array(t, dtype=np.float32, copy=True)
    n = t.shape[-1]
    for cap, rev in ((fade_in_s, False), (fade_out_s, True)):
        length = max(int(min_s * sr), min(int(cap * sr), _quiet_len(t, sr, from_end=rev)))
        length = min(length, n // 2)
        if length <= 1:
            continue
        w = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, length))).astype(np.float32)
        if rev:
            t[..., n - length:] *= w[::-1]
        else:
            t[..., :length] *= w
    return t


def join(takes, sr, gap_s=0.45, gaps=None):
    """Join takes ([channels, samples] each) with silences: `gaps[i]` seconds after take i (default `gap_s`; the
    planned pauses of the text). Every take is faded in and out over its own quiet edge (up to 10 ms / 80 ms), so a
    join never clicks and a last consonant is never cut.
    Every take is its own draw, so cut only at sentence or paragraph ends (twelve.text.plan_takes does)."""
    if not takes:
        return np.zeros((1, 0), dtype=np.float32)
    ch = max(t.shape[0] for t in takes)
    parts = []
    for i, t in enumerate(takes):
        if t.shape[0] < ch:
            t = np.repeat(t, ch, axis=0)
        parts.append(_fade(t, sr))
        g = gap_s if gaps is None else gaps[i]
        if i < len(takes) - 1 and g > 0:
            parts.append(np.zeros((ch, int(round(g * sr))), dtype=np.float32))
    return np.concatenate(parts, axis=1)


def speech_seconds(wav, sr, frame_s=0.02, floor_db=35.0, bridge_s=0.25):
    """Seconds of speech in a take: 20 ms frames within `floor_db` of the take's loud level, with gaps shorter than
    `bridge_s` counted as speech (pauses inside a phrase). Used to time pace on the sound, not on the clock."""
    x = np.asarray(wav, dtype=np.float32)
    x = x.mean(axis=0) if x.ndim == 2 else x
    h = max(1, int(frame_s * sr)); n = len(x) // h
    if n == 0:
        return 0.0
    e = 20 * np.log10(np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)
    on = e > (np.percentile(e, 95) - floor_db)
    idx = np.flatnonzero(on)
    if not len(idx):
        return 0.0
    gaps = np.diff(idx) - 1
    bridged = int(gaps[(gaps > 0) & (gaps * frame_s < bridge_s)].sum())
    return (len(idx) + bridged) * frame_s


def quiet_cut(wav, sr, max_s=29.5, search_s=4.0):
    """Shorten a reference clip to at most `max_s` seconds, cutting at the quietest 50 ms in the last `search_s`
    seconds (not mid-word). Production caps references at 29.5 s."""
    x = np.asarray(wav, dtype=np.float32)
    limit = int(max_s * sr)
    if x.shape[-1] <= limit:
        return x
    lo = max(0, limit - int(search_s * sr)); h = max(1, int(0.05 * sr))
    mono = x.mean(axis=0) if x.ndim == 2 else x
    seg = mono[lo:limit]; n = len(seg) // h
    if n < 2:
        return x[..., :limit]
    e = (seg[: n * h].reshape(n, h) ** 2).mean(1)
    cut = lo + int(np.argmin(e)) * h + h // 2
    return x[..., :cut]


def loudness(wav, sr, target_lufs=-16.0, peak=0.95):
    """Integrated loudness to `target_lufs` (pyloudnorm, if installed; otherwise RMS to -20 dBFS), then a peak
    ceiling. The model's float output can peak above 1.0, which clips in 16-bit files."""
    x = np.asarray(wav, dtype=np.float32)
    try:
        import pyloudnorm
        meter = pyloudnorm.Meter(sr)
        current = meter.integrated_loudness(x.T if x.ndim == 2 else x)
        if np.isfinite(current):
            x = x * (10 ** ((target_lufs - current) / 20))
    except ImportError:
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
        x = x * (10 ** (-20 / 20) / rms)
    top = float(np.max(np.abs(x))) if x.size else 0.0
    if top > peak:
        x = x * (peak / top)
    return x.astype(np.float32)


def write(path, wav, sr, mono=False):
    """Write by extension: .wav / .flac via soundfile, .mp3 via ffmpeg (must be on PATH)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if mono and x.shape[0] > 1:
        x = x.mean(axis=0, keepdims=True)
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if path.lower().endswith(".mp3"):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Writing .mp3 needs ffmpeg on PATH; write .wav instead.")
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, "out.wav")
            sf.write(tmp, x.T, sr, subtype="PCM_16")
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", tmp, "-b:a", "192k", path],
                           check=True)
    else:
        sf.write(path, x.T, sr, subtype="PCM_16" if path.lower().endswith(".wav") else None)
    return path
