# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Likeness uses SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0); see NOTICE.
"""Screens for an invented voice before anyone uses it (docs/VOICE_CREATION.md sections 2-3).

music_bleed(): tonal energy where there should be room tone. Rule (docs/VOICE_CREATION.md section 2): in the
    pauses of a take, spectral flatness < 0.05 AND 80-2000 Hz energy > -55 dB. On 330 invented voices the original
    screen flagged 17 %. RE-IMPLEMENTATION: the original script was lost; frame size and pause selector were never
    recorded. Version 2 (27 Nov 2026):
    - flatness is measured over 80-4000 Hz only. Over the full 0-24 kHz band it is near zero for EVERY frame of this
      model's output, because the codec leaves 16-24 kHz almost empty (49-61 dB down); version 1 made that mistake
      and flagged 56 % of 106 invented voices;
    - only pause interiors count: frames 30 dB below the loud frames and at least 120 ms from any louder frame, so
      the tonal fade at the end of a word is not mistaken for music.
    Not validated on labelled bleed takes (the earlier labelled set is no longer available); a "clean" result
    means only that this rule found nothing.
likeness(): ECAPA cosine to the nearest clip in a pool of public speakers you may process.
    >= 0.70 same-speaker class: never ship; 0.55-0.70: blind human review; < 0.55: clear.
No screen proves a voice belongs to no one. They catch what they can measure.
"""
from pathlib import Path

import numpy as np

FRAME_S, HOP_S = 0.040, 0.020
ACTIVE_BELOW_LOUD_DB = 30.0            # a frame is speech-active if within 30 dB of the take's loud frames
PAUSE_GUARD_S = 0.12                   # a pause interior is at least this far from any active frame
DIGITAL_SILENCE_DB = -90.0             # exact zeros are not room tone; skip them
FLAT_BAND_HZ = (80, 4000)
FLATNESS_MAX, BAND_DB_MIN = 0.05, -55.0
FLAG_SHARE, FLAG_MIN_S = 0.30, 0.4     # flag if >= 30 % of pause-interior frames (and >= 0.4 s) are tonal
PUBLIC_POOL = "likeness_pool/ecapa_public.npz"
VERSION = 2


def _mono(wav):
    x = np.asarray(wav, dtype=np.float64)
    return x.mean(axis=0) if x.ndim == 2 else x


def music_bleed(wav, sr):
    x = _mono(wav)
    n, hop = int(FRAME_S * sr), int(HOP_S * sr)
    empty = {"flagged": False, "pause_s": 0.0, "tonal_s": 0.0, "tonal_share": 0.0, "version": VERSION,
             "validated": False}
    if len(x) < n:
        return empty
    idx = np.arange(0, len(x) - n + 1, hop)
    win = np.hanning(n)
    frames = np.stack([x[i:i + n] for i in idx]) * win
    rms_db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-20)
    loud = np.percentile(rms_db, 95)
    active = rms_db >= loud - ACTIVE_BELOW_LOUD_DB
    g = int(round(PAUSE_GUARD_S / HOP_S))
    near = np.convolve(active.astype(int), np.ones(2 * g + 1, dtype=int), mode="same") > 0
    pause = ~near & (rms_db > DIGITAL_SILENCE_DB)
    if not pause.any():
        return empty
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-20
    freqs = np.fft.rfftfreq(n, 1 / sr)
    fb = (freqs >= FLAT_BAND_HZ[0]) & (freqs <= FLAT_BAND_HZ[1])
    flatness = np.exp(np.mean(np.log(spec[:, fb]), axis=1)) / np.mean(spec[:, fb], axis=1)
    band = (freqs >= 80) & (freqs <= 2000)
    band_db = 10 * np.log10(spec[:, band].sum(axis=1) / (np.sum(win) ** 2 / 4) + 1e-20)   # ~0 dB = full-scale sine
    tonal = pause & (flatness < FLATNESS_MAX) & (band_db > BAND_DB_MIN)
    pause_s, tonal_s = pause.sum() * HOP_S, tonal.sum() * HOP_S
    share = float(tonal.sum() / pause.sum())
    return {"flagged": bool(share >= FLAG_SHARE and tonal_s >= FLAG_MIN_S), "pause_s": round(float(pause_s), 2),
            "tonal_s": round(float(tonal_s), 2), "tonal_share": round(share, 3), "version": VERSION,
            "validated": False}


_PANNS = None
MUSIC_FLAG = 0.25                      # AudioSet "Music" probability in any 2-s window


_PANNS_FILES = [   # what panns-inference 0.1.1 fetches with `wget` (missing on macOS and slim images): fetched here instead
    ("class_labels_indices.csv", "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
     10_000),
    ("Cnn14_mAP=0.431.pth", "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1", 300_000_000)]


def _ensure_panns_files():
    """Download the music detector's label list and weights to ~/panns_data (where panns-inference looks) with
    urllib, atomically, checking the size, so the package never needs `wget`."""
    import os
    import shutil
    import urllib.request
    from pathlib import Path
    d = Path.home() / "panns_data"
    d.mkdir(parents=True, exist_ok=True)
    for name, url, min_bytes in _PANNS_FILES:
        f = d / name
        if f.exists() and f.stat().st_size >= min_bytes:
            continue
        tmp = f.with_suffix(f.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "twelve-tts"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
                shutil.copyfileobj(r, out, 1 << 20)
            if tmp.stat().st_size < min_bytes:
                raise OSError(f"download too small ({tmp.stat().st_size} bytes)")
            os.replace(tmp, f)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"could not download the music detector's {name} from {url}: {e}") from e


def music_score(wav, sr, device="cuda"):
    """AudioSet "Music" probability over 2-s windows (PANNs CNN14, Kong et al. 2020; `pip install panns-inference`,
    weights downloaded on first use). A trained detector, unlike music_bleed(), so it also hears a music bed under
    speech. Speech without music typically scores near 0.0-0.1."""
    global _PANNS
    from math import gcd
    from scipy.signal import resample_poly
    if _PANNS is None:
        _ensure_panns_files()
        from panns_inference import AudioTagging, labels
        _PANNS = (AudioTagging(checkpoint_path=None, device=device), labels.index("Music"))
    at, k = _PANNS
    x = _mono(wav)
    g = gcd(int(sr), 32000)
    x = resample_poly(x, 32000 // g, int(sr) // g).astype(np.float32)
    w, h = 64000, 32000
    starts = list(range(0, max(1, len(x) - w + 1), h)) or [0]
    batch = np.stack([np.pad(x[i:i + w], (0, max(0, w - len(x[i:i + w])))) for i in starts])
    probs, _ = at.inference(batch)
    m = probs[:, k]
    return {"music_max": round(float(m.max()), 3), "music_mean": round(float(m.mean()), 3),
            "flagged": bool(m.max() >= MUSIC_FLAG), "detector": "PANNs CNN14 AudioSet 'Music'", "threshold": MUSIC_FLAG}


class Likeness:
    """ECAPA embeddings; pool embeddings are cached next to the pool as .twelve_ecapa.npz."""

    def __init__(self, device="cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        import os
        savedir = os.path.join(os.path.expanduser(os.environ.get("TWELVE_HOME", "~/.twelve")), "ecapa")
        self.enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=savedir,
                                                  run_opts={"device": device})

    def embed(self, wav, sr, max_s=60.0):
        import torch
        from scipy.signal import resample_poly
        from math import gcd
        x = _mono(wav)[: int(max_s * sr)].astype(np.float32)
        if sr != 16000:
            g = gcd(int(sr), 16000)
            x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
        e = self.enc.encode_batch(torch.from_numpy(x)[None]).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    def pool(self, pool_dir):
        from . import audio
        pool_dir = Path(pool_dir)
        cache = pool_dir / ".twelve_ecapa.npz"
        files = sorted(str(p) for p in pool_dir.rglob("*") if p.suffix.lower() in (".wav", ".flac"))
        if cache.exists():
            d = np.load(cache, allow_pickle=False)
            if list(d["files"]) == files:
                return files, d["emb"]
        emb = np.stack([self.embed(*audio.read(f)) for f in files]) if files else np.zeros((0, 192))
        np.savez(cache, files=np.array(files), emb=emb)
        return files, emb

    def nearest_public(self, wav, sr):
        """Nearest of the public reference speakers whose ECAPA embeddings ship with the voice library
        (likeness_pool/ecapa_public.npz in the library dataset: LibriTTS-R and Multilingual LibriSpeech speakers,
        both CC BY 4.0; embeddings only, no audio)."""
        from huggingface_hub import hf_hub_download
        from .voices import LIBRARY_REPO
        if not hasattr(self, "_public"):
            import os
            path = os.environ.get("TWELVE_PUBLIC_POOL") or hf_hub_download(LIBRARY_REPO, PUBLIC_POOL,
                                                                            repo_type="dataset")
            d = np.load(path, allow_pickle=False)
            self._public = (list(d["names"]), d["emb"].astype(np.float32))
        names, emb = self._public
        sims = emb @ self.embed(wav, sr)
        i = int(np.argmax(sims))
        top = float(sims[i])
        band = "same-speaker class: do not ship" if top >= 0.70 else ("review by blind listening" if top >= 0.55
                                                                     else "clear")
        return {"nearest": names[i], "cosine": round(top, 3), "band": band, "pool_size": len(names)}

    def nearest(self, wav, sr, pool_dir):
        files, emb = self.pool(pool_dir)
        if not files:
            raise ValueError(f"No .wav/.flac clips in {pool_dir}")
        sims = emb @ self.embed(wav, sr)
        i = int(np.argmax(sims))
        top = float(sims[i])
        band = "same-speaker class: do not ship" if top >= 0.70 else ("review by blind listening" if top >= 0.55
                                                                     else "clear")
        return {"nearest": Path(files[i]).name, "cosine": round(top, 3), "band": band, "pool_size": len(files)}
