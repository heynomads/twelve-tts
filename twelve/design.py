# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runs MOSS-VoiceGenerator (OpenMOSS, Apache-2.0) through its own Hugging Face remote code; see NOTICE.
"""Design a voice from a typed description, then check it like the library voices (docs/VOICE_CREATION.md 1.3).

    twelve design "a retired ferry captain, warm and slow, telling a story to his grandchildren"

MOSS-VoiceGenerator turns a description into speech with no reference audio. Twelve draws several candidates in one
batch, checks each one and keeps the ones that pass; a kept candidate becomes a voice clip that the main model clones
for whole texts (one voice from the first word to the last). What we measured on this model (28 Aug 2026):
- load it with normalize_inputs=True, or the description barely steers pitch (12 "deep male" draws never went below
  164 Hz without it; 102-212 Hz across contrasting briefs with it);
- sampling at the model card's audio temperature 1.5: deep voices are rarer draws, so draw several and keep the best;
- some draws sound like a cheap phone line: keep only draws whose 95 % spectral rolloff reaches 7 kHz;
- personas beat piles of adjectives ("a retired ferry captain ..." over "deep, warm, slow, male").
Checks on every candidate: length (no runaway, no early stop), words (speech recognition), studio-band fidelity,
music bleed in the pauses (twelve.screen), and likeness to 6,692 public speakers (speechbrain ECAPA)
(ECAPA, the library's rule: 0.60 or closer is dropped). A description does not prove a voice belongs to no one.
"""
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np

VG = "OpenMOSS-Team/MOSS-VoiceGenerator"
VG_REV = "702ec467e43d4eb8c1ab48acc1de2f4c6455305c"
VG_CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
VG_CODEC_REV = "3cd226ba2947efa357ef453bcad111b6eafba782"
# The model card's recommended decoding (the model is sensitive to these).
VG_SAMPLING = dict(audio_temperature=1.5, audio_top_p=0.6, audio_top_k=50, audio_repetition_penalty=1.1)
ROLLOFF_MIN_HZ = 7000.0
LIKENESS_DROP = 0.60
ANCHOR = {
    "English": ("The morning light came in slowly through the tall windows. I made a cup of tea, sat down by the "
                "table, and listened to the rain on the roof. It was the kind of quiet day that asks for nothing at "
                "all."),
    "Chinese": "清晨的阳光慢慢照进高高的窗户。我泡了一杯茶，坐在桌边，听着雨落在屋顶上。这是一个安静的日子，什么都不需要做。",
}


@dataclass
class Candidate:
    index: int
    seed: int
    audio: np.ndarray = field(repr=False)
    sample_rate: int = 24000
    passed: bool = False
    reasons: list = field(default_factory=list)
    rolloff_hz: float = 0.0
    recall: float = None
    likeness: dict = None
    path: str = ""

    @property
    def seconds(self):
        return self.audio.shape[-1] / self.sample_rate


def rolloff_hz(wav, sr, pct=0.95, n_fft=2048, hop=512):
    """Median 95 % spectral rolloff of the magnitude spectrum over every frame, as librosa.feature.spectral_rolloff
    (roll_percent=0.95) measured it on 28 Aug 2026: clean full-band takes read about 8-11 kHz, phone-like ones 3-4 kHz.
    The 7 kHz line is from that run."""
    x = np.asarray(wav, dtype=np.float32)
    x = x.mean(axis=0) if x.ndim == 2 else x
    if len(x) < n_fft:
        return 0.0
    x = np.pad(x, n_fft // 2, mode="reflect")                 # librosa's center=True
    k = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(k)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft + 1)[:-1], axis=1))
    c = np.cumsum(S, axis=1)
    pos = (c >= pct * c[:, -1:]).argmax(axis=1)
    return float(np.median(np.fft.rfftfreq(n_fft, 1 / sr)[pos]))


class Designer:
    """Load MOSS-VoiceGenerator once; draw candidates from a description. About 5 GB of GPU memory."""

    def __init__(self, device="auto", dtype="bfloat16"):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor
        from .engine import _pick_device
        self.device = _pick_device(device)
        if self.device == "cuda":
            torch.backends.cuda.enable_cudnn_sdp(False)          # as in the model card
        model_dir = snapshot_download(VG, revision=VG_REV)
        codec_dir = snapshot_download(VG_CODEC, revision=VG_CODEC_REV)
        if not os.environ.get("TWELVE_DEBUG"):
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        self.proc = AutoProcessor.from_pretrained(model_dir, codec_path=codec_dir, trust_remote_code=True,
                                                  normalize_inputs=True)
        self.proc.audio_tokenizer = self.proc.audio_tokenizer.to(self.device)
        attn = "sdpa" if self.device == "cuda" else "eager"
        self.model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, attn_implementation=attn,
                                               dtype=getattr(torch, dtype)).to(self.device).eval()
        self.sample_rate = int(self.proc.model_config.sampling_rate)

    def draw(self, description, n=8, seed=None, language="English", text=None):
        """n candidate takes of `text` (default: a neutral ~15 s passage) in the described voice, one batch."""
        import torch
        text = text or ANCHOR.get(language) or ANCHOR["English"]
        seed = int(seed if seed is not None else random.randrange(1, 2 ** 31 - 1))
        conv = [[self.proc.build_user_message(text=text, instruction=description)] for _ in range(n)]
        batch = self.proc(conv, mode="generation")
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(input_ids=batch["input_ids"].to(self.device),
                                      attention_mask=batch["attention_mask"].to(self.device), **VG_SAMPLING)
        msgs = list(self.proc.decode(out))
        self.last_seconds = time.time() - t
        res = []
        for i in range(n):
            m = msgs[i] if i < len(msgs) else None
            a = (m.audio_codes_list[0].float().cpu().numpy() if m is not None and m.audio_codes_list
                 else np.zeros(0, np.float32))
            res.append(Candidate(i, seed, a[None, :] if a.ndim == 1 else a, self.sample_rate))
        return res, text

    def close(self):
        import gc
        import torch
        del self.model, self.proc
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


def check(c, text, language="English", checker=None, likeness=None):
    """Run every check on a candidate; sets c.passed and c.reasons."""
    from .check import length_check
    from .screen import music_bleed
    reasons = []
    if not c.audio.size:
        c.passed, c.reasons = False, ["no audio"]
        return c
    ok, why = length_check(c.seconds, text)
    if not ok:
        reasons.append(why)
    c.rolloff_hz = round(rolloff_hz(c.audio, c.sample_rate))
    if c.rolloff_hz < ROLLOFF_MIN_HZ:
        reasons.append(f"muffled, phone-like sound (95 % rolloff {c.rolloff_hz / 1000:.1f} kHz < 7 kHz)")
    if checker is not None and ok:
        r = checker.check(c.audio, c.sample_rate, text, language)
        c.recall = r["recall"]
        if not r["ok"]:
            reasons.append(r["why"])
    if music_bleed(c.audio, c.sample_rate)["flagged"]:
        reasons.append("music or a tonal hum in the pauses")
    if likeness is not None:
        try:
            c.likeness = likeness.nearest_public(c.audio, c.sample_rate)
            if c.likeness["cosine"] >= LIKENESS_DROP:
                reasons.append(f"too close to a real public speaker (ECAPA {c.likeness['cosine']:.2f})")
        except Exception as e:                       # the other checks still ran; say this one did not
            c.likeness = {"error": str(e)[:200]}
    c.passed, c.reasons = not reasons, reasons
    return c


def design(description, n=8, seed=None, language="English", out_dir=None, check_words=True, check_likeness=True,
           device="auto", designer=None, on_candidate=None):
    """Draw `n` candidates for `description`, check them, write them to `out_dir` (if given). Returns the candidates,
    the passing ones first, best fidelity first."""
    from pathlib import Path
    from . import audio as A
    from .check import WordChecker
    if str(language).strip().lower() not in ("english", "chinese", "mandarin"):
        raise ValueError(f"MOSS-VoiceGenerator speaks English and Chinese, not {language}. For a native {language} "
                         f"voice: twelve invent --language {language}. A voice designed in English can read "
                         f"{language} too, with an English accent: twelve design \"...\" --save NAME, then "
                         f"twelve say text.txt -v NAME --language {language}.")
    own = designer is None
    designer = designer or Designer(device=device)
    try:
        cands, text = designer.draw(description, n=n, seed=seed, language=language)
    finally:
        if own:
            designer.close()
    checker = WordChecker() if (check_words and WordChecker.available()) else None
    lk = None
    if check_likeness:
        try:
            from .screen import Likeness
            lk = Likeness(device="cpu")
        except Exception:
            lk = None                                # speechbrain failed to load: the other checks still run
    for c in cands:
        check(c, text, language, checker, lk)
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            c.path = str(Path(out_dir) / f"design_{c.index + 1}.wav")
            A.write(c.path, A.loudness(c.audio, c.sample_rate), c.sample_rate)
        if on_candidate:
            on_candidate(c)
    return sorted(cands, key=lambda c: (not c.passed, -c.rolloff_hz)), (lk is not None)
