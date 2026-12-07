# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runs MOSS-TTS Local v1.5 (OpenMOSS, Apache-2.0) through its own Hugging Face remote code; see NOTICE.
"""The Twelve engine: MOSS-TTS Local v1.5 weights, downloaded from OpenMOSS at a pinned revision, plus what made
it hold up in production:

- every take capped (the default 4096-frame budget is a 325-s runaway);
- a greedy stop decision (text_top_k=1): native stop sampling once ended a take after 46.8 s with 234 words unsaid;
- the reference clip encoded once per voice, not once per take; full-sequence codec decode (-46 % decode time);
- one seed per session, so a long text sounds like one recording; a neighbouring seed on every redraw;
- no voice given: the model invents one in the first take, and that take becomes the reference for the rest
  (without it, every take would be a new speaker);
- every take checked (length, then words: a skipped phrase, a missing meaning word such as "not", recall under
  95 %, repetition, words after the end) and redrawn up to 4 times when it fails (5 draws, as in production); the
  best draw is kept if none passes; one misheard word never fails a take;
- long texts split into takes of about 120 words at sentence and paragraph ends, and a take only starts on a
  fresh thought (twelve/text.py). Why 120: on 5 voices x an 8-minute story, 120-word takes kept the speaker
  measurably closer than 330-word takes (ECAPA 0.873 vs 0.850, same word recall). That is a similarity score,
  not a listening test; production meditation sessions use 90-word takes joined inside long rests;
- pause tags become silence and never reach the model; every take is faded in and out at its joins;
- join pace: a later take whose speech is clearly faster than the take before it (1.25x and at least 150 words a
  minute, timed on the sound) gets one rival draw, and the draw closer to the previous pace is kept;
- takes rendered in batches (16 per generate() call on a 40 GB+ card, 8 on 20 GB+, 4 below; halved on
  out-of-memory): on an L40S an 8-minute story renders at about 11x real time instead of 1.5x;
  loudness set at the end.
Sources: docs/SERVING.md section 2, docs/QUALITY_GATES.md, docs/FINDINGS.md, docs/SPEED.md.
"""
import os
import random
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import audio as A
from .check import WordChecker, length_check
from .text import FRAMES_PER_SECOND, frame_cap, plan_takes, words

BASE = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
BASE_REV = "be7766a6735b98bd793f7c79fb720b4d0f5d13b8"
CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
CODEC_REV = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"

# The model card's native split defaults; only the stop decision is made greedy.
SAMPLING = dict(do_sample=True, text_temperature=1.0, text_top_p=1.0, text_top_k=1,
                audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25, audio_repetition_penalty=1.0)
# Join pace (production MOSS_ATLAS_JOIN_PACE_*): a later take at least this much faster than the one before it, and
# at least this many words a minute on its sound, gets one rival draw.
PACE_RATIO, PACE_MIN_WPM = 1.25, 150.0
REFERENCE_MAX_S = 29.5


@dataclass
class TakeReport:
    index: int
    text: str
    attempts: int
    seed: int
    seconds: float
    passed: bool
    reason: str
    recall: float = None
    gen_seconds: float = 0.0
    pace_wpm: float = None
    pace_redraw: str = ""


@dataclass
class Result:
    audio: np.ndarray            # [channels, samples] float32
    sample_rate: int
    seed: int
    voice: str
    takes: list = field(default_factory=list)
    voice_clip: np.ndarray = None   # the invented voice (first take) when no voice was given; save it to reuse it

    @property
    def seconds(self):
        return self.audio.shape[-1] / self.sample_rate

    @property
    def passed(self):
        return all(t.passed for t in self.takes)

    def save(self, path, mono=False):
        return A.write(path, self.audio, self.sample_rate, mono=mono)

    def summary(self):
        gen = sum(t.gen_seconds for t in self.takes)
        bad = [t.index + 1 for t in self.takes if not t.passed]
        redraws = sum(t.attempts - 1 for t in self.takes)
        s = (f"{self.seconds:.1f} s of audio in {gen:.1f} s ({self.seconds / max(gen, 1e-6):.1f}x real time), "
             f"{len(self.takes)} take(s), {redraws} redraw(s), voice: {self.voice}, seed {self.seed}")
        return s + (f"; takes {bad} kept their best draw but did not pass" if bad else "")


def _pick_device(device):
    import torch
    if device not in (None, "auto"):
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Twelve:
    """Load once, speak many times.

        tts = Twelve()                                   # downloads ~9 GB on first use
        tts.speak("Hello there.", voice="me.wav").save("hello.wav")
    """

    def __init__(self, model=None, device="auto", dtype="bfloat16", check_words=True, whisper="small.en",
                 fast_decode=True, revision=None):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        self.device = _pick_device(device)
        if self.device == "cuda":
            torch.backends.cuda.enable_cudnn_sdp(False)   # as in the model card; cuDNN SDPA misbehaved here
        model = model or os.environ.get("TWELVE_MODEL") or BASE
        if model == BASE:
            revision = revision or BASE_REV
        model_dir = model if os.path.isdir(model) else snapshot_download(model, revision=revision)
        codec_dir = snapshot_download(CODEC, revision=CODEC_REV)
        self.model_id = model
        if not os.environ.get("TWELVE_DEBUG"):
            # transformers 5 flags MOSS's tokenizer with a Mistral-regex warning ("incorrect tokenization"); MOSS was
            # trained with this tokenizer as it is, and every take is checked word by word, so keep the log quiet
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
        # Local paths only: a hub id plus `revision` would forward that revision to the codec repo too.
        self.proc = AutoProcessor.from_pretrained(model_dir, codec_path=codec_dir, trust_remote_code=True)
        self.proc.audio_tokenizer = self.proc.audio_tokenizer.to(self.device)
        attn = "sdpa" if self.device == "cuda" else "eager"
        try:
            import flash_attn  # noqa: F401
            attn = "flash_attention_2" if self.device == "cuda" else attn
        except ImportError:
            pass
        self.model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, attn_implementation=attn,
                                               dtype=getattr(torch, dtype)).to(self.device).eval()
        self.sample_rate = int(self.proc.model_config.sampling_rate)
        self.n_vq = int(self.proc.model_config.n_vq)
        if fast_decode:
            self._fast_decode()
        self.checker = WordChecker(whisper) if (check_words and WordChecker.available()) else None
        self._ref_cache = {}
        self.batch = self._default_batch()

    def _default_batch(self):
        """Takes per generate() call: TWELVE_BATCH if set, else by GPU memory (16 on 40 GB+, 8 on 20 GB+, else 4).
        Measured 7 Dec 2026 on an L40S 48 GB: 16 takes per call peaked at 17.0 GB; out-of-memory halves it anyway."""
        if os.environ.get("TWELVE_BATCH"):
            return max(1, int(os.environ["TWELVE_BATCH"]))
        if self.device == "cuda":
            import torch
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            return 16 if gb >= 40 else (8 if gb >= 20 else 4)
        return 4

    def _fast_decode(self):
        """Full-sequence codec decode instead of the processor's fixed 8-s chunks: same audio, -46 % decode time
        (docs/SPEED.md). Uses more memory on very long takes; pass fast_decode=False on small cards."""
        tok = self.proc.audio_tokenizer
        orig = tok.decode
        tok._twelve_orig_decode = orig     # kept for the equality test (tests/gpu_check.py)

        def decode(*a, **k):
            k["chunk_duration"] = None
            return orig(*a, **k)
        tok.decode = decode

    def codes_from_audio(self, wav, max_s=REFERENCE_MAX_S):
        """Reference codes from audio already in memory ([channels, samples] at the model's rate)."""
        import torch
        wav = A.quiet_cut(np.asarray(wav, dtype=np.float32), self.sample_rate, max_s)
        return self.proc.encode_audios_from_wav([torch.from_numpy(wav)], self.sample_rate, n_vq=self.n_vq)[0]

    def reference_codes(self, path):
        """Encode a reference clip once and cache it (the processor would re-encode it for every take)."""
        import torch
        key = (os.path.abspath(path), os.path.getmtime(path))
        if key not in self._ref_cache:
            wav, sr = A.read(path)
            for w in check_reference(wav, sr):
                warnings.warn(f"reference {os.path.basename(path)}: {w}", stacklevel=3)
            wav = A.quiet_cut(wav, sr, REFERENCE_MAX_S)
            codes = self.proc.encode_audios_from_wav([torch.from_numpy(wav)], sr, n_vq=self.n_vq)[0]
            self._ref_cache[key] = codes
        return self._ref_cache[key]

    def _generate(self, text, ref_codes, seed, language, instruction, frames_per_char):
        import torch
        kw = dict(text=text, language=language)
        if ref_codes is not None:
            kw["reference"] = [ref_codes]
        if instruction:
            kw["instruction"] = instruction
        batch = self.proc([[self.proc.build_user_message(**kw)]], mode="generation")
        cap = frame_cap(text, frames_per_char)
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(input_ids=batch["input_ids"].to(self.device),
                                      attention_mask=batch["attention_mask"].to(self.device),
                                      max_new_frames=cap, **SAMPLING)
        msgs = [m for m in self.proc.decode(out) if m is not None]
        gen_s = time.time() - t
        if not msgs or not msgs[0].audio_codes_list:
            return np.zeros((2, 0), dtype=np.float32), gen_s, cap, 0
        wav = msgs[0].audio_codes_list[0].float().cpu().numpy()
        if wav.ndim == 1:
            wav = wav[None, :]
        frames = int(round(wav.shape[-1] / self.sample_rate * FRAMES_PER_SECOND))
        return wav, gen_s, cap, frames

    def _generate_batch(self, texts, ref_codes, seed, language, instruction, frames_per_char):
        """One generate() call for several takes in the same voice. Returns [(wav, frames, cap)], model seconds.
        Each take keeps its own frame budget: a take that ran past it while its batch-mates were still speaking
        is cut at its budget and counted as a runaway."""
        import torch
        conv = []
        for t in texts:
            kw = dict(text=t, language=language)
            if ref_codes is not None:
                kw["reference"] = [ref_codes]
            if instruction:
                kw["instruction"] = instruction
            conv.append([self.proc.build_user_message(**kw)])
        batch = self.proc(conv, mode="generation")
        caps = [frame_cap(t, frames_per_char) for t in texts]
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        t = time.time()
        with torch.no_grad():
            out = self.model.generate(input_ids=batch["input_ids"].to(self.device),
                                      attention_mask=batch["attention_mask"].to(self.device),
                                      max_new_frames=max(caps), **SAMPLING)
        decoded = list(self.proc.decode(out))
        gen_s = time.time() - t
        res = []
        for k, cap in enumerate(caps):
            m = decoded[k] if k < len(decoded) else None
            if m is None or not m.audio_codes_list:
                res.append((np.zeros((2, 0), dtype=np.float32), 0, cap))
                continue
            wav = m.audio_codes_list[0].float().cpu().numpy()
            if wav.ndim == 1:
                wav = wav[None, :]
            frames = int(round(wav.shape[-1] / self.sample_rate * FRAMES_PER_SECOND))
            if frames > cap:
                wav = wav[:, : int(cap / FRAMES_PER_SECOND * self.sample_rate)]
            res.append((wav, frames, cap))
        return res, gen_s

    def _generate(self, text, ref_codes, seed, language, instruction, frames_per_char):
        """One take (kept for callers of the 0.1 API): (wav, model seconds, cap, frames)."""
        (wav, frames, cap), = self._render([text], ref_codes, seed, language, instruction, frames_per_char)[0]
        return wav, 0.0, cap, frames

    def _render(self, texts, ref_codes, seed, language, instruction, frames_per_char):
        """Render takes in batches of self.batch; on out-of-memory the batch is halved and retried."""
        out, gen, i = [], 0.0, 0
        while i < len(texts):
            chunk = texts[i: i + max(1, self.batch)]
            try:
                r, g = self._generate_batch(chunk, ref_codes, seed, language, instruction, frames_per_char)
            except Exception as e:          # torch.cuda.OutOfMemoryError is a RuntimeError subclass
                if self.batch <= 1 or "out of memory" not in str(e).lower():
                    raise
                if getattr(self, "device", None) == "cuda":
                    import torch
                    torch.cuda.empty_cache()
                self.batch = max(1, self.batch // 2)
                warnings.warn(f"out of GPU memory: rendering {self.batch} take(s) per call from now on")
                continue
            out += r
            gen += g
            i += len(chunk)
        return out, gen

    def _evaluate(self, wav, frames, cap, text, language, min_recall, max_s_per_char):
        """(ok, reason, recall, seconds) for one draw: length, frame cap, then the word check."""
        secs = wav.shape[-1] / self.sample_rate
        ok, why = length_check(secs, text, max_s_per_char)
        if ok and frames >= cap - 1:
            ok, why = False, "hit the frame cap: runaway"
        rc = None
        if ok and self.checker is not None:
            r = self.checker.check(wav, self.sample_rate, text, language, min_recall)
            rc = r["recall"]
            ok, why = r["ok"], r["why"]
            if not ok and os.environ.get("TWELVE_DEBUG"):
                why += f" (heard: {r.get('heard', '')[:160]!r})"
        return ok, why, rc, secs

    def _pace(self, wav, text):
        """Words a minute on the take's sound (pauses inside phrases counted, longer silences not)."""
        sp = A.speech_seconds(wav, self.sample_rate)
        return round(len(words(text)) / sp * 60, 1) if sp > 0.5 else None

    def speak(self, text, voice=None, seed=None, language="English", instruction=None, retries=4,
              min_recall=0.95, frames_per_char=3.2, max_s_per_char=0.20, max_words_per_take=120, gap_s=0.45,
              target_lufs=-16.0, batch=None, pace_check=True, on_take=None):
        """Render `text`. `voice`: None (the model invents a voice and keeps it for the whole text), a path to a
        10-30 s clip, or a voice name (`twelve voices`). `language`: the language of the text (English, Chinese,
        German, ...); the word check listens for it. Pause tags ([pause], [pause 2s]) become silence. Returns a
        Result; Result.passed is False if any take kept a failing best draw. With voice=None, Result.voice_clip holds
        the invented voice's first take."""
        from .voices import resolve
        if batch:
            self.batch = int(batch)
        ref_path, label = resolve(voice)
        ref = self.reference_codes(ref_path) if ref_path else None
        seed = int(seed if seed is not None else random.randrange(1, 2 ** 31 - 1))
        plan = plan_takes(text, max_words_per_take, language, gap_s)
        if not plan:
            raise ValueError("nothing to say: the text is empty")
        texts, gaps = [p[0] for p in plan], [p[1] for p in plan]
        n = len(texts)
        best, score, reps, gen, tries = [None] * n, [None] * n, [None] * n, [0.0] * n, [0] * n
        voice_clip, done = None, set()
        args = (language, min_recall, max_s_per_char)

        def judge(i, wav, frames, cap, s, g):
            gen[i] += g
            tries[i] += 1
            ok, why, rc, secs = self._evaluate(wav, frames, cap, texts[i], *args)
            sc = (1 if ok else 0, rc if rc is not None else (0.5 if why.endswith("s/char") else 0.0))
            if score[i] is None or sc > score[i]:
                best[i], score[i] = wav, sc
                reps[i] = TakeReport(i, texts[i], tries[i], s, round(secs, 2), ok, why, rc)
            else:
                reps[i].attempts = tries[i]
            return ok

        def report(i):
            if i not in done:
                done.add(i)
                if on_take:
                    on_take(reps[i])

        pending = list(range(n))
        if ref is None:          # the model invents the voice in take 1; that take is the reference for the rest
            for a in range(retries + 1):
                (res,), g = self._render([texts[0]], None, seed + a, language, instruction, frames_per_char)
                if judge(0, *res, seed + a, g):
                    break
            if best[0] is not None and best[0].shape[-1]:
                voice_clip = best[0]
                ref = self.codes_from_audio(best[0])
                label = "new voice (invented in take 1, kept for the rest)"
            report(0)
            pending = pending[1:]
        for a in range(retries + 1):
            if not pending:
                break
            res, g = self._render([texts[i] for i in pending], ref, seed + a, language, instruction, frames_per_char)
            per = g / max(1, len(pending))
            still = []
            for i, r in zip(pending, res):
                if judge(i, *r, seed + a, per):
                    report(i)
                else:
                    still.append(i)
            pending = still
        for i in range(n):
            report(i)

        # join pace: one rival draw for a later take that starts a passage clearly faster than the take before it
        pace = [self._pace(best[i], texts[i]) if best[i] is not None else None for i in range(n)]
        for i in range(n):
            reps[i].pace_wpm = pace[i]
        flagged = [i for i in range(1, n) if pace_check and pace[i] and pace[i - 1] and gaps[i - 1] < 3.0
                   and pace[i] >= PACE_RATIO * pace[i - 1] and pace[i] >= PACE_MIN_WPM]
        if flagged:
            res, g = self._render([texts[i] for i in flagged], ref, seed + 1000, language, instruction,
                                  frames_per_char)
            for i, (wav, frames, cap) in zip(flagged, res):
                gen[i] += g / len(flagged)
                ok, why, rc, secs = self._evaluate(wav, frames, cap, texts[i], *args)
                pr = self._pace(wav, texts[i]) if ok else None
                if ok and pr and abs(pr - pace[i - 1]) < abs(pace[i] - pace[i - 1]):
                    reps[i].pace_redraw = f"faster than the take before ({pace[i]:.0f} vs {pace[i - 1]:.0f} wpm): " \
                                          f"rival draw kept ({pr:.0f} wpm)"
                    best[i], pace[i], reps[i].pace_wpm = wav, pr, pr
                    reps[i].seconds, reps[i].recall = round(secs, 2), rc
                else:
                    reps[i].pace_redraw = f"faster than the take before ({pace[i]:.0f} vs {pace[i - 1]:.0f} wpm): " \
                                          f"rival draw {'was not closer' if ok else 'failed: ' + why}, original kept"
        for i in range(n):
            reps[i].gen_seconds = round(gen[i], 2)
        out = A.loudness(A.join(best, self.sample_rate, gaps=gaps), self.sample_rate, target_lufs)
        return Result(out, self.sample_rate, seed, label, reps, voice_clip)


def check_reference(wav, sr):
    """Plain-language warnings about a reference clip. The clone copies the clip's pace, room and noise, so a
    short, clipped or mostly silent clip gives a worse voice (production rules: 10-29.5 s of clean, speech-dense
    audio of the voice itself)."""
    out = []
    dur = wav.shape[-1] / sr
    if dur < 8:
        out.append(f"only {dur:.1f} s long; 10-30 s of clean speech gives a steadier clone")
    clip = float((np.abs(wav) >= 0.999).mean())
    if clip > 0.001:
        out.append(f"{clip * 100:.1f} % of samples are clipped (distorted)")
    sp = A.speech_seconds(wav, sr)
    if dur > 0 and sp / dur < 0.5:
        out.append(f"only {sp / dur * 100:.0f} % of it is speech; use a clip that is mostly speech")
    if dur > REFERENCE_MAX_S:
        out.append(f"{dur:.1f} s long: cut to {REFERENCE_MAX_S} s at a quiet point")
    return out
