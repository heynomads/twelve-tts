# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses faster-whisper (MIT) with a Whisper CTranslate2 model (MIT); see NOTICE.
"""Checks on every take, so a bad draw is caught and redrawn instead of shipped.

- Length: a take longer than 0.20 s of audio per character ran away (healthy speech sits around 0.06-0.175);
  one shorter than 0.025 s per character stopped early. Thresholds from docs/QUALITY_GATES.md.
- Words: speech recognition (faster-whisper; on the GPU when one is available, else CPU int8) against the script;
  recall = the share of script words heard, in order. Healthy takes read 0.96-0.99 (small.en and medium.en alike,
  benchmark of 7 Dec 2026), with every miss an isolated word; a skipped phrase shows up as 3 or more script words
  missing in a row. So a take fails on such a run, or below 95 % recall, never on one misheard word. A failing take is
  listened to again more carefully (beam 5, voice-activity filter) before it is redrawn, as in production.
- Protected words: a missing "not", "no", "never", "without", a number or a direction word fails the take even
  when the rest is perfect (a dropped "not" reverses the sentence); list from the production engine.
- Repetition: more than 1.35x the script's words heard (and at least 3 extra) = the text was read twice or the
  model babbled; words heard after the script's last word = the take did not end where it should.
"""
import difflib
import os

import numpy as np

from .text import effective_chars, lang_code, norm_words


def length_check(seconds, text, max_s_per_char=0.20, min_s_per_char=0.025):
    chars = max(1, effective_chars(text))
    rate = seconds / chars
    if rate > max_s_per_char:
        return False, f"too long ({rate:.3f} s/char): runaway"
    if rate < min_s_per_char:
        return False, f"too short ({rate:.3f} s/char): stopped early"
    return True, f"{rate:.3f} s/char"


# Words whose loss changes the meaning (production engine, ai_engine/moss_word_tolerance.py), plus number words.
PROTECTED = frozenset(("no not never without stop inhale exhale inhaling exhaling left right one two three four five "
                       "six seven eight nine ten zero hundred thousand nicht kein keine keinen keinem keiner keines "
                       "nie ohne ne pas jamais sans aucun non mai senza nessuno nunca jamas sin tampoco nao sem "
                       "nenhum niet geen nooit zonder").split())
REPEAT_RATIO, REPEAT_MIN_EXTRA, TAIL_MAX_WORDS = 1.35, 3, 2

# How strict the word check can be depends on how well the recogniser hears the language. Calibrated 7 Dec 2026 on
# voices the model invented in each of the 31 languages, heard by Whisper large-v3 on the GPU (docs/QUALITY_GATES.md):
# healthy takes read 0.96-1.00 in most languages; Romanian and Greek 0.94 (the recogniser's own spellings: "barcii",
# "de barcaderi"); Japanese 0.95 and Thai 0.98 in characters; Hindi 0.95-0.98, Arabic 0.86-0.93, Persian 0.82-0.88;
# Swahili 0.67-0.82, Tagalog 0.84-0.95, Macedonian 0.56-0.67 (the recogniser writes Bulgarian spellings).
# (recall floor, a skipped phrase = this many script words / characters missing in a row)
_CHARS = {"zh", "yue", "ja", "th"}
_MEDIUM = {"ar", "hi", "he", "fa"}
_WEAK = {"sw", "tl", "mk"}


def lang_rules(language):
    """(recall floor, skipped-run length) for `language`. English keeps the benchmark's 0.95."""
    code = lang_code(language) or "en"
    if code == "en":
        return 0.95, 3
    if code in _CHARS:
        return 0.93, 6
    if code in _MEDIUM:
        return 0.80, 4
    if code in _WEAK:
        return 0.55, 6
    return 0.92, 3


def recall(script, heard_words, language="English", run_len=3):
    ref = norm_words(script, language)
    m = difflib.SequenceMatcher(a=ref, b=heard_words, autojunk=False)
    blocks = [b for b in m.get_matching_blocks() if b.size]
    matched = sum(b.size for b in blocks)
    ops = m.get_opcodes()
    missing = [" ".join(ref[a:b]) for op, a, b, _, _ in ops if op in ("replace", "delete") and b - a >= run_len]
    lost = [w for op, a, b, _, _ in ops if op in ("replace", "delete") for w in ref[a:b]]
    # words heard after the last script word was heard (only when the script's end was reached)
    tail = 0
    if blocks and blocks[-1].a + blocks[-1].size >= len(ref) - 1:
        tail = len(heard_words) - (blocks[-1].b + blocks[-1].size)
    return {"recall": round(matched / max(1, len(ref)), 4), "n_script": len(ref), "n_heard": len(heard_words),
            "missing_words": len(ref) - matched, "missing_runs": missing[:6],
            "protected_missing": sorted(set(w for w in lost if w in PROTECTED))[:6], "tail_words": max(0, tail)}


def verdict(r, min_recall=0.95):
    """(ok, reason) for a word-check result. Rules in the module docstring."""
    if r["protected_missing"]:
        return False, f"missing a meaning word: {r['protected_missing'][0]!r}"
    if r["missing_runs"]:
        return False, f"skipped: {r['missing_runs'][0]!r} (recall {r['recall']:.2f})"
    if r["recall"] < min_recall and r["missing_words"] > 1:
        why = f"word recall {r['recall']:.2f} < {min_recall}"
        return False, why + (f" (missing: {r['missing_runs'][0]!r})" if r["missing_runs"] else "")
    extra = r["n_heard"] - r["n_script"]
    if r["n_heard"] > REPEAT_RATIO * r["n_script"] and extra >= REPEAT_MIN_EXTRA:
        return False, f"{r['n_heard']} words heard for {r['n_script']}: repeated or babbled"
    if r["tail_words"] > TAIL_MAX_WORDS:
        return False, f"{r['tail_words']} words after the end of the text"
    return True, f"words ok ({r['recall']:.2f})"


class WordChecker:
    """Lazy faster-whisper wrapper. `model` is a faster-whisper size or a local CTranslate2 directory. English uses
    it as given; other languages use its multilingual sibling (`small.en` -> `small`), loaded on first need."""

    def __init__(self, model="small.en", device="auto", compute_type=None, threads=None, multilingual=None):
        threads = threads or int(os.environ.get("TWELVE_CHECK_THREADS", "4"))
        # other languages: large-v3 on the GPU (small heard healthy Hindi at 0.79-0.82, large-v3 at 0.95-0.98)
        self.multilingual = multilingual or os.environ.get("TWELVE_CHECK_MULTILINGUAL")
        self.model_name, self.device, self.compute_type, self.threads = model, device, compute_type, threads
        self._models = {}
        self.last_text = ""

    @staticmethod
    def available():
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self, english=True):
        name = self.model_name
        if not english:
            name = self.multilingual or ("large-v3" if self.device in ("auto", "cuda") and self._cuda()
                                         else (name[:-3] if name.endswith(".en") else name))
        if name not in self._models:
            from faster_whisper import WhisperModel
            m = None
            if self.device in ("auto", "cuda") and self._cuda():
                try:        # on the GPU the check costs about a tenth of a second per take instead of seconds
                    m = WhisperModel(name, device="cuda", compute_type=self.compute_type or "float16")
                except Exception:
                    if self.device == "cuda":
                        raise
            if m is None:
                m = WhisperModel(name, device="cpu", compute_type="int8" if self.compute_type in (None, "float16")
                                 else self.compute_type, cpu_threads=self.threads)
            m._twelve_name = name
            self._models[name] = m
        return self._models[name]

    @staticmethod
    def _cuda():
        try:
            import ctranslate2
            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def heard(self, wav, sr, language="English", careful=False):
        """Words heard in `wav` ([channels, samples] or [samples], float), normalised for `language`.
        careful=True: beam search 5 and a voice-activity filter (fewer invented words on silence); slower."""
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=0)
        if sr != 16000:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), 16000)
            x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
        code = lang_code(language)
        if code == "yue" and not str(getattr(self._load(False), "_twelve_name", "")).startswith("large-v3"):
            code = "zh"                              # only large-v3 knows Cantonese; older models hear it as Mandarin
        # Whisper often writes Mandarin in traditional characters; the prompt asks for simplified, like most scripts
        prompt = "以下是普通话的句子，使用简体中文。" if code == "zh" else None
        segments, _ = self._load(code == "en").transcribe(x, language=code, beam_size=5 if careful else 1,
                                                          vad_filter=careful, initial_prompt=prompt)
        self.last_text = " ".join(s.text for s in segments).strip()
        return norm_words(self.last_text, language)

    def check(self, wav, sr, script, language="English", min_recall=0.95):
        """Word-check a take. A take that fails the fast pass is heard again carefully before it is failed. Outside
        English the floor and the skipped-phrase length follow lang_rules()."""
        floor, run_len = lang_rules(language)
        min_recall = min(min_recall, floor)
        r = recall(script, self.heard(wav, sr, language), language, run_len)
        r["heard"] = self.last_text[:300]
        r["ok"], r["why"] = verdict(r, min_recall)
        if not r["ok"]:
            r2 = recall(script, self.heard(wav, sr, language, careful=True), language, run_len)
            r2["heard"] = self.last_text[:300]
            r2["ok"], r2["why"] = verdict(r2, min_recall)
            r2["rechecked"] = True
            r = r2
        return r
