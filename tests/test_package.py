# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""CPU tests for the twelve package: no model download, no GPU. Run: python -m pytest tests/"""
import json

import numpy as np
import pytest

from twelve import audio, check, text
from twelve.screen import music_bleed


# ------------------------------------------------------------------ text
def test_short_text_is_one_take():
    assert text.split_takes("Hello there. How are you?") == ["Hello there. How are you?"]


def test_takes_respect_max_words_and_sentence_ends():
    sent = "This sentence has exactly eight words in it."
    t = " ".join([sent] * 100)                       # 800 words
    takes = text.split_takes(t, max_words=330)
    assert all(len(text.words(x)) <= 330 for x in takes)
    assert all(x.endswith(".") for x in takes)
    assert " ".join(takes) == t


def test_paragraph_end_preferred_once_half_full():
    p1 = " ".join(["One two three four five six seven eight nine ten."] * 20)   # 200 words
    p2 = " ".join(["Eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty."] * 20)
    takes = text.split_takes(p1 + "\n\n" + p2, max_words=330)
    assert takes == [p1, p2]


def test_overlong_sentence_is_split():
    s = ", ".join(["word"] * 500) + "."
    takes = text.split_takes(s, max_words=100)
    assert all(len(text.words(x)) <= 100 for x in takes)
    assert sum(len(text.words(x)) for x in takes) == 500


def test_frame_cap_ignores_pause_tags():
    assert text.frame_cap("Hi. [pause 2.0s] Bye.") == text.frame_cap("Hi.   Bye.")


@pytest.mark.parametrize("n,w", [(7, "seven"), (40, "forty"), (1984, "nineteen eighty four"),
                                 (2026, "twenty twenty six"), (2005, "two thousand five"), (1566, "fifteen sixty six"),
                                 (305, "three hundred five"), (12000, "twelve thousand")])
def test_number_words(n, w):
    assert " ".join(text.number_words(n)) == w


def test_norm_words_matches_times_and_digits():
    assert text.norm_words("Your flight leaves at 7:40, at gate 12.") == \
        text.norm_words("your flight leaves at seven forty at gate twelve")
    assert text.norm_words("Don’t [pause 1.5s] stop") == ["don't", "stop"]


# ------------------------------------------------------------------ checks
def test_recall_counts_missing_runs():
    r = check.recall("the storm had passed by the time we reached the harbour",
                     text.norm_words("the storm had passed the harbour"))
    assert r["missing_words"] == 5 and r["recall"] == pytest.approx(6 / 11, abs=1e-3)
    assert r["missing_runs"] == ["by the time we reached"]


def test_length_check():
    t = "x" * 100
    assert check.length_check(8.0, t)[0]
    assert not check.length_check(25.0, t)[0]          # 0.25 s/char: runaway
    assert not check.length_check(1.0, t)[0]           # 0.01 s/char: stopped early


# ------------------------------------------------------------------ audio
def test_join_and_loudness_and_write(tmp_path):
    sr = 48000
    a = 0.1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32)[None].repeat(2, 0)
    j = audio.join([a, a], sr, gap_s=0.5)
    assert j.shape == (2, 2 * sr + sr // 2)
    loud = audio.loudness(j * 20, sr)                   # far over full scale: the peak ceiling must hold
    assert np.max(np.abs(loud)) <= 0.95 + 1e-6
    p = audio.write(tmp_path / "x.wav", loud, sr, mono=True)
    back, sr2 = audio.read(p)
    assert sr2 == sr and back.shape == (1, j.shape[1])


# ------------------------------------------------------------------ music-bleed screen (synthetic sanity only)
def _lowpass(x, sr, hz=11000):
    X = np.fft.rfft(x); X[np.fft.rfftfreq(len(x), 1 / sr) > hz] = 0
    return np.fft.irfft(X, len(x))


def _speechy(sr, seconds, rng):
    """Bursts of loud broadband sound, each ending in a short decaying harmonic tail, like the end of a word."""
    out = []
    for _ in range(int(seconds / 0.6)):
        burst = 0.3 * rng.standard_normal(int(0.4 * sr))
        t = np.arange(int(0.1 * sr)) / sr
        tail = 0.3 * np.exp(-t / 0.02) * np.sin(2 * np.pi * 150 * t)
        out += [burst, tail, np.zeros(int(0.1 * sr))]
    return np.concatenate(out)


def _take(sr, pause_bed):
    rng = np.random.default_rng(0)
    sp = _speechy(sr, 2, rng)
    x = np.concatenate([sp, np.zeros(len(pause_bed)), sp])
    bed = np.concatenate([np.zeros(len(sp)), pause_bed, np.zeros(len(sp))])
    room = 0.0003 * rng.standard_normal(len(x))
    return _lowpass(x + bed + room, sr).astype(np.float32)        # band-limited like the codec's output


def test_bleed_flags_a_music_bed_in_a_pause():
    sr = 48000
    t = np.arange(sr * 2) / sr
    chord = sum(0.002 * np.sin(2 * np.pi * f * t) for f in (220, 277, 330))     # about -50 dBFS under a pause
    assert music_bleed(_take(sr, chord), sr)["flagged"]


def test_bleed_passes_band_limited_room_tone_and_word_tails():
    sr = 48000
    r = music_bleed(_take(sr, 0.0003 * np.random.default_rng(1).standard_normal(sr * 2)), sr)
    assert not r["flagged"] and r["pause_s"] > 1.0


# ------------------------------------------------------------------ voices
def test_save_and_resolve_local_voice(tmp_path, monkeypatch):
    from twelve import voices
    monkeypatch.setattr(voices, "HOME", tmp_path)
    monkeypatch.setattr(voices, "library_voices", lambda offline=False: [])
    clip = tmp_path / "c.wav"
    audio.write(clip, np.zeros((1, 4800), np.float32), 48000)
    v = voices.save("captain", clip, description="calm, low")
    assert v.origin == "local"
    path, label = voices.resolve("captain")
    assert path.endswith("captain/reference.wav") and label == "captain"
    assert voices.resolve(None) == (None, "new voice")
    assert voices.resolve(str(clip))[0] == str(clip)
    with pytest.raises(KeyError):
        voices.resolve("nobody")
    with pytest.raises(ValueError):
        voices.save("Bad Name", clip)
    assert json.loads((tmp_path / "voices/captain/voice.json").read_text())["description"] == "calm, low"


# ------------------------------------------------------------------ engine redraw logic (model replaced by a fake)
class _FakeChecker:
    def __init__(self, recalls):
        self.recalls = list(recalls)

    def check(self, wav, sr, script, language="English", min_recall=0.98):
        rc = self.recalls.pop(0)
        r = {"recall": rc, "missing_words": 0 if rc >= 1 else 2, "missing_runs": [], "protected_missing": [],
             "tail_words": 0, "n_heard": 10, "n_script": 10}
        r["ok"], r["why"] = check.verdict(r, min_recall)
        return r


def _fake_engine(draws, recalls=None):
    from twelve.engine import Twelve
    e = object.__new__(Twelve)
    e.sample_rate, e._ref_cache, e.model_id, e.batch = 48000, {}, "fake", 8
    e.checker = _FakeChecker(recalls) if recalls is not None else None
    e.codes_from_audio = lambda wav: "LOCKED"
    seeds = []
    e.refs, e.sent = [], []

    def gen(chunks, ref, seed, language, instruction, fpc):
        out = []
        for chunk in chunks:
            seeds.append(seed)
            e.refs.append(ref)
            e.sent.append(chunk)
            secs = draws.pop(0) * len(chunk)                 # draws are seconds per character
            n = int(secs * e.sample_rate)
            out.append((0.05 * np.ones((2, n), np.float32), int(secs * text.FRAMES_PER_SECOND),
                        text.frame_cap(chunk, fpc)))
        return out, 1.0
    e._generate_batch = gen
    return e, seeds


def test_runaway_is_redrawn_with_neighbouring_seed():
    e, seeds = _fake_engine([0.30, 0.08])                    # first draw runs away, second is healthy
    r = e.speak("A short line of text to speak.", seed=100)
    assert seeds == [100, 101] and r.passed and r.takes[0].attempts == 2


def test_low_recall_redraws_then_keeps_best():
    e, seeds = _fake_engine([0.08, 0.08, 0.08], recalls=[0.70, 0.85, 0.80])
    r = e.speak("A short line of text to speak.", seed=5, retries=2)
    assert seeds == [5, 6, 7] and not r.passed
    assert r.takes[0].recall == 0.85 and r.takes[0].seed == 6 and r.takes[0].attempts == 3


def test_one_seed_per_session_across_takes():
    sent = "This sentence has exactly eight words in it. "
    n = len(text.split_takes(sent * 100))                   # 800 words -> 7 takes of <= 120 words
    e, seeds = _fake_engine([0.08] * n)
    e.speak(sent * 100, seed=42)
    assert n == 7 and seeds == [42] * n


# ------------------------------------------------------------------ CLI wiring
def test_cli_voices_empty(tmp_path, monkeypatch, capsys):
    from twelve import cli, voices
    monkeypatch.setattr(voices, "HOME", tmp_path)
    monkeypatch.setattr(voices, "library_voices", lambda offline=False: [])
    assert cli.main(["voices"]) == 0
    assert "No voices yet" in capsys.readouterr().out


def test_invented_voice_is_locked_after_the_first_take():
    sent = "This sentence has exactly eight words in it. "
    n = len(text.split_takes(sent * 100))
    e, seeds = _fake_engine([0.08] * n)
    r = e.speak(sent * 100, seed=42)
    assert e.refs[0] is None and all(x == "LOCKED" for x in e.refs[1:])     # one speaker for the whole text
    assert r.voice_clip is not None and "kept for the rest" in r.voice


def test_given_voice_is_not_replaced(tmp_path, monkeypatch):
    from twelve import voices
    monkeypatch.setattr(voices, "HOME", tmp_path)
    monkeypatch.setattr(voices, "library_voices", lambda offline=False: [])
    clip = tmp_path / "c.wav"
    audio.write(clip, np.zeros((1, 4800), np.float32), 48000)
    e, _ = _fake_engine([0.08, 0.08])
    e.reference_codes = lambda p: "CLIP"
    r = e.speak("One short sentence. " * 70, voice=str(clip), seed=1)
    assert set(e.refs) == {"CLIP"} and r.voice_clip is None


# ------------------------------------------------------------------ other languages
def test_norm_words_other_languages():
    assert text.norm_words("Über die Brücke, um 7 Uhr!", "German") == ["uber", "die", "brucke", "um", "7", "uhr"]
    assert text.norm_words("今天天气很好。", "Chinese") == list("今天天气很好")
    assert check.recall("¿Dónde está la estación?", text.norm_words("donde está la estación", "Spanish"),
                        "Spanish")["recall"] == 1.0


def test_chinese_takes_split_and_budget():
    zh = "今天天气很好，我们去公园散步。公园里有很多人，有的在跑步，有的在唱歌。" * 12
    takes = text.split_takes(zh, 120)
    assert "".join(takes) == zh and len(takes) > 1
    assert all(len(text.words(t)) <= 120 for t in takes)
    secs = len(takes[0]) / 4.5                                    # Mandarin reads about 4-5 characters a second
    assert check.length_check(secs, takes[0])[0]
    assert text.frame_cap(takes[0]) / text.FRAMES_PER_SECOND > 1.5 * secs


def test_one_missed_word_does_not_fail_a_short_text():
    class C:
        def check(self, wav, sr, script, language="English", min_recall=0.98):
            r = {"recall": 10 / 11, "missing_words": 1, "missing_runs": [], "protected_missing": [],
                 "tail_words": 0, "n_heard": 10, "n_script": 11}
            r["ok"], r["why"] = check.verdict(r, min_recall)
            return r
    e, seeds = _fake_engine([0.08])
    e.checker = C()
    r = e.speak("The storm had passed by the time we reached the harbour.", seed=1)
    assert r.passed and seeds == [1]


# ------------------------------------------------------------------ lessons from the production engine (6 Dec 2026)
def test_pause_tags_become_silence_and_never_reach_the_model():
    e, _ = _fake_engine([0.08, 0.08, 0.08])
    r = e.speak("Breathe in slowly. [pause 3s] And breathe out. [pause] Rest now.", seed=1)
    assert not any("pause" in t.lower() for t in e.sent) and len(e.sent) == 3
    plan = text.plan_takes("Breathe in slowly. [pause 3s] And breathe out. [pause] Rest now.")
    assert [g for _, g in plan] == [3.0, text.DEFAULT_PAUSE_S, 0.0]
    speech = sum(len(t) for t in e.sent) * 0.08
    assert r.seconds == pytest.approx(speech + 3.0 + text.DEFAULT_PAUSE_S, abs=0.05)


def test_a_take_never_starts_on_a_continuation():
    body = " ".join(f"Sentence number {i} has a few words." for i in range(14))        # 98 words
    t = body + " And this sentence continues the thought. Down through your arms it goes."
    takes = text.split_takes(t, max_words=100)
    assert all(text.starts_fresh(x) for x in takes)
    assert takes[-1].endswith("Down through your arms it goes.") and len(takes) == 1


def test_meaning_words_repetition_and_tail_fail():
    sc = "I did not go to the market today because it was raining hard outside."
    v = lambda heard: check.verdict(check.recall(sc, text.norm_words(heard)))[0]
    assert v(sc)
    assert not v(sc.replace("not ", ""))                     # a dropped "not" reverses the sentence
    assert not v(sc + " " + sc)                              # read twice
    assert not v(sc + " thank you for watching")             # words after the end
    assert v(sc.replace("market ", ""))                      # one ordinary missed word is tolerated
    assert not v(sc.replace("go to the market ", ""))        # a skipped phrase (4 words in a row) fails
    long = ("The quiet harbour town woke slowly under a pale grey sky. Fishermen carried their nets down to the "
            "water while the bakery opened its shutters. A dog barked twice at the gulls and then lay down in the sun. "
            "By noon the market square was full of voices, baskets and the smell of fresh bread.")    # 53 words
    heard = long.split(); del heard[5]; del heard[30]                                        # two isolated misses
    assert check.verdict(check.recall(long, text.norm_words(" ".join(heard))))[0]          # 0.97: passes


def test_joins_are_faded():
    sr = 1000
    j = audio.join([np.ones((1, 1000), np.float32)] * 2, sr, gaps=[0.5, 0.0])
    assert j.shape[1] == 2500 and j[0, 0] == 0 and j[0, 999] < 0.01 and j[0, 1200] == 0
    assert j[0, 1500] == 0 and j[0, 500] == 1 and j[0, 2000] == 1
    # a take that ends right on a word: only a 5 ms fade, so the last consonant survives
    sr2 = 24000; take = np.concatenate([np.zeros(2400), np.ones(24000)]).astype(np.float32)[None]
    out = audio._fade(take, sr2)
    assert out[0, -int(0.006 * sr2)] > 0.99 and out[0, -1] < 0.01 and out[0, 2400 + 10] > 0.99


def test_fast_later_take_gets_a_rival_draw_and_the_closer_pace_is_kept():
    body = "This sentence has exactly eight words in it. " * 30               # 240 words -> 2 takes
    n = len(text.plan_takes(body))
    assert n == 2
    # take 2 is drawn twice as fast as take 1 (0.04 vs 0.08 s/char), its rival at the normal pace
    e, seeds = _fake_engine([0.08, 0.04, 0.08])
    r = e.speak(body, seed=3, retries=0)
    assert seeds == [3, 3, 1003] and "rival draw kept" in r.takes[1].pace_redraw
    assert r.takes[1].pace_wpm == pytest.approx(r.takes[0].pace_wpm, rel=0.1)


def test_long_row_builder_room_tone_no_zero_runs(tmp_path):
    import soundfile as sf
    sys_path = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tools")
    import sys
    sys.path.insert(0, sys_path)
    import build_long_rows as B
    sr, rng = 16000, np.random.default_rng(1)
    rows = []
    for i in range(30):                                  # 30 clips x 5 s, zero edges, some continuations
        x = np.concatenate([np.zeros(800), 0.1 * rng.standard_normal(sr * 5 - 1600), np.zeros(800)])
        p = tmp_path / "p1" / f"c{i:02d}.wav"; p.parent.mkdir(exist_ok=True)
        sf.write(p, x.astype(np.float32), sr)
        rows.append({"id": f"s{i}", "audio": str(p), "text": ("And then more." if i % 4 == 1 else f"Clip {i}."),
                     "ref_audio": "ref.wav", "language": "English"})
    (tmp_path / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert B.main([str(tmp_path / "rows.jsonl"), "--out-dir", str(tmp_path / "long"),
                   "--out", str(tmp_path / "mixed.jsonl")]) == 0
    mixed = [json.loads(x) for x in (tmp_path / "mixed.jsonl").read_text().splitlines()]
    longs = [r for r in mixed if r["id"].startswith("long_")]
    assert len(mixed) == 30 + len(longs) and len(longs) >= 2 and len(longs) % 2 == 0
    for r in longs:
        y, s = sf.read(r["audio"])
        assert 30 <= len(y) / s <= 90 and B.longest_zero_run(y) < 0.05 * s
        assert not r["text"].startswith("And")


# ------------------------------------------------------------------ languages, design (7 Dec 2026)
def test_every_moss_language_has_a_native_invent_text_and_a_word_check():
    from twelve.texts import INVENT_TEXTS, invent_text
    assert set(text.MOSS_LANGUAGES) == set(INVENT_TEXTS) and len(INVENT_TEXTS) == 31
    for lang in text.MOSS_LANGUAGES:
        t = invent_text(lang)
        assert t and len(text.norm_words(t, lang)) >= 10, lang
        assert text.lang_code(lang), lang                      # the recogniser is told the language
        assert check.recall(t, text.norm_words(t, lang), lang)["recall"] == 1.0
    assert invent_text("farsi") == INVENT_TEXTS["Persian"] and invent_text("Klingon") is None


def test_sentence_ends_in_other_scripts():
    assert len(text.split_sentences("उस सुबह बंदरगाह शांत था। मैं कुछ देर वहीं खड़ा रहा।")) == 2
    assert len(text.split_sentences("هل أنت هنا؟ نعم، أنا هنا.")) == 2


def test_design_checks_drop_muffled_and_runaway_candidates():
    from twelve.design import Candidate, check, rolloff_hz
    sr, rng = 24000, np.random.default_rng(0)
    bright = (0.1 * rng.standard_normal(sr * 8)).astype(np.float32)
    from scipy.signal import butter, sosfilt
    muffled = sosfilt(butter(8, 3000, fs=sr, output="sos"), bright).astype(np.float32)
    assert rolloff_hz(bright, sr) > 7000 > rolloff_hz(muffled, sr)
    t = "The harbour was quiet that morning and the boats rocked."
    ok = check(Candidate(0, 1, bright[None, : int(0.08 * len(t) * sr)], sr), t)
    assert "phone-like" not in " ".join(ok.reasons)
    bad = check(Candidate(1, 1, muffled[None, : int(0.08 * len(t) * sr)], sr), t)
    assert not bad.passed and any("phone-like" in r for r in bad.reasons)
    run = check(Candidate(2, 1, bright[None, :], sr), "Hi.")       # 8 s for 3 characters: a runaway
    assert not run.passed and any("runaway" in r for r in run.reasons)


def test_cli_has_design_and_say_design():
    from twelve import cli
    import argparse
    p_help = cli.__doc__
    assert "twelve design" in p_help and "--design" in p_help and "--language German" in p_help


def test_language_rules_follow_recogniser_strength():
    assert check.lang_rules("English") == (0.95, 3) and check.lang_rules("German") == (0.92, 3)
    assert check.lang_rules("Arabic") == (0.80, 4) and check.lang_rules("Swahili") == (0.55, 6)
    assert check.lang_rules("Japanese") == (0.93, 6) and check.lang_rules("Cantonese") == (0.93, 6)
    assert text.lang_code("Cantonese") == "yue" and text.norm_words("海港好靜", "Cantonese") == list("海港好靜")
    for lang in text.MOSS_LANGUAGES:
        floor, run = check.lang_rules(lang)
        assert 0.55 <= floor <= 0.95 and run >= 3
