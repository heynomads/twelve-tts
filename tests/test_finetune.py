# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""CPU tests for `twelve finetune` (no model, no Whisper download: speech is synthetic tone bursts and the
transcript is given)."""
import json
import os

import numpy as np
import pytest
import soundfile as sf

from twelve import finetune as F

SR = F.SR


def speech(spans, total_s, sr=SR, seed=0):
    """Noise-modulated tones where `spans` (start, end) say a 'word' is spoken, a -70 dB floor elsewhere."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(int(total_s * sr)) * 10 ** (-70 / 20)).astype(np.float32)
    for a, b in spans:
        n = int((b - a) * sr); t = np.arange(n) / sr
        x[int(a * sr): int(a * sr) + n] += (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * rng.random(n))
                                            ).astype(np.float32)
    return x


def W(a, b, word, p=0.99):
    return (a, b, word, p)


def test_group_clips_sentence_gap_comma_and_runon():
    words = [W(0.0, 0.4, " One"), W(0.4, 1.0, " two"), W(1.0, 2.3, " three.")]           # sentence end at 2.3 s
    words += [W(2.6, 3.0, " Four"), W(3.0, 3.4, " five")]                                 # then a 1 s pause
    words += [W(4.4, 5.0, " Six"), W(5.0, 5.4, " seven.")]                                # too short alone
    groups = F.group_clips(words)
    assert groups[0] == [0, 1, 2]
    assert groups[1] == [3, 4]                     # closed by the pause, not by punctuation
    assert groups[2] == [5, 6]
    long = [W(i * 0.5, i * 0.5 + 0.45, " word,") for i in range(30)]                     # a comma every word
    g = F.group_clips(long)
    assert g and (long[g[0][-1]][1] - long[g[0][0]][0]) >= F.COMMA_CUT_S                # cut at a comma after 12 s
    runon = [W(i * 0.5, i * 0.5 + 0.45, " word") for i in range(50)]                     # 25 s, no punctuation
    assert all((runon[r[-1]][1] - runon[r[0]][0]) <= F.MAX_CLIP_S + 0.5 for r in F.group_clips(runon)[:-1])


def test_cuts_land_in_real_pauses_despite_bad_timings():
    # real words: 0.3-2.6 (sentence 1) and 3.1-5.5 (sentence 2); Whisper ends sentence 1 early (2.4), writes a word
    # nobody said into the 0.5 s pause (2.45-2.55, probability 0.04) and starts sentence 2 late (3.2)
    x = speech([(0.3, 1.0), (1.05, 1.8), (1.85, 2.6), (3.1, 3.9), (3.95, 4.7), (4.75, 5.5)], 6.2)
    words = [W(0.3, 1.0, " The"), W(1.05, 1.8, " sea"), W(1.85, 2.4, " sleeps."), W(2.45, 2.55, " So,", 0.04),
             W(3.2, 3.9, " When"), W(3.95, 4.7, " it"), W(4.75, 5.4, " wakes.")]
    cands = F.cut_clips(x, SR, words)
    first = cands[0]
    assert first["text"] == "The sea sleeps."
    assert F.edge_db(first["wav"], SR)[1] < -40, "the cut must be in the pause, after the real end of 'sleeps'"
    assert F.judge(first, SR, "English") == ""
    second = cands[1]
    assert second["text"].startswith("So,") and F.judge(second, SR, "English") == "unsure transcript"
    # without the invented word, the second sentence starts in the pause although Whisper's times are late
    clean = [w for w in words if w[2] != " So,"]
    second = F.cut_clips(x, SR, clean)[1]
    assert second["text"] == "When it wakes." and F.edge_db(second["wav"], SR)[0] < -40
    assert F.judge(second, SR, "English") == ""


def test_edge_rule_ignores_the_recording_start_but_not_a_cut():
    x = speech([(0.0, 2.5)], 2.5)                                  # speech from the first sample to the last
    c = {"wav": x, "text": "one two three four", "prob": 0.99, "min_prob": 0.99, "cut_start": False,
         "cut_end": False}
    assert F.judge(c, SR, "English") == ""
    c["cut_end"] = True
    assert F.judge(c, SR, "English") == "starts or ends inside a word"


def _prepare_with_fake_asr(tmp_path, monkeypatch, n_files=2, sentences=20):
    rec = tmp_path / "rec"; rec.mkdir()
    script = {}
    for f in range(n_files):
        spans, words, t = [], [], 0.5
        for s in range(sentences):
            ws = []
            for k in range(5):                                       # 5 words of 0.5 s, 0.08 s apart
                spans.append((t, t + 0.5)); ws.append(W(t, t + 0.5, f" w{f}{s}{k}" + ("." if k == 4 else "")))
                t += 0.58
            words += ws; t += 0.6                                    # a 0.6 s pause between sentences
        x = speech(spans, t + 0.5, seed=f)
        sf.write(rec / f"r{f}.wav", x, SR, subtype="PCM_16")
        script[f"r{f}.wav"] = words
    calls = iter([script[k] for k in sorted(script)])
    monkeypatch.setattr(F, "_whisper", lambda name, lang, device="auto": (type("M", (), {})(), "fake"))
    monkeypatch.setattr(F, "transcribe_words", lambda model, x16, lang: next(calls))
    return rec


def test_prepare_writes_relative_clips_reference_and_report(tmp_path, monkeypatch):
    rec = _prepare_with_fake_asr(tmp_path, monkeypatch)
    rep = F.prepare([str(rec)], tmp_path / "data", speaker_check=False)
    data = tmp_path / "data"
    rows = [json.loads(line) for line in open(data / "clips.jsonl")]
    assert rows and rep["clips"] == len(rows)
    for r in rows:
        assert not os.path.isabs(r["audio"]) and (data / r["audio"]).exists()       # the folder can be moved
        assert F.MIN_CLIP_S <= r["seconds"] <= F.MAX_CLIP_S
    ref, sr = sf.read(data / "reference.wav")
    assert sr == SR and len(ref) / sr <= F.REF_MAX_S + 1e-6
    from twelve.longrows import longest_zero_run
    assert longest_zero_run(ref) < 0.05 * sr
    assert not (data / "clips" / "_candidates").exists()
    assert rep["passages"] >= 2                                                    # one per file at least


def test_write_rows_and_train_commands_follow_the_recipes(tmp_path, monkeypatch):
    rec = _prepare_with_fake_asr(tmp_path, monkeypatch)
    F.prepare([str(rec)], tmp_path / "data", speaker_check=False)
    moved = tmp_path / "moved"; os.rename(tmp_path / "data", moved)                   # copied to a GPU box
    for recipe in ("standard", "long-form"):
        run = tmp_path / f"run_{recipe}"; run.mkdir()
        rows_path, n = F.write_rows(moved, run, recipe, run / "log")
        rows = [json.loads(line) for line in open(rows_path)]
        assert all(os.path.isabs(r["audio"]) and os.path.exists(r["audio"]) for r in rows)
        assert all(("ref_audio" in r) == (recipe == "long-form") for r in rows)
        assert all("passage" not in r for r in rows)
        prep, sft = F.train_commands("py", "repo", "base", "codec", rows_path, "codes", "out", recipe)
        sft = list(map(str, sft))
        lr = sft[sft.index("--learning-rate") + 1]
        assert lr == ("2.0e-5" if recipe == "standard" else "5e-6")
        assert sft[sft.index("--num-epochs") + 1] == ("3" if recipe == "standard" else "4")
        assert ("--skip-reference-audio-codes" in map(str, prep)) == (recipe == "standard")


def test_finish_makes_the_last_checkpoint_loadable(tmp_path):
    out = tmp_path / "run" / "train"
    for e in (1, 2, 3):
        (out / f"checkpoint-epoch-{e}").mkdir(parents=True)
        (out / f"checkpoint-epoch-{e}" / "config.json").write_text('{"trained": true}')
    base = tmp_path / "base"; base.mkdir()
    for f in ("config.json", "processor_config.json", "tokenizer.json", "modeling_moss_tts.py", "model.safetensors",
              "README.md"):
        (base / f).write_text("base")
    data = tmp_path / "data"; data.mkdir()
    sf.write(data / "reference.wav", np.zeros(SR, np.float32) + 0.01, SR)
    ck = F.finish(out, base, data, "standard", 10)
    assert ck.name == "checkpoint-epoch-3"
    assert (ck / "config.json").read_text() == '{"trained": true}'                 # never overwritten
    for f in ("processor_config.json", "tokenizer.json", "modeling_moss_tts.py", "reference.wav"):
        assert (ck / f).exists()
    assert not (ck / "model.safetensors").exists() and not (ck / "README.md").exists()
    assert (tmp_path / "run" / "model").resolve() == ck.resolve()
    assert json.load(open(ck / "twelve_finetune.json"))["recipe"] == "standard"


def test_train_refuses_without_prepared_data(tmp_path):
    with pytest.raises(SystemExit):
        F.train(tmp_path, dry_run=True)
