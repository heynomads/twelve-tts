# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""twelve: long-form speech in any voice.

  twelve say "Hello there." -v harbor -o hello.wav     a library voice
  twelve say story.txt -v me.wav -o story.mp3          any voice from a 10-30 s clip you may use
  twelve clone me.wav "Any text." -o out.wav           the same, clip first
  twelve say "Hello." -o new.wav                       no voice given: the model invents one
  twelve design "a retired ferry captain, warm and slow"   a voice from a typed description (English, Chinese)
  twelve say story.txt --design "a calm young doctor" -o story.wav   design it and read the whole text in it
  twelve invent -n 4 --language German                 new voices invented in any of the 31 languages, screened
  twelve voices                                        the library and your saved voices, with preview links
  twelve voices save captain invented/voice_2.wav      keep a voice under a name
  twelve screen clip.wav                               music-bleed and likeness screens (public speaker pool)
  twelve finetune prepare recordings/ --out myvoice/   a real clone: 1-3 h of one voice -> training data
  twelve finetune train myvoice/                       fine-tune on one 80 GB GPU (about an hour)
  twelve finetune check myvoice/model                  the fine-tune against a plain 10-s clone
  twelve serve                                         OpenAI-style speech API on http://127.0.0.1:8000
"""
import argparse
import json
import os
import sys
from pathlib import Path

INVENT_TEXT = ("The harbour was quiet that morning. A few boats rocked against the pier, and somewhere a radio "
               "was playing an old song. I stood there for a while, just listening, before I walked on.")


def _read_text(arg):
    if arg == "-":
        return sys.stdin.read()
    p = Path(arg).expanduser()
    if p.suffix.lower() in (".txt", ".md") and p.is_file():
        return p.read_text(encoding="utf-8")
    return arg


def _engine(a):
    from .engine import Twelve
    print("Loading the model (the first run downloads about 9 GB)...", file=sys.stderr, flush=True)
    return Twelve(model=a.model, device=a.device, check_words=not a.no_check, whisper=a.whisper,
                  fast_decode=not a.low_memory)


def _progress(rep):
    status = "ok" if rep.passed else "KEPT BEST, FAILED"
    print(f"  take {rep.index + 1}: {rep.seconds:.1f} s, {rep.attempts} draw(s), {status} ({rep.reason})",
          file=sys.stderr, flush=True)


def _design_voice(a, description):
    """Design a voice for `say --design`: draw, check, keep the best passing candidate next to the output."""
    from . import audio
    from .design import design
    out_dir = Path(a.out).with_suffix("").as_posix() + "_design"
    print(f"Designing a voice: {description!r} ...", file=sys.stderr, flush=True)
    cands, lk = design(description, n=a.design_n, seed=a.seed, language=a.language, out_dir=out_dir,
                       check_words=not a.no_check, device=a.device, on_candidate=_design_progress)
    ok = [c for c in cands if c.passed]
    if not ok:
        raise ValueError(f"none of {len(cands)} designed candidates passed the checks (see {out_dir}); "
                         f"try a persona-style description or more candidates (--design-n)")
    vp = Path(a.out).with_suffix(".voice.wav")
    audio.write(vp, audio.loudness(ok[0].audio, ok[0].sample_rate), ok[0].sample_rate)
    print(f"Designed voice: {vp} (candidate {ok[0].index + 1} of {len(cands)}; keep it by name: "
          f"twelve voices save <name> {vp})", file=sys.stderr)
    return str(vp)


def _design_progress(c):
    tail = "passed" if c.passed else "dropped: " + "; ".join(c.reasons)
    near = f", nearest public speaker {c.likeness['cosine']:.2f}" if c.likeness and "cosine" in c.likeness else ""
    print(f"  candidate {c.index + 1}: {c.seconds:.1f} s, rolloff {c.rolloff_hz / 1000:.1f} kHz{near}, {tail}",
          file=sys.stderr, flush=True)


def cmd_design(a):
    from . import voices
    from .design import design
    cands, lk = design(a.description, n=a.n, seed=a.seed, language=a.language, out_dir=a.out_dir,
                       check_words=not a.no_check, device=a.device, on_candidate=_design_progress)
    ok = [c for c in cands if c.passed]
    report = [{"file": c.path, "passed": c.passed, "reasons": c.reasons, "rolloff_hz": c.rolloff_hz,
               "recall": c.recall, "likeness": c.likeness, "seed": c.seed} for c in cands]
    (Path(a.out_dir) / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if not lk:
        print('Likeness to real speakers was NOT checked (speechbrain could not be loaded).', file=sys.stderr)
    if not ok:
        print(f"None of {len(cands)} candidates passed; try a persona ('a retired ferry captain telling a story') "
              f"or more candidates (-n).", file=sys.stderr)
        return 2
    if a.save:
        v = voices.save(a.save, ok[0].path, description=a.description, source="designed",
                        screen={"rolloff_hz": ok[0].rolloff_hz, "recall": ok[0].recall, "likeness": ok[0].likeness})
        print(f"saved '{v.name}' -> {v.reference}.  Use it:  twelve say story.txt -v {v.name}", file=sys.stderr)
    else:
        print(f"{len(ok)} of {len(cands)} passed; best: {ok[0].path}. Listen, then keep one:  "
              f"twelve voices save <name> {a.out_dir}/design_N.wav", file=sys.stderr)
    return 0


def cmd_say(a, voice=None, text=None):
    if getattr(a, "design", None):
        if voice is not None or a.voice:
            raise ValueError("use either a voice (-v) or --design, not both")
        voice = _design_voice(a, a.design)
    tts = _engine(a)
    text = text if text is not None else _read_text(a.text)
    r = tts.speak(text, voice=voice if voice is not None else a.voice, seed=a.seed, language=a.language,
                  instruction=a.instruction, retries=a.retries, min_recall=a.min_recall,
                  frames_per_char=4.0 if a.slow else 3.2, max_s_per_char=0.27 if a.slow else 0.20,
                  batch=a.batch, on_take=_progress)
    out = r.save(a.out, mono=a.mono)
    for t in r.takes:
        if t.pace_redraw:
            print(f"  take {t.index + 1}: {t.pace_redraw}", file=sys.stderr)
    print(f"{out}: {r.summary()}", file=sys.stderr)
    if r.voice_clip is not None:                     # an invented voice: keep its first take so it can be reused
        from . import audio
        vp = Path(out).with_suffix(".voice.wav")
        audio.write(vp, r.voice_clip, r.sample_rate)
        print(f"The invented voice is in {vp}. Reuse it:  twelve say <text> -v {vp}   or keep it by name:  "
              f"twelve voices save <name> {vp}", file=sys.stderr)
    return 0 if r.passed else 2


def cmd_clone(a):
    return cmd_say(a, voice=a.clip, text=_read_text(a.text))


def cmd_invent(a):
    import random
    from .screen import music_bleed
    detector = None
    import importlib.util                           # the trained music detector, if the [screen] extra is installed;
    if importlib.util.find_spec("panns_inference"):   # never import it here: its import shells out to wget
        from .screen import music_score
        detector = music_score
    from .texts import invent_text
    likeness = None
    try:
        from .screen import Likeness
        likeness = Likeness(device="cpu")
    except Exception:
        print('Likeness to real speakers will NOT be checked (speechbrain could not be loaded).', file=sys.stderr)
    tts = _engine(a)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    a.text = a.text or invent_text(a.language) or INVENT_TEXT
    report = []
    base = a.seed if a.seed is not None else random.randrange(1, 2 ** 31 - 10_000)
    for i in range(a.n):
        seed = base + 97 * i
        r = tts.speak(a.text or INVENT_TEXT, voice=None, seed=seed, language=a.language, instruction=a.instruction,
                      retries=a.retries)
        p = out / f"voice_{i + 1}.wav"
        r.save(p)
        bleed = music_bleed(r.audio, r.sample_rate)
        row = {"file": str(p), "seed": seed, "passed_checks": r.passed, "music_bleed": bleed}
        flagged = bleed["flagged"]
        if detector is not None:
            try:
                row["music_detector"] = detector(r.audio, r.sample_rate,
                                                 device=tts.device if tts.device == "cuda" else "cpu")
                flagged = flagged or row["music_detector"]["flagged"]
            except Exception as e:                   # the pause rule still ran; say the detector did not
                print(f"music detector unavailable ({e}); only the pause rule was checked", file=sys.stderr)
                detector = None
        music = flagged
        if likeness is not None:
            try:
                row["likeness"] = likeness.nearest_public(r.audio, r.sample_rate)
            except Exception as e:
                row["likeness"] = {"error": str(e)[:200]}
        row["usable"] = not music and r.passed and row.get("likeness", {}).get("cosine", 0) < 0.60
        report.append(row)
        flag = ("MUSIC or a tonal hum in the pauses: do not use" if music else "no music bleed found")
        if row.get("likeness", {}).get("cosine", 0) >= 0.60:
            flag = f"TOO CLOSE to a real public speaker ({row['likeness']['cosine']:.2f}): do not use"
        elif not r.passed:
            flag += "; some words were not heard back"
        print(f"{p}: {r.seconds:.1f} s, {flag}", file=sys.stderr, flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    usable = [row["file"] for row in report if row["usable"]]
    print(f"\n{len(usable)} of {a.n} usable. Listen, then keep one:  twelve voices save <name> {out}/voice_N.wav",
          file=sys.stderr)
    return 0


def cmd_voices(a):
    from . import voices
    if a.action == "save":
        if not a.name or not a.clip:
            print("usage: twelve voices save <name> <clip>", file=sys.stderr); return 1
        v = voices.save(a.name, a.clip, description=a.description or "")
        print(f"saved '{v.name}' -> {v.reference}"); return 0
    rows = voices.all_voices()
    if not rows:
        print("No voices yet. Pass any clip with -v clip.wav, or invent one: twelve invent")
        return 0
    for v in rows:
        where = "yours" if v.origin == "local" else "library"
        print(f"{v.name:16s} {where:8s} {v.description}")
        if v.preview_url:
            print(f"{'':16s} preview: {v.preview_url}")
    return 0


def cmd_screen(a):
    from . import audio
    from .screen import music_bleed
    wav, sr = audio.read(a.clip)
    res = {"music_bleed": music_bleed(wav, sr)}
    from .screen import Likeness
    res["likeness"] = Likeness().nearest(wav, sr, a.pool) if a.pool else Likeness().nearest_public(wav, sr)
    print(json.dumps(res, indent=1))
    return 1 if res["music_bleed"]["flagged"] or res.get("likeness", {}).get("cosine", 0) >= 0.70 else 0


def cmd_ft_prepare(a):
    from .finetune import prepare
    prepare(a.recordings, a.out, language=a.language, whisper=a.whisper, max_hours=a.max_hours,
            speaker_check=not a.no_speaker_check, device=a.device)
    return 0


def cmd_ft_train(a):
    from .finetune import train
    train(a.data, run_dir=a.out, recipe=a.recipe, python=a.python, dry_run=a.dry_run)
    return 0


def cmd_ft_check(a):
    from .finetune import check
    check(a.model, voice=a.voice, language=a.language, out_dir=a.out)
    return 0


def cmd_serve(a):
    from .server import run
    run(a)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="twelve", description="Long-form speech in any voice.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def engine_args(q):
        q.add_argument("--model", default=None, help="model id or folder (default: the pinned public base model)")
        q.add_argument("--device", default="auto")
        q.add_argument("--no-check", action="store_true", help="skip the speech-recognition word check")
        q.add_argument("--whisper", default="small.en", help="faster-whisper model for the word check")
        q.add_argument("--low-memory", action="store_true", help="decode audio in 8-s chunks (less GPU memory)")
        q.add_argument("--language", default="English")
        q.add_argument("--instruction", default=None, help="free-text style; it styles, it does not pick the voice")
        q.add_argument("--retries", type=int, default=4, help="redraws per failing take (default 4 = 5 draws)")
        q.add_argument("--batch", type=int, default=None,
                       help="takes per model call (default: 16 on 40 GB+ GPUs, 8 on 20 GB+, 4 below; halved "
                            "automatically on out-of-memory)")
        q.add_argument("--seed", type=int, default=None)

    def say_args(q):
        engine_args(q)
        q.add_argument("-o", "--out", default="out.wav", help=".wav, .flac or .mp3 (mp3 needs ffmpeg)")
        q.add_argument("--min-recall", type=float, default=0.95,
                       help="share of words that must be heard; a skipped phrase (3+ words in a row) or a missing "
                            "'not' or number always fails")
        q.add_argument("--slow", action="store_true", help="a larger length budget for very slow voices")
        q.add_argument("--mono", action="store_true")

    q = sub.add_parser("say", help="speak a text or a .txt file"); q.add_argument("text")
    q.add_argument("-v", "--voice", default=None, help="library voice, saved voice, or a clip path")
    q.add_argument("--design", default=None, help="design the voice from this description first (English/Chinese)")
    q.add_argument("--design-n", type=int, default=8, help="candidates to draw for --design (default 8)")
    say_args(q); q.set_defaults(fn=cmd_say)

    q = sub.add_parser("clone", help="speak in the voice of a clip you have the right to use")
    q.add_argument("clip"); q.add_argument("text"); say_args(q); q.set_defaults(fn=cmd_clone)

    q = sub.add_parser("design", help="a voice from a typed description, checked (English, Chinese)")
    q.add_argument("description"); q.add_argument("-n", type=int, default=8, help="candidates to draw (default 8)")
    q.add_argument("--out-dir", default="designed"); q.add_argument("--save", default=None, metavar="NAME",
                                                                     help="keep the best passing candidate as NAME")
    q.add_argument("--language", default="English"); q.add_argument("--seed", type=int, default=None)
    q.add_argument("--device", default="auto"); q.add_argument("--no-check", action="store_true")
    q.set_defaults(fn=cmd_design)

    q = sub.add_parser("invent", help="draw new voices to audition, in any of the 31 languages")
    q.add_argument("-n", type=int, default=4); q.add_argument("--out-dir", default="invented")
    q.add_argument("--text", default=None); engine_args(q); q.set_defaults(fn=cmd_invent)

    q = sub.add_parser("voices", help="list or save voices")
    q.add_argument("action", nargs="?", default="list", choices=["list", "save"])
    q.add_argument("name", nargs="?"); q.add_argument("clip", nargs="?"); q.add_argument("--description")
    q.set_defaults(fn=cmd_voices)

    q = sub.add_parser("screen", help="music-bleed and likeness screens for a clip")
    q.add_argument("clip"); q.add_argument("--pool", default=None); q.set_defaults(fn=cmd_screen)

    q = sub.add_parser("finetune", help="a real clone: train the model on 1-3 hours of one voice")
    fs = q.add_subparsers(dest="ft", required=True)
    f = fs.add_parser("prepare", help="recordings -> clips, transcripts and a reference clip (any machine)")
    f.add_argument("recordings", nargs="+", help="audio files or folders (wav, flac, mp3, m4a, ...)")
    f.add_argument("--out", required=True, help="folder for the training data")
    f.add_argument("--language", default="English")
    f.add_argument("--whisper", default=None, help="faster-whisper model (default: large-v3 on a GPU, small on CPU)")
    f.add_argument("--max-hours", type=float, default=3.5, help="use at most this much speech (default 3.5)")
    f.add_argument("--no-speaker-check", action="store_true", help="keep clips that sound like another voice")
    f.add_argument("--device", default="auto"); f.set_defaults(fn=cmd_ft_prepare)
    f = fs.add_parser("train", help="fine-tune on the prepared folder (one 80 GB NVIDIA GPU)")
    f.add_argument("data", help="the folder from `twelve finetune prepare`")
    f.add_argument("--out", default=None, help="run folder (default: the data folder)")
    f.add_argument("--recipe", choices=["standard", "long-form"], default="standard",
                   help="standard: the public demo voice's recipe (default); long-form: our production voice's")
    f.add_argument("--python", default=None, help="a Python that already has OpenMOSS's trainer installed")
    f.add_argument("--dry-run", action="store_true", help="write the rows and print the commands, train nothing")
    f.set_defaults(fn=cmd_ft_train)
    f = fs.add_parser("check", help="render test texts: fine-tune vs. the base model cloning the same clip")
    f.add_argument("model", help="the fine-tune folder (<run>/model)")
    f.add_argument("--voice", default=None, help="reference clip (default: the one saved with the fine-tune)")
    f.add_argument("--language", default="English"); f.add_argument("--out", default="finetune_check")
    f.set_defaults(fn=cmd_ft_check)

    q = sub.add_parser("serve", help="OpenAI-style /v1/audio/speech server")
    engine_args(q); q.add_argument("--host", default="127.0.0.1"); q.add_argument("--port", type=int, default=8000)
    q.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (KeyError, FileNotFoundError, ValueError) as e:
        print(f"twelve: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
