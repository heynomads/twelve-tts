# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Trains MOSS-TTS Local v1.5 (OpenMOSS, Apache-2.0) with OpenMOSS's own trainer at a pinned commit; see NOTICE.
"""A real clone: fine-tune the model on one voice (docs/FINETUNE.md).

    twelve finetune prepare recordings/ --out myvoice/      # recordings -> clips, transcripts, reference clip
    twelve finetune train myvoice/                          # one 80 GB NVIDIA GPU, about an hour
    twelve finetune check myvoice/model                     # fine-tune vs. a plain 10-s clone, same texts
    twelve say story.txt --model myvoice/model -v myvoice/reference.wav

A 10-30 s clip gives a clone in seconds. A fine-tune on 1-3 hours of one speaker learns the voice itself: its
timbre, its room, how it reads. Only use a voice you have the right to use: your own, or one whose owner agreed.

prepare: decodes every file (ffmpeg), transcribes it with word timings (faster-whisper; large-v3 on a GPU), cuts
sentence clips of 2-20 s at real pauses (never across a silence of 0.7 s or more: clips with long inner silences
taught a clone to drop random silences into speech), drops unsure transcripts, clipped or very quiet audio and
clips in another voice (ECAPA), and chains the voice's slowest clean clips into a 25-29.5 s reference (it sets the
pace). Nothing here needs a GPU, but transcription is much faster and better on one.

train: the recipe that made the public demo voice (heynomads/twelve-demo-voice) on OpenMOSS's unmodified trainer:
LR 2e-5 constant, 3 epochs, batch 1 x 8, bf16, about 52 minutes and $5 on one rented H100 for 3.5 hours of speech.
`--recipe long-form` is the recipe of our production voice instead (stitched 30-90 s rows joined with room tone,
every row conditioned on the reference, LR 5e-6 cosine, 4 epochs): better long takes in production, not yet re-run
end to end on a public voice.
"""
import gc
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

UPSTREAM = "https://github.com/OpenMOSS/MOSS-TTS.git"
UPSTREAM_COMMIT = "934d6826b084c46a0d033402174d5f8ac4ed2519"
TRAINER = "moss_tts_local_v1.5/finetuning"
SR = 48000                                  # the codec's rate; clips are written as 48 kHz mono 16-bit wav
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".mp4", ".mov", ".aiff", ".aif"}

# Clip rules (docs/FINETUNE.md 2.1-2.5)
MIN_CLIP_S, MAX_CLIP_S = 2.0, 20.0
MAX_GAP_S = 0.7                             # a pause this long between words ends a clip
COMMA_CUT_S = 12.0                          # a sentence still running at 12 s is cut at its next comma
MIN_WORD_PROB = 0.60                        # mean Whisper word probability of a clip
UNSURE_WORD = 0.15                          # a word under this is often one nobody said (Whisper fills pauses)
REF_TARGET_S, REF_MAX_S = 25.0, 29.5
SENT_END = tuple(".!?…。！？")
SOFT_END = tuple(",;:—、，；：")

RECIPES = {
    # the public demo voice (demo/README.md): proven end to end on a public voice
    "standard": dict(lr="2.0e-5", sched="constant", warmup="0", epochs=3, save_every=1, long_rows=False,
                     ref_rows=False, extra=[]),
    # our production voice (docs/FINETUNE.md section 3, finetune/finetune_args.best.json)
    "long-form": dict(lr="5e-6", sched="cosine", warmup="0.05", epochs=4, save_every=2, long_rows=True,
                      ref_rows=True, extra=["--weight-decay", "0.1", "--adam-beta1", "0.9", "--adam-beta2", "0.95",
                                            "--adam-eps", "1e-4", "--max-grad-norm", "1.0"]),
}

RIGHTS = ("Only fine-tune on a voice you have the right to use: your own, or one whose owner agreed in writing.")


def _say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------------- prepare

def find_audio(paths):
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in AUDIO_EXT and q.is_file())
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


def load_audio(path, sr=SR):
    """Mono float32 at `sr`. ffmpeg reads anything; without it, soundfile reads wav/flac/ogg."""
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                            "-f", "f32le", "-"], capture_output=True)
        if r.returncode == 0:
            return np.frombuffer(r.stdout, dtype=np.float32).copy()
        raise RuntimeError(f"ffmpeg could not read {path}: {r.stderr.decode(errors='replace')[-300:]}")
    x, s = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if s != sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(s), sr)
        x = resample_poly(x, sr // g, int(s) // g).astype(np.float32)
    return x


def _to16k(x, sr=SR):
    from scipy.signal import resample_poly
    return resample_poly(x, 1, sr // 16000).astype(np.float32) if sr % 16000 == 0 else x


def _cuda_ct2():
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _whisper(name, language, device="auto"):
    from faster_whisper import WhisperModel
    gpu = device in ("auto", "cuda") and _cuda_ct2()
    if not name:
        name = "large-v3" if gpu else ("small.en" if str(language).lower() == "english" else "small")
        if not gpu:
            _say(f"  no NVIDIA GPU found: transcribing with Whisper {name} on the CPU. The transcripts are what the "
                 "model learns from; on a GPU, large-v3 writes better ones, much faster.")
    if gpu:
        return WhisperModel(name, device="cuda", compute_type="float16"), name
    return WhisperModel(name, device="cpu", compute_type="int8"), name


def transcribe_words(model, x16, language):
    """[(start, end, word, probability)] for the whole file, in seconds."""
    from .text import lang_code
    code = lang_code(language) or None
    if code == "yue" and not str(getattr(model, "_twelve_name", "")).startswith("large-v3"):
        code = "zh"
    segs, _ = model.transcribe(x16, language=code, word_timestamps=True, vad_filter=True, beam_size=5,
                               condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in (s.words or []):
            if w.word.strip():
                words.append((float(w.start), float(w.end), w.word, float(w.probability)))
    return words


def _ends(word, marks):
    w = word.strip().rstrip("\"'”’»)]")
    return bool(w) and w.endswith(marks)


def group_clips(words):
    """Word runs that make good clips: end at a sentence end once 2 s long, at a comma once 12 s long, and at any
    pause of MAX_GAP_S or more. Returns lists of word indices; a run that grows past 20 s is dropped."""
    out, cur = [], []
    for i, w in enumerate(words):
        if cur and w[0] - words[cur[-1]][1] >= MAX_GAP_S:
            out.append(cur); cur = []
        cur.append(i)
        dur = words[cur[-1]][1] - words[cur[0]][0]
        if (_ends(w[2], SENT_END) and dur >= MIN_CLIP_S) or (_ends(w[2], SOFT_END) and dur >= COMMA_CUT_S):
            out.append(cur); cur = []
        elif dur > MAX_CLIP_S:
            cur = []                                # a run-on with no punctuation: no clean place to cut
    if cur:
        out.append(cur)
    return out


def tighten(x, sr, lead_s=0.10, tail_s=0.15, floor_db=40.0):
    """Trim silence beyond lead_s / tail_s around the speech (frames 40 dB under the clip's peak), fade 5 ms."""
    h = max(1, int(0.01 * sr)); n = len(x) // h
    if n < 3:
        return x
    rms = np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(1)) + 1e-9
    loud = np.flatnonzero(20 * np.log10(rms / rms.max()) > -floor_db)
    if not len(loud):
        return x[:0]
    y = x[max(0, loud[0] * h - int(lead_s * sr)): min(len(x), (loud[-1] + 1) * h + int(tail_s * sr))].copy()
    f = min(int(0.005 * sr), len(y) // 2)
    if f > 1:
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        y[:f] *= ramp; y[-f:] *= ramp[::-1]
    from .longrows import strip_zero_edges
    return strip_zero_edges(y)


def clip_text(words, idx):
    t = "".join(words[i][2] for i in idx).strip()
    return re.sub(r"\s+", " ", t)


def find_pause(x, sr, t0, t1, aim, frame_s=0.01, quiet_db=-45.0, min_run_s=0.06):
    """Where to cut between t0 and t1 seconds: the centre of the quiet run (45 dB under the loudest frame nearby,
    at least 60 ms) closest to `aim`; with no quiet run, the quietest 30 ms."""
    a, b = max(0, int(t0 * sr)), min(len(x), int(t1 * sr))
    h = max(1, int(frame_s * sr)); n = (b - a) // h
    if n < 1:
        return aim
    e = (x[a: a + n * h].reshape(n, h) ** 2).mean(1)
    pad = int(0.5 * sr)                                        # the loudness reference: half a second around
    ref = float((x[max(0, a - pad): min(len(x), b + pad)] ** 2).reshape(-1)[:].max()) + 1e-12
    db = 10 * np.log10(e / ref + 1e-12)
    q = np.concatenate([[False], db < quiet_db, [False]])
    d = np.diff(q.astype(np.int8)); st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = [(i, j) for i, j in zip(st, en) if (j - i) * frame_s >= min_run_s]
    if runs:
        i, j = min(runs, key=lambda r: abs(a / sr + (r[0] + r[1]) / 2 * frame_s - aim))
        return a / sr + (i + j) / 2 * frame_s
    if n >= 3:
        e = np.convolve(e, np.ones(3) / 3, mode="same")
    return a / sr + (int(np.argmin(e)) + 0.5) * frame_s


def cut_clips(x, sr, words):
    """Candidate clips of one file, in reading order: dicts with the audio, text, mean and lowest word probability,
    and which edges were cut (a clip edge at the very start or end of the recording was not cut).
    Whisper's word times are off by 0.1-0.3 s, and it sometimes writes a word into a pause that nobody said, so each
    cut goes to the real pause nearest the gap, searched up to the neighbouring word Whisper is sure of (judge()
    then drops any clip that still starts or ends inside a word, or holds a word Whisper doubted)."""
    out, T = [], len(x) / sr
    sure = [i for i, w in enumerate(words) if w[3] >= UNSURE_WORD]
    mid = lambda w: (w[0] + w[1]) / 2
    for run in group_clips(words):
        w0, w1 = words[run[0]], words[run[-1]]
        pw = next((words[i] for i in reversed(sure) if i < run[0]), None)
        nw = next((words[i] for i in sure if i > run[-1]), None)
        s = find_pause(x, sr, (pw[1] - 0.05) if pw else max(0.0, w0[0] - 0.8), mid(w0),
                       aim=((pw[1] + w0[0]) / 2) if pw else w0[0] - 0.1)
        e = find_pause(x, sr, mid(w1), (nw[0] + 0.05) if nw else min(T, w1[1] + 0.8),
                       aim=((w1[1] + nw[0]) / 2) if nw else w1[1] + 0.1)
        if e - s < MIN_CLIP_S:
            continue
        y = tighten(x[int(s * sr): int(e * sr)], sr)
        probs = [words[i][3] for i in run]
        out.append({"wav": y, "text": clip_text(words, run), "prob": float(np.mean(probs)),
                    "min_prob": float(min(probs)), "cut_start": s > 0.02, "cut_end": e < T - 0.02})
    return out


def edge_db(y, sr, win_s=0.03):
    """Energy of the first and last 30 ms against the clip's peak, in dB (speech at an edge = a cut word)."""
    h = max(1, int(win_s * sr)); pk = float(np.max(np.abs(y))) + 1e-9
    f = lambda seg: 20 * np.log10(np.sqrt(np.mean(seg ** 2)) / pk + 1e-9)
    return f(y[:h]), f(y[-h:])


def judge(c, sr, language):
    """'' if the candidate clip is usable, else the reason it is dropped."""
    y, text, prob = c["wav"], c["text"], c["prob"]
    secs = len(y) / sr
    if secs < MIN_CLIP_S:
        return "shorter than 2 s"
    if secs > MAX_CLIP_S:
        return "longer than 20 s"
    from .text import norm_words
    if len(norm_words(text, language)) < 3:
        return "fewer than 3 words"
    if prob < MIN_WORD_PROB or c["min_prob"] < UNSURE_WORD:
        return "unsure transcript"
    if np.mean(np.abs(y) >= 0.999) > 0.001:
        return "clipped (distorted) audio"
    if np.max(np.abs(y)) < 10 ** (-30 / 20):
        return "very quiet"
    a, b = edge_db(y, sr)
    if (c["cut_start"] and a > -30.0) or (c["cut_end"] and b > -30.0):
        return "starts or ends inside a word"
    return ""


def speaker_filter(clips, device="cpu"):
    """ECAPA voiceprint of every clip against the voice's centre (taken from its 70 % most typical clips). Returns
    the similarity per clip and the threshold (0.45, or 0.25 under the median when that is higher)."""
    from .screen import Likeness
    lk = Likeness(device=device)
    E = np.stack([lk.embed(sf.read(c["path"], dtype="float32")[0], SR, max_s=20.0) for c in clips])
    c = E.mean(0); c /= np.linalg.norm(c)
    cos = E @ c
    top = E[np.argsort(-cos)[: max(1, int(0.7 * len(E)))]]
    c = top.mean(0); c /= np.linalg.norm(c)
    cos = E @ c
    thr = max(0.45, float(np.median(cos)) - 0.25)
    return cos, thr


def build_reference(clips, language):
    """The slowest clean clips (>= 4 s, sure transcripts, not slower than 0.6x the voice's median pace) chained with
    room tone to 25-29.5 s. Returns (wav, indices used, words per minute)."""
    from .longrows import crossfade_join, room_tone
    from .text import norm_words
    rate = np.array([len(c["text"]) / c["seconds"] for c in clips])
    med = float(np.median(rate))
    cand = [i for i, c in enumerate(clips) if c["seconds"] >= 4.0 and c["prob"] >= 0.8 and rate[i] >= 0.6 * med]
    if not cand:
        cand = [i for i, c in enumerate(clips) if c["seconds"] >= 3.0] or list(range(len(clips)))
    cand.sort(key=lambda i: rate[i])
    rng = np.random.default_rng(0)
    parts, used, total, last = [], [], 0.0, None
    for i in cand:
        if total >= REF_TARGET_S:
            break
        w = sf.read(clips[i]["path"], dtype="float32")[0]
        if parts:
            parts.append(room_tone(last, SR, 0.4, rng)); total += 0.4
        parts.append(w); used.append(i); total += clips[i]["seconds"]; last = w
    ref = crossfade_join(parts, SR)[: int(REF_MAX_S * SR)]
    words = sum(len(norm_words(clips[i]["text"], language)) for i in used)
    return ref, used, round(words / (len(ref) / SR) * 60, 1)


def prepare(paths, out_dir, language="English", whisper=None, max_hours=3.5, speaker_check=True, device="auto"):
    out = Path(out_dir); tmp = out / "clips" / "_candidates"
    tmp.mkdir(parents=True, exist_ok=True)
    files = find_audio(paths)
    if not files:
        raise SystemExit("no audio files found (wav, flac, mp3, m4a, ogg, opus, ...)")
    _say(RIGHTS)
    model, wname = _whisper(whisper, language, device)
    model._twelve_name = wname
    t0 = time.time()
    clips, dropped, hours_in, seq = [], {}, 0.0, 0
    for fi, f in enumerate(files):
        x = load_audio(f)                           # one file at a time; clips go to disk at once
        hours_in += len(x) / SR / 3600
        words = transcribe_words(model, _to16k(x), language)
        kept = 0
        for c in cut_clips(x, SR, words):
            seq += 1
            why = judge(c, SR, language)
            if why:
                dropped[why] = dropped.get(why, 0) + 1
                continue
            cp = tmp / f"c{seq:07d}.wav"
            sf.write(cp, c["wav"], SR, subtype="PCM_16")
            clips.append({"path": str(cp), "text": c["text"], "prob": round(c["prob"], 3),
                          "seconds": round(len(c["wav"]) / SR, 3),
                          "source": f.name, "file": fi, "seq": seq})
            kept += 1
        del x
        _say(f"  {f.name}: {kept} clips ({time.time() - t0:.0f} s)")
    if not clips:
        raise SystemExit(f"no usable clips. Dropped: {dropped}")
    del model; gc.collect()

    spk = None
    if speaker_check:
        try:
            dev = "cuda" if (device in ("auto", "cuda") and _torch_cuda()) else "cpu"
            cos, thr = speaker_filter(clips, dev)
            spk = {"median_similarity": round(float(np.median(cos)), 3), "threshold": round(thr, 3)}
            keep = []
            for c, v in zip(clips, cos):
                c["speaker_cos"] = round(float(v), 3)
                if v < thr:
                    dropped["another voice"] = dropped.get("another voice", 0) + 1
                else:
                    keep.append(c)
            clips = keep
        except ImportError:
            _say("  speechbrain is not installed: skipping the one-voice check (pip install speechbrain)")

    ref, used, ref_wpm = build_reference(clips, language)
    sf.write(out / "reference.wav", ref, SR, subtype="PCM_16")
    train = [c for i, c in enumerate(clips) if i not in set(used)]      # reference clips are held out
    if sum(c["seconds"] for c in train) > max_hours * 3600:
        cut, total = [], 0.0
        for c in train:                             # keep reading order: the first max_hours of material
            if total + c["seconds"] > max_hours * 3600:
                break
            cut.append(c); total += c["seconds"]
        train = cut

    # passages = runs of clips that were neighbours in the recording (long rows never jump over a dropped clip)
    rows, block, prev = [], 0, None
    for n, c in enumerate(train, 1):
        if prev is None or c["file"] != prev["file"] or c["seq"] != prev["seq"] + 1:
            block += 1
        prev = c
        rel = f"clips/clip_{n:06d}.wav"
        os.replace(c["path"], out / rel)
        rows.append({"id": f"clip_{n:06d}", "audio": rel, "text": c["text"], "language": language,
                     "passage": f"p{block:05d}", "seconds": c["seconds"], "prob": c["prob"],
                     **({"speaker_cos": c["speaker_cos"]} if "speaker_cos" in c else {})})
    shutil.rmtree(tmp, ignore_errors=True)
    with open(out / "clips.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    hours = sum(r["seconds"] for r in rows) / 3600
    secs = [r["seconds"] for r in rows]
    warn = []
    if hours < 1.0:
        warn.append(f"only {hours * 60:.0f} minutes of clips: our fine-tunes used 2.5-3.5 hours; expect a weaker "
                    "voice, or add recordings")
    elif hours < 2.0:
        warn.append(f"{hours:.1f} hours of clips: workable; our fine-tunes used 2.5-3.5 hours")
    if spk and spk["median_similarity"] < 0.6:
        warn.append("the clips do not sound like one clear voice (median similarity "
                    f"{spk['median_similarity']}): check that the recordings hold one speaker")
    report = {"date": str(date.today()), "language": language, "files": len(files),
              "hours_in": round(hours_in, 3), "hours_kept": round(hours, 3), "clips": len(rows),
              "passages": block, "median_clip_s": round(float(np.median(secs)), 2) if secs else 0,
              "dropped": dropped, "speaker": spk,
              "reference": {"seconds": round(len(ref) / SR, 2), "clips": len(used), "wpm": ref_wpm},
              "whisper": wname, "warnings": warn, "seconds": round(time.time() - t0, 1)}
    json.dump(report, open(out / "report.json", "w"), indent=1, ensure_ascii=False)
    _say(f"\n{len(rows)} clips, {hours:.2f} h of speech (from {hours_in:.2f} h of recordings), median clip "
         f"{report['median_clip_s']} s; reference {report['reference']['seconds']} s at {ref_wpm} wpm")
    if dropped:
        _say("dropped: " + ", ".join(f"{v} {k}" for k, v in sorted(dropped.items(), key=lambda kv: -kv[1])))
    for w in warn:
        _say("note: " + w)
    _say(f"next: twelve finetune train {out}   (on a machine with one 80 GB NVIDIA GPU; copy this folder there)")
    return report


def _torch_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# --------------------------------------------------------------------------------------------------------- train

def _run(cmd, log, cwd=None, env=None):
    _say("$ " + " ".join(map(str, cmd)))
    with open(log, "a", encoding="utf-8") as lf:
        lf.write("$ " + " ".join(map(str, cmd)) + "\n"); lf.flush()
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            sys.stdout.write(line); sys.stdout.flush()
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"step failed (exit {rc}); the full log is {log}")


def gpu_info():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        name, mem = r.stdout.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), int(mem.strip())
    except Exception:
        return None, 0


def setup_trainer(home, log, python=None):
    """OpenMOSS's trainer at the pinned commit, in its own environment (as demo/twelve_box.sh does)."""
    home.mkdir(parents=True, exist_ok=True)
    repo = home / "MOSS-TTS"
    if not (repo / ".git").exists():
        _run(["git", "clone", "-q", UPSTREAM, repo], log)
    _run(["git", "-C", repo, "checkout", "-q", UPSTREAM_COMMIT], log)
    if python:
        return python, repo
    venv = home / "venv"; py = venv / "bin" / "python"
    if not (venv / ".twelve_ok").exists():
        uv = shutil.which("uv")
        uvc = [uv] if uv else [sys.executable, "-m", "uv"]
        if not uv:
            _run([sys.executable, "-m", "pip", "install", "-q", "uv"], log)
        _run(uvc + ["venv", "-q", "--python", "3.12", venv], log)
        _run(uvc + ["pip", "install", "-q", "--python", py, "--index-strategy", "unsafe-best-match",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu128",
                    "-e", f"{repo}[torch-runtime,finetune]"], log)
        _run(uvc + ["pip", "install", "-q", "--python", py, "soundfile", "numpy", "huggingface_hub"], log)
        _run([py, "-c", "import torch, accelerate; assert torch.cuda.is_available(), 'no CUDA in the trainer env'; "
                        "print('trainer env ok, torch', torch.__version__)"], log)
        (venv / ".twelve_ok").write_text(UPSTREAM_COMMIT)
    return str(py), repo


def train_commands(py, repo, base_dir, codec_dir, rows, codes, out, recipe):
    r = RECIPES[recipe]
    ft = Path(repo) / TRAINER
    prep = [py, ft / "prepare_data.py", "--model-path", base_dir, "--codec-path", codec_dir,
            "--codec-weight-dtype", "fp32", "--codec-compute-dtype", "bf16", "--device", "auto",
            "--input-jsonl", rows, "--output-jsonl", codes]
    if not r["ref_rows"]:
        prep.append("--skip-reference-audio-codes")
    sft = [py, "-m", "accelerate.commands.launch", "--num_processes", "1", "--mixed_precision", "bf16",
           ft / "sft.py", "--model-path", base_dir, "--codec-path", codec_dir, "--codec-weight-dtype", "fp32",
           "--codec-compute-dtype", "bf16", "--train-jsonl", codes, "--output-dir", out,
           "--per-device-batch-size", "1", "--gradient-accumulation-steps", "8", "--learning-rate", r["lr"],
           "--warmup-ratio", r["warmup"], "--lr-scheduler-type", r["sched"], "--num-epochs", str(r["epochs"]),
           "--mixed-precision", "bf16", "--channelwise-loss-weight", "1,32", "--gradient-checkpointing",
           "--save-every-epochs", str(r["save_every"]), "--seed", "42"] + r["extra"]
    return prep, sft


def write_rows(data, run, recipe, log):
    """rows.jsonl for the upstream preparer: {"id", "audio", "text", "language"} (+ "ref_audio" and stitched long
    rows for the long-form recipe)."""
    r = RECIPES[recipe]
    clips = [json.loads(line) for line in open(data / "clips.jsonl", encoding="utf-8") if line.strip()]
    ref = str((data / "reference.wav").resolve())
    rows = []
    for c in clips:
        audio = c["audio"] if os.path.isabs(c["audio"]) else str((data / c["audio"]).resolve())
        row = {"id": c["id"], "audio": audio, "text": c["text"], "language": c.get("language", "English"),
               "passage": c.get("passage")}
        if r["ref_rows"]:
            row["ref_audio"] = ref
        rows.append(row)
    out = run / "rows.jsonl"
    if r["long_rows"]:
        from .longrows import build, write_mixed
        long_rows, worst, sr = build(rows, run / "long", 30.0, 90.0, seed=0)
        write_mixed(rows, long_rows, out, repeat=2)
        _say(f"  {len(rows)} short rows + {len(long_rows)} long rows x 2 (longest exact-zero run "
             f"{worst / (sr or 1) * 1000:.1f} ms)")
    else:
        with open(out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({k: v for k, v in row.items() if k != "passage"}, ensure_ascii=False) + "\n")
    return out, len(clips)


def finish(out, base_dir, data, recipe, n_clips):
    """The last checkpoint, made loadable by `twelve say --model` (processor files from the base), with the
    reference clip next to it; `<run>/model` points to it."""
    cks = sorted(glob.glob(str(out / "checkpoint-epoch-*")), key=lambda p: int(re.findall(r"\d+$", p)[0]))
    if not cks:
        raise SystemExit(f"training finished without a checkpoint in {out}")
    ck = Path(cks[-1])
    for f in Path(base_dir).iterdir():
        weights = re.match(r"^(model|pytorch_model).*\.(safetensors|bin)(\.index\.json)?$", f.name)
        if f.is_file() and not weights and f.name != "README.md" and not (ck / f.name).exists():
            shutil.copy2(f, ck / f.name)
    shutil.copy2(data / "reference.wav", ck / "reference.wav")
    from .engine import BASE, BASE_REV
    json.dump({"base": BASE, "base_revision": BASE_REV, "trainer": f"{UPSTREAM}@{UPSTREAM_COMMIT}",
               "recipe": recipe, "clips": n_clips, "date": str(date.today())},
              open(ck / "twelve_finetune.json", "w"), indent=1)
    link = out.parent / "model"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(ck, link.parent))
    return ck


def train(data_dir, run_dir=None, recipe="standard", python=None, dry_run=False, home=None):
    data = Path(data_dir).resolve()
    if not (data / "clips.jsonl").exists() or not (data / "reference.wav").exists():
        raise SystemExit(f"{data} has no clips.jsonl / reference.wav: run `twelve finetune prepare` first")
    run = Path(run_dir).resolve() if run_dir else data
    run.mkdir(parents=True, exist_ok=True)
    log = run / "train.log"
    home = Path(home or os.path.join(os.path.expanduser(os.environ.get("TWELVE_HOME", "~/.twelve")), "finetune"))
    name, mem = gpu_info()
    if not dry_run:
        if not name:
            raise SystemExit("training needs an NVIDIA GPU (nvidia-smi found none). Rent one 80 GB card (H100 or "
                             "A100-80GB): about an hour and $3-6 for 3.5 hours of speech. Copy this folder there "
                             "and run the same command.")
        _say(f"GPU: {name}, {mem / 1024:.0f} GB")
        if mem < 70000:
            _say("note: tested on one 80 GB GPU (H100); a smaller card may run out of memory, and the long-form "
                 "recipe's 90-s rows need the most")
    from huggingface_hub import snapshot_download
    from .engine import BASE, BASE_REV, CODEC, CODEC_REV
    if dry_run:
        base_dir, codec_dir, py, repo = f"<{BASE}@{BASE_REV[:8]}>", f"<{CODEC}>", python or "<venv>/bin/python", \
            home / "MOSS-TTS"
    else:
        py, repo = setup_trainer(home, log, python)
        base_dir = snapshot_download(BASE, revision=BASE_REV)
        codec_dir = snapshot_download(CODEC, revision=CODEC_REV)
    rows, n = write_rows(data, run, recipe, log)
    out = run / "train"
    prep, sft = train_commands(py, repo, base_dir, codec_dir, rows, run / "train_codes.jsonl", out, recipe)
    r = RECIPES[recipe]
    steps = int(np.ceil(sum(1 for _ in open(rows)) / 8)) * r["epochs"]
    _say(f"recipe {recipe}: {n} clips, about {steps} optimizer steps (an H100 did about 1.9 s a step)")
    if dry_run:
        for c in (prep, sft):
            _say("$ " + " ".join(map(str, c)))
        return None
    if not (run / "train_codes.jsonl").exists():
        _run(prep, log, cwd=repo)
    _run(sft, log, cwd=repo)
    ck = finish(out, base_dir, data, recipe, n)
    _say(f"\ndone: {ck}\ntry it:  twelve finetune check {run / 'model'}\n"
         f"         twelve say story.txt --model {run / 'model'} -v {run / 'model' / 'reference.wav'}")
    return ck


# --------------------------------------------------------------------------------------------------------- check

CHECK_TEXTS = [
    ("story", "The storm had passed by the time we reached the harbour. The boats were still rocking, and somewhere "
              "behind the sea wall a radio was playing an old song. Nobody said a word for a while."),
    ("explainer", "Here is how it works. You write the text, choose a voice, and the tool reads it to the end. "
                  "Every part is checked, and anything that sounds wrong is read again."),
    ("question", "Did you really think it would be that easy? Most people never ask the second question, and that "
                 "is exactly where the interesting part begins."),
]


def check(model_dir, voice=None, language="English", out_dir="finetune_check", seed=7):
    """The same texts three ways: fine-tune with its reference, fine-tune without, and the base model cloning the
    same reference (what the fine-tune has to beat). Prints words heard and voice similarity to the reference."""
    from .engine import Twelve
    from .texts import invent_text
    model_dir = str(Path(model_dir).resolve())
    voice = voice or os.path.join(model_dir, "reference.wav")
    if not os.path.exists(voice):
        raise SystemExit(f"no reference clip: pass --voice (looked for {voice})")
    texts = CHECK_TEXTS if str(language).lower() == "english" else [("passage", invent_text(language))]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, model, v in (("finetune_ref", model_dir, voice), ("finetune_noref", model_dir, None),
                            ("base_clone", None, voice)):
        tts = Twelve(model=model)
        for name, text in texts:
            r = tts.speak(text, voice=v, language=language, seed=seed)
            p = out / f"{label}_{name}.wav"
            r.save(str(p))
            rec = [t.recall for t in r.takes if t.recall is not None]
            rows.append({"variant": label, "text": name, "file": str(p), "seconds": round(r.seconds, 1),
                         "passed": r.passed, "min_recall": round(min(rec), 3) if rec else None})
        del tts; gc.collect()
        if _torch_cuda():
            import torch
            torch.cuda.empty_cache()
    try:
        from . import audio as A
        from .screen import Likeness
        lk = Likeness(device="cpu")
        rw, rsr = A.read(voice)
        e_ref = lk.embed(rw, rsr)
        for row in rows:
            w, s = A.read(row["file"])
            row["voice_match"] = round(float(lk.embed(w, s) @ e_ref), 3)
    except ImportError:
        pass
    json.dump(rows, open(out / "check.json", "w"), indent=1)
    _say(f"\n{'variant':16} {'text':10} {'s':>6} {'words':>6} {'voice':>6}")
    for row in rows:
        _say(f"{row['variant']:16} {row['text']:10} {row['seconds']:6.1f} {row['min_recall'] or 0:6.3f} "
             f"{row.get('voice_match', 0):6.3f}{'' if row['passed'] else '  (a take did not pass)'}")
    _say(f"\nlisten: {out}/  The fine-tune should sound more like the voice than base_clone does, with its "
         "reference and without. 'voice' is ECAPA similarity to the reference clip (1.0 = identical).")
    return rows
