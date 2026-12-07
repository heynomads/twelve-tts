# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""GPU check for the twelve package: memory, speed, decode equality, and Twelve against the plain model.

  python tests/gpu_check.py prep   --out OUT            5 Hi-Fi TTS readers (CC BY 4.0, test.clean) -> OUT/voices/
  python tests/gpu_check.py run    --out OUT            renders + measurements (GPU)
  python tests/gpu_check.py score  --out OUT            transcribe + voice similarity, in parallel with `run` (CPU)

Modes compared, same voice clip, same text:
  twelve          Twelve().speak(): takes, budgets, greedy stop, checks and redraws
  raw_whole       the model card's example: one generate() call for the whole text, max_new_tokens=4096
  raw_paragraphs  the model card's settings, one call per paragraph, joined
Scoring uses a different, larger recogniser (faster-whisper medium.en, beam 5) than Twelve's own check (small.en),
so Twelve is not graded by the tool it optimised against.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEXTS = Path(__file__).resolve().parent / "long_texts"
MODES = ("twelve", "raw_whole", "raw_paragraphs")
CARD = dict(do_sample=True, audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25, audio_repetition_penalty=1.0)


def jdump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1))


def jappend(p, obj):
    with open(p, "a") as f:
        f.write(json.dumps(obj) + "\n")


def say(out, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(Path(out) / "check.log", "a") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------------------------------------ prep
def cmd_prep(a):
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    out = Path(a.out) / "voices"; out.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files("MikhailT/hifi-tts", repo_type="dataset")
    by, order, cols, f = {}, [], None, ""
    for split in a.splits.split(","):          # clean splits first: their readers come first
        f = [x for x in files if f"data/{split}-" in x][0]
        t = pq.read_table(hf_hub_download("MikhailT/hifi-tts", f, repo_type="dataset"))
        cols = t.column_names
        new = {}
        for r in t.to_pylist():
            new.setdefault(str(r["speaker"]), []).append(r)
        for spk in sorted(new, key=lambda x: (-len(new[x]), x)):
            if spk not in by:
                by[spk] = new[spk]; order.append((spk, split))
    speakers = [spk for spk, _ in order if spk != "6097"][: a.n_voices]
    split_of = dict(order)
    meta = []
    for s in speakers:
        parts, sr0, used = [], None, []
        for r in sorted(by[s], key=lambda r: str(r["file"])):
            w, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            w = w.mean(axis=1) if w.ndim > 1 else w
            if sr0 is None:
                sr0 = sr
            if sr != sr0 or len(w) < 2 * sr:
                continue
            parts.append(w); used.append(str(r["file"]))
            if sum(len(x) for x in parts) >= 15 * sr0:
                break
        gap = np.zeros(int(0.3 * sr0), np.float32)
        ref = np.concatenate([np.concatenate([p, gap]) for p in parts])[: int(20 * sr0)]
        sf.write(out / f"reader_{s}.wav", ref, sr0)
        meta.append({"voice": f"reader_{s}", "speaker": s, "seconds": round(len(ref) / sr0, 1), "clips": used,
                     "source": f"Hi-Fi TTS (NVIDIA, CC BY 4.0) {split_of[s]}"})
    jdump(out / "voices.json", {"columns": cols, "voices": meta})
    print(json.dumps(meta, indent=1))


# ------------------------------------------------------------------------------------------------ run
def _gpu_mem():
    import torch
    return {"allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}


def _raw(tts, text, ref_path, seed):
    """The model card's way: the reference re-encoded on every call, 4096-frame budget, card sampling, native stop.
    (The card passes a path; MOSS then reads it with torchaudio, which needs torchcodec + FFmpeg libraries. We read
    the file with soundfile and encode it on every call instead: the same work, without that dependency.)"""
    import torch
    from twelve import audio as A
    w0, sr0 = A.read(ref_path)
    codes = tts.proc.encode_audios_from_wav([torch.from_numpy(w0)], sr0, n_vq=tts.n_vq)[0]
    msg = tts.proc.build_user_message(text=text, reference=[codes], language="English")
    batch = tts.proc([[msg]], mode="generation")
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    t = time.time()
    with torch.no_grad():
        out = tts.model.generate(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                                 max_new_tokens=4096, **CARD)
    msgs = [m for m in tts.proc.decode(out) if m is not None]
    wav = msgs[0].audio_codes_list[0].float().cpu().numpy() if msgs else np.zeros((2, 0), np.float32)
    secs = wav.shape[-1] / tts.sample_rate
    return wav, time.time() - t, {"chars": len(text), "seconds": round(secs, 2), "frames": int(round(secs * 12.5)),
                                  "hit_cap": int(round(secs * 12.5)) >= 4095,
                                  "s_per_char": round(secs / max(1, len(text)), 4)}


def cmd_run(a):
    import torch
    import transformers
    from twelve import audio as A
    from twelve.engine import Twelve, BASE, BASE_REV
    out = Path(a.out); (out / "renders").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TWELVE_CHECK_THREADS", "8")
    g = torch.cuda.get_device_properties(0)
    jdump(out / "env.json", {"gpu": g.name, "vram_gb": round(g.total_memory / 1e9, 1), "torch": torch.__version__,
                             "transformers": transformers.__version__})
    t = time.time()
    tts = Twelve()
    load_s = time.time() - t
    mem = {"load_seconds": round(load_s, 1), "after_load": _gpu_mem()}
    say(out, f"loaded in {load_s:.0f} s, {mem['after_load']}")

    # 1) the old card example form: hub id + revision (expected to fail on the codec repository)
    try:
        from transformers import AutoProcessor
        p = AutoProcessor.from_pretrained(BASE, revision=BASE_REV, trust_remote_code=True)
        card = {"old_form": "loaded"}; del p
    except Exception as e:
        card = {"old_form": f"FAILED: {type(e).__name__}: {str(e)[:300]}"}
    card["new_form"] = "loaded (the engine uses it)"
    jdump(out / "card_example.json", card); say(out, f"card example: {card['old_form'][:120]}")

    voices = json.loads((out / "voices" / "voices.json").read_text())["voices"]
    texts = {p.stem: p.read_text() for p in sorted(Path(a.texts).glob("*.txt"))}
    modes = a.modes.split(",")
    if a.skip_checks:
        voices_texts_modes(a, tts, out, voices, texts, modes, mem)
        return

    # 2) decode equality on one long take: full-sequence (Twelve) vs the processor's 8-s chunks
    v0 = str(out / "voices" / f"{voices[0]['voice']}.wav")
    ref = tts.reference_codes(v0)
    text0 = texts["lighthouse"].split("\n\n")
    text0 = " ".join(text0[:3])
    batch = tts.proc([[tts.proc.build_user_message(text=text0, reference=[ref], language="English")]], mode="generation")
    torch.manual_seed(7)
    with torch.no_grad():
        codes = tts.model.generate(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                                   max_new_frames=3000, **{**CARD, "text_top_k": 1})
    tok = tts.proc.audio_tokenizer
    res = {}
    for name in ("full", "chunked"):
        fast = tok.decode
        if name == "chunked":
            tok.decode = tok._twelve_orig_decode
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
        w = [m for m in tts.proc.decode(codes) if m is not None][0].audio_codes_list[0].float().cpu().numpy()
        torch.cuda.synchronize()
        res[name] = {"seconds_audio": round(w.shape[-1] / tts.sample_rate, 2), "decode_s": round(time.time() - t, 2),
                     "peak": _gpu_mem(), "wav": w}
        tok.decode = fast
    f_, c_ = res["full"].pop("wav"), res["chunked"].pop("wav")
    n = min(f_.shape[-1], c_.shape[-1])
    diff = f_[..., :n] - c_[..., :n]
    res["same_length"] = f_.shape[-1] == c_.shape[-1]
    res["correlation"] = round(float(np.corrcoef(f_[..., :n].ravel(), c_[..., :n].ravel())[0, 1]), 6)
    res["max_abs_diff"] = round(float(np.max(np.abs(diff))), 6)
    res["snr_db"] = round(float(10 * np.log10(np.sum(f_[..., :n] ** 2) / (np.sum(diff ** 2) + 1e-20))), 1)
    jdump(out / "decode_equality.json", res); say(out, f"decode equality: {res}")
    A.write(out / "renders" / "decode_full.wav", A.loudness(f_, tts.sample_rate), tts.sample_rate)
    A.write(out / "renders" / "decode_chunked.wav", A.loudness(c_, tts.sample_rate), tts.sample_rate)

    voices_texts_modes(a, tts, out, voices, texts, modes, mem)


def voices_texts_modes(a, tts, out, voices, texts, modes, mem):
    """Twelve vs the plain model: every voice x text x mode."""
    import torch
    from twelve import audio as A
    peaks = []
    for vi, v in enumerate(voices):
        vpath = str(out / "voices" / f"{v['voice']}.wav")
        for tname, text in texts.items():
            seed = 1000 + 17 * vi + sum(map(ord, tname)) % 97
            for mode in modes:
                stem = f"{v['voice']}__{tname}__{mode}"
                if (out / "renders" / f"{stem}.wav").exists():
                    continue
                torch.cuda.reset_peak_memory_stats()
                row = {"stem": stem, "voice": v["voice"], "text": tname, "mode": mode, "seed": seed, "ref": vpath}
                if mode in ("twelve", "twelve_short"):
                    r = tts.speak(text, voice=vpath, seed=seed,
                                  max_words_per_take=120 if mode == "twelve_short" else 330)
                    wav, gen_s = r.audio, sum(tk.gen_seconds for tk in r.takes)
                    row["takes"] = [{"attempts": tk.attempts, "passed": tk.passed, "reason": tk.reason,
                                     "recall_small": tk.recall, "seconds": tk.seconds} for tk in r.takes]
                    row["passed"] = r.passed
                else:
                    parts = [text] if mode == "raw_whole" else [p.strip() for p in text.split("\n\n") if p.strip()]
                    wavs, gen_s, calls = [], 0.0, []
                    for p in parts:
                        w, g_s, info = _raw(tts, p, vpath, seed)
                        wavs.append(w); gen_s += g_s; calls.append(info)
                    wav = A.join(wavs, tts.sample_rate, 0.45)
                    row["calls"] = calls
                    row["runaways"] = sum(1 for c in calls if c["s_per_char"] > 0.20)
                    row["cut_at_cap"] = sum(1 for c in calls if c["hit_cap"])
                    row["early_stops"] = sum(1 for c in calls if c["s_per_char"] < 0.025)
                    wav = A.loudness(wav, tts.sample_rate)
                secs = wav.shape[-1] / tts.sample_rate
                row.update({"seconds": round(secs, 1), "gen_s": round(gen_s, 1),
                            "x_realtime": round(secs / max(gen_s, 1e-6), 2), "peak": _gpu_mem()})
                peaks.append(row["peak"]["allocated_gb"])
                A.write(out / "renders" / f"{stem}.wav", wav, tts.sample_rate)
                jappend(out / "renders.jsonl", row)
                say(out, f"{stem}: {secs:.0f} s audio in {gen_s:.0f} s ({row['x_realtime']}x), peak {row['peak']}")
    mem["max_peak_allocated_gb"] = max(peaks) if peaks else None
    jdump(out / "memory.json", mem)
    (out / "RUN_DONE").touch()
    say(out, "RUN_DONE")


# ------------------------------------------------------------------------------------------------ score
def cmd_score(a):
    from twelve import audio as A
    from twelve.check import recall
    from twelve.text import norm_words
    from twelve.screen import Likeness
    from faster_whisper import WhisperModel
    out = Path(a.out)
    try:
        asr = WhisperModel("medium.en", device="cuda", compute_type="float16"); dev = "cuda"
        list(asr.transcribe(np.zeros(16000, np.float32), language="en")[0])     # fail here, not mid-run
    except Exception as e:
        print(f"scorer: GPU whisper unavailable ({type(e).__name__}: {str(e)[:120]}); CPU int8", flush=True)
        asr = WhisperModel("medium.en", device="cpu", compute_type="int8", cpu_threads=16); dev = "cpu"
    try:
        lk = Likeness()
    except Exception as e:
        print(f"scorer: ECAPA unavailable ({type(e).__name__}: {str(e)[:160]}); identity skipped", flush=True)
        lk = None
    texts = {p.stem: p.read_text() for p in Path(a.texts).glob("*.txt")}
    done = set()
    sp = out / "scores.jsonl"
    if sp.exists():
        done = {json.loads(l)["stem"] for l in sp.read_text().splitlines() if l.strip()}
    while True:
        rows = [json.loads(l) for l in (out / "renders.jsonl").read_text().splitlines()] if (out / "renders.jsonl").exists() else []
        todo = [r for r in rows if r["stem"] not in done]
        if not todo and (out / "RUN_DONE").exists():
            break
        if not todo:
            time.sleep(15); continue
        for r in todo:
            wav, sr = A.read(out / "renders" / f"{r['stem']}.wav")
            from scipy.signal import resample_poly
            x = resample_poly(wav.mean(axis=0), 1, 3).astype(np.float32) if sr == 48000 else wav.mean(axis=0)
            segs, _ = asr.transcribe(x, language="en", beam_size=5, vad_filter=False)
            heard = " ".join(s.text for s in segs)
            rc = recall(texts[r["text"]], norm_words(heard))
            ident = {"identity": None, "identity_first30": None, "identity_last30": None}
            if lk is not None:
                refw, rsr = A.read(r["ref"])
                e_ref = lk.embed(refw, rsr)
                n30 = int(30 * sr)
                wins = [round(float(lk.embed(wav[:, i:i + n30], sr) @ e_ref), 3)
                        for i in range(0, max(1, wav.shape[1] - n30 // 2), n30)]
                ident = {"identity": round(float(lk.embed(wav, sr) @ e_ref), 3),
                         "identity_first30": wins[0], "identity_last30": round(float(lk.embed(wav[:, -n30:], sr) @ e_ref), 3),
                         "identity_windows": wins, "identity_min_window": min(wins)}
            s = {"stem": r["stem"], "voice": r["voice"], "text": r["text"], "mode": r["mode"], "asr_device": dev,
                 **rc, **ident, "heard_tail": heard[-160:]}
            jappend(sp, s); done.add(r["stem"])
            print(f"scored {r['stem']}: recall {rc['recall']}, identity {ident['identity']}", flush=True)
    summarize(out)


def _mean(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 3) if v else None


def summarize(out):
    out = Path(out)
    rows = {json.loads(l)["stem"]: json.loads(l) for l in (out / "renders.jsonl").read_text().splitlines()}
    sc = [json.loads(l) for l in (out / "scores.jsonl").read_text().splitlines()]
    summary = {}
    for mode in sorted({x["mode"] for x in sc}, key=lambda m: (m not in MODES, m)):
        s = [x for x in sc if x["mode"] == mode]
        r = [rows[x["stem"]] for x in s]
        if not s:
            continue
        summary[mode] = {
            "renders": len(s),
            "mean_recall": round(float(np.mean([x["recall"] for x in s])), 4),
            "min_recall": min(x["recall"] for x in s),
            "missing_words_total": sum(x["missing_words"] for x in s),
            "renders_below_0.95": sum(1 for x in s if x["recall"] < 0.95),
            "runaways": sum(y.get("runaways", 0) for y in r),
            "early_stops": sum(y.get("early_stops", 0) for y in r),
            "cut_at_cap": sum(y.get("cut_at_cap", 0) for y in r),
            "redraws": sum(sum(t["attempts"] - 1 for t in y.get("takes", [])) for y in r),
            "failed_takes_kept": sum(sum(1 for t in y.get("takes", []) if not t["passed"]) for y in r),
            "mean_identity": _mean([x["identity"] for x in s]),
            "mean_identity_last30": _mean([x["identity_last30"] for x in s]),
            "mean_identity_min_window": _mean([x.get("identity_min_window") for x in s]),
            "mean_seconds": round(float(np.mean([y["seconds"] for y in r])), 1),
            "mean_x_realtime": round(float(np.mean([y["x_realtime"] for y in r])), 2),
            "max_peak_gb": max(y["peak"]["allocated_gb"] for y in r),
        }
    jdump(out / "summary.json", summary)
    print(json.dumps(summary, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "score", "summary"])
    ap.add_argument("--out", default=os.path.expanduser("~/out"))
    ap.add_argument("--n-voices", type=int, default=5)
    ap.add_argument("--splits", default="test.clean,test.other")
    ap.add_argument("--texts", default=str(TEXTS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--skip-checks", action="store_true", help="skip the decode-equality and card-example checks")
    a = ap.parse_args()
    {"prep": cmd_prep, "run": cmd_run, "score": cmd_score, "summary": lambda a: summarize(a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
