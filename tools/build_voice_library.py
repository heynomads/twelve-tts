# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Build the Twelve voice library: voices invented from scratch on the base model, screened, kept with previews.

  python tools/build_voice_library.py pool   --pool POOL                    public reference speakers (CC BY 4.0)
  python tools/build_voice_library.py invent --lib LIB --pool POOL --n 160  draw, screen, lock-in check
  python tools/build_voice_library.py rescreen --lib LIB                    re-run screens after a screen changes
  python tools/build_voice_library.py select --lib LIB --keep 20            pick a varied set, name it, write the
                                                                            dataset folder (voices.json + README)
Pipeline per candidate (docs/VOICE_CREATION.md):
  1. invent: no reference clip; the model draws a new speaker (optionally styled by a short instruction)
  2. checks: Twelve's length and word checks on the take
  3. memorisation: music-bleed screen on the take (re-implemented, see twelve/screen.py)
  4. likeness: ECAPA cosine to the nearest of the pool's speakers; >= 0.60 is dropped (the stricter internal rule;
     0.55-0.60 is kept and flagged for listening), and near-duplicates among candidates (>= 0.86) are dropped
  5. lock-in: a second text rendered WITH the take as the reference must sound like it (ECAPA >= 0.70);
     that rendering becomes the preview
No screen proves a voice belongs to no one; the report records what was checked, against how many speakers.
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np

INVENT_TEXT = ("The harbour was quiet that morning. A few boats rocked against the pier, and somewhere a radio was "
               "playing an old song. I stood there for a while, just listening, before I walked on.")
PREVIEW_TEXT = ("Hello, and welcome. I can read you a story, explain a tricky idea, or simply keep you company. "
                "Just give me the words, and I will take it from there.")
STYLES = ["", "A warm, calm voice.", "A bright, lively voice.", "A deep, steady voice.", "A soft, gentle voice.",
          "A clear, confident voice.", "A friendly, relaxed voice.", "A mature, thoughtful voice."]
# Plain words, no people's names, nothing used for internal voices.
NAMES = ["harbor", "cedar", "ember", "quill", "slate", "meadow", "linden", "sable", "juniper", "flint", "birch",
         "cove", "dune", "fern", "glen", "hazel", "iris", "jade", "kestrel", "lark", "nova", "opal", "reed", "sage",
         "tide", "vale", "willow", "yarrow", "zephyr", "onyx", "cobalt", "coral", "maple", "rowan", "sorrel",
         "thistle", "umber", "wick", "aspen", "basil"]
POOL_SPLITS = ["dev.clean", "test.clean", "dev.other", "test.other", "train.clean.100", "train.clean.360",
               "train.other.500"]


def log(lib, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(Path(lib) / "build.log", "a") as f:
        f.write(line + "\n")


def median_f0(wav, sr):
    """Median F0 (Hz) of voiced frames (FFT autocorrelation at 16 kHz); enough to sort voices from low to high."""
    from math import gcd
    from scipy.signal import resample_poly
    x = np.asarray(wav, dtype=np.float64)
    x = x.mean(axis=0) if x.ndim == 2 else x
    g = gcd(int(sr), 16000)
    x = resample_poly(x, 16000 // g, int(sr) // g)
    n, hop, lo, hi = 640, 160, 16000 // 400, 16000 // 60          # 40-ms frames, 60-400 Hz
    loud = 0.1 * np.sqrt(np.mean(x ** 2)) * 3
    f0 = []
    for i in range(0, len(x) - n, hop):
        fr = x[i:i + n] - x[i:i + n].mean()
        if np.sqrt(np.mean(fr ** 2)) < loud:
            continue
        spec = np.fft.rfft(fr * np.hanning(n), 2 * n)
        ac = np.fft.irfft(np.abs(spec) ** 2)[: hi + 1]
        if ac[0] <= 0:
            continue
        r = ac[lo:hi + 1] / ac[0]
        k = int(np.argmax(r))
        if r[k] > 0.45:
            f0.append(16000 / (k + lo))
    return float(np.median(f0)) if f0 else 0.0


# ------------------------------------------------------------------------------------------------ pool
def _drop(p):
    """Delete a downloaded shard AND its Hugging Face cache blob (unlinking the snapshot symlink alone keeps the blob
    and fills the disk on a large pool)."""
    import os
    real = os.path.realpath(p)
    Path(p).unlink(missing_ok=True)
    if os.path.exists(real):
        os.remove(real)


def _pool_from_parquet(pool, repo, files, prefix, spk_col="speaker_id", revision=None, max_clips=3, min_s=3.0):
    """Up to max_clips clips (>= min_s s) per speaker from each parquet shard, concatenated as POOL/<prefix>_<spk>.wav.
    A speaker already in the pool is skipped."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    for f in files:
        try:
            if f.startswith("http"):                  # a Hub API link (e.g. the parquet conversion): follow it
                import urllib.request
                p = str(pool.parent / "_download.parquet")
                urllib.request.urlretrieve(f, p)
            else:
                p = hf_hub_download(repo, f, repo_type="dataset", revision=revision)
        except Exception as e:
            print(f"{f}: download failed ({str(e)[:120]})", flush=True)
            continue
        t = pq.read_table(p, columns=[spk_col, "audio"])
        seen = {}
        for spk, au in zip(t.column(spk_col).to_pylist(), t.column("audio").to_pylist()):
            if spk is None or au is None or (pool / f"{prefix}_{spk}.wav").exists() or len(seen.get(spk, [])) >= max_clips:
                continue
            try:
                w, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
            except Exception:
                continue
            w = w.mean(axis=1) if w.ndim == 2 else w
            if len(w) >= min_s * sr:
                seen.setdefault(spk, []).append((w, sr))
        for spk, parts in seen.items():
            sr0 = parts[0][1]
            sf.write(pool / f"{prefix}_{spk}.wav", np.concatenate([x[0] for x in parts if x[1] == sr0]), sr0)
        del t
        _drop(p)
        print(f"{repo} {f}: +{len(seen)}; pool now {len(list(pool.glob('*.wav')))}", flush=True)


def cmd_pool_mls_eng(a):
    """Multilingual LibriSpeech English (parler-tts/mls_eng, CC BY 4.0; LibriVox readers): dev, test and the first
    --mls-eng-shards train shards, as POOL/mlseng_<spk>.wav."""
    from huggingface_hub import HfApi
    pool = Path(a.pool); pool.mkdir(parents=True, exist_ok=True)
    files = sorted(HfApi().list_repo_files("parler-tts/mls_eng", repo_type="dataset"))
    sel = [f for f in files if f.startswith(("data/dev-", "data/test-"))]
    sel += [f for f in files if f.startswith("data/train-")][a.mls_eng_start::a.mls_eng_stride][: a.mls_eng_shards]
    _pool_from_parquet(pool, "parler-tts/mls_eng", sel, "mlseng")
    print(f"POOL_MLS_ENG_DONE {len(list(pool.glob('*.wav')))} speakers", flush=True)


def cmd_pool_vox(a):
    """VoxPopuli (facebook/voxpopuli, CC0; European Parliament speakers, 16 languages), from the Hub's parquet
    conversion, as POOL/vox_<lang>_<spk>.wav."""
    import json as _json
    import urllib.request
    pool = Path(a.pool); pool.mkdir(parents=True, exist_ok=True)
    idx = _json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/facebook/voxpopuli/parquet"))
    for lang in a.vox.split(","):
        sp = idx.get(lang, {})
        urls = sp.get("test", []) + sp.get("validation", []) + sp.get("train", [])[: a.vox_files]
        _pool_from_parquet(pool, "facebook/voxpopuli", urls, f"vox_{lang}")
    print(f"POOL_VOX_DONE {len(list(pool.glob('*.wav')))} speakers", flush=True)


def cmd_pool(a):
    """2 clips per speaker from LibriTTS-R (CC BY 4.0) splits, concatenated to about 12 s, as POOL/<split>_<spk>.wav."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    pool = Path(a.pool); pool.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files("mythicinfinity/libritts_r", repo_type="dataset")
    n = 0
    for split in a.splits.split(","):
        for f in sorted(x for x in files if x.startswith(f"data/{split}/")):
            p = hf_hub_download("mythicinfinity/libritts_r", f, repo_type="dataset")
            t = pq.read_table(p, columns=["speaker_id", "audio"])
            seen = {}
            for spk, au in zip(t.column("speaker_id").to_pylist(), t.column("audio").to_pylist()):
                if (pool / f"libritts_{spk}.wav").exists() or len(seen.get(spk, [])) >= 3:
                    continue
                w, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
                if len(w) >= 3 * sr:
                    seen.setdefault(spk, []).append((w, sr))
            for spk, parts in seen.items():                   # up to 3 clips (about 10-30 s) per speaker
                sr0 = parts[0][1]
                sf.write(pool / f"libritts_{spk}.wav", np.concatenate([x[0] for x in parts if x[1] == sr0]), sr0)
                n += 1
            _drop(p)
            print(f"{f}: pool now {len(list(pool.glob('*.wav')))} speakers", flush=True)
    print(f"POOL_DONE {len(list(pool.glob('*.wav')))} speakers", flush=True)


def cmd_pool_mls(a):
    """Up to 3 clips per speaker from the Multilingual LibriSpeech test splits (CC BY 4.0) of the given languages,
    as POOL/mls_<language>_<spk>.wav: public speakers of other languages for the likeness screen."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    pool = Path(a.pool); pool.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files("facebook/multilingual_librispeech", repo_type="dataset")
    for lang in a.mls.split(","):
        shards = sorted(x for x in files if x.startswith((f"{lang}/test-", f"{lang}/dev-")))
        shards += sorted(x for x in files if x.startswith(f"{lang}/train-"))[: a.mls_train_shards]
        for f in shards:
            p = hf_hub_download("facebook/multilingual_librispeech", f, repo_type="dataset")
            t = pq.read_table(p, columns=["speaker_id", "audio"])
            seen = {}
            for spk, au in zip(t.column("speaker_id").to_pylist(), t.column("audio").to_pylist()):
                if len(seen.get(spk, [])) >= 3:
                    continue
                w, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
                if len(w) >= 3 * sr:
                    seen.setdefault(spk, []).append((w, sr))
            for spk, parts in seen.items():
                if (pool / f"mls_{lang}_{spk}.wav").exists():
                    continue
                sr0 = parts[0][1]
                sf.write(pool / f"mls_{lang}_{spk}.wav", np.concatenate([x[0] for x in parts if x[1] == sr0]), sr0)
            _drop(p)
            print(f"{f}: {len(seen)} speakers; pool now {len(list(pool.glob('*.wav')))}", flush=True)
    print(f"POOL_MLS_DONE {len(list(pool.glob('*.wav')))} speakers", flush=True)


def cmd_export_pool(a):
    """ECAPA embeddings of every pool speaker as one small file for twelve.screen.Likeness.nearest_public:
    names + float16 embeddings, no audio (likeness_pool/ecapa_public.npz in the library dataset)."""
    from twelve.screen import Likeness
    lk = Likeness(device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    files, emb = lk.pool(a.pool)
    names = np.array([Path(f).stem for f in files])
    out = Path(a.lib) / "likeness_pool"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ecapa_public.npz", names=names, emb=emb.astype(np.float16))
    by = {}
    for n in names:
        k = ("libritts_r" if n.startswith("libritts_") else "mls_english" if n.startswith("mlseng_")
             else n.rsplit("_", 1)[0])
        by[k] = by.get(k, 0) + 1
    (out / "README.txt").write_text(
        "ECAPA-TDNN speaker embeddings (speechbrain/spkrec-ecapa-voxceleb) of public reference speakers, one per "
        "speaker, for Twelve's likeness screen. No audio. Sources (CC BY 4.0): LibriTTS-R (Zen et al. 2019 / Koizumi "
        "et al. 2023), Multilingual LibriSpeech incl. English (Pratap et al. 2020) and VoxPopuli (CC0, Wang et al. 2021).\n" + json.dumps(by, indent=1) + "\n")
    print(f"EXPORT_POOL_DONE {len(names)} speakers {by}", flush=True)


# ------------------------------------------------------------------------------------------------ invent
def cmd_invent(a):
    from twelve.engine import Twelve
    from twelve.screen import Likeness
    lib = Path(a.lib); (lib / "candidates").mkdir(parents=True, exist_ok=True)
    tts = Twelve()
    lk = Likeness(device="cuda")
    pool_files, pool_emb = lk.pool(a.pool)
    log(lib, f"pool: {len(pool_files)} public speakers")
    rows_p = lib / "candidates.jsonl"
    done = {json.loads(l)["id"] for l in rows_p.read_text().splitlines()} if rows_p.exists() else set()
    kept_emb = [np.array(json.loads(l)["emb"]) for l in rows_p.read_text().splitlines()
                if json.loads(l).get("ok")] if rows_p.exists() else []
    for i in range(a.n):
        cid = f"c{i:04d}"
        if cid in done:
            continue
        seed, style = a.seed + 7919 * i, STYLES[i % len(STYLES)]
        row = draw_and_screen(tts, lk, pool_files, pool_emb, kept_emb, lib / "candidates", cid, seed, style)
        with open(rows_p, "a") as f:
            f.write(json.dumps(row) + "\n")
    log(lib, "INVENT_DONE")


def draw_and_screen(tts, lk, pool_files, pool_emb, kept_emb, outdir, cid, seed, style):
    """One invented take (no reference clip) through every screen; on a pass, the lock-in rendering is the preview.
    Writes <cid>.wav (+ <cid>_preview.wav) to outdir, appends the embedding to kept_emb on a pass, returns the row."""
    from twelve import audio as A
    from twelve.screen import music_bleed, music_score
    lib = outdir.parent
    row = {"id": cid, "seed": seed, "style": style, "ok": False}
    r = tts.speak(INVENT_TEXT, voice=None, seed=seed, instruction=style or None, retries=1)
    take = outdir / f"{cid}.wav"
    A.write(take, r.audio, r.sample_rate)
    row["checks_passed"] = r.passed
    bleed = music_bleed(r.audio, r.sample_rate)
    row["music_bleed"] = bleed
    row["music_detector"] = music_score(r.audio, r.sample_rate)
    e = lk.embed(r.audio, r.sample_rate)
    sims = pool_emb @ e if len(pool_files) else np.zeros(0)
    j = int(np.argmax(sims)) if len(sims) else -1
    row["likeness"] = {"nearest": Path(pool_files[j]).stem if j >= 0 else None,
                       "cosine": round(float(sims[j]), 3) if j >= 0 else None, "pool_size": len(pool_files)}
    dup = max((float(e @ k) for k in kept_emb), default=0.0)
    row["max_sim_to_kept"] = round(dup, 3)
    row["f0_hz"] = round(median_f0(r.audio, r.sample_rate), 1)
    why = []
    if not r.passed:
        why.append("checks")
    if bleed["flagged"] or row["music_detector"]["flagged"]:
        why.append("music bleed")
    if row["likeness"]["cosine"] is not None and row["likeness"]["cosine"] >= 0.60:
        why.append("likeness")
    if dup >= 0.86:
        why.append("duplicate")
    if not why:                                           # lock-in: does the take work as a reference?
        p = tts.speak(PREVIEW_TEXT, voice=str(take), seed=seed + 1)
        A.write(outdir / f"{cid}_preview.wav", p.audio, p.sample_rate)
        lock = float(lk.embed(p.audio, p.sample_rate) @ e)
        row["lock_in"] = round(lock, 3)
        row["preview_passed"] = p.passed
        if lock < 0.70 or not p.passed:
            why.append("lock-in")
    row["ok"] = not why
    row["rejected_for"] = why
    row["emb"] = [round(float(x), 5) for x in e]
    if row["ok"]:
        kept_emb.append(e)
    log(lib, f"{cid} f0 {row['f0_hz']} Hz, likeness {row['likeness']['cosine']}, "
             f"music {row['music_detector']['music_max']}, "
             f"{'OK lock-in ' + str(row.get('lock_in')) if row['ok'] else 'rejected: ' + ', '.join(why)}")
    return row


def cmd_regen(a):
    """Redraw chosen candidates by their seed and style (27 Nov: the first build kept only the scores of the takes,
    not the audio) and put every redraw through all screens again. --ids-file: JSON {"redraw": [{id, seed, style,
    emb}], "kept_emb": [[...]]}; kept_emb are voices already chosen elsewhere (for the duplicate screen).
    Output: LIB/regen/<id>.wav, <id>_preview.wav, regen.jsonl (with same_voice_as_first_draw)."""
    from twelve.engine import Twelve
    from twelve.screen import Likeness
    lib = Path(a.lib); out = lib / "regen"; out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.ids_file).read_text())
    tts, lk = Twelve(), Likeness(device="cuda")
    pool_files, pool_emb = lk.pool(a.pool)
    log(lib, f"regen: {len(spec['redraw'])} redraws; pool {len(pool_files)} public speakers")
    kept_emb = [np.array(k) for k in spec.get("kept_emb", [])]
    for c in spec["redraw"]:
        row = draw_and_screen(tts, lk, pool_files, pool_emb, kept_emb, out, c["id"], c["seed"], c["style"])
        row["same_voice_as_first_draw"] = round(float(np.array(row["emb"]) @ np.array(c["emb"])), 3)
        with open(out / "regen.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        log(lib, f"{c['id']} same voice as the first draw: {row['same_voice_as_first_draw']}")
    log(lib, "REGEN_DONE")


def cmd_rescreen(a):
    """Re-run the screens on saved candidate takes after a screen changes (27 Nov: music-bleed version 2).
    Duplicates are re-decided in candidate order; voices that newly pass get their lock-in rendering."""
    import shutil
    from twelve import audio as A
    from twelve.screen import Likeness, music_bleed, music_score
    lib = Path(a.lib)
    src = lib / "candidates.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines()]
    backup = lib / f"candidates_before_rescreen_{time.strftime('%H%M%S')}.jsonl"
    shutil.copyfile(src, backup)
    tts, lk, kept = None, Likeness(device="cuda"), []
    for r in sorted(rows, key=lambda r: r["id"]):
        take = lib / "candidates" / f"{r['id']}.wav"
        w, sr = A.read(take)
        r["music_bleed"] = music_bleed(w, sr)
        r["music_detector"] = music_score(w, sr)
        e = np.array(r["emb"])
        why = []
        if not r.get("checks_passed"):
            why.append("checks")
        if r["music_bleed"]["flagged"] or r["music_detector"]["flagged"]:
            why.append("music bleed")
        if r["likeness"]["cosine"] is not None and r["likeness"]["cosine"] >= 0.60:
            why.append("likeness")
        r["max_sim_to_kept"] = round(max((float(e @ k) for k in kept), default=0.0), 3)
        if r["max_sim_to_kept"] >= 0.86:
            why.append("duplicate")
        if not why:
            if "lock_in" not in r:
                if tts is None:
                    from twelve.engine import Twelve
                    tts = Twelve()
                p = tts.speak(PREVIEW_TEXT, voice=str(take), seed=r["seed"] + 1)
                A.write(lib / "candidates" / f"{r['id']}_preview.wav", p.audio, p.sample_rate)
                pe = lk.embed(p.audio, p.sample_rate)
                r["lock_in"], r["preview_passed"] = round(float(pe @ e), 3), p.passed
            if r["lock_in"] < 0.70 or not r.get("preview_passed", False):
                why.append("lock-in")
        r["ok"], r["rejected_for"] = not why, why
        if r["ok"]:
            kept.append(e)
        log(lib, f"rescreen {r['id']}: music {r['music_detector']['music_max']}, tonal {r['music_bleed']['tonal_share']}, "
                 f"{'OK' if r['ok'] else 'rejected: ' + ', '.join(why)}")
    src.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["id"])))
    log(lib, f"RESCREEN_DONE: {sum(r['ok'] for r in rows)} of {len(rows)} pass (backup {backup.name})")


# ------------------------------------------------------------------------------------------------ select
SPLIT_HZ = 150          # below: lower voices, at or above: higher voices; the library takes half of each


def pitch_word(f0):
    return "deep" if f0 < 95 else "low" if f0 < 125 else "middle" if f0 < 165 else "higher" if f0 < 200 else "high"


def pace_wps(wav, sr, words):
    """Words per second between the first and the last frame within 35 dB of the loudest frame (20-ms frames)."""
    x = np.asarray(wav[0] if np.ndim(wav) == 2 else wav, dtype=np.float64)
    n = sr // 50
    db = 20 * np.log10(np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1)) + 1e-9)
    act = np.where(db > db.max() - 35)[0]
    return words / max((act[-1] - act[0] + 1) / 50, 0.5) if len(act) else 0.0


def _score(r):
    lk = r["likeness"]["cosine"] or 0
    return r.get("lock_in", 0) - 0.5 * lk - (1.0 if lk >= 0.55 else 0.0)   # 0.55-0.60 passes, but is a last resort


def _spread(rs, n, chosen_emb):
    """n voices from rows sorted by pitch: contiguous pitch bands, the best-scoring non-duplicate of each band."""
    out = []
    if n <= 0 or not rs:
        return out
    edges = [round(i * len(rs) / n) for i in range(n + 1)]
    for b0, b1 in zip(edges, edges[1:]):
        for r in sorted(rs[b0:b1], key=_score, reverse=True):
            e = np.array(r["emb"])
            if all(float(e @ k) < 0.86 for k in chosen_emb):
                out.append(r); chosen_emb.append(e)
                break
    return out


def _files(row_file, rid):
    d = Path(row_file).parent / ("candidates" if Path(row_file).name == "candidates.jsonl" else "")
    prev = d / f"{rid}_preview.mp3"
    return d / f"{rid}.wav", prev if prev.exists() else d / f"{rid}_preview.wav"


def cmd_select(a):
    """Pick a varied set: half lower voices (< SPLIT_HZ), half higher, each half spread across its pitch range.
    Rows come from one or more row files; a row is eligible only when its take and preview are on disk next to it
    (candidates/<id>.wav for candidates.jsonl, <id>.wav beside any other row file). Later files win for one id.
    Descriptions are measured (pitch from the take, pace from the preview), never the style hint."""
    import shutil
    from twelve import audio as A
    lib = Path(a.lib)
    files = [Path(p) for p in a.rows.split(",")] if a.rows else [lib / "candidates.jsonl"]
    by_id = {}
    for f in files:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            take, prev = _files(f, r["id"])
            if r["ok"] and take.exists() and prev.exists() and 60 <= r["f0_hz"] < 300:
                r["_take"], r["_prev"] = take, prev
                by_id[r["id"]] = r
    ok = sorted(by_id.values(), key=lambda r: r["f0_hz"])
    low = [r for r in ok if r["f0_hz"] < SPLIT_HZ]
    high = [r for r in ok if r["f0_hz"] >= SPLIT_HZ]
    n_high = min(len(high), a.keep // 2)
    n_low = min(len(low), a.keep - n_high)
    n_high = min(len(high), a.keep - n_low)
    emb = []
    chosen = sorted(_spread(low, n_low, emb) + _spread(high, n_high, emb), key=lambda r: r["f0_hz"])
    words = len(PREVIEW_TEXT.split())
    for r in chosen:
        pw, psr = A.read(r["_prev"])
        r["_wps"] = pace_wps(pw, psr, words)
    out = lib / "dataset"
    if out.exists():
        shutil.rmtree(out)
    (out / "voices").mkdir(parents=True)
    meta = []
    for name, r in zip(NAMES, chosen):
        d = out / "voices" / name; d.mkdir()
        w, sr = A.read(r["_take"])
        A.write(d / "reference.wav", w, sr)
        if r["_prev"].suffix == ".mp3":
            shutil.copyfile(r["_prev"], d / "preview.mp3")
        else:
            pw, psr = A.read(r["_prev"])
            A.write(d / "preview.mp3", pw, psr)
        pace = "unhurried" if r["_wps"] < 2.5 else "even" if r["_wps"] < 2.9 else "brisk"   # words per second
        meta.append({"name": name,
                     "description": f"{pitch_word(r['f0_hz'])} voice, {pace} pace",
                     "pitch_hz": int(round(r["f0_hz"])), "pace_words_per_s": round(r["_wps"], 2),
                     "language": "English",
                     "reference": f"voices/{name}/reference.wav", "preview": f"voices/{name}/preview.mp3",
                     "source": "invented", "license": "CC-BY-4.0",
                     "screen": {"music_bleed": r["music_bleed"]["flagged"], "music_bleed_validated": False,
                                "music_detector_max": r.get("music_detector", {}).get("music_max"),
                                "likeness_nearest_cosine": r["likeness"]["cosine"],
                                "likeness_pool_size": r["likeness"]["pool_size"],
                                "lock_in": r.get("lock_in"), "seed": r["seed"], "style_hint": r["style"]}})
    (out / "voices.json").write_text(json.dumps({"voices": meta}, indent=1))
    first = lib / "candidates.jsonl"
    rows = [json.loads(l) for l in first.read_text().splitlines()] if first.exists() else []
    stats = {"candidates": len(rows), "kept_after_screens": sum(r["ok"] for r in rows), "published": len(meta),
             "published_lower": sum(r["f0_hz"] < SPLIT_HZ for r in chosen),
             "published_higher": sum(r["f0_hz"] >= SPLIT_HZ for r in chosen),
             "rejected": {k: sum(1 for r in rows if k in r["rejected_for"])
                          for k in ("checks", "music bleed", "likeness", "duplicate", "lock-in")}}
    regen = [json.loads(l) for f in files if f.name == "regen.jsonl" for l in f.read_text().splitlines()]
    if regen:
        stats["redrawn"] = {"takes": len(regen), "passed_again": sum(r["ok"] for r in regen),
                            "same_voice_min": min(r.get("same_voice_as_first_draw", 0) for r in regen)}
    (out / "build_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "pool-mls", "pool-mls-eng", "pool-vox", "export-pool", "invent",
                                    "rescreen", "regen", "select"])
    ap.add_argument("--mls-eng-shards", type=int, default=40)
    ap.add_argument("--vox", default="en,de,fr,es,pl,it,ro,hu,cs,nl,fi,hr,sk,sl,et,lt")
    ap.add_argument("--vox-files", type=int, default=2, help="VoxPopuli train files per language (about 3 GB each)")
    ap.add_argument("--mls-eng-start", type=int, default=0)
    ap.add_argument("--mls-eng-stride", type=int, default=1, help="take every Nth train shard (one reader spans many)")
    ap.add_argument("--mls", default="german,french,spanish,italian,portuguese,dutch,polish")
    ap.add_argument("--mls-train-shards", type=int, default=0, help="pool-mls: also scan this many train shards")
    ap.add_argument("--ids-file", default="regen_ids.json")
    ap.add_argument("--rows", default="", help="select: comma-separated row files (default LIB/candidates.jsonl)")
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--lib", default="library")
    ap.add_argument("--splits", default=",".join(POOL_SPLITS))
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--keep", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    {"pool": cmd_pool, "pool-mls": cmd_pool_mls, "pool-mls-eng": cmd_pool_mls_eng, "pool-vox": cmd_pool_vox,
     "export-pool": cmd_export_pool, "invent": cmd_invent,
     "rescreen": cmd_rescreen, "regen": cmd_regen, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
