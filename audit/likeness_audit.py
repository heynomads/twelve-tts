# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0); see NOTICE.
"""
Voice-likeness audit (sharded, detached): does any of OUR voices sound like a real, identifiable person?

Method: embed the first CLIP_SECS seconds of every clip with ECAPA-TDNN (192-dim, L2-normalised), compute the
full cosine matrix candidates x references, and band every pair:
    >= 0.70        HIGH_RISK  same-speaker class: do not ship
    0.55 - 0.70    REVIEW     borderline: blind human A/B, then decide (a stricter internal rule pulled >= 0.60)
    <  0.55        clear      (0.40-0.55 = similar voice type, < 0.40 clearly different; informational)
References are shared across many GPU containers (SHARD clips each), so tens of thousands of references finish in
one detached run and a client disconnect cannot lose the result. Outputs (in the volume, OUT_DIR):
report.md, flagged.txt, full_matrix.csv, DONE.

Lesson built in: the first version embedded ~10k references one at a time on a single small GPU, hit the
function timeout after ~75 files and produced ZERO pairs, which read as a false "clean" report. This version
prints and returns the pair counts; treat "0 flagged" as meaningful only if refs x candidates pairs were scored.

You supply the data (this repo ships none):
  <volume>/<refs_subdir>/*.wav        reference clips of public speakers you are entitled to process
  <volume>/<candidates_subdir>/*.wav  ~60 s of each of your voices, rendered from a fixed neutral paragraph
Upload with `modal volume put <volume> <local_dir> <subdir>`.

Configuration (environment): TWELVE_MODAL_APP [twelve-likeness-audit], TWELVE_MODAL_VOLUME [twelve-likeness].
Run detached:  modal run --detach audit/likeness_audit.py --refs-subdir refs --candidates-subdir ours
Then fetch:    modal volume get <volume> audit_out/report.md
"""
import modal, os

APP_NAME = os.environ.get("TWELVE_MODAL_APP", "twelve-likeness-audit")
VOLUME_NAME = os.environ.get("TWELVE_MODAL_VOLUME", "twelve-likeness")

img = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        "torch==2.5.1", "torchaudio==2.5.1",
        "speechbrain==1.0.2",
        "soundfile", "numpy<2", "requests", "huggingface_hub<0.26",
    )
)

app = modal.App(APP_NAME, image=img)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

OUT_DIR = "/cache/audit_out"
CLIP_SECS = 12          # ECAPA needs only a few seconds; embed the first 12 s of each clip
SHARD = 350             # clips per container
HIGH, REVIEW = 0.70, 0.55


@app.function(gpu="L4", cpu=2.0, memory=8192, timeout=3600,
              volumes={"/cache": volume}, max_containers=8)
def embed_shard(files, base):
    """Embed a shard of wav files (first CLIP_SECS seconds each). Returns {clip_id: [192 floats]}."""
    import numpy as np
    import torch, torchaudio
    from speechbrain.inference.speaker import EncoderClassifier

    clf = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="/cache/speechbrain_ecapa",
        run_opts={"device": "cuda"},
    )
    rs_cache = {}
    out = {}
    for f in files:
        p = os.path.join(base, f)
        try:
            info = torchaudio.info(p)
            n = int(CLIP_SECS * info.sample_rate)
            wav, sr = torchaudio.load(p, num_frames=n)
            if sr != 16000:
                if sr not in rs_cache:
                    rs_cache[sr] = torchaudio.transforms.Resample(sr, 16000)
                wav = rs_cache[sr](wav)
            wav = wav.mean(dim=0, keepdim=True)
            with torch.no_grad():
                emb = clf.encode_batch(wav.cuda()).squeeze().cpu().numpy()
            emb = emb / (np.linalg.norm(emb) + 1e-9)
            out[f[:-4]] = emb.astype("float32").tolist()
        except Exception as e:
            print(f"  skip {f}: {e}")
    print(f"shard[{os.path.basename(base)}] embedded {len(out)}/{len(files)}")
    return out


@app.function(timeout=7200, volumes={"/cache": volume}, cpu=4.0, memory=16384)
def orchestrate(refs_subdir: str, candidates_subdir: str):
    import csv
    import numpy as np

    volume.reload()
    refs_dir = f"/cache/{refs_subdir.strip('/')}"; ours_dir = f"/cache/{candidates_subdir.strip('/')}"
    ref_files = sorted(f for f in os.listdir(refs_dir) if f.endswith(".wav"))
    our_files = sorted(f for f in os.listdir(ours_dir) if f.endswith(".wav"))
    print(f"References: {len(ref_files)}  |  Candidates: {len(our_files)}")

    def chunks(lst, n):
        return [lst[i:i + n] for i in range(0, len(lst), n)]

    ref_embs = {}
    for part in embed_shard.map(chunks(ref_files, SHARD), [refs_dir] * len(chunks(ref_files, SHARD))):
        ref_embs.update(part)
    our_embs = {}
    for part in embed_shard.map(chunks(our_files, SHARD), [ours_dir] * len(chunks(our_files, SHARD))):
        our_embs.update(part)
    print(f"embeddings: refs {len(ref_embs)}, candidates {len(our_embs)}")
    if not ref_embs or not our_embs:
        raise RuntimeError("no embeddings: refusing to write a (false) clean report")

    ref_names = list(ref_embs.keys())
    R = np.array([ref_embs[n] for n in ref_names], dtype="float32")  # (Nref, 192), already L2-normalised

    os.makedirs(OUT_DIR, exist_ok=True)
    flagged = []          # (ours, ref, sim, verdict)
    best = {}             # ours -> (sim, ref)
    with open(os.path.join(OUT_DIR, "full_matrix.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["our_voice", "reference", "cosine", "verdict"])
        for our, e in our_embs.items():
            sims = R @ np.array(e, dtype="float32")
            j = int(np.argmax(sims))
            best[our] = (float(sims[j]), ref_names[j])
            for k in np.where(sims >= REVIEW)[0]:
                s = float(sims[k])
                verdict = "HIGH_RISK" if s >= HIGH else "REVIEW"
                flagged.append((our, ref_names[k], s, verdict))
                w.writerow([our, ref_names[k], f"{s:.4f}", verdict])

    flagged.sort(key=lambda x: -x[2])
    hi_voices = sorted({o for o, r, s, v in flagged if v == "HIGH_RISK"})
    pairs = len(ref_embs) * len(our_embs)
    L = [f"# Likeness audit: {len(our_embs)} candidate voices x {len(ref_embs)} references = {pairs:,} pairs", "",
         f"**HIGH_RISK (>= {HIGH:.2f}, same-speaker class): {len(hi_voices)} voices**", ""]
    if hi_voices:
        L.append("## Same-speaker matches (do not ship)")
        for v in sorted(hi_voices, key=lambda x: -best[x][0]):
            s, ref = best[v]; L.append(f"- **{s:.3f}** `{v}` ~ {ref}")
        L.append("")
    review = [x for x in flagged if x[3] == "REVIEW"][:40]
    if review:
        L.append(f"## Top REVIEW-band matches ({REVIEW:.2f}-{HIGH:.2f}): blind A/B before shipping")
        for o, r, s, v in review: L.append(f"- {s:.3f} `{o}` ~ {r}")
        L.append("")
    L.append("## Best match per candidate")
    for o, (s, r) in sorted(best.items(), key=lambda kv: -kv[1][0]): L.append(f"- {s:.3f} `{o}` ~ {r}")
    L.append(f"\n_Total flagged rows (>= {REVIEW:.2f}): {len(flagged)}. Full matrix: full_matrix.csv_")
    report = "\n".join(L)
    open(os.path.join(OUT_DIR, "report.md"), "w").write(report)
    with open(os.path.join(OUT_DIR, "flagged.txt"), "w") as fh:
        for o, r, s, v in flagged: fh.write(f"[{v:9}] {s:.4f}  {o:28} ~ {r}\n")
    open(os.path.join(OUT_DIR, "DONE"), "w").write(f"pairs={pairs}\n")
    volume.commit()
    print(report)
    return {"refs": len(ref_embs), "candidates": len(our_embs), "pairs": pairs, "high": len(hi_voices), "flagged": len(flagged)}


@app.local_entrypoint()
def main(refs_subdir: str = "refs", candidates_subdir: str = "ours"):
    call = orchestrate.spawn(refs_subdir, candidates_subdir)
    print(f"SPAWNED orchestrate: {call.object_id}; results land in the volume under audit_out/")
