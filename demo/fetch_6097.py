"""Fetch Hi-Fi TTS reader 6097 (NVIDIA, CC-BY-4.0) onto this box and verify it against NVIDIA's manifests.

The official OpenSLR archive streams at ~1 MB/s, so we read the same dataset from its Hugging Face mirror
(MikhailT/hifi-tts, parquet shards with a speaker column), keep reader 6097 only, place each clip at its
official relative path, and require zero missing clips against the official manifests (shipped alongside).
Usage: python fetch_6097.py <root>/hi_fi_tts_v0   (the 6097 manifests must already be in that folder)
"""
import glob, json, os, sys, time
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

root = sys.argv[1]
official = {}
for m in glob.glob(f"{root}/6097_manifest_clean_*.json"):
    for l in open(m):
        ap = json.loads(l)["audio_filepath"]
        official[os.path.basename(ap)] = ap
assert official, "manifests missing"
files = sorted(f for f in HfApi().list_repo_files("MikhailT/hifi-tts", repo_type="dataset")
               if f.startswith("data/") and ".clean-" in f)
t0, kept = time.time(), 0
for i, f in enumerate(files):
    p = hf_hub_download("MikhailT/hifi-tts", f, repo_type="dataset", local_dir=os.path.expanduser("~/hfdl"))
    t = pq.read_table(p, columns=["speaker", "file", "audio"])
    idx = [j for j, s in enumerate(t.column("speaker").to_pylist()) if str(s) == "6097"]
    if idx:
        sub = t.take(idx)
        for fn, au in zip(sub.column("file").to_pylist(), sub.column("audio").to_pylist()):
            rel = official.get(os.path.basename(fn))
            if rel is None:
                continue
            dst = os.path.join(root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(au["bytes"])
            kept += 1
    os.remove(p)
    print(f"[{i+1}/{len(files)}] {f}: +{len(idx)} kept={kept} {time.time()-t0:.0f}s", flush=True)
missing = [v for v in official.values() if not os.path.exists(os.path.join(root, v))]
print(f"FETCH_SUMMARY official={len(official)} kept={kept} missing={len(missing)}", flush=True)
sys.exit(0 if not missing else 1)
