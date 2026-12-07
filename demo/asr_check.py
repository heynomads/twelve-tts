"""Word-accuracy check for demo renders: faster-whisper (medium.en, CPU) transcribes each take; WER vs the script.
Run: modal run asr_check.py --folder twelve   (expects /data/asr/<folder>/<variant>/<name>_takeN.wav + texts.json)"""
import modal
app = modal.App("voice-release-asr")
vol = modal.Volume.from_name("voice-release-data")
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").pip_install("faster-whisper==1.1.1", "jiwer", "requests")


@app.function(image=image, volumes={"/data": vol}, cpu=8, memory=16384, timeout=3600)
def check(folder: str):
    import glob, json, os, re
    import jiwer
    from faster_whisper import WhisperModel
    texts = json.load(open(f"/data/asr/{folder}/texts.json"))
    m = WhisperModel("medium.en", device="cpu", compute_type="int8", cpu_threads=8)
    norm = lambda t: re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split()
    rows = []
    for f in sorted(glob.glob(f"/data/asr/{folder}/*/*.wav")):
        name = os.path.splitext(os.path.basename(f))[0].split("_take")[0].replace("session", os.path.basename(os.path.dirname(f)))
        ref = texts.get(name)
        if not ref:
            continue
        segs, _ = m.transcribe(f, language="en", beam_size=5)
        hyp = " ".join(s.text for s in segs)
        w = jiwer.wer(" ".join(norm(ref)), " ".join(norm(hyp)))
        rows.append({"file": f.split(f"/{folder}/")[1], "wer": round(w, 3), "hyp": hyp.strip()[:160]})
        print(rows[-1], flush=True)
    return rows


@app.local_entrypoint()
def main(folder: str = "twelve"):
    rows = check.remote(folder)
    import collections, json
    by = collections.defaultdict(list)
    for r in rows:
        by[r["file"].split("/")[0]].append(r["wer"])
    for k, v in sorted(by.items()):
        print(f"{k:18s} takes={len(v):2d} mean WER={sum(v)/len(v):.3f} worst={max(v):.3f}")
    json.dump(rows, open(f"asr_{folder}.json", "w"), indent=1)
