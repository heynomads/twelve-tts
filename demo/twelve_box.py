"""Twelve demo voice on a rented Lambda H100: the Modal job (jobs/twelve_job.py) ported to a plain box.
Hi-Fi TTS reader 6097 (CC-BY-4.0) -> ~3.5 h whole books -> upstream prepare_data + sft (commit 934d6826,
LR 2e-5 constant, 3 epochs, batch 1x8, bf16, channel loss 1,32) -> demo renders:
fine-tune with the reader's own slow 29.5 s reference, fine-tune without, base-model clone with the same reference.
"""
import glob, json, os, random, shutil, subprocess, sys, time, collections
H = os.path.expanduser("~")
ROOT = f"{H}/hifi/hi_fi_tts_v0"
W = f"{H}/twelve"
MOSS = f"{H}/MOSS-TTS"
PY = f"{H}/menv/bin/python"
BASE = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
BASE_REV = "be7766a6735b98bd793f7c79fb720b4d0f5d13b8"
CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
READER, TARGET_HOURS = "6097", 3.5
os.makedirs(f"{W}/logs", exist_ok=True)
t0 = time.time()
log = open(f"{W}/logs/job.log", "a")
def say(m):
    line = f"[{time.strftime('%H:%M:%S')} +{int(time.time()-t0)}s] {m}"
    print(line, flush=True); log.write(line + "\n"); log.flush()
def run(cmd, name):
    say(f"RUN {name}: {cmd[:240]}")
    with open(f"{W}/logs/{name}.log", "w") as lf:
        r = subprocess.run(["bash", "-c", cmd], stdout=lf, stderr=subprocess.STDOUT, cwd=MOSS)
    tail = open(f"{W}/logs/{name}.log").read()[-1200:]
    say(f"END {name} rc={r.returncode}\n{tail}")
    if r.returncode != 0:
        raise SystemExit(f"{name} failed rc={r.returncode}")

DEMO_TEXTS = [
    ("story", "The storm had passed by the time we reached the harbour. Nobody spoke. The boats were still there, "
              "every single one of them, rocking gently as if nothing had happened at all."),
    ("explainer", "Here is the surprising part. A model with only a few billion parameters can now read a page aloud "
                  "so naturally that most listeners cannot tell it apart from a person."),
    ("assistant", "Sure, I can help with that. Your flight leaves at seven forty in the morning, so I'd head to the "
                  "airport around five thirty, just to be safe."),
    ("calm", "Take a slow breath in, and let it go. Notice the weight of your hands, and allow your shoulders to soften."),
    ("energetic", "This is it, the moment we've all been waiting for! Doors open at nine, the first hundred people get "
                  "in free, and trust me, you do not want to miss this."),
    ("question", "Wait, you're telling me the whole thing was built by one person? In how long?"),
]
LONG_TEXT = (
    "There is a particular kind of silence that settles over a city just before dawn. The traffic has not yet begun, "
    "the bakeries are only now turning on their ovens, and for a few minutes the streets belong to the people who "
    "chose to be awake. I used to walk through those streets on my way to work, past the closed shops and the "
    "sleeping cafés, and I would try to guess which windows would light up first. It became a small game, and like "
    "most small games, it taught me something I did not expect. I learned that every street has its own rhythm. "
    "Some wake all at once, as if someone had flipped a switch. Others come alive one window at a time, slowly, "
    "almost reluctantly, as if they would prefer to sleep a little longer. And some streets never really sleep at "
    "all. Years later, I still think about those mornings. Not because anything remarkable happened, but because "
    "nothing did, and I was there to notice it."
)



RENDER_SCRIPT = r'''
import json, os, sys, time, torch, torchaudio
from transformers import AutoModel, AutoProcessor
torch.backends.cuda.enable_cudnn_sdp(False)
model_dir, proc_dir, out_dir, mode = sys.argv[1:5]
cfg = json.load(open("/tmp/local/render_cfg.json"))
os.makedirs(out_dir, exist_ok=True)
proc = AutoProcessor.from_pretrained(proc_dir, trust_remote_code=True)
proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, attn_implementation="sdpa",
                                  torch_dtype=torch.bfloat16).to("cuda").eval()
meta = []
for name, text in cfg["texts"]:
    for take in (1, 2):
        kw = dict(text=text, language="English")
        if mode == "ref":
            kw["reference"] = [cfg["ref"]]
        batch = proc([[proc.build_user_message(**kw)]], mode="generation")
        cap = int(len(text) * 1.6 + 80)  # 12.5 frames/s; covers slow speech (~9 chars/s) plus 6 s, stops runaways
        t = time.time()
        with torch.no_grad():
            outs = model.generate(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda(),
                                  max_new_tokens=cap, do_sample=True, audio_temperature=1.7, audio_top_p=0.8,
                                  audio_top_k=25, audio_repetition_penalty=1.0)
        for msg in proc.decode(outs):
            if msg is None:
                continue
            audio = msg.audio_codes_list[0]
            p = f"{out_dir}/{name}_take{take}.wav"
            torchaudio.save(p, audio.float().cpu(), proc.model_config.sampling_rate)
            secs = audio.shape[-1] / proc.model_config.sampling_rate
            meta.append({"file": os.path.basename(p), "audio_s": round(secs, 2), "gen_s": round(time.time() - t, 2),
                         "chars": len(text), "cap_frames": cap})
            print(meta[-1], flush=True)
json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
'''

def pick_text(r):
    for k in ("text_no_preprocessing", "text", "text_normalized"):
        if r.get(k):
            return r[k].strip()

# 1) select ~3.5 h of whole books (largest first) + 8 held-out clips per book
rows = [json.loads(l) for l in open(f"{ROOT}/{READER}_manifest_clean_train.json")]
by_book = collections.defaultdict(list)
for r in rows:
    r["_abs"] = os.path.join(ROOT, r["audio_filepath"])
    by_book[r["audio_filepath"].split("/")[-2]].append(r)
books = sorted(by_book.items(), key=lambda kv: -sum(x["duration"] for x in kv[1]))
random.seed(42)
train, dev, total, used = [], [], 0.0, []
for b, v in books:
    if total >= TARGET_HOURS * 3600:
        break
    used.append(b)
    v = [x for x in v if 1.5 <= x["duration"] <= 20 and pick_text(x) and os.path.exists(x["_abs"])]
    random.shuffle(v)
    dev.extend(v[:8])
    for x in v[8:]:
        if total >= TARGET_HOURS * 3600:
            break  # cap at the clip level: one large book can exceed the target on its own
        train.append(x); total += x["duration"]
with open(f"{W}/train_raw.jsonl", "w") as f:
    for x in train:
        f.write(json.dumps({"audio": x["_abs"], "text": pick_text(x), "language": "English"}) + "\n")
say(f"selected books={used} clips={len(train)} hours={total/3600:.2f} dev={len(dev)}")

# 2) weights (pinned base revision) + codec pre-encoding + fine-tune
from huggingface_hub import snapshot_download
base_dir = snapshot_download(BASE, revision=BASE_REV)
codec_dir = snapshot_download(CODEC)
say(f"weights ready")
if not os.path.exists(f"{W}/train_with_codes.jsonl"):
    run(f"{PY} moss_tts_local_v1.5/finetuning/prepare_data.py --model-path {base_dir} --codec-path {codec_dir} "
        f"--codec-weight-dtype fp32 --codec-compute-dtype bf16 --device auto --input-jsonl {W}/train_raw.jsonl "
        f"--output-jsonl {W}/train_with_codes.jsonl --skip-reference-audio-codes", "prepare")
out = f"{W}/out"
run(f"{H}/menv/bin/accelerate launch --num_processes 1 --mixed_precision bf16 moss_tts_local_v1.5/finetuning/sft.py "
    f"--model-path {base_dir} --codec-path {codec_dir} --codec-weight-dtype fp32 --codec-compute-dtype bf16 "
    f"--train-jsonl {W}/train_with_codes.jsonl --output-dir {out} --per-device-batch-size 1 "
    f"--gradient-accumulation-steps 8 --learning-rate 2.0e-5 --warmup-ratio 0 --lr-scheduler-type constant "
    f"--num-epochs 3 --mixed-precision bf16 --channelwise-loss-weight 1,32 --gradient-checkpointing "
    f"--save-every-epochs 1 --seed 42", "sft")

# 3) reference = the reader's three slowest clean held-out clips chained to <= 29.5 s
import numpy as np, soundfile as sf
# The reader's slowest clean clips (>= 5 s). Held-out clips first; if none is long enough (it happened on the
# first demo run: a crash after training), fall back to the training clips.
dv = sorted([d for d in dev if d["duration"] >= 5.0], key=lambda d: len(pick_text(d)) / d["duration"])
if not dv:
    dv = sorted([d for d in train if d["duration"] >= 5.0], key=lambda d: len(pick_text(d)) / d["duration"])
parts, sr0 = [], None
for d in dv[:8]:
    w, sr = sf.read(d["_abs"], dtype="float32"); w = w.mean(axis=1) if w.ndim > 1 else w
    sr0 = sr0 or sr
    if sr != sr0: continue
    parts.append(w)
    if sum(len(x) for x in parts) / sr0 >= 25.0: break
refw = np.concatenate(parts)[: int(29.5 * sr0)]
sf.write(f"{W}/reference_29s.wav", refw, sr0)
say(f"reference {len(refw)/sr0:.1f} s from {len(parts)} slow held-out clips")
os.makedirs("/tmp/local", exist_ok=True); shutil.copyfile(f"{W}/reference_29s.wav", "/tmp/local/ref.wav")
texts = DEMO_TEXTS + [("long", LONG_TEXT)]
json.dump({"texts": texts, "ref": "/tmp/local/ref.wav"}, open("/tmp/local/render_cfg.json", "w"))
open(f"{W}/render.py", "w").write(RENDER_SCRIPT)
ck = f"{out}/checkpoint-epoch-3"
if not os.path.isdir(ck):
    ck = sorted(glob.glob(f"{out}/checkpoint-epoch-*"))[-1]
for name, model, mode in (("finetune_ref", ck, "ref"), ("finetune_noref", ck, "noref"), ("base_clone_ref", base_dir, "ref")):
    run(f"{PY} {W}/render.py {model} {base_dir} {W}/renders/{name} {mode}", f"render_{name}")
say(f"BOX_DONE in {int(time.time()-t0)} s")

