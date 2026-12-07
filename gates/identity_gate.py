# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses OpenMOSS MOSS-TTS (Apache-2.0) and SpeechBrain ECAPA-TDNN (Apache-2.0); see NOTICE.
"""Identity gate: prove WHO a fine-tune actually speaks as, before any human listens.

Renders a few chunks from a fine-tuned checkpoint (transformers path) twice: with NO reference clip and with the
voice's own gold reference take. Optionally repeats with the speed patches (painter cache + compile). Every
render is scored by ECAPA cosine against the gold take (first 30 s). Chunks are joined with 1.0 s of silence.

Measured with this exact gate on a single-speaker fine-tune: no reference -> 0.118-0.129 (a different voice);
own gold reference -> 0.956 (same speaker). A fine-tune does not carry its speaker by itself on this path;
every production render must pass the voice's own reference, and any clip meant for a human must clear this gate.
Serving gate used afterwards: identity >= 0.9 vs the gold take, <= 0.2 s of audio per input character,
ASR coverage >= 0.85 (whole-session recall >= 0.98 in later releases).

Configuration (environment): TWELVE_MODAL_APP [twelve-identity-gate], TWELVE_MODAL_VOLUME [twelve-cache], TWELVE_GPU [A10G].
Run: modal run --detach gates/identity_gate.py --gold path/to/gold_take_30s.wav --ckpt-subdir ckpt/finetune [--with-patches]
"""
import modal, os

APP_NAME = os.environ.get("TWELVE_MODAL_APP", "twelve-identity-gate")
VOLUME_NAME = os.environ.get("TWELVE_MODAL_VOLUME", "twelve-cache")
GPU = os.environ.get("TWELVE_GPU", "A10G")
PATCHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "speed", "moss_speed_patches.py")

img = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        "for i in 1 2 3 4 5; do git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS.git /opt/MOSS-TTS && break || { echo retry $i; rm -rf /opt/MOSS-TTS; sleep 8; }; done; test -d /opt/MOSS-TTS/.git",
        "pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e '/opt/MOSS-TTS[torch-runtime]'",
        "pip install librosa soundfile speechbrain faster-whisper",
    )
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(os.path.normpath(PATCHES), "/root/moss_speed_patches.py")
)
app = modal.App(APP_NAME, image=img)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

CHUNKS = [
 "Welcome to this moment of rest. Let your body settle into a comfortable position.",
 "Gently close your eyes, or soften your gaze toward the floor. There is nowhere else you need to be.",
 "Take a slow breath in through the nose. And let it go, softly, through the mouth.",
 "Feel the weight of your body supported beneath you. Allow yourself to be held.",
 "Notice the air as it enters. Notice the air as it leaves.",
 "With each breath, let the shoulders drop a little further. Let the jaw soften.",
 "There may be thoughts drifting through. Let them pass like clouds across a wide sky.",
 "Bring your attention to the top of the head. Feel a gentle warmth resting there.",
]


@app.function(gpu=GPU, cpu=4.0, memory=32768, timeout=2400, volumes={"/cache": vol})
def gate(gold_bytes: bytes, ckpt_subdir: str, with_patches: bool):
    import sys, json, glob, traceback, time, torch, torchaudio, soundfile as sf
    sys.path.insert(0, "/root")
    try:
        import moss_speed_patches as P
        from transformers import AutoModel, AutoProcessor
        from speechbrain.inference.speaker import EncoderClassifier
        P.torchaudio_soundfile_shim(); torch.backends.cuda.enable_cudnn_sdp(False)
        OUT = "/cache/identity_gate"; os.makedirs(OUT, exist_ok=True)
        gold_path = f"{OUT}/gold_in.wav"; open(gold_path, "wb").write(gold_bytes)
        CK = os.path.dirname(sorted(glob.glob(f"/cache/{ckpt_subdir.strip('/')}/**/config.json", recursive=True))[0])
        proc = AutoProcessor.from_pretrained(CK, trust_remote_code=True)
        if getattr(proc, "audio_tokenizer", None) is not None:
            proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
        model = AutoModel.from_pretrained(CK, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                          attn_implementation="sdpa").to("cuda").eval()
        SR = int(getattr(getattr(proc, "model_config", None), "sampling_rate", 24000) or 24000)
        clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="/cache/ecapa",
                                             run_opts={"device": "cuda"})
        def emb(wav, sr):
            w = torchaudio.functional.resample(wav, sr, 16000) if sr != 16000 else wav
            with torch.no_grad(): e = clf.encode_batch(w[:, :16000 * 30].cuda()).squeeze()
            return e / e.norm()
        gw, gsr = sf.read(gold_path, dtype="float32", always_2d=True)   # (T, C)
        gold = emb(torch.from_numpy(gw.T.copy()), int(gsr))

        def render(ref, seed=7):
            torch.manual_seed(seed)
            conv = [[proc.build_user_message(text=c, reference=([ref] if ref else None), language="English")] for c in CHUNKS]
            b = proc(conv, mode="generation"); torch.cuda.synchronize(); t0 = time.perf_counter()
            # calibrated cap: max chars x measured frames-per-char (2.73 for slow speech) x 1.35 headroom + 8
            out = model.generate(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(),
                                 max_new_tokens=int(max(len(c) for c in CHUNKS) * 2.73 * 1.35) + 8, do_sample=True)
            torch.cuda.synchronize(); g = time.perf_counter() - t0
            pieces = []
            for m in proc.decode(out):
                a = m.audio_codes_list[0].float().cpu(); a = a.reshape(1, -1) if a.dim() == 1 else a.mean(0, keepdim=True)
                pieces += [a, torch.zeros(1, SR)]              # 1.0 s silence between chunks: no hard cuts
            return torch.cat(pieces, dim=1), g

        results = {"sr": SR}
        variants = {"noref": None, "goldref": gold_path}
        arms = ["A_stock"] + (["D_cache_compile"] if with_patches else [])
        for arm in arms:
            if arm == "D_cache_compile":
                if not P.is_v1_local_model(model):
                    results[arm] = {"skipped": "v1.5-class checkpoint: painter already cached"}; continue
                P.enable_v1_painter_cache(model); P.compile_painter(model); P.fast_codec_decode(proc)
                render(None, seed=1)   # compile warm-up
            for vname, ref in variants.items():
                try:
                    au, g = render(ref)
                    cos = float(torch.dot(emb(au, SR), gold).item())
                    sf.write(f"{OUT}/{arm}__{vname}.wav", au[0].numpy(), SR)
                    results[f"{arm}__{vname}"] = {"gen_s": round(g, 2), "audio_s": round(au.shape[1] / SR, 1),
                                                  "ecapa_vs_gold": round(cos, 3)}
                    print(f"{arm}__{vname}: gen {g:.1f}s audio {au.shape[1]/SR:.1f}s ECAPA-vs-gold {cos:.3f}", flush=True)
                except Exception as e:
                    traceback.print_exc(); results[f"{arm}__{vname}"] = {"error": str(e)[:200]}
        json.dump(results, open(f"{OUT}/identity_gate.json", "w"), indent=1); vol.commit()
        print("IDENTITY_GATE_DONE", json.dumps(results), flush=True)
        return results
    except Exception:
        traceback.print_exc(); raise


@app.local_entrypoint()
def main(gold: str, ckpt_subdir: str = "ckpt/finetune", with_patches: bool = False):
    call = gate.spawn(open(os.path.expanduser(gold), "rb").read(), ckpt_subdir, with_patches)
    print(f"SPAWNED identity gate: {call.object_id}")
