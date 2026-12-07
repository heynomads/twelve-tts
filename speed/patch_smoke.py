# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Smoke test for moss_speed_patches.py on a real v1-class fine-tune (A10G, ~5 min, pennies).
Validates the module PACKAGING (detection guard, enable -> compile -> disable/revert, fast decode),
not the speed (that is speedbench_ft.py). Renders 4 chunks patched, then 4 chunks reverted; checks audio
lengths + ASR coverage. Prints SMOKE_OK or the failure.

Configuration (environment variables): TWELVE_MODAL_APP (default "twelve-patch-smoke"),
TWELVE_MODAL_VOLUME (default "twelve-cache"), TWELVE_GPU (default "A10G").
Run: modal run --detach speed/patch_smoke.py --ref path/to/voice_reference.wav --ckpt-subdir ckpt/v1_finetune
"""
import modal, os

APP_NAME = os.environ.get("TWELVE_MODAL_APP", "twelve-patch-smoke")
VOLUME_NAME = os.environ.get("TWELVE_MODAL_VOLUME", "twelve-cache")
GPU = os.environ.get("TWELVE_GPU", "A10G")
PATCHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moss_speed_patches.py")

img = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        "for i in 1 2 3 4 5; do git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS.git /opt/MOSS-TTS && break || { echo retry $i; rm -rf /opt/MOSS-TTS; sleep 8; }; done; test -d /opt/MOSS-TTS/.git",
        "pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e '/opt/MOSS-TTS[torch-runtime]'",
        "pip install librosa soundfile speechbrain faster-whisper",
    )
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(PATCHES, "/root/moss_speed_patches.py")
)
app = modal.App(APP_NAME, image=img)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

CHUNKS = [
 "Welcome to this moment of rest. Let your body settle into a comfortable position.",
 "Gently close your eyes, or soften your gaze toward the floor. There is nowhere else you need to be.",
 "Take a slow breath in through the nose. And let it go, softly, through the mouth.",
 "Feel the weight of your body supported beneath you. Allow yourself to be held.",
]


@app.function(gpu=GPU, cpu=4.0, memory=32768, timeout=1800, volumes={"/cache": vol})
def smoke(ref_bytes: bytes, ckpt_subdir: str):
    import sys, time, json, glob, traceback, torch, torchaudio
    sys.path.insert(0, "/root")
    try:
        import moss_speed_patches as P
        from transformers import AutoModel, AutoProcessor
        P.torchaudio_soundfile_shim()
        torch.backends.cuda.enable_cudnn_sdp(False)
        CK = os.path.dirname(sorted(glob.glob(f"/cache/{ckpt_subdir.strip('/')}/**/config.json", recursive=True))[0])
        OUT = "/cache/speedbench"; os.makedirs(OUT, exist_ok=True)
        open(f"{OUT}/ref_smoke_in", "wb").write(ref_bytes)
        ref = f"{OUT}/ref_smoke.wav"; os.system(f"ffmpeg -hide_banner -loglevel error -y -i {OUT}/ref_smoke_in -t 20 -ar 24000 -ac 1 {ref}")
        proc = AutoProcessor.from_pretrained(CK, trust_remote_code=True)
        if getattr(proc, "audio_tokenizer", None) is not None:
            proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
        model = AutoModel.from_pretrained(CK, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                          attn_implementation="sdpa").to("cuda").eval()
        SR = int(getattr(getattr(proc, "model_config", None), "sampling_rate", 24000) or 24000)
        assert P.is_v1_local_model(model), "guard failed: v1 model not detected"

        def render(tag):
            torch.manual_seed(7)
            conv = [[proc.build_user_message(text=c, reference=[ref], language="English")] for c in CHUNKS]
            b = proc(conv, mode="generation"); torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model.generate(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(),
                                 max_new_tokens=1500, do_sample=True)
            torch.cuda.synchronize(); g = time.perf_counter() - t0
            wavs = [m.audio_codes_list[0].float().cpu().reshape(1, -1) if m.audio_codes_list[0].dim() == 1
                    else m.audio_codes_list[0].float().cpu().mean(0, keepdim=True) for m in proc.decode(out)]
            au = torch.cat(wavs, dim=1); sec = au.shape[1] / SR
            print(f"{tag}: gen {g:.1f}s audio {sec:.1f}s", flush=True)
            return g, sec, au

        r = {}
        # patched path: cache + compile + fast decode
        P.enable_v1_painter_cache(model); P.compile_painter(model); P.fast_codec_decode(proc)
        assert isinstance(model.local_transformer, P.CachedLocal), "wrapper not installed"
        render("warmup(compile)")
        r["patched_gen_s"], r["patched_audio_s"], au_p = render("PATCHED")
        # revert
        P.disable_v1_painter_cache(model)
        assert not isinstance(model.local_transformer, P.CachedLocal), "revert failed"
        r["reverted_gen_s"], r["reverted_audio_s"], au_r = render("REVERTED")
        # sanity: patched audio within 25 % of reverted; ASR coverage on patched
        ratio = r["patched_audio_s"] / max(1e-6, r["reverted_audio_s"]); r["audio_ratio"] = round(ratio, 3)
        assert 0.75 <= ratio <= 1.33, f"audio length ratio off: {ratio}"
        from faster_whisper import WhisperModel
        asr = WhisperModel("base", device="cuda", compute_type="float16")
        sw = set(" ".join(CHUNKS).lower().split())
        a16 = torchaudio.functional.resample(au_p, SR, 16000).squeeze().numpy()
        heard = " ".join(s.text for s in asr.transcribe(a16, language="en", beam_size=1)[0]).lower().split()
        r["patched_asr_coverage"] = round(len(set(heard) & sw) / max(1, len(sw)), 3)
        assert r["patched_asr_coverage"] >= 0.85, f"coverage too low {r['patched_asr_coverage']}"
        r["speedup_gen"] = round(r["reverted_gen_s"] / max(1e-6, r["patched_gen_s"]), 2)
        json.dump(r, open(f"{OUT}/smoke.json", "w"), indent=1); vol.commit()
        print("SMOKE_OK", json.dumps(r), flush=True)
        return r
    except Exception:
        traceback.print_exc(); raise


@app.local_entrypoint()
def main(ref: str, ckpt_subdir: str = "ckpt/v1_finetune"):
    call = smoke.spawn(open(os.path.expanduser(ref), "rb").read(), ckpt_subdir)
    print(f"SPAWNED smoke: {call.object_id}")
