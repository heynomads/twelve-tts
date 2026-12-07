# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses OpenMOSS MOSS-TTS (Apache-2.0), installed from its upstream repository at image build time.
"""
Speed bench, Track F: FINE-TUNED checkpoints whose bundled code is the v1 `moss_tts_local` variant.
Their painter (local transformer) has its KV cache forcibly DISABLED (use_cache=False +
`assert past_key_value is None`), so each of the 33 per-frame steps re-runs the whole growing
prefix (561 token-computations per frame instead of 33).

Arms (fixed seed, same 28-chunk ~5-min session, one batch where it fits):
  A_base           bundled code as shipped (cache disabled)
  B_cache          painter cache RE-ENABLED (moss_speed_patches.enable_v1_painter_cache)
  C_compile        torch.compile(local_transformer, fullgraph=False)
  D_cache_compile  B + compile on the inner module
Reports gen_s / decode_s / audio_s / vram, token agreement B-vs-A (fixed seed), ASR coverage, and
saves 60-s ear clips. Writes speedbench/<gpu>_ft.json to the Modal volume.

IMPORTANT: pass the fine-tuned voice's OWN reference clip (--ref). The render reference carries the
speaker identity even on a fine-tune; a foreign reference silently turns the bench into a different voice.

The checkpoint must already be on the volume (e.g. `modal volume put <volume> <local_ckpt_dir> ckpt/v1_finetune`),
with config.json somewhere under --ckpt-subdir.

Configuration (environment variables, read at deploy time):
  TWELVE_MODAL_APP     (default "twelve-speedbench-ft")
  TWELVE_MODAL_VOLUME  (default "twelve-cache")
  TWELVE_GPU           (default "A10G")
Run:  modal run --detach speed/speedbench_ft.py --ref path/to/voice_reference.wav --ckpt-subdir ckpt/v1_finetune
"""
import modal, os

APP_NAME = os.environ.get("TWELVE_MODAL_APP", "twelve-speedbench-ft")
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
 "Notice the air as it enters. Notice the air as it leaves.",
 "With each breath, let the shoulders drop a little further. Let the jaw soften.",
 "There may be thoughts drifting through. Let them pass like clouds across a wide sky.",
 "Bring your attention to the top of the head. Feel a gentle warmth resting there.",
 "Let that warmth move down across the forehead. Smoothing every line.",
 "It flows over the eyes, the cheeks, the mouth. Everything softening.",
 "Feel it travel down the neck and into the shoulders. Releasing what they carry.",
 "The warmth moves down both arms, to the elbows, the wrists, the hands. All the way to the fingertips.",
 "Now sense the chest, rising and falling. Steady, unhurried, easy.",
 "Let the belly be soft. Let the breath move freely, all the way down.",
 "Feel the warmth settle into the lower back. Melting away the tension held there.",
 "It moves through the hips and into the legs. Heavy and calm.",
 "Down through the knees, the calves, the ankles. Into the feet.",
 "Your whole body is now resting in this warmth. Nothing to do. Nothing to fix.",
 "Return your attention to the breath. Simply watching it come and go.",
 "If the mind wanders, that is perfectly natural. Gently guide it back to the breath.",
 "With each exhale, release a little more. With each inhale, receive a little more ease.",
 "You are safe here. You are allowed to rest.",
 "Let a sense of quiet gratitude arise for this time you have given yourself. It is enough.",
 "Stay here for a few more breaths. Letting the calm deepen.",
 "When you are ready, begin to notice the sounds around you. The room returning.",
 "Wiggle the fingers and toes. Bring a little movement back to the body.",
 "Take one deeper breath, and let it go with a soft sigh. Feel yourself arriving.",
 "Gently open your eyes. Carry this stillness with you into the rest of your day.",
]


def _bench(ref_bytes: bytes, ckpt_subdir: str):
    import sys, time, json, glob, torch, torchaudio, soundfile as sf
    sys.path.insert(0, "/root")
    import moss_speed_patches as P
    from transformers import AutoModel, AutoProcessor
    P.torchaudio_soundfile_shim()
    torch.backends.cuda.enable_cudnn_sdp(False)

    OUT = "/cache/speedbench"; os.makedirs(OUT, exist_ok=True)
    cks = glob.glob(f"/cache/{ckpt_subdir.strip('/')}/**/config.json", recursive=True)
    if not cks:
        raise RuntimeError(f"no checkpoint under /cache/{ckpt_subdir}: upload it to the volume first")
    CK = os.path.dirname(sorted(cks)[0]); print("CK =", CK, flush=True)
    open(f"{OUT}/ref_ft_in", "wb").write(ref_bytes)
    ref_path = f"{OUT}/ref_ft.wav"
    os.system(f"ffmpeg -hide_banner -loglevel error -y -i {OUT}/ref_ft_in -t 20 -ar 24000 -ac 1 {ref_path}")

    proc = AutoProcessor.from_pretrained(CK, trust_remote_code=True)
    if getattr(proc, "audio_tokenizer", None) is not None:
        proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
    model = AutoModel.from_pretrained(CK, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to("cuda").eval()
    SR = int(getattr(getattr(proc, "model_config", None), "sampling_rate", 24000) or 24000)
    if not P.is_v1_local_model(model):
        raise RuntimeError("this checkpoint is not v1-class (it already caches the painter); use speedbench_base.py")
    print(f"model loaded: {type(model).__name__}, SR={SR}", flush=True)
    plain_local = model.local_transformer

    def set_mode(cache: bool, compile_: bool):
        P.disable_v1_painter_cache(model)
        model.local_transformer = plain_local
        if cache:
            P.enable_v1_painter_cache(model)
        if compile_:
            P.compile_painter(model)

    import gc
    def _cleanup():
        gc.collect(); torch.cuda.empty_cache()

    def render(seed=7, cap=3072, batch=28):
        # session rendered in groups of `batch` chunks (28 = single-batch shape; falls back on OOM)
        torch.manual_seed(seed); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        gen_s = 0.0; dec_s = 0.0; wavs = []; toks_list = []
        for i in range(0, len(CHUNKS), batch):
            grp = CHUNKS[i:i + batch]
            conv = [[proc.build_user_message(text=c, reference=[ref_path], language="English")] for c in grp]
            b = proc(conv, mode="generation")
            t0 = time.perf_counter()
            out = model.generate(input_ids=b["input_ids"].to("cuda"), attention_mask=b["attention_mask"].to("cuda"),
                                 max_new_tokens=cap, do_sample=True)
            torch.cuda.synchronize(); gen_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            msgs = proc.decode(out)
            for m in msgs:
                a = m.audio_codes_list[0].float().cpu()
                a = a.mean(0, keepdim=True) if a.dim() == 2 and a.shape[0] > 1 else a.reshape(1, -1)
                wavs.append(a)
            torch.cuda.synchronize(); dec_s += time.perf_counter() - t1
            toks_list.append(out.detach().cpu() if torch.is_tensor(out) else None)
            del out, b; _cleanup()
        audio = torch.cat(wavs, dim=1)
        return dict(gen_s=round(gen_s, 2), decode_s=round(dec_s, 2), audio_s=round(audio.shape[1] / SR, 1),
                    vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), n_chunks=len(CHUNKS), batch=batch,
                    seq_len=[int(t.shape[1]) for t in toks_list if t is not None]), audio, toks_list

    ARMS = {"A_base": (False, False), "B_cache": (True, False), "C_compile": (False, True), "D_cache_compile": (True, True)}
    results = {"gpu": GPU, "attn": "sdpa"}; audios = {}; toks = {}
    for name, (cache, comp) in ARMS.items():
        try:
            set_mode(cache, comp)
            def _run(bs):
                if comp:   # compile warm-up (first render pays the compile; report steady state)
                    r0, _, _ = render(seed=1, batch=bs); results[name + "_first"] = r0
                return render(batch=bs)
            try:
                r, audio, tk = _run(28)
            except torch.cuda.OutOfMemoryError:
                _cleanup(); print(f"ARM {name}: OOM at batch 28 -> retry at 14", flush=True)
                r, audio, tk = _run(14)
            results[name] = r; audios[name] = audio; toks[name] = tk
            print(f"ARM {name}: {json.dumps(r)}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); _cleanup()
            results[name] = {"error": str(e)[:300]}; print(f"ARM {name}: FAILED {e}", flush=True)
    set_mode(False, False)

    # token agreement B vs A (fixed seed, batch-wise). Expect < 1.0: a KV cache changes bf16 rounding,
    # which flips a discrete token within ~0.4-1.7 s; validate by blind listening, not by exactness.
    a, b = toks.get("A_base"), toks.get("B_cache")
    if a and b and len(a) == len(b):
        agree = []; lens = []
        for ta, tb in zip(a, b):
            if ta is None or tb is None: continue
            n = min(ta.shape[1], tb.shape[1]); agree.append(float((ta[:, :n] == tb[:, :n]).float().mean()))
            lens.append([int(ta.shape[1]), int(tb.shape[1])])
        if agree:
            results["B_vs_A_token_agreement"] = round(sum(agree) / len(agree), 4); results["B_vs_A_len"] = lens

    try:   # ASR coverage + ear clips
        from faster_whisper import WhisperModel
        asr = WhisperModel("base", device="cuda", compute_type="float16")
        sw = set(" ".join(CHUNKS).lower().split())
        for name in ("A_base", "B_cache", "D_cache_compile"):
            if name not in audios: continue
            au = audios[name]; sf.write(f"{OUT}/{GPU}_ft_{name}_first60s.wav", au[0, :SR * 60].numpy(), SR)
            a16 = torchaudio.functional.resample(au, SR, 16000).squeeze().numpy()
            segs, _ = asr.transcribe(a16, language="en", beam_size=1)
            heard = " ".join(s.text for s in segs).lower().split()
            results[name]["asr_coverage"] = round(len(set(heard) & sw) / max(1, len(sw)), 3)
    except Exception as e:
        results["asr_error"] = str(e)[:200]

    json.dump(results, open(f"{OUT}/{GPU}_ft.json", "w"), indent=1); vol.commit()
    print("=== RESULTS ===\n" + json.dumps(results, indent=1), flush=True)
    return results


@app.function(gpu=GPU, cpu=4.0, memory=65536, timeout=3600, volumes={"/cache": vol})
def bench_ft(ref_bytes: bytes, ckpt_subdir: str):
    import traceback
    try:
        return _bench(ref_bytes, ckpt_subdir)
    except Exception:
        traceback.print_exc(); raise


@app.local_entrypoint()
def main(ref: str, ckpt_subdir: str = "ckpt/v1_finetune"):
    call = bench_ft.spawn(open(os.path.expanduser(ref), "rb").read(), ckpt_subdir)
    print(f"SPAWNED {GPU} ft bench: {call.object_id}")
