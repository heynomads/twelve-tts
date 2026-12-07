# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Uses OpenMOSS MOSS-TTS (Apache-2.0), installed from its upstream repository at image build time.
"""
MOSS-TTS Local v1.5 speed/cost bench, Track P (base model + reference clip): ONE lever per arm,
so every delta is attributable.

Renders a FIXED ~5-minute session (28 two-sentence chunks) on the BASE v1.5 model + a reference
clip, timing prompt build (incl. reference encode) vs generate vs decode per arm:

  A_baseline    stock: path reference re-encoded per call, fp32 codec, chunk_duration=8 decode,
                flat max_new_tokens=3072
  B_refcache    reference pre-encoded ONCE, codes tensor passed
  C_decode      drop chunk_duration=8 -> full-sequence codec decode
  D_codec_bf16  codec decode under bf16 autocast
  E_lencap      calibrated length caps (from A's frames-per-char) + 2 length buckets
  BC_stack      B + C
  A_b7 / F_compile_b7 / G_stack_b7   compile arms at batch 7 with their own batch-7 baseline
                (batch 14 + compile OOMs a 24 GB card during the full-shape warm-up)

Also runs an ASR coverage check (faster-whisper base) on kept arms and saves 60-s ear clips.
Writes speedbench/<gpu>.json (+ .partial.json after every arm) to the Modal volume.

Configuration (environment variables, read at deploy time):
  TWELVE_MODAL_APP     Modal app name            (default "twelve-speedbench-base")
  TWELVE_MODAL_VOLUME  Modal volume for outputs  (default "twelve-cache")
  TWELVE_GPU           Modal GPU type            (default "A10G")

Run:   modal run --detach speed/speedbench_base.py --ref path/to/reference.wav [--arms A_baseline,BC_stack]
Fetch: modal volume get <volume> speedbench/<gpu>.json .
Note: Modal rejects a whole app on a card-less (free) account if ANY function declares an H100.
"""
import modal, os

APP_NAME = os.environ.get("TWELVE_MODAL_APP", "twelve-speedbench-base")
VOLUME_NAME = os.environ.get("TWELVE_MODAL_VOLUME", "twelve-cache")
GPU = os.environ.get("TWELVE_GPU", "A10G")

img = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        # Upstream model code. Pin a commit for reproducibility (see docs/FINETUNE.md for the one we used).
        "for i in 1 2 3 4 5; do git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS.git /opt/MOSS-TTS && break || { echo retry $i; rm -rf /opt/MOSS-TTS; sleep 8; }; done; test -d /opt/MOSS-TTS/.git",
        "pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e '/opt/MOSS-TTS[torch-runtime]'",
        "pip install librosa soundfile speechbrain faster-whisper",
    )
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
app = modal.App(APP_NAME, image=img)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

MODEL = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
BATCH = 14   # chunks per generate() call on a 24 GB card (28 OOMs at ~19 GB); OOM falls back to batch/2
INSTR = (" Speak very slowly and calmly, like a warm, caring meditation guide, with "
         "gentle, flowing, and expressive intonation, and soft unhurried phrasing.")

# 28 two-sentence chunks ~ a 5-minute slow-speech session (fixed, deterministic)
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

ALL_ARMS = {
    "A_baseline":   dict(refcache=False, fastdec=False, codec_bf16=False, lencap=False, compile=False, batch=14),
    "B_refcache":   dict(refcache=True,  fastdec=False, codec_bf16=False, lencap=False, compile=False, batch=14),
    "C_decode":     dict(refcache=False, fastdec=True,  codec_bf16=False, lencap=False, compile=False, batch=14),
    "D_codec_bf16": dict(refcache=False, fastdec=False, codec_bf16=True,  lencap=False, compile=False, batch=14),
    "E_lencap":     dict(refcache=False, fastdec=False, codec_bf16=False, lencap=True,  compile=False, batch=14),
    "BC_stack":     dict(refcache=True,  fastdec=True,  codec_bf16=False, lencap=False, compile=False, batch=14),
    "A_b7":         dict(refcache=False, fastdec=False, codec_bf16=False, lencap=False, compile=False, batch=7),
    "F_compile_b7": dict(refcache=False, fastdec=False, codec_bf16=False, lencap=False, compile="lt",  batch=7),
    "G_stack_b7":   dict(refcache=True,  fastdec=True,  codec_bf16=False, lencap=False, compile="lt",  batch=7),
}
DEFAULT_ARMS = "A_baseline,B_refcache,C_decode,D_codec_bf16,E_lencap,BC_stack"


def _bench(gpu_tag: str, ref_bytes: bytes, arm_names: list):
    import time, json, torch, torchaudio, soundfile as sf, numpy as np
    from transformers import AutoModel, AutoProcessor
    torch.backends.cuda.enable_cudnn_sdp(False)          # the vendor's own apps do this

    # torchcodec bypass: newer torchaudio routes file I/O through torchcodec, which cannot find FFmpeg
    # libs on slim images ("Could not load libtorchcodec"). The processor loads the reference clip via
    # torchaudio.load/info, so route those through soundfile (libsndfile).
    def _sf_load(path, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **kw):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True, start=int(frame_offset),
                           frames=(-1 if num_frames in (-1, None) else int(num_frames)))  # sf wants -1, never None
        wav = torch.from_numpy(np.ascontiguousarray(data.T if channels_first else data))
        return wav, int(sr)
    class _Info:
        def __init__(self, p):
            i = sf.info(str(p)); self.sample_rate = int(i.samplerate); self.num_frames = int(i.frames)
            self.num_channels = int(i.channels); self.bits_per_sample = 16; self.encoding = "PCM_S"
    torchaudio.load = _sf_load
    torchaudio.info = lambda p, **kw: _Info(p)
    OUT = "/cache/speedbench"; os.makedirs(OUT, exist_ok=True)
    ref_path = f"{OUT}/ref.wav"
    open(f"{OUT}/ref_in", "wb").write(ref_bytes)
    os.system(f"ffmpeg -hide_banner -loglevel error -y -i {OUT}/ref_in -t 20 -ar 24000 -ac 1 {ref_path}")

    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to("cuda").eval()
    SR = int(getattr(getattr(proc, "model_config", None), "sampling_rate", 48000) or 48000)
    n_vq = int(proc.model_config.n_vq)
    print(f"[{gpu_tag}] model loaded, SR={SR}, n_vq={n_vq}", flush=True)

    # --- lever plumbing -------------------------------------------------------
    orig_decode = proc.audio_tokenizer.decode
    def fast_decode(*a, **k):                 # C: full-sequence decode (no 8 s chunks)
        k["chunk_duration"] = None
        return orig_decode(*a, **k)
    ref_codes = None                          # B: encode reference once
    def get_ref(use_cache):
        nonlocal ref_codes
        if not use_cache: return ref_path
        if ref_codes is None:
            ref_codes = proc.encode_audios_from_path([ref_path], n_vq=n_vq)[0]
        return ref_codes
    compiled = {"mode": None}
    orig_local = model._decode_local_hidden_states_with_cache
    orig_lt = model.local_transformer
    def set_compile(mode):
        # "lt" = torch.compile(model.local_transformer, fullgraph=False), the proven module compile.
        # (A CUDA-graph "reduce-overhead" arm crashed with "output of CUDAGraphs overwritten"; removed.)
        if compiled["mode"] == mode: return
        model._decode_local_hidden_states_with_cache = orig_local
        model.local_transformer = orig_lt
        if mode == "lt":
            model.local_transformer = torch.compile(orig_lt, fullgraph=False)
        compiled["mode"] = mode

    import gc
    def _cleanup():
        gc.collect(); torch.cuda.empty_cache()

    calib = {}   # filled by A_baseline: frames-per-char for the calibrated length caps

    def render(chunks, *, refcache, fastdec, codec_bf16, lencap, seed=0, cap_flat=3072, batch=BATCH):
        # Render in groups of `batch`; every arm uses the same grouping so deltas stay attributable.
        torch.manual_seed(seed); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        proc.audio_tokenizer.decode = fast_decode if fastdec else orig_decode
        ref = get_ref(refcache)
        if lencap:  # 2 length buckets, each split into batch-sized groups
            s = sorted(chunks, key=len); h = len(s) // 2; groups = [s[:h], s[h:]]
        else:
            groups = [chunks]
        buckets = [g[i:i + batch] for g in groups for i in range(0, len(g), batch)]
        t_gen = 0.0; t_dec = 0.0; t_prep = 0.0; wavs = []; gen_frames = 0; chars = sum(len(c) for c in chunks)
        for b in buckets:
            # prompt build INCLUDES the reference encode (the ref-cache lever lives here) -> timed as prep_s
            torch.cuda.synchronize(); tp = time.perf_counter()
            conv = [[proc.build_user_message(text=c, reference=[ref], instruction=INSTR, language="English")] for c in b]
            feats = proc(conv, mode="generation")
            torch.cuda.synchronize(); t_prep += time.perf_counter() - tp
            # length cap CALIBRATED from the baseline's measured frames-per-char (a generic 0.87 tok/char
            # constant truncated slow speech: 243 s vs 307 s); 35 % headroom + 8 frames
            fpc = calib.get("fpc")
            cap = (int(max(len(c) for c in b) * fpc * 1.35) + 8) if (lencap and fpc) else cap_flat
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model.generate(input_ids=feats["input_ids"].cuda(), attention_mask=feats["attention_mask"].cuda(),
                                 max_new_tokens=cap, do_sample=True, audio_temperature=0.85, audio_top_k=50)
            torch.cuda.synchronize(); t_gen += time.perf_counter() - t0
            gen_frames += sum(int(g.shape[0]) - int(s) for s, g in out)   # generated (new) frames only
            t0 = time.perf_counter()
            if codec_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    msgs = proc.decode(out)
            else:
                msgs = proc.decode(out)
            torch.cuda.synchronize(); t_dec += time.perf_counter() - t0
            for m in msgs:
                a = m.audio_codes_list[0].float().cpu()
                a = a.mean(0, keepdim=True) if a.dim() == 2 and a.shape[0] > 1 else a.reshape(1, -1)
                wavs.append(a)
            del out, feats, msgs; _cleanup()
        audio = torch.cat(wavs, dim=1)
        return dict(prep_s=round(t_prep, 2), gen_s=round(t_gen, 2), decode_s=round(t_dec, 2),
                    total_s=round(t_prep + t_gen + t_dec, 2), audio_s=round(audio.shape[1] / SR, 1),
                    vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), n_chunks=len(chunks),
                    gen_frames=gen_frames, chars=chars,
                    ms_per_frame=round(1000.0 * t_gen / max(1, gen_frames), 3), batch=batch), audio

    ARMS = {k: ALL_ARMS[k] for k in arm_names}
    def _dump():   # write partial results after EVERY arm so a late crash cannot erase earlier arms
        json.dump(results, open(f"{OUT}/{gpu_tag}.partial.json", "w"), indent=1); vol.commit()
    results = {"gpu": gpu_tag, "attn": "sdpa"}
    keep_audio = {}
    for name, cfg in ARMS.items():
        try:
            set_compile(cfg["compile"])
        except Exception as e:
            results[name] = {"error": f"compile setup failed: {str(e)[:160]}"}; print(f"ARM {name}: SKIP {e}", flush=True); continue
        kw = {k: v for k, v in cfg.items() if k not in ("compile", "batch")}
        bs = int(cfg.get("batch", BATCH))
        try:
            def _run(b):
                if cfg["compile"]:
                    # warm-up at the SAME shapes as the timed run so recompiles land here; a server pays the
                    # compile once at boot, so report steady state
                    r_first, _ = render(CHUNKS, **kw, seed=1, batch=b); results[name + "_first"] = r_first
                return render(CHUNKS, **kw, batch=b)
            try:
                r, audio = _run(bs)
            except torch.cuda.OutOfMemoryError:
                _cleanup(); print(f"ARM {name}: OOM at batch {bs} -> retry at {max(1, bs // 2)}", flush=True)
                r, audio = _run(max(1, bs // 2))
        except Exception as e:
            _cleanup(); results[name] = {"error": str(e)[:200]}; print(f"ARM {name}: FAILED {e}", flush=True); _dump(); continue
        results[name] = r
        if name == "A_baseline" and r.get("gen_frames") and r.get("chars"):
            calib["fpc"] = r["gen_frames"] / r["chars"]; r["fpc_calibrated"] = round(calib["fpc"], 3)
        A = results.get("A_baseline", {})
        if name != "A_baseline" and A.get("audio_s") and r.get("audio_s", 0) < 0.9 * A["audio_s"]:
            r["WARN"] = "audio >10% shorter than baseline: a cap may be truncating"
        print(f"ARM {name}: {json.dumps(r)}", flush=True)
        if name in ("A_baseline", "BC_stack", "G_stack_b7"):
            keep_audio[name] = audio
            sf.write(f"{OUT}/{gpu_tag}_{name}_first60s.wav", audio[0, :SR * 60].numpy(), SR)
        _dump()
    set_compile(None)

    # coverage sanity (garbage gate) on the kept arms
    try:
        from faster_whisper import WhisperModel
        asr = WhisperModel("base", device="cuda", compute_type="float16")
        script_words = " ".join(CHUNKS).lower().split()
        for name, audio in keep_audio.items():
            a16 = torchaudio.functional.resample(audio, SR, 16000).squeeze().numpy()
            segs, _ = asr.transcribe(a16, language="en", beam_size=1)
            heard = " ".join(s.text for s in segs).lower().split()
            cov = len(set(heard) & set(script_words)) / max(1, len(set(script_words)))
            results[name]["asr_coverage"] = round(cov, 3)
            results[name]["asr_words"] = len(heard); results[name]["script_words"] = len(script_words)
    except Exception as e:
        results["asr_error"] = str(e)[:200]

    json.dump(results, open(f"{OUT}/{gpu_tag}.json", "w"), indent=1)
    vol.commit()
    print("=== RESULTS ===\n" + json.dumps(results, indent=1), flush=True)
    return results


@app.function(gpu=GPU, cpu=4.0, memory=65536, timeout=3600, volumes={"/cache": vol})
def bench(ref_bytes: bytes, arm_names: list):
    import traceback
    try: return _bench(GPU, ref_bytes, arm_names)
    except Exception: traceback.print_exc(); raise


@app.local_entrypoint()
def main(ref: str, arms: str = DEFAULT_ARMS):
    """--ref: any clean speech clip (wav/mp3) of the voice to clone; the first 20 s are used.
    Note: E_lencap needs A_baseline earlier in the list (it calibrates frames-per-char)."""
    names = [a.strip() for a in arms.split(",") if a.strip()]
    unknown = [a for a in names if a not in ALL_ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; choose from {list(ALL_ARMS)}")
    call = bench.spawn(open(os.path.expanduser(ref), "rb").read(), names)
    print(f"SPAWNED {GPU} bench: {call.object_id}")
