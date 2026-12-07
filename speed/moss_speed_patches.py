# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Attribution: this module patches OpenMOSS MOSS-TTS model code (Apache-2.0) at RUNTIME.
# `attn_forward` and `lt_forward` below mirror the structure of the upstream
# `moss_tts_local/modeling_moss_tts.py` (v1 Local variant) minus its forced no-cache path.
# No upstream file is vendored or modified on disk.
"""
moss_speed_patches: the MEASURED MOSS-TTS speed levers as importable, reversible runtime patches.
No retraining, no file surgery. Measured 2 Sep 2026 on an A10G (numbers in docs/SPEED.md).

TRACK F  (fine-tuned checkpoints whose bundled code is the v1 `moss_tts_local` variant,
          i.e. config model_type "moss_tts_delay", class MossTTSDelayModel):
    enable_v1_painter_cache(model)   -31 % session wall-clock  (gen 42.9 -> 28.8 s)
    compile_painter(model)           -13 % alone on A10G; with the cache -> -47 % total (47.4 -> 25.3 s)
    ASR coverage unchanged (0.947). NOT bit-identical (bf16 numerics differ with a KV cache):
    a blind listening test against a stock-vs-stock control pair is the ship gate.
    Applies to the direct-transformers path only (SGLang-Omni runs its own kernels).

TRACK P  (base MOSS-TTS-Local-Transformer-v1.5 + reference clip):
    fast_codec_decode(proc)          decode -46 %  (7.44 -> 4.05 s per ~5-min session)
    precompute_reference_codes(...)  encode the reference ONCE per voice, pass the tensor
    (the v1.5 painter cache is already upstream: do NOT apply enable_v1_painter_cache there)

BOTH:
    torchaudio_soundfile_shim()      needed wherever torchaudio routes I/O through torchcodec
                                     without compatible FFmpeg libs (e.g. slim Debian images).

Typical use (Track F):
    from moss_speed_patches import *
    torchaudio_soundfile_shim()
    proc  = AutoProcessor.from_pretrained(CKPT_DIR, trust_remote_code=True)
    model = AutoModel.from_pretrained(CKPT_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").cuda().eval()
    enable_v1_painter_cache(model); compile_painter(model); fast_codec_decode(proc)
"""
import sys
import torch


# ----------------------------------------------------------------------------- shared helpers
def torchaudio_soundfile_shim():
    """Route torchaudio.load / .info through soundfile (libsndfile). torchaudio's default
    num_frames=-1 must map to sf.read(frames=-1), never None (that crashes soundfile)."""
    import torchaudio, soundfile as sf, numpy as np

    def _load(path, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **kw):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True, start=int(frame_offset),
                           frames=(-1 if num_frames in (-1, None) else int(num_frames)))
        return torch.from_numpy(np.ascontiguousarray(data.T if channels_first else data)), int(sr)

    class _Info:
        def __init__(self, p):
            i = sf.info(str(p))
            self.sample_rate = int(i.samplerate); self.num_frames = int(i.frames)
            self.num_channels = int(i.channels); self.bits_per_sample = 16; self.encoding = "PCM_S"

    torchaudio.load = _load
    torchaudio.info = lambda p, **kw: _Info(p)


def fast_codec_decode(proc):
    """Track P Tier-1: the processor's decode_audio_codes hardcodes chunk_duration=8 (sequential
    8-second streaming decode). Force full-sequence decode: -46 % decode time, same audio."""
    tok = proc.audio_tokenizer
    if getattr(tok, "_twelve_fast_decode", False):
        return proc
    orig = tok.decode

    def _decode(*a, **k):
        k["chunk_duration"] = None
        return orig(*a, **k)

    tok.decode = _decode
    tok._twelve_fast_decode = True
    return proc


def precompute_reference_codes(proc, wav_path, n_vq=None):
    """Track P Tier-1: encode the reference clip ONCE per voice; pass the returned [T, n_vq] tensor
    as build_user_message(reference=[codes]). _resolve_audio_items passes tensors through untouched
    and only re-encodes paths (28x per session otherwise)."""
    n_vq = int(n_vq if n_vq is not None else proc.model_config.n_vq)
    return proc.encode_audios_from_path([str(wav_path)], n_vq=n_vq)[0]


# ----------------------------------------------------------------------------- Track F: v1 painter cache
class CachedLocal(torch.nn.Module):
    """Per-frame KV cache for the v1 local transformer ("painter"). The v1 generate loop calls
    local_transformer 33x per frame with a GROWING (B, t, D) prefix (torch.cat each step). t == 1
    starts a frame (reset the cache and run the prefix); afterwards decode only the new last
    position against the cache. Exact for the caller, which uses only [:, -1, :] after
    position-wise MLP/LN (returning (B, 1, D) is sufficient)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.cache = None
        self.n = 0

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kw):
        from transformers import DynamicCache
        B, t, D = inputs_embeds.shape
        if t == 1 or self.cache is None or self.n != t - 1:
            self.cache = DynamicCache()
            out = self.inner(inputs_embeds=inputs_embeds, past_key_values=self.cache, use_cache=True)
        else:
            out = self.inner(inputs_embeds=inputs_embeds[:, -1:, :], past_key_values=self.cache, use_cache=True)
        self.n = t
        return out


def _make_v1_forwards(mod):
    """Cache-aware replacements for MossTTSAttentionWithoutPositionalEmbedding.forward and
    MossTTSLocalTransformer.forward (v1). `mod` = the bundled modeling module (for its attention fns)."""
    from transformers import DynamicCache
    from transformers.modeling_outputs import BaseModelOutputWithPast

    def attn_forward(self, hidden_states, position_embeddings, attention_mask, past_key_value=None,
                     cache_position=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx, {"cache_position": cache_position})
        iface = (mod.eager_attention_forward if self.config._attn_implementation == "eager"
                 else mod.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation])
        q_len = q.shape[2]
        kwargs.pop("output_attentions", None)
        # A 1-token decode must attend to ALL cached keys: SDPA's top-left causal mask with
        # q_len=1 would let it see only key 0. The module is position-free (no rotary), so no offsets.
        out, w = iface(self, q, k, v, is_causal=(q_len > 1), attention_mask=None, dropout=0.0,
                       scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
        return self.o_proj(out.reshape(*input_shape, -1).contiguous()), w

    def lt_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                   inputs_embeds=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                   cache_position=None, **kw):
        use_cache = bool(use_cache)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if cache_position is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device)
        h = inputs_embeds
        for layer in self.layers[: self.config.num_hidden_layers]:
            h = layer(h, attention_mask=None, position_ids=None, past_key_value=past_key_values,
                      output_attentions=False, use_cache=use_cache, cache_position=cache_position,
                      position_embeddings=None)
            if isinstance(h, tuple):
                h = h[0]
        h = self.norm(h)
        return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=past_key_values if use_cache else None)

    return attn_forward, lt_forward


def is_v1_local_model(model):
    """True for checkpoints bundling the v1 `moss_tts_local` code (painter cache forcibly disabled)."""
    lt = getattr(model, "local_transformer", None)
    return lt is not None and not hasattr(model, "_decode_local_hidden_states_with_cache")


def enable_v1_painter_cache(model):
    """Re-enable the v1 painter KV cache (measured -31 % wall-clock). Reversible via disable_v1_painter_cache."""
    if not is_v1_local_model(model):
        raise ValueError("Not a v1 moss_tts_local-class model (v1.5 already caches the painter); do not apply.")
    if isinstance(model.local_transformer, CachedLocal):
        return model
    LT = type(model.local_transformer)
    ATT = type(model.local_transformer.layers[0].self_attn)
    mod = sys.modules[LT.__module__]
    if not hasattr(model, "_twelve_orig"):
        model._twelve_orig = {"lt_forward": LT.forward, "attn_forward": ATT.forward, "local": model.local_transformer}
    attn_forward, lt_forward = _make_v1_forwards(mod)
    LT.forward = lt_forward
    ATT.forward = attn_forward
    model.local_transformer = CachedLocal(model.local_transformer)
    return model


def disable_v1_painter_cache(model):
    o = getattr(model, "_twelve_orig", None)
    if not o:
        return model
    LT = type(o["local"]); ATT = type(o["local"].layers[0].self_attn)
    LT.forward = o["lt_forward"]; ATT.forward = o["attn_forward"]
    model.local_transformer = o["local"]
    return model


def compile_painter(model):
    """The proven arm: torch.compile(local_transformer, fullgraph=False). Do NOT use
    mode="reduce-overhead" (CUDA graphs crash the stepwise loop). If the cache wrapper is installed,
    compile its inner module. Pay the compile once at boot with a full-shape warm-up render."""
    lt = model.local_transformer
    if isinstance(lt, CachedLocal):
        lt.inner = torch.compile(lt.inner, fullgraph=False)
    else:
        model.local_transformer = torch.compile(lt, fullgraph=False)
    return model


__all__ = ["torchaudio_soundfile_shim", "fast_codec_decode", "precompute_reference_codes",
           "enable_v1_painter_cache", "disable_v1_painter_cache", "compile_painter", "is_v1_local_model",
           "CachedLocal"]
