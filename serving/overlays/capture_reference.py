# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runtime overlay on SGLang-Omni's MOSS-TTS Local request builders (license: see NOTICE).
"""Capture a voice's reference codes EXACTLY as the production engine encodes them.

Install this overlay (import it from sitecustomize.py) on a capture run, upload the voice's reference WAV
under its name, and send one request. The observer records the encoder's output without altering the
returned tensors, saves <alias>.reference.pt and updates reference-bank.json in /research (the serving root).
Those pinned codes are what overlays/shared_pipeline.py later loads for the fine-tune route.

Why: a CPU re-encode (or another precision/thread setting) does not necessarily reproduce the codes the
GPU encoder produced inside a fully initialized SGLang process; in one measured case a re-encode differed in
1,625 of 3,888 codes. Capture with float32 matmul precision 'highest' and 1 torch thread, and never run a
GPU capture next to live traffic on a nearly full card.

Environment: TWELVE_CAPTURE_VOICES = comma-separated voice names to capture (default "voice_a").
"""
import hashlib, json, os, threading
from pathlib import Path


def install():
    import torch
    from sglang_omni.models.moss_tts_local import request_builders as rb
    root = Path('/research'); context = threading.local(); lock = threading.Lock()
    prepare = rb._prepare_moss_tts_local_request
    message = rb._build_processor_message
    names = [n.strip() for n in os.environ.get('TWELVE_CAPTURE_VOICES', 'voice_a').split(',') if n.strip()]
    # Speech API stores uploaded_voice_name normalized; match case-insensitively.
    aliases = {n.casefold(): n for n in names}

    def observing_prepare(payload, **kwargs):
        params = (payload.request.metadata or {}).get('tts_params') or {}
        context.alias = aliases.get(str(params.get('uploaded_voice_name', '')).casefold())
        try:
            result = prepare(payload, **kwargs)
            rows = result.prompt_rows if hasattr(result, 'prompt_rows') else None
            if rows is not None:
                with (root / 'observed-prompts.jsonl').open('a') as f:
                    f.write(json.dumps({'voice': context.alias, 'shape': list(rows.shape),
                        'sha256': hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()}) + '\n')
            return result
        finally: context.alias = None

    def observing_message(processor, state, reference_encoder=None):
        if reference_encoder is None: return message(processor, state, reference_encoder)

        class Observer:
            def capture(self, result):
                alias = context.alias
                if alias not in names: raise RuntimeError('Unexpected capture voice')
                value = result.detach().cpu().to(torch.int64).contiguous()
                sha = hashlib.sha256(value.numpy().tobytes()).hexdigest()
                with lock:
                    p = root / 'reference-bank.json'; bank = json.loads(p.read_text()) if p.exists() else {}
                    if alias in bank and bank[alias]['sha256'] != sha:
                        raise RuntimeError('Reference encoding changed within the same runtime')
                    filename = alias + '.reference.pt'; torch.save(value, root / filename)
                    bank[alias] = {'file': filename, 'shape': list(value.shape), 'sha256': sha,
                        'encoder': 'Captured unchanged production preprocessing inside the fully initialized SGLang process',
                        'torch_matmul_precision': torch.get_float32_matmul_precision(),
                        'torch_default_dtype': str(torch.get_default_dtype()), 'torch_threads': torch.get_num_threads()}
                    p.write_text(json.dumps(bank, indent=2) + '\n')
                return result
            def encode(self, path): return self.capture(reference_encoder.encode(path))
            def encode_data_uri(self, data): return self.capture(reference_encoder.encode_data_uri(data))
        return message(processor, state, Observer())

    rb._prepare_moss_tts_local_request = observing_prepare
    rb._build_processor_message = observing_message
