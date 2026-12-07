# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runtime overlay on SGLang-Omni's MOSS-TTS Local pipeline (license: see NOTICE); no upstream file is modified.
"""Two full BF16 models in one SGLang-Omni pipeline, with a shared vocoder and isolated model processes.

  ft     the fine-tuned checkpoint. Conditioned ONLY on pinned, integrity-checked reference codes from
         reference-bank.json (runtime encoding is refused), so its voice cannot drift with an upload.
  clone  the public base model. Accepts an uncached inline reference per request (user voices,
         reference-cloned voices). Prefix/reference caches are disabled for privacy (cache_privacy.py).

Stage graph: preprocessing (selector) -> {ft|clone}_preprocessing -> {tts_engine|clone_tts_engine} -> vocoder.
The fine-tune engine keeps the stage name `tts_engine`, so request-level `stage_params.tts_engine` reaches it.

Environment (inside the container):
  TWELVE_FT_VOICE   alias of the fine-tuned voice (request `voice`)     [voice_a]
  TWELVE_FT_PATH    fine-tuned checkpoint dir                         [/ck]
  TWELVE_BASE_PATH  base model dir                                    [/base]
  reference bank:   /research/reference-bank.json + /research/<file>.pt  (serving root mounted at /research)
"""
import hashlib
import json
import os
import logging
from pathlib import Path

FT_ALIAS = os.environ.get('TWELVE_FT_VOICE', 'voice_a')
ROUTES = {
    FT_ALIAS.casefold(): ('ft', FT_ALIAS),
}
MODELS = {'ft': os.environ.get('TWELVE_FT_PATH', '/ck'), 'clone': os.environ.get('TWELVE_BASE_PATH', '/base')}
BANK = Path('/research/reference-bank.json')


def identity(payload):
    params = (payload.request.metadata or {}).get('tts_params') or {}
    alias = str(params.get('uploaded_voice_name', '')).strip().casefold()
    if alias in ROUTES:
        return alias, ROUTES[alias]
    if params.get('ref_audio') and not alias:
        return '', ('clone', '')
    raise ValueError('The dual service requires the fine-tune alias or an inline base reference')


def select_payload(payload):
    identity(payload)  # Validate before any model or codec allocation.
    return payload


def route(request_id, payload):
    _, (role, _) = identity(payload)
    return role + '_preprocessing'


def create_selector(model_path, *, max_concurrency=16):
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
    return SimpleScheduler(select_payload, max_concurrency=max_concurrency)


def create_preprocessing_executor(model_path, *, max_concurrency=16, **kwargs):
    import torch
    from sglang_omni.models.moss_tts_local import stages, request_builders
    role = next((name for name, path in MODELS.items() if path == model_path), None)
    if role is None:
        raise ValueError('Unrecognized qualified model path')
    # Each model remains in its own process. Keep the fixed two-row numerical path, the retention
    # allowlist (MOSS_REFERENCE_RETENTION_VOICES) and the private-cache safeguards.
    os.environ['MOSS_REFERENCE_RETENTION_ENABLED'] = '1'
    os.environ['SGLANG_INIT_NEW_TOKEN_RATIO'] = '1.0'
    os.environ['SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR'] = '1.0'
    os.environ['SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION'] = '32768'
    from flashinfer_overlay import install as correction
    from stop_sampling import install as stop_policy
    from cache_privacy import install as privacy
    correction(); stop_policy()
    if role == 'clone':
        privacy()
    if role == 'clone':
        # Real inline references, with caching disabled, use the stock production encoder.
        return stages.create_preprocessing_executor(model_path,
            max_concurrency=2, encode_batch_size=1, ref_audio_cache=False)
    records = json.loads(BANK.read_text())
    allowed = {alias: reference for alias, (engine, reference) in ROUTES.items() if engine == role}
    codes = {}
    for alias, reference in allowed.items():
        record = records[reference]
        if Path(record['file']).name != record['file']:
            raise ValueError('Unsafe reference bank path')
        value = torch.load(BANK.parent / record['file'], map_location='cpu', weights_only=True)
        if value.dtype != torch.int64 or value.ndim != 2 or value.shape[1] != 12:
            raise ValueError('Incompatible reference codes')
        if int(value.min()) < 0 or int(value.max()) >= 1024:
            raise ValueError('Reference token outside the codec vocabulary')
        if hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest() != record['sha256']:
            raise ValueError('Reference integrity mismatch')
        codes[alias] = value
    stages._configure_pipeline_threads(max(int(max_concurrency), 1))
    processor = stages._load_moss_tts_local_processor(model_path)
    if int(processor.model_config.n_vq) != 12:
        raise ValueError('Model uses an incompatible code layout')

    class NoEnrollmentEncoder:
        def encode(self, *args, **kwargs):
            raise ValueError('The fine-tune route accepts verified reference codes only')
        encode_data_uri = encode

    # Each preprocessing/AR pair has its own process and PreparedRequestQueue.
    stages.set_moss_tts_local_preprocessing_context(processor=processor, reference_encoder=NoEnrollmentEncoder())
    original = request_builders.build_moss_tts_local_state

    def build(payload):
        alias, (selected_role, _) = identity(payload)
        if selected_role != role:
            raise ValueError('Voice reached the wrong model process')
        if alias not in codes:
            raise ValueError('Unrecognized catalogue reference')
        reference_codes = codes[alias].clone()
        state = original(payload)
        state.ref_audio = reference_codes
        # A research-only stop override addressed to this role's own stage name is refused here;
        # the fine-tune's text_top_k=1 stop policy goes through stop_sampling.py on `tts_engine`.
        params = payload.request.params or {}
        stop = ((params.get('stage_params') or {}).get(role + '_tts_engine') or {}).get('text_top_k')
        if stop is not None:
            raise ValueError('Invalid stop comparison for the fine-tune route')
        logging.getLogger('sglang_omni').warning('PRIVATE_MODEL_REQUEST %s', json.dumps({
            'role': role, 'alias': alias, 'model_path': model_path,
            'reference_sha256': hashlib.sha256(reference_codes.contiguous().numpy().tobytes()).hexdigest(),
            'text_sha256': hashlib.sha256(state.text.encode()).hexdigest(),
            'instruction': state.instructions,
            'generation': state.generation_kwargs,
            'retention_runtime': os.environ.get('MOSS_REFERENCE_RETENTION_ENABLED'),
        }))
        return state

    request_builders.build_moss_tts_local_state = build
    return stages.SimpleScheduler(stages.preprocess_moss_tts_local_payload,
        abort_callback=stages.cleanup_prepared_moss_tts_local_request, max_concurrency=max_concurrency)


def install():
    from sglang_omni.models.moss_tts_local import config
    from sglang_omni.config import StageConfig, StageResourceConfig, StageRuntimeConfig, SGLangServerArgsConfig
    package = 'sglang_omni.models.moss_tts_local.stages'

    def runtime(fraction, *, ar=False):
        # Qualified on one 48 GB RTX A6000: ft AR .30 (static .28), clone AR .26 (static .24), vocoder .26.
        return StageRuntimeConfig(resources=StageResourceConfig(total_gpu_memory_fraction=fraction),
            sglang_server_args=SGLangServerArgsConfig(mem_fraction_static=(.28 if fraction == .30 else .24) if ar else None))

    def stage_list(*, codec_device, colocated):
        result = [StageConfig(name='preprocessing', process='selector', factory='shared_pipeline.create_selector',
            factory_args={'max_concurrency': 16}, next=[r + '_preprocessing' for r in MODELS], route_fn='shared_pipeline.route')]
        for role, path in MODELS.items():
            engine = 'tts_engine' if role == 'ft' else role + '_tts_engine'
            result.extend([
                StageConfig(name=role + '_preprocessing', process=role, factory='shared_pipeline.create_preprocessing_executor',
                    factory_args={'model_path': path, 'max_concurrency': 16}, gpu=0, runtime=runtime(.005 if role == 'ft' else .06), next=engine),
                StageConfig(name=engine, process=role, factory=package + '.create_sglang_tts_engine_executor',
                    factory_args={'model_path': path, 'dtype': 'bfloat16', 'codec_mem_reserve': 0.,
                        'server_args_overrides': {'max_total_tokens': 16384, **({} if role == 'ft' else {'max_running_requests': 2, 'cuda_graph_bs': [1, 2], 'cuda_graph_bs_decode': [1, 2]})}},
                    gpu=0, runtime=runtime(.30 if role == 'ft' else .26, ar=True), next='vocoder', stream_to=['vocoder']),
            ])
        result.append(StageConfig(name='vocoder', process='shared_codec', factory=package + '.create_vocoder_executor',
            factory_args={'model_path': MODELS['ft'], 'device': codec_device, 'stream_slots': 6, 'max_batch_size': 1,
                'stream_chunk_frames': 100, 'coalesce_floor_frames': 100, 'cuda_graph_frames': [100]},
            gpu=0, runtime=runtime(.26), terminal=True, can_accept_stream_before_payload=True))
        return result

    config._stages = stage_list
    edges = {('preprocessing', r + '_preprocessing') for r in MODELS}
    edges.update((('tts_engine' if r == 'ft' else r + '_tts_engine'), 'vocoder') for r in MODELS)
    config.MossTTSLocalPipelineConfig.process_safe_edges = classmethod(lambda cls: frozenset(edges))
    config.MossTTSLocalPipelineConfig.process_edge_resources = classmethod(lambda cls: {})
