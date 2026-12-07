# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runtime overlay on SGLang-Omni's MOSS-TTS Local request builder (license: see NOTICE).
"""Explicit, route-scoped binary stop control; native sampling defaults never change.

MOSS-TTS Local emits its stop decision on the TEXT channel. Requests may set
`stage_params.tts_engine.text_top_k = 1` (greedy stop decision, audio sampling untouched). The speech
adapter already carries stage_params, but sglang-omni 0.1.3 does not apply that mapping to its prepared
generation parameters; this overlay does, for the fine-tuned voice only. A separate
`clone_tts_engine.text_top_k = 1` is accepted for isolated inline-reference qualification. Unmodified
requests return the native kwargs object unchanged.

Environment: TWELVE_FT_VOICE (default voice_a).
"""
import functools
import json
import logging
import os

FT_VOICE = os.environ.get('TWELVE_FT_VOICE', 'voice_a').casefold()


def apply_stop_override(generation, params, tts_params):
    stages = params.get('stage_params') or {}
    clone_k = (stages.get('clone_tts_engine') or {}).get('text_top_k')
    if clone_k is not None:
        # A distinct stage name prevents a fine-tune request from acquiring this policy. No uploaded
        # identity or arbitrary sampling value enters the reference path.
        if (tts_params.get('uploaded_voice_name')
                or not isinstance(tts_params.get('ref_audio'), str)
                or not tts_params['ref_audio'].startswith('data:audio/wav;base64,')
                or (stages.get('tts_engine') or {}).get('text_top_k') is not None):
            raise ValueError('Reference stop override requires only an inline reference')
        if type(clone_k) is not int or clone_k != 1:
            raise ValueError('Reference stop override requires text_top_k=1')
        return {**generation, 'text_top_k': 1}
    stage = stages.get('tts_engine') or {}
    top_k = stage.get('text_top_k')
    if top_k is None:
        return generation
    if str(tts_params.get('uploaded_voice_name', '')).casefold() != FT_VOICE:
        raise ValueError('The stop override is limited to the fine-tuned voice')
    if type(top_k) is not int or top_k != 1:
        raise ValueError('The fine-tune stop override requires text_top_k=1')
    return {**generation, 'text_top_k': 1}


def install():
    from sglang_omni.models.moss_tts_local import request_builders
    original = request_builders.build_generation_kwargs
    if getattr(original, '_twelve_stop_override', False):
        return

    @functools.wraps(original)
    def build_generation_kwargs(params, *, tts_params):
        native = original(params, tts_params=tts_params)
        result = apply_stop_override(native, params, tts_params)
        if result is not native:
            logging.getLogger('sglang_omni').warning('MOSS_STOP_POLICY %s', json.dumps({
                'voice': ('fine-tune' if tts_params.get('uploaded_voice_name')
                          else 'inline-reference'), 'text_top_k': result['text_top_k'],
                'text_temperature': result['text_temperature'],
                'text_top_p': result['text_top_p'],
                'audio_temperature': result['audio_temperature'],
                'audio_top_p': result['audio_top_p'],
                'audio_top_k': result['audio_top_k'],
                'audio_repetition_penalty': result['audio_repetition_penalty'],
            }))
        return result

    build_generation_kwargs._twelve_stop_override = True
    request_builders.build_generation_kwargs = build_generation_kwargs
