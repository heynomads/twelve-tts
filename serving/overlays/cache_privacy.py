# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Disable cross-request prefix reuse for an engine that accepts private (user-supplied) recordings.

Loaded by the serving overlay before the engine is constructed. Leaves sampling, references, model
weights and GPU memory budgets unchanged. Refuses to start unless MOSS_REF_AUDIO_CACHE=0 and the radix
(prefix) cache is disabled, so one user's reference audio can never be reused for another request.
"""
import logging
import os


def install():
    from sglang_omni.models.moss_tts_local.engine_builder import MossTtsLocalEngineBuilder
    cls = MossTtsLocalEngineBuilder
    if getattr(cls, '_twelve_private_cache_guard', False):
        return
    previous_adjust, previous_customize = cls.adjust_overrides, cls.customize_server_args

    def adjust(self, overrides):
        previous_adjust(self, overrides)
        overrides['disable_radix_cache'] = True

    def verify(self, server_args):
        previous_customize(self, server_args)
        if os.environ.get('MOSS_REF_AUDIO_CACHE') != '0' or not server_args.disable_radix_cache:
            raise RuntimeError('Inline-reference speech requires reference and prefix caches disabled')
        logging.getLogger('sglang_omni').warning(
            'TWELVE_PRIVATE_CACHE ref_audio_cache=false disable_radix_cache=true')

    cls.adjust_overrides, cls.customize_server_args = adjust, verify
    cls._twelve_private_cache_guard = True
