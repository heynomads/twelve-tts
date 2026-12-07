# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runtime overlay on SGLang / SGLang-Omni / FlashInfer internals (licenses: see NOTICE); nothing is modified on disk.
# Validated ONLY with sglang 0.5.16, sglang-omni 0.1.3, flashinfer-python 0.6.14, torch 2.11.0 (single GPU, BF16,
# 32 query heads, 8 KV heads, head dim 128, page size 1). Any version change can break it: re-qualify.
# Adaptive reference retention ("C"): see docs/SERVING.md. Requests opt in by voice name
# (MOSS_REFERENCE_RETENTION_VOICES, comma-separated).
"""Opt-in native-backend serving probe; no installed packages modified."""
import json
import os
import torch
from retention_state import RetentionState
from flashinfer_retention import apply_retention
_active=None

def install():
    from sglang_omni.models.moss_tts_local.engine_builder import MossTtsLocalEngineBuilder as Builder
    old_adjust=Builder.adjust_overrides
    def adjust(self,overrides):
        old_adjust(self,overrides)
        overrides['attention_backend']='flashinfer'
        overrides['page_size']=1
        # Keep the numerical path fixed as the second active stream joins/leaves.
        # The app admits two render jobs; a third request waits for capacity.
        overrides['enable_deterministic_inference']=False
        overrides['max_running_requests']=2
        overrides['cuda_graph_bs_decode']=[2]
        overrides['cuda_graph_bs']=[2]
        self.prefill_coalesce_requests=1
    Builder.adjust_overrides=adjust
    old_post=Builder.post_scheduler_setup
    def post_setup(self,scheduler,model_runner):
        old_post(self,scheduler,model_runner)
        from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
        tracker=scheduler.new_token_ratio_tracker
        context=int(scheduler.model_config.context_len)
        capacity=int(scheduler.max_total_num_tokens)
        if capacity < 2*context:
            raise RuntimeError('Dual MOSS requires token capacity for two full contexts')
        if not (tracker.init==tracker.min==tracker.current==1. and tracker.decay==0.):
            raise RuntimeError('Reference retention requires full-completion token reservation')
        if CLIP_MAX_NEW_TOKENS<context:
            raise RuntimeError('Reference retention requires reservation estimation >= model context')
        print('MOSS_RETENTION_ADMISSION',json.dumps({'ratio':tracker.current,'context':context,
            'reservation_estimation_cap':CLIP_MAX_NEW_TOKENS,'token_capacity':capacity}),flush=True)
    Builder.post_scheduler_setup=post_setup
    from sglang_omni.models.moss_tts_local.state_pool import MossTTSLocalDecodeStatePool as Pool
    from sglang_omni.models.moss_tts_local.model_runner import MossTTSLocalModelRunner as Runner
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend as Backend
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    old_init,old_reset,old_release=Pool.__init__,Pool.reset_row,Pool.release_row
    old_prefill,old_before=Runner.custom_prefill_forward,Runner.before_decode
    old_attention=Backend.forward_decode

    def pool_init(self,*args,**kwargs):
        global _active
        old_init(self,*args,**kwargs)
        self.retention=RetentionState(self);_active=self.retention
        print('MOSS_REFERENCE_RETENTION c1 flashinfer',self.num_rows,flush=True)

    def reset(self,row):
        old_reset(self,row)
        if hasattr(self,'retention'):self.retention.clear(row)

    def release(self,rid):
        r=self.retention;row=self.row_for(rid)
        if row is not None and rid in r.initialized:
            s=r.state[:,row].detach().cpu()
            print('MOSS_RETENTION_RESULT',json.dumps({'rid':rid,'enabled':rid in r.active_rids,
                'calibration_count':s[:,:,1].min().item(),'gain_mean':s[:,:,2].mean().item(),
                'gain_max':s[:,:,2].max().item()}),flush=True)
            r.initialized.discard(rid)
            r.active_rids.discard(rid)
        return old_release(self,rid)

    def prefill(self,forward_batch,schedule_batch,requests):
        for sched in requests:
            if int(sched.data.generation_steps)>0 and RetentionState.enabled_for(sched):
                raise RuntimeError('Full-completion reservation was violated: reference retention cannot silently resume a retracted request')
        result=old_prefill(self,forward_batch,schedule_batch,requests)
        for sched in requests:self.model._state_pool.retention.configure(sched)
        return result

    def before(self,forward_batch,schedule_batch,requests,**kwargs):
        result=old_before(self,forward_batch,schedule_batch,requests,**kwargs)
        r=self.model._state_pool.retention;r.routes.fill_(r.pool.padding_row)
        if requests:r.routes[:len(requests)].copy_(forward_batch.moss_pool_row_t)
        return result

    def attention(self,q,k,v,layer,forward_batch,save_kv_cache=True):
        r=_active
        if r is None:return old_attention(self,q,k,v,layer,forward_batch,save_kv_cache)
        if (self.use_sliding_window_kv_pool or self.decode_uses_dequant_workspace
            or layer.is_cross_attention or layer.k_scale_float is not None
            or layer.v_scale_float is not None or layer.logit_cap not in (None,0,0.)):
            raise RuntimeError('Unsupported FlashInfer reference-retention attention configuration')
        if k is not None:
            if save_kv_cache:
                self.token_to_kv_pool.set_kv_buffer(layer,
                    KVWriteLoc(forward_batch.out_cache_loc,self.forward_metadata.swa_out_cache_loc),
                    k,v,*self._kv_write_scales(layer))
        wrapper=self.forward_metadata.decode_wrappers[self._get_wrapper_idx(layer)]
        kv_cache=self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        query=q.contiguous().view(-1,layer.tp_q_head_num,layer.head_dim)
        out,lse=wrapper.forward_return_lse(query,kv_cache,sm_scale=layer.scaling,
            logits_soft_cap=layer.logit_cap,k_scale=layer.k_scale_float,v_scale=layer.v_scale_float)
        apply_retention(query,self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),out,lse,
            forward_batch.seq_lens,forward_batch.req_pool_indices,self.req_to_token_pool.req_to_token,
            r.routes,r.meta,r.state[layer.layer_id],layer.scaling)
        return out.view(-1,layer.tp_q_head_num*layer.head_dim)

    Pool.__init__,Pool.reset_row,Pool.release_row=pool_init,reset,release
    Runner.custom_prefill_forward,Runner.before_decode=prefill,before
    Backend.forward_decode=attention
