# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Runtime overlay on SGLang-Omni (license: see NOTICE); no upstream file is modified on disk.
"""Experimental small codec state banks sharing one immutable codec and graph pool.

Every bank uses the original four-row decoder path (three streams plus an
offline lane). Only the scheduler thread may switch banks. Requests keep a
bank/slot until release; no reference or acoustic code is changed.
"""
import functools
import threading


def install():
    import torch
    from sglang_omni.models.moss_tts_local import streaming_vocoder as module
    from sglang_omni.models.moss_tts_local import vocoder_cuda_graph as graphs
    Original=module._CodecStreamSession
    original_runner_init=graphs.MossVocoderCudaGraphRunner.__init__
    pool_context={'pool':None}

    def runner_init(self,*args,**kwargs):
        original_runner_init(self,*args,**kwargs)
        if pool_context['pool'] is not None:
            self._pool=pool_context['pool']
    graphs.MossVocoderCudaGraphRunner.__init__=runner_init

    def exclusive(method):
        @functools.wraps(method)
        def wrapped(self,*args,**kwargs):
            if not self._lock.acquire(blocking=False):
                raise RuntimeError('Concurrent access to codec state banks')
            try:
                return method(self,*args,**kwargs)
            finally:
                self._lock.release()
        return wrapped

    class BankedSession:
        def __init__(self,codec,*,stream_slots,offline_slots,n_vq):
            if stream_slots%3 or offline_slots!=1:
                raise ValueError('Codec banks require a multiple of three stream slots and one offline lane')
            self._codec=codec
            self._stream_slots=stream_slots
            self._banks=[]
            self._states=[]
            self._leased=set()
            self._closed=False
            self.warmup_attempted=False
            self._lock=threading.Lock()
            self._pool=torch.cuda.graph_pool_handle()
            for _ in range(stream_slots//3):
                for child in codec.modules():
                    if hasattr(child,'_streaming_state'):
                        child._streaming_state=None
                bank=Original(codec,stream_slots=3,offline_slots=1,n_vq=n_vq)
                states=[(child,child._streaming_state) for child in codec.modules()
                        if getattr(child,'_streaming_state',None) is not None]
                if not states:
                    raise RuntimeError('Codec bank contains no persistent streaming state')
                self._banks.append(bank);self._states.append(states)

        def _activate(self,index):
            # Startup capture and the serving scheduler can use different
            # threads sequentially. The external scheduler already serializes
            # calls; reject overlapping bank use rather than sharing state.
            for child,state in self._states[index]:
                child._streaming_state=state

        @exclusive
        def acquire(self):
            if self._closed:
                raise RuntimeError('Codec banks are closed')
            for index,bank in enumerate(self._banks):
                slot=bank.acquire()
                if slot is not None:
                    global_slot=index*3+slot
                    self._leased.add(global_slot)
                    return global_slot
            return None

        @exclusive
        def release(self,slot):
            if self._closed:
                return
            if slot not in self._leased:
                raise RuntimeError('Codec bank slot is not leased')
            index,local=divmod(slot,3)
            self._activate(index);self._banks[index].release(local)
            self._leased.remove(slot)

        @exclusive
        def warmup_cuda_graph(self,frames,*,min_free_gb=3.):
            self.warmup_attempted=True
            # Capture the common production chunk only. Rare partial tails
            # use the original eager path rather than retaining 100 graphs
            # per bank. Exact eager/graph parity is qualified separately.
            frames=[100] if 100 in frames else []
            if not frames:return []
            if self._closed:
                return []
            for index,bank in enumerate(self._banks):
                self._activate(index)
                pool_context['pool']=self._pool
                try:
                    bank.warmup_cuda_graph(frames,min_free_gb=min_free_gb)
                finally:
                    pool_context['pool']=None
            return self.captured_frames()

        def captured_frames(self):
            return sorted(set.intersection(*(set(b.captured_frames()) for b in self._banks)))

        def has_cuda_graph_runner(self):
            return all(b.has_cuda_graph_runner() for b in self._banks)

        @exclusive
        def step(self,slot_codes):
            if self._closed:
                raise RuntimeError('Codec banks are closed')
            groups={}
            for slot,codes in slot_codes.items():
                if slot not in self._leased:
                    raise RuntimeError('Unleased codec bank slot')
                index,local=divmod(slot,3)
                groups.setdefault(index,{})[local]=codes
            output={}
            for index,group in groups.items():
                self._activate(index)
                # Original step materializes its output on CPU before another
                # bank can replay the shared graph workspace.
                values=self._banks[index].step(group)
                output.update({index*3+slot:audio for slot,audio in values.items()})
            return output

        @exclusive
        def decode_offline(self,codes_list,**kwargs):
            index=min(range(len(self._banks)),key=lambda i:len(self._banks[i]._stream_slots_in_use))
            self._activate(index)
            return self._banks[index].decode_offline(codes_list,**kwargs)

        @exclusive
        def close(self):
            if self._closed:
                return
            for index,bank in enumerate(self._banks):
                self._activate(index);bank.close()
            self._closed=True

    module._CodecStreamSession=BankedSession
    return BankedSession
