# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# REJECTED EXPERIMENT, kept as a documented negative result (docs/FINDINGS.md): attenuate attention to OLD
# generated history (keys older than 250 frames fade to 0.25 odds by 375 frames) to fight late-take monotony.
# Listening verdict: "substantially worse". Same validated versions as serving/overlays/flashinfer_overlay.py.
"""Generated-history attenuation state, isolated per request and reset on reuse."""
import hashlib,json,pathlib
import torch
import numpy as np
MODES={'history_control':0,'history_active':1}

class RetentionState:
    def __init__(self,pool):
        self.pool=pool;self.rows=pool.num_rows;self.layers=len(pool.model.model.layers)
        self.heads=32;self.enabled=True
        self.meta=torch.zeros(self.rows,4,dtype=torch.int32,device=pool.device)
        self.state=torch.zeros(self.layers,self.rows,32,3,dtype=torch.float32,device=pool.device)
        self.state[:,:,:,2]=1.
        self.trace=torch.full((self.layers,self.rows,512,32,2),-1.,dtype=torch.float32,device=pool.device)
        self.routes=torch.full((self.rows,),pool.padding_row,dtype=torch.int64,device=pool.device)
        self.initialized=set();self.active_rids=set();self.request_modes={}
    def clear(self,row):
        self.meta[row].zero_();self.state[:,row].zero_();self.state[:,row,:,2]=1.;self.trace[:,row].fill_(-1.)
    @staticmethod
    def voice(sched):
        return str(((sched.data.stage_payload.request.metadata or {}).get('tts_params') or {}).get('uploaded_voice_name','')).casefold()
    @staticmethod
    def enabled_for(sched):
        return RetentionState.voice(sched) in MODES
    def configure(self,sched):
        row=self.pool.acquire_row(sched.request_id)
        ids=sched.data.prompt_rows[:,0].detach().cpu()
        positions=(ids==int(self.pool.model.config.audio_user_slot_token_id)).nonzero().flatten()
        voice=self.voice(sched)
        if voice not in MODES or not positions.numel():raise RuntimeError('Missing exact diagnostic voice/reference span')
        begin,end=int(positions[0]),int(positions[-1])+1
        if end-begin!=positions.numel():raise RuntimeError('Reference span is not contiguous')
        self.meta[row].copy_(torch.tensor([begin,end,len(ids),MODES[voice]],device=self.pool.device,dtype=torch.int32))
        self.initialized.add(sched.request_id);self.active_rids.add(sched.request_id)
        self.request_modes[sched.request_id]=voice
    def save_trace(self,rid,row):
        values=self.trace[:,row].detach().cpu().numpy()
        folder=pathlib.Path('/research/telemetry');folder.mkdir(exist_ok=True)
        f=folder/(hashlib.sha256(str(rid).encode()).hexdigest()+'.npz')
        np.savez_compressed(f,values=values,frame_indices=np.arange(512)*16)
        print('HISTORY_TRACE_RESULT',json.dumps({'rid':str(rid),'voice':self.request_modes.pop(rid),
            'channels':['old_generated_probability_before','probability_removed_if_active'],
            'file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
            'shape':list(values.shape),'sampled_frames':int((values[:,:,:,0]>=0).any(axis=(0,2)).sum())}),flush=True)
