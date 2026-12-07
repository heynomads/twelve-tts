# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# Triton kernel applied after FlashInfer decode attention. See flashinfer_overlay.py for the validated versions.
# Policy: calibrate the mean reference-attention probability per layer/head between frames 750 and 1500
# (60-120 s at 12.5 Hz, sampled every 16 frames); after frame 1500 ramp over 375 frames (30 s, smoothstep)
# toward the odds gain that restores that early mass; gain bounded to [1, 4]; heads with early mass < .005
# are left untouched. Prompt text, full history and EOS are never altered.
"""Reference-only exact attention reweighting around native FlashInfer decode.

The native result and its base-2 logsumexp already include all history. Mixing
reference-only attention by its measured original probability is algebraically
identical to adding log(gain) to reference logits; BF16 output rounding differs.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def retain(Q,K,V,Out,LSE,SeqLens,ReqRows,ReqTokens,Routes,Meta,State,
           QS:tl.constexpr,KS:tl.constexpr,KHS:tl.constexpr,VS:tl.constexpr,VHS:tl.constexpr,
           OS:tl.constexpr,LS:tl.constexpr,RTS:tl.constexpr,H:tl.constexpr,KH:tl.constexpr,
           D:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1)
    row=tl.load(Routes+b)
    begin=tl.load(Meta+row*4);end=tl.load(Meta+row*4+1);plen=tl.load(Meta+row*4+2)
    step=tl.load(SeqLens+b)-plen
    valid=end>begin
    sample=(step>=750)&(step%16==0)
    ptr=State+(row*H+h)*3
    total=tl.load(ptr);count=tl.load(ptr+1);gain=tl.load(ptr+2)
    if valid&(sample|(step>1500)):
        req=tl.load(ReqRows+b);dd=tl.arange(0,D)
        q=tl.load(Q+b*QS+h*D+dd).to(tl.float32)
        m=-float('inf');s=0.;acc=tl.full((D,),0.,tl.float32)
        for first in range(begin,end,BLOCK):
            pos=first+tl.arange(0,BLOCK);mask=pos<end
            physical=tl.load(ReqTokens+req*RTS+pos,mask=mask,other=0)
            keys=tl.load(K+physical[:,None]*KS+(h//(H//KH))*KHS+dd[None,:],mask=mask[:,None],other=0.).to(tl.float32)
            scores=tl.sum(keys*q[None,:],1)*SCALE
            scores=tl.where(mask,scores,-float('inf'))
            nm=tl.maximum(m,tl.max(scores,0));alpha=tl.exp(m-nm)
            p=tl.exp(scores-nm);s=s*alpha+tl.sum(p,0)
            if step>1500:
                vals=tl.load(V+physical[:,None]*VS+(h//(H//KH))*VHS+dd[None,:],mask=mask[:,None],other=0.).to(tl.float32)
                acc=acc*alpha+tl.sum(p[:,None]*vals,0)
            m=nm
        all_lse=tl.load(LSE+b*LS+h)*0.6931471805599453
        mass=tl.exp(m+tl.log(s)-all_lse)
        if sample:
            if step<=1500:
                total+=mass;count+=1.
                tl.store(ptr,total);tl.store(ptr+1,count)
            elif count>0:
                target=total/count
                prob=tl.minimum(tl.maximum(mass,1.e-8),1.-1.e-7)
                targetp=tl.minimum(tl.maximum(target,1.e-8),1.-1.e-7)
                gain=tl.minimum(4.,tl.maximum(1.,(targetp/(1.-targetp))/(prob/(1.-prob))))
                gain=tl.where(target>=.005,gain,1.)
                tl.store(ptr+2,gain)
        if (step>1500)&(count>0):
            x=tl.minimum(1.,tl.maximum(0.,(step-1500)/375.))
            g=1.+x*x*(3.-2.*x)*(gain-1.)
            logg=tl.log(g).to(tl.bfloat16).to(tl.float32)
            extra=(tl.exp(logg)-1.)*mass
            if extra>0.:
                old=tl.load(Out+b*OS+h*D+dd).to(tl.float32)
                protect=tl.load(Meta+row*4+3)
                if protect:
                    text_mass=0.
                    text_out=tl.full((D,),0.,tl.float32)
                    for first in range(0,plen,BLOCK):
                        pos=first+tl.arange(0,BLOCK)
                        mask=(pos<plen)&((pos<begin)|(pos>=end))
                        physical=tl.load(ReqTokens+req*RTS+pos,mask=mask,other=0)
                        keys=tl.load(K+physical[:,None]*KS+(h//(H//KH))*KHS+dd[None,:],mask=mask[:,None],other=0.).to(tl.float32)
                        scores=tl.sum(keys*q[None,:],1)*SCALE-all_lse
                        weights=tl.exp(tl.where(mask,scores,-float('inf')))
                        vals=tl.load(V+physical[:,None]*VS+(h//(H//KH))*VHS+dd[None,:],mask=mask[:,None],other=0.).to(tl.float32)
                        text_mass+=tl.sum(weights,0)
                        text_out+=tl.sum(weights[:,None]*vals,0)
                    # Rebalance reference against generated history only.
                    # The script/prompt's probability and contribution stay fixed.
                    denom=1.+extra/tl.maximum(1.-text_mass,1.e-6)
                    updated=text_out+(old-text_out+extra*(acc/s))/denom
                else:
                    updated=(old+extra*(acc/s))/(1.+extra)
                tl.store(Out+b*OS+h*D+dd,updated)


def apply_retention(q,k,v,out,lse,seq_lens,req_rows,req_tokens,routes,meta,state,scale):
    b,h,d=q.shape
    assert q.dtype==k.dtype==v.dtype==out.dtype==torch.bfloat16
    assert h==32 and d==128 and k.ndim==v.ndim==3 and k.shape[1]==v.shape[1]==8
    assert q.stride(1)==out.stride(1)==d and lse.stride(1)==1
    retain[(b,h)](q,k,v,out,lse,seq_lens,req_rows,req_tokens,routes,meta,state,
        q.stride(0),k.stride(0),k.stride(1),v.stride(0),v.stride(1),out.stride(0),lse.stride(0),
        req_tokens.stride(0),h,8,d,float(scale),64,num_warps=4)
    return out
