# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# REJECTED EXPERIMENT, kept as a documented negative result (docs/FINDINGS.md): attenuate attention to OLD
# generated history (keys older than 250 frames fade to 0.25 odds by 375 frames) to fight late-take monotony.
# Listening verdict: "substantially worse". Same validated versions as serving/overlays/flashinfer_overlay.py.
"""Private controlled intervention on generated-history influence, no cache reset.

Original prompt keys are untouched. Generated keys retain full odds until age250
frames, then smoothly approach0.25 odds by age375. Full native attention and its
LSE provide an exact weighted-subset subtraction (up to normal BF16 rounding).
"""
import torch
import triton
import triton.language as tl

@triton.jit
def history(Q,K,V,Out,LSE,SeqLens,ReqRows,ReqTokens,Routes,Meta,State,Trace,
           QS:tl.constexpr,KS:tl.constexpr,KHS:tl.constexpr,VS:tl.constexpr,VHS:tl.constexpr,
           OS:tl.constexpr,LS:tl.constexpr,RTS:tl.constexpr,H:tl.constexpr,KH:tl.constexpr,
           D:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    b=tl.program_id(0);h=tl.program_id(1);row=tl.load(Routes+b)
    plen=tl.load(Meta+row*4+2);mode=tl.load(Meta+row*4+3)
    seq=tl.load(SeqLens+b);step=seq-plen
    valid=(tl.load(Meta+row*4+1)>tl.load(Meta+row*4))&(plen>0)
    sample=(step>=0)&(step%16==0)
    if valid&(step>251)&(sample|(mode>0)):
        req=tl.load(ReqRows+b);dd=tl.arange(0,D)
        q=tl.load(Q+b*QS+h*D+dd).to(tl.float32)
        m=-float('inf');total=0.;removed=0.;acc=tl.full((D,),0.,tl.float32)
        end=seq-251
        for first in range(plen,end,BLOCK):
            pos=first+tl.arange(0,BLOCK);mask=pos<end
            physical=tl.load(ReqTokens+req*RTS+pos,mask=mask,other=0)
            keys=tl.load(K+physical[:,None]*KS+(h//(H//KH))*KHS+dd[None,:],mask=mask[:,None],other=0.).to(tl.float32)
            scores=tl.sum(keys*q[None,:],1)*SCALE
            scores=tl.where(mask,scores,-float('inf'))
            nm=tl.maximum(m,tl.max(scores,0));alpha=tl.exp(m-nm)
            p=tl.exp(scores-nm)
            x=tl.minimum(1.,tl.maximum(0.,((seq-1-pos)-250)/125.))
            remove=.75*x*x*(3.-2.*x)
            weighted=p*remove
            total=total*alpha+tl.sum(p,0)
            removed=removed*alpha+tl.sum(weighted,0)
            if mode>0:
                vals=tl.load(V+physical[:,None]*VS+(h//(H//KH))*VHS+dd[None,:],mask=mask[:,None],other=0.).to(tl.float32)
                acc=acc*alpha+tl.sum(weighted[:,None]*vals,0)
            m=nm
        all_lse=tl.load(LSE+b*LS+h)*0.6931471805599453
        factor=tl.exp(m-all_lse)
        mass=removed*factor
        if sample&(step<8192):
            tptr=Trace+((row*512+step//16)*H+h)*2
            tl.store(tptr,total*factor);tl.store(tptr+1,mass)
        if mode>0:
            old=tl.load(Out+b*OS+h*D+dd).to(tl.float32)
            updated=(old-acc*factor)/(1.-mass)
            tl.store(Out+b*OS+h*D+dd,updated)

def apply_retention(q,k,v,out,lse,seq_lens,req_rows,req_tokens,routes,meta,state,trace,scale):
    b,h,d=q.shape
    assert q.dtype==k.dtype==v.dtype==out.dtype==torch.bfloat16
    assert h==32 and d==128 and k.ndim==v.ndim==3 and k.shape[1]==v.shape[1]==8
    assert q.stride(1)==out.stride(1)==d and lse.stride(1)==1
    history[(b,h)](q,k,v,out,lse,seq_lens,req_rows,req_tokens,routes,meta,state,trace,
        q.stride(0),k.stride(0),k.stride(1),v.stride(0),v.stride(1),out.stride(0),lse.stride(0),
        req_tokens.stride(0),h,8,d,float(scale),64,num_warps=4)
    return out
