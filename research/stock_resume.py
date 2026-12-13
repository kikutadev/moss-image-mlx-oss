"""Exact, restartable benchmark orchestration for the stock CFG/Euler workload.

The underlying upstream or candidate model is unchanged. Only the fixed
benchmark's original CFG/skip semantics are supported; no turbo/LoRA/SLG.
"""
import json, os
from pathlib import Path
import numpy as np
import mlx.core as mx
from moss_image_mlx.scheduler import sigmas_for,timesteps_for

def sample(model,req,pos,neg,z,*,reuse,start=0,completed=None):
    if req.turbo or req.step_guidance or req.step_lora or req.slg_layers or req.slg_start!=0 or req.slg_stop!=1 or req.guidance==1 or neg is None:
        raise ValueError("checkpoint benchmark supports fixed stock CFG only")
    sigmas=np.array(req.sigmas,dtype=np.float32) if req.sigmas else sigmas_for(req.steps,req.shift)
    ts=timesteps_for(sigmas)
    if not 0<=start<=len(ts):
        raise ValueError("invalid resume step")
    prepared=[model.prepare_context(c,*z.shape[-2:]) for c in (pos,neg)] if reuse else [None,None]
    for i in range(start,len(ts)):
        t=float(ts[i])
        mod=model.modulation(t) if reuse else None
        branches=[(pos,(),prepared[0]),(neg,req.uncond_skip_layers,prepared[1])]
        if hasattr(model,"predict_branches"):
            c,u=model.predict_branches(z,t,branches,mod)
        elif reuse:
            c,u=[model(z,t,ctx,skip,prepared=p,modulation=mod) for ctx,skip,p in branches]
        else:
            c,u=[model(z,t,ctx,skip) for ctx,skip,_ in branches]
        c,u=c.astype(mx.float32),u.astype(mx.float32)
        prediction=u+req.guidance*(c-u)
        dt=mx.array(sigmas[i+1]-sigmas[i],dtype=mx.float32)
        z=z.astype(mx.float32)+dt*prediction
        mx.eval(z)
        if completed:completed(i,len(ts),z)
    return z

def save(path,key,z,steps,peaks):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:
        np.savez(f,latent=np.array(z),metadata=json.dumps(dict(key=key,steps=steps,peaks=peaks)))
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def load(path,key):
    with np.load(path,allow_pickle=False) as f:
        data=json.loads(str(f["metadata"]))
        if data["key"]!=key:raise ValueError("resume checkpoint settings mismatch")
        latent=f["latent"]
        if latent.dtype!=np.float32 or not np.isfinite(latent).all():raise ValueError("invalid checkpoint latent")
        return mx.array(latent),data["steps"],data["peaks"]
