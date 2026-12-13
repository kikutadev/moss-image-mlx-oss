"""Assess exact, not thresholded, sparsity in real adjacent Euler steps.

Count zero values, zero 64-row x 16-K tiles and unchanged tiles at actual
BF16 rounding boundaries. Unchanged tiles are only a necessary condition
for exact reuse: reconstructing partial products can alter FP32 order.
No approximations, pruning or alternate sampling are performed.
"""
import argparse
import json
from pathlib import Path
import mlx.core as mx
import numpy as np
from moss_image_mlx import MOSSImagePipeline, Request
from moss_image_mlx.dit import _normalize_qk, _gated_add, attention
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn
from bench_exact_layout import PROMPTS


def counts(mask):
    # Only whole 64x16 GEMM tiles. Count the tail separately so the
    # denominator doesn't imply unmeasured padding can be skipped.
    n,k=mask.shape[-2:]
    rows=n//64*64
    tiles=mx.all(mask.reshape(n,k)[:rows].reshape(rows//64,64,k//16,16),axis=(1,3))
    columns=mx.all(mask,axis=(0,1))
    return dict(elements=int(mx.sum(mask).item()),total=mask.size,tiles=int(mx.sum(tiles).item()),total_tiles=tiles.size,
                columns=int(mx.sum(columns).item()),total_columns=k,tail_rows=n-rows)


def run(model,z,t,context,prepared,modulation,skip,layers,history,records,branch,step):
    x,rope,mod,head,precise=model._begin(z,t,context,prepared,modulation)
    for i,b in enumerate(model.layers):
        if i in skip: continue
        if i not in layers:
            x=b(x,rope,mod)
            continue
        p=b.proj
        sa,ca,ga,sf,cf,gf=(mod[:,j:j+1] for j in range(6))
        y=b._modulate(x,b.norm1.weight,ca,sa)
        q,k,rotated=_normalize_qk(b,p["q"](y),p["k"](y),rope)
        x=_gated_add(x,p["o"](attention(q,k,p["v"](y),rope,b.heads,rotated,True)),ga)
        u=b._modulate(x,b.norm2.weight,cf,sf)
        hidden=b._activation(p["ffn_up_gate"](u))
        mx.eval(y,u,hidden)
        entry=dict(step=step,branch=branch,layer=i,activations={})
        for name,value in (("qkv_input",y),("ffn_input",u),("ffn_hidden",hidden)):
            key=(branch,i,name)
            prev=history.get(key)
            entry["activations"][name]=dict(zero=counts(value==0),unchanged=counts(value.view(mx.uint16)==prev.view(mx.uint16)) if prev is not None else None)
            history[key]=value
        if step==0:
            entry["weights"]={name:counts(p[name].weight[None,:,:]==0) for name in ("q","ffn_up_gate","ffn_down")}
        records.append(entry)
        x=_gated_add(x,p["ffn_down"](hidden),gf)
    return model._finish(x,head,precise,z.shape).astype(mx.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--layers",nargs="+",type=int,default=[0,20,41])
    a=p.parse_args()
    if a.checkpoint:
        with np.load(a.checkpoint,allow_pickle=False) as f:
            meta=json.loads(str(f["metadata"]))
            req=Request(**meta["key"]["request"])
            start=len(meta["steps"])
            z=mx.array(f["latent"].copy())
        assert z.shape==(1,128,req.height//16,req.width//16)
    else:
        req=Request(PROMPTS[0],negative_prompt=PROMPTS[1],seed=42)
        z=mx.array(randn((1,128,req.height//16,req.width//16),req.seed));start=0
    assert start+1<req.steps
    pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
    ctx=pipe.encode([req.prompt,req.negative_prompt],req.max_sequence_length)
    pipe._load_transformer();model=pipe.transformer
    prepared=[model.prepare_context(c,*z.shape[-2:]) for c in ctx]
    sigmas=sigmas_for(req.steps,req.shift);ts=timesteps_for(sigmas)
    history={};records=[]
    for i in range(start,start+2):
        t=float(ts[i]);mod=model.modulation(t)
        c,u=[run(model,z,t,ctx[b],prepared[b],mod,() if b==0 else req.uncond_skip_layers,a.layers,history,records,b,i) for b in range(2)]
        z=z+mx.array(sigmas[i+1]-sigmas[i],dtype=mx.float32)*(u+req.guidance*(c-u))
        mx.eval(z)
    print(json.dumps(dict(width=req.width,height=req.height,steps=[start,start+1],layers=a.layers,mlx=mx.__version__,records=records),indent=2))

if __name__=="__main__":
    main()
