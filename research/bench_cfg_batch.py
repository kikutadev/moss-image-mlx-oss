"""Exactness and speed screen: concatenate CFG projection rows, keep attention independent.

Uses the real original-BF16 mapped transformer, same prompt and schedule.
This is an operator/partial-chain benchmark, not an image generation result.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from moss_image_mlx.dit import _normalize_qk, _gated_add, attention
from moss_image_mlx.pipeline import MOSSImagePipeline, _footprint
from moss_image_mlx.scheduler import sigmas_for,timesteps_for
from moss_image_mlx.torch_randn import randn


def paired(block, xs, ropes, mod):
    """Batch GEMM over unpadded rows; preserve each branch's own RoPE/SDPA."""
    sa,ca,ga,sf,cf,gf=(mod[:,i:i+1] for i in range(6))
    p=block.proj
    n=xs[0].shape[1]
    def join(parts):
        return mx.concatenate(parts,axis=1)
    def split(x):
        return x[:,:n],x[:,n:]
    y=join([block._modulate(x,block.norm1.weight,ca,sa) for x in xs])
    qs,ks,vs=[split(p[k](y)) for k in ("q","k","v")]
    outs=[]
    for q,k,v,rope in zip(qs,ks,vs,ropes):
        q,k,rotated=_normalize_qk(block,q,k,rope)
        outs.append(attention(q,k,v,rope,block.heads,rotated,True))
    xs=[_gated_add(x,o,ga) for x,o in zip(xs,split(p["o"](join(outs))))]
    y=join([block._modulate(x,block.norm2.weight,cf,sf) for x in xs])
    z=p["ffn_down"](block._activation(p["ffn_up_gate"](y)))
    return [_gated_add(x,o,gf) for x,o in zip(xs,split(z))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--width",type=int,default=1024)
    p.add_argument("--height",type=int,default=1024)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--rounds",type=int,default=4)
    a=p.parse_args()
    pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
    prompts=['Editorial product photograph of a handmade matte ivory ceramic vase with eucalyptus on a warm beige linen-covered table, natural window light from the left, subtle realistic shadows, refined minimal composition with generous copy space on the right, crisp fine texture, no lettering or logo.','worst quality, bad anatomy, watermark, jpeg artifact']
    ctx=pipe.encode(prompts,4096)
    pipe._load_transformer()
    m=pipe.transformer
    z=mx.array(randn((1,128,a.height//16,a.width//16),42))
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    mod,head=m.modulation(t)
    pairs=[m._begin(z,t,c,prepared=m.prepare_context(c,*z.shape[-2:]),modulation=(mod,head)) for c in ctx]
    xs=[q[0] for q in pairs];ropes=[q[1] for q in pairs]
    mx.eval(xs,ropes,mod,head)
    def run(batch):
        states=xs[:]
        if batch:
            for i,block in enumerate(m.layers[:a.depth]):
                if i==22:
                    states[0]=block(states[0],ropes[0],mod)
                else:
                    states=paired(block,states,ropes,mod)
        else:
            for j in range(2):
                for i,block in enumerate(m.layers[:a.depth]):
                    if j==1 and i==22:
                        continue
                    states[j]=block(states[j],ropes[j],mod)
        out=[m._finish(x,head,False,z.shape) for x in states]
        mx.eval(states,out)
        return states+out
    ref=run(False);candidate=run(True)
    errors=[]
    for x,y in zip(ref,candidate):
        d=x.astype(mx.float32)-y.astype(mx.float32)
        errors.append(dict(mismatches=mx.sum(x!=y).item(),max_abs=mx.max(mx.abs(d)).item(),relative_l2=mx.sqrt(mx.sum(d*d)/mx.sum(x.astype(mx.float32)**2)).item()))
    del ref,candidate
    stats={"separate":[],"paired":[]}
    for i in range(a.rounds):
        for batch in ([False,True] if i%2==0 else [True,False]):
            mx.clear_cache();mx.reset_peak_memory()
            start=time.perf_counter()
            out=run(batch)
            stats["paired" if batch else "separate"].append(dict(wall_s=time.perf_counter()-start,peak_mlx_bytes=mx.get_peak_memory(),physical_after_bytes=_footprint()))
            del out
    print(json.dumps(dict(width=a.width,height=a.height,depth=a.depth,tokens=[x.shape[1] for x in xs],errors=errors,samples=stats,medians={k:statistics.median(x["wall_s"] for x in v) for k,v in stats.items()},mlx=mx.__version__),indent=2))


if __name__=="__main__":
    main()
