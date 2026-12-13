"""Teacher-only CFG group sensitivity screen, original BF16 and 50 Euler steps.

At selected steps, bypass one negative six-block segment using the actual
previous-step residual. Compare hold with image-token guidance transfer:
current positive residual + previous negative-minus-positive residual.
Negative text tokens use their own previous residual (lengths differ).
Continue each draft through the exact negative suffix, measuring final
guided velocity and local patch error against the exact teacher state.
Age-one anchors are deliberately optimistic; no live cache policy claim.
"""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from moss_image_mlx import MOSSImagePipeline, Request
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn
from bench_guidance import error
from bench_adaptive import residual, rel_rms


def transfer(negative_prev, positive_prev, positive_now, n_img):
    image = negative_prev[:, :n_img] + (positive_now[:, :n_img] - positive_prev[:, :n_img])
    return mx.concatenate([image, negative_prev[:, n_img:]], axis=1)


def sample(model, req, ctx, audit_steps):
    assert model.config["num_layers"] == 42
    groups = [list(range(i, i+6)) for i in range(0, 42, 6)]
    negative = [[i for i in group if i != 22] for group in groups]
    sigmas = sigmas_for(req.steps, req.shift)
    ts = timesteps_for(sigmas)
    z = mx.array(randn((1,128,req.height//16,req.width//16),req.seed))
    n_img = z.shape[2]*z.shape[3]
    prepared = [model.prepare_context(c,*z.shape[-2:]) for c in ctx]
    previous = None
    records = []
    block_calls = 0

    def segment(x, rope, mod, ids):
        nonlocal block_calls
        for i in ids:
            x = model.layers[i](x,rope,mod)
            block_calls += 1
        return x

    for i,t in enumerate(ts):
        tick=time.perf_counter()
        mod,head=model.modulation(float(t))
        dt=float(sigmas[i+1]-sigmas[i])
        states=[];vel=[]
        # Only retain group boundary states around an audit step. This
        # prevents a full 50-step history from accumulating in memory.
        keep = i in audit_steps or i+1 in audit_steps
        for j,ids in enumerate((groups,negative)):
            x,rope,*_=model._begin(z,float(t),ctx[j],prepared=prepared[j],modulation=(mod,head))
            bounds=[x] if keep else []
            for group in ids:
                x=segment(x,rope,mod,group)
                if keep:bounds.append(x)
            v=model._finish(x,head,False,z.shape).astype(mx.float32)
            mx.eval(bounds,v)
            states.append((bounds,rope))
            vel.append(v)
        c,u=vel;delta=c-u;actual=u+req.guidance*delta
        current=None
        if keep:
            current=[[residual(b,a) for a,b in zip(bounds,bounds[1:])] for bounds,_ in states]
            mx.eval(current)
        if i in audit_steps:
            assert previous is not None
            for g,ids in enumerate(negative):
                x=states[1][0][g];rope=states[1][1]
                suffix=[k for group in negative[g+1:] for k in group]
                variants={"hold":previous[1][g],
                          "transfer":transfer(previous[1][g],previous[0][g],current[0][g],n_img)}
                for name,proposal in variants.items():
                    local=rel_rms(proposal,current[1][g])
                    draft=(x.astype(mx.float32)+proposal).astype(x.dtype)
                    draft=segment(draft,rope,mod,suffix)
                    draft_u=model._finish(draft,head,False,z.shape).astype(mx.float32)
                    d=c-draft_u
                    guided=draft_u+req.guidance*d
                    metrics=error(guided,actual,d,delta,dt)
                    mx.eval(metrics,local)
                    records.append(dict(step=i,group=g,layers=ids,method=name,local_residual_rms=float(local.item()),**{k:float(v.item()) for k,v in metrics.items()}))
        previous=current
        z=z+mx.array(dt,dtype=mx.float32)*actual
        mx.eval(z)
        print(f"teacher step {i+1}/50 ({time.perf_counter()-tick:.3f}s)",file=__import__("sys").stderr,flush=True)
    return z,records,block_calls


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--reference",type=Path,required=True,help="Exact reference JSON")
    p.add_argument("--audit",type=int,nargs="+",default=[9,17,25,33,41])
    a=p.parse_args()
    if not a.audit or any(not 1<=i<50 for i in a.audit):p.error("audit steps must be 1..49")
    ref=json.loads(a.reference.read_text())
    assert ref["steps"]==50 and ref.get("actual_steps",50)==50 and ref.get("stride",1)==1 and ref.get("integrator","euler")=="euler"
    req=Request(ref["prompt"],negative_prompt=ref.get("negative",ref.get("negative_prompt","")),width=ref["width"],height=ref["height"],seed=ref["seed"])
    req.validate()
    assert req.steps==50 and req.guidance==3 and req.uncond_skip_layers==[22]
    assert ref.get("guidance",3)==3 and ref.get("shift",5)==5 and ref.get("uncond_skip_layers",[22])==[22]
    pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
    ctx=pipe.encode([req.prompt,req.negative_prompt],req.max_sequence_length)
    pipe._load_transformer()
    start=time.perf_counter()
    z,records,calls=sample(pipe.transformer,req,ctx,set(a.audit))
    digest=hashlib.sha256(np.array(z).tobytes()).hexdigest()
    assert digest==ref["latent_sha256"],"teacher trajectory mismatch"
    pipe.free_transformer()
    result=dict(width=req.width,height=req.height,prompt=req.prompt,negative=req.negative_prompt,seed=req.seed,steps=50,audit_steps=sorted(set(a.audit)),teacher_latent_sha256=digest,reference_latent_sha256=ref["latent_sha256"],block_calls_including_audit=calls,elapsed_s=time.perf_counter()-start,records=records)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
