"""Research only: guarded middle-stack residual prediction, with live deep-tail probe.

Inspired by first-block caching and speculative feature caching, not a
reproduction of SpeCa. Probe errors are heuristics, not certified bounds.
Both CFG branches share acceptance decisions. All 50 Euler updates remain.
Teacher mode computes the exact trajectory and audits draft errors without
using draft outputs. Rollout uses accepted drafts and recomputes on failure.
"""
import argparse
import hashlib
import json
import math
import statistics
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from moss_image_mlx import MOSSImagePipeline, Request
from moss_image_mlx.pipeline import _footprint
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn


def residual(a, b):
    return a.astype(mx.float32) - b.astype(mx.float32)


def forecast(history, sigma, key, coefficient=None):
    a, b = history[-2:]
    ratio = (sigma-b["sigma"])/(b["sigma"]-a["sigma"]) if coefficient is None else coefficient
    return b[key]+ratio*(b[key]-a[key])


def token_coefficient(history, sigma, observed):
    """Fit the prefix residual's temporal direction per token.

    Bounded least squares, not a learned predictor or certified error bound.
    Transfer the coefficient to middle/tail residuals only as a hypothesis.
    """
    a,b=history[-2:]
    ratio=(sigma-b["sigma"])/(b["sigma"]-a["sigma"])
    d=b["prefix"]-a["prefix"]
    numerator=mx.sum((observed-b["prefix"])*d,axis=-1,keepdims=True)
    denominator=mx.sum(d*d,axis=-1,keepdims=True)
    return mx.clip(numerator/(denominator+1e-12),0.,1.5*ratio)


def rel_rms(a, b):
    return mx.sqrt(mx.mean((a-b)**2)/(mx.mean(b*b)+1e-12))


def region_error(actual, predicted, n_img):
    # Keep text and image tokens separate; text must not be diluted by
    # the much larger image sequence. Measure tail residual, not state.
    return mx.maximum(rel_rms(predicted[:,:n_img], actual[:,:n_img]),
                      rel_rms(predicted[:,n_img:], actual[:,n_img:]))


def sample(model, req, contexts, threshold, teacher=False, warm=6, finish=6, age=2, tail=3, predictor="linear"):
    assert req.steps==50 and req.guidance==3 and req.uncond_skip_layers==[22]
    sigmas=sigmas_for(req.steps,req.shift);ts=timesteps_for(sigmas)
    z=mx.array(randn((1,128,req.height//16,req.width//16),req.seed))
    prepared=[model.prepare_context(c,*z.shape[-2:]) for c in contexts]
    n_img=z.shape[-2]*z.shape[-1]
    depth=len(model.layers); split=depth-tail
    paths=[[i for i in range(depth) if j==0 or i!=22] for j in range(2)]
    histories=[[],[]];last=-1;records=[];calls=0
    def segment(x,rope,mod,ids):
        nonlocal calls
        for i in ids:
            x=model.layers[i](x,rope,mod)
            calls+=1
        return x
    for i,t in enumerate(ts):
        tick=time.perf_counter()
        sigma=float(sigmas[i]); mod,head=model.modulation(float(t))
        starts=[model._begin(z,float(t),c,prepared=p,modulation=(mod,head)) for c,p in zip(contexts,prepared)]
        prefix=[segment(s[0],s[1],mod,[0]) for s in starts]
        draft_ok=i>=warm and i<len(ts)-finish and i-last<=age and all(len(h)==2 for h in histories)
        if draft_ok:
            ratio=(sigma-histories[0][-1]["sigma"])/(histories[0][-1]["sigma"]-histories[0][-2]["sigma"])
            draft_ok=0<=ratio<=2.0
        attempted=draft_ok
        errors=[];draft=[];actual=[];velocity_error=None;coefficient_means=[]
        if attempted:
            for j,(s,p,h,ids) in enumerate(zip(starts,prefix,histories,paths)):
                coefficient=token_coefficient(h,sigma,residual(p,s[0])) if predictor=="token" else None
                if coefficient is not None:
                    coefficient_means.append(mx.mean(coefficient))
                mid=(p.astype(mx.float32)+forecast(h,sigma,"middle",coefficient)).astype(p.dtype)
                end=segment(mid,s[1],mod,[k for k in ids if k>=split])
                observed=residual(end,mid)
                errors.append(region_error(observed,forecast(h,sigma,"tail",coefficient),n_img))
                draft.append(model._finish(end,head,False,z.shape).astype(mx.float32))
            mx.eval(errors,draft,coefficient_means)
            errors=[float(e.item()) for e in errors]
            coefficient_means=[float(e.item()) for e in coefficient_means]
            draft_ok=all(math.isfinite(e) and e<=threshold for e in errors)
        # On the teacher trajectory audit *all attempted drafts*, including rejected ones.
        # Keep histories as if the live policy were run, but never advance z with a draft.
        if teacher or not draft_ok:
            for j,(s,p,ids) in enumerate(zip(starts,prefix,paths)):
                mid=segment(p,s[1],mod,[k for k in ids if 0<k<split])
                end=segment(mid,s[1],mod,[k for k in ids if k>=split])
                actual.append(model._finish(end,head,False,z.shape).astype(mx.float32))
                if not draft_ok:
                    entry=dict(sigma=sigma,middle=residual(mid,p),tail=residual(end,mid))
                    if predictor=="token":
                        entry["prefix"]=residual(p,s[0])
                    mx.eval(list(v for k,v in entry.items() if k!="sigma"))
                    histories[j]=(histories[j]+[entry])[-2:]
            if not draft_ok:last=i
        guided=lambda pair:pair[1]+req.guidance*(pair[0]-pair[1])
        if teacher and attempted:
            velocity_error=float(rel_rms(guided(draft),guided(actual)).item())
        pred=guided(actual if teacher or not draft_ok else draft)
        z=z+mx.array(sigmas[i+1]-sigmas[i],dtype=mx.float32)*pred
        mx.eval(z)
        records.append(dict(step=i,attempted=attempted,accepted=draft_ok,probe_errors=errors,coefficient_means=coefficient_means,teacher_velocity_relative_rms=velocity_error,elapsed_s=time.perf_counter()-tick))
    return z,records,calls


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--threshold",type=float,default=.15)
    p.add_argument("--teacher",action="store_true")
    p.add_argument("--predictor",choices=("linear","token"),default="linear")
    p.add_argument("--warm",type=int,default=6);p.add_argument("--finish",type=int,default=6)
    p.add_argument("--age",type=int,default=2);p.add_argument("--tail",type=int,default=3)
    a=p.parse_args()
    if not (math.isfinite(a.threshold) and a.threshold>=0 and a.warm>=2 and a.finish>=1 and a.age>=1 and 1<=a.tail<41):
        p.error("invalid cache policy")
    ref=json.loads(a.reference.with_suffix(".json").read_text())
    assert ref["steps"]==50 and ref.get("stride",1)==1 and ref.get("integrator","euler")=="euler"
    assert ref.get("actual_steps",50)==50
    req=Request(ref["prompt"],negative_prompt=ref.get("negative",ref.get("negative_prompt","")),width=ref["width"],height=ref["height"],seed=ref["seed"],steps=50)
    req.validate()
    with Image.open(a.reference) as im:rgb_ref=np.array(im.convert("RGB"))
    assert rgb_ref.shape==(req.height,req.width,3)
    assert hashlib.sha256(rgb_ref.tobytes()).hexdigest()==ref["pixel_sha256"]
    a.out.mkdir(parents=True,exist_ok=True)
    peak=0;stop=threading.Event()
    def monitor():
        nonlocal peak
        while not stop.is_set():
            peak=max(peak,_footprint() or 0);stop.wait(.1)
    th=threading.Thread(target=monitor,daemon=True);th.start()
    try:
        tick=time.perf_counter()
        pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
        ctx=pipe.encode([req.prompt,req.negative_prompt],req.max_sequence_length)
        mx.eval(ctx);encode_s=time.perf_counter()-tick
        pipe._load_transformer()
        z,records,calls=sample(pipe.transformer,req,ctx,a.threshold,a.teacher,a.warm,a.finish,a.age,a.tail,a.predictor)
        pipe.free_transformer();rgb=pipe.decode(z)
        total=time.perf_counter()-tick
        arr=np.array(z)
        diff=rgb.astype(np.float32)-rgb_ref.astype(np.float32);mse=float(np.mean(diff**2))
        result=dict(width=req.width,height=req.height,prompt=req.prompt,negative=req.negative_prompt,seed=req.seed,steps=50,threshold=a.threshold,teacher=a.teacher,predictor=a.predictor,warm=a.warm,finish=a.finish,age=a.age,tail=a.tail,block_evaluations=calls,baseline_block_evaluations=4150,accepted=sum(r["accepted"] for r in records),attempted=sum(r["attempted"] for r in records),encode_s=encode_s,denoise_s=sum(r["elapsed_s"] for r in records),total_s=total,sampled_physical_peak_bytes=peak,peak_mlx_bytes=mx.get_peak_memory(),rgb_psnr_db=10*math.log10(255**2/mse) if mse else None,rgb_mae=float(np.mean(np.abs(diff))),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),latent_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),reference_pixel_sha256=ref["pixel_sha256"],reference_latent_sha256=ref["latent_sha256"],records=records)
        Image.fromarray(rgb).save(a.out/"image.png")
        (a.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k!="records"}),flush=True)
    finally:
        stop.set();th.join()


if __name__=="__main__":
    main()
