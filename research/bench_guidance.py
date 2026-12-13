"""Research: isolate CFG differential prediction, with exact conditional branch.

Teacher audit compares predictions on identical exact states; live rollout
uses fixed refresh cadence and a conditional-drift guard. Neither the guard
nor reference PSNR certifies perceptual quality. No production integration.
"""
import argparse
import hashlib
import json
import math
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
from bench_adaptive import rel_rms


def forecast(history, sigma, actual):
    a,b=history[-2:]
    r=(sigma-b["sigma"])/(b["sigma"]-a["sigma"])
    d0,d1=a["delta"],b["delta"]
    c0,c1=a["cond"],b["cond"]
    dc=c1-c0
    expected=c1+r*dc
    # Per image-token coefficient; no changes to the underlying BF16 weights.
    alpha=mx.clip(mx.sum((actual-c1)*dc,axis=1,keepdims=True)/(mx.sum(dc*dc,axis=1,keepdims=True)+1e-12),0.,1.5*r)
    return {"hold":d1,"linear":d1+r*(d1-d0),"token":d1+alpha*(d1-d0)}, rel_rms(actual,expected)


def error(pred, actual, delta, dref, dt):
    # Report 4x4 latent-patch relative RMS; avoid small denominators by
    # also retaining absolute perturbation of the Euler update.
    diff=pred-actual
    b,c,h,w=actual.shape
    # Zero padding covers edge patches for non-multiples of four.
    # Numerator and denominator share the same padding.
    ph,pw=(h+3)//4*4,(w+3)//4*4
    def pool(x):
        if ph!=h or pw!=w:
            x=mx.pad(x,[(0,0),(0,0),(0,ph-h),(0,pw-w)])
        return mx.mean(x.reshape(b,c,ph//4,4,pw//4,4),axis=(1,3,5))
    patch=mx.sqrt(pool(diff*diff)/(pool(actual*actual)+1e-12))
    return dict(guided_rms=rel_rms(pred,actual),delta_rms=rel_rms(delta,dref),patch_max=mx.max(patch),update_rms=mx.sqrt(mx.mean(diff*diff))*abs(dt))


def sample(model, req, ctx, policy, threshold, interval, teacher):
    sigmas=sigmas_for(req.steps,req.shift);ts=timesteps_for(sigmas)
    z=mx.array(randn((1,128,req.height//16,req.width//16),req.seed))
    prepared=[model.prepare_context(c,*z.shape[-2:]) for c in ctx]
    hist=[];last=-1;records=[];calls=[0,0]
    for i,t in enumerate(ts):
        start=time.perf_counter();s=float(sigmas[i]);dt=float(sigmas[i+1]-sigmas[i])
        mod=model.modulation(float(t))
        def run(j):
            calls[j]+=1
            return model(z,float(t),ctx[j],() if j==0 else req.uncond_skip_layers,prepared=prepared[j],modulation=mod).astype(mx.float32)
        c=run(0);mx.eval(c)
        candidate=i>=8 and i<42 and i-last<interval and len(hist)==2
        if candidate:
            ratio=(s-hist[-1]["sigma"])/(hist[-1]["sigma"]-hist[-2]["sigma"])
            candidate=0<=ratio<=2.0
        proxy=None;predictions={};audit={}
        if candidate:
            predictions,proxy=forecast(hist,s,c)
            mx.eval(proxy)
            proxy=float(proxy.item())
        accept=candidate and math.isfinite(proxy) and proxy<=threshold
        # Teacher refresh decisions follow the tested live policy, but all
        # teacher states are exact. No counterfactual quality claims.
        if teacher or not accept:
            u=run(1);mx.eval(u)
            delta=c-u
            actual=u+req.guidance*delta
            if teacher and candidate:
                for name,d in predictions.items():
                    pred=c+(req.guidance-1)*d
                    audit[name]=error(pred,actual,d,delta,dt)
                # Same actual anchor pair: would exact negative + forecast
                # difference be preferable? Diagnostic only.
                d=predictions["linear"]
                audit["negative_linear"]=error(u+req.guidance*d,actual,d,delta,dt)
                flat=[v for x in audit.values() for v in x.values()]
                mx.eval(flat)
                audit={k:{m:float(v.item()) for m,v in x.items()} for k,x in audit.items()}
            if not accept:
                hist=(hist+[dict(sigma=s,cond=c,delta=delta)])[-2:]
                last=i
            pred=actual
        else:
            pred=c+(req.guidance-1)*predictions[policy]
        z=z+mx.array(dt,dtype=mx.float32)*pred;mx.eval(z)
        records.append(dict(step=i,attempted=candidate,accepted=accept,conditional_proxy=proxy,audit=audit,elapsed_s=time.perf_counter()-start))
    return z,records,calls


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--teacher",action="store_true")
    p.add_argument("--policy",choices=("hold","linear","token"),default="linear")
    p.add_argument("--threshold",type=float,default=.12)
    p.add_argument("--interval",type=int,default=3)
    a=p.parse_args()
    if not 2<=a.interval<=4 or not math.isfinite(a.threshold) or a.threshold<0:p.error("invalid policy")
    ref=json.loads(a.reference.with_suffix(".json").read_text())
    assert ref["steps"]==50 and ref.get("actual_steps",50)==50 and ref.get("stride",1)==1 and ref.get("integrator","euler")=="euler"
    req=Request(ref["prompt"],negative_prompt=ref.get("negative",ref.get("negative_prompt","")),width=ref["width"],height=ref["height"],seed=ref["seed"])
    req.validate()
    assert req.steps==50 and req.guidance==3 and req.uncond_skip_layers==[22] and req.height>=64 and req.width>=64
    assert ref.get("guidance",3)==req.guidance and ref.get("shift",5)==req.shift and ref.get("uncond_skip_layers",[22])==req.uncond_skip_layers
    with Image.open(a.reference) as im:reference=np.array(im.convert("RGB"))
    assert reference.shape==(req.height,req.width,3) and hashlib.sha256(reference.tobytes()).hexdigest()==ref["pixel_sha256"]
    a.out.mkdir(parents=True,exist_ok=True)
    peak=0;stop=threading.Event()
    def monitor():
        nonlocal peak
        while not stop.is_set():
            peak=max(peak,_footprint() or 0);stop.wait(.1)
    th=threading.Thread(target=monitor,daemon=True);th.start()
    try:
        t=time.perf_counter()
        pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
        ctx=pipe.encode([req.prompt,req.negative_prompt],req.max_sequence_length);mx.eval(ctx)
        encode=time.perf_counter()-t
        pipe._load_transformer()
        z,records,calls=sample(pipe.transformer,req,ctx,a.policy,a.threshold,a.interval,a.teacher)
        pipe.free_transformer();rgb=pipe.decode(z)
        elapsed=time.perf_counter()-t
        diff=rgb.astype(np.float32)-reference.astype(np.float32)
        mse=float(np.mean(diff**2))
        record=dict(width=req.width,height=req.height,prompt=req.prompt,negative=req.negative_prompt,seed=req.seed,steps=50,teacher=a.teacher,policy=a.policy,threshold=a.threshold,interval=a.interval,branch_calls=calls,block_evaluations=42*calls[0]+41*calls[1],accepted=sum(r["accepted"] for r in records),attempted=sum(r["attempted"] for r in records),encode_s=encode,denoise_s=sum(r["elapsed_s"] for r in records),total_s=elapsed,sampled_physical_peak_bytes=peak,peak_mlx_bytes=mx.get_peak_memory(),rgb_mae=float(np.mean(np.abs(diff))),rgb_psnr_db=10*math.log10(255**2/mse) if mse else None,pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),latent_sha256=hashlib.sha256(np.array(z).tobytes()).hexdigest(),reference_pixel_sha256=ref["pixel_sha256"],reference_latent_sha256=ref["latent_sha256"],records=records)
        Image.fromarray(rgb).save(a.out/"image.png")
        (a.out/"result.json").write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps({k:v for k,v in record.items() if k!="records"}),flush=True)
    finally:
        stop.set();th.join()


if __name__=="__main__":
    main()
