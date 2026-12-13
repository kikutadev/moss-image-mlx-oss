"""Research only: forecast the guided velocity on the original Euler grid.

This changes the numerical trajectory, NOT an exact optimization. Evaluate
on actual SFT weights, never enable in the default pipeline. On skipped
steps, linearly extrapolate in sigma from the two most recent full CFG
evaluations. Warm up and finish with full CFG; cap extrapolation distance.
"""
import argparse
import hashlib
import json
import math
import time
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from moss_image_mlx import MOSSImagePipeline, Request
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn
from moss_image_mlx.pipeline import _footprint


def sample(model, req, pos, neg, stride, warm=8, finish=8, integrator="euler"):
    sigmas = sigmas_for(req.steps, req.shift)
    ts = timesteps_for(sigmas)
    z = mx.array(randn((1, 128, req.height//16, req.width//16), req.seed))
    contexts = [model.prepare_context(c, *z.shape[-2:]) for c in (pos, neg)]
    history = []
    elapsed = []
    full = []
    for i,t in enumerate(ts):
        tick=time.perf_counter()
        s=float(sigmas[i])
        # Always refresh at boundaries, or when irregular sigma spacing
        # would make a linear extrapolation excessively long.
        evaluate = (stride == 1 or i < warm or i >= len(ts)-finish
                    or i % stride == 0 or len(history) < 2)
        if not evaluate:
            a, b = history
            ratio = (s-b[0])/(b[0]-a[0])
            evaluate = ratio > 1.5
        previous=history[-1] if history else None
        if evaluate:
            mod=model.modulation(float(t))
            c=model(z,float(t),pos,(),prepared=contexts[0],modulation=mod).astype(mx.float32)
            u=model(z,float(t),neg,req.uncond_skip_layers,prepared=contexts[1],modulation=mod).astype(mx.float32)
            pred=u+req.guidance*(c-u)
            mx.eval(pred)
            history=(history+[(s,pred)])[-2:]
            full.append(i)
        else:
            pred=b[1]+ratio*(b[1]-a[1])
        dt=mx.array(sigmas[i+1]-sigmas[i],dtype=mx.float32)
        if integrator=="ab2" and previous is not None:
            # Variable-step Adams-Bashforth: integrate the linear velocity
            # interpolant exactly over the next sigma interval. Euler startup.
            pred=pred+(0.5*float(dt.item())/(s-previous[0]))*(pred-previous[1])
        z=z+dt*pred
        mx.eval(z)
        elapsed.append(time.perf_counter()-tick)
    return z, full, elapsed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--height",type=int,default=256)
    p.add_argument("--prompt",default='A vintage bookstore poster. Large text at top reads "HELLO WORLD". A small red book below.')
    p.add_argument("--negative",default="")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--integrator",choices=("euler","ab2"),default="euler")
    p.add_argument("--warm",type=int,default=8)
    p.add_argument("--finish",type=int,default=8)
    p.add_argument("--strides",nargs="+",type=int,default=[1,2,3])
    p.add_argument("--reference",type=Path,help="Optional prior exact reference PNG for same settings")
    p.add_argument("--resident",action="store_true",help="Use resident original BF16 DiT for screening")
    a=p.parse_args()
    if any(s<1 for s in a.strides) or (a.reference is None and (a.strides[0]!=1 or a.steps!=50 or a.integrator!="euler")):
        p.error("provide an exact 50-step reference PNG and matching JSON, or run full stride 1 first")
    if a.integrator=="ab2" and a.strides!=[1]:
        p.error("AB2 baseline requires full evaluations (--strides 1)")
    if a.warm<2 or a.finish<1:
        p.error("warm must be >=2 and finish >=1")
    a.out.mkdir(parents=True,exist_ok=True)
    req=Request(a.prompt,negative_prompt=a.negative,width=a.width,height=a.height,seed=a.seed,steps=a.steps)
    req.validate()
    ref_rgb=None
    if a.reference:
        reference=json.loads(a.reference.with_suffix(".json").read_text())
        if (reference.get("width"),reference.get("height"),reference.get("seed"),reference.get("prompt"),reference.get("negative",reference.get("negative_prompt"))) != (req.width,req.height,req.seed,req.prompt,req.negative_prompt):
            p.error("reference metadata does not match size, seed, prompt or negative prompt")
        if reference.get("steps")!=50 or reference.get("actual_steps",50)!=50 or reference.get("stride",1)!=1 or reference.get("integrator","euler")!="euler":
            p.error("reference must be a completed full 50-step Euler run")
        with Image.open(a.reference) as im:
            ref_rgb=np.asarray(im.convert("RGB"))
        if ref_rgb.shape!=(req.height,req.width,3) or hashlib.sha256(ref_rgb.tobytes()).hexdigest()!=reference.get("pixel_sha256"):
            p.error("reference PNG does not match recorded pixel hash")
    pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=not a.resident,fused_metal=True,token_attention=True)
    # Measure the same 100 ms process footprint used by the full benchmark.
    peak=0
    stop=threading.Event()
    def monitor():
        nonlocal peak
        while not stop.is_set():
            peak=max(peak,_footprint() or 0)
            stop.wait(.1)
    thread=threading.Thread(target=monitor,daemon=True)
    thread.start()
    encode_start=time.perf_counter()
    pos,neg=pipe.encode([req.prompt,req.negative_prompt],req.max_sequence_length)
    mx.eval(pos,neg)
    encode_s=time.perf_counter()-encode_start
    encode_peak=peak
    ref_z=None
    for stride in a.strides:
        mx.reset_peak_memory()
        peak=encode_peak
        start=time.perf_counter()
        pipe._load_transformer()
        z,full,elapsed=sample(pipe.transformer,req,pos,neg,stride,warm=a.warm,finish=a.finish,integrator=a.integrator)
        denoise=sum(elapsed)
        pipe.free_transformer()
        rgb=pipe.decode(z)
        total=time.perf_counter()-start
        arr=np.array(z)
        if stride==1 and a.reference is None:
            ref_rgb,ref_z=rgb.copy(),arr.copy()
        delta=rgb.astype(np.float32)-ref_rgb.astype(np.float32)
        mse=float(np.mean(delta**2))
        record=dict(encode_s=encode_s,sampled_physical_peak_bytes=peak,reference_pixel_sha256=hashlib.sha256(ref_rgb.tobytes()).hexdigest(),width=req.width,height=req.height,prompt=req.prompt,negative=req.negative_prompt,seed=req.seed,steps=req.steps,stride=stride,warm=a.warm,finish=a.finish,integrator=a.integrator,resident=a.resident,full_cfg_steps=full,network_evaluations=2*len(full),denoise_s=denoise,total_s=total,step_s=elapsed,peak_mlx_bytes=mx.get_peak_memory(),physical_after_bytes=_footprint(),rgb_mae=float(np.mean(np.abs(delta))),rgb_psnr_db=10*math.log10(255**2/mse) if mse else None,rgb_exact=bool(mse==0),latent_relative_l2=float(np.linalg.norm(arr-ref_z)/np.linalg.norm(ref_z)) if ref_z is not None else None,latent_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        Image.fromarray(rgb).save(a.out/f"stride{stride}.png")
        (a.out/f"stride{stride}.json").write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps({k:v for k,v in record.items() if k!="step_s"}),flush=True)
    stop.set()
    thread.join()


if __name__=="__main__":
    main()
