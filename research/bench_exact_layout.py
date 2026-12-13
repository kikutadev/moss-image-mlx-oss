"""Original BF16 MLX execution/layout screen; no changes to sampling.

Measure real 1024² CFG inputs using the pinned model. Packed QKV preserves
every weight value, with independent Q/K normalization and attention.
NN layout changes physical strides only. Exact hidden and velocity checks
are required before proceeding to full generation.
"""
import argparse
import hashlib
import json
import os
import statistics
import threading
import time
from pathlib import Path
import mlx.core as mx
import numpy as np
from moss_image_mlx.dit import _normalize_qk, _gated_add, attention
from moss_image_mlx.pipeline import MOSSImagePipeline, _footprint
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn

PROMPTS = [
    "Editorial product photograph of a handmade matte ivory ceramic vase with eucalyptus on a warm beige linen-covered table, natural window light from the left, subtle realistic shadows, refined minimal composition with generous copy space on the right, crisp fine texture, no lettering or logo.",
    "worst quality, bad anatomy, watermark, jpeg artifact",
]

def packed(block, w, x, rope, mod):
    sa,ca,ga,sf,cf,gf=(mod[:,i:i+1] for i in range(6))
    p=block.proj
    y=block._modulate(x,block.norm1.weight,ca,sa)
    q,k,v=mx.split(y@w.T,3,axis=-1)
    q,k,rotated=_normalize_qk(block,q,k,rope)
    x=_gated_add(x,p["o"](attention(q,k,v,rope,block.heads,rotated,True)),ga)
    y=block._modulate(x,block.norm2.weight,cf,sf)
    return _gated_add(x,p["ffn_down"](block._activation(p["ffn_up_gate"](y))),gf)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--resident",action="store_true")
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--layout",choices=("control","packed","nn"),default="control")
    a=p.parse_args()
    peak=0
    stop=threading.Event()
    def monitor():
        nonlocal peak
        while not stop.is_set():
            peak=max(peak,_footprint() or 0)
            stop.wait(.1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=not a.resident,fused_metal=True,token_attention=True)
        ctx=pipe.encode(PROMPTS,4096)
        tick=time.perf_counter()
        pipe._load_transformer();m=pipe.transformer;mx.eval(m.parameters())
        load_s=time.perf_counter()-tick
        z=mx.array(randn((1,128,64,64),42))
        t=float(timesteps_for(sigmas_for(50,5.0))[0])
        mod,head=m.modulation(t)
        pairs=[m._begin(z,t,c,prepared=m.prepare_context(c,64,64),modulation=(mod,head)) for c in ctx]
        xs=[q[0] for q in pairs];ropes=[q[1] for q in pairs]
        mx.eval(xs,ropes,mod,head)
        blocks=m.layers[:a.depth]
        def run(ws=None):
            states=[]
            for j in range(2):
                x=xs[j]
                for i,b in enumerate(blocks):
                    if j==1 and i==22: continue
                    x=b(x,ropes[j],mod) if ws is None else packed(b,ws[i],x,ropes[j],mod)
                states.append(x)
            out=[m._finish(x,head,False,z.shape) for x in states]
            mx.eval(states,out)
            return states+out
        def digest(x):
            return hashlib.sha256(np.array(x.view(mx.uint16)).tobytes()).hexdigest()
        ref=run()
        reference=[digest(x) for x in ref]
        del ref
        mx.clear_cache()
        pack_start=time.perf_counter()
        ws=None
        if a.layout=="packed":
            ws=[mx.concatenate([b.proj[k].weight for k in ("q","k","v")],axis=0) for b in blocks]
            mx.eval(ws)
        elif a.layout=="nn":
            for b in blocks:
                for linear in b.proj.values():
                    weight=mx.contiguous(linear.weight.T).T
                    mx.eval(weight)
                    linear.weight=weight
        pack_s=time.perf_counter()-pack_start
        candidate=run(ws)
        hashes=[digest(x) for x in candidate]
        del candidate
        mx.clear_cache()
        samples=[]
        mx.reset_peak_memory()
        for _ in range(a.rounds):
            tick=time.perf_counter()
            out=run(ws)
            samples.append(time.perf_counter()-tick)
            assert [digest(x) for x in out]==hashes
            del out
        print(json.dumps(dict(resident=a.resident,layout=a.layout,depth=a.depth,tokens=[x.shape[1] for x in xs],load_s=load_s,pack_s=pack_s,reference=reference,hashes=hashes,exact=reference==hashes,samples_s=samples,median_s=statistics.median(samples),sampled_physical_peak_bytes=peak,peak_mlx_bytes=mx.get_peak_memory(),mlx=mx.__version__,command_buffer={k:os.getenv(k) for k in ("MLX_MAX_OPS_PER_BUFFER","MLX_MAX_MB_PER_BUFFER")}),indent=2))
    finally:
        stop.set();thread.join()

if __name__=="__main__":
    main()
