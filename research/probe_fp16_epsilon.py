"""Measure the RMSNorm epsilon effect of the 1/16 residual fold.

RMSNorm(cx, c*c*eps) == RMSNorm(x, eps) in real arithmetic.
Only residual-stream norms need adjustment: Q/K norms are unchanged.
Use real SFT blocks with controlled RMS inputs, not image trajectories.
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from moss_image_mlx.dit import Block, _gated_add, _normalize_qk, attention, rope_table
from moss_image_mlx.mapped_dit import mapped_weights
from probe_fp16_block import modulate


def block_with_eps(block,x,rope,mod,eps):
    p=block.proj
    def norm(x,w,scale,shift):
        return (mx.fast.rms_norm(x.astype(mx.float32),None,eps).astype(x.dtype)*w)*(1+scale)+shift
    y=norm(x,block.norm1.weight,mod[:,1:2],mod[:,0:1])
    q,k,rotated=_normalize_qk(block,p["q"](y),p["k"](y),rope)
    x=_gated_add(x,p["o"](attention(q,k,p["v"](y),rope,block.heads,rotated)),mod[:,2:3])
    y=norm(x,block.norm2.weight,mod[:,4:5],mod[:,3:4])
    return _gated_add(x,p["ffn_down"](block._activation(p["ffn_up_gate"](y))),mod[:,5:6])


def errors(value,ref):
    d=value.astype(np.float64)-ref.astype(np.float64)
    return dict(rmse=float(np.sqrt(np.mean(d*d))),
                relative_l2=float(np.linalg.norm(d.ravel())/np.linalg.norm(ref.ravel())),
                max_abs=float(np.max(np.abs(d))),finite=bool(np.isfinite(value).all()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("fixed",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    mx.set_default_device(mx.cpu)
    cfg=json.loads((a.original/"config.json").read_text())
    original=mapped_weights(a.original)
    fixed=mapped_weights(a.fixed,weight_dtype=mx.float16)
    rng=np.random.default_rng(42)
    base=rng.normal(size=(1,8,cfg["dim"])).astype(np.float32)
    inputs={str(v):base*v for v in (0.001,0.01,0.1,1.,10.)}
    stress=base*20
    stress[0,:,0]=62000
    inputs["62000_outlier"]=stress
    report={}
    for idx in (0,26,41):
        results={}
        prefix=f"layers.{idx}."
        for name,w,dtype,c in (("reference",original,mx.float32,1.),("fixed",fixed,mx.float16,1/16)):
            block=Block(cfg["dim"],cfg["ffn_dim"],cfg["num_heads"])
            block.load_weights([(k.removeprefix(prefix),v.astype(dtype)) for k,v in w.items() if k.startswith(prefix)],strict=True)
            mod=modulate(w,dtype,500.,cfg)
            rope=rope_table(2,2,4,cfg["dim"]//cfg["num_heads"],cfg["rope_base"],dtype)
            mx.eval(block.parameters(),mod,rope)
            for key,x in inputs.items():
                y=mx.array(x*c).astype(dtype)
                if name=="reference":
                    ref=np.array(block(y,rope,mod).astype(mx.float32))
                    results[key]={"reference":ref}
                else:
                    ref=results[key].pop("reference")
                    stock=np.array(block(y,rope,mod).astype(mx.float32))/c
                    corrected=np.array(block_with_eps(block,y,rope,mod,1e-6*c*c).astype(mx.float32))/c
                    results[key]=dict(stock=errors(stock,ref),corrected=errors(corrected,ref),
                                      changed=int(np.count_nonzero(stock!=corrected)))
            del block,mod,rope
            mx.clear_cache()
        report[str(idx)]=results
        print(idx,json.dumps(results),flush=True)
    a.output.write_text(json.dumps(dict(device="CPU",timestep=500,scale=1/16,stock_epsilon=1e-6,
        corrected_epsilon=1e-6/256,inputs="synthetic residuals; real SFT weights",
        results=report),indent=2)+"\n")

if __name__=="__main__":
    main()
