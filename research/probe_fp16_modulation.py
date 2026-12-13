"""Real SFT conditioning arithmetic across the 50-step Euler schedule, CPU only.

No image generation. Gate groups (2,5) in the fixed checkpoint are restored
to original units for comparison; other groups and head are unscaled.
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from moss_image_mlx.dit import timestep_embedding, silu_like_torch
from moss_image_mlx.mapped_dit import mapped_weights
from moss_image_mlx.scheduler import sigmas_for, timesteps_for


def run(weights, dtype, dim, freq, ts, folded, *, late_fold=False, output_half=False):
    keys = ("time_embedding.0", "time_embedding.1", "shared_block_modulation",
            "video_head_modulation")
    w = {k: (weights[k+".weight"].astype(dtype), weights[k+".bias"].astype(dtype)) for k in keys}
    mx.eval(w)
    def linear(x, k):
        weight, bias = w[k]
        return mx.addmm(bias, x, weight.T)
    output = []
    for t in ts:
        x = mx.array(timestep_embedding(float(t), freq)).astype(dtype)
        x = linear(silu_like_torch(linear(x, keys[0])), keys[1])
        mod = linear(x, keys[2]).astype(mx.float32)
        head = linear(x, keys[3]).astype(mx.float32)
        a = np.array(mod).reshape(6, dim)
        if late_fold:
            # Scale after the projection: no small gate weights are folded.
            a[[2,5]] = (a[[2,5]] / 16).astype(np.float16).astype(np.float32) * 16
        elif folded:
            a[[2,5]] *= 16
        if output_half:
            # FP32 computation, single rounding at the consumer boundary.
            a[[2,5]] = (a[[2,5]] / 16).astype(np.float16).astype(np.float32) * 16
            a[[0,1,3,4]] = a[[0,1,3,4]].astype(np.float16)
            head = head.astype(mx.float16).astype(mx.float32)
        output.append(np.concatenate([a, np.array(head).reshape(2,dim)]))
    return np.stack(output).astype(np.float64)


def summarize(value, ref):
    d = value-ref
    per_step = np.sqrt(np.mean(d*d, axis=(1,2)) / np.maximum(np.mean(ref*ref,axis=(1,2)), 1e-30))
    return dict(rmse=float(np.sqrt(np.mean(d*d))),
                relative_l2=float(np.linalg.norm(d.ravel())/np.linalg.norm(ref.ravel())),
                max_abs_error=float(np.max(np.abs(d))),
                max_step_relative_rmse=float(np.max(per_step)),
                zeros_where_ref_nonzero=int(np.count_nonzero((value==0)&(ref!=0))),
                values=int(value.size))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("fixed",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--alternatives",action="store_true",help="Also screen late-fold and FP32 conditioning")
    a = p.parse_args()
    mx.set_default_device(mx.cpu)
    cfg = json.loads((a.original/"config.json").read_text())
    ts = timesteps_for(sigmas_for(50,5.0))
    src = mapped_weights(a.original)
    fixed = mapped_weights(a.fixed,weight_dtype=mx.float16)
    ref = run(src,mx.float32,cfg["dim"],cfg["freq_dim"],ts,False)
    results = {}
    variants = [
        ("bf16",src,mx.bfloat16,False,{}),
        ("fp16_fixed",fixed,mx.float16,True,{}),
    ]
    if a.alternatives:
        variants += [
            ("fp16_late_fold",src,mx.float16,False,{"late_fold":True}),
            ("fp32_then_fp16",src,mx.float32,False,{"output_half":True}),
        ]
    for name, weights, dtype, folded, options in variants:
        val = run(weights,dtype,cfg["dim"],cfg["freq_dim"],ts,folded,**options)
        if not np.isfinite(val).all():
            raise RuntimeError(f"Nonfinite modulation: {name}")
        results[name] = {
            "gates": summarize(val[:,[2,5]],ref[:,[2,5]]),
            "shift_scale": summarize(val[:,[0,1,3,4]],ref[:,[0,1,3,4]]),
            "head": summarize(val[:,6:],ref[:,6:]),
        }
    report = dict(device="CPU", steps=50, shift=5, scale=1/16,
                  reference="original BF16 weights expanded to FP32",
                  gate_range=[float(np.min(ref[:,[2,5]])),float(np.max(ref[:,[2,5]]))],
                  results=results)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
