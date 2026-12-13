"""Compare fused Metal Q/K normalization and RoPE to actual MLX ops (BF16).
Candidate is intentionally not in production until real-model parity is established.
"""
import json
import statistics
import time

import mlx.core as mx
from moss_image_mlx.dit import RMSNorm, _head_norm, rotate, rope_table

from moss_image_mlx.metal_qk import fused_qk

def probe(side):
    n=side*side+256
    q,k=[mx.random.normal((1,n,3072)).astype(mx.bfloat16) for _ in range(2)]
    qn,kn=RMSNorm(128),RMSNorm(128)
    qn.weight=mx.random.uniform(0.5,1.5,(128,)).astype(mx.bfloat16)
    kn.weight=mx.random.uniform(0.5,1.5,(128,)).astype(mx.bfloat16)
    sin,cos=rope_table(side,side,256,128,10000,mx.bfloat16)
    mx.eval(q,k,qn.weight,kn.weight,sin,cos)
    def baseline():
        return [rotate(_head_norm(norm,x,24).reshape(1,n,24,128),sin,cos).reshape(1,n,3072) for norm,x in [(qn,q),(kn,k)]]
    def candidate():
        return fused_qk(q,k,qn.weight,kn.weight,(sin,cos),24)
    a,b=baseline(),candidate()
    mx.eval(*a,*b)
    mismatches=sum(mx.sum(x!=y).item() for x,y in zip(a,b))
    max_abs=max(mx.max(mx.abs(x.astype(mx.float32)-y.astype(mx.float32))).item() for x,y in zip(a,b))
    del a,b
    samples=[[],[]]; peaks=[[],[]]
    for i in range(11):
        for j in ([0,1] if i%2==0 else [1,0]):
            mx.clear_cache(); mx.reset_peak_memory()
            t=time.perf_counter(); mx.eval(*(baseline,candidate)[j]())
            samples[j].append((time.perf_counter()-t)*1000)
            peaks[j].append(mx.get_peak_memory())
    a,b=map(statistics.median,samples)
    return dict(tokens=n,elements=2*q.size,mismatch=mismatches,max_abs=max_abs,
                baseline_ms=a,candidate_ms=b,speedup=a/b,baseline_samples_ms=samples[0],candidate_samples_ms=samples[1],
                baseline_peak=max(peaks[0]),candidate_peak=max(peaks[1]))
if __name__=="__main__":
    mx.random.seed(123)
    print(json.dumps({"device":mx.device_info()["device_name"],"results":[probe(s) for s in (32,64,128)]},indent=2))
