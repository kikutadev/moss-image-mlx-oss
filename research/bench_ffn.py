"""Exact BF16 SiTU lookup and RMSNorm-modulate probe using MOSS dimensions."""
import json, statistics, time
import mlx.core as mx
from moss_image_mlx.dit import situ, _norm_modulate

from moss_image_mlx.metal_ffn import tables, situ_packed, norm_modulate

def compare(a,b):
    x,y=a(),b();mx.eval(x,y)
    mismatch=mx.sum(x!=y).item()
    err=mx.max(mx.abs(x.astype(mx.float32)-y.astype(mx.float32))).item()
    del x,y
    samples=[[],[]];peaks=[[],[]]
    for i in range(9):
        for j in ([0,1] if i%2==0 else [1,0]):
            mx.reset_peak_memory()
            t=time.perf_counter(); z=(a,b)[j]();mx.eval(z)
            samples[j].append((time.perf_counter()-t)*1000);peaks[j].append(mx.get_peak_memory());del z
    a,b=map(statistics.median,samples)
    return dict(mismatch=mismatch,max_abs=err,baseline_ms=a,candidate_ms=b,speedup=a/b,samples=samples,peak_bytes=list(map(max,peaks)))

def main():
    mx.random.seed(42)
    results=[]
    for n in (1280,4352,16640):
        h=8192
        # Standard-normal plus wider values exercise tanh saturation.
        x=(mx.random.normal((n,2*h))*3).astype(mx.bfloat16)
        mx.eval(x)
        def base(): return situ(*mx.split(x,2,axis=-1))
        def opt(): return situ_packed(x)
        a=compare(base,opt)
        del x
        mx.clear_cache()
        y=mx.random.normal((n,3072)).astype(mx.bfloat16)
        w,s,t=[mx.random.normal((3072,)).astype(mx.bfloat16) for _ in range(3)]
        mx.eval(y,w,s,t)
        def nb():return _norm_modulate(y,w,s,t)
        def no():return norm_modulate(y,w,s,t)
        b=compare(nb,no)
        results.append(dict(tokens=n,situ=a,norm=b))
        del y,w,s,t
        mx.clear_cache()
    print(json.dumps(dict(device=mx.device_info()["device_name"],mlx=mx.__version__,results=results),indent=2))
if __name__=="__main__":main()
