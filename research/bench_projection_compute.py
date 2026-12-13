"""Memory-for-throughput screen using the real BF16 layer 20 activations.

FP32 pre-expansion preserves every BF16 value; output cast retains the
original BF16 boundary. CPU/GPU row splitting is evaluated including the
join and any synchronization, not assumed to be bit-identical.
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
from bench_exact_layout import PROMPTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--rounds",type=int,default=5)
    a=p.parse_args()
    pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
    ctx=pipe.encode([PROMPTS[0]],4096)[0]
    pipe._load_transformer();m=pipe.transformer
    z=mx.array(randn((1,128,64,64),42))
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    mod,head=m.modulation(t)
    x,rope,*_=m._begin(z,t,ctx,prepared=m.prepare_context(ctx,64,64),modulation=(mod,head))
    mx.eval(x,rope,mod)
    for b in m.layers[:20]:
        x=b(x,rope,mod);mx.eval(x)
    b=m.layers[20];p=b.proj
    y=b._modulate(x,b.norm1.weight,mod[:,1:2],mod[:,0:1]);mx.eval(y)
    q,k,rotated=_normalize_qk(b,p["q"](y),p["k"](y),rope)
    o=attention(q,k,p["v"](y),rope,b.heads,rotated,True)
    x1=_gated_add(x,p["o"](o),mod[:,2:3]);mx.eval(x1)
    y1=b._modulate(x1,b.norm2.weight,mod[:,4:5],mod[:,3:4]);mx.eval(y1)
    hidden=b._activation(p["ffn_up_gate"](y1));mx.eval(hidden)
    cpu=mx.new_stream(mx.cpu)
    gpu=mx.default_stream(mx.gpu)
    result={}
    for name,inp in (("q",y),("ffn_up_gate",y1),("ffn_down",hidden)):
        weight=p[name].weight
        w32=weight.astype(mx.float32)
        mx.eval(w32)
        def base():
            return mx.matmul(inp,weight.T,stream=gpu)
        def expanded():
            return mx.matmul(inp.astype(mx.float32),w32.T,stream=gpu).astype(mx.bfloat16)
        def split(rows):
            first=mx.matmul(inp[:,:rows],weight.T,stream=cpu)
            second=mx.matmul(inp[:,rows:],weight.T,stream=gpu)
            mx.async_eval(first,second)
            return mx.concatenate([first,second],axis=1,stream=gpu)
        variants={"gpu":base,"fp32_expanded":expanded}
        for rows in (64,128,256,512):
            variants[f"cpu_{rows}"]=lambda rows=rows:split(rows)
        ref=base();mx.eval(ref)
        stats={}
        for key,fn in variants.items():
            out=fn();mx.eval(out)
            diff=out.astype(mx.float32)-ref.astype(mx.float32)
            stats[key]=dict(mismatches=int(mx.sum(out!=ref).item()),max_abs=mx.max(mx.abs(diff)).item(),relative_l2=mx.sqrt(mx.sum(diff*diff)/mx.sum(ref.astype(mx.float32)**2)).item(),samples_s=[],peak_extra_bytes=[])
            del out,diff
        del ref
        for r in range(a.rounds):
            for key in (list(variants) if r%2==0 else list(reversed(variants))):
                base_mem=mx.get_active_memory()
                mx.reset_peak_memory()
                tick=time.perf_counter();out=variants[key]();mx.eval(out)
                stats[key]["samples_s"].append(time.perf_counter()-tick)
                stats[key]["peak_extra_bytes"].append(mx.get_peak_memory()-base_mem)
                del out
        work=2*inp.shape[1]*weight.shape[0]*weight.shape[1]
        for v in stats.values():
            v["median_s"]=statistics.median(v["samples_s"])
            v["tflops"]=work/v["median_s"]/1e12
        result[name]=dict(shape=list(inp.shape),weight_shape=list(weight.shape),fp32_weight_bytes=w32.nbytes,variants=stats,physical_after_bytes=_footprint())
        del w32
        mx.clear_cache()
    print(json.dumps(dict(device=mx.device_info()["device_name"],mlx=mx.__version__,layer=20,rounds=a.rounds,results=result),indent=2))

if __name__=="__main__":
    main()
