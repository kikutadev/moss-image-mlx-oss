"""Real-weight MLX compute attribution and lossless attention layout screen.

All variants retain original BF16 weights and FP32 accumulation order.
Pre-expanded K/V is an exact representation, not a new precision mode.
Timings include layout preparation for each attention call. Independent
operator timings are diagnostic and must not be treated as sampler time.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import mlx.core as mx
from moss_image_mlx.dit import _normalize_qk, _gated_add, attention
from moss_image_mlx import metal_attention as ma
from moss_image_mlx.pipeline import MOSSImagePipeline, _footprint
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn
from bench_exact_layout import PROMPTS


def layout_kernel(fp32, head_major):
    header=ma.HEADER
    if head_major:
        old="uint ix=((chunk+row)*s.heads+h)*D+c;"
        assert header.count(old)==1
        header=header.replace(old,"uint ix=(h*s.tokens+chunk+row)*D+c;")
    source=ma.SOURCE
    if fp32:
        old="device const ushort* q,device const ushort* k,device const ushort* v,"
        assert header.count(old)==1
        header=header.replace(old,"device const ushort* q,device const float* k,device const float* v,")
        start=header.index("            ushort4 kk=")
        end=header.index("\n        }",start)
        header=header[:start]+"""            ks[row*(P/4)+c/4]=chunk+row<s.tokens?*reinterpret_cast<device const float4*>(k+ix):float4(0);
            vs[row*(P/4)+c/4]=chunk+row<s.tokens?*reinterpret_cast<device const float4*>(v+ix):float4(0);"""+header[end:]
        source=source.replace("reinterpret_cast<device const ushort*>(k)","reinterpret_cast<device const float*>(k)").replace("reinterpret_cast<device const ushort*>(v)","reinterpret_cast<device const float*>(v)")
    kernel=mx.fast.metal_kernel(name=f"moss_layout_{int(fp32)}_{int(head_major)}",input_names=["q","k","v"],output_names=["out"],source=source,header=header,compile_options={"math_mode":"safe"})
    def run(q,k,v):
        n,h=q.shape[1:3]
        if head_major:
            k=mx.contiguous(k.transpose(0,2,1,3))
            v=mx.contiguous(v.transpose(0,2,1,3))
        if fp32:
            k=k.astype(mx.float32);v=v.astype(mx.float32)
        return kernel(inputs=[q,k,v],template=[("GROUPS",8),("PAD",8),("TILES",1),("SKIP",True),("BFQK",False)],grid=(((n+63)//64)*256,h,1),threadgroup=(256,1,1),output_shapes=[q.shape],output_dtypes=[mx.bfloat16])[0]
    return run


def measure(fn, rounds):
    out=fn();mx.eval(out);del out
    samples=[]
    base=mx.get_active_memory()
    mx.reset_peak_memory()
    for _ in range(rounds):
        t=time.perf_counter();out=fn();mx.eval(out)
        samples.append(time.perf_counter()-t);del out
    return dict(samples_s=samples,median_s=statistics.median(samples),allocator_extra_bytes=max(0,mx.get_peak_memory()-base))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--width",type=int,default=1024)
    p.add_argument("--height",type=int,default=1024)
    p.add_argument("--layers",nargs="+",type=int,default=[0,20,41])
    p.add_argument("--rounds",type=int,default=5)
    a=p.parse_args()
    pipe=MOSSImagePipeline(a.model,cache_dir=False,stream_text=True,map_dit=True,fused_metal=True,token_attention=True)
    ctx=pipe.encode([PROMPTS[0]],4096)[0]
    pipe._load_transformer();m=pipe.transformer
    z=mx.array(randn((1,128,a.height//16,a.width//16),42))
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    mod,head=m.modulation(t)
    x,rope,*_=m._begin(z,t,ctx,prepared=m.prepare_context(ctx,*z.shape[-2:]),modulation=(mod,head))
    mx.eval(x,rope,mod)
    n,d=x.shape[1:];h=24
    variants={"token":ma.token_attention,"mlx_sdpa":lambda q,k,v:mx.fast.scaled_dot_product_attention(q.transpose(0,2,1,3),k.transpose(0,2,1,3),v.transpose(0,2,1,3),scale=128**-.5).transpose(0,2,1,3),"fp32_token":layout_kernel(True,False),"bf16_head":layout_kernel(False,True),"fp32_head":layout_kernel(True,True)}
    records=[]
    for i,b in enumerate(m.layers):
        if i not in a.layers:
            x=b(x,rope,mod);mx.eval(x);continue
        p=b.proj
        y=b._modulate(x,b.norm1.weight,mod[:,1:2],mod[:,0:1]);mx.eval(y)
        q,k,rotated=_normalize_qk(b,p["q"](y),p["k"](y),rope)
        assert rotated
        q,k=q.reshape(1,n,h,128),k.reshape(1,n,h,128)
        v=p["v"](y).reshape(1,n,h,128);mx.eval(q,k,v)
        ref=ma.token_attention(q,k,v);mx.eval(ref)
        att={}
        for name,fn in variants.items():
            out=fn(q,k,v);mx.eval(out)
            delta=out.astype(mx.float32)-ref.astype(mx.float32)
            att[name]=dict(mismatches=int(mx.sum(out!=ref).item()),max_abs=mx.max(mx.abs(delta)).item(),samples_s=[])
            del out,delta
        for r in range(a.rounds):
            order=list(variants) if r%2==0 else list(reversed(variants))
            for name in order:
                tick=time.perf_counter();out=variants[name](q,k,v);mx.eval(out)
                att[name]["samples_s"].append(time.perf_counter()-tick);del out
        for name in att:
            med=statistics.median(att[name]["samples_s"])
            att[name].update(median_s=med,tflops=4*d*n*n/med/1e12)
        o=ref.reshape(1,n,d);x1=_gated_add(x,p["o"](o),mod[:,2:3]);mx.eval(x1)
        y1=b._modulate(x1,b.norm2.weight,mod[:,4:5],mod[:,3:4]);mx.eval(y1)
        packed=p["ffn_up_gate"](y1);hidden=b._activation(packed);mx.eval(packed,hidden)
        ins={"q":y,"k":y,"v":y,"o":o,"ffn_up_gate":y1,"ffn_down":hidden}
        projections={}
        for name,inp in ins.items():
            record=measure(lambda:p[name](inp),a.rounds)
            record["tflops"]=2*n*p[name].weight.shape[0]*p[name].weight.shape[1]/record["median_s"]/1e12
            projections[name]=record
        full=measure(lambda:b(x,rope,mod),a.rounds)
        records.append(dict(layer=i,attention=att,projections=projections,full=full,physical_after_bytes=_footprint()))
        del q,k,v,ref,o,x1,y1,packed,hidden,ins,y
        x=b(x,rope,mod);mx.eval(x)
        mx.clear_cache()
        if i==max(a.layers):break
    print(json.dumps(dict(width=a.width,height=a.height,tokens=n,device=mx.device_info()["device_name"],mlx=mx.__version__,rounds=a.rounds,records=records),indent=2))

if __name__=="__main__":
    main()
