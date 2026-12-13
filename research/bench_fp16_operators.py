"""Real-weight BF16/FP16 block timing and FP16 fusion screening on Metal.

Candidates stay local to this benchmark; no production dispatch change.
Require exact finite FP16 output before considering a fused candidate.
Operator timings are independent diagnostics, not a sampler speedup.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from moss_image_mlx import metal_attention, metal_ffn, metal_qk
from moss_image_mlx.dit import _gated_add, _head_norm, _norm_modulate, rotate, situ, attention
from moss_image_mlx.mapped_dit import load_mapped_transformer
from moss_image_mlx.pipeline import MOSSImagePipeline
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.torch_randn import randn


def fp16_attention_kernel():
    header=metal_attention.HEADER
    old="inline float bf(ushort x) { return as_type<float>(uint(x)<<16); }"
    assert header.count(old)==1
    header=header.replace(old,"inline float bf(ushort x) { return float(as_type<half>(x)); }")
    start=header.index("inline ushort br(float x)")
    end=header.index("template<uint Groups",start)
    header=header[:start]+"inline ushort br(float x) { return as_type<ushort>(half(x)); }\n"+header[end:]
    for v in ("kk","vv"):
        old=f"as_type<float4>(uint4({v})<<16)"
        assert header.count(old)==1
        header=header.replace(old,f"float4(as_type<half4>({v}))")
    header=header.replace("conditional_t<BFQK,bfloat,float>","conditional_t<BFQK,half,float>")
    return mx.fast.metal_kernel(name="research_fp16_token_attention",input_names=["q","k","v"],
        output_names=["out"],header=header,source=metal_attention.SOURCE,
        compile_options={"math_mode":"safe"})


def timed(fn, rounds):
    mx.eval(fn())
    times=[]
    for _ in range(rounds):
        start=time.perf_counter()
        out=fn()
        mx.eval(out)
        times.append(time.perf_counter()-start)
    return dict(samples_s=times,median_s=statistics.median(times))


def parity(ref, out):
    if not isinstance(ref,(tuple,list)):
        ref,out=[ref],[out]
    mx.eval(ref,out)
    return dict(elements=sum(v.size for v in ref),
                mismatches=sum(int(mx.sum(a!=b).item()) for a,b in zip(ref,out)),
                finite=all(mx.all(mx.isfinite(v)).item() for v in out),
                max_abs=max(float(mx.max(mx.abs(a.astype(mx.float32)-b.astype(mx.float32))).item())
                            for a,b in zip(ref,out)))


def candidate(base, fn, rounds):
    ref=base()
    out=fn()
    result=parity(ref,out)
    del ref,out
    if result["finite"] and result["mismatches"]==0:
        result["timing"]=timed(fn,rounds)
    return result


def rms_summary(x, folded):
    # Accumulate in FP32; restore original units before comparing against epsilon.
    v = np.array(mx.sqrt(mx.mean(x.astype(mx.float32)**2, axis=-1))) * (16 if folded else 1)
    return dict(min=float(v.min()),p01=float(np.quantile(v,.01)),median=float(np.median(v)),
                max=float(v.max()),tokens=int(v.size),below_0p1=int(np.count_nonzero(v<.1)),
                below_0p01=int(np.count_nonzero(v<.01)))


def screen(model, ctx, z, timestep, layers, rounds, folded):
    mod,head=model.modulation(timestep)
    x,rope,*_=model._begin(z,timestep,ctx,prepared=model.prepare_context(ctx,*z.shape[-2:]),
                            modulation=(mod,head))
    mx.eval(x,rope,mod)
    n=x.shape[1]
    attn_kernel=fp16_attention_kernel() if folded else None
    if folded:
        values=mx.arange(65536,dtype=mx.uint32).astype(mx.uint16).view(mx.float16)
        gt,ht=metal_ffn.gate_term(values),metal_ffn.hidden_term(values)
        mx.eval(gt,ht)
    records=[]
    residual_max=[]
    residual_rms=[]
    for i,b in enumerate(model.layers):
        residual_max.append(float(mx.max(mx.abs(x.astype(mx.float32))).item())*(16 if folded else 1))
        residual_rms.append(dict(layer=i, **rms_summary(x,folded)))
        if i not in layers:
            x=b(x,rope,mod)
            mx.eval(x)
            continue
        p=b.proj
        y=_norm_modulate(x,b.norm1.weight,mod[:,1:2],mod[:,0:1])
        q,k,v=p["q"](y),p["k"](y),p["v"](y)
        h=b.heads
        sin,cos=rope
        def qk_base():
            return tuple(rotate(_head_norm(norm,t,h).reshape(1,n,h,128),sin,cos).reshape(t.shape)
                         for norm,t in ((b.q_norm,q),(b.k_norm,k)))
        qn,kn=qk_base()
        mx.eval(y,q,k,v,qn,kn)
        def attn_base():
            return attention(qn,kn,v,rope,h,True)
        o=attn_base()
        x1=_gated_add(x,p["o"](o),mod[:,2:3])
        y1=_norm_modulate(x1,b.norm2.weight,mod[:,4:5],mod[:,3:4])
        packed=p["ffn_up_gate"](y1)
        def situ_base():
            return situ(*mx.split(packed,2,axis=-1))
        hidden=situ_base()
        mx.eval(o,x1,y1,packed,hidden)
        inputs={"q":y,"k":y,"v":y,"o":o,"ffn_up_gate":y1,"ffn_down":hidden}
        projections={name:timed(lambda name=name:p[name](inputs[name]),rounds) for name in inputs}
        record=dict(layer=i,tokens=n,post_attention_rms=rms_summary(x1,folded),full=timed(lambda:b(x,rope,mod),rounds),
                    projections=projections,qk=timed(qk_base,rounds),
                    attention=timed(attn_base,rounds),situ=timed(situ_base,rounds))
        if folded:
            def qk_fused():
                return metal_qk.fused_qk(q,k,b.q_norm.weight,b.k_norm.weight,rope,h)
            half=packed.shape[-1]//2
            def situ_lut():
                return metal_ffn.lookup(inputs=[packed,gt,ht],template=[("H",half)],
                    grid=(n*half,1,1),threadgroup=(256,1,1),
                    output_shapes=[hidden.shape],output_dtypes=[mx.float16])[0]
            def token_attention(half_qk):
                shape=(1,n,h,128)
                return attn_kernel(inputs=[qn.reshape(shape),kn.reshape(shape),v.reshape(shape)],
                    template=[("GROUPS",8),("PAD",8),("TILES",1),("SKIP",True),("BFQK",half_qk)],
                    grid=(((n+63)//64)*256,h,1),threadgroup=(256,1,1),
                    output_shapes=[shape],output_dtypes=[mx.float16])[0].reshape(o.shape)
            record["candidates"]={}
            for name,base,fn in [("qk_fused",qk_base,qk_fused),("situ_lut",situ_base,situ_lut),
                                 ("token_float_qk",attn_base,lambda:token_attention(False)),
                                 ("token_half_qk",attn_base,lambda:token_attention(True))]:
                try:
                    record["candidates"][name]=candidate(base,fn,rounds)
                except (RuntimeError,ValueError) as e:
                    record["candidates"][name]={"error":str(e)}
        records.append(record)
        print(json.dumps(record),flush=True)
        x=b(x,rope,mod)
        mx.eval(x)
        del y,q,k,v,qn,kn,o,x1,y1,packed,hidden,inputs
        mx.clear_cache()
        if i==max(layers):
            break
    return dict(records=records,residual_max_original_units=residual_max,residual_rms_original_units=residual_rms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("fixed",type=Path)
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--layers",type=int,nargs="+",default=[0,20,26,41])
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.rounds<=0 or not all(0<=v<42 for v in a.layers):
        p.error("New output path, positive rounds, layers in 0..41 required")
    pipe=MOSSImagePipeline(a.model,stream_text=True,cache_dir=False)
    ctx=pipe.encode(["A vintage poster with the title HELLO, a red ceramic vase on a blue table."],4096)[0]
    z=mx.array(randn((1,128,a.size//16,a.size//16),42))
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    result=dict(device=mx.device_info()["device_name"],mlx=mx.__version__,size=a.size,rounds=a.rounds,
                timestep=t,seed=42,layers=a.layers,results={})
    for name,path,dtype in (("bf16",a.model/"transformer",mx.bfloat16),
                            ("fp16",a.fixed,mx.float16)):
        model=load_mapped_transformer(path,weight_dtype=dtype)
        result["results"][name]=screen(model,ctx,z,t,a.layers,a.rounds,name=="fp16")
        del model
        mx.clear_cache()
        a.output.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
