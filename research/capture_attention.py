"""Capture actual SFT layer inputs and attention from official-seed initial noise.

Temporary fixtures for native engine validation, not distributed model weights.
"""
import argparse,json,time,statistics
from pathlib import Path
import mlx.core as mx
import numpy as np
from moss_image_mlx.stream_dit import StreamedDiT
from moss_image_mlx.stream_text import StreamedTextEncoder
from moss_image_mlx.dit import Block,_norm_modulate,_head_norm,rotate
from moss_image_mlx.metal_ffn import tables
from moss_image_mlx.torch_randn import randn
from moss_image_mlx.scheduler import timesteps_for,sigmas_for

def main():
    p=argparse.ArgumentParser();p.add_argument("model",type=Path);p.add_argument("out",type=Path);p.add_argument("--size",type=int,default=512);p.add_argument("--width",type=int);p.add_argument("--height",type=int);p.add_argument("--layer",type=int,default=0);a=p.parse_args()
    width,height=a.width or a.size,a.height or a.size
    assert width%16==height%16==0 and min(width,height)>0
    model=StreamedDiT(a.model/"transformer")
    enc=StreamedTextEncoder(a.model/"text_encoder",a.model/"tokenizer")
    ctx=enc.encode('A vintage bookstore poster. Large text at top reads "HELLO WORLD". A small red book below.')
    del enc;mx.clear_cache()
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    z=mx.array(randn((1,128,height//16,width//16),42))
    x,rope,mod,_,_=model._begin(z,t,ctx)
    mx.eval(x,rope,mod)
    weights=model._read_weights()
    d=model.config
    for i in range(a.layer+1):
        prefix=f"layers.{i}."
        block=Block(d["dim"],d["ffn_dim"],d["num_heads"])
        block.load_weights([(k.removeprefix(prefix),weights.pop(k)) for k in list(weights) if k.startswith(prefix)],strict=True)
        if i<a.layer:
            x=block(x,rope,mod)
            mx.eval(x);del block;mx.clear_cache()
    y=_norm_modulate(x,block.norm1.weight,mod[:,1:2],mod[:,0:1])
    n=x.shape[1];h=block.heads
    q,k=[rotate(_head_norm(norm,block.proj[name](y),h).reshape(1,n,h,128),*rope) for norm,name in [(block.q_norm,"q"),(block.k_norm,"k")]]
    v=block.proj["v"](y).reshape(1,n,h,128)
    mx.eval(q,k,v)
    def ref():
        return mx.fast.scaled_dot_product_attention(q.transpose(0,2,1,3),k.transpose(0,2,1,3),v.transpose(0,2,1,3),scale=128**-0.5).transpose(0,2,1,3)
    out=ref();mx.eval(out)
    a.out.mkdir(parents=True,exist_ok=True)
    block_out=block(x,rope,mod)
    gt,ht=tables()
    mx.eval(block_out,gt,ht)
    for name,arr in [("q",q),("k",k),("v",v),("attn",out),("x",x),("mod",mod),("sin",rope[0]),("cos",rope[1]),("block",block_out),("gate_table",gt),("hidden_table",ht)]:
        np.array(arr.view(mx.uint16)).tofile(a.out/(name+".bin"))
    ts=[]
    for _ in range(5):
        t0=time.perf_counter();mx.eval(ref());ts.append((time.perf_counter()-t0)*1000)
    bt=[]
    for _ in range(3):
        t0=time.perf_counter();mx.eval(block(x,rope,mod));bt.append((time.perf_counter()-t0)*1000)
    meta=dict(tokens=n,heads=h,size=a.size if width==height==a.size else None,width=width,height=height,layer=a.layer,actual_activations=True,seed=42,mlx=mx.__version__,mlx_wall_ms=statistics.median(ts),mlx_samples=ts,mlx_block_wall_ms=statistics.median(bt),mlx_block_samples=bt)
    (a.out/"meta.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))
if __name__=="__main__":main()
