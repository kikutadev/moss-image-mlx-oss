"""Real original-SFT DiT replay: initial hidden state, modulation, final hidden/velocity.
MLX handles the initial text/video projections and timestep embeddings; the native
replay handles all requested DiT layers and the final video head.
"""
import argparse,json,time
from pathlib import Path
import mlx.core as mx
import numpy as np
from moss_image_mlx.stream_dit import StreamedDiT
from moss_image_mlx.stream_text import StreamedTextEncoder
from moss_image_mlx.dit import Block
from moss_image_mlx.metal_ffn import tables
from moss_image_mlx.torch_randn import randn
from moss_image_mlx.scheduler import timesteps_for,sigmas_for

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--width",type=int);p.add_argument("--height",type=int)
    p.add_argument("--prompt");p.add_argument("--negative-prompt",default="")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--negative",action="store_true")
    p.add_argument("--depth",type=int,default=42)
    a=p.parse_args()
    model=StreamedDiT(a.model/"transformer")
    enc=StreamedTextEncoder(a.model/"text_encoder",a.model/"tokenizer")
    width,height=a.width or a.size,a.height or a.size
    assert width%16==height%16==0 and min(width,height)>0
    prompt=a.negative_prompt if a.negative else (a.prompt or 'A vintage bookstore poster. Large text at top reads "HELLO WORLD". A small red book below.')
    ctx=enc.encode(prompt);del enc;mx.clear_cache()
    z=mx.array(randn((1,128,height//16,width//16),a.seed))
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    x,rope,mod,head,_=model._begin(z,t,ctx);gt,ht=tables()
    mx.eval(x,rope,mod,head,gt,ht)
    a.out.mkdir(parents=True,exist_ok=True)
    def save(name,arr):
        np.array(arr.view(mx.uint16)).tofile(a.out/(name+".bin"))
    for name,arr in [("x",x),("mod",mod),("head",head),("sin",rope[0]),("cos",rope[1]),("gate_table",gt),("hidden_table",ht)]:
        save(name,arr)
    weights=model._read_weights();d=model.config
    assert 0<a.depth<=d["num_layers"]
    layers=[i for i in range(a.depth) if not (a.negative and i==22)]
    times=[];old=mx.set_cache_limit(256*1024**2)
    try:
        for i in layers:
            prefix=f"layers.{i}."
            t0=time.perf_counter()
            block=Block(d["dim"],d["ffn_dim"],d["num_heads"])
            block.load_weights([(k.removeprefix(prefix),weights.pop(k)) for k in list(weights) if k.startswith(prefix)],strict=True)
            x=block(x,rope,mod);mx.eval(x);del block
            times.append((time.perf_counter()-t0)*1000)
        save("block",x)
        velocity=model._finish(x,head,False,z.shape)
        mx.eval(velocity)
        save("velocity",velocity.reshape(1,128,-1).transpose(0,2,1))
    finally:
        mx.set_cache_limit(old);mx.clear_cache()
    meta=dict(tokens=x.shape[1],heads=d["num_heads"],size=a.size if width==height==a.size else None,width=width,height=height,layer=0,layers=layers,negative=a.negative,actual_activations=True,seed=a.seed,mlx=mx.__version__,mlx_stream_wall_ms=sum(times),mlx_layer_ms=times,image_tokens=(height//16)*(width//16))
    (a.out/"meta.json").write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=="__main__":main()
