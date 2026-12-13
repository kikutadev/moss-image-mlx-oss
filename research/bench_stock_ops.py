"""Profile real SFT layer at Stock dimensions, not synthetic matrices."""
import argparse,json,time,statistics
from pathlib import Path
import mlx.core as mx
from moss_image_mlx.dit import Block,_head_norm,rotate,_norm_modulate,_gated_add
from moss_image_mlx.stream_dit import StreamedDiT
from moss_image_mlx.stream_text import StreamedTextEncoder
from moss_image_mlx.torch_randn import randn
from moss_image_mlx.scheduler import sigmas_for,timesteps_for
from moss_image_mlx.metal_ffn import situ_packed,norm_modulate
from moss_image_mlx.metal_attention import token_attention

def main():
    p=argparse.ArgumentParser();p.add_argument("model",type=Path)
    p.add_argument("--width",type=int,default=1536);p.add_argument("--height",type=int,default=1024)
    p.add_argument("--layer",type=int,default=20);p.add_argument("--rounds",type=int,default=5)
    a=p.parse_args()
    model=StreamedDiT(a.model/"transformer")
    enc=StreamedTextEncoder(a.model/"text_encoder",a.model/"tokenizer")
    ctx=enc.encode("Editorial product photograph of a handmade matte ivory ceramic vase with eucalyptus on a warm beige linen-covered table, natural window light from the left, subtle realistic shadows, refined minimal composition with generous copy space on the right, crisp fine texture, no lettering or logo.")
    del enc;mx.clear_cache()
    z=mx.array(randn((1,128,a.height//16,a.width//16),42))
    t=float(timesteps_for(sigmas_for(50,5.0))[0])
    x,rope,mod,_,_=model._begin(z,t,ctx);mx.eval(x,rope,mod)
    weights=model._read_weights();d=model.config
    for i in range(a.layer+1):
        prefix=f"layers.{i}."
        block=Block(d["dim"],d["ffn_dim"],d["num_heads"])
        block.load_weights([(k.removeprefix(prefix),weights.pop(k)) for k in list(weights) if k.startswith(prefix)],strict=True)
        if i<a.layer:
            x=block(x,rope,mod);mx.eval(x);del block;mx.clear_cache()
    y=norm_modulate(x,block.norm1.weight,mod[:,1:2],mod[:,0:1])
    n=x.shape[1];h=block.heads;proj=block.proj
    q,k=[rotate(_head_norm(norm,proj[name](y),h).reshape(1,n,h,128),*rope) for norm,name in [(block.q_norm,"q"),(block.k_norm,"k")]]
    v=proj["v"](y).reshape(1,n,h,128)
    mx.eval(y,q,k,v)
    def attn():
        return mx.fast.scaled_dot_product_attention(q.transpose(0,2,1,3),k.transpose(0,2,1,3),v.transpose(0,2,1,3),scale=128**-0.5).transpose(0,2,1,3).reshape(1,n,-1)
    attn_out=attn();mx.eval(attn_out)
    x1=_gated_add(x,proj["o"](attn_out),mod[:,2:3]);mx.eval(x1)
    y1=norm_modulate(x1,block.norm2.weight,mod[:,4:5],mod[:,3:4]);mx.eval(y1)
    def full_ffn():
        return _gated_add(x1,proj["ffn_down"](situ_packed(proj["ffn_up_gate"](y1))),mod[:,5:6])
    def sliced_ffn(rows,merge_tail=False):
        parts=[]
        bounds=list(range(0,n,rows))+[n]
        # M1 Max Steel split-K for down projection: ceil(M/16)*192 <= 2048.
        # Keep the tail above 160 rows to retain the original regular GEMM.
        if merge_tail and len(bounds)>2 and bounds[-1]-bounds[-2]<=160:
            del bounds[-2]
        for j,e in zip(bounds,bounds[1:]):
            chunk=_gated_add(x1[:,j:e],proj["ffn_down"](situ_packed(proj["ffn_up_gate"](y1[:,j:e]))),mod[:,5:6])
            mx.eval(chunk);parts.append(chunk)
        return mx.concatenate(parts,axis=1)
    def compare(variants):
        ref=variants[0][1]();mx.eval(ref)
        result={}
        valid=[]
        for name,fn in variants:
            try:
                out=fn();mx.eval(out)
                mismatch=mx.sum(ref!=out).item()
                delta=ref.astype(mx.float32)-out.astype(mx.float32)
                result[name]=dict(mismatches=mismatch,max_abs=mx.max(mx.abs(delta)).item(),relative_l2=mx.sqrt(mx.sum(delta*delta)/mx.sum(ref.astype(mx.float32)**2)).item(),samples_ms=[],peak_extra_bytes=[])
                del out,delta;valid.append((name,fn))
            except Exception as e:
                result[name]={"error":str(e)}
        del ref;mx.clear_cache()
        for i in range(a.rounds):
            for name,fn in (valid if i%2==0 else valid[::-1]):
                mx.clear_cache();base=mx.get_active_memory();mx.reset_peak_memory()
                t0=time.perf_counter();out=fn();mx.eval(out)
                result[name]["samples_ms"].append((time.perf_counter()-t0)*1000)
                result[name]["peak_extra_bytes"].append(mx.get_peak_memory()-base)
                del out
        for name,_ in valid:
            result[name]["median_ms"]=statistics.median(result[name]["samples_ms"])
            result[name]["max_extra_bytes"]=max(result[name]["peak_extra_bytes"])
        return result
    at=compare([("mlx",attn)]+[(f"metal_{g}_{skip}_{tiles}_{bfqk}",lambda g=g,skip=skip,tiles=tiles,bfqk=bfqk:token_attention(q,k,v,g,skip,tiles,bfqk).reshape(1,n,-1)) for g,skip,tiles,bfqk in [(4,False,1,False),(8,True,1,False),(12,True,1,False),(8,True,2,False),(8,True,1,True)]])
    ff=compare([("full",full_ffn)]+[(f"rows_{r}",lambda r=r:sliced_ffn(r)) for r in (512,1024,2048,4096)]+[(f"merge_tail_{r}",lambda r=r:sliced_ffn(r,True)) for r in (512,1024,2048)])
    print(json.dumps(dict(width=a.width,height=a.height,layer=a.layer,tokens=n,attention=at,ffn=ff,device=mx.device_info()["device_name"],mlx=mx.__version__),indent=2))
if __name__=="__main__":main()
