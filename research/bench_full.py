"""Separate-process official-seed full-pipeline baseline/candidate benchmark.
Use /usr/bin/time -l around each invocation for physical footprint.
Optionally retain full-resolution PNGs and latent hashes for quality comparison.
Sample parent+native child physical footprint every 100 ms; not an OS lifetime peak.
"""
import argparse, ctypes, hashlib, json, os, sys, threading, time
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--width",type=int)
    p.add_argument("--height",type=int)
    p.add_argument("--prompt",default='A vintage bookstore poster. Large text at top reads "HELLO WORLD". A small red book below.')
    p.add_argument("--negative",default="")
    p.add_argument("--output",help="Optional full-resolution PNG for quality evaluation")
    p.add_argument("--latent-output",help="Optional final latent safetensors for decoder parity")
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--mode",choices=["baseline","optimized"],required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--stream-text",action="store_true")
    p.add_argument("--stream-dit",action="store_true")
    p.add_argument("--map-dit",action="store_true")
    p.add_argument("--native-dit")
    p.add_argument("--token-attention",action="store_true")
    p.add_argument("--vae-cache-mib",type=int,default=None,choices=(0,64,128,256,512,1024))

    p.add_argument("--upstream-root",type=Path,help="Import the unchanged upstream comparison checkout")
    p.add_argument("--checkpoint",type=Path,help="Opt-in exact stock sampler checkpoint; resume existing matching checkpoint")
    a=p.parse_args()
    if a.vae_cache_mib is None:
        a.vae_cache_mib=1024 if a.upstream_root else 256
    if a.upstream_root:
        if a.mode!="baseline" or a.vae_cache_mib!=1024 or any((a.stream_text,a.stream_dit,a.map_dit,a.native_dit,a.token_attention)):
            p.error("Unmodified upstream only supports baseline")
        sys.path.insert(0,str(a.upstream_root.resolve()))
    else:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import mlx.core as mx
    import moss_image_mlx
    from moss_image_mlx.pipeline import MOSSImagePipeline, Request, _sample
    from moss_image_mlx.torch_randn import randn
    if a.upstream_root and not Path(moss_image_mlx.__file__).resolve().is_relative_to(a.upstream_root.resolve()):
        raise RuntimeError("Incorrect upstream import")
    print("engine:",moss_image_mlx.__file__,file=sys.stderr,flush=True)
    opt=a.mode=="optimized"
    flat_blocks=not bool(a.upstream_root)
    req=Request(prompt=a.prompt,negative_prompt=a.negative,width=a.width or a.size,height=a.height or a.size,steps=a.steps,seed=a.seed)
    kwargs={} if a.upstream_root else dict(stream_text=a.stream_text,stream_dit=a.stream_dit,map_dit=a.map_dit,native_dit=a.native_dit,token_attention=a.token_attention,vae_cache_mib=a.vae_cache_mib)
    pipe=MOSSImagePipeline(a.model_dir,cache_dir=False,**kwargs)
    lib=ctypes.CDLL("/usr/lib/libproc.dylib")
    def _footprint(pid=None):
        buf=(ctypes.c_uint64*64)()
        if lib.proc_pid_rusage(os.getpid() if pid is None else pid,4,ctypes.cast(buf,ctypes.c_void_p)):
            return None
        return int(buf[9])
    stop=threading.Event()
    sampled={"parent":0,"child":0,"combined":0,"count":0}
    def monitor():
        while not stop.is_set():
            parent=_footprint()
            proc=getattr(pipe.transformer,"_process",None)
            child=_footprint(proc.pid) if proc is not None else 0
            if parent is not None and child is not None:
                for key,value in (("parent",parent),("child",child),("combined",parent+child)):
                    sampled[key]=max(sampled[key],value)
                sampled["count"]+=1
            stop.wait(.1)
    thread=threading.Thread(target=monitor,daemon=True)
    mx.reset_peak_memory()
    start=time.perf_counter()
    thread.start()
    # Same component lifecycle as upstream generate_many; both prompts before freeing TE.
    pos,neg=pipe.encode([req.prompt,req.negative_prompt],req.max_sequence_length,keep=True)
    mx.eval(pos,neg)
    pipe.free_text_encoder()
    encode=time.perf_counter()-start
    phase_memory={'after_encode':_footprint()}
    t=time.perf_counter();pipe._load_transformer();m=pipe.transformer;mx.eval(m.parameters())
    load=time.perf_counter()-t
    if not a.upstream_root:
        m.enable_fused_qk(opt);m.enable_fused_ffn(opt)
    z=mx.array(randn((1,128,req.height//16,req.width//16),req.seed))
    mx.eval(z)
    phase_memory['after_load']=_footprint()
    steps=[]; step_footprints=[]; native_footprints=[]
    resume_count=0
    # Record the actual native library and execution policy, not just the
    # Python driver revision. Checkpoints cannot silently switch kernels.
    native_config={}
    if a.native_dit:
        for name in ("MOSS_STEEL_LIB","MOSS_STEEL_SOURCE_LIB"):
            path=os.getenv(name)
            native_config[name]=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
        for name in ("MOSS_GEMM","MOSS_FUSED_RESIDUAL","MOSS_FFN_ROWS","MOSS_ATTN","MOSS_ATTN_HEADS","MOSS_BATCH_LAYERS","MOSS_STAGE_BUFFERS","MOSS_INFLIGHT","MOSS_STEEL_TILE","MOSS_STEEL_SWIZZLE"):
            native_config[name]=os.getenv(name)
    if a.checkpoint:
        from stock_resume import sample as resume_sample,save as save_checkpoint,load as load_checkpoint
        import subprocess
        def revision(path):
            return subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
        from dataclasses import asdict
        key=dict(request=asdict(req),model=str(Path(a.model_dir).resolve()),mode=a.mode,upstream=bool(a.upstream_root),revision=revision(a.upstream_root or Path(__file__).resolve().parents[1]),native_revision=revision(a.native_dit) if a.native_dit else None,stream_text=a.stream_text,stream_dit=a.stream_dit,map_dit=a.map_dit,token_attention=a.token_attention,vae_cache_mib=a.vae_cache_mib,vae_flat_blocks=flat_blocks,native_config=native_config)
        if a.checkpoint.exists():
            z,steps,old_peak=load_checkpoint(a.checkpoint,key)
            if z.shape!=(1,128,req.height//16,req.width//16):raise ValueError("resume latent shape mismatch")
            resume_count=len(steps)
            for k,v in old_peak.items():sampled[k]=max(sampled[k],v)
            print(f"Resuming after {resume_count} exact Euler steps",file=sys.stderr,flush=True)
    t=time.perf_counter();last=t
    def step(i,n):
        nonlocal last
        now=time.perf_counter();steps.append(now-last);last=now
        step_footprints.append(_footprint())
        proc=getattr(m,'_process',None)
        if proc is not None: native_footprints.append(_footprint(proc.pid))
        print(f"step {i+1}/{n}: {steps[-1]:.3f}s, elapsed {now-t:.3f}s",file=sys.stderr,flush=True)
    try:
        if a.checkpoint:
            def completed(i,n,latent):
                step(i,n)
                save_checkpoint(a.checkpoint,key,latent,steps,sampled.copy())
            out=resume_sample(m,req,pos,neg,z,reuse=opt,start=resume_count,completed=completed)
        elif a.upstream_root:
            out=_sample(m,req,pos,neg,z,step)
        else:
            out=_sample(m,req,pos,neg,z,step,reuse_conditioning=opt)
    except BaseException:
        stop.set();thread.join()
        if a.native_dit:pipe.free_transformer()
        raise
    denoise=time.perf_counter()-t
    latent_hash=hashlib.sha256(np.array(out).tobytes()).hexdigest()
    phase_memory['after_denoise']=_footprint()
    if a.latent_output: mx.save_safetensors(a.latent_output,{'latents':out})
    del m
    pipe.free_transformer()
    phase_memory['before_decode']=_footprint()
    t=time.perf_counter();im=pipe.decode(out);decode=time.perf_counter()-t
    phase_memory['after_decode']=_footprint()
    stop.set();thread.join()
    total=time.perf_counter()-start
    if a.output:
        from PIL import Image
        Image.fromarray(im).save(a.output)
    print(json.dumps(dict(mode=a.mode,upstream=bool(a.upstream_root),stream_text=a.stream_text,stream_dit=a.stream_dit,map_dit=a.map_dit,native_dit=bool(a.native_dit),token_attention=a.token_attention,device=mx.device_info()["device_name"],mlx=mx.__version__,size=a.size if req.width==req.height==a.size else None,width=req.width,height=req.height,steps=a.steps,actual_steps=len(steps),guidance=req.guidance,shift=req.shift,uncond_skip_layers=req.uncond_skip_layers,seed=a.seed,prompt=req.prompt,negative_prompt=req.negative_prompt,prompt_tokens=[pos.shape[1],neg.shape[1]],encode_s=encode,load_s=load,denoise_s=denoise,decode_s=decode,vae_cache_mib=a.vae_cache_mib,vae_flat_blocks=flat_blocks,total_s=total,checkpoint_sampler=bool(a.checkpoint),resumed_from_step=resume_count,completed_step_s=sum(steps),native_steel=bool(a.native_dit and os.getenv("MOSS_STEEL_LIB")),native_steel_source=bool(a.native_dit and os.getenv("MOSS_STEEL_SOURCE_LIB")),native_config=native_config,step_s=steps,phase_footprint_bytes=phase_memory,step_footprint_bytes=step_footprints,native_step_footprint_bytes=native_footprints,sampled_physical_peak_bytes=sampled,command_buffer_settings={k:os.environ.get(k) for k in ("MLX_MAX_OPS_PER_BUFFER","MLX_MAX_MB_PER_BUFFER","MOSS_BATCH_LAYERS","MOSS_STAGE_BUFFERS")},peak_mlx_bytes=mx.get_peak_memory(),latent_sha256=latent_hash,pixel_sha256=hashlib.sha256(im.tobytes()).hexdigest()),indent=2))
if __name__=="__main__":main()
