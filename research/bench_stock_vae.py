"""Compare VAE strip budgets on an identical saved high-resolution latent.
No overlapping approximate tiles: global GroupNorm reduction stays unchanged.
"""
import argparse,hashlib,json,time,sys,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import mlx.core as mx
from moss_image_mlx import vae
from moss_image_mlx.pipeline import MOSSImagePipeline,_footprint
p=argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("latent")
p.add_argument("--strip-mib",type=int,default=256)
p.add_argument("--output")

p.add_argument("--profile-stages",action="store_true",help="Diagnostic synchronization and separate peak per resnet/upsample")
p.add_argument("--cache-mib",type=int,default=256,choices=[0,64,128,256,512,1024])
p.add_argument("--reference",help="Expected PNG; require exact output pixels")
a=p.parse_args()
assert a.strip_mib in (32,64,128,256)
vae.CONV_STRIP_BYTES=a.strip_mib*1024**2
stage_stats=[]
if a.profile_stages:
    def instrument(cls):
        original=cls.__call__
        def traced(self,x):
            mx.eval(x)
            mx.reset_peak_memory()
            t=time.perf_counter()
            y=original(self,x)
            mx.eval(y)
            stage_stats.append(dict(stage=cls.__name__,input_shape=list(x.shape),output_shape=list(y.shape),elapsed_s=time.perf_counter()-t,peak_mlx_bytes=mx.get_peak_memory(),active_mlx_bytes=mx.get_active_memory(),physical_after_bytes=_footprint()))
            return y
        cls.__call__=traced
    for cls in (vae.ResnetBlock,vae.Upsample,vae.Attention):
        instrument(cls)
z=mx.load(a.latent)["latents"];mx.eval(z)
pipe=MOSSImagePipeline(a.model,cache_dir=False)
mx.reset_peak_memory()
peak=0
stop=threading.Event()
def observe():
    global peak
    while not stop.is_set():
        peak=max(peak,_footprint() or 0)
        stop.wait(.025)
thread=threading.Thread(target=observe,daemon=True)
start=time.perf_counter()
thread.start()
try:
    # Same load/decode/release and uint8 conversion as pipeline.decode.
    # Only convolution strip size and free-buffer cache budget vary.
    pipe._load_vae()
    previous=mx.set_cache_limit(a.cache_mib*1024**2)
    try:
        image=pipe.vae.decode_packed(z)
        mx.eval(image)
    finally:
        mx.set_cache_limit(previous)
        mx.clear_cache()
    im=vae.to_uint8(image[0])
    pipe.vae=None
    mx.clear_cache()
    elapsed=time.perf_counter()-start
finally:
    stop.set();thread.join()
float_hash=hashlib.sha256(np.array(image).tobytes()).hexdigest()
exact=None
if a.reference:
    from PIL import Image
    ref=np.array(Image.open(a.reference).convert("RGB"))
    exact=bool(np.array_equal(im,ref))
if a.output:
    from PIL import Image
    Image.fromarray(im).save(a.output)
print(json.dumps(dict(width=im.shape[1],height=im.shape[0],strip_mib=a.strip_mib,cache_mib=a.cache_mib,flat_blocks=True,profile_stages=a.profile_stages,stage_stats=stage_stats,decode_s=elapsed,peak_mlx_bytes=None if a.profile_stages else mx.get_peak_memory(),sampled_physical_peak_bytes=peak,after_decode_footprint=_footprint(),float_sha256=float_hash,pixel_sha256=hashlib.sha256(im.tobytes()).hexdigest(),reference_exact=exact),indent=2))
if exact is False:raise SystemExit(1)
