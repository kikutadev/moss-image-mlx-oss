import argparse,json,time
from pathlib import Path
import mlx.core as mx
from moss_image_mlx.mapped_dit import mapped_weights
p=argparse.ArgumentParser();p.add_argument("model",type=Path);a=p.parse_args()
t=time.perf_counter()
weights=mapped_weights(a.model/"transformer")
mx.eval(weights)
results=[]
for name in ["layers.0.proj.q.weight","layers.20.proj.q.weight","final_linear_video.weight"]:
    for file in (a.model/"transformer").glob("*.safetensors"):
        w=mx.load(str(file))
        if name in w:
            ref=w[name];break
    v=weights[name]
    x=mx.ones((4,v.shape[1]),dtype=mx.bfloat16)
    results.append(dict(name=name,exact=mx.array_equal(v,ref).item(),gemm_exact=mx.array_equal(x@v.T,x@ref.T).item()))
    del ref,w
    mx.clear_cache()
print(json.dumps(dict(results=results,wall_s=time.perf_counter()-t,peak_bytes=mx.get_peak_memory()),indent=2))
