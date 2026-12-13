"""MOSS-shaped BF16 operator and reduced-depth sampler probes, no weights required.

Run from repository root: python research/bench_nonquantized.py
The sampler uses the actual MOSS dimensions with one transformer block; it is
not an end-to-end model benchmark. The original and optimized paths share weights.
"""
import argparse
import json
import platform
import statistics
import time

import mlx.core as mx

from moss_image_mlx.dit import MOSSImageTransformer
from moss_image_mlx.pipeline import Request, _sample


def timed(fn, repeats=5):
    mx.eval(fn())
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        mx.eval(fn())
        out.append((time.perf_counter() - start) * 1000)
    return out


def paired(a, b, repeats=5):
    mx.eval(a(), b())
    samples = [[], []]
    peaks = [[], []]
    for i in range(repeats):
        for j in ([0, 1] if i % 2 == 0 else [1, 0]):
            mx.clear_cache()
            mx.reset_peak_memory()
            start = time.perf_counter()
            mx.eval((a, b)[j]())
            samples[j].append((time.perf_counter() - start) * 1000)
            peaks[j].append(mx.get_peak_memory())
    am, bm = map(statistics.median, samples)
    return dict(baseline_ms=am, candidate_ms=bm, speedup=am / bm,
                baseline_samples_ms=samples[0], candidate_samples_ms=samples[1],
                baseline_mlx_peak_bytes=max(peaks[0]), candidate_mlx_peak_bytes=max(peaks[1]))


def qkv(tokens):
    x = mx.random.normal((tokens, 3072)).astype(mx.bfloat16)
    w = [mx.random.normal((3072, 3072)).astype(mx.bfloat16) for _ in range(3)]
    packed = mx.concatenate(w, axis=0)
    mx.eval(x, *w, packed)
    def baseline():
        return [x @ a.T for a in w]
    def candidate():
        return mx.split(x @ packed.T, 3, axis=-1)
    a, b = baseline(), candidate()
    mx.eval(*a, *b)
    exact = all(mx.array_equal(x, y).item() for x, y in zip(a, b))
    max_abs = max(mx.max(mx.abs(x.astype(mx.float32)-y.astype(mx.float32))).item() for x,y in zip(a,b))
    del a, b
    r = paired(baseline, candidate)
    r.update(tokens=tokens, exact=exact, max_abs=max_abs, packed_bytes=packed.nbytes,
             note="Both weight layouts resident for fair operator timing; no production packing adopted.")
    return r


def sampler(size, steps, model_dir=None, fused=False):
    if model_dir:
        from moss_image_mlx.pipeline import MOSSImagePipeline
        pipe = MOSSImagePipeline(model_dir, cache_dir=False)
        pos, neg = pipe.encode(['A poster with the title HELLO', ''], 4096)
        pipe._load_transformer()
        m = pipe.transformer
        mx.eval(m.parameters())
    else:
        m = MOSSImageTransformer(num_layers=1)
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        pos = mx.random.normal((1, 256, 4096)).astype(mx.bfloat16)
        neg = mx.random.normal((1, 32, 4096)).astype(mx.bfloat16)
    latents = mx.random.normal((1, 128, size//16, size//16))
    mx.eval(pos, neg, latents)
    req = Request('A poster with the title HELLO', width=size, height=size, steps=steps,
                  guidance=3.0, uncond_skip_layers=[22] if model_dir else [])
    def run(reuse):
        m.enable_fused_qk(fused and reuse)
        return _sample(m, req, pos, neg, latents, None, reuse_conditioning=reuse)
    a,b = run(False),run(True)
    mx.eval(a,b)
    exact = mx.array_equal(a,b).item()
    max_abs = mx.max(mx.abs(a-b)).item()
    if not exact:
        raise RuntimeError(f'conditioning cache changed latent: max abs {max_abs}')
    r=paired(lambda:run(False),lambda:run(True),repeats=2 if model_dir else 3)
    r.update(size=size, steps=steps, layers=len(m.layers), exact=exact, max_abs=max_abs,
             prompt_tokens=[pos.shape[1],neg.shape[1]], fused_qk=fused, model="official weights" if model_dir else "synthetic weights")
    if model_dir:
        del m
        pipe.free_transformer()
        import numpy as np
        im_a, im_b = pipe.decode(a), pipe.decode(b)
        r["pixels_exact"] = bool(np.array_equal(im_a, im_b))
    return r


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model-dir')
    p.add_argument('--size',type=int,default=512)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--fused-qk', action='store_true')
    args=p.parse_args()
    mx.random.seed(123)
    result=dict(device=mx.device_info()['device_name'], os=platform.mac_ver()[0],
                mlx=mx.__version__)
    if not args.model_dir:
        result['qkv']=[qkv(n) for n in [1280,4352]]
    result['sampler']=sampler(args.size,args.steps,args.model_dir,args.fused_qk)
    print(json.dumps(result,indent=2))
