"""Matched original BF16 vs residual-fold FP16 mapped DiT (experiment only).

Run with the official SFT model directory and converted transformer directory.
Text encoder, VAE, prompts, seed and sampling identical. No BF16-only fused
kernels in the dtype-isolated pair. Add the tuned BF16 release baseline.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import statistics

import mlx.core as mx
import numpy as np

from moss_image_mlx.mapped_dit import load_mapped_transformer, mapped_weights
from moss_image_mlx.dit import timestep_embedding, silu_like_torch
from moss_image_mlx.scheduler import sigmas_for, timesteps_for
from moss_image_mlx.pipeline import MOSSImagePipeline, Request, _sample, _footprint
from moss_image_mlx.stream_dit import StreamedDiT


class FP32Reference(StreamedDiT):
    """Original BF16 values expanded exactly to FP32 one layer at a time."""
    def _read_weights(self):
        return {k: v.astype(mx.float32) for k, v in super()._read_weights().items()}


def precompute_fp32_modulation(original, cfg, timesteps, *, batched=False):
    """Use exact source BF16 values in FP32; cast once, fold gates after projection.

    Only four small conditioning linears are evaluated; their FP32 buffers
    are released on return. No second FP32 DiT or new checkpoint.
    """
    keys = ("time_embedding.0", "time_embedding.1", "shared_block_modulation", "video_head_modulation")
    original_weights = mapped_weights(original)
    weights = {k: (original_weights[k+".weight"].astype(mx.float32),
                   original_weights[k+".bias"].astype(mx.float32)) for k in keys}
    del original_weights
    mx.eval(weights)
    def linear(x, key):
        w,b = weights[key]
        return mx.addmm(b,x,w.T)
    d = cfg["dim"]
    # Power-of-two gate scaling must precede the single rounding to FP16.
    factor = mx.array([1,1,1/16,1,1,1/16],dtype=mx.float32).reshape(1,6,1)
    def evaluate(x):
        n = x.shape[0]
        x = linear(silu_like_torch(linear(x,keys[0])),keys[1])
        mod = (linear(x,keys[2]).reshape(n,6,d)*factor).astype(mx.float16)
        head = linear(x,keys[3]).reshape(n,2,d).astype(mx.float16)
        mx.eval(mod,head)
        return mod,head
    ts = [float(t) for t in timesteps]
    if batched:
        mod,head = evaluate(mx.array(np.concatenate([timestep_embedding(t,cfg["freq_dim"]) for t in ts])))
        return {t:(mod[i:i+1],head[i:i+1]) for i,t in enumerate(ts)}
    return {t:evaluate(mx.array(timestep_embedding(t,cfg["freq_dim"]))) for t in ts}


def difference(a, b):
    x, y = a.astype(np.float64), b.astype(np.float64)
    delta = x-y
    return dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt((delta**2).mean())),
                max_abs=float(np.abs(delta).max()))


def pixel_distribution(reference, value):
    delta = np.abs(value.astype(np.int16) - reference.astype(np.int16))
    per_pixel = delta.max(axis=-1)
    y,x = np.unravel_index(np.argmax(per_pixel),per_pixel.shape)
    rmse = float(np.sqrt(np.mean(delta.astype(np.float64)**2)))
    return dict(pixels=int(per_pixel.size),
                exact_pixel_pct=float((per_pixel==0).mean()*100),
                within_1_pct=float((per_pixel<=1).mean()*100),
                within_5_pct=float((per_pixel<=5).mean()*100),
                over_32_pct=float((per_pixel>32).mean()*100),
                max_abs=int(per_pixel.max()),max_location_xy=[int(x),int(y)],
                psnr=float(20*np.log10(255/rmse)) if rmse else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixed", type=Path)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", default="A vintage poster with the title HELLO, a red ceramic vase on a blue table.")
    p.add_argument("--negative-prompt", default=Request("").negative_prompt)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--order", nargs="+", choices=["bf16", "fp16_fixed", "fp16_qk", "fp16_mod32", "bf16_tuned", "fp32_reference"],
                   default=["bf16", "fp16_fixed", "bf16_tuned"])
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--discard-first", type=int, default=2,
                   help="Number of initial sampler steps excluded from diagnostic warm median")
    p.add_argument("--save-images", type=Path,
                   help="Optional internal visual comparison directory")
    a = p.parse_args()
    req = Request(a.prompt, negative_prompt=a.negative_prompt, width=a.width or a.size, height=a.height or a.size, steps=a.steps, seed=a.seed)
    if not 0 <= a.discard_first < a.steps:
        p.error("--discard-first must be smaller than --steps")
    if a.output.exists():
        p.error("Output already exists; choose a new report path")
    pipe = MOSSImagePipeline(a.model, stream_text=True, cache_dir=False)
    pos, neg = pipe.encode([req.prompt, req.negative_prompt], req.max_sequence_length)
    results, latents, trials = {}, {}, []
    for name in a.order:
        half = name in ("fp16_fixed", "fp16_qk", "fp16_mod32")
        path = a.fixed if half else a.model/"transformer"
        dtype = mx.float16 if half else mx.bfloat16
        tuned = name == "bf16_tuned"
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        model = FP32Reference(path) if name == "fp32_reference" else load_mapped_transformer(path, weight_dtype=dtype)
        model.enable_fused_qk(tuned or name == "fp16_qk")
        model.enable_fused_ffn(tuned)
        model.enable_token_attention(tuned)
        load = time.perf_counter()-start
        precompute_s = 0.
        if name == "fp16_mod32":
            tick = time.perf_counter()
            table = precompute_fp32_modulation(a.model/"transformer", model.config,
                                               timesteps_for(sigmas_for(req.steps,req.shift)))
            model.modulation = lambda t: table[float(t)]
            mx.clear_cache()
            precompute_s = time.perf_counter()-tick
        times = []
        footprints = []
        previous = time.perf_counter()
        def step(i, n):
            nonlocal previous
            now = time.perf_counter()
            times.append(now-previous)
            previous = now
            footprint = _footprint()
            if footprint is not None:
                footprints.append(footprint)
        z = _sample(model, req, pos, neg, None, step)
        mx.eval(z)
        arr = np.array(z)
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite {name} latent")
        result = dict(load_s=load, precompute_s=precompute_s, steps_s=times, denoise_s=sum(times),
                      denoise_including_precompute_s=sum(times)+precompute_s,
                      warm_median_s=statistics.median(times[a.discard_first:]),
                      mlx_peak_bytes=mx.get_peak_memory(), physical_after_bytes=_footprint(),
                      sampled_step_physical_peak_bytes=max(footprints,default=None),
                      latent_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
        if name in results and result["latent_sha256"] != results[name]["latent_sha256"]:
            raise RuntimeError(f"Non-reproducible latent: {name}")
        trials.append(dict(variant=name, **result))
        results[name] = result
        latents[name] = z
        # Preserve completed trial evidence even if a later trial fails.
        progress = a.output.with_suffix(".partial.json")
        progress.write_text(json.dumps(dict(width=req.width, height=req.height, steps=req.steps,
                            seed=req.seed, trials=trials), indent=2)+"\n")
        del model
        gc.collect()
        mx.clear_cache()
        print(name, json.dumps(results[name]), flush=True)
    images = {k: pipe.decode(v) for k, v in latents.items()}
    report = dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                  width=req.width, height=req.height, steps=req.steps, seed=req.seed, prompt=req.prompt,
                  negative_prompt=req.negative_prompt, guidance=req.guidance, shift=req.shift,
                  uncond_skip_layers=req.uncond_skip_layers,
                  discard_first=a.discard_first, order=a.order, trials=trials, results=results,
                  warm_median_by_variant={name: statistics.median(
                      t for trial in trials if trial["variant"] == name
                      for t in trial["steps_s"][a.discard_first:]) for name in results},
                  comparisons={}, note="Same seed and settings; warm medians exclude initial steps. Visual quality assessed separately.")
    reference = next((name for name in ("fp32_reference","bf16","fp16_fixed","bf16_tuned") if name in latents), None)
    if reference in latents:
        for name in latents:
            if name != reference:
                report["comparisons"][name] = dict(reference=reference,
                    latent=difference(np.array(latents[reference]), np.array(latents[name])),
                    pixels=difference(images[reference], images[name]),
                    pixel_distribution=pixel_distribution(images[reference],images[name]))
    if "bf16" in images and "bf16_tuned" in images:
        report["tuned_bf16_exact"] = bool(np.array_equal(images["bf16"], images["bf16_tuned"]))
    if a.save_images:
        from PIL import Image
        a.save_images.mkdir(parents=True, exist_ok=False)
        for name, img in images.items():
            Image.fromarray(img).save(a.save_images / (name+".png"))
    a.output.write_text(json.dumps(report, indent=2)+"\n")
    a.output.with_suffix(".partial.json").unlink()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
