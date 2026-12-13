"""Actual SFT block 26 with controlled synthetic input; CPU numerical probe.

Not a GPU speed benchmark, not a generation trajectory, not a quality claim.
Compare the original FP32 computation with BF16 and the published FP16 fold.
"""
import argparse
import json
from pathlib import Path
import mlx.core as mx
import numpy as np
from moss_image_mlx.dit import Block, rope_table, timestep_embedding, silu_like_torch
from moss_image_mlx.mapped_dit import mapped_weights


def modulate(w, dtype, timestep, cfg):
    def linear(x, key):
        return mx.addmm(w[key+".bias"].astype(dtype), x, w[key+".weight"].astype(dtype).T)
    t = mx.array(timestep_embedding(timestep, cfg["freq_dim"])).astype(dtype)
    t = linear(silu_like_torch(linear(t, "time_embedding.0")), "time_embedding.1")
    return linear(t, "shared_block_modulation").reshape(1,6,cfg["dim"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("fixed", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    mx.set_default_device(mx.cpu)
    cfg = json.loads((a.original/"config.json").read_text())
    src = mapped_weights(a.original)
    fixed = mapped_weights(a.fixed, weight_dtype=mx.float16)
    rng = np.random.default_rng(42)
    # Eight tokens, controlled stress in one channel. Not a captured model state.
    x = rng.normal(0, 20, (1,8,cfg["dim"])).astype(np.float32)
    x[0,:,0] = 62000.
    report = {}
    outputs = {}
    for name, weights, dtype, scale in [
        ("fp32_reference",src,mx.float32,1.),
        ("bf16",src,mx.bfloat16,1.),
        ("fp16_fixed",fixed,mx.float16,1/16),
    ]:
        layer = Block(cfg["dim"], cfg["ffn_dim"], cfg["num_heads"])
        prefix = "layers.26."
        layer.load_weights([(k.removeprefix(prefix),v.astype(dtype))
                            for k,v in weights.items() if k.startswith(prefix)], strict=True)
        mod = modulate(weights, dtype, 500., cfg)
        rope = rope_table(2,2,4,cfg["dim"]//cfg["num_heads"],cfg["rope_base"],dtype)
        y = layer(mx.array(x*scale).astype(dtype), rope, mod).astype(mx.float32) / scale
        arr = np.array(y)
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Nonfinite {name}")
        outputs[name] = arr
        d = arr.astype(np.float64)-outputs["fp32_reference"].astype(np.float64)
        report[name] = dict(finite=True, restored_max_abs=float(np.abs(arr).max()),
                            rmse_vs_fp32=float(np.sqrt(np.mean(d**2))),
                            mae_vs_fp32=float(np.abs(d).mean()),
                            max_error_vs_fp32=float(np.abs(d).max()))
        del layer, y, mod, rope
        mx.clear_cache()
    result = dict(block_index=26, tokens=8, input_max_abs=62000, timestep=500,
                  device="CPU", input="synthetic residual, not a generation trajectory", results=report)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
