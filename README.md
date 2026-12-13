<div align="center">

<img src="docs/assets/mark.svg" width="84" alt="MOSS-Image MLX">

# MOSS-Image MLX

**Memory-efficient image generation on Apple Silicon.**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX-197c58)](https://github.com/ml-explore/mlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-53665d)](https://www.python.org/)
[![Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-53665d)](LICENSE)

[Quickstart](#quickstart) · [FP16 weights](#experimental-fp16) · [Benchmarks](#benchmarks) · [Python API](#python-api)

</div>

Run MOSS-Image locally with **original BF16 weights and pixel-identical output in matched tests**, or use rescaled FP16 for faster denoising and closer numerical agreement with an FP32 DiT reference.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
    <img src="docs/assets/benchmarks-light.svg" width="680" alt="1024-square, 50 steps, M1 Max. Separate matched tests: BF16 peak sampled process footprint 15.24 to 2.56 GiB; FP16 denoising 747.04 to 596.47 seconds.">
  </picture>
</p>

*Sampled process footprint excludes some file-backed weight pages; it is not a minimum RAM requirement.* [Measurement details](#benchmarks)

---

## Quickstart

Apple Silicon Mac · Python 3.11+ · MLX 0.32.5+.

From the repository checkout:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .

moss-mlx "A ceramic vase in soft window light" \
  --low-memory-bf16 --width 1024 --height 1024 --steps 50 --seed 42 -o vase.png
```

The first run downloads the [official SFT model](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) (~27.2 GB). For existing weights, add `--model /path/to/MOSS-Image-SFT`. The CLI writes an image and a JSON parameter sidecar.

The low-memory preset requires original BF16 weights (no LoRA, quantization, Turbo or FP32 DiT). Tested on M1 Max (32 GiB), Python 3.12 and MLX 0.32.5.

## Experimental FP16

**[Download the rescaled FP16 transformer on Hugging Face](https://huggingface.co/kikuta/MOSS-Image-SFT-MLX-FP16)** — 10.17 GB DiT, with an installable MLX runtime and instructions to reuse the original text encoder, tokenizer and VAE. Total weights are approximately 27 GB.

Already have the original SFT checkpoint? Convert the DiT locally:

```sh
moss-mlx-fp16 /path/to/MOSS-Image-SFT/transformer ./sft-fp16-fixed

moss-mlx "A ceramic vase in soft window light" \
  --model /path/to/MOSS-Image-SFT --transformer ./sft-fp16-fixed \
  --dit-dtype float16 --map-dit --stream-text --fused-metal \
  --width 1024 --height 1024 --steps 50 --seed 42 -o vase-fp16.png
```

Allow about 12 GB of free disk space for local conversion; the destination must not exist. Conversion preserves the original checkpoint and reproduces [KBlueLeaf's 1/16 residual-fold method](https://huggingface.co/KBlueLeaf/MOSS-Image-FP16-fixed), rather than simply casting the weights.

FP16 uses standard MLX attention and optional fused Q/K normalization and RoPE. It requires pre-rescaled weights and supports neither LoRA, Turbo, DiT quantization nor precise mode.

## Benchmarks

All comparisons use M1 Max (32 GiB), SFT, 50 Euler steps, CFG 3 and shift 5. Each row is a matched run per engine or precision. BF16 wall-time comparisons are uninterrupted, exclusive-GPU runs.

### BF16 · identical output

| Resolution | Original MLX wall time | This fork | Original peak | This fork peak |
|:--|--:|--:|--:|--:|
| 1024 × 1024 | 699.35 s | **665.51 s** | 15.24 GiB | **2.56 GiB** |
| 1536 × 1024 | 1150.93 s | **1065.10 s** | 15.24 GiB | **2.96 GiB** |

Final latents and every RGB pixel matched the [original MLX port](https://github.com/felix-ab/moss-image-mlx) at both sizes. Peak is process physical footprint sampled every 100 ms (OS lifetime peaks: 2.81 / 3.58 GiB for this fork). [Methodology and raw data](research/stock-workload.md).

### FP16 · denoising only

| Resolution | Tuned BF16 | Rescaled FP16 | RGB RMSE vs FP32 (BF16 → FP16) |
|:--|--:|--:|--:|
| 512 × 384 | 114.67 s | **104.81 s** | 8.223 → **2.709** |
| 512 × 512 | 194.09 s | **178.58 s** | 4.020 → **0.248** |
| 1024 × 1024 | 747.04 s | **596.47 s** | 13.147 → **3.001** |
| 1536 × 1024 | 1138.32 s | **1066.01 s** | 3.498 → **0.740** |

Separate tests from the BF16 wall-time comparison. Three prompts across four rows; the FP32 DiT reference uses the same BF16 text encoder and FP32 VAE. RGB RMSE (0–255) measures numerical proximity, not aesthetic quality. The table uses unfused FP16. Optional Q/K fusion matched the unfused output and reduced the pooled warm step median by 5.33% in a separate 1024² four-step comparison. [FP16 results and reproduction](research/fp16-fixed.md).

## How it works

- **File-backed DiT:** zero-copy DLPack views of original or rescaled safetensors.
- **Streamed text encoder:** Qwen3.5 blocks load as needed.
- **Fused kernels:** Q/K normalization and RoPE for BF16/FP16; additional FFN and adaptive normalization fusion for BF16.
- **FP32 VAE:** global normalization, halo-aware row strips and a bounded free-buffer cache.

## Python API

```python
import mlx.core as mx
from moss_image_mlx import MOSSImagePipeline, Request, save
from moss_image_mlx.cli import resolve_model

pipe = MOSSImagePipeline(
    resolve_model("OpenMOSS-Team/MOSS-Image-SFT"),
    stream_text=True, map_dit=True, fused_metal=True,
    token_attention=not mx.metal.is_nax_available(),
)
request = Request(prompt="A ceramic vase in soft window light", seed=42)
save(pipe(request), request, "vase.png")
```

Use `--seeds 1,2,3` or `--batch jobs.jsonl` for multiple images. Low-memory mode releases components between stages and images. Prompt embeddings are cached by default; `--no-cache` disables this. See `moss-mlx --help` for other options.

## Development

```sh
python -m pip install ".[test]"
MOSS_MLX_TEST_CPU=1 python -m pytest -q
```

Run GPU kernel tests on Apple Silicon without the CPU-only setting. [Benchmark methodology](research/stock-workload.md) · [FP16 research](research/fp16-fixed.md) · [Other optimization experiments](research/mlx-speed.md).

## License and credits

[Apache-2.0](LICENSE). Based on [Felix Brener's original MLX port](https://github.com/felix-ab/moss-image-mlx) of [OpenMOSS MOSS-Image](https://github.com/OpenMOSS/MOSS-Image). FP16 folding method by [KBlueLeaf](https://huggingface.co/KBlueLeaf/MOSS-Image-FP16-fixed). [NOTICE](NOTICE) · [Third-party licenses](third_party/). Independent project, not affiliated with OpenMOSS.
