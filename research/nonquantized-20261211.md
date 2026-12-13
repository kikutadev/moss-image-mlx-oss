# Non-quantized optimization — M1 Max, 2026-12-11

Official SFT BF16 revision f972bd4b4b9e3852133cc5da954d87bc32cd8fb9; upstream MLX port da75091341702bdd14c07bb2ce72705abc25724e. Apple M1 Max 32 GiB, macOS 27.2, MLX 0.32.5, mlx-lm 0.32.2. Original 50-step CFG 3 sampling and weights remain the target.

## Conditioning reuse (implemented)

Text projection (two blocks) and RoPE are timestep-invariant; time modulation is shared across CFG/SLG branches. Materialize contexts once per request and reuse modulation within each step. Dynamic per-step LoRA and turbo use the original path. Reduced-depth sampler (one DiT block, actual widths, synthetic weights, 512x512, 3 steps, prompt tokens 256/32): 318.51 -> 270.42 ms median (1.178x), exact latents. This exaggerates the relative text-projection cost compared with the 42-block model.

## QKV packing (rejected)

Identical outputs at 1280 and 4352 tokens, but 9.43 -> 10.44 ms and 32.48 -> 33.68 ms. A persistent duplicate would add 54 MiB per block. Replacing the original layout could avoid duplication but does not solve the measured regression.

## Metal fused Q/K RMSNorm + RoPE (experimental)

Initial strided-lane reduction differed from MLX in 25/7,864,320, 121/26,738,688 and 490/102,236,160 outputs; max absolute difference 0.03125. First code and results preserved in commit 82adc16.

Revised contiguous four-channel reduction matches MLX RMSNorm read order (MLX source 1be94d8475a4c2f5f5320b8fa0586137551dd009), with precise reciprocal square root and SIMD shuffle for RoPE halves. All 136,839,168 synthetic outputs match exactly.

| Tokens (image + 256 text) | Baseline wall ms | Fused wall ms | Speedup | MLX allocator peak baseline -> fused |
|---:|---:|---:|---:|---:|
| 1280 | 2.579 | 1.102 | 2.34x | 98 -> 98 MiB |
| 4352 | 6.758 | 2.440 | 2.77x | 283 -> 181 MiB |
| 16640 | 30.357 | 3.670 | 8.27x | 1081 -> 593 MiB |

11 interleaved trials, free-buffer cache cleared between runs. Timings include allocation and synchronization and vary with host load/GPU clocks; memory is MLX allocator peak, not physical footprint. Candidate is experimental opt-in via model.enable_fused_qk(), for BF16 GPU 128-wide heads only; precise/FP32 paths unchanged. Full image parity cannot be inferred from synthetic probes.

## Actual SFT weights — diagnostic generation

256x256, two Euler steps, CFG 3, negative block 22 skipped, original BF16 all 42 blocks, actual text encoder and VAE. Identical supplied initial latent (synthetic seeded MLX noise, not the official seed generator). Baseline sampler median 1840.17 ms vs conditioning reuse + fused Q/K 1729.12 ms (1.064x); two timed repeats per path, raw JSON in bench_real_sft_256_m1max.json. MLX peak 10466763380 -> 10397108548 bytes (66.4 MiB less). Every latent element and every decoded uint8 pixel matched exactly. Full 30-test suite passed. This is not a quality evaluation or 50-step end-to-end benchmark; text encoder and VAE times are excluded from the sampler measurement.

## SiTU and RMSNorm/adaLN fusion

P-Image's BF16 SiLU table and Anima's GELU table motivated two separable 65536-entry BF16 tables generated from MLX's actual SiTU operations (not an approximation). The custom kernel reads the packed up/gate projection directly and multiplies the table entries with the original BF16 rounding. Norm/adaLN fuses BF16 input conversion, FP32 RMS reduction in the reference order, and successive BF16 scale/shift operations.

Synthetic shapes with 256 text tokens; nine interleaved trials, warm allocator; every output element equal:

| Tokens | SiTU standard -> lookup | RMSNorm/adaLN standard -> fused | Norm peak allocator reduction |
|---:|---:|---:|---:|
| 1280 | 1.166 -> 0.591 ms | 0.551 -> 0.352 ms | 15 MiB |
| 4352 | 3.060 -> 0.919 ms | 0.910 -> 0.408 ms | 51 MiB |
| 16640 | 10.234 -> 2.875 ms | 3.112 -> 0.974 ms | 195 MiB |

All finite BF16 codes tested against a permuted finite BF16 domain. Native BF16 TensorOps/SIMDgroup experiments in the separate Metal engine preserve reference values but have not beaten MLX on the real-weight FFN probe; no native GEMM replacement adopted. The P-Image/Anima concepts are used here, not their FP16 approximate conversion.

## Original BF16 layer-streamed text encoder

Read only the embedding rows used by the prompt, load one original Qwen3.5 decoder layer for all prompts, evaluate them individually without padding or changing masks, then release weights. The original checkpoint is read directly; no weight duplication or conversion. Keep reference Qwen precision adaptations. This is especially suitable for a diffusion encoder because it prefills each prompt only once and does not autoregressively revisit the weights.

Separate processes, prompts 31/10/284 tokens, original SFT weights, no prompt cache. All three BF16 output hashes match across both execution orders. Initial resident/stream timing 19.13/5.20s; reverse stream/resident 4.98/5.16s. The first resident run had a much slower encoder, potentially cache/host effects; do not claim a stable 3.7x speedup. The memory result reproduces:

| Encoder | Peak MLX allocator | Peak physical footprint, two runs |
|---|---:|---:|
| Resident | 15.20 GiB | 15.71 / 15.73 GiB |
| Streamed | 0.583 GiB | 1.50 / 1.50 GiB |

Physical footprint from macOS /usr/bin/time -l. Raw text_*.json and .time files contain hashes, stage times and measurements. Streaming is opt-in, original BF16 only; the quantized/exported paths remain available without streaming.

## Actual original-seed pipeline tests

All use original SFT, seed 42 with the original noise generator, CFG 3, original skip layer 22 and a bookstore poster prompt. Separate processes, uncached prompt embeddings. Baseline disables conditioning reuse and custom kernels; optimized uses conditioning reuse plus Q/K, SiTU and norm/adaLN fusion. The 1024 stream run additionally enables streaming. Every final latent and decoded pixel hash is identical within each resolution/step setting.

| Size / steps | Mode | Denoise | Total | Peak physical footprint |
|---|---|---:|---:|---:|
| 1024 / 2 | baseline | 31.744 s | 47.348 s | 15.30 GiB |
| 1024 / 2 | fused | 28.404 s | 43.733 s | 15.30 GiB |
| 1024 / 2 | fused + streamed text | 26.553 s | 35.555 s | 10.80 GiB |
| 256 / 50 | baseline | 52.360 s | 65.262 s | 15.31 GiB |
| 256 / 50 | fused | 46.302 s | 58.531 s | 15.30 GiB |

Single separate-process runs per setting, not a statistical end-to-end speed estimate; 1024/2 is a parity diagnostic, not a quality benchmark. 256/50 verifies the full 50-step trajectory at small resolution. No claim for 1024/2048 50-step quality yet. Streaming cuts measured full-pipeline peak by 4.50 GiB (29.4%) on the 1024 diagnostic; after this, DiT weights/activations dominate, not text encoder. Further reduce DiT activation lifetimes and improve dense GEMM/SDPA with the native Metal project.

## Reproduce

```sh
pip install -e '.[test]'
python -m pytest -q
python research/bench_nonquantized.py --size 512 --steps 3
python research/bench_qk_rope.py
python research/bench_nonquantized.py --model-dir /path/to/MOSS-Image-SFT --size 256 --steps 2 --fused-qk
python research/bench_ffn.py
/usr/bin/time -l python research/bench_text_stream.py /path/to/MOSS-Image-SFT stream --long
/usr/bin/time -l python research/bench_full.py /path/to/MOSS-Image-SFT --size 1024 --steps 2 --mode optimized --stream-text
```

Raw JSON beside scripts. Full-model timing, physical footprint and actual text/layout quality at 1024/2048 and 50 steps are release gates. Next: BF16 GEMM (FFN), activation lifetime, SDPA and native Metal integration.
