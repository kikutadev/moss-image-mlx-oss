# Original-BF16 DiT layer streaming

## Design

After text encoder streaming, the 1024/2 original BF16 pipeline peak was 10.80 GiB, dominated by DiT. The new experimental route keeps the input/text/time projection and final head resident, but materializes one transformer layer at a time. All positive/negative/skip-layer-guidance branches use that layer independently with the same unpadded sequence and original attention masks. Evaluate each branch before releasing the layer. This avoids reading the same weights separately for CFG.

MLX safetensors creates lazy per-tensor Load primitives (MLX source 1be94d8475a4c2f5f5320b8fa0586137551dd009, mlx/io/safetensors.cpp and backend/metal/primitives.cpp). Pop each layer's lazy arrays from the dictionary, evaluate only when needed, and bound the allocator's free-buffer cache to 256 MiB during the layer loop. The model's original checkpoint is never converted or overwritten. No quantization, step reduction, approximate attention or altered sampling.

Tradeoff: the 42 layers must be reread every timestep, potentially a substantial time cost even when the OS file cache is warm. Actual physical footprint depends on file cache behavior, MLX allocations, resolution and number of active branches. No estimate is reported as a measurement.

The streamed route is opt-in and supports original BF16 only, without LoRA/turbo/precise mode. The resident path remains unchanged by default. It preserves CFG and SLG arithmetic by executing the same branch sequence and combining outputs with the same FP32 expressions.

## Evidence

- Reduced synthetic model (three layers, BF16, CFG plus SLG, 2 steps): exact equality, CPU test passed. This is not a real-model GPU claim.
- Original SFT 256/2 and 1024/2 GPU tests completed; exact latent and decoded uint8 pixel hashes versus resident BF16 with the same prompt/seed/CFG/schedule.
- 1024/50 full baseline/candidate comparison was deferred before GPU execution to prioritize short qualification tests; no new 50-step result.
- Real initial-activation capture script for native Metal: original prompt encoder and noise seed, original schedule first timestep, arbitrary layer prefix, Q/K/V after normalization and RoPE, attention, block output, and BF16 SiTU tables. Temporary fixture files are not distributed.

## Measured original-SFT full pipeline

M1 Max 32 GiB, MLX 0.32.5, official checkpoint, seed 42, same prompt (31 positive, 10 negative tokens), 2 steps, BF16, CFG 3, fused operators. All rows use streamed text encoder. Each separate process measured with macOS /usr/bin/time -l.

| Size | DiT loading | Peak physical GiB | Load s | Denoise s | Total s | Latent/pixels |
|---|---|---:|---:|---:|---:|---|
| 256² | Resident | 9.82 | 1.68 | 2.06 | 9.24 | reference |
| 256² | Layer streamed | 1.29 | 0.13 | 4.16 | 9.58 | exact |
| 256² | File mapped | 1.29 | 0.11 | 8.67 | 13.96 | exact |
| 1024² | Resident | 10.80 | 2.48 | 27.77 | 37.62 | reference |
| 1024² | Layer streamed | 4.38 | 0.03 | 28.27 | 35.94 | exact |
| 1024² | File mapped | 3.75 | 3.25 | 27.12 | 38.30 | exact |

Earlier unstreamed baseline (1024/2, original text encoder) was 15.30 GiB. Mapped reduces reported physical footprint by about 75.5% relative to that baseline. Physical footprint is not total system memory or the number of GPU-addressable bytes: mapped file pages may be cached in unified memory and reclaimable. The MLX allocator reports mapped buffer lengths as active memory, so its peak for the 1024 mapped run is still 10.35 GiB; do not present this as a 3.75 GiB total unified-memory requirement.

## Direct mapping through MLX

MLX 0.32.5 implements zero-copy CPU DLPack imports on Metal: source at 1be94d8475a4c2f5f5320b8fa0586137551dd009, python/src/convert.cpp and mlx/backend/metal/allocator.cpp. Import each page-aligned original tensor range using NumPy MAP_PRIVATE (mode c), mx.from_dlpack(copy=False), slice to exact tensor offset, reinterpret uint16 as BF16. The original checkpoint remains untouched. Individual tensor mappings avoid signed 32-bit dimension limits for multi-gigabyte shards. Tests on both 16-byte- and 8-byte-aligned original shards and the final head passed weight and GEMM parity. No silent copy fallback. The MLX safetensors writer can emit an odd header length; the mapped path intentionally rejects such unaligned files. The synthetic regression pads the header without changing tensor payloads, and verifies the original unaligned fixture is rejected. Official SFT shards already have aligned BF16 data.

Mapping is opt-in, mutually exclusive with layer streaming and incompatible with LoRA/turbo/quantized or precise mode. It avoids explicit per-step reloads, but cold page faults can dominate initial execution (256 mapped first step 7.46 s, second 1.21 s). These are not controlled cold/warm A/B tests; no general speed superiority claim. For 1024, loading + denoising is comparable with the resident/streamed modes. For 256, streaming is the better measured low-memory short-run choice.

Raw results: full_256_2_{resident,stream_dit,map_dit}.{json,time}, full_1024_2_{resident_repeat,stream_dit,map_dit}.{json,time}, map_probe.{json,time}. The earlier 256 streamed run was in a separate broker allocation from the resident/map runs. No large fixtures or model weights are checked in.

## Reproduce

```sh
python -m pytest -q tests/test_stream_dit.py
/usr/bin/time -l python research/bench_full.py /path/to/MOSS-Image-SFT --size 256 --steps 2 --mode optimized --stream-text
/usr/bin/time -l python research/bench_full.py /path/to/MOSS-Image-SFT --size 256 --steps 2 --mode optimized --stream-text --stream-dit
/usr/bin/time -l python research/bench_full.py /path/to/MOSS-Image-SFT --size 256 --steps 2 --mode optimized --stream-text --map-dit
python research/capture_attention.py /path/to/MOSS-Image-SFT /path/to/temporary-fixture --size 512 --layer 0
```

Compare latent/pixel hashes and peak physical footprint from separate processes. Repeat in reverse order before making a speed claim. Next qualification: actual SFT 256 then 1024, full 50-step parity, resolution sweep, and a resident-versus-streamed performance crossover. Native mapped checkpoint path is a separate experiment in the Metal repository.
