# SFT residual-fold FP16 (2026-12-13)

Experimental only; the original BF16 release is unchanged.

## Method

[KBlueLeaf/MOSS-Image-FP16-fixed](https://huggingface.co/KBlueLeaf/MOSS-Image-FP16-fixed)
folds c=1/16 into the residual writers: video/text input projections, text
refiner output projections and FFN down projections (including biases), and
gate rows 2 and 5 of shared block modulation. Keep stock RMSNorm epsilon
(1e-6), as the published checkpoint does. Other weights only change dtype.
This approximates the original function; it is not bit-exact inference.

Source: OpenMOSS-Team/MOSS-Image-SFT revision
f972bd4b4b9e3852133cc5da954d87bc32cd8fb9. The original checkpoint is untouched.
The streamed CPU converter took 75.4 s, writing 463 tensors including the
unchanged derived rope bands. Among 5,082,308,608 BF16 elements:
101,081,088 were scaled; 5,478 nonzero values became zero (1,651 scaled),
10,875,029 are nonzero FP16 subnormals (3,249,480 scaled), no overflow,
920,920 values differ after undoing the scale. The scaled count, scaled
subnormal and zero counts agree with the published SFT figures (rounded
where the card rounds). This does not establish file hashes or identical
inference to the published checkpoint.

## Reproduce

From an installed repository environment (set MODEL to the local original SFT directory):

```sh
mkdir -p research/checkpoints
python research/convert_fp16_fixed.py "$MODEL/transformer" research/checkpoints/sft-fp16-fixed
MOSS_MLX_TEST_CPU=1 python -m pytest -q tests/test_fp16_fold.py tests/test_core.py tests/test_conditioning.py
python research/probe_fp16_block.py "$MODEL/transformer" research/checkpoints/sft-fp16-fixed --output research/fp16-block-cpu.json
python research/bench_fp16_fixed.py "$MODEL" research/checkpoints/sft-fp16-fixed --size 256 --steps 3 --output research/fp16-smoke-m1max.json
```

## Evidence

26 CPU tests passed, including explicit F16 mapping vs resident exact
on a small synthetic model, source preservation and default BF16 rejection
of F16. Real converted weights were used for a CPU numerical probe of
joint layers.26 (zero-based), 8 synthetic tokens, one 62,000 residual
channel per token, actual time modulation at t=500, exact same input
before scaling. All variants finite; restored residual errors vs original
FP32:

| variant | RMSE | MAE | max absolute error |
|---|---:|---:|---:|
| BF16 | 0.287933 | 0.146954 | 11.670471 |
| fixed FP16 | 0.166981 | 0.019403 | 10.480469 |

RMSE is 42.0% lower and MAE 86.8% lower for this single stress probe.
The input is synthetic, not a real denoising trajectory. This is not
a GPU benchmark or a claim of image quality.

The 256-square, 3-step GPU smoke completed (broker job 752, M1 Max,
MLX 0.32.5, 40.595 s total process time, exclusive GPU). Raw results:
[fp16-smoke-m1max.json](fp16-smoke-m1max.json).

| variant | denoise s | last step s | MLX allocator peak GiB |
|---|---:|---:|---:|
| BF16 | 10.002 | 1.070 | 9.757 |
| fixed FP16 | 11.954 | 0.958 | 9.757 |
| tuned BF16 | 9.834 | 1.000 | 9.653 |

All generated finite latents; BF16 tuned matched BF16 exactly. Fixed FP16
latent RMSE vs BF16 0.059596; RGB MAE 2.233/255. The first steps include
mapping/page faults, compilation and conditioning preparation. One warm
step is insufficient evidence of speedup; no FP32 or visual quality
comparison in this smoke. Allocator peak includes mapped weights; broker
observed physical/solo GPU growth peak 1339 MiB. The benchmark includes a dtype-isolated
BF16/FP16 pair and the tuned BF16 path with the same prompt, seed, CFG,
text encoder and VAE. Single-run smoke only. A subsequent controlled
comparison at 1024 and 1536x1024, 50 steps, multiple prompts/seeds,
including FP32 reference and visual review, is required before adoption.
Do not infer throughput improvement from numerical format alone.

## Conditioning precision across the real 50-step schedule

CPU, actual SFT time embeddings and modulation matrices, 50 Euler
timesteps, shift 5. Compare FP32 evaluation of original BF16 weights
against BF16 and folded FP16, restoring the two residual gates to
original units. No synthetic timestep or image activation assumptions.

| Output | BF16 RMSE vs FP32 | FP16 RMSE vs FP32 |
|---|---:|---:|
| Residual gates | 0.00468315 | 0.00057785 |
| Shift/scale | 0.00167255 | 0.00020500 |
| Head modulation | 0.00199838 | 0.00025028 |

Gate relative L2 0.200073% vs 0.024687%; 307,200 values, no
nonzero-reference gate became zero in either dtype. One of 614,400
shift/scale values became zero in FP16; all tested outputs finite.
Approximately 8x lower conditioning RMSE, not a visual quality claim.
Reproduce with:

```sh
python research/probe_fp16_modulation.py "$MODEL/transformer" research/checkpoints/sft-fp16-fixed --output research/fp16-modulation-cpu.json
```

## Real GPU speed and FP32 reference comparison

M1 Max, MLX 0.32.5, exclusive broker GPU (one GPU child). FP32
reference keeps the common BF16 text encoder and FP32 VAE; this is
a DiT precision comparison, not a fully FP32 pipeline. Streamed FP32
matched resident FP32 exactly on a small synthetic model.

1024², 4 steps, seed 42, same prompt/CFG. ABBA order, plus tuned BF16
baseline. Warm median excludes first two steps per run; each BF16 and
FP16 pair reproduces its latent hash. Raw: fp16-1024-abba-m1max.json.

| Variant | Warm median s/step | Denoise s (trials) |
|---|---:|---:|
| BF16 | 17.4255 | 70.402, 70.804 |
| FP16 fixed | 15.0731 | 60.779, 58.532 |
| Tuned BF16 | 17.2762 | 71.888 |

FP16 warm median 13.50% shorter than standard BF16, 12.75% shorter
than tuned BF16. Four-step schedule is not a full 50-step benchmark.
GPU process wall time 359.340 s. Physical peaks not available from
broker; allocator peaks are not physical footprint.

512², 50 steps, same prompt/seed and original sampler. Raw:
fp16-512-reference-m1max.json. GPU process wall time 683.354 s.

| Variant | Denoise s | Warm s/step | Latent RMSE vs FP32 | Pixel RMSE | Pixel MAE | Pixel max |
|---|---:|---:|---:|---:|---:|---:|
| Tuned BF16 | 194.093 | 3.8322 | 0.069119 | 4.019753 | 1.411137 | 136 |
| FP16 fixed | 178.577 | 3.4997 | 0.003709 | 0.247731 | 0.055567 | 5 |
| FP32 reference | 298.197 | 5.9465 | 0 | 0 | 0 | 0 |

FP16 7.99% shorter denoise time, 93.84% lower pixel RMSE, 96.06%
lower pixel MAE vs tuned BF16. Internal visual review of all three
images: HELLO lettering, red vase, highlights, blue table and paper
texture preserved; no obvious FP16 degradation for this prompt.
Temporary comparison images reviewed and removed; raw numerical
metrics retained. One seed/prompt, not broad aesthetic qualification.

Reproduction:

```sh
python research/bench_fp16_fixed.py "$MODEL" research/checkpoints/sft-fp16-fixed --size 1024 --steps 4 --order bf16 fp16_fixed fp16_fixed bf16 bf16_tuned --output research/fp16-1024-abba-m1max.json
python research/bench_fp16_fixed.py "$MODEL" research/checkpoints/sft-fp16-fixed --size 512 --steps 50 --order bf16_tuned fp16_fixed fp32_reference --output research/fp16-512-reference-m1max.json --save-images research/checkpoints/fp16-512-reference-images
```

Earlier real BF16 1024² layer-20 profiling (stock/compute_1024x1024.json)
measured 157.0 ms full block, 122.6 ms total six projection medians and
34.5 ms token-major attention median. Independent medians are diagnostic,
not an exact wall-time decomposition. FP16 GEMM improvement at actual
shapes, and attention kernel parity, matter more than cold page-in.

## Residual scale audit

Count exact BF16 bit patterns of all 101,081,088 residual-writer
elements (inputs, text refiners, and gates). Compare FP16 conversion
at power-of-two scales, recovering original units. No extra checkpoint
needed. Reproducible audit: fp16-scale-audit.json.

| Scale | Zeroed nonzero weights | Subnormal weights | Cast relative L2 | Nominal original-unit FP16 limit |
|---|---:|---:|---:|---:|
| 1 | 131 | 211323 | 7.80e-9 | 65504 |
| 1/2 | 226 | 421999 | 2.21e-8 | 131008 |
| 1/4 | 421 | 840555 | 6.21e-8 | 262016 |
| 1/8 | 818 | 1667074 | 1.76e-7 | 524032 |
| 1/16 | 1651 | 3249480 | 4.97e-7 | 1048064 |
| 1/32 | 3315 | 6178370 | 1.40e-6 | 2096128 |

All cast overflows zero. At 1/16, even the worst-case hypothetical
flush of every subnormal would give 0.2451% relative L2 across
scaled weights (0.8232% for gates); this is not measured GPU behavior.
The actual cast error is tiny and real output already close to FP32.
Do not switch to 1/4 solely for weight error; it sacrifices residual
headroom and full-trajectory activation bounds remain unqualified.
Retain 1/16 and avoid additional 10 GB checkpoint variants.

```sh
python research/audit_fp16_scale.py "$MODEL/transformer" --output research/fp16-scale-audit.json
```

## Experimental opt-in and next qualification

The normal CLI now allows explicit mapped FP16 weights, with no automatic
BF16 cast or default change. The user must point to a pre-rescaled
checkpoint. BF16-only kernels, precise mode, LoRA, quantization of the
DiT, native/streamed DiT and turbo are incompatible in this path.

```sh
python -m moss_image_mlx.cli "A red vase on a blue table" --model "$MODEL" --transformer research/checkpoints/sft-fp16-fixed --map-dit --stream-text --dit-dtype float16 --width 1024 --height 1024 --steps 50 -o fp16.png
```

Real-weight 1024² 50-step comparison started, result pending. One
additional real-weight operator screen measures BF16/FP16 projections
and checks FP16 Q/K fusion, SiTU LUT and token-major attention (float
or half Q/K) for exact parity before timing. These candidate kernels
are research-only; no production dispatch change. CPU SiTU lookup
arithmetic matched standard FP16 on 984,009 finite input pairs.
GPU compilation, parity and speed are not established by that test.
Full CPU regression suite at that stage: 77 passed, 6 GPU-only tests skipped.

```sh
python research/bench_fp16_fixed.py "$MODEL" research/checkpoints/sft-fp16-fixed --size 1024 --steps 50 --order bf16_tuned fp16_fixed fp32_reference --output research/fp16-1024-reference-m1max.json --save-images research/checkpoints/fp16-1024-reference-images
python research/bench_fp16_operators.py "$MODEL" research/checkpoints/sft-fp16-fixed --size 1024 --output research/fp16-operators-m1max.json
```

## Further numerical improvements

Gate scaling after rather than before FP16 projection was evaluated
on the 50 real timesteps. Gate relative L2 is 0.0246864% vs 0.0246867%
for the existing fold: effectively equal. Do not change checkpoint
layout for this. Computing all conditioning in FP32 from original
BF16 weights, then scaling the two gate groups and rounding once to
FP16, reduces gate relative L2 to 0.0193419%; shift/scale RMSE from
0.000205000 to 0.000162559 and head RMSE from 0.000250276 to 0.000196299.
One previous zeroed shift/scale output is no longer zero.
Raw: fp16-modulation-alternatives-cpu.json.

An experimental sampler variant (fp16_mod32) precomputes these values
from only the original four conditioning linear layers, releasing the
FP32 matrices after evaluation. Fifty steps retain 2,457,600 bytes
(2.344 MiB). On M1 Max CPU, ABBA serial/batched construction medians
0.9764/0.3486 s including loading and cast. Batched differs in 5352 of
1,228,800 FP16 values from serial (max abs 0.00390625, RMSE 1.72e-5).
Use serial for the next quality screen: sub-second setup is not worth
changing the FP32 reference rounding order. GPU timings and actual
quality effects are not yet known. No extra checkpoint needed.
The precompute unit test matches original FP32 modulation cast once.

RMSNorm scaling: for residual x scaled by c, exact real-arithmetic
equivalence requires epsilon' = c^2 * epsilon, i.e. 3.90625e-9 at
c=1/16. This applies to residual stream norms, NOT Q/K norms.
Actual layers 0/26/41 with controlled synthetic inputs: at layer 26,
input nominal RMS 0.001, stock/corrected relative L2 0.861077/0.002055;
RMS 0.01, 0.174597/0.001679; RMS 0.1, 0.004409/0.001661.
At RMS 1 or 10 and 62000 outlier input, errors essentially unchanged
or marginally worse. These are not observed image activations.
Do not adopt epsilon correction before inspecting real residual
ranges and full trajectories. Operator screen now collects original-unit
RMS for all 42 layer inputs and four post-attention states at first
timestep. It is not a full-trajectory activation audit.

```sh
python research/probe_fp16_modulation.py "$MODEL/transformer" research/checkpoints/sft-fp16-fixed --alternatives --output research/fp16-modulation-alternatives-cpu.json
python research/probe_fp16_epsilon.py "$MODEL/transformer" research/checkpoints/sft-fp16-fixed --output research/fp16-epsilon-cpu.json
python research/bench_fp16_modulation_precompute.py "$MODEL/transformer" --output research/fp16-modulation-precompute-cpu.json
```

## Full-size and different-prompt GPU results

M1 Max, MLX 0.32.5; all three broker jobs succeeded. 1024²/50-step,
same vase poster and seed 42 (fp16-1024-reference-m1max.json):

| Variant | Denoise s | Warm median s | Latent RMSE vs FP32 | RGB RMSE | RGB MAE |
|---|---:|---:|---:|---:|---:|
| Tuned BF16 | 747.043 | 15.9848 | 0.233813 | 13.147109 | 7.863703 |
| Fixed FP16 | 596.466 | 11.8582 | 0.043925 | 3.000978 | 0.585782 |
| FP32 | 946.016 | 18.8071 | 0 | 0 | 0 |

FP16 cuts denoise time 20.16%, pixel RMSE 77.17%, and pixel MAE
92.55%. 98.93% of pixels are within 5/255 in every channel vs 51.24%
for BF16. Max channel error still 171 (BF16 220). Visual review:
lettering and vase geometry preserved, FP16 closer to FP32 in table
texture and edges; all variants share the unintended small subtitle
(the word SHUP). No claim of perfect typography.

512x384, 50 steps, seed 137, anime-style woman reading in greenhouse
(fp16-diverse-reference-m1max.json):

| Variant | Denoise incl precompute s | Latent RMSE | RGB RMSE | RGB MAE |
|---|---:|---:|---:|---:|
| Tuned BF16 | 114.668 | 0.207707 | 8.223118 | 4.554165 |
| Fixed FP16 | 104.809 | 0.059519 | 2.709205 | 1.158586 |
| FP16 mod32 | 99.292 | 0.109912 | 4.179761 | 2.024022 |
| FP32 | 181.310 | 0 | 0 | 0 |

Fixed FP16 8.60% shorter denoise, 67.05% lower RGB RMSE than BF16.
FP32 modulation's local accuracy did not translate into trajectory
accuracy; reject mod32 for production (54.28% higher pixel RMSE than
fixed FP16). Its speed advantage is not established by one trial:
warm medians 1.96677 and 1.96510 s are effectively equal.
Visual review of all four confirms differences in hair, hand, and
book details; fixed FP16 closest to FP32. The three full 50-step
comparisons (including prior 512²) favor fixed FP16, but span only two
prompts and two seeds. Pixel distributions in fp16-pixel-distribution.json
use maximum absolute RGB channel difference per pixel.

## Operator screen and decisions

1024² real first-step positive branch, layers 0/20/26/41, 4124
tokens; fp16-operators-m1max.json. Layer 20 BF16 vs FP16:

| Operator | BF16 ms | FP16 ms |
|---|---:|---:|
| Full block | 165.05 | 135.28 |
| Q/K norm + RoPE | 2.868 | 2.846 |
| FFN up/gate | 53.211 | 45.922 |
| FFN down | 26.894 | 23.747 |
| Standard MLX attention | 40.218 | 27.631 |
| SiTU | 2.227 | 1.247 |

Four FP16 candidate kernels were exact on all four measured layers,
but only Q/K fusion is faster than standard MLX FP16. Layer 20:
Q/K 0.512 ms vs 2.846 ms; SiTU LUT 2.959 vs 1.247 ms; token-major
attention float-QK 30.633, half-QK 32.628 vs standard 27.631 ms.
Reject LUT and both custom attention variants on M1 Max. Q/K offers
roughly 2.33 ms/block (diagnostic, not a full-generation speedup).
Reuse existing Q/K source and only change rounding helper for FP16.
Integrated candidate is qualified separately with sampler parity.

Across all 42 block inputs on this one real first-step trajectory,
minimum original-unit token RMS 0.7824 (FP16), none below 0.1.
Max absolute residual 40768 (original units) vs nominal scaled
limit 1048064. This does not bound all other timesteps/prompts.
Do not add epsilon correction without real low-RMS evidence.
Keep stock 1/16 checkpoint, no extra checkpoint variants.
For measured token RMS >= 0.78242975 the relative stock-versus-corrected
normalization coefficient difference is bounded by 0.020821% in real
arithmetic; excludes rounding and unmeasured timesteps.

Integrated Q/K sampler smoke: 256², four steps, ABBA; all four final
latent hashes match and RGB errors are exactly zero. Four GPU unit tests
(BF16/FP16, two resolutions) passed. Warm medians vary (standard
0.806/0.814 s, fused 0.743/0.980 s); no reliable small-image speedup.
Raw fp16-qk-smoke-m1max.json. Full CPU regression suite 78 passed,
8 skipped. Shared Q/K code supports FP16, but no CLI/default enabling
until 1024² whole-sampler timings justify it.

1024² four-step ABBA Q/K comparison completed (fp16-qk-1024-m1max.json):
all four final latent hashes and all RGB pixels identical.

| Variant | Denoise s (two runs) | Pooled warm median s | Max step-end physical GiB |
|---|---:|---:|---:|
| FP16 | 48.442, 55.075 | 13.3025 | 1.660 |
| FP16 Q/K | 47.620, 51.586 | 12.5929 | 1.582 |

Warm median 5.33% shorter; mean denoise time 4.16% shorter.
Step-end physical sampling is not a complete process peak. This is
one prompt and four steps, not a 50-step fused speed claim.
The existing --fused-metal option now enables Q/K alone for explicit
mapped FP16; it still enables the previous BF16 kernels for BF16.
No default change, no extra flag, no FP16 token attention or SiTU LUT.

The converter now validates exact tensor-to-shard index mappings,
header bounds, positive chunk sizes and complete rope constant bytes.
Both existing source and derived checkpoints match their 463-entry
index exactly; no re-conversion needed. CPU suite 79 passed, 8 skipped.
A two-seed standard-vs-fused CLI smoke was submitted to check actual
batch lifecycle and image equality; result pending.

The 1536x1024 50-step three-way reference completed (raw:
fp16-landscape-reference-m1max.json). Historical editorial photograph
prompt and negative prompt, seed 42. BF16 reproduced the historical
latent hash 46b83a013a026cf1fdf0034db9bd4f291b27eb6d7331e36818aeeab25cd5c0a9.

| Variant | Denoise s | Warm median s | Latent RMSE | RGB RMSE | RGB MAE |
|---|---:|---:|---:|---:|---:|
| BF16 tuned | 1138.319 | 22.574 | 0.074175 | 3.497922 | 1.781219 |
| FP16 fixed | 1066.012 | 20.795 | 0.015731 | 0.740110 | 0.149746 |
| FP32 reference | 1659.055 | 32.790 | 0 | 0 | 0 |

FP16 denoise 6.35% shorter, RGB RMSE 78.84% lower, 99.74% of
pixels within 5/255 in every channel vs 96.36% for BF16.
Peak sampled step-end physical footprint 2.22 GiB for FP16 and
1.88 GiB for BF16, not full process peaks. Visual review: composition,
foliage, lighting and cloth texture preserved. No obvious FP16
degradation for this prompt. Four full-step tests now span three
prompts, two seeds and four resolutions. No broad quality guarantee.

Two-seed CLI smoke completed (fp16-cli-multiseed-m1max.json), 256²,
four steps, seeds 42/43. Standard and fused FP16 images matched exactly
for both seeds. The short-run timings vary; no reliable additional
speed claim at this size. 50-step fused FP16 performance remains
unmeasured. The BF16 default stays unchanged. The converter is now
installed as moss-mlx-fp16; the research wrapper remains reproducible.
