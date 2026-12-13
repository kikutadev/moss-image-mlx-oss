# MLX inference speed research

## Goal

Reduce real original-BF16 50-step generation time materially, not merely individual kernel latency. Exact inference remains the recommended product path. Any forecast or cache that changes the numerical trajectory is a separate experimental mode; no automatic switch. No quantization or trained replacement weights in these experiments.

### Why reduce evaluations?

On M1 Max, exact mapped MLX requires 656.331 s for 1024² denoising and 1053.986 s at 1536×1024, with end-to-end 665.507 and 1065.103 s respectively. Almost all time is denoising. Standard CFG evaluates the transformer twice per Euler step (100 network evaluations, one skipped block in negative branch). Removing whole evaluations has much higher potential than additional microkernel tuning.

Relevant prior work: [Diffusers caching methods](https://huggingface.co/docs/diffusers/main/optimization/cache), [TaylorSeer](https://arxiv.org/abs/2503.06923) (feature prediction), [Text Lives in the Guidance](https://arxiv.org/abs/2611.25382) (text fidelity can degrade under caching even with plausible images). The experiment here is a simple guided-velocity extrapolation, not an implementation or reproduction of those methods. Text fidelity and visual quality must be evaluated separately.

## Exact CFG projection batching

`bench_cfg_batch.py` concatenates positive and negative token rows for Q/K/V, output and FFN GEMMs; attention and RoPE remain separate, no padding or cross-branch attention. Original model, real 1024² input, 4163/4117 tokens, first four layers and head; M1 Max, MLX 0.32.5, exclusive GPU, four warm repetitions per variant in alternating order. All hidden/velocity outputs exactly equal.

| | Separate | Paired |
|---|---:|---:|
| Median wall s | 1.244101 | 1.235797 |
| MLX allocator peak bytes | 10925833924 | 11095752388 |

0.67% faster, +162.0 MiB peak. Not a material speed win; no production change. Raw [JSON](stock/cfg_batch4_1024.json).

## Guided velocity forecasting: initial screen

`bench_forecast.py` keeps the exact 50-step sigma grid, evaluates full CFG at the first and last 8 steps, and forecasts guided velocity from the two most recent actual predictions between anchors. Extrapolation is linear in sigma and capped at 1.5 times the previous anchor interval; otherwise evaluate full CFG. The history is local to each request. No model training or quantization.

Real SFT BF16, 256², seed42, bookstore poster prompt, empty negative, 50 steps, CFG3 shift5, resident original-weight DiT and streamed text encoder, fused MLX kernels and token attention. One exclusive GPU lease; same model/settings for each variant. Timings below exclude common text encode; denoise time sums per-step evaluations (excludes context setup). Reference stride1 latent and RGB hashes equal prior full 256² baseline exactly. Smaller than the intended product size: diagnostic only.

| Anchor interval | Network evaluations | Denoise s | Speedup | RGB MAE (0–255) | PSNR dB | Latent relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 (exact) | 100 | 43.528 | 1.00x | 0 | infinite | 0 |
| 2 | 66 | 29.584 | 1.47x | 5.634 | 25.723 | 0.17755 |
| 3 | 54 | 23.467 | 1.85x | 5.061 | 27.851 | 0.15634 |

All images inspected: HELLO WORLD text and overall bookstore composition preserved in this one small example; differences in details visible. Stride3 is not proven better than stride2 generally. No OCR corpus, no high-resolution quality or peak physical footprint claim for this screen. Model allocator peak remains about 10.26 GB in resident mode. Raw [records](stock/forecast-256/). Diagnostic images remain local and are not Stock or GitHub artwork.

## Actual 1024² forecast

Original BF16 mapped DiT, streamed text, fused kernels, token-major attention, flat FP32 VAE/cache256. Same prompt, negative and seed42 as the earlier exclusive 1024² vase reference; reference decoded RGB SHA verified. One isolated run, no interruption. Stride3 (first/last 8 full steps) executes 54 network evaluations. Compared with prior exclusive exact run, denoise 347.910 vs 656.331 s; pipeline encode + load/denoise/decode 355.900 vs 664.461 s (1.87x); sampled physical peak 2.340 vs 2.563 GiB, OS parent lifetime 3.019 vs 2.810 GiB. The OS peak is higher despite lower sampled footprint. MLX allocator peak 10879706824 bytes includes mapped weights. RGB MAE 2.548, PSNR31.720 dB. Image inspected against reference: vase silhouette, leaves, light, composition and texture preserved, visible changes in cloth folds and small details. No general quality or exactness claim. New finished image registered locally as original after pixel deduplication, AI score74; not committed to Git. Raw [JSON](stock/forecast-1024/stride3.json) and [OS timing](stock/forecast-1024.time). This is a cross-session comparison; no paired replication yet.

## Equal compute budget, 256²

Same 50-step reference poster and original weights, resident BF16, fresh text encode per candidate; each candidate on same exclusive lease. New comparison separates saving network calls from the usefulness of the forecasting algorithm itself. Variable-step AB2 integrates a linear velocity extrapolation over the next actual sigma interval, with Euler startup. No additional evaluations. Stride4 with first/last4 full steps still uses the 1.5 extrapolation ratio cap, so off-grid refreshes increase evaluations.

| Method | Actual evaluations | Denoise s | RGB MAE | PSNR dB |
|---|---:|---:|---:|---:|
| Forecast stride3 (previous screen) | 54 | 23.467 | 5.061 | 27.851 |
| 27-step Euler | 54 | 24.462 | 5.059 | 29.889 |
| 27-step AB2 | 54 | 24.193 | 8.003 | 23.737 |
| Stride4, warm4/finish4 | 58 | 26.057 | 8.086 | 25.038 |

All three new images inspected; HELLO WORLD readable, minor composition/texture variations. Euler is closer to the exact reference on this case, not proof of universally higher perceptual quality. AB2 and aggressive forecast rejected as current candidates: no speed advantage at comparable network budgets and worse RGB agreement. Simpler Euler must be compared at 1024² before promoting any new sampler. Raw `stock/budget-256-*/stride*.json`. No diagnostic images committed.

GuideCache research ([arXiv:2611.25382](https://arxiv.org/abs/2611.25382)) reports that caching the conditional-unconditional guidance difference can disproportionately damage text. This is relevant to MOSS, not evidence that its results transfer. The official [MOSS guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) recommends Euler and at least 50 steps; reduced steps are explicitly a quality-changing experiment.

## 1024² reduced-step results and quality-first decision

Same exact vase reference as stride3, both reduced-step candidates on exclusive GPU lease, original mapped BF16 and unmodified Euler at the chosen step count. Pipeline time is encode + total_s (not process wall). 27 steps: 54 evaluations, 356.020 s, sampled peak 2.585 GiB, OS lifetime 3.027 GiB, PSNR22.979 dB. 18 steps: 36 evaluations, 241.657 s, sampled peak2.444 GiB, OS lifetime3.014 GiB, PSNR18.285 dB. Full images visually inspected: 27 retains subject but changes detail and silhouette; 18 changes composition and adds unrequested dish. Both rejected as optimizations of the standard 50-step path. Raw stock/budget-1024-{27,18}-euler. User prioritizes quality and permits more memory, so stop approximate sampler work. All further candidates preserve original BF16 weights, 50 Euler steps and CFG, with exact hidden, velocity, latent and RGB as conservative adoption gates. The existing low-memory option remains available. This gate is stronger than perceptual quality alone; do not equate PSNR with aesthetic quality.

## Exact execution and layout screen

`bench_exact_layout.py` loads the actual original BF16 checkpoint, both first-step CFG inputs (4163/4117 tokens), runs first four blocks and final head. Fresh process per variant, exclusive GPU lease, three timed warm repeats, exact uint16 hashes for both hidden states and velocities, reference hashes equal across all six processes. Physical footprint sampled throughout process every 100ms; MLX allocator peak reset before timed repeats. No model output changed.

| Variant | Median s | Sampled process GiB |
|---|---:|---:|
| Mapped 4 ops/16 MB | 1.238119 | 1.303 |
| Resident 4/16 | 1.237440 | 10.677 |
| Resident packed QKV 4/16 | 1.250249 | 11.052 |
| Resident NN layout 4/16 | 1.231334 | 10.779 |
| Mapped repeated 4/16 | 1.237826 | 1.278 |
| Resident default buffer limits | 1.229951 | 10.748 |

All exact. Packed QKV concatenates BF16 weight rows and splits output, NN uses contiguous transposed weights so matmul consumes NN rather than NT; packing times 0.0136/0.0243 s for four blocks. Resident default ~0.64% faster than repeated mapped, not a substantial change. Larger memory alone does not solve the bottleneck; do not adopt any new layout. Partial-chain test only, no full generation ranking or driver stability claim. Raw stock/exact-layout JSON/time. Run with `python research/bench_exact_layout.py /path/to/MOSS-Image-SFT --resident --layout packed` (or nn/control), set MLX_MAX_OPS_PER_BUFFER=4 and MLX_MAX_MB_PER_BUFFER=16 for the 4/16 comparisons. Baseline mapped omits --resident.

### Compute work estimate

At 1024², d=3072, FFN width=8192, 42 positive blocks with 4163 tokens and 41 negative blocks with 4117 tokens. Dense projections require 2*(4*d²+3*d*8192)*(42*4163+41*4117)=77.83 TFLOPs/CFG step; QK and PV multiply-adds add 4*d*(42*4163²+41*4117²)=17.48 TFLOPs. Total ~95.32 TFLOPs/step, ignoring normalization, softmax and small projections. FMA counted as two operations. At prior 12.877s median, ~7.40 effective TFLOP/s; a 2x reduction needs ~14.8 effective TFLOP/s at unchanged dense work. This is a workload estimate, not measured hardware peak or proof of a hard speed limit. Next compare actual GPU sustained matmul/attention throughput with the model and investigate compute-side changes. Historical lossless FP16 tile scaling failed a round-trip check at realistic token counts (companion Metal FFN.md), so no approximate BF16-to-FP16 conversion. Do not claim a 2x gain before full exact 50-step generation.

## Real layer compute profile (quality-first)

`bench_exact_compute.py` captures actual first-step positive activations at layers 0, 20, and 41, with the same BF16 mapped model and real vase prompt. Each operator is synchronized and measured for five warm repetitions; attention variants alternate order. Exclusive GPU lease, MLX 0.32.5, command-buffer limits 4/16. Individual times include output materialization but are not an additive end-to-end GPU trace. Input preparation outside each timed projection is excluded. Attention layout conversion is included.

Layer 20 (milliseconds):

| Resolution | Q/K/V | Attention | O | FFN up | FFN down | Full block |
|---|---:|---:|---:|---:|---:|---:|
| 1024² | 30.97 | 34.51 | 10.31 | 54.03 | 27.31 | 157.00 |
| 1536×1024 | 45.49 | 74.30 | 15.21 | 80.23 | 40.25 | 255.87 |

Across all six fixtures, projection throughput is 7.60–7.92 TFLOP/s (FMA=2, measured shape and median wall), FFN up/down total ~46.7–51.8% of independently measured block time. This is evidence of a sustained compute bottleneck on this device, not a hardware peak measurement.

Attention at layer 20 (milliseconds):

| Variant | 1024² | 1536×1024 |
|---|---:|---:|
| Current token-major | 34.511 | 74.304 |
| MLX standard SDPA | 42.134 | 87.482 |
| FP32 K/V token-major | 34.59 | 74.27 |
| BF16 K/V head-major | 34.69 | 74.47 |
| FP32 K/V head-major | 34.66 | 73.93 |

All six fixtures and all variants exactly match the current attention output. The existing token-major implementation already reduces attention time by ~15–18% relative to standard SDPA here. Lossless pre-expansion and head-major placement improve at most about 1% against the current kernel, including conversion; reject. No new production code. Source and raw records: `research/bench_exact_compute.py`, `research/stock/compute_{1024x1024,1536x1024}.{json,time}`.

## Projection compute tradeoff

`bench_projection_compute.py` uses the actual 1024² layer-20 positive branch activations and original BF16 weights. Five alternating warm repetitions, exclusive lease. GPU FP32 pre-expands weights (conversion outside timed interval), expands activation inside, accumulates in FP32 and casts result to BF16. CPU/GPU split uses MLX CPU and GPU streams, async eval and concatenation, including synchronization and output materialization. No precision reduction.

| Projection | GPU BF16 ms | GPU FP32 ms | Best CPU/GPU split ms | CPU rows | Split relative L2 |
|---|---:|---:|---:|---:|---:|
| Q | 10.250 | 10.994 | 9.544 | 512 | 0.0006804 |
| FFN up/gate | 54.008 | 58.391 | 48.601 | 512 | 0.0007165 |
| FFN down | 27.208 | 64.574 | 26.170 | 256 | 0.0002248 |

All FP32-expanded projections match BF16 exactly but are slower even with weights pre-expanded. All CPU/GPU variants change the numerical result, likely due to different accumulation order (not reduced weight precision). Relative errors alone do not establish perceptual quality loss; no finished images were generated by these variants. The best FFN up time drops 10.0%, but that operator takes only about one third of a block; overall speed benefit is unproven and likely only a few percent. 512 CPU rows actually makes down projection slower (46.585ms). No adoption under the conservative exactness gate. Process OS peak 2.553 GiB for this screening run; not a full-model resident FP32 memory claim. Raw `stock/projection_compute_1024.{json,time}`. Avoid adding user-facing switches for rejected methods.

## Exact activation sparsity and temporal reuse

Research on diffusion activation concentration ([arXiv:2606.00567](https://arxiv.org/abs/2606.00567)) motivates checking tile coverage rather than individual near-zero values. MOSS uses SiTU rather than GELU or squared ReLU. `bench_exact_sparsity.py` examines actual original BF16 activations without thresholds or pruning. The first two square steps are generated from seed42, the adjacent portrait steps20/21 continue from the saved original-upstream 20-step checkpoint (same request and original checkpoint). Both CFG branches, layers0/20/41; all network evaluations performed on the original 50-step grid. Compare raw BF16 uint16 equality between consecutive steps. Tail rows are included in element counts but excluded from 64×16 tile counts.

| Quantity | Square steps0/1 | Portrait steps20/21 |
|---|---:|---:|
| QKV input zero elements | 0.02802% | 0.02531% |
| FFN input zero elements | 0.08519% | 0.07313% |
| SiTU output zero elements | 0.00000098% | 0.00000078% |
| QKV input unchanged elements | 4.016% | 7.199% |
| FFN input unchanged elements | 1.040% | 5.405% |
| SiTU output unchanged elements | 0.425% | 1.814% |

Zero complete zero or unchanged 64×16 tiles in every activation sample. Zero fully zero/unchanged columns. The sampled Q, FFN up/gate and FFN down matrices at layers0/20/41 contain no exactly zero elements (0 of 254,803,968 tested weight values; shape count 3 × (3072² + 16384×3072 + 3072×8192)). No tile-level opportunity observed for these fixtures; do not implement sparse kernels or approximate caching on this evidence. Unchanged values alone would not establish exact partial-product reuse because accumulation order must also be preserved. Not a proof of all prompts/layers/timesteps. Raw `stock/sparsity_{square,portrait}.{json,time}`; no images generated. Run `python research/bench_exact_sparsity.py /path/to/MOSS-Image-SFT` and optionally supply the original 20-step portrait checkpoint using --checkpoint.

## Device-aware MLX attention dispatch

Apple [describes the per-core Neural Accelerators on M5](https://developer.apple.com/jp/videos/play/tech-talks/111432/). Pinned MLX device.cpp gates NAX at macOS26.2+ and architecture generation (17+ for Mac GPUs); Python exposes mx.metal.is_nax_available(). The CLI --low-memory-bf16 previously unconditionally opted into our M1-tuned custom attention, overriding standard MLX SDPA even on NAX-capable devices. Now choose native MLX SDPA when MLX reports NAX support; --token-attention explicitly requests the custom path. The Python README example matches the preset. M1 Max reports False, preserving the measured path. CPU/GPU regression covers mocked capability and explicit override (47 CPU pass, 6 GPU-only skipped; 53 GPU pass). Newer hardware is untested; no speed or output-parity claim there. This is a platform dispatch correction, not a measured M1 speedup.

## Guarded feature prediction: quality-first research reopened

The user approved exploring perceptual-quality-preserving acceleration without requiring pixel identity for every research candidate. Exact original BF16 inference remains the normal path. The goal is to beat ordinary 50-step inference and reduced-step Euler at the same compute budget without visible degradation or text failures; PSNR measures agreement, not aesthetics.

Related work: [SpeCa](https://arxiv.org/abs/2509.11628) forecasts features and verifies deep activations; [TAP](https://arxiv.org/abs/2603.03792) uses a first-layer proxy to select predictors per token; [First Block Cache](https://huggingface.co/docs/diffusers/main/api/cache) uses first-block residual changes. Our experiment is independent, not a reproduction of their reported speedups. SpeCa reports some quality loss on FLUX; neither paper validates MOSS text fidelity.

`bench_adaptive.py` retains all 50 Euler updates and original BF16 weights, both CFG branches, and the normal skipped negative block22. Always compute block0 and final3 blocks; predict the residual of the intervening stack from its two most recent actual anchors in FP32, in sigma coordinates. Compare the actual tail residual from the draft input with its forecast, using the larger relative RMS across image and text token regions. Accept both branches only if both pass. Rejected draft recomputes both full middle and tail segments; prefix reused. First/last6 full, cache age at most2, extrapolation ratio at most2. No certified error bound. Teacher mode uses actual full-model velocity at every step, audits draft error at the same latent, and updates the cache history only on policy refreshes. Teacher speed includes audit overhead and is not an acceleration metric.

Original bookstore poster, 256², seed42, exact 50-step reference from forecast-256/stride1. Mapped BF16, streamed text, fused MLX kernels, token attention, cache256. One GPU-exclusive lease for teacher and two live tests. Teacher latent and RGB hashes match reference exactly.

| Mode | Accepted / attempted | Block calls | Denoise s | Pipeline s | PSNR dB |
|---|---:|---:|---:|---:|---:|
| Teacher, threshold .15 | 10 / 35 | 4360 | 50.965 | 56.038 | exact |
| Live, threshold .15 | 12 / 33 | 3376 | 40.726 | 47.197 | 25.265 |
| Live, threshold .30 | 23 / 28 | 2455 | 30.879 | 37.918 | 26.806 |

The full exact schedule uses 4150 block calls. In teacher audit, Pearson correlation of max branch proxy versus true guided-velocity relative RMS is only .223 (35 samples). Accepted true errors median .1016, max .1287; rejected median .1577. Raising the threshold to .20 on these same samples would admit one .2742 error. This is a diagnostic, not a causal simulation of another policy. Both live images inspected: main HELLO WORLD lettering and composition retained, visible differences in shelves, books and poster texture. Compared with the historical 43.528s resident full-compute baseline, .30 achieves ~1.41x denoise acceleration, but slower than 27-step Euler (24.462s,29.889dB) or prior stride3 forecast (23.467s,27.851dB). Different sessions and loading modes, so not a controlled full-pipeline ranking. Not a production candidate. Raw `stock/adaptive-256-{teacher,live15,live30}/result.json` and OS timing. Images are small diagnostic comparisons, not Stock works.

The next screen uses bounded per-token least squares on the actual first-block residual to select a temporal coefficient, transferring that coefficient to middle and tail residuals. For each token, alpha=clip(dot(observed-last, last-previous)/(norm(last-previous)^2+1e-12), 0, 1.5*sigma_ratio). This is a simplified token-adaptive hypothesis, not the TAP paper's predictor family. Numerical CPU fixture checked clipping, zero slope and region-error identity. New exact mapped control, token teacher audit and token live threshold .30 within one GPU-exclusive lease.

| Mode | Accepted / attempted | Block calls | Denoise s | Pipeline s | Sampled GiB | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| Exact mapped control | – | 4150 | 48.082 | 53.217 | 1.296 | exact |
| Token teacher | 24 / 26 | 4306 | 49.738 | 57.278 | 1.295 | exact |
| Token live .30 | 25 / 27 | 2287 | 29.729 | 36.870 | 1.293 | 22.918 |

Control and teacher match both reference hashes. Token rollout saves 44.9% of block calls, 38.2% denoise time (1.62x), and 30.7% pipeline time (1.44x). OS parent peak control1398998792 vs token1396787000 bytes. Teacher proxy correlation .280, accepted true relative RMS median .1461 and maximum .3888; no reliable rejection guarantee. Main HELLO WORLD lettering and composition remain readable; visible detail changes in book cover, background and texture. At 2287 calls it is close to the earlier 27-step Euler budget2241, but PSNR22.918 vs29.889dB and 29.729 vs24.462s denoise (historical resident Euler, cross-session timing). Global .30 is closer to reference than this token variant. Reject both current guarded predictors for release; no claim that PSNR alone proves aesthetic degradation. A more promising next study is to separately audit conditional-unconditional guidance difference and per-region localized velocity errors at teacher states, compare predictor families before rollout, and validate whether actual layer residual correction can catch high-error drafts. Do not blindly raise the threshold. Raw `stock/adaptive-256-{control,token-teacher,token-live}/*.json` and OS timings. Production unchanged; 47 CPU and 53 GPU regressions passed. Diagnostic PNGs retained locally only for visual reproducibility; no Stock or GitHub addition.

Reproduce from installed dev env with the exact original poster PNG and adjacent JSON generated by bench_forecast.py (same BF16 weights and settings):
```sh
python research/bench_adaptive.py /path/to/MOSS-Image-SFT output/audit --reference output/forecast-256/stride1.png --teacher --threshold .15
python research/bench_adaptive.py /path/to/MOSS-Image-SFT output/token-live --reference output/forecast-256/stride1.png --predictor token --threshold .30
```
Set MLX_MAX_OPS_PER_BUFFER=4 and MLX_MAX_MB_PER_BUFFER=16 to reproduce these M1 comparisons.

## CFG differential reuse with exact conditional velocity

[GuideCache](https://arxiv.org/abs/2611.25382) identifies the guidance difference as a source of text errors under caching; [RA-CFGCache](https://arxiv.org/abs/2609.36433) considers guided risk instead of independent branch criteria. Our `bench_guidance.py` is a separate simple experiment, not a reproduction of either paper. Keep the conditional prediction c exact at every Euler step and approximate only d=c-u between anchors, using c+(CFG-1)*d_pred. Thus error in d is multiplied by 2 rather than 3 at CFG3 compared with keeping only u exact. First/last8 steps full, refresh at least every3 steps, cap sigma extrapolation ratio at2. Guard uses relative RMS of current exact c versus its extrapolation from two actual anchors. It is a proxy, not a bound. All weights original BF16, same 50-step grid and skipped negative block22. Teacher advances with full actual velocity; accepted steps in teacher only describe the policy, not acceleration.

Teacher audit, same 256² bookstore reference, 23 attempted drafts on one exact trajectory; all pass the .12 guard. Both reference hashes exactly matched. Relative RMS and 4×4 latent patch maximum are fractions (100% = 1.0), not pixel errors.

| Predictor | Guided RMS median / max | Guidance delta RMS median / max | Worst patch RMS |
|---|---:|---:|---:|
| Hold | .0930 / .3301 | .5166 / 1.0262 | .5324 |
| Linear | .1217 / .4481 | .7197 / 1.8645 | .6960 |
| Per-token bounded | .1045 / .3786 | .6146 / 1.5259 | .5842 |
| Exact negative + linear delta | .1826 / .6721 | .7197 / 1.8645 | 1.0440 |

Hold is best on these samples. Conditional drift Pearson correlation with actual guided RMS is .839 for hold (.784 linear, .798 token), vs previous deep-tail proxies .223/.280 on different attempt sets. Post-hoc threshold .05 on the .12 teacher samples retains14/23, guided RMS median .0793/max .1711, worst local patch .3222; .04 retains8/23, max .0862. These are subset diagnostics, not simulated rollout performance, since tighter guards change anchor history and state. On the 256² fixture all latent patches are covered; the original patch helper excluded non-multiple-of-four tails, which is fixed for future shapes.

Actual mapped BF16 rollout, fresh process per variant, one exclusive GPU lease, same prompt/seed, 50 steps. All figures measured independently; pipeline includes text encoder, loading, denoising and VAE.

| Threshold | Positive / negative calls | Block calls | Denoise s | Pipeline s | Sampled GiB | PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| 0 (exact control) | 50/50 | 4150 | 49.513 | 54.584 | 1.269 | exact |
| .05 hold | 50/33 | 3453 | 42.153 | 49.126 | 1.279 | 34.998 |
| .12 hold | 50/27 | 3207 | 39.745 | 46.664 | 1.278 | 29.068 |

OS parent peaks 1397294904/1397589792/1398163256 bytes, essentially unchanged. .05 saves 14.86% denoise time, 10.00% pipeline time; .12 saves 19.73%/14.51%. Control matches both exact reference hashes. Both images inspected: readable HELLO WORLD and original composition; .05 retains overall book and shelf details more closely, .12 has more noticeable background/texture changes. PSNR and one subjective example cannot certify quality. .05 is a conservative candidate for further qualification, not an adopted production speedup; .12 less compelling for quality-first. No new full-size result. Always-computed positive branch alone costs roughly half the model, so this method by itself cannot exceed ~2x even if every negative call were skipped; actual refresh requirements limit gains further. Do not spend effort on higher-order extrapolation unless it beats hold on distinct prompts. Next validate .05 at full size (text and photo), matched-budget baseline, then explore guidance-sensitive layer reuse informed by real local error audits. No output images committed or Stock-added: 256² diagnostics only. CPU47/GPU53 regressions pass.

Raw `stock/guidance-256-{teacher,hold-0,hold-0.05,hold-0.12}/result.json` and OS timing. Reproduce using original poster PNG plus adjacent JSON:
```sh
python research/bench_guidance.py /path/to/MOSS-Image-SFT output/teacher --reference output/forecast-256/stride1.png --teacher --threshold .12
python research/bench_guidance.py /path/to/MOSS-Image-SFT output/live --reference output/forecast-256/stride1.png --policy hold --threshold .05
```
Set MLX_MAX_OPS_PER_BUFFER=4 and MLX_MAX_MB_PER_BUFFER=16 as in previous M1 tests.

## Poster region comparison and group sensitivity study

The 256² poster's fixed top 128 rows cover the HELLO WORLD heading and adjacent background; bottom 128 rows cover the main book and shelves. Split the same decoded RGB reference/candidates into these two disjoint regions and compute MAE and PSNR using peak 255, no resizing or registration. This is pixel agreement by region, not text recognition or a perceptual score.

| Candidate | Whole PSNR | Heading region | Lower region |
|---|---:|---:|---:|
| Prior stride3 forecast | 27.851 | 32.812 | 25.596 |
| 27-step Euler | 29.889 | 33.998 | 27.815 |
| Guarded global .30 | 26.806 | 33.614 | 24.274 |
| Guarded token .30 | 22.918 | 30.940 | 20.265 |
| CFG hold .05 | 34.998 | 35.619 | 34.455 |
| CFG hold .12 | 29.068 | 34.630 | 26.707 |

The conservative CFG hold candidate preserves lower-region pixel structure far better on this specific fixture. Raw `stock/guidance_poster_regions.json`. Reproduce from recorded PNG paths: for each crop cast RGB to float32, subtract the exact reference crop, calculate mean absolute difference and 10*log10(255²/mean(squared difference)). Keep the 256² images locally as comparison evidence, not published artwork.

Layer caching research such as [Learning-to-Cache (NeurIPS 2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/f0b1515be276f6ba82b4f2b25e50bef0-Abstract-Conference.html) and [MG-Cache](https://arxiv.org/abs/2611.11365) motivates selective reuse. Our new `bench_guidance_groups.py` does not implement those learned or adaptive policies. It partitions 42 layers into seven contiguous groups of six (negative group 18–23 has five actual layers because block22 is omitted). On exact teacher steps 9/17/25/33/41, substitute one negative group with its actual previous-step FP32 residual, or add the change in the corresponding positive residual to its image-token part; retain negative-specific text residual. Recompute the actual negative suffix and measure the final guided velocity and patch errors, with all other groups exact. This distinguishes local residual drift from downstream sensitivity. The teacher uses age-one exact anchors, not a live multi-group policy. One group at a time cannot establish the error of simultaneous substitutions, and computational savings are not inferred from audit wall time. Teacher final latent must match the exact reference hash. The full-size .05 hold photo run and queued 256² group audit were stopped at the user's direction before completion. Neither produced a final record. Speculative acceleration research is closed; the experimental scripts and earlier completed measurements remain for reproducibility, not product use. CPU image-token transfer fixture with different text lengths passed.

## Reproduce

From an installed development environment, use a local original BF16 checkpoint (model directory, no quantized export):

```sh
MLX_MAX_OPS_PER_BUFFER=4 MLX_MAX_MB_PER_BUFFER=16 python research/bench_cfg_batch.py /path/to/MOSS-Image-SFT --width 1024 --height 1024 --depth 4 --rounds 4
MLX_MAX_OPS_PER_BUFFER=4 MLX_MAX_MB_PER_BUFFER=16 python research/bench_forecast.py /path/to/MOSS-Image-SFT output/forecast-256 --resident --strides 1 2 3
```

For a 1024² comparison with an existing exact reference PNG, use the matching prompt, negative prompt and seed. New script records sampled footprint and reference RGB hash. The 1024² mapped BF16 stride3 run is measured above. The script now verifies reference metadata and RGB SHA against its adjacent JSON, and supports matching compute-budget Euler/AB2 runs with --steps 27 --strides 1 --integrator euler|ab2. The reduced-step and forecast experiments are historical research only; quality-first policy now rejects them as optimizations of the original 50-step path. Current experiments retain all original network evaluations and require exact numerical checks before adoption.
