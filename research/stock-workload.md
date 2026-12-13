# Full-size BF16 MOSS-Image research

## Workload and quality gate

The benchmark workload covers 1024², 864×1152, 1152×864, 1024×1536, 1536×1024, 1536×864 and 864×1536. The minimum benchmark target is 995,328 pixels. The OpenMOSS USERGUIDE (upstream revision a8b4ca1e2b4b6e863fb9ba054addf084fa5a4484) recommends 1M, 1.5M and 2M pixels, and describes 4M as extrapolation. 512² is a diagnostic only. A successful generation does not establish usable quality.

Primary tests: 1536×1024, 864×1536; 1456² near the official 2MP recommendation; 2048² stress/extrapolation. Original SFT BF16, 50 Euler steps, CFG 3, shift 5, seed 42, same prompts across paths, no quantization or turbo. Evaluate actual composition, details, subject count, text accuracy when applicable, and sequential request throughput. Add diverse prompts/seeds before making broader quality claims. No automatic upscaling or schedule change.

## Implementation and status

- Prior 256²/50 mapped run is bit-identical to resident baseline, 36 GPU regression tests passed. This establishes regression evidence only, not full-size qualification.
- bench_full.py accepts rectangular sizes, arbitrary prompts/negative prompts, optional PNG and final latent output, stage footprint observations and step durations. Full 1536×1024 50-step mapped generation aborted after at least 20 completed steps with Metal Impacting Interactivity. No output image. Baseline 50-step comparison remains outstanding; do not interpret two-step tests as quality results.
- bench_stock_ops.py obtains layer-20 real SFT activations at 1536×1024, 864×1536 and 2048². Compare unpadded token-major SDPA variants (adapted from P-Image and native MOSS, MIT notices included) and row-sliced original BF16 FFN with exactness and active-memory deltas. No default dispatch changes. Real GPU JIT passed; see the measured layer-20 results below. The 8-group kernel is now separately opt-in via --token-attention, not enabled by default.
- bench_stock_vae.py independently varies convolution strip size (32/64/128/256 MiB) while GroupNorm's global reduction partition remains fixed. Same saved high-resolution latent, no approximate overlap/tile decoder. Original 256MiB remains default. Real results pending.
- Native bridge: native Metal process persists across branches/steps, receives original BF16 initial hidden/mod/head/RoPE via bounded binary pipes, returns BF16 velocity. MLX retains conditioning, CFG, Euler and VAE; no image-generation schedule change. Python CLI accepts --native-dit METAL_REPO as an experimental mutually exclusive loading path. CPU protocol and existing selected regression tests: 25 passed. Swift build and offline shader compile passed; real 1536×1024 two-step native sampler parity passed (exact latent and PNG pixel hashes). Full schedule and visual quality remain unverified. Native process memory must be measured across both processes, not parent footprint alone. IPC copies are not zero-copy.
- Native FFN chunks reuse dead K/V buffers after attention, avoiding FFN-only scratch when the chunk fits. Actual 42-layer rectangular replays are exact, with measured physical footprint reductions of 51.2% (1536×1024) and 44.1% (864×1536). See native BLOCK.md. The 50-step generation gate remains open.

## Real layer-20 results (M1 Max, MLX 0.32.5)

Original SFT weights, seed 42 initial noise, actual 67-token product-photo prompt. Three alternating-order measurements per variant.

| Resolution | Tokens incl. text | MLX SDPA median ms | 8-group token-major ms | All values equal |
|---|---:|---:|---:|---|
| 864×1536 | 5251 | 103.81 | 83.31 | yes |
| 1536×1024 | 6211 | 99.85 | 88.41 | yes |
| 2048² | 16451 | 950.74 | 946.54 | yes |

4- and 12-group variants are exact but slower than 8 groups. 4MP attention dominates the measured layer (roughly 950 ms versus 439 ms FFN). No 4MP speedup claim. The 8-group path now has a CLI switch, with full-model parity still pending. Research adds double K/V tile loading and BF16 QK operand fragments (FP32 accumulators) as independent candidates; no assumption that either improves speed or parity.

| Resolution | Unchunked FFN ms | 1024-row FFN ms | Mismatches |
|---|---:|---:|---:|
| 864×1536 | 146.36 | 169.22 | 17 |
| 1536×1024 | 158.41 | 159.81 | 12 |
| 2048² | 438.70 | 480.32 | 6 |

1536×1024 at 4096 rows and 864×1536 at 2048 or 4096 rows were exact. Every tested plain chunk size at 4MP differed. The tail (67 or 131 rows) falls into MLX Steel's split-K dispatch for FFN down: ceil(M/16)×192 <= 2048, K=8192 >= max(M,3072). For M1 Max the threshold is 160 rows. The repeat confirmed the hypothesis: merging the short tail restored zero mismatches at all tested 512/1024/2048-row chunk sizes at both 1536×1024 and 2048². Merge that small remainder into its preceding chunk; compare against the original exact full FFN. The MLX chunk path stays research-only. Some allocator delta samples were negative or zero despite allocations; treat them as noisy, not absolute workspace bounds. Native explicit buffer lengths and physical footprint are stronger evidence.

Raw: research/stock/ops_{1536x1024,864x1536,2048x2048}.{json,time}. No weights or generated images in this result set. Repeat measurements: 1536×1024 standard SDPA 90.169 ms vs 76.638 ms token-major (1.18x); 2048² 621.335 vs 519.486 ms (1.20x), all exact. Double tile loading and BF16-QK fragments slower, not adopted. Merged-tail FFN 1536×1024 1024 rows 126.634 vs full 129.156 ms, 2048² 2048 rows 325.720 vs full 339.659 ms, exact. Treat timings as operator-only, not generation performance. Raw ops_tail_*.json/time.

## End-to-end comparison (current measured evidence)

M1 Max 32 GiB, original SFT BF16, 1536×1024, seed 42, CFG 3, shift 5, same 67-token prompt / 21-token negative prompt, 2 steps. Full encoder, denoising, VAE and component release. No quantization, no turbo. Separate fresh processes, no prompt cache.

| Engine | End-to-end s | DiT s | VAE s | Time -l peak GiB | End-DiT parent+child GiB | Final latent and pixels |
|---|---:|---:|---:|---:|---:|---|
| Unmodified upstream MLX | 64.050 | 48.868 | 3.820 | 15.373 | 11.700 | reference (exact vs both) |
| Mapped independent MLX | 54.186 | 45.112 | 3.797 | 5.061 | 1.874 | reference for pair |
| Native hybrid | 71.085 | 62.474 | 3.795 | 5.089 | 1.140 | exact vs mapped |

Time -l is a per-run process rusage value, not the simultaneous whole-tree peak. Native child at completed step 2 was 197.20 MiB. The aggregate end-DiT observation is distinct from peak; file-backed pages are reclaimable and not fully reflected in footprint. At 2 steps images are not production quality: exact pixels establish equivalence only. Native is slower by 31.2% end-to-end; no native speed win. VAE/common stages dominate the full process peak in these runs. Raw pipeline_upstream_2, pipeline_mlx_2 and pipeline_native_2 JSON/time. The unmodified upstream checkout at da75091341702bdd14c07bb2ce72705abc25724e completed the same workload, latent and pixels exact across all three. Independent MLX reduces end-to-end time by 15.4% and process footprint by 67.1% relative to upstream. Native remains 11.0% slower than upstream and 31.2% slower than independent MLX. Warm step 2: upstream 24.143 s, independent MLX 22.351 s, native 26.031 s. Separate run dates/host conditions and different memory sampling boundaries preclude a definitive controlled performance claim. The 1536×1024 50-step mapped attempt failed at 499.25 s (step 20 reported), Metal kIOGPUCommandBufferCallbackErrorImpactingInteractivity. No OOM recorded, root cause not established. See failure record. Smaller MLX command buffer limits (8 ops / 32 MiB) and native 2-layer batches are being tested for stability; no inference schedule changes. Upstream baseline is imported directly from pinned clean checkout, not the fork with flags off.

The shared benchmark now records full-resolution PNG, latent/pixel hashes, per-step times, same settings, actual schedule length and 100 ms sampled parent+child footprint. File-backed system memory is still not measured by process footprint. Use bench_threeway.sh with the clean upstream checkout and built native engine; compare_threeway.py verifies settings and PNG hashes and computes MAE/PSNR. The first 1024²/50 job exited before inference because its inline zsh wrapper assigned the reserved variable status. Resubmitted using the committed bash bench_threeway.sh. The upstream completed 31/50 steps before the same GPU interactivity abort, native completed 4/50 before interactivity abort, and independent MLX hit a constructor bug (None compared with MLX Dtype). Fixed the dtype guard, added native stage-level command buffers, and implemented optional exact stock CFG/Euler checkpointing with bounded process retries for observed interactivity aborts. CPU resume vs uninterrupted sampler parity and 28 regression tests passed. The retry suite records total process time including failed attempts; no uninterrupted speed claim from a recovered run. Actual 50-step quality still unverified. The next 1024² checkpoint suite reached 16/50 native+Steel (407.61 s completed step time), 1/50 independent MLX (14.29 s) before GPU Hang errors; upstream completed all 50 steps without retry: 709.137 s generation, 697.298 s denoising, 2.931 s VAE, 711.220 s process wall, sampled combined physical peak 15.243 GiB (time -l 15.243 GiB). See research/stock/threeway-resumable/1024x1024_50_upstream.{json,png} and attempt1.time. Visual inspection: coherent ceramic vase/eucalyptus, textured linen, left natural window light, no text, right-hand copy space, plausible shadows; composition slightly centered. One product photo is not a general Stock quality validation. Checkpoints are intact. Extended run_resumable.py with explicit --continue, prior attempt time accounting and bounded retries for the observed GPU Hang/Interactivity errors only when completed step count advances. Prior model/engine revisions must match the checkpoint; continuation uses pinned checkouts. Do not mix interrupted time with clean-run throughput. The unmodified upstream now provides a complete visual baseline. Both recovered runs completed all 50 steps on pinned revisions. The PNG comparison and latent hashes match exactly across all three. VAE strip validation remains pending. The landscape three-way script now retains one actual final native latent for decoder-only comparison; bench_stock_vae.py varies convolution strip size and allocator cache independently, records FP32 output hash, RGB hash, 25 ms sampled physical footprint and rejects any pixel mismatch with the generated PNG. Keep original GroupNorm partition and FP32 precision. No decoder default change before measured improvement.

## Completed 1024² / 50-step generation

Same original SFT BF16, 67/21-token product photo prompts, CFG 3, shift 5, seed 42, Euler. Original upstream plus mapped/fused/stream-text/token-attention MLX and native+original Steel binary hybrid (MLX encoder and VAE). All output PNGs retained, compare_threeway.py verified actual RGB bytes and identical settings.

| Engine | Total process wall s | Completed DiT steps s | Combined sampled peak GiB | Last 10-step median s | Restarts | Pixel MAE |
|---|---:|---:|---:|---:|---:|---:|
| Upstream | 711.220 | 697.296 | 15.243 | 13.817 | 0 | 0 |
| Independent MLX | 663.961 | 645.604 | 3.466 | 12.875 | 1 | 0 |
| Native + Steel | 899.665 | 873.163 | 3.517 | 13.446 | 1 | 0 |

Total process wall sums all attempts, not broker queue time or gap between attempts. Both optimized runs recovered from one GPU Hang. Do not treat these as controlled uninterrupted speed rankings. Physical peak sampled at 100 ms across both processes; excludes reclaimable mapped weight pages. Independent MLX 77.26% lower physical footprint vs upstream, native+Steel 76.93% lower. Native still slower than independent MLX, even on the last-ten-step median (~4.4%). Native source-built GEMM with fused BF16 gated residual is the next candidate; no quantization or altered sampling. Source-built library hash and native execution settings now recorded in new checkpoint identity; old checkpoints are not silently migrated.

Raw data and actual images: research/stock/threeway-resumable/1024x1024_50_{upstream,mlx,native}.json/png; all attempts retained as timing evidence (personal paths redacted). Same SHA-256 for all pixels: 011dfd178905306f51aa4b0f5e8b46559aa21a651f9838063342cfce78d8d880. Latent SHA-256 73e42a73e9585530da1a0eaa485534b8460903b3014d27631c5ae32390fa141d. One prompt/seed; 1536×1024 and portrait and uninterrupted speed runs remain open.

## 1536×1024 / 50-step result

Same SFT BF16, CFG, seed and prompt as above. Upstream and source-built native hybrid finished with identical RGB and final latent hashes. Native uses original Steel source with no installed MLX metallib; MLX remains responsible for text/conditioning/Euler/VAE. Independent mapped MLX initially aborted on step 1 (Metal Impacting Interactivity, 24.36 s process wall). Fresh same-settings trial completed all 50 steps without interruption. All three latent and RGB hashes match; actual PNG bytes verified.

| Engine | Process wall s (all attempts) | Completed DiT steps s | 100 ms sampled combined peak GiB | Last 10 step median s | Restarts | Quality |
|---|---:|---:|---:|---:|---:|---|
| Upstream | 1335.838 | 1231.952 | 15.248 | 22.968 | 3 | reference |
| Independent MLX | 1076.380 | 1064.347 | 4.266 | 21.274 | 0 | exact |
| Native Steel-source | 1133.794 | 1100.376 | 4.176 | 21.818 | 1 | exact |

Native parent OS lifetime peak for successful attempt was 5.090 GiB; sampled peak misses short events. File-backed memory excluded from footprint. All three images visually coherent and pixel exact, no generalized quality claim beyond one prompt/seed. Raw results in research/stock/threeway-landscape-source; mapped MLX's earlier failed trial is retained separately as mlx.attempt1.time and excluded from successful fresh-trial wall time (mlx_retry.attempt1.time). Native last-ten-step median is 2.56% slower than mapped MLX; full 50-step clean repeated timing remains open. Sampled peaks do not imply that all model weights fit into 4 GiB of physical RAM.

## Decoder-only memory isolation, real final latent

Original FP32 decoder, same actual 1536×1024 final native latent. At fixed 256 MiB convolution strips, cache 1024 → 256 MiB preserves both float and RGB SHA-256. Sampled peak 4.567 → 3.479 GiB (23.8% less); time 3.759 → 4.198 s. Smaller convolution strips (128/64/32 MiB) changed floating-point and RGB hashes despite keeping GN partition fixed; rejected for exact mode. Raw research/stock/vae_1536x1024_*.json/time. The shell's nonzero exit reflects intentional rejection of these mismatches, not decoder failure. Cache budget exposed via --vae-cache-mib (default unchanged 1024), and recorded in new benchmark checkpoint identity; optional 256 requires full-pipeline validation before default change. Repeated fixed-256-strip sweep completed. All ten runs have exact FP32 and RGB hashes. Two fresh processes per cache size; 25 ms footprint sampling. Values below are min–max, not a robust distribution.

| Cache MiB | Sampled physical peak GiB | Decode s |
|---:|---:|---:|
| 1024 | 4.196–4.993 | 3.895–4.189 |
| 256 | 3.476–3.479 | 4.293–4.294 |
| 128 | 3.479–3.694 | 4.494–11.595 |
| 64 | 3.443–3.554 | 4.461–4.479 |
| 0 | 3.565–3.677 | 4.812–4.988 |

256 MiB selected as the experimental full-generation setting: consistent peak and near-baseline speed. Lower caches do not show a consistent additional memory win. Raw research/stock/vae_exact_1536x1024_cache*_r*.json/time. Keep default unchanged until full-pipeline validation. The tuned native full-pipeline trial with the 256 MiB cache completed 1536×1024/50 without retry: 1083.227 s process wall, 1072.640 s completed DiT, 4.248 s VAE, 3.709 GiB combined sampled peak, 3.805 GiB parent OS lifetime peak; RGB and latent exact against all previous landscape runs. Raw landscape_native_tuned_cache256.json/png/attempt1.time. Native peak 11.2% lower than previous native run and 75.7% lower than upstream; tuned GEMM and FFN configuration also changed, so do not attribute all savings solely to cache. Clean mapped MLX trial 1076.380 s with 1024 MiB cache; native slower by 0.64%, within separate-run uncertainty. Last-ten-step medians 21.344 vs 21.274 s. Future optimized comparisons both use 256 MiB cache. Portrait quality gate uses a distinct rain-washed Japanese garden prompt and seed 123, 864×1536, original schedule and precision. Mapped MLX completed 50 steps in 908.081 s process wall (883.244 s completed steps, 1 restart), sampled combined peak 3.767 GiB, VAE cache 256 MiB; upstream stopped at 28/50 and native at 36/50 after GPU interactivity errors and no-forward-progress retries. Pinned continuation completed both; compare_threeway.py verified exact latent and actual RGB pixels across all three. Same garden prompt and seed123 (not landscape seed42).

| Engine | Process wall s (all attempts) | Completed DiT steps s | Sampled combined peak GiB | Last 10 step median s | Restarts |
|---|---:|---:|---:|---:|---:|
| Upstream | 1007.768 | 912.446 | 15.243 | 18.186 | 3 |
| Independent MLX | 908.081 | 883.244 | 3.767 | 17.050 | 1 |
| Native Steel-source tuned | 914.394 | 874.663 | 3.295 | 17.141 | 2 |

Optimized paths both use VAE cache256, native FFN rows1024/inflight2. Native sampled peak 78.4% lower than upstream and 12.5% below mapped; native parent OS lifetime peak in successful attempt 4.243 GiB, mapped 4.229 GiB. The 100ms sampled comparison misses transient peaks and file-backed weight pages; do not claim reduced total RAM requirements from it alone. Native completed-step time 0.97% less but process wall 0.70% more; different run times/restarts, no clean speed lead. Raw results and generated images in research/stock/threeway-portrait-tuned. Two distinct subjects plus 1024²/50 exact, not general quality guarantee. Three distinct outputs were visually evaluated; intermediate and duplicate results were excluded.

## Exact memory and timing isolation

The VAE retains evaluated convolution/upsample strips and concatenates them, producing a second full-sized destination at assembly. Following the unique-destination technique explored in the local Ideogram VAE research, the optional DONATE_STRIPS path consumes each strip into a preallocated FP32 destination with SliceUpdate, allowing Metal buffer donation when eligible (MLX pinned source mlx/backend/metal/indexing.cpp:719, copy.cpp:13). Convolution/halo geometry and global GroupNorm partitions unchanged. No default change. CPU exact convolution+residual and upsample tests passed. Actual saved landscape and portrait latents evaluated with cache256, strip256, concat/donate/donate/concat order. Actual cache256/strip256 ABBA tests completed at both sizes with exact float/RGB. Landscape donation increased MLX peak 3.402 to 3.771 GiB and sampled footprint 3.478 to 3.911–4.038 GiB, time 4.106–4.129 to 4.600 s; portrait MLX peak 3.128 to 3.362 GiB, time 3.383–3.455 to 3.654–3.690 s. Reject donation and remove from current decoder; reproducible at 475ce99. Eager concat exact but increased MLX peak 3.402 to 3.488 GiB, no consistent footprint saving. Stage profile identified final 192-channel upsample peak 3.402 GiB and 96-channel residuals 3.365 GiB. Flattening the up-block call hierarchy to avoid retaining obsolete input in the caller reduced MLX peak 3.402 to 2.942 GiB, sampled footprint 3.648–4.079 to 3.064–3.148 GiB, time 4.191–4.892 to 4.230–4.250 s (exclusive GPU lease, ABBA). All FP32/RGB hashes exact. Flat profile shifts highest peak to shrinking 192→96 residual (2.942 GiB), final upsample 2.839 GiB. Raw vae_{donation,eager,flat}_*.json/time. Portrait ABBA under exclusive GPU lease also exact: MLX peak 3.128→2.654 GiB, sampled footprint 4.117–4.145→3.272–3.632 GiB, decode 3.499–3.555→3.449–3.475 s. Full 1024²/50 isolated three-way below passes with flat blocks and cache256. Adopt flat decoder traversal and cache256 as defaults in both API and CLI. Remove experimental eager/flat switches and nested _Up call; prior A/B reproduction at d80ca78. 30 CPU regressions passed, including exact flat-vs-nested decoder on a small FP32 fixture. No production Stock/Studio integration change.

The next 1024²/50 suite compares clean upstream, current mapped MLX and current tuned source native using the same prompt/seed as the original 1024² benchmark and cache256 for both optimized engines. Keep default full-head attention, 1024 FFN rows and two in-flight buffers. Checkpoint recovery permitted for completion but any restarted run is excluded from uninterrupted speed ranking. Completed exact three-way 1024²/50 repeat: upstream 786.185 s/15.245 GiB, mapped MLX 1140.125 s/2.625 GiB, native 869.046 s/3.119 GiB sampled combined peak, 2/1/0 restarts; last-ten medians 13.691/13.414/12.958 s. GPU overlap during early phases; no isolated speed claim. Mapped OS parent peak 3.384 GiB, native 3.399 GiB. All PNGs match prior reference pixel hash and latent hash. PNG and latent kept local; no duplicate artwork import or new image commit.

## Exclusive GPU lease, 1024² / 50

All three completed without restart in one exclusive lease; sequence mapped MLX, tuned native, upstream. Identical original BF16 model, prompt, seed42 and 50-step schedule; optimized cache256 with flat VAE, upstream unmodified. Raw research/stock/threeway-1024-isolated-flat (JSON/logs/revisions committed; images and latent local only).

| Engine | Process wall s | Completed steps s | Sampled combined peak GiB | OS parent peak GiB | Last 10 median s |
|---|---:|---:|---:|---:|---:|
| Upstream | 699.347 | 688.548 | 15.243 | 15.243 | 13.668 |
| Independent MLX | 665.507 | 656.329 | 2.563 | 2.810 | 12.877 |
| Tuned native | 672.175 | 663.251 | 2.688 | 3.027 | 12.942 |

Actual RGB comparison MAE 0 / PSNR infinity, identical final latent and previous 1024² reference pixel hash. Sampled peak reduction 83.2% / 82.4%, parent OS peak below 3 GiB only for MLX. Native remains 1.00% slower in wall and 0.51% slower in last-ten median. Single clean run per engine, no claim of statistically resolved 1% ranking. Mapped pages not fully included in footprint. Next exclusive full42 FFN row sweep (1024/2048/full/1024) at 1024²; larger workspace may improve GEMM without exceeding decoder peak, hypothesis only. Repeat landscape full pipeline under exclusive lease with latest defaults after selection.

## Exclusive GPU lease, 1536×1024 / 50

All three completed without restart in one exclusive lease, native→mapped MLX→upstream; same prompt, seed42, original BF16 schedule; optimized paths flat VAE and cache256. Pinned upstream da750913, MLX a14f8ce, native e0bea73. Actual PNGs and final latent match the prior landscape reference exactly; MAE 0, PSNR infinity. Raw JSON, logs and revisions in research/stock/threeway-landscape-isolated-flat; local PNG/latent only, no duplicate artwork import.

| Engine | Process wall s | Completed DiT steps s | Sampled combined peak GiB | OS parent peak GiB | Last 10 median s |
|---|---:|---:|---:|---:|---:|
| Upstream | 1150.935 | 1139.578 | 15.241 | 15.241 | 22.793 |
| Independent MLX | 1065.103 | 1053.986 | 2.962 | 3.584 | 21.073 |
| Tuned native | 1088.791 | 1078.637 | 3.126 | 3.623 | 21.162 |

Sampled combined footprint reductions 80.6% and 79.5% against upstream. No claim of sub-3-GiB OS peak at this size. Native wall 2.22% slower than mapped MLX; last-ten-step median 0.42% slower; single uninterrupted trial per engine, no statistically established small speed advantage. Native remains hybrid: MLX text, conditioning, Euler, VAE. The earlier FFN row increase and dual-tile gate fusion were rejected. Metal ping-pong shared staging exact but ~9% slower, rejected. Next VAE shrink-block lifetime experiment projects the residual with the original conv2 strip partition, releases the old larger activation before conv2, and retains FP32/GroupNorm order. CPU exact regression passed; real-latent exclusive ABBA completed, all FP32/RGB hashes exact. Landscape MLX peak unchanged 2.942 GiB, physical 3.019–3.090 GiB control vs 3.139–3.230 early, decode4.237–4.304 vs4.237–4.260 s. Portrait MLX peak unchanged2.654 GiB, physical3.285–3.536 vs3.193–3.430 GiB, decode3.418–3.457 vs3.432–3.449 s. No robust peak improvement; reject and restore current flat decoder, historical implementation 7a69191, raw vae_shortcut_*.json/time. Next exclusive portrait three-way with latest validated defaults, then 2MP workload to investigate scaling; no quantization.

## Latest portrait and OSS readiness

The final exclusive 864×1536 / 50 run completed the optimized MLX (872.090 s, 2.802 GiB sampled, no retries) and native (888.007 s, 3.106 GiB sampled, no retries), with identical saved reference RGB and final latent hashes. Upstream hit driver errors and did not complete; no new three-way speed ranking. Keep the earlier completed portrait comparison as historical evidence. Native standalone work is now paused; the product focus is MLX.

The published-facing preset --low-memory-bf16 selects stream_text, map_dit, fused_metal and token_attention with the default cache256/flat VAE. This is the same original-BF16 configuration as the uninterrupted square and landscape benchmarks. Low-memory batches now release the transformer before each VAE decode instead of retaining both components; resident mode remains explicit. The installed wheel passed a two-seed 256²/2-step smoke (30.18 s cumulative pipeline time, OS lifetime peak 1.285 GiB); this is a diagnostic, not a 50-step image-quality result. No new artwork uploaded.

## Reproduce

Build the native engine in its repository:
```sh
mkdir -p .build
swiftc -O checkpoint.swift bench_block.swift -o .build/moss-dit
```

In MLX repo (activate its installed Python environment):
```sh
python research/bench_stock_ops.py /path/to/MOSS-Image-SFT --width 1536 --height 1024 --layer 20
/usr/bin/time -l python research/bench_full.py /path/to/MOSS-Image-SFT --width 1536 --height 1024 --steps 50 --mode optimized --stream-text --map-dit --prompt 'Editorial product photograph of a handmade matte ivory ceramic vase with eucalyptus on a warm beige linen-covered table, natural window light from the left, subtle realistic shadows, refined minimal composition with generous copy space on the right, crisp fine texture, no lettering or logo.' --negative 'worst quality, bad anatomy, watermark, jpeg artifact' --output landscape.png --latent-output landscape.safetensors
python research/bench_stock_vae.py /path/to/MOSS-Image-SFT landscape.safetensors --strip-mib 64
```
For the unmodified upstream baseline add --upstream-root /path/to/upstream-checkout, remove --stream-text and --map-dit and use --mode baseline; for hybrid native use --native-dit /path/to/moss-image-metal instead of --map-dit. Same prompt/seed/shape/schedule. Keep generated image/latent for visual review and parity; don't distribute model weights.

Actual benchmark jobs use the host's shared GPU scheduler, so completion depends on other work. Flat VAE traversal and 256 MiB cache now default; DiT mapping/streaming/native paths remain explicit options. No Stock/Studio production code was modified.
