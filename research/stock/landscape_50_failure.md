# 1536×1024 SFT BF16, 50 steps: failed run

Mapped independent MLX, stream-text, fused Q/K+FFN, original schedule, seed 42, product photo prompt as in stock-workload.md. M1 Max / MLX 0.32.5. Completed step 10 and 20 logs; no further completed-step log before abort.

```text
step 10/50
step 20/50
RuntimeError: [METAL] Command buffer execution failed: Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity).
499.25 real
1466171392 maximum resident set size
2010219624 peak memory footprint
```

No final latent or PNG was produced. This is not a successful time or quality benchmark. The error is a driver interactivity rejection, not evidence of OOM. Cause of rejection is not established; the next controlled suite uses smaller command buffers for all engines. No model/sampler or precision change.
