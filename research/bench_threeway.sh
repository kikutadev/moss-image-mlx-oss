#!/usr/bin/env bash
# Run inside an environment containing the fork's Python dependencies.
# The upstream checkout is imported unchanged. No host-specific scheduler.
set -euo pipefail
if [ "$#" -lt 4 ]; then
  echo "usage: bash research/bench_threeway.sh MODEL UPSTREAM_REPO METAL_REPO OUTPUT_DIR [WIDTH HEIGHT STEPS]" >&2
  exit 2
fi
model="$1"; upstream="$2"; metal="$3"; out="$4"
width="${5:-1024}"; height="${6:-1024}"; steps="${7:-50}"
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python}"
mkdir -p "$out"
# Smaller command buffers address the observed interactivity abort, not a
# modified sampling schedule. Same MLX settings for all three engines.
export MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-8}"
export MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER:-32}"
export MOSS_BATCH_LAYERS="${MOSS_BATCH_LAYERS:-2}"
prompt="${MOSS_BENCH_PROMPT:-Editorial product photograph of a handmade matte ivory ceramic vase with eucalyptus on a warm beige linen-covered table, natural window light from the left, subtle realistic shadows, refined minimal composition with generous copy space on the right, crisp fine texture, no lettering or logo.}"
negative="${MOSS_BENCH_NEGATIVE:-worst quality, bad anatomy, watermark, jpeg artifact}"
seed="${MOSS_BENCH_SEED:-42}"
if [ -n "$(git -C "$upstream" status --porcelain)" ]; then
  echo "Upstream comparison checkout must be clean" >&2
  exit 2
fi
{
  printf 'upstream '; git -C "$upstream" rev-parse HEAD
  printf 'mlx '; git -C "$here/.." rev-parse HEAD
  printf 'native '; git -C "$metal" rev-parse HEAD
} > "$out/revisions.txt"
status=0
for engine in ${MOSS_BENCH_ORDER:-upstream mlx native}; do
  case "$engine" in
    upstream) args=(--upstream-root "$upstream" --mode baseline);;
    mlx) args=(--mode optimized --stream-text --map-dit --token-attention);;
    native) args=(--mode optimized --stream-text --native-dit "$metal");;
  esac
  prefix="$out/${width}x${height}_${steps}_$engine"
  cmd=("$py" "$here/bench_full.py" "$model" --width "$width" --height "$height" --steps "$steps" --seed "$seed" --prompt "$prompt" --negative "$negative" "${args[@]}" --output "$prefix.png")
  if [ "$engine" != upstream ]; then
    cmd+=(--vae-cache-mib "${MOSS_BENCH_VAE_CACHE_MIB:-256}")
  fi
  # Retain one actual final latent for independent decoder optimization.
  # If the three-way parity check fails, don't use it as a reference for
  # a different engine's image.
  if [ "$engine" = native ]; then
    cmd+=(--latent-output "$prefix.safetensors")
  fi
  if [ "${MOSS_BENCH_RESUME:-0}" = 1 ]; then
    "$py" "$here/run_resumable.py" "$prefix" "${cmd[@]}" || status=1
  else
    /usr/bin/time -l "${cmd[@]}" > "$prefix.json" 2> "$prefix.time" || status=1
  fi
done
"$py" "$here/compare_threeway.py" "$out/${width}x${height}_${steps}" || status=1
exit "$status"
