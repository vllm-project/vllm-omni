#!/usr/bin/env bash
set -euo pipefail

clip="${1:?Usage: bash benchmark_pro.sh smoke|long|official-full /absolute/output [repeat] [options]}"
output="${2:?Use a fresh absolute output directory}"
repeat="${3:-2}"
if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
case "$clip" in smoke|long|official-full) ;; *) exit 2 ;; esac
case "$output" in /*) ;; *) exit 2 ;; esac
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
root="$(dirname -- "$repo")"
workspace="$(dirname -- "$root")"
cards=0,1,2,3,4,5,6,7
expansion=AIV
if [[ "${VIDU_PRO_HOST_COLLECTIVES:-0}" == 1 ]]; then expansion=HOST; fi
deterministic="${HCCL_DETERMINISTIC:-strict}"
if [[ "${VIDU_PRO_HCCL_DETERMINISTIC_TRUE:-0}" == 1 ]]; then deterministic=true; fi
if [[ "${VIDU_PRO_QUEUE_LEVEL2:-0}" == 1 ]]; then export TASK_QUEUE_ENABLE=2; fi
cd "$repo"
exec "$workspace/tools/npu-run" --cards "$cards" --timeout 8 -- \
  timeout -k 12s "${VIDU_RUN_TIMEOUT:-420s}" \
  env VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}" OMP_NUM_THREADS=8 \
  ASCEND_RT_VISIBLE_DEVICES="$cards" HCCL_OP_EXPANSION_MODE="$expansion" HCCL_DETERMINISTIC="$deterministic" \
  bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
  "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" -u \
  examples/offline_inference/vidu_s3/avatar_mini/benchmark_stream.py \
  --model "${VIDU_MODEL_ROOT:-$workspace/models/Vidu-S3-Avatar-Pro}" \
  --assets "$workspace/Vidu-S3-reference/assets" \
  --variant pro --case "$clip" --mode overlap --transport websocket --repeat "$repeat" \
  --request-timeout "${VIDU_REQUEST_TIMEOUT:-250}" --output "$output" \
  --compact-modulation --native-norm --tiled-rope --lossless-vae --fused-vae-norm \
  --sharded-feedback --parallel-conditioning --sharded-dac --parallel-portraits \
  --deferred-rgb --refiner-cache-positions --split-media-gather --packed-media-gather \
  --implicit-vae-padding --image-conv2d --compact-decode-gather --trim-decode-halo \
  --overlap-decode-stages --async-rgb --fast-conditioning-transfer --precompute-upscale \
  --precompute-refiner-noise --transposed-int8 --refiner-overlap-v-exchange \
  --implicit-feedback-padding --prefetch-latents --device-latent-bridge \
  --refiner-bsnd --refiner-joint-qkv --refiner-predequant-fc2 "$@"
