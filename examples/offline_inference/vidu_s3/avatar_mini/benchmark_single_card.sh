#!/usr/bin/env bash
set -euo pipefail

clip="${1:?Usage: bash benchmark_single_card.sh smoke|long|official-full /absolute/output [repeat] [benchmark options]}"
output="${2:?Provide a fresh absolute output directory}"
repeat="${3:-2}"
if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
case "$clip" in smoke|long|official-full) ;; *) exit 2 ;; esac
case "$output" in /*) ;; *) exit 2 ;; esac
card="${VIDU_CARD:-0}"
case "$card" in 0|1|2|3|4|5|6|7) ;; *) exit 2 ;; esac
case "${VIDU_SINGLE_PROFILE:-balanced}" in
  baseline) flags=() ;;
  balanced|portable)
    flags=(--reuse-caption --compact-modulation --native-norm --tiled-rope
      --lossless-vae --implicit-vae-padding --image-conv2d --async-rgb --backbone-tiled-rope
      --transposed-int8 --fused-vae-norm --implicit-feedback-padding --refiner-cache-positions)
    if [[ "${VIDU_SINGLE_PROFILE:-balanced}" == portable ]]; then
      flags+=(--pack-history)
    fi
    ;;
  *) exit 2 ;;
esac
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
root="$(dirname -- "$repo")"
model="${VIDU_MODEL_ROOT:-/tmp/vidu-refiner-comm-model}"
if [[ -z "${VIDU_MODEL_ROOT:-}" && ! -f "$model/model_index.json" ]]; then
  model="$root/models/Vidu-S3-Avatar-Mini"
fi
cd "$repo"
exec "$root/tools/npu-run" --cards "$card" --timeout 8 -- \
  timeout -k 8s "${VIDU_RUN_TIMEOUT:-180s}" \
  env VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}" OMP_NUM_THREADS=8 \
  ASCEND_RT_VISIBLE_DEVICES="$card" HCCL_OP_EXPANSION_MODE=AIV \
  bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
  "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" -u \
  examples/offline_inference/vidu_s3/avatar_mini/benchmark_stream.py \
  --model "$model" \
  --assets "$root/Vidu-S3-reference/assets" \
  --case "$clip" --mode single --transport websocket --repeat "$repeat" --output "$output" "${flags[@]}" "$@"
