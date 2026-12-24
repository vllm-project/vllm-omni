#!/usr/bin/env bash
set -euo pipefail

case_name="${1:?Usage: bash benchmark_refiner_websocket.sh official-full|long control|joint|fc2|both /abs/output [repeat]}"
mode="${2:?Use control, joint, fc2, or both}"
output="${3:?Provide an absolute output directory}"
repeat="${4:-3}"
if [ "$#" -ge 4 ]; then shift 4; else shift 3; fi
case "$case_name" in long|official-full) ;; *) exit 2 ;; esac
case "$output" in /*) ;; *) exit 2 ;; esac
case "$mode" in
    control) options=() ;;
    joint) options=(--refiner-joint-qkv) ;;
    fc2) options=(--refiner-predequant-fc2) ;;
    both) options=(--refiner-joint-qkv --refiner-predequant-fc2) ;;
    *) exit 2 ;;
esac

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
root="$(dirname -- "$repo")"
cd "$repo"
exec "$root/tools/npu-run" --cards 0,1,2,3,4,5,6,7 --timeout 8 -- \
    timeout -k 8s "${VIDU_RUN_TIMEOUT:-230s}" \
    env VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}" OMP_NUM_THREADS=8 \
    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_OP_EXPANSION_MODE=AIV \
    bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
    "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" -u \
    examples/offline_inference/vidu_s3/avatar_mini/benchmark_stream.py \
    --model "${VIDU_MODEL_ROOT:-/tmp/vidu-refiner-comm-model}" \
    --assets "$root/Vidu-S3-reference/assets" \
    --case "$case_name" --mode overlap --transport websocket --repeat "$repeat" \
    --pack-history --reuse-caption --compact-modulation --native-norm --tiled-rope \
    --lossless-vae --image-conv2d --compact-decode-gather --async-rgb --backbone-tiled-rope \
    --implicit-vae-padding --fast-conditioning-transfer --precompute-upscale --transposed-int8 \
    --refiner-overlap-v-exchange --implicit-feedback-padding --prefetch-latents --refiner-bsnd \
    --output "$output" "${options[@]}" "$@"
