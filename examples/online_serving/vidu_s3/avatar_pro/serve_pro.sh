#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../../.." && pwd)"
root="$(dirname -- "$repo")"
cards=0,1,2,3,4,5,6,7
case "${VIDU_PRO_PROFILE:-v19}" in
  v19) ;;
  v28-576)
    export VIDU_PRO_FUSED_RMS=1 VIDU_PRO_FUSED_AUDIO_RMS=1 VIDU_PRO_CAPTION_PREPASS=sliced
    export VIDU_PRO_CACHE_POSITIONS=1 VIDU_PRO_ASYNC_REFINE_NOISE=1 VIDU_PRO_384_PACKED_RGB=1
    export VIDU_PRO_ASYNC_BACKBONE_NOISE=1 VIDU_PRO_EQUAL_EXCHANGE=1
    ;;
  *) printf 'Use VIDU_PRO_PROFILE=v19 or v28-576\n' >&2; exit 2 ;;
esac
cd "$repo"
exec "$root/tools/npu-run" --cards "$cards" --timeout 8 -- \
  env VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}" OMP_NUM_THREADS=8 \
  ASCEND_RT_VISIBLE_DEVICES="$cards" HCCL_OP_EXPANSION_MODE=AIV HCCL_DETERMINISTIC=strict \
  VIDU_PRO_RECIPROCAL_SEED=1 VIDU_PRO_FUSED_ROUTE_MAP=1 \
  VIDU_PRO_SHARED_FC1_QUANT=1 VIDU_PRO_FULL_ROW_COMBINE=1 \
  VIDU_PRO_SPATIAL_HISTORY=1 VIDU_PRO_STATIC_WINDOW=1 \
  VIDU_PRO_BSND_ATTENTION=1 VIDU_PRO_VIDEO_TILED_ROPE="${VIDU_PRO_VIDEO_TILED_ROPE:-1}" \
  VIDU_PRO_PACK_FC2="${VIDU_PRO_PACK_FC2:-1}" VIDU_PRO_PACK_BEFORE_GATHER="${VIDU_PRO_PACK_BEFORE_GATHER:-1}" \
  VIDU_PRO_TRANSPOSED_EXPERTS="${VIDU_PRO_TRANSPOSED_EXPERTS:-1}" \
  VIDU_PRO_UNROLLED_COMBINE="${VIDU_PRO_UNROLLED_COMBINE:-1}" VIDU_PRO_FUSED_RMS="${VIDU_PRO_FUSED_RMS:-0}" \
  VIDU_PRO_PACK_COMPARE=0 \
  bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
  "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" -u "$here/serve.py" \
  --model "${VIDU_MODEL_ROOT:-$root/models/Vidu-S3-Avatar-Pro}" \
  --assets "$root/Vidu-S3-reference/assets" "$@"
