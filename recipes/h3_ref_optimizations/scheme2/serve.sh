#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
if (( $# < 1 )); then
  echo "Usage: bash serve.sh MODEL_PATH [additional vllm serve options]" >&2
  exit 2
fi
model=$1
shift
recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export WXG_PACKET_HEADS=2 WXG_RF_METADATA_CACHE=1
export VLLM_OMNI_HEAD_OVERLAP_EXECUTOR=sdk VLLM_OMNI_H3_REF_LAYOUT_COMPOSE=1
export HCCL_ALGO=allgather:mesh HCCL_OP_EXPANSION_MODE=AI_CPU
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
python - <<'PY'
import mindiesd
from mindiesd.parallel.config import derive_parallel_config
from mindiesd.layers.flash_attn import sparse_flash_attn_rf_v2 as rf
mapping = derive_parallel_config(world=4, hc=56, s_local=1, used_len=4,
    spans=[{"start":0,"latent_shape":[1,2,2]}], chunking=7, bs=1, hs=128)
if mapping.w != 2 or not hasattr(rf, "_rf_cached_multi_span"):
    raise RuntimeError("Install the paired MindIE-SD scheme2-20261203 branch")
print("Scheme2 SDK:", mindiesd.__file__, "head groups:", mapping.chunking,
      "heads per group:", mapping.w, "RF metadata cache: enabled")
PY
attention=$(cat "$recipe_dir/attention.json")
exec vllm serve "$model" --omni --trust-remote-code --task-type ref2va \
  --num-gpus 4 --usp 4 --ring 1 --text-encoder-tp-size 4 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 1 \
  --no-vae-stack-tiles \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --diffusion-attention-config "$attention" \
  --kv-offload-config '{"mode":"on","kv_storage":"npu","kv_refresh_interval":8,"kv_host_quantization":"none"}' \
  "$@"
