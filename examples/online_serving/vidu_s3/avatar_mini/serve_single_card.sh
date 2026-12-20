#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$script_dir/../../../.." && pwd)"
root="$(dirname -- "$repo")"
model="${VIDU_MODEL_ROOT:-/tmp/vidu-refiner-comm-model}"
if [[ -z "${VIDU_MODEL_ROOT:-}" && ! -f "$model/model_index.json" ]]; then
  model="$root/models/Vidu-S3-Avatar-Mini"
fi
card="${VIDU_CARD:-0}"
case "$card" in 0|1|2|3|4|5|6|7) ;; *) exit 2 ;; esac
overrides="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps({"0": {"model_config":d}}))' \
  "${VIDU_CONFIG:-$script_dir/single_card_config.json}")"
cd "$repo"
exec "$root/tools/npu-run" --cards "$card" --timeout 8 -- \
  env VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}" OMP_NUM_THREADS=8 \
  ASCEND_RT_VISIBLE_DEVICES="$card" HCCL_OP_EXPANSION_MODE=AIV \
  bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
  "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" -m vllm_omni.entrypoints.cli.main \
  serve "$model" \
  --omni --task-type avatar --dtype bfloat16 --enforce-eager --ulysses-degree 1 \
  --distributed-executor-backend mp --diffusion-streaming-output --disable-websocket-compression \
  --stage-overrides "$overrides" --host 127.0.0.1 --port "${VIDU_PORT:-8000}" "$@"
