#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# Optional direct worker entry point, for running the frontend separately.
set -euo pipefail
if [[ "${1:-}" == --device ]]; then
  export COSMOS3_DEVICE="${2:?--device requires cuda or npu}"
  shift 2
fi
# shellcheck source=examples/cosmos3/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$VLLM_OMNI_ROOT"
COSMOS3_MODEL="${COSMOS3_MODEL:-$VLLM_OMNI_ROOT/models/cosmos3-edge-libero10-diffusers}"
if [[ -d "$COSMOS3_MODEL" ]]; then
  COSMOS3_MODEL="$(realpath "$COSMOS3_MODEL")"
fi
export COSMOS3_MODEL
export COSMOS3_LOG_DIR="${COSMOS3_LOG_DIR:-$VLLM_OMNI_ROOT/outputs/cosmos3_worker}"
mkdir -p "$COSMOS3_LOG_DIR"
cd "$COSMOS3_LOG_DIR"
exec "$VLLM_PYTHON" -u -m vllm_omni.entrypoints.cli.main \
  serve "$COSMOS3_MODEL" \
  --omni --host 127.0.0.1 --port "${COSMOS3_WORKER_PORT:-8100}" \
  --init-timeout 1800 --no-guardrails "${COSMOS3_WORKER_ARGS[@]}" "$@"
