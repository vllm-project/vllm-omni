#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
if [[ $# -gt 0 && "$1" != -* ]]; then MODEL="$1"; shift; fi
: "${MODEL:?Set MODEL or pass a checkpoint path or model ID}"
port="${VLIVE_MODEL_PORT:-18601}"
if ! [[ "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    echo 'Invalid VLIVE_MODEL_PORT' >&2
    exit 2
fi
template=()
if [[ -n "${VLIVE_CHAT_TEMPLATE:-}" ]]; then
    [[ -r "$VLIVE_CHAT_TEMPLATE" ]] || { echo 'Unreadable VLIVE_CHAT_TEMPLATE' >&2; exit 2; }
    template=(--chat-template "$VLIVE_CHAT_TEMPLATE")
elif [[ -f "$MODEL/chat_template.json" ]]; then
    file="$(mktemp)"
    trap 'rm -f "$file"' EXIT
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))["chat_template"])' "$MODEL/chat_template.json" > "$file"
    template=(--chat-template "$file")
fi
vllm serve "$MODEL" --served-model-name "${VLIVE_MODEL_NAME:-vlive-solo}" \
    --host "${VLIVE_HOST:-127.0.0.1}" --port "$port" \
    ${template[@]+"${template[@]}"} --chat-template-content-format openai \
    --max-model-len "${VLIVE_MAX_MODEL_LEN:-16384}" --max-num-seqs "${VLIVE_MAX_NUM_SEQS:-2}" \
    --enable-auto-tool-choice --tool-call-parser "${VLIVE_TOOL_PARSER:-hermes}" \
    --limit-mm-per-prompt '{"image":1,"audio":1,"video":0}' --generation-config vllm \
    --gpu-memory-utilization "${VLIVE_GPU_UTILIZATION:-0.61}" "$@"
