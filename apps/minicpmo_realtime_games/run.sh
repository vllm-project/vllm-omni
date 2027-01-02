#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
: "${MODEL_PATH:?Set MODEL_PATH to a trusted MiniCPM-o 5.5 checkpoint}"
model_port="${MODEL_PORT:-18755}"
web_port="${WEB_PORT:-7865}"
web_args=()
case "${GAME_AUDIO:-0}" in
    0) profile="$here/thinker.yaml" ;;
    1) profile="$here/../../vllm_omni/deploy/minicpmo_5_5.yaml"
       export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=duplex
       web_args+=(--ref-audio "$MODEL_PATH/assets/ref_audio_zh.wav") ;;
    *) echo "GAME_AUDIO must be 0 or 1" >&2; exit 2 ;;
esac

state="$(mktemp)"
echo queued > "$state"
python -u "$here/server.py" --port "$web_port" --model-port "$model_port" --model-state "$state" "${web_args[@]}" &
web_pid=$!
trap 'kill "$web_pid" 2>/dev/null || true; wait "$web_pid" 2>/dev/null || true; rm -f "$state"' EXIT
sleep 1
kill -0 "$web_pid"
echo "Open http://127.0.0.1:$web_port/ to play while the model starts."
# shellcheck disable=SC2016
"$@" bash -c 'echo loading > "$1"; shift; exec "$@"' games "$state" \
    vllm-omni serve "$MODEL_PATH" --served-model-name minicpmo-5.5 --omni \
    --trust-remote-code --host 127.0.0.1 --port "$model_port" --deploy-config "$profile" \
    --stage-init-timeout 1800 --init-timeout 3000 --parallel-stage-init
