#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export MAGI2_BENCH_MODE="${1:?bf16, nvfp4 or mixed}" MAGI2_BENCH_OUT="${2:?fresh results directory}"
mkdir "$MAGI2_BENCH_OUT"
export MAGI2_NVFP4_PROTECT_NONVIDEO=0
args=(--moe-backend flashinfer_cutedsl)
case "$1" in
    bf16) ;;
    mixed|nvfp4)
        args+=(--diffusion-quantization-config '{"moe":"nvfp4_per_token"}')
        if [[ "$1" == mixed ]]; then export MAGI2_NVFP4_PROTECT_NONVIDEO=1; fi
        ;;
    *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=6 VLLM_WORKER_MULTIPROC_METHOD=spawn
scratch=$(mktemp -d "${TMPDIR:-/tmp}/magi2-ep8.XXXXXXXX")
cleanup() {
    if [[ -n ${pid:-} ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
    fi
    rm -rf -- "$scratch"
}
trap cleanup EXIT
export HOME="$scratch"
export XDG_CACHE_HOME="$scratch/.cache" TRITON_CACHE_DIR="$scratch/triton" FLASHINFER_WORKSPACE_BASE="$scratch/flashinfer"
export TORCH_EXTENSIONS_DIR="$scratch/extensions" CUTE_DSL_CACHE_DIR="$scratch/cutedsl"
export VLLM_CACHE_ROOT="$scratch/vllm" VLLM_CONFIG_ROOT="$scratch/config"
mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TORCH_EXTENSIONS_DIR" "$CUTE_DSL_CACHE_DIR"
adapter="${3:-../../../vllm_omni/diffusion/models/magi2/layers/cuda}"
pipeline=$(python3 -B stage.py "$scratch/worker" "$adapter")
echo "Using $pipeline $1"
export PYTHONPATH="$scratch/worker:$PWD:${PYTHONPATH:-}"
export PORT
PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
vllm serve "${MODEL:-/model}" --omni --model-class-name "$pipeline" \
    --host 127.0.0.1 --port "$PORT" --num-gpus 8 --tensor-parallel-size 1 \
    --text-encoder-tp-size 8 --ulysses-degree 8 --ulysses-a2a-backend auto \
    --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
    --dtype bfloat16 --enforce-eager --max-num-seqs 1 --init-timeout 2400 --stage-init-timeout 1800 \
    "${args[@]}" > "$MAGI2_BENCH_OUT/service.log" 2>&1 &
pid=$!
until python3 -c 'import os,urllib.request as u; u.build_opener(u.ProxyHandler({})).open("http://127.0.0.1:"+os.environ["PORT"]+"/health", timeout=2).close()' 2>/dev/null; do
    kill -0 "$pid" || { tail -40 "$MAGI2_BENCH_OUT/service.log"; exit 1; }
    (( SECONDS < 2400 )) || exit 2
    sleep 3
done
echo "Startup took $SECONDS s"
python3 -u client.py
