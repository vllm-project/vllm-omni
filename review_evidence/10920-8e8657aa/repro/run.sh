#!/bin/bash
set -eo pipefail
here=$(dirname "$(readlink -f "$0")")
root=$(dirname "$here")
out="$here/run_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
echo "$out" > "$here/latest"
export HUNYUAN_IMAGE3_MODEL=/data/models/hub/models--tencent--HunyuanImage-3.0-Instruct/snapshots/2ec2c78bee7d4b94157341fba86c4c2c7b1858b2
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$(mktemp -d /tmp/pr10920-8e8657aa-triton-XXXXXXXX)
exec >> "$out/summary.log" 2>&1
echo "UTC=$(date -u -Iseconds) devices=$CUDA_VISIBLE_DEVICES"
[[ $(git -C "$root/moe-current" rev-parse HEAD) == 8e8657aa7267fd9cf203a2f8c6165e8892a60cde ]]
[[ $(git -C "$root/moe-current-base" rev-parse HEAD) == da386ddd4ff305a6338dbe070acd82c567bf4268 ]]
rc=0
cd "$root/moe-current"
export PYTHONPATH="$PWD"
if "$root/moe-venv/bin/python" -m pytest -q -o addopts= -p no:cacheprovider --disable-warnings --junitxml="$out/gpu-unit.xml" tests/diffusion/lora/test_lora_manager.py -k hunyuan_image3_peft_qkv_forward > "$out/gpu-unit.log" 2>&1; then
  echo "PASS CUDA QKV tests"
else
  echo "FAIL CUDA QKV tests"; tail -20 "$out/gpu-unit.log"; rc=1
fi
for arm in candidate-opt-in upstream-default candidate-default upstream-repeat; do
  case "$arm" in upstream-*) src="$root/moe-current-base";; *) src="$root/moe-current";; esac
  cd "$src"; export PYTHONPATH="$src"
  echo "$(date -u -Iseconds) start $arm $(git rev-parse HEAD)"
  if "$root/moe-venv/bin/python" -u "$here/arm.py" "$arm" "$out/$arm" > "$out/$arm.log" 2>&1; then
    echo "PASS $arm"
  else
    echo "FAIL $arm"; tail -35 "$out/$arm.log"; rc=1
  fi
done
"$root/moe-venv/bin/python" "$here/compare.py" "$out" || rc=1
echo "exit=$rc"; exit $rc
