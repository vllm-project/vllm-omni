#!/bin/bash
set -uo pipefail
here=$(dirname "$(readlink -f "$0")")
root=$(dirname "$here")
py="$root/moe-venv/bin/python"
out="$here/review"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/data/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
for key in moe-current moe-current-base; do
  cd "$root/$key"
  export PYTHONPATH="$PWD"
  "$py" "$here/gate.py" "$out/gate-$key.json" > "$out/gate-$key.log" 2>&1
  echo "gate-$key=$?"
done
cd "$root/moe-current"
export PYTHONPATH="$PWD"
mapfile -t nodes < "$here/focus-nodes"
opts=(-q -o addopts= -p no:cacheprovider --disable-warnings)
"$py" -m pytest "${opts[@]}" --junitxml="$out/focused.xml" "${nodes[@]}" > "$out/focused.log" 2>&1
echo "focused=$?"
"$py" -m pytest "${opts[@]}" --junitxml="$out/regression.xml" tests/config/test_omni_config.py tests/diffusion/diffusion_kv/test_initialization.py tests/diffusion/lora/test_lora_manager.py > "$out/regression.log" 2>&1
echo "regression=$?"
cd "$root/moe-current-base"
export PYTHONPATH="$PWD"
"$py" -m pytest "${opts[@]}" --junitxml="$out/regression-base-qkv.xml" tests/diffusion/lora/test_lora_manager.py -k hunyuan_image3_peft_qkv_forward > "$out/regression-base-qkv.log" 2>&1
echo "base-qkv=$?"
