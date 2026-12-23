#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=$(cd -- "$script_dir/../../.." && pwd)
work_dir=$(mktemp -d)
trap 'rm -rf -- "$work_dir"' EXIT
cd -- "$work_dir"

export VLLM_OMNI_TARGET_DEVICE=sail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$source_dir"
export OMP_NUM_THREADS=4

# Resolve Omni dependencies in the disposable pod while retaining the SDK's native stack.
python - <<'PY' > sdk-constraints.txt
from importlib.metadata import PackageNotFoundError, version

for name in ("vllm", "vllm-sail", "torch", "torchvision", "torchaudio", "torchao", "triton", "flash-attn", "flash-attn-3", "numpy"):
    try:
        installed = version(name)
    except PackageNotFoundError:
        continue
    print(f"{name}=={installed}")
PY
python -m pip install 'setuptools>=77.0.3,<81.0.0' 'setuptools-scm>=8.0' wheel
python -m pip install --constraint sdk-constraints.txt --requirement "$source_dir/requirements/sail.txt"
python -m pip wheel --no-deps --no-build-isolation --wheel-dir wheels "$source_dir"
wheels=(wheels/vllm_omni-*.whl)
if [[ ${#wheels[@]} != 1 || ! -f ${wheels[0]} ]]; then
    echo 'Expected exactly one vLLM-Omni wheel.' >&2
    exit 1
fi
python -m pip install --no-deps --target "$work_dir/installed" "${wheels[0]}"
export PYTHONPATH="$work_dir/installed:$script_dir${PYTHONPATH:+:$PYTHONPATH}"

model_dir=${1:-}
if [[ -z "$model_dir" ]]; then
    model_dir=$(python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download("tiny-random/Qwen-Image", revision="52f4097cd59880343f4ebb6c564010ca413718d2"))
PY
    )
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# With device-node isolation and no preconfigured mask, these are pod-local ordinals.
visible_devices=${CUDA_VISIBLE_DEVICES:-0,1}
CUDA_VISIBLE_DEVICES=${visible_devices%%,*} python -u "$script_dir/smoke.py" run "$model_dir" "$work_dir/installed" 1
for backend in FLASH_ATTN TORCH_SDPA; do
    CUDA_VISIBLE_DEVICES="$visible_devices" PPU_SMOKE_TRACE_RING=1 \
        python -u "$script_dir/smoke.py" run "$model_dir" "$work_dir/installed" 2 --backend "$backend" \
        | tee "$backend.log"
done

python "$script_dir/smoke.py" compare
