#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

test_suite="${1:-all}"
test_cards="${2:-1}"
test_paths=(tests/diffusion tests/dfx tests/e2e tests/platforms
            tests/model_executor tests/entrypoints tests/engine
            tests/worker)

case "${test_cards}" in
    1|2) ;;
    *) echo "Unsupported XPU card count: ${test_cards}" >&2; exit 2 ;;
esac
case "${test_suite}" in
    all|core_model|advanced_model|omni|quantization) ;;
    *) echo "Unknown XPU_TEST_SUITE: ${test_suite}" >&2; exit 2 ;;
esac

cd /vllm-omni
pip install tblib==3.1.0
python -c 'import sys; import torch; count = torch.xpu.device_count(); print(f"Visible XPU devices: {count}"); sys.exit(count < int(sys.argv[1]))' "${test_cards}"

test_marker="xpu and (B60 or B70) and cards_${test_cards}"
test_args=("${test_paths[@]}" --ignore tests/e2e/offline_inference/test_cosyvoice3_expansion.py)
test_scope="${XPU_TEST_SCOPE:-pr}"
needs_core=0
needs_advanced=0
case "${test_suite}" in
    all)
        [ "${test_cards}" = 1 ] && needs_core=1
        [ "${test_scope}" = broad ] && needs_advanced=1
        ;;
    core_model|omni)
        [ "${test_cards}" = 1 ] && needs_core=1
        ;;
    advanced_model) needs_advanced=1 ;;
esac

if [ "${needs_core}" = 1 ] || [ "${needs_advanced}" = 1 ]; then
    needed=()
    if [ "${needs_core}" = 1 ]; then
        needed+=("tiny-random/Qwen-Image" "riverclouds/qwen_image_random"
                 "Qwen/Qwen2.5-Omni-3B" "Qwen/Qwen2.5-Omni-7B")
    fi
    if [ "${needs_advanced}" = 1 ]; then
        if [ "${test_cards}" = 1 ]; then
            needed+=("Qwen/Qwen3-TTS-12Hz-0.6B-Base"
                     "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
                     "Tongyi-MAI/Z-Image-Turbo"
                     "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
                     "mistralai/Voxtral-4B-TTS-2603")
        else
            needed+=("Tongyi-MAI/Z-Image-Turbo")
        fi
    fi
    timeout -k 30 "${XPU_PREFETCH_TIMEOUT:-45m}" python - "${needed[@]}" <<'PY'
import sys
import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

needed = sys.argv[1:]
failed = []
for repo in needed:
    try:
        snapshot_download(repo, local_files_only=True)
        continue
    except LocalEntryNotFoundError:
        pass
    print(f"checkpoint preflight: downloading {repo}", flush=True)
    start = time.monotonic()
    try:
        snapshot_download(repo)
    except Exception as exc:
        failed.append(f"{repo}: {type(exc).__name__}: {exc}")
        continue
    print(f"checkpoint preflight: {repo} done in "
          f"{time.monotonic() - start:.0f}s", flush=True)
if failed:
    raise SystemExit(
        "these checkpoints are neither in the mounted HF cache nor "
        "downloadable (HF_HUB_OFFLINE set, or no network/HF_TOKEN):\n  "
        + "\n  ".join(failed)
    )
print("checkpoint preflight ok:", ", ".join(needed))
PY
fi

rc=0

reap() {
    pkill -f StageEngineCoreProc || true
    pkill -f "VLLM::EngineCore" || true
    pkill -f "vllm_omni.*worker" || true
    sleep 5
    python - <<'PY' || true
import torch

free, total = torch.xpu.mem_get_info()
print(f"[K8s XPU] {free / 2**30:.2f} of {total / 2**30:.2f} GiB free")
PY
}

stage() {
    local name="$1" budget="$2"
    shift 2
    local t0=${SECONDS} code=0
    echo "--- :pytest: ${name}"
    timeout -k 30 "${budget}" pytest -v -s --durations=25 "$@" || code=$?
    if [ "${code}" = 0 ]; then
        echo "+++ PASS ${name} ($((SECONDS - t0))s)"
    else
        [ "${code}" = 5 ] && echo "ERROR: stage ${name} collected no tests" >&2
        echo "FAIL ${name} ($((SECONDS - t0))s, rc=${code})"
        rc=1
    fi
    reap
}

if [ "${test_cards}" = 1 ] && { [ "${test_suite}" = all ] || [ "${test_suite}" = core_model ]; }; then
    xpu_paths=()
    while IFS= read -r path; do
        [[ -z "${path}" || "${path}" = \#* ]] && continue
        if [ -f "${path}" ]; then
            xpu_paths+=("${path}")
        else
            echo "WARNING: ${path} no longer exists" >&2
        fi
    done < .buildkite/intel/xpu-path-tests.txt
    if [ "${#xpu_paths[@]}" -eq 0 ]; then
        echo "No XPU dispatch test paths found" >&2
        exit 1
    fi
    stage "xpu dispatch (no card)" 15m -n "${XPU_CPU_WORKERS:-8}" "${xpu_paths[@]}" \
        -m "core_model and cpu and not (cards_2 or cards_3 or cards_4 or cards_5 or cards_6 or cards_7 or cards_8)"
fi

if [ "${test_suite}" = all ] || [ "${test_suite}" = omni ]; then
    if [ "${test_cards}" = 1 ]; then
        stage "omni · 1 card" 13m "${test_args[@]}" \
            -m "omni and not advanced_model and not full_model and ${test_marker}" --run-level core_model
    elif [ "${test_suite}" = omni ]; then
        stage "omni · 2 cards" 10m "${test_args[@]}" \
            -m "omni and not advanced_model and not full_model and ${test_marker}" --run-level core_model
    fi
fi

if [ "${test_suite}" = all ] || [ "${test_suite}" = core_model ]; then
    if [ "${test_cards}" = 1 ]; then
        model_marker="core_model and not omni"
        stage_budget=28m
    else
        model_marker="(core_model or omni)"
        stage_budget=10m
    fi
    stage "core_model · ${test_cards} card(s)" "${stage_budget}" "${test_args[@]}" \
        -m "${model_marker} and not advanced_model and not full_model and ${test_marker}" --run-level core_model
fi

if [ "${test_cards}" = 1 ] && { [ "${test_suite}" = all ] || [ "${test_suite}" = quantization ]; }; then
    stage "mxfp8 config" 2m tests/diffusion/quantization/test_mxfp8_config.py
elif [ "${test_suite}" = quantization ]; then
    echo "Quantization config tests require the single-card lane" >&2
    exit 2
fi

if [ "${needs_advanced}" = 1 ]; then
    advanced_budget=20m
    if [ "${test_cards}" = 2 ]; then
        advanced_budget=15m
        test_args+=(--ignore tests/entrypoints/test_omni_sleep_mode_xpu.py)
    fi
    stage "advanced_model · ${test_cards} card(s)" "${advanced_budget}" \
        "${test_args[@]}" -m "advanced_model and not full_model and ${test_marker}" \
        --run-level advanced_model
fi

exit "${rc}"
