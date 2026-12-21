#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Build all four pure 16-bit dense Ascend C / CCE shared libraries for
# MiniMax-H3-Image on Ascend A3 (dav-2201):
#   1. libminimax_h3_a3_attn.so  (BF16-QK + FP16-PV / BF16-ALL / FP16 Wide FlashAttention)
#   2. libminimax_h3_a3_fc1.so   (Dual-256KiB Bank-Clean 224x144 Split-W4 FC1-SwiGLU)
#   3. libminimax_h3_a3_mc2.so   (Cross-Process SIO IPC MC2 OutProj, FC2 & P2P Reduce)
#   4. libminimax_h3_a3_vae.so   (20-AIC 24-layer 4K ViT-VAE pure FRACTAL_NZ decoder)
#
# Usage:
#   bash build.sh [--output-dir /path/to/out] [--target all|attn|fc1|mc2|vae]
#
# All output libraries are pure C-ABI (zero libpython/libtorch/libhccl/RPATH),
# unstripped to preserve .aicore_binary, and reproducible with zero host path leaks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSRC_DIR="${SCRIPT_DIR}/csrc"
OUT_DIR="${VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR:-${SCRIPT_DIR}}"
TARGET="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-dir|-o)
            OUT_DIR="$2"
            shift 2
            ;;
        --target|-t)
            TARGET="$2"
            shift 2
            ;;
        --help|-h)
            sed -n '1,18p' "$0"
            exit 0
            ;;
        *)
            echo "[minimax_h3_a3] Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

mkdir -p "${OUT_DIR}"

CANN_HOME="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-}}"
if [[ -z "${CANN_HOME}" ]]; then
    for cand in \
        "/usr/local/Ascend/cann-9.1.0" \
        "/usr/local/Ascend/cann-9.2.1" \
        "/usr/local/Ascend/ascend-toolkit/latest"; do
        if [[ -d "${cand}" ]]; then
            CANN_HOME="${cand}"
            break
        fi
    done
fi

if [[ -z "${CANN_HOME}" || ! -d "${CANN_HOME}" ]]; then
    echo "[minimax_h3_a3] ERROR: Ascend CANN toolkit not found. Set ASCEND_TOOLKIT_HOME." >&2
    exit 1
fi

BISHENG="${BISHENG:-}"
if [[ -z "${BISHENG}" ]]; then
    for cand in \
        "${CANN_HOME}/bin/bisheng" \
        "${CANN_HOME}/aarch64-linux/bin/bisheng" \
        "${CANN_HOME}/aarch64-linux/ccec_compiler/bin/bisheng" \
        "$(command -v bisheng 2>/dev/null || true)"; do
        if [[ -n "${cand}" && -x "${cand}" ]]; then
            BISHENG="${cand}"
            break
        fi
    done
fi

if [[ -z "${BISHENG}" || ! -x "${BISHENG}" ]]; then
    echo "[minimax_h3_a3] ERROR: bisheng compiler not found under ${CANN_HOME}." >&2
    exit 1
fi

CANN_INC="${CANN_HOME}/include"
[[ -d "${CANN_INC}" ]] || CANN_INC="${CANN_HOME}/aarch64-linux/include"
CANN_LIB="${CANN_HOME}/lib64"
[[ -d "${CANN_LIB}" ]] || CANN_LIB="${CANN_HOME}/aarch64-linux/lib64"

TIKCFW_DIR=""
for cand in \
    "${CANN_HOME}/aarch64-linux/tikcpp/tikcfw" \
    "${CANN_HOME}/compiler/tikcpp/tikcfw" \
    "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/tikcpp/tikcfw"; do
    if [[ -d "${cand}" ]]; then
        TIKCFW_DIR="${cand}"
        break
    fi
done

MAP_FLAGS=(
    "-fdebug-prefix-map=${SCRIPT_DIR}=."
    "-ffile-prefix-map=${SCRIPT_DIR}=."
    "-fmacro-prefix-map=${SCRIPT_DIR}=."
    "-fdebug-prefix-map=${CSRC_DIR}=csrc"
    "-ffile-prefix-map=${CSRC_DIR}=csrc"
    "-fmacro-prefix-map=${CSRC_DIR}=csrc"
)

audit_so() {
    local so_path="$1"
    local name
    name="$(basename "${so_path}")"
    if ! readelf -SW "${so_path}" | grep -q '\.aicore_binary'; then
        echo "[minimax_h3_a3] ERROR: .aicore_binary section missing in ${name}" >&2
        exit 1
    fi
    if readelf -d "${so_path}" | grep -qiE 'RPATH|RUNPATH'; then
        echo "[minimax_h3_a3] ERROR: RPATH/RUNPATH detected in ${name}" >&2
        exit 1
    fi
    if readelf -d "${so_path}" | grep -qiE 'libhccl|libpython|libtorch'; then
        echo "[minimax_h3_a3] ERROR: forbidden NEEDED dependency in ${name}" >&2
        exit 1
    fi
    if strings "${so_path}" | grep -qE '/user/|/home/|/root/'; then
        echo "[minimax_h3_a3] ERROR: host path leak detected in ${name}" >&2
        strings "${so_path}" | grep -E '/user/|/home/|/root/' | head -n 10 >&2
        exit 1
    fi
    echo "[minimax_h3_a3] PASS audit: ${name} ($(du -h "${so_path}" | cut -f1))"
}

build_attn() {
    local out="${OUT_DIR}/libminimax_h3_a3_attn.so"
    local tmp="${out}.tmp"
    echo "[minimax_h3_a3] Building $(basename "${out}") ..."
    "${BISHENG}" -x asc --npu-arch=dav-2201 -O3 -std=c++17 -fPIC -shared \
        "${MAP_FLAGS[@]}" \
        -I"${CSRC_DIR}/attn" -I"${CANN_INC}" \
        -L"${CANN_LIB}" -lruntime -lascendcl \
        "${CSRC_DIR}/attn/flash_attn_kernel.cce" \
        -o "${tmp}"
    audit_so "${tmp}"
    mv -f "${tmp}" "${out}"
}

build_fc1() {
    local out="${OUT_DIR}/libminimax_h3_a3_fc1.so"
    local tmp="${out}.tmp"
    echo "[minimax_h3_a3] Building $(basename "${out}") ..."
    "${BISHENG}" -x asc --npu-arch=dav-2201 -O3 -std=c++17 -fPIC -shared \
        "${MAP_FLAGS[@]}" \
        -I"${CSRC_DIR}/include" -I"${CANN_INC}" \
        -L"${CANN_LIB}" -lruntime -lascendcl \
        "${CSRC_DIR}/fc1/weight_pack.cce" \
        "${CSRC_DIR}/fc1/fc1_swiglu_kernel.cce" \
        -o "${tmp}"
    audit_so "${tmp}"
    mv -f "${tmp}" "${out}"
}

build_mc2() {
    local out="${OUT_DIR}/libminimax_h3_a3_mc2.so"
    local tmp="${out}.tmp"
    echo "[minimax_h3_a3] Building $(basename "${out}") ..."
    "${BISHENG}" -x asc --npu-arch=dav-2201 -O3 -std=c++17 -fPIC -shared \
        "${MAP_FLAGS[@]}" \
        -I"${CSRC_DIR}/mc2" -I"${CSRC_DIR}/include" -I"${CANN_INC}" \
        -L"${CANN_LIB}" -lruntime -lascendcl \
        "${CSRC_DIR}/mc2/p2p_reduce_kernel.cce" \
        "${CSRC_DIR}/mc2/mc2_gemm_kernel.cce" \
        "${CSRC_DIR}/mc2/fc2_kernel.cce" \
        "${CSRC_DIR}/mc2/sio_ipc_ctx.cpp" \
        "${CSRC_DIR}/mc2/mc2_binding.cpp" \
        -o "${tmp}"
    audit_so "${tmp}"
    mv -f "${tmp}" "${out}"
}

build_vae() {
    local out="${OUT_DIR}/libminimax_h3_a3_vae.so"
    local tmp="${out}.tmp"
    if [[ -z "${TIKCFW_DIR}" ]]; then
        echo "[minimax_h3_a3] ERROR: tikcfw headers not found under ${CANN_HOME}." >&2
        exit 1
    fi
    echo "[minimax_h3_a3] Building $(basename "${out}") ..."
    "${BISHENG}" --npu-arch=dav-2201 -x asc -O3 -std=c++17 -fPIC -shared \
        "${MAP_FLAGS[@]}" \
        -I"${CSRC_DIR}/vae" \
        -I"${CANN_INC}" \
        -I"${TIKCFW_DIR}" \
        -I"${TIKCFW_DIR}/impl" \
        -I"${TIKCFW_DIR}/interface" \
        -L"${CANN_LIB}" -lruntime -lascendcl \
        "${CSRC_DIR}/vae/vae_kernels.cpp" \
        -o "${tmp}"
    audit_so "${tmp}"
    mv -f "${tmp}" "${out}"
}

echo "[minimax_h3_a3] CANN_HOME=${CANN_HOME}"
echo "[minimax_h3_a3] BISHENG=${BISHENG}"
echo "[minimax_h3_a3] OUT_DIR=${OUT_DIR}"

case "${TARGET}" in
    all)
        build_attn
        build_fc1
        build_mc2
        build_vae
        ;;
    attn) build_attn ;;
    fc1)  build_fc1 ;;
    mc2)  build_mc2 ;;
    vae)  build_vae ;;
    *)
        echo "[minimax_h3_a3] ERROR: unknown target '${TARGET}' (expected all|attn|fc1|mc2|vae)" >&2
        exit 1
        ;;
esac

echo "[minimax_h3_a3] Build complete in ${OUT_DIR}."
