#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Compile libh3mod.so for Ascend A3 (dav-c220-vec) using bisheng/ccec.
# One shared library per translation unit: kernel_operator.h defines g_tilingKey in
# every TU, so linking two kernel sources together fails with a duplicate symbol.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${ASCEND_TOOLKIT_HOME:-}" ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
  set -u
fi

T="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
BISHENG="${BISHENG:-$(command -v bisheng || echo "${T}/../../cann-9.2.1/bin/bisheng")}"
if [[ ! -x "${BISHENG}" ]]; then
  echo "BUILD_FAIL no bisheng found at ${BISHENG}" >&2
  exit 1
fi

SRC="${1:-${SCRIPT_DIR}/h3_mod.cpp}"
OUT="${2:-${SCRIPT_DIR}/libh3mod.so}"
read -r -a DEFS_ARR <<< "${H3_DEFS:--DH3_SCALAR_MEAN}"

cd "$(dirname "${SRC}")"
if "${BISHENG}" -xcce -O2 -std=c++17 --cce-aicore-arch=dav-c220-vec -fPIC -shared "${DEFS_ARR[@]}" \
  -I"${T}/compiler/tikcpp/tikcfw" \
  -I"${T}/compiler/tikcpp/tikcfw/impl" \
  -I"${T}/compiler/tikcpp/tikcfw/interface" \
  -I"${T}/include" \
  "${SRC}" -o "${OUT}" -L"${T}/lib64" -lruntime -lascendcl 2>build.err; then
  echo "BUILD_OK ${OUT}"
else
  echo "BUILD_FAIL" >&2
  grep -m6 -E "error:" build.err >&2 || true
  exit 1
fi

nm -D "${OUT}" | grep " T .*_launch"
