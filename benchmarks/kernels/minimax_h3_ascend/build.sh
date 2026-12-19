#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a=${ASCEND_HOME_PATH:?Source the CANN developer environment first}
inc=${CATLASS_INCLUDE:?Set CATLASS_INCLUDE to the CATLASS include directory}
test -r "$inc/catlass/catlass.hpp"
bisheng -xasc -std=c++17 -O3 -fPIC --npu-arch=dav-2201 -DCATLASS_ARCH=2201 \
    -D_GLIBCXX_USE_CXX11_ABI=1 -Wno-macro-redefined -Wno-ignored-attributes -Wno-unused-value \
    -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-dcci-insert-for-scalar=false \
    -I"$inc" -I"$a/include" -I"$a/include/aclnn" "$here/fc1_swiglu.cpp" -shared \
    -L"$a/lib64" -lascendc_runtime -lruntime -lascendcl -ldl -o "$here/fc1_swiglu.so"
