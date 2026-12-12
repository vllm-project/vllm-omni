#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

revision=eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
sha256=282a76844fceecae60006b490df162b2fbc9e1e42cd27af8c2fc3248853ebf6b
python_path=$(command -v python3)
python_site=$("$python_path" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT

archive="$build_dir/sageattention.tar.gz"
curl -fsSL --retry 3 "https://codeload.github.com/thu-ml/SageAttention/tar.gz/$revision" -o "$archive"
printf '%s  %s\n' "$sha256" "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$build_dir"
source_dir="$build_dir/SageAttention-$revision"
sed -i '/^    if HAS_SM80 or HAS_SM86/,/^    if HAS_SM90:/{ /^    if HAS_SM90:/!d; }; s/-std=c++17/-std=c++20/g; s/--threads=8/--threads=2/g; s/"-g",/"-g0",/g' "$source_dir/setup.py"

CUDA_VISIBLE_DEVICES='' TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=2 EXT_PARALLEL=1 \
    CPATH="$python_site/nvidia/cu13/include:$python_site/nvidia/cusparselt/include${CPATH:+:$CPATH}" \
    LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}" \
    uv pip install --python "$python_path" --no-deps --no-build-isolation --no-cache \
    --reinstall-package sageattention "$source_dir"

CUDA_VISIBLE_DEVICES='' "$python_path" - <<'PY'
import torch
from sageattention._fused import quant_per_warp_int8_cuda
from sageattention._qattn_sm90 import qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf
from triton.experimental import gluon

if not all(callable(value) for value in (quant_per_warp_int8_cuda, qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf, gluon.jit)):
    raise SystemExit("LingBot SageAttention SM90 and Gluon symbols are unavailable")
PY
