#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Optional: rebuild the saved MuJoCo 2.3.7 wheel, without downloading dependencies.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
artifacts="${COSMOS3_ENV_ARTIFACTS:-$root/.cosmos3-env}"
python="${VLLM_PYTHON:-$root/.venv/bin/python}"
work="${COSMOS3_MUJOCO_BUILD_DIR:-$artifacts/build-mujoco}"
[[ ! -e "$work" ]] || { echo "Choose a new COSMOS3_MUJOCO_BUILD_DIR" >&2; exit 2; }
mkdir -p "$work/python" "$work/deps" "$work/native"
tar -xzf "$artifacts/sources/mujoco-2.3.7-python.tar.gz" -C "$work/python"
tar -xzf "$artifacts/sources/mujoco-2.3.7-deps.tar.gz" -C "$work/deps"
tar -xzf "$artifacts/sources/mujoco-2.3.7-native.tar.gz" -C "$work/native"
export MUJOCO_PATH="$work/native" MUJOCO_PLUGIN_PATH="$work/native/plugin"
# Disabling IPO avoids GCC LTO objects being linked into empty extension modules
# by this image's LLVM linker. It does not change MuJoCo physics or rendering.
export MUJOCO_CMAKE_ARGS="-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF -DSUPPORTS_LLD=OFF -DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=$work/deps/abseil-cpp-src -DFETCHCONTENT_SOURCE_DIR_EIGEN=$work/deps/eigen-src -DFETCHCONTENT_SOURCE_DIR_GLFW3=$work/deps/glfw3-src -DFETCHCONTENT_SOURCE_DIR_PYBIND11=$work/deps/pybind11-src"
# The upstream 2.3.7 build hardcodes os.cpu_count(); limit only its build jobs.
sed -i "s/f'-j{os.cpu_count()}'/'-j4'/" "$work/python/setup.py"
"$python" -m pip wheel --no-deps --no-build-isolation --wheel-dir "$work/wheels" "$work/python"
echo "Rebuilt wheel: $work/wheels"
