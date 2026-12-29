#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -eu
minicpmo_deps=$(mktemp -d)
trap 'rm -rf -- "$minicpmo_deps"' EXIT
uv pip install --target "$minicpmo_deps" --no-deps 'minicpmo-utils==2.0.2'
minicpmo_vllm_dir=$(python3 -c 'from importlib.util import find_spec; print(find_spec("vllm").submodule_search_locations[0])')
if [ ! -f "$minicpmo_vllm_dir/model_executor/models/minicpmo5_5.py" ]; then
  curl -fsSL --retry 3 https://github.com/vllm-project/vllm/commit/d3e0270018e5f77054b3de951855007238176cd9.diff -o "$minicpmo_deps/model.diff"
  echo "ed3a937bbba99e42fc6986a6b85e544be125be0d88d8aa256d9f4a41f6beb41f  $minicpmo_deps/model.diff" | sha256sum -c -
  cp -a "$minicpmo_vllm_dir" "$minicpmo_deps/vllm"
  git -C "$minicpmo_deps" apply --include='vllm/model_executor/models/minicpm*.py' model.diff
fi
export PYTHONPATH="$minicpmo_deps${PYTHONPATH:+:$PYTHONPATH}"
