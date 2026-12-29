#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

deps=$(mktemp -d)
trap 'rm -rf -- "$deps"' EXIT
vllm_dir=$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')
if [[ ! -f "$vllm_dir/model_executor/models/minicpmo5_5.py" ]]; then
    revision=d3e0270018e5f77054b3de951855007238176cd9
    sha256=ed3a937bbba99e42fc6986a6b85e544be125be0d88d8aa256d9f4a41f6beb41f
    curl -fsSL --retry 3 "https://github.com/vllm-project/vllm/commit/$revision.diff" -o "$deps/model.diff"
    printf '%s  %s\n' "$sha256" "$deps/model.diff" | sha256sum -c -
    cp -a "$vllm_dir" "$deps/vllm"
    git -C "$deps" apply --include='vllm/model_executor/models/minicpm*.py' model.diff
fi

uv pip install --python "$(command -v python3)" --target "$deps" --no-deps 'minicpmo-utils==2.0.2'
PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}" "$@"
