#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# Stage the pinned upstream MiniCPM-o 5.5 vLLM model backport into a job-local
# import directory (default: /opt/minicpmo-5-5) so non-5.5 jobs keep the
# unmodified pinned vLLM 0.36.0 package.
#
# Scope note: this intentionally applies only vllm/model_executor/models/minicpm*.py
# and omits upstream renderer/config patches (vllm/renderers/minicpmo5_5.py,
# vllm/model_executor/models/config.py). vLLM-Omni routes MiniCPM-o 5.5 through
# resolve_minicpmo_5_5_pipeline for the current turn and duplex CI workloads;
# future online chat tests with interleaved video/audio may need those modules
# or a newer vLLM release.

set -euo pipefail

target=${1:-/opt/minicpmo-5-5}
commit=d3e0270018e5f77054b3de951855007238176cd9
sha256=ed3a937bbba99e42fc6986a6b85e544be125be0d88d8aa256d9f4a41f6beb41f
diff_url="https://github.com/vllm-project/vllm/commit/${commit}.diff"

mkdir -p "$target"

vllm_dir=$(
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c \
        'from importlib.util import find_spec; print(find_spec("vllm").submodule_search_locations[0])'
)
if [ -f "$vllm_dir/model_executor/models/minicpmo5_5.py" ]; then
    exit 0
fi

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
diff_file="$workdir/model.diff"

if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 "$diff_url" -o "$diff_file"
else
    python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
        "$diff_url" "$diff_file"
fi
echo "${sha256}  ${diff_file}" | sha256sum -c -

rm -rf "${target:?}/vllm"
cp -as "$vllm_dir" "$target/vllm"
cp --remove-destination "$vllm_dir"/model_executor/models/minicpm*.py "$target/vllm/model_executor/models/"
(
    cd "$target" || exit 1
    git apply --include='vllm/model_executor/models/minicpm*.py' "$diff_file"
)
