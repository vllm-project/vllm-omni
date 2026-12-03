#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

if ! command -v buildctl >/dev/null; then
  scratch=$(mktemp -d)
  trap 'rm -rf "$scratch"' EXIT
  curl -fsSL https://github.com/moby/buildkit/releases/download/v0.29.0/buildkit-v0.29.0.linux-arm64.tar.gz \
    -o "$scratch/buildkit.tar.gz"
  tar -xzf "$scratch/buildkit.tar.gz" -C "$scratch"
  export PATH="$scratch/bin:$PATH"
fi
if ! python3 -c 'import tomllib' 2>/dev/null; then
  python3 -m pip install tomli==2.4.1
fi
python3 .buildkite/npu/scripts/comparison_image.py
python3 .buildkite/npu/scripts/comparison_pipeline.py \
  --image-lock tests/dfx/perf/results/comparison-npu-image.json --upload
