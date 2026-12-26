#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

image_only=0
if [[ "${1:-}" == "--image-only" ]]; then
  image_only=1
fi

scratch=""
cleanup() {
  if [[ -n "${scratch}" ]]; then
    rm -rf "${scratch}"
  fi
}
trap cleanup EXIT

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
resume_download=(python3 "${repo}/docker/scripts/resume_download.py")

if ! command -v buildctl >/dev/null; then
  scratch=$(mktemp -d)
  "${resume_download[@]}" \
    --url https://github.com/moby/buildkit/releases/download/v0.29.0/buildkit-v0.29.0.linux-arm64.tar.gz \
    --output "${scratch}/buildkit.tar.gz"
  tar -xzf "${scratch}/buildkit.tar.gz" -C "${scratch}"
  export PATH="${scratch}/bin:${PATH}"
fi
if ! python3 -c 'import tomllib' 2>/dev/null; then
  python3 -m pip install tomli==2.4.1
fi
if ! command -v crane >/dev/null; then
  if [[ -z "${scratch}" ]]; then
    scratch=$(mktemp -d)
  fi
  crane_dir="${scratch}/bin"
  mkdir -p "${crane_dir}"
  "${resume_download[@]}" \
    --url https://github.com/google/go-containerregistry/releases/download/v0.20.6/go-containerregistry_Linux_arm64.tar.gz \
    --output "${crane_dir}/crane.tar.gz"
  tar -xzf "${crane_dir}/crane.tar.gz" -C "${crane_dir}" crane
  export PATH="${crane_dir}:${PATH}"
fi
python3 .buildkite/npu/scripts/comparison_image.py
if [[ "${image_only}" == 1 ]]; then
  # test-sglang-omni.yml names the image before the upstream SHA is known.
  # Copy the digest the A3 builder just pushed; do not change that recipe.
  # The reference is the JSON artifact from this job, not Buildkite meta-data.
  ref=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["image_reference"])' \
    tests/dfx/perf/results/comparison-npu-image.json)
  image=$(
    python3 -c 'import sys; sys.path.insert(0, ".buildkite/npu/scripts"); from comparison_image import IMAGE; print(IMAGE)'
  )
  alias="${image}:${BUILDKITE_COMMIT}-a3"
  export DOCKER_CONFIG="${DOCKER_CONFIG:-/home/user/.docker}"
  crane copy "${ref}" "${alias}"
  exit 0
fi
python3 .buildkite/npu/scripts/comparison_pipeline.py \
  --image-lock tests/dfx/perf/results/comparison-npu-image.json --upload
