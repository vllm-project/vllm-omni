#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
revision=50e0e5cbed31bf7eb21a4cfdec17c6bb3eb26848
out="$PWD/lingbot-artifacts/npu-accuracy"
builder="$PWD/.buildkite/npu/scripts/build-npu-image.sh"
source_repo=https://github.com/vllm-project/vllm-omni.git
if git cat-file -e "$revision^{commit}" 2>/dev/null; then
    source_repo=$PWD
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git init -q "$work"
cd "$work"
git -c http.version=HTTP/1.1 fetch --depth=1 "$source_repo" "$revision"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$revision"
if [[ ${1:-} == build ]]; then
    # Resolve v0.33.0 to the exact base recorded in the original A2 build log.
    digest=sha256:4a666fd818058c26ce445fa890e31ba781d0d43c721631b0d43e2eb550fbef99
    sed -i "/^FROM /s/$/@$digest/" docker/Dockerfile.npu.ci
    bash "$builder" Dockerfile.npu.ci "$VLLM_IMAGE_TAG"
    exit 0
fi
export PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}"
python -m tests.e2e.accuracy.lingbot_world.prepare capture \
    --profile tests/e2e/accuracy/lingbot_world/configs/npu.json \
    --output "$out" --record-only
