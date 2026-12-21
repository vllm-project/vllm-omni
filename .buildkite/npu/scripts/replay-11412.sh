#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
revision=50e0e5cbed31bf7eb21a4cfdec17c6bb3eb26848
out="$PWD/lingbot-artifacts/npu-accuracy"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git init -q "$work"
cd "$work"
git -c http.version=HTTP/1.1 fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$revision"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$revision"
export PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}"
python -m tests.e2e.accuracy.lingbot_world.prepare capture \
    --profile tests/e2e/accuracy/lingbot_world/configs/npu.json \
    --output "$out" --record-only
