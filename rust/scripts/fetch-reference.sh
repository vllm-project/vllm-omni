#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail
dest=${1:?pass a new directory for the Python reference}
pin=1729151118ce95b3afc69bbd3cee8d4f0759d5b9
mkdir -- "$dest"
git -C "$dest" init -q
git -C "$dest" fetch --quiet --depth 1 --filter=blob:none https://github.com/vllm-project/vllm-omni.git "$pin"
git -C "$dest" sparse-checkout set --no-cone \
    '/vllm_omni/distributed/omni_coordinator/' '/vllm_omni/engine/stage_pool.py' \
    '/vllm_omni/engine/orchestrator.py'
git -C "$dest" checkout -q --detach "$pin"
