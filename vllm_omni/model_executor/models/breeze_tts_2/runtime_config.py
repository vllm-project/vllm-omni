# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Process-local runtime configuration for Breeze-TTS-2."""

import os


def resolve_npu_greedy_graph(*, is_npu: bool, enforce_eager: bool) -> bool:
    """Resolve the experimental greedy graph opt-in at model initialization."""
    return is_npu and enforce_eager and os.getenv("VLLM_OMNI_BREEZE_NPU_GREEDY_GRAPH") == "1"
