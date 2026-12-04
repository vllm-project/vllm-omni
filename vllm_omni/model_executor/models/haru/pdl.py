# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Capability probe for SM90+/SM120 Programmatic Dependent Launch (PDL) intrinsics."""

from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def is_pdl_supported() -> bool:
    """Return True iff the active CUDA device and Triton build support SM90+ PDL intrinsics."""
    if not torch.cuda.is_available():
        return False
    try:
        from vllm.platforms import current_platform
        from vllm.triton_utils import tl

        if not current_platform.is_cuda() or not current_platform.is_arch_support_pdl():
            return False
        cuda_extra = getattr(getattr(tl, "extra", None), "cuda", None)
        return hasattr(cuda_extra, "gdc_wait") and hasattr(cuda_extra, "gdc_launch_dependents")
    except (ImportError, AttributeError, RuntimeError):
        return False
