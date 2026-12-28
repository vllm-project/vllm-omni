# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compatibility alias for ``vllm_omni.diffusion.module_residency``."""

from __future__ import annotations

import sys

from vllm_omni.diffusion import module_residency as _module_residency
from vllm_omni.diffusion.module_residency import (
    BoundedAllocatorCache,
    PinnedHostAllocationError,
    PinnedModuleStager,
    _move_module_to_packed_pinned_cpu,
    resolve_host_pin_memory,
)

__all__ = [
    "BoundedAllocatorCache",
    "PinnedHostAllocationError",
    "PinnedModuleStager",
    "_move_module_to_packed_pinned_cpu",
    "resolve_host_pin_memory",
]

sys.modules[__name__] = _module_residency
