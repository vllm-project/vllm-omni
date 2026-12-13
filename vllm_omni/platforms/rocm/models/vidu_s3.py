# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ROCm kernel adapters for Vidu S3."""

from __future__ import annotations

import functools

import torch
from torch import Tensor


def supports_rms_norm(values: Tensor) -> bool:
    """aiter RMSNorm is bit-identical to ``F.rms_norm`` only where measured: gfx942 with aiter available."""
    return values.is_cuda and _gfx942_with_aiter(values.device.index or 0)


@functools.cache
def _gfx942_with_aiter(device_index: int) -> bool:
    from vllm._aiter_ops import is_aiter_found_and_supported

    return is_aiter_found_and_supported() and torch.cuda.get_device_capability(device_index) == (9, 4)


def rms_norm(values: Tensor, weight: Tensor, *, eps: float = 1e-6) -> Tensor:
    """Run aiter RMSNorm; FP32 requires a contiguous input (and thus a contiguous output)."""
    import aiter

    return aiter.rms_norm(values.contiguous(), weight, eps)
