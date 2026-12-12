# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ROCm kernel adapters for Vidu S3."""

from __future__ import annotations

from torch import Tensor


def rms_norm(values: Tensor, weight: Tensor, *, eps: float = 1e-6) -> Tensor:
    """Run aiter RMSNorm; FP32 requires a contiguous input (and thus a contiguous output)."""
    import aiter

    return aiter.rms_norm(values.contiguous(), weight, eps)
