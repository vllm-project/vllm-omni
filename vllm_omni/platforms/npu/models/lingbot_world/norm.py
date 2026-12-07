# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend kernels for LingBot Q/K projection normalization."""

import torch


def projection_rms_norm(value: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize the full Q or K projection before splitting attention heads."""
    import torch_npu

    output, _ = torch_npu.npu_rms_norm(value, weight, epsilon=eps)
    return output
