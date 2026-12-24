# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU helpers for VDN-H3."""

from __future__ import annotations

import torch

DEFAULT_INVERSE_ITERATIONS = 16


def newton_schulz_inverse(matrix: torch.Tensor, iterations: int = DEFAULT_INVERSE_ITERATIONS) -> torch.Tensor:
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    inf_norm = matrix.abs().sum(-1).amax(-1, keepdim=True).unsqueeze(-1)
    frob_norm = torch.linalg.matrix_norm(matrix, ord="fro", keepdim=True)
    scale = torch.minimum(inf_norm, frob_norm).clamp_min(1.0)
    x = (2.0 / (1.0 + scale)) * eye
    two_i = 2.0 * eye
    for _ in range(iterations):
        x = x @ (two_i - matrix @ x)
    return 0.5 * (x + x.transpose(-1, -2))


def delta_factors_npu(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: torch.Tensor,
    *,
    iterations: int = DEFAULT_INVERSE_ITERATIONS,
) -> tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    inverse = newton_schulz_inverse(a + eye, iterations)
    return alpha.unsqueeze(-1) * inverse, b @ inverse


def bsnd_attention_npu(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        head_num=query.shape[2],
        input_layout="BSND",
        scale=float(softmax_scale),
        keep_prob=1.0,
    )[0]
