# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend fused attention for dense BNSD tensors."""

from torch import Tensor


def fused_attention_bnsd(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Run unmasked BNSD attention with the Ascend fused operator."""
    import torch_npu

    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[1],
        "BNSD",
        scale=query.shape[-1] ** -0.5,
        pre_tockens=2147483647,
        next_tockens=2147483647,
    )[0]
