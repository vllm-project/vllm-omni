# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared group-128 symmetric INT8 Marlin linear weight wrapper for self-drafters."""

from __future__ import annotations

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_make_empty,
    marlin_make_workspace_new,
    marlin_pad_qweight,
    marlin_pad_scales,
    marlin_padded_nk,
    marlin_permute_scales,
)
from vllm.scalar_type import scalar_types

_MARLIN_GROUP_SIZE = 128


class Int8DraftLinear(QuantizeMethodBase):
    """On-the-fly group-128 symmetric INT8 Marlin linear weight for self-drafting."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        if weight.ndim != 2 or weight.shape[1] % _MARLIN_GROUP_SIZE != 0:
            raise ValueError(
                f"INT8 drafter requires 2-D weights with K divisible by {_MARLIN_GROUP_SIZE}, "
                f"got shape={tuple(weight.shape)}"
            )
        self.n, self.k = int(weight.shape[0]), int(weight.shape[1])
        groups = weight.detach().float().view(self.n, -1, _MARLIN_GROUP_SIZE)
        scale = (groups.abs().amax(-1) / 127.0).clamp_min(1e-12).to(torch.bfloat16)
        codes = (groups / scale.float().unsqueeze(-1)).round().clamp_(-127, 127)
        words = (codes.view(self.n, self.k).T.contiguous().to(torch.int32) + 128).view(-1, 4, self.n)
        packed = words[:, 0] | (words[:, 1] << 8) | (words[:, 2] << 16) | (words[:, 3] << 24)
        padded_n, padded_k = marlin_padded_nk(self.n, self.k, _MARLIN_GROUP_SIZE)
        packed = marlin_pad_qweight(packed, self.n, self.k, padded_n, padded_k)
        self.weight = ops.gptq_marlin_repack(packed, size_k=padded_k, size_n=padded_n, num_bits=8)
        padded_scale = marlin_pad_scales(scale.T.contiguous(), self.n, self.k, padded_n, padded_k, _MARLIN_GROUP_SIZE)
        self.scale = marlin_permute_scales(
            padded_scale, size_k=padded_k, size_n=padded_n, group_size=_MARLIN_GROUP_SIZE
        )
        self.zero = marlin_make_empty(weight.device)
        self.workspace = marlin_make_workspace_new(weight.device, max_blocks_per_sm=4)

    def create_weights(self, layer: torch.nn.Module, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("Int8DraftLinear wraps already materialized BF16 target weights")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_gptq_marlin_linear(
            x,
            self.weight,
            self.scale,
            self.zero,
            self.workspace,
            scalar_types.uint8b128,
            self.n,
            self.k,
            bias,
        )
