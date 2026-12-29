# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional FlashInfer local expert bank for MAGI-2 workers."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from ...modeling import Magi2MultiHeadMoE


def require_flashinfer():
    try:
        from flashinfer.fused_moe.multi_head_latent_moe import (
            multi_head_latent_moe,
            prepare_multi_head_latent_moe_weights,
        )
    except ImportError as exc:
        raise ImportError(
            "MAGI-2 online MoE requires FlashInfer with the multi_head_latent_moe API and CuTe DSL"
        ) from exc
    return prepare_multi_head_latent_moe_weights, multi_head_latent_moe


class FlashInferExperts(nn.Module):
    """Keep the prepared tensors as module buffers, without a second checkpoint layout."""

    def __init__(self, bank: Magi2MultiHeadMoE, precision: str, *, device: torch.device | None = None) -> None:
        super().__init__()
        if bank.local_heads not in (2, 4, 8, 16) or bank.head_start + bank.local_heads > bank.head_stop:
            raise ValueError("FlashInfer MAGI-2 requires complete pairs of heads")
        self.pairs = nn.ModuleList(
            _ExpertPair(bank, precision, first, device) for first in range(0, bank.local_heads, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.pairs) == 1:
            return self.pairs[0](x)
        return torch.cat([pair(chunk) for pair, chunk in zip(self.pairs, x.split(2, dim=1), strict=True)], dim=1)


class _ExpertPair(nn.Module):
    """Pack two adjacent heads at a time to limit GPU staging memory."""

    def __init__(self, bank: Magi2MultiHeadMoE, precision: str, first: int, device: torch.device | None) -> None:
        super().__init__()
        prepare, self._run = require_flashinfer()
        if bank.W_gate_up.dtype != torch.bfloat16 or bank.W_down.dtype != torch.bfloat16:
            raise ValueError("FlashInfer MAGI-2 experts require BF16 weights")
        begin = first * bank.num_experts
        local = slice(begin, begin + 2 * bank.num_experts)
        start = bank.head_start * bank.num_experts + begin
        rows = slice(start, start + 2 * bank.num_experts)
        storage = bank.router.weight.device
        device = device or storage
        gate, up = bank.W_gate_up.detach()[local].to(device).chunk(2, dim=1)
        down = bank.W_down.detach()[local].to(device)
        router = bank.router.weight.detach()[rows].view(2, bank.num_experts, bank.d_head)
        packed = prepare(gate.mT, up.mT, down.mT, router.to(device), quantization=precision)
        self.packed = packed
        self.top_k = bank.top_k
        self.route_scale = bank.route_scale
        self.register_buffer("bias", bank.router.expert_bias[rows].view(2, -1).clone(), persistent=False)
        self.register_buffer("router3", packed.router3, persistent=False)
        self._names = tuple(f"expert_{i}" for i in range(len(packed.experts)))
        for name, weight in zip(self._names, packed.experts):
            self.register_buffer(name, weight, persistent=False)
        if precision == "nvfp4" and bank.local_heads > 2:
            # The last expert buffer is one FP32 gate bound. Layer offload
            # flattens buffers by dtype. Align the following pair to 16 bytes.
            self.register_buffer("_padding", packed.experts[-1].new_zeros(3), persistent=False)
        if storage != device:
            self.to(storage)

    def _apply(self, fn, recurse: bool = True):
        applied = super()._apply(fn, recurse=recurse)
        experts = tuple(getattr(self, name) for name in self._names)
        self.packed = replace(self.packed, router3=self.router3, experts=experts)
        return applied

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x.contiguous(), self.packed, self.bias, top_k=self.top_k, route_scale=self.route_scale)
