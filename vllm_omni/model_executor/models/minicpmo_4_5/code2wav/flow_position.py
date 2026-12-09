# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse the frozen CosyVoice2 linear projection of sinusoidal positions."""

from __future__ import annotations

import weakref

import torch
from torch import nn
from torch.nn import functional as F


class FlowPositionLinear(nn.Linear):
    """Keep one centered projection per layer, shared by shorter centered slices."""

    def __init__(self, linear: nn.Linear, encoding: nn.Module):
        super().__init__(linear.in_features, linear.out_features, bias=False, device="meta")
        self.weight = linear.weight
        self._encoding = weakref.ref(encoding)
        self._projected = None
        self._source = None
        self._policy = None
        self.train(linear.training)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        encoding = self._encoding()
        table = getattr(encoding, "pe", None)
        if (
            self.training
            or torch.is_grad_enabled()
            or not positions.is_cuda
            or table is None
            or positions.ndim != 3
            or positions.shape[0] != 1
            or table.device != positions.device
            or table.dtype != positions.dtype
            or table.shape[-1] != positions.shape[-1]
            or not positions.is_contiguous()
            or not table.is_contiguous()
        ):
            return F.linear(positions, self.weight)
        width = positions.shape[1]
        start = (table.shape[1] - width) // 2
        if start < 0 or positions.data_ptr() != table.data_ptr() + start * table.stride(1) * table.element_size():
            return F.linear(positions, self.weight)

        policy = (
            self.weight.data_ptr(),
            None if self.weight.is_inference() else self.weight._version,
            None if table.is_inference() else table._version,
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
            torch.backends.cuda.matmul.allow_tf32,
            torch.get_float32_matmul_precision(),
        )
        cached = self._projected
        if cached is None:
            if torch.cuda.is_current_stream_capturing():
                return F.linear(positions, self.weight)
            # The cached tensor may be referenced by several captured graphs.
            # Keep one immutable allocation for the lifetime of this layer.
            size = min(table.shape[1], 2047)
            low = (table.shape[1] - size) // 2
            self._projected = cached = F.linear(table[:, low : low + size], self.weight)
            self._source = table
            self._policy = policy
        if table is not self._source or self._policy != policy or width > cached.shape[1]:
            return F.linear(positions, self.weight)
        low = (cached.shape[1] - width) // 2
        return cached[:, low : low + width]


def prepare_flow_positions(encoder: nn.Module) -> None:
    encoding = getattr(getattr(encoder, "embed", None), "pos_enc", None)
    if encoding is None:
        return
    for layers in (getattr(encoder, "encoders", ()), getattr(encoder, "up_encoders", ())):
        for layer in layers:
            attention = getattr(layer, "self_attn", None)
            linear = getattr(attention, "linear_pos", None)
            if type(linear) is nn.Linear and linear.bias is None:
                attention.linear_pos = FlowPositionLinear(linear, encoding)
