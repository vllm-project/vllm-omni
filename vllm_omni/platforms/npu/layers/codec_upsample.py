# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GEMM for a causal kernel of two strides with both output ends trimmed."""

import torch
from torch import nn


class TrimmedUpsampler(nn.Module):
    def __init__(self, op: nn.Module) -> None:
        super().__init__()
        self.conv = op.conv
        self.left_pad = op.left_pad
        self.right_pad = op.right_pad
        self.out_channels = self.conv.out_channels
        self.register_buffer("packed", None, persistent=False)
        self.register_buffer("packed_bias", None, persistent=False)
        conv = self.conv
        stride = conv.stride[0]
        if not (
            conv.groups == 1
            and conv.kernel_size == (2 * stride,)
            and op.left_pad == op.right_pad == stride
            and conv.padding == conv.output_padding == (0,)
            and conv.dilation == (1,)
            and conv.bias is not None
        ):
            raise ValueError(
                "Expected a dense, biased two-stride transposed convolution with one stride trimmed per side"
            )

    def pack_weights(self) -> None:
        conv = self.conv
        stride = conv.stride[0]
        a, b = conv.weight.detach().split(stride, dim=-1)
        self.packed = torch.cat([b, a]).transpose(1, 2).flatten(1).contiguous()
        self.packed_bias = conv.bias.detach().repeat(stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.packed is None or torch.is_grad_enabled() or x.shape[-1] < 2:
            raw = self.conv(x)
            return raw[..., self.left_pad : -self.right_pad].contiguous()
        b, c, t = x.shape
        x = x.transpose(1, 2)
        pairs = torch.cat([x[:, :-1], x[:, 1:]], -1).reshape(b * (t - 1), 2 * c)
        y = torch.addmm(self.packed_bias, pairs, self.packed)
        return y.view(b, -1, self.out_channels).transpose(1, 2).contiguous()
