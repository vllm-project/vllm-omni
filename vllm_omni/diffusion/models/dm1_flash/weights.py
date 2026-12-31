# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming loader. A parameter must match both its name and its original shape."""

import torch
from torch import nn


class Weights:
    def __init__(self, checkpoint, device: torch.device, dtype: torch.dtype):
        self.source = checkpoint
        self.remaining = set(checkpoint.keys())
        self.device = device
        self.dtype = dtype

    def checked_tensor(self, name, shape):
        if name not in self.remaining:
            raise ValueError(f"Missing or reused DM1-Flash tensor {name}")
        self.remaining.remove(name)
        src = self.source.get_tensor(name)
        if tuple(src.shape) != tuple(shape) or src.dtype != torch.float32:
            raise ValueError(f"{name}: expected F32 {shape}, got {src.dtype} {tuple(src.shape)}")
        return src

    def take(self, name, shape, dtype=torch.float32):
        src = self.checked_tensor(name, shape)
        return nn.Parameter(src.to(device=self.device, dtype=dtype), requires_grad=False)

    def linear(self, key, inp, out, *, bias=False, fp32=False):
        dtype = torch.float32 if fp32 else self.dtype
        layer = nn.Linear(inp, out, bias=bias, device="meta")
        layer.weight = self.take(key + ".weight", (out, inp), dtype)
        if bias:
            layer.bias = self.take(key + ".bias", (out,), dtype)
        return layer

    def pack(self, prefix, inp, projections):
        weights = [self.take(prefix + key + ".weight", (width, inp), self.dtype) for key, width in projections]
        return nn.Parameter(torch.cat(weights), requires_grad=False)

    def norm(self, key, width):
        layer = nn.LayerNorm(width, eps=1e-6, device="meta")
        layer.weight = self.take(key + ".weight", (width,))
        layer.bias = self.take(key + ".bias", (width,))
        return layer

    def finish(self):
        if self.remaining:
            raise ValueError(f"Unexpected DM1-Flash tensors: {sorted(self.remaining)[:3]}")
