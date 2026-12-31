# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Block rotations in the even subalgebra of Cl(3, 0)."""

import torch
import torch.nn.functional as F

from .config import RotorQuantConfig


def _sandwich(v: torch.Tensor, rotor: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    """Apply R v reverse(R) to triples using the dual of the bivector.

    For R = s + b12 e12 + b13 e13 + b23 e23, store (s, u) with
    u = (-b23, b13, -b12). Reversion negates all bivector components.
    Expanding the sandwich gives v + 2s(u x v) + 2u x (u x v).
    """
    s, u = rotor[..., :1], rotor[..., 1:]
    u = (-u if inverse else u).expand_as(v)
    t = 2 * torch.linalg.cross(u, v)
    return v + s * t + torch.linalg.cross(u, t)


class CliffordRotation:
    """Rotate in O(num_stages * head_dim) work with one private CPU seed.

    Between stages, gather the first coordinate of every triple, then the
    second, then the third. Each stage passes incomplete triples through,
    keeping the shuffle invertible for all head dimensions.
    """

    def __init__(self, config: RotorQuantConfig, device: torch.device | str = "cpu") -> None:
        self.head_dim = config.head_dim
        gen = torch.Generator(device="cpu").manual_seed(config.seed)
        shape = (config.num_stages, self.head_dim // 3, 4)
        samples = torch.randn(shape, generator=gen, device="cpu", dtype=torch.float64)
        self.rotors = F.normalize(samples, dim=-1).to(device=device, dtype=torch.float32)

        channels = torch.arange(self.head_dim, device="cpu")
        order = torch.cat([channels[i::3] for i in range(3)])
        self._order = order.to(device)
        self._undo = torch.empty_like(order).scatter_(0, order, channels).to(device)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate the last dimension, retaining FP32 working precision."""
        return self._apply(x, inverse=False)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Undo the stages, including each inter-stage permutation."""
        return self._apply(x, inverse=True)

    def _apply(self, x: torch.Tensor, *, inverse: bool) -> torch.Tensor:
        if not x.ndim or x.shape[-1] != self.head_dim:
            raise ValueError(f"Expected last dimension {self.head_dim}")
        if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise TypeError("Expected FP32, FP16 or BF16 input")
        x = x.float()
        end = self.head_dim - self.head_dim % 3
        if end == 0:
            return x
        stages = range(len(self.rotors))
        for i in reversed(stages) if inverse else stages:
            if i and not inverse:
                x = x.index_select(-1, self._order)
            triples = x[..., :end].unflatten(-1, (end // 3, 3))
            rotated = _sandwich(triples, self.rotors[i], inverse=inverse).flatten(-2)
            x = torch.cat((rotated, x[..., end:]), dim=-1) if end < self.head_dim else rotated
            if i and inverse:
                x = x.index_select(-1, self._undo)
        return x
