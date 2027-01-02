# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass


@dataclass(frozen=True)
class RotorQuantConfig:
    """Format shared by the encoder and decoder of one KV head.

    Half-bit budgets use the lower width for the first half of the rotated
    channels and the higher width for the rest. No channel map is stored.
    """

    head_dim: int
    bits: float = 3
    num_stages: int = 7
    seed: int = 0

    def __post_init__(self) -> None:
        for name, value in (("head_dim", self.head_dim), ("num_stages", self.num_stages)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.bits not in (2, 2.5, 3, 3.5, 4):
            raise ValueError("bits must be 2, 2.5, 3, 3.5 or 4")
        if self.bits != int(self.bits) and self.head_dim % 2:
            raise ValueError("Half-bit budgets require an even head_dim")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or not -(2**63) <= self.seed < 2**64:
            raise ValueError("seed must be an integer in the torch.Generator seed range")

    @property
    def groups(self) -> tuple[tuple[int, int], ...]:
        """Return (channel count, bits per channel) in storage order."""
        width = int(self.bits)
        if width == self.bits:
            return ((self.head_dim, width),)
        half = self.head_dim // 2
        return ((half, width), (half, width + 1))

    @property
    def packed_bytes(self) -> int:
        """Code bytes per vector, excluding the FP32 scale."""
        return (int(self.bits * self.head_dim) + 7) // 8
