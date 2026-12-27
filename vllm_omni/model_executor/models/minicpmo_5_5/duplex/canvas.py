# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Canvas M-RoPE for unsliced frames on a persistent duplex request."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .geometry import merged_grid


@torch.compiler.disable
def apply_canvas_positions(positions: torch.Tensor, buffers: list[dict], seq_token_counts: list[int]) -> None:
    """Consume this step's Canvas slices in batch order, leaving padding and warmup rows intact."""
    start = 0
    for buffer, count in zip(buffers, seq_token_counts, strict=True):
        end = start + count
        block = buffer.pop("canvas_positions", None)
        if block is not None:
            target = positions[..., start:end]
            if block.shape != (3, count) or target.shape != block.shape:
                raise ValueError("Canvas positions must cover exactly the scheduled request slice")
            target.copy_(block)
        start = end


@dataclass
class Canvas:
    """One append in absolute KV coordinates. Decode uses the delta after the last image."""

    start: int
    positions: torch.Tensor
    delta: int

    @classmethod
    def build(
        cls, start: int, delta: int, ids: list[int], grids: Sequence[tuple[int, int]], image_start: int, image_end: int
    ) -> "Canvas":
        pos = start + delta
        cursor = 0
        positions = torch.empty((3, len(ids)), dtype=torch.long)
        for grid in grids:
            i = ids.index(image_start, cursor)
            j = ids.index(image_end, i + 1)
            height, width = merged_grid(grid)
            if j - i - 1 != height * width or not height or not width:
                raise ValueError("Vision embedding count does not match the scheduled patch grid")
            positions[:, cursor:i] = torch.arange(pos, pos + i - cursor)
            base = pos + i - cursor
            positions[0, i : j + 1] = base
            positions[1:, i] = max(base - 1, 0)
            positions[1, i + 1 : j] = torch.arange(height).repeat_interleave(width) + base
            positions[2, i + 1 : j] = torch.arange(width).repeat(height) + base
            positions[1, j] = base + height
            positions[2, j] = base + width
            pos = base + max(height, width) + 1
            cursor = j + 1
        if image_start in ids[cursor:]:
            raise ValueError("Missing grid for a duplex frame")
        positions[:, cursor:] = torch.arange(pos, pos + len(ids) - cursor)
        return cls(start, positions, pos - cursor - start)

    def slice(self, offset: int, count: int) -> torch.Tensor:
        relative = offset - self.start
        if relative < 0:
            raise ValueError("Duplex preemption requires a complete Canvas replay")
        if relative >= self.positions.shape[1]:
            return torch.arange(offset + self.delta, offset + self.delta + count).expand(3, -1)
        if relative + count > self.positions.shape[1]:
            raise ValueError("Duplex append extends beyond its reserved prompt")
        return self.positions[:, relative : relative + count]
