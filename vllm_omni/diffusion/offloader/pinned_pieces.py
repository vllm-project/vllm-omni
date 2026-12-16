# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Budgeted host backing for ordinary layerwise offload.

The power-of-two split follows wrymer-nvidia's PinnedPieces in vLLM-Omni
cosmos/v0.32.0 (a46ddfd2d18a6b46bb339ec81142de40bb53c6f1). Here only
flat buffers are needed. Charge their rounded capacities before allocating.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch


def _capacities(numel: int, itemsize: int) -> list[int]:
    """Storage capacities in elements. Only the final piece can have padding."""
    # Every torch dtype used by this backend has a power-of-two element size.
    # Stop when the rounded tail wastes at most 1/64 of the total, or fits
    # in a page. There is no need to add tiny copies to the prefetch stream.
    slack = numel // 64
    capacities = []
    while numel:
        rounded = 1 << (numel - 1).bit_length()
        if rounded - numel <= slack or numel * itemsize <= 4096:
            capacities.append(rounded)
            break
        capacities.append(rounded // 2)
        numel -= rounded // 2
    return capacities


@dataclass
class PinnedPieces:
    """Flat host slices with the same logical offsets as a single device tensor."""

    pieces: list[torch.Tensor]
    numel: int

    def _spans(self, start: int, length: int) -> Iterator[tuple[torch.Tensor, int]]:
        if start < 0 or length < 0 or start + length > self.numel:
            raise IndexError("range outside the layerwise host buffer")
        offset = 0
        for piece in self.pieces:
            end = offset + piece.numel()
            left = max(offset, start)
            right = min(end, start + length)
            if left < right:
                yield piece.narrow(0, left - offset, right - left), left - start
            if end >= start + length:
                break
            offset = end

    def write(self, offset: int, source: torch.Tensor) -> None:
        for part, start in self._spans(offset, source.numel()):
            part.copy_(source.narrow(0, start, part.numel()))

    def copy_to(self, target: torch.Tensor, offset: int = 0, *, non_blocking: bool = False) -> None:
        # Copy directly into the destination, including during restoration.
        for part, start in self._spans(offset, target.numel()):
            target.narrow(0, start, part.numel()).copy_(part, non_blocking=non_blocking)


@dataclass
class PinBudget:
    """One component's rank-local budget, shared across its rings during enable."""

    remaining: int

    def allocate(self, numel: int, dtype: torch.dtype) -> torch.Tensor | PinnedPieces:
        capacities = _capacities(numel, dtype.itemsize)
        charge = sum(capacities) * dtype.itemsize
        if not charge or charge > self.remaining:
            return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=False)

        pieces = [torch.empty(n, dtype=dtype, device="cpu", pin_memory=True) for n in capacities]
        # Account for the padding but keep it out of device transfers and tensor views.
        pieces[-1] = pieces[-1][: numel - sum(capacities[:-1])]
        self.remaining -= charge
        return pieces[0] if len(pieces) == 1 else PinnedPieces(pieces, numel)
