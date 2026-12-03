# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Long-lived pinned host buffers built from power-of-two pieces.

PyTorch's pinned host allocator rounds every request up to a power of two, so a
long-lived buffer can waste almost as much memory as it holds. Splitting it into
pieces whose byte sizes are already powers of two keeps the allocator's caching
and stream tracking while bounding that waste.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import torch

#: Default rounding waste allowed per buffer, as a fraction of its size.
DEFAULT_MAX_WASTE = 1 / 64

_PAGE_BYTES = 4096


def _floor_pow2(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _ceil_pow2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _same_device(a: torch.device, b: torch.device) -> bool:
    return a.type == b.type and (a.index is None or b.index is None or a.index == b.index)


def _empty_piece(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, pinned: bool) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device=device, pin_memory=pinned)


def piece_counts(count: int, unit_bytes: int, max_waste: float = DEFAULT_MAX_WASTE) -> list[int]:
    """Split ``count`` units of ``unit_bytes`` into pieces that round up little.

    Takes the largest piece that fits until rounding the remainder up to one
    power-of-two piece costs at most ``max_waste`` of the total; remainders
    smaller than a page are always kept in one piece.
    """
    if count <= 0:
        return []
    if unit_bytes <= 0:
        raise ValueError(f"unit_bytes must be positive, got {unit_bytes}")
    if max_waste < 0:
        raise ValueError(f"max_waste must be non-negative, got {max_waste}")
    budget = int(count * unit_bytes * max_waste)
    counts: list[int] = []
    left = count
    while left:
        left_bytes = left * unit_bytes
        if _ceil_pow2(left_bytes) - left_bytes <= budget or left_bytes <= _PAGE_BYTES:
            counts.append(left)
            break
        units = max(1, min(left, _floor_pow2(left_bytes) // unit_bytes))
        budget -= _ceil_pow2(units * unit_bytes) - units * unit_bytes
        counts.append(units)
        left -= units
    return counts


class PinnedPieces:
    """A buffer split along ``dim`` into pieces the pinned host allocator does not round up.

    Pinned host buffers are built from power-of-two pieces (see ``piece_counts``);
    unpinned and device buffers, and ``split=False``, keep a single ordinary tensor
    with exactly the original allocation and copies. All writes go through
    ``write``; ``read`` returns a view only when no copy is needed.
    """

    def __init__(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
        *,
        dim: int = 0,
        device: torch.device | str = "cpu",
        pin_memory: bool = True,
        split: bool = True,
        max_waste: float = DEFAULT_MAX_WASTE,
    ) -> None:
        shape = tuple(int(size) for size in shape)
        self.dim = dim % len(shape)
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        pinned = pin_memory and self.device.type == "cpu"
        unit_bytes = math.prod(shape[: self.dim] + shape[self.dim + 1 :]) * dtype.itemsize
        counts = piece_counts(shape[self.dim], unit_bytes, max_waste) if split and pinned and unit_bytes else []
        self.pieces = [
            _empty_piece(self._shape_with(count), dtype, self.device, pinned) for count in counts or [shape[self.dim]]
        ]

    @classmethod
    def wrap(cls, tensor: torch.Tensor, *, dim: int = 0) -> PinnedPieces:
        """Present an existing host tensor, such as a shared mapping, as a one-piece buffer."""
        buffer = cls.__new__(cls)
        buffer.dim = dim % tensor.dim()
        buffer.shape = tensor.shape
        buffer.dtype = tensor.dtype
        buffer.device = tensor.device
        buffer.pieces = [tensor]
        return buffer

    def _shape_with(self, length: int) -> tuple[int, ...]:
        return (*self.shape[: self.dim], length, *self.shape[self.dim + 1 :])

    def _spans(self, start: int, stop: int) -> Iterator[tuple[torch.Tensor, int, int]]:
        """Yield ``(piece_part, offset, length)`` covering ``[start, stop)`` along ``dim``."""
        if not 0 <= start <= stop <= self.shape[self.dim]:
            raise IndexError(f"range [{start}, {stop}) outside 0..{self.shape[self.dim]}")
        base = 0
        for piece in self.pieces:
            length = piece.shape[self.dim]
            low, high = max(start, base), min(stop, base + length)
            if low < high:
                yield piece.narrow(self.dim, low - base, high - low), low - start, high - low
            base += length
            if base >= stop:
                return

    def write(self, start: int, src: torch.Tensor, *, non_blocking: bool = False) -> None:
        """Copy ``src`` into ``[start, start + src.shape[dim])`` along ``dim``."""
        for part, offset, length in self._spans(start, start + src.shape[self.dim]):
            part.copy_(src.narrow(self.dim, offset, length), non_blocking=non_blocking)

    def read(
        self, start: int, stop: int, *, device: torch.device | str | None = None, non_blocking: bool = False
    ) -> torch.Tensor:
        """Return ``[start, stop)`` along ``dim`` on ``device`` (default: the buffer's own).

        Like ``Tensor.to``, this is a view when the range lies in one piece on
        the target device; otherwise each piece is copied straight into a new
        tensor there, so no host-side staging copy is made.
        """
        device = self.device if device is None else torch.device(device)
        parts = list(self._spans(start, stop))
        if len(parts) == 1 and _same_device(parts[0][0].device, device):
            return parts[0][0]
        out = torch.empty(self._shape_with(stop - start), dtype=self.dtype, device=device)
        for part, offset, length in parts:
            out.narrow(self.dim, offset, length).copy_(part, non_blocking=non_blocking)
        return out
