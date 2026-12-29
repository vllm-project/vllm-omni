# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Canvas M-RoPE for unsliced frames on a persistent duplex request."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from vllm_omni.utils.device_copy import PinnedHostBuffer, get_canvas_pinned_buffer

from .geometry import merged_grid

_CANVAS_PINNED_MIN_ELEMENTS = 3 * 8192
_CANVAS_ARANGE_RAMP = torch.arange(65536, dtype=torch.long)
_CANVAS_GRID_OFFSET_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_CANVAS_LAYOUT_CACHE: dict[tuple[int, tuple[tuple[int, int, int, int], ...]], tuple[torch.Tensor, int]] = {}


def _canvas_arange(start: int, length: int) -> torch.Tensor:
    end = start + length
    if 0 <= start and end <= _CANVAS_ARANGE_RAMP.numel():
        return _CANVAS_ARANGE_RAMP[start:end]
    return torch.arange(start, end, dtype=torch.long)


def _canvas_grid_offsets(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (height, width)
    cached = _CANVAS_GRID_OFFSET_CACHE.get(key)
    if cached is None:
        row_offsets = torch.arange(height, dtype=torch.long).repeat_interleave(width)
        col_offsets = torch.arange(width, dtype=torch.long).repeat(height)
        cached = (row_offsets, col_offsets)
        if len(_CANVAS_GRID_OFFSET_CACHE) < 64:
            _CANVAS_GRID_OFFSET_CACHE[key] = cached
    return cached


def _canvas_pinned_buffer(device: torch.device) -> PinnedHostBuffer:
    return get_canvas_pinned_buffer(device)


def prewarm_canvas_pinned_buffer(device: torch.device, *, count: int = 4) -> int:
    """Pre-allocate warm pinned slots for Canvas M-RoPE H2D transfers at startup."""
    if device.type != "cuda":
        return 0
    return _canvas_pinned_buffer(device).prewarm(_CANVAS_PINNED_MIN_ELEMENTS, torch.long, device, count=count)


def apply_canvas_positions(positions: torch.Tensor, buffers: list[dict], seq_token_counts: list[int]) -> None:
    """Consume this step's Canvas slices in batch order, leaving padding and warmup rows intact."""
    pending: list[tuple[int, int, torch.Tensor]] = []
    pending_buffers: list[dict] = []
    start = 0
    for buffer, count in zip(buffers, seq_token_counts, strict=True):
        end = start + count
        if "canvas_positions" not in buffer:
            start = end
            continue
        block = buffer["canvas_positions"]
        pending_buffers.append(buffer)
        if block is not None:
            target = positions[..., start:end]
            if block.shape != (3, count) or target.shape != block.shape:
                raise ValueError("Canvas positions must cover exactly the scheduled request slice")
            pending.append((start, end, block))
        start = end

    # Validation is transactional: a malformed later slice must not consume
    # already-valid slices that the caller may retry after fixing its buffers.
    for buffer in pending_buffers:
        buffer.pop("canvas_positions", None)
    if not pending:
        return

    if positions.device.type == "cuda" and positions.ndim == 2 and not torch.cuda.is_current_stream_capturing():
        pinned = _canvas_pinned_buffer(positions.device)
        idx = 0
        n = len(pending)
        while idx < n:
            s0, e0, b0 = pending[idx]
            if b0.device.type != "cpu":
                positions[:, s0:e0].copy_(b0)
                idx += 1
                continue
            run_start = s0
            run_end = e0
            run_blocks = [(s0, e0, b0)]
            idx += 1
            while idx < n and pending[idx][2].device.type == "cpu" and pending[idx][0] == run_end:
                si, ei, bi = pending[idx]
                run_blocks.append((si, ei, bi))
                run_end = ei
                idx += 1
            run_len = run_end - run_start
            if run_len == 0:
                continue
            with pinned.stage(
                (3, run_len),
                positions.dtype,
                positions.device,
                min_elements=_CANVAS_PINNED_MIN_ELEMENTS,
            ) as host:
                for si, ei, bi in run_blocks:
                    host[:, si - run_start : ei - run_start].copy_(bi)
                positions[:, run_start:run_end].copy_(host, non_blocking=True)
        return

    for s, e, block in pending:
        positions[..., s:e].copy_(block)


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
        if not grids:
            if image_start in ids:
                raise ValueError("Missing grid for a duplex frame")
            positions = _canvas_arange(pos, len(ids)).clone().expand(3, -1)
            return cls(start, positions, pos - start)
        n_ids = len(ids)
        cursor = 0
        spans: list[tuple[int, int, int, int]] = []
        for grid in grids:
            i = ids.index(image_start, cursor)
            j = ids.index(image_end, i + 1)
            height, width = merged_grid(grid)
            if j - i - 1 != height * width or not height or not width:
                raise ValueError("Vision embedding count does not match the scheduled patch grid")
            spans.append((i, j, height, width))
            cursor = j + 1
        if image_start in ids[cursor:]:
            raise ValueError("Missing grid for a duplex frame")
        # When every image's base position is >= 1 (pos + i - cursor >= 1, which holds
        # for pos >= 1 or pos == 0 with first image offset > 0), max(base - 1, 0) == base - 1
        # and the entire (3, n_ids) position tensor is an exact translation of a cached template.
        if pos >= 1 or (pos == 0 and spans[0][0] > 0):
            layout_key = (n_ids, tuple(spans))
            cached = _CANVAS_LAYOUT_CACHE.get(layout_key)
            if cached is None:
                rel = torch.empty((3, n_ids), dtype=torch.long)
                rel_pos = 0
                rel_cursor = 0
                for i, j, height, width in spans:
                    rel[:, rel_cursor:i] = _canvas_arange(rel_pos, i - rel_cursor)
                    rel_base = rel_pos + i - rel_cursor
                    rel[0, i : j + 1] = rel_base
                    rel[1:, i] = rel_base - 1
                    row_off, col_off = _canvas_grid_offsets(height, width)
                    torch.add(row_off, rel_base, out=rel[1, i + 1 : j])
                    torch.add(col_off, rel_base, out=rel[2, i + 1 : j])
                    rel[1, j] = rel_base + height
                    rel[2, j] = rel_base + width
                    rel_pos = rel_base + max(height, width) + 1
                    rel_cursor = j + 1
                rel[:, rel_cursor:] = _canvas_arange(rel_pos, n_ids - rel_cursor)
                cached = (rel, rel_pos - rel_cursor)
                if len(_CANVAS_LAYOUT_CACHE) < 64:
                    _CANVAS_LAYOUT_CACHE[layout_key] = cached
            rel, delta_shift = cached
            return cls(start, rel + pos, pos + delta_shift - start)
        cursor = 0
        positions = torch.empty((3, n_ids), dtype=torch.long)
        for i, j, height, width in spans:
            positions[:, cursor:i] = _canvas_arange(pos, i - cursor)
            base = pos + i - cursor
            positions[0, i : j + 1] = base
            positions[1:, i] = max(base - 1, 0)
            row_off, col_off = _canvas_grid_offsets(height, width)
            torch.add(row_off, base, out=positions[1, i + 1 : j])
            torch.add(col_off, base, out=positions[2, i + 1 : j])
            positions[1, j] = base + height
            positions[2, j] = base + width
            pos = base + max(height, width) + 1
            cursor = j + 1
        positions[:, cursor:] = _canvas_arange(pos, n_ids - cursor)
        return cls(start, positions, pos - cursor - start)

    def slice(self, offset: int, count: int) -> torch.Tensor:
        relative = offset - self.start
        if relative < 0:
            raise ValueError("Duplex preemption requires a complete Canvas replay")
        if relative >= self.positions.shape[1]:
            # The fast path may return a view into the process-wide ramp.  Do
            # not expose that storage to callers that may write the slice.
            return _canvas_arange(offset + self.delta, count).clone().expand(3, -1)
        if relative + count > self.positions.shape[1]:
            raise ValueError("Duplex append extends beyond its reserved prompt")
        return self.positions[:, relative : relative + count]
