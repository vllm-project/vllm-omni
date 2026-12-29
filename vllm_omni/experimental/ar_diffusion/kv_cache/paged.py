# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generic paging mechanics + chunk-window eviction spec for the AR-Diffusion engine.

Engine-generic, model-agnostic primitives — the layer a second model (e.g. the
Cosmos port) reuses unchanged. Three concerns live here:

* **Slot mapping** — absolute token positions → physical KV-cache slots, the
  standard PagedAttention layout ``slot(pos) = block_id(pos) * block_size +
  (pos % block_size)``.
* **Pool writes** — write chunks into the Worker backend's flat K/V slot views.
* **Chunk-window eviction** — a sliding-window ``AttentionSpec`` whose unit is a
  *chunk* (``sliding_window = window_chunks * chunk_size``) plus a manager that
  evicts at chunk boundaries. Both Scheduler admission and Worker integer
  tables use the same chunk geometry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec

# ── Slot mapping ────────────────────────────────────────────────────────────


def compute_slot_mapping(
    block_ids: Sequence[int],
    positions: torch.Tensor | Sequence[int],
    block_size: int,
) -> torch.Tensor:
    """Map absolute token positions to physical KV-cache slots.

    Args:
        block_ids: physical block id per block index (the request's block table).
        positions: absolute token positions to map (1-D).
        block_size: tokens per block.

    Returns:
        ``LongTensor`` of physical slots, one per position.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    table = torch.as_tensor(block_ids, dtype=torch.long)
    pos = torch.as_tensor(positions, dtype=torch.long)
    block_index = torch.div(pos, block_size, rounding_mode="floor")
    offset = pos % block_size
    return table[block_index] * block_size + offset


def chunk_slot_mapping(
    block_ids: Sequence[int],
    num_computed_tokens: int,
    chunk_size: int,
    block_size: int,
) -> torch.Tensor:
    """Slot mapping for the in-flight chunk's tokens (the commit write target).

    The chunk occupies absolute positions
    ``[num_computed_tokens, num_computed_tokens + chunk_size)``.
    """
    positions = torch.arange(
        num_computed_tokens,
        num_computed_tokens + chunk_size,
        dtype=torch.long,
    )
    return compute_slot_mapping(block_ids, positions, block_size)


def resident_block_ids(block_ids: Sequence[int], null_block_id: int) -> list[int]:
    """Real (non-null) blocks currently resident, in table order.

    These are the blocks the read path gathers the attention window from;
    out-of-window positions are the shared ``null_block`` and are excluded.
    """
    return [int(b) for b in block_ids if int(b) != null_block_id]


def pool_write_chunk(
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write the committed chunk's K/V into pool slots (in place).

    ``new_k`` / ``new_v`` shape: ``(batch, chunk_size, num_kv_heads, head_dim)``.
    ``slot_mapping`` shape: ``(chunk_size,)`` — one physical slot per token position.
    The batch dim is written to the same slots (multi-batch writes the same
    positions; the caller is responsible for per-sequence bookkeeping).

    This is the *commit* write — called once per chunk, after the last denoise step.
    """
    k_pool[slot_mapping] = new_k[0]  # batch index 0
    v_pool[slot_mapping] = new_v[0]


# ── Chunk-window eviction (spec + manager) ──────────────────────────────────


def chunk_window_skipped_tokens(
    num_computed_tokens: int,
    *,
    chunk_size: int,
    sliding_window: int,
    sink_chunks: int,
    reset_at_boundary: bool,
) -> int:
    """Tokens outside the resident chunk window, snapped to a chunk boundary.

    Pure function so the eviction policy is unit-testable without constructing a
    manager. Two strategies:

    - ``reset_at_boundary``: at each chunk boundary everything past
      the sink is dropped.
    - otherwise (VGGT-style sliding replace): keep the last ``window`` tokens
      (plus the sink); the skip count snaps down to a chunk boundary so a chunk
      is never half-evicted.
    """
    sink = sink_chunks * chunk_size
    if reset_at_boundary:
        completed = (num_computed_tokens // chunk_size) * chunk_size
        return max(0, completed - sink)
    skipped = max(0, num_computed_tokens - sliding_window - sink)
    return (skipped // chunk_size) * chunk_size


def visible_window_blocks(*, chunk_size: int, block_size: int, sink_tokens: int, window_tokens: int) -> int:
    """Most blocks a sink plus a recent window can span; see ``max_video_blocks``.

    Each range is converted on its own: the sink ends at a fixed position, and
    the recent range starts on a chunk boundary, so at most
    ``block_size - gcd(chunk_size, block_size)`` tokens past a block edge.
    """
    worst_start_offset = block_size - math.gcd(chunk_size, block_size)
    sink_blocks = -(-sink_tokens // block_size)
    recent_blocks = -(-(window_tokens + worst_start_offset) // block_size)
    return sink_blocks + recent_blocks


class ChunkWindowManager(SlidingWindowManager):
    """``SlidingWindowManager`` that evicts at chunk boundaries.

    The window size (``self.sliding_window``) and the chunk geometry both come
    from the selected cache spec, ``self.kv_cache_spec`` (a
    :class:`ChunkWindowSpec`).
    """

    def __init__(self, kv_cache_group, **kwargs) -> None:
        # The chunk-window policy is uniform per group, so any layer spec
        # carries the chunk geometry this subclass reads.
        super().__init__(kv_cache_group, **kwargs)
        self.kv_cache_spec = next(iter(kv_cache_group.kv_cache_specs.values()))
        # The chunk-window policy's window size, in tokens, taken from the
        # selected cache spec alongside the chunk geometry.
        self.sliding_window: int = self.kv_cache_spec.sliding_window

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        spec = self.kv_cache_spec
        return chunk_window_skipped_tokens(
            num_computed_tokens,
            chunk_size=spec.chunk_size,
            sliding_window=self.sliding_window,
            sink_chunks=spec.sink_chunks,
            reset_at_boundary=spec.reset_at_boundary,
        )

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        start, end = chunk_eviction_range(self.kv_cache_spec, total_computed_tokens)
        if end > start:
            self._remove_blocks_in_range(request_id, start, end)


def window_write_blocks(
    spec: ChunkWindowSpec, pages: tuple[int, ...], branches: int, branch: int, start: int, count: int
) -> tuple[int, ...]:
    """Index a branch's ordered grant by logical page, wrapping only the non-sink suffix."""
    width, remainder = divmod(len(pages), branches)
    if remainder or start < 0 or count > width:
        raise RuntimeError("Scheduler KV reservation exhausted or misaligned")
    base = branch * width
    if start + count <= width:
        return pages[base + start : base + start + count]
    sink = spec.sink_blocks
    ring = width - sink
    if width < spec.visible_blocks + count:
        raise RuntimeError("Scheduler KV reservation exhausted")
    offset = (start - sink) % ring
    tail = pages[base + sink + offset : base + min(width, sink + offset + count)]
    return tail + pages[base + sink : base + sink + count - len(tail)]


def chunk_eviction_range(spec: ChunkWindowSpec, computed: int) -> tuple[int, int]:
    """Protect straddling sink pages and retire only complete skipped pages."""
    skipped = chunk_window_skipped_tokens(
        computed,
        chunk_size=spec.chunk_size,
        sliding_window=spec.sliding_window,
        sink_chunks=spec.sink_chunks,
        reset_at_boundary=spec.reset_at_boundary,
    )
    sink = spec.sink_chunks * spec.chunk_size
    return spec.sink_blocks, (sink + skipped) // spec.block_size


def compact_block_table(spec: ChunkWindowSpec, table: list[int]) -> int:
    """Drop a null gap in whole chunks AND blocks, preserving model positions."""
    start = spec.sink_blocks
    end = start
    while end < len(table) and table[end] == 0:
        end += 1
    step = spec.chunk_size // math.gcd(spec.chunk_size, spec.block_size)
    count = (end - start) // step * step
    if count:
        del table[start : start + count]
    return count * spec.block_size


@dataclass(frozen=True, kw_only=True)
class ChunkWindowSpec(AttentionSpec):
    # Allocated by ``ChunkWindowManager.layer_config(spec, sliding_window=...)``.
    # sliding_window MUST equal window_chunks * chunk_size.
    sliding_window: int
    chunk_size: int
    window_chunks: int
    sink_chunks: int = 0
    reset_at_boundary: bool = False

    @property
    def sink_blocks(self) -> int:
        return -(-(self.sink_chunks * self.chunk_size) // self.block_size)

    @property
    def visible_blocks(self) -> int:
        return visible_window_blocks(
            chunk_size=self.chunk_size,
            block_size=self.block_size,
            sink_tokens=self.sink_chunks * self.chunk_size,
            window_tokens=self.sliding_window,
        )

    def __post_init__(self):
        super().__post_init__()
        if self.sliding_window != self.window_chunks * self.chunk_size:
            raise ValueError(
                "ChunkWindowSpec.sliding_window must equal "
                f"window_chunks * chunk_size ({self.window_chunks} * "
                f"{self.chunk_size}), got {self.sliding_window}"
            )
