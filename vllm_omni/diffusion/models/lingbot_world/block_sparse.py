# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plan protected reads for LingBot block-sparse attention."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.ops.mindiesd_bsa import BLOCK_SIZE

if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import ARDiffusionPagedForwardContext

logger = init_logger(__name__)


def _block_budget(blocks: int, keep_ratio: tuple[int, int]) -> int:
    """Round the retained fraction of all visible blocks up using exact integer arithmetic."""
    numerator, denominator = keep_ratio
    return -(-(numerator * blocks) // denominator)


def parse_keep_ratio(value: object) -> tuple[int, int] | None:
    """Return a decimal numerator/denominator pair, or None for dense attention.

    Reject booleans and values outside (0, 1] with ValueError. Decimal
    conversion keeps an exact budget such as 0.55 of 220 at 121 blocks.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError("lingbot_bsa_keep_ratio must be a finite number in (0, 1].")
    return None if value == 1 else Decimal(str(value)).as_integer_ratio()


def plan_bsa(
    table: torch.Tensor,
    *,
    page_size: int,
    tokens_per_frame: int,
    query_len: int,
    kv_len: int,
    keep_ratio: tuple[int, int],
    block_size: int = BLOCK_SIZE,
) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
    """Return a read table and (prefix, suffix, middle top-k), or the original table and None for dense.

    The table maps physical pages of page_size tokens. Tile the valid kv_len
    by block_size and apply keep_ratio to all tiles, including the first
    tokens_per_frame tokens and the final query_len tokens.

    Spill counts current tokens before the minimum suffix. Move enough whole
    current pages into unused prefix space to cover that spill if they fit.
    Only the last page can be partially written, so it must stay last.
    Recompute the suffix from the shifted current start without changing
    the caller's table or write slots.

    Raise ValueError for inconsistent token lengths or insufficient pages.
    """
    pages = -(-kv_len // page_size)
    if pages > table.size(1) or not 0 < tokens_per_frame <= query_len < kv_len:
        raise ValueError("Invalid LingBot BSA window or page table.")
    blocks = -(-kv_len // block_size)
    prefix = -(-tokens_per_frame // block_size)
    current = kv_len - query_len
    suffix = -(-query_len // block_size)
    spill = max(0, (blocks - suffix) * block_size - current)
    move = -(-spill // page_size)
    if move * page_size > prefix * block_size - tokens_per_frame or (pages - 1 - move) * page_size < current:
        move = 0
    suffix = blocks - (current + move * page_size) // block_size
    budget = _block_budget(blocks, keep_ratio)
    if max(prefix + suffix, budget) >= blocks:
        return table, None
    if move:
        last = pages - 1
        start = last - move
        table = torch.cat((table[:, start:last], table[:, :start], table[:, last:]), dim=1)
    return table, (prefix, suffix, max(0, budget - prefix - suffix))


def prepare_bsa(
    context: ARDiffusionPagedForwardContext,
    *,
    tokens_per_frame: int,
    current_start: int,
    sink_tokens: int,
    window_frames: int,
    keep_ratio: tuple[int, int],
) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
    """Return the context's read table and a shared block plan for one forward.

    Use the absolute current_start in tokens and the frame geometry to keep
    warmup dense. A full window delegates its keep_ratio to plan_bsa.
    Raise ValueError if the context lacks a table, differs from the expected
    sink or window, uses unsupported paging, or exposes too few KV tokens.
    """
    table = context.block_table
    window = window_frames * tokens_per_frame
    # Keep paging constraints in sync with LingBotWorldCausalDMDPipeline.validate_ar_diffusion_kv_config().
    if (
        table is None
        or context.sink_tokens != sink_tokens
        or context.max_video_tokens != window
        or context.kv_cache.spec.reset_at_boundary
        or context.kv_cache.superpage_size
    ):
        raise ValueError("LingBot BSA requires the checkpoint sliding window without superpages.")
    if current_start + context.query_len < window:
        return table, None
    if context.kv_len < window:
        raise ValueError("LingBot BSA expected a full visible KV window.")
    read_table, plan = plan_bsa(
        table,
        page_size=context.block_size,
        tokens_per_frame=tokens_per_frame,
        query_len=context.query_len,
        kv_len=context.kv_len,
        keep_ratio=keep_ratio,
    )
    blocks = -(-context.kv_len // BLOCK_SIZE)
    logger.info_once(
        "LingBot attention: Q=%d KV=%d page=%d BSA plan=%s kept=%d/%d",
        context.query_len,
        context.kv_len,
        context.block_size,
        plan,
        sum(plan) if plan else blocks,
        blocks,
    )
    return read_table, plan
