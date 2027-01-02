# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA window repetition penalty for ACE Music's Model Runner V2 sampler."""

import torch
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice


@triton.jit
def _load_window_ids(
    history_ptr,
    input_ids_ptr,
    slot,
    row,
    position,
    draft_start,
    positions,
    valid,
    num_rows,
    history_len: tl.constexpr,
    history_stride: tl.constexpr,
):
    is_draft = positions >= draft_start
    history_col = tl.minimum(tl.maximum(positions, 0), history_len - 1)
    draft_row = tl.minimum(tl.maximum(row + positions - position, 0), num_rows - 1)
    history_offset = slot.to(tl.int64) * history_stride + history_col
    history_ids = tl.load(history_ptr + history_offset, valid & ~is_draft, other=0)
    draft_ids = tl.load(input_ids_ptr + draft_row, valid & is_draft, other=0)
    return tl.where(is_draft, draft_ids, history_ids)


@triton.jit(do_not_specialize=["num_rows", "window_width"])
def _apply_window_penalty(
    logits_ptr,
    slots_ptr,
    positions_ptr,
    local_pos_ptr,
    settings_ptr,
    factors_ptr,
    history_ptr,
    input_ids_ptr,
    num_rows,
    window_width,
    vocab_size: tl.constexpr,
    history_len: tl.constexpr,
    history_stride: tl.constexpr,
    window_block: tl.constexpr,
    token_tile: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row)
    position = tl.load(positions_ptr + row)
    draft_start = position - tl.load(local_pos_ptr + row)
    window = tl.load(settings_ptr + 3 * slot)
    stage_start = tl.load(settings_ptr + 3 * slot + 2)
    start = position + 1 - window_width
    valid_start = tl.maximum(stage_start, position + 1 - window)

    target = tl.program_id(1) * token_tile + tl.arange(0, token_tile)
    offsets = tl.arange(0, window_block)
    target_valid = (target < window_width) & (start + target >= valid_start)
    window_valid = (offsets < window_width) & (start + offsets >= valid_start)
    target_ids = _load_window_ids(
        history_ptr,
        input_ids_ptr,
        slot,
        row,
        position,
        draft_start,
        start + target,
        target_valid,
        num_rows,
        history_len,
        history_stride,
    )
    window_ids = _load_window_ids(
        history_ptr,
        input_ids_ptr,
        slot,
        row,
        position,
        draft_start,
        start + offsets,
        window_valid,
        num_rows,
        history_len,
        history_stride,
    )
    matches = (target_ids[:, None] == window_ids[None, :]) & window_valid[None, :]
    count = tl.sum(matches.to(tl.int32), axis=1)
    earlier = matches & (offsets[None, :] < target[:, None])
    target_in_vocab = (target_ids >= 0) & (target_ids < vocab_size)
    update = target_valid & target_in_vocab & (tl.sum(earlier.to(tl.int32), axis=1) == 0)
    logit_ptrs = logits_ptr + row.to(tl.int64) * vocab_size + target_ids
    value = tl.load(logit_ptrs, update, other=0).to(tl.float32)
    factor = libdevice.pow(tl.load(factors_ptr + slot), count.to(tl.float32))
    adjusted = tl.where(value < 0, value * factor, tl.div_rn(value, factor))
    tl.store(logit_ptrs, adjusted, update)


def apply_cuda_window_penalty(
    logits: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    local_positions: torch.Tensor,
    settings: torch.Tensor,
    factors: torch.Tensor,
    history: torch.Tensor,
    input_ids: torch.Tensor,
    window_width: int,
) -> torch.Tensor:
    """Apply the penalty in-place to the sampler's contiguous logits rows."""
    num_rows, vocab_size = logits.shape
    token_tile = 16
    _apply_window_penalty[(num_rows, triton.cdiv(window_width, token_tile))](
        logits,
        slots,
        positions,
        local_positions,
        settings,
        factors,
        history,
        input_ids,
        num_rows,
        window_width,
        vocab_size,
        history.shape[1],
        history.stride(0),
        triton.next_power_of_2(window_width),
        token_tile,
    )
    return logits
