# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA codec state transitions and stop logits for MiniCPM-o K-step decoding."""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from ..talker_codec_sample import HISTORY_WINDOW, VOCAB_SIZE, TalkerCudaKStepState

logger = init_logger(__name__)

if HAS_TRITON:

    @triton.jit(do_not_specialize=["frame", "rows", "vocab", "eos_id"])
    def _advance_kernel(
        tokens_ptr,
        emits_ptr,
        stops_ptr,
        steps_ptr,
        finished_ptr,
        last_ptr,
        history_ptr,
        stop_mask_ptr,
        sampled_ptr,
        max_tokens_ptr,
        frame,
        rows,
        vocab,
        eos_id,
        hist_width: tl.constexpr,
    ):
        """One program per row: ``advance``'s predicates, applied in place."""
        row = tl.program_id(0)
        sampled = tl.load(sampled_ptr + row).to(tl.int64)
        was_finished = tl.load(finished_ptr + row) != 0
        step = tl.load(steps_ptr + row).to(tl.int64)
        next_step = step + 1
        ceiling = tl.load(max_tokens_ptr + row).to(tl.int64)
        column = tl.where(sampled < 0, sampled + vocab, sampled)
        inside = (column >= 0) & (column < vocab)
        stop_hit = tl.load(stop_mask_ptr + row * vocab + column, mask=inside, other=0) != 0
        is_eos = sampled == eos_id
        finished = was_finished | is_eos | stop_hit | (next_step >= ceiling)
        emit = (~was_finished) & (~is_eos) & (~stop_hit) & (next_step < ceiling)
        tl.store(tokens_ptr + frame * rows + row, sampled)
        tl.store(emits_ptr + frame * rows + row, emit.to(tl.uint8))
        tl.store(stops_ptr + frame * rows + row, finished.to(tl.uint8))
        tl.store(finished_ptr + row, finished.to(tl.uint8))
        tl.store(steps_ptr + row, tl.where(was_finished, step, next_step))
        previous = tl.load(last_ptr + row).to(tl.int64)
        tl.store(last_ptr + row, tl.where(emit, sampled, previous))
        offsets = tl.arange(0, hist_width)
        current = tl.load(history_ptr + row * hist_width + offsets)
        following = tl.load(history_ptr + row * hist_width + offsets + 1, mask=offsets < hist_width - 1, other=0)
        shifted = tl.where(offsets < hist_width - 1, following, sampled)
        tl.store(history_ptr + row * hist_width + offsets, tl.where(emit, shifted, current))

    @triton.jit(do_not_specialize=["frame", "rows"])
    def _stop_row_kernel(out_ptr, stops_ptr, frame, rows):
        """Write the ``-inf``/``0.0`` pair eager fills and then scatters."""
        row = tl.program_id(0)
        stop = tl.load(stops_ptr + frame * rows + row) != 0
        tl.store(out_ptr + row * 2, tl.where(stop, -float("inf"), 0.0).to(out_ptr.dtype.element_ty))
        tl.store(out_ptr + row * 2 + 1, tl.where(stop, 0.0, -float("inf")).to(out_ptr.dtype.element_ty))


_KERNELS = (_advance_kernel, _stop_row_kernel) if HAS_TRITON else None
_STATE: dict[tuple, bool] = {}


def _flags(tensor: torch.Tensor) -> torch.Tensor:
    """Bool storage as bytes: Triton takes integer pointers, not ``i1``."""
    return tensor.view(torch.uint8)


def advance_supported(state: TalkerCudaKStepState) -> bool:
    """Check layout without synchronizing. The allocator fixes row IDs to arange(rows)."""
    tokens, device = state.tokens, state.tokens.device
    if not tokens.is_cuda or tokens.ndim != 2:
        return False
    frames, rows = tokens.shape
    if not frames or not rows or not _STATE.get(("advance", VOCAB_SIZE, device.index or 0)):
        return False

    def matches(tensor, shape, dtype):
        return tensor.shape == shape and tensor.dtype == dtype and tensor.device == device and tensor.is_contiguous()

    return (
        matches(tokens, (frames, rows), torch.long)
        and matches(state.history, (rows, HISTORY_WINDOW), torch.long)
        and matches(state.stop_mask, (rows, VOCAB_SIZE), torch.bool)
        and matches(state.emits, tokens.shape, torch.bool)
        and matches(state.stops, tokens.shape, torch.bool)
        and matches(state.finished, (rows,), torch.bool)
        and all(matches(t, (rows,), torch.long) for t in (state.steps, state.last_tokens, state.max_tokens))
    )


def advance_frame(state, sampled: torch.Tensor, frame: int, eos_token_id: int) -> torch.Tensor:
    """Fused ``advance``; the caller checked the layout and the warmup."""
    rows = int(state.tokens.shape[1])
    _KERNELS[0][(rows,)](
        state.tokens,
        _flags(state.emits),
        _flags(state.stops),
        state.steps,
        _flags(state.finished),
        state.last_tokens,
        state.history,
        _flags(state.stop_mask),
        sampled,
        state.max_tokens,
        int(frame),
        rows,
        int(state.stop_mask.shape[1]),
        int(eos_token_id),
        hist_width=HISTORY_WINDOW,
        num_warps=1,
    )
    return state.last_tokens


def stop_rows_supported(hidden: torch.Tensor, stops: torch.Tensor, frame: int) -> bool:
    """Whether the one-launch continue/stop row can run for this frame."""
    if not hidden.is_cuda or not hidden.dtype.is_floating_point or hidden.ndim != 2:
        return False
    rows = int(hidden.shape[0])
    if rows < 1 or stops.ndim != 2 or stops.dtype is not torch.bool or not stops.is_contiguous():
        return False
    if stops.device != hidden.device or int(stops.shape[1]) != rows or not 0 <= int(frame) < int(stops.shape[0]):
        return False
    return _STATE.get(("stop", hidden.device.index or 0, hidden.dtype)) is True


def build_stop_rows(hidden: torch.Tensor, stops: torch.Tensor, frame: int) -> torch.Tensor:
    """Allocate the row and fill it with one launch; the caller checked support."""
    rows = int(hidden.shape[0])
    out = hidden.new_empty((rows, 2))
    _KERNELS[1][(rows,)](out, _flags(stops), int(frame), rows, num_warps=1)
    return out


def warmup_frame_state(vocab: int, device: torch.device, eos_token_id: int, dtype: torch.dtype) -> bool:
    """Cache warmup success and failure outside CUDA graph capture."""
    if vocab != VOCAB_SIZE or device.type != "cuda" or torch.version.hip is not None or not dtype.is_floating_point:
        return False
    keys = (("advance", int(vocab), device.index or 0), ("stop", device.index or 0, dtype))
    if all(_STATE.get(key, False) for key in keys):
        return True
    if any(_STATE.get(key) is False for key in keys):
        return False
    if not _KERNELS:
        _STATE.update(dict.fromkeys(keys, False))
        return False
    if torch.cuda.is_current_stream_capturing():
        logger.warning("Talker fused codec-frame state warmed inside capture; using eager")
        return False

    rows = 2
    try:
        probe = TalkerCudaKStepState.allocate(rows, 1, device)
        sampled = torch.zeros(rows, dtype=torch.long, device=device)
        advance_frame(probe, sampled, 0, eos_token_id)
        build_stop_rows(torch.empty((rows, 2), dtype=dtype, device=device), probe.stops, 0)
        torch.cuda.current_stream(device).synchronize()
    except Exception as exc:
        logger.warning("Talker fused codec-frame state disabled after a kernel failure: %s", exc)
        _STATE.update(dict.fromkeys(keys, False))
        return False
    _STATE.update(dict.fromkeys(keys, True))
    logger.info_once("[talker-frame-state] fused codec-frame transition armed")
    return True
