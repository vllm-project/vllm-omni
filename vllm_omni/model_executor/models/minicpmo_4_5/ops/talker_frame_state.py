# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-launch codec-frame transition and continue/stop row.

``TalkerCudaKStepState.advance`` and ``cuda_kstep_frame`` are integer predicate
moves, so each folds into one kernel with identical bits. The eager chains serve
CPU, NPU, ROCm, a Triton-less install and any layout these kernels reject;
nothing is fused until ``warmup_frame_state`` ran outside capture.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

_WINDOW = 16  # repetition-window width the transition shifts

if HAS_TRITON:
    # ``eos_id`` is un-specialized too: a variant EOS must not compile
    # inside the graph that replays the transition.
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
        # The program row indexes ``stop_mask`` directly (``allocate`` fixes
        # ``row_ids`` to ``arange(rows)``); a negative code wraps as eager
        # advanced indexing does, and an id outside the vocab stays masked so
        # no lane forms an out-of-range pointer.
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


# None without Triton; every caller keeps the eager chain in that case. A failed
# kernel only ever latches a key off in ``_STATE``, never the kernels themselves,
# because the same JIT objects serve every armed workspace.
_KERNELS = (_advance_kernel, _stop_row_kernel) if HAS_TRITON else None
_STATE: dict[tuple, bool] = {}  # warmup key -> compiled; a failure is never retried


def _flags(tensor: torch.Tensor) -> torch.Tensor:
    """Bool storage as bytes: Triton takes integer pointers, not ``i1``."""
    return tensor.view(torch.uint8)


def advance_supported(state) -> bool:
    """Whether ``state`` matches the layout both kernels were warmed for.

    ``allocate`` is the only allocator of this workspace and fixes
    ``row_ids`` to ``arange(rows)``, so the kernel indexes ``stop_mask`` by its
    program row instead of reading that vector. The history window, the
    ``stop_mask`` columns and every 1-D row field are checked, so ``row`` stays
    inside ``rows`` and ``column`` inside ``vocab``; no value is read back, so
    this stays host-sync free.
    """
    tokens, history, stop_mask = state.tokens, state.history, state.stop_mask
    if tokens.ndim != 2 or history.ndim != 2 or stop_mask.ndim != 2:
        return False
    rows, vocab, device = int(tokens.shape[1]), int(stop_mask.shape[1]), tokens.device
    if min(rows, vocab) < 1 or not tokens.is_cuda or stop_mask.device != device:
        return False
    if (int(history.shape[0]), int(history.shape[1])) != (rows, _WINDOW) or int(stop_mask.shape[0]) != rows:
        return False
    frames = int(tokens.shape[0])
    if tuple(state.emits.shape) != (frames, rows) or tuple(state.stops.shape) != (frames, rows):
        return False
    for field in (state.steps, state.last_tokens, state.max_tokens, state.row_ids, state.finished):
        if field.ndim != 1 or int(field.shape[0]) != rows:
            return False
    if _STATE.get(("advance", vocab, device.index or 0)) is not True:
        return False
    longs = (tokens, state.steps, state.last_tokens, state.max_tokens, history, state.row_ids)
    flags = (state.emits, state.stops, state.finished, stop_mask)
    return all(t.dtype is torch.long and t.device == device and t.is_contiguous() for t in longs) and all(
        t.dtype is torch.bool and t.device == device and t.is_contiguous() for t in flags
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
        hist_width=_WINDOW,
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
    """Compile and launch both kernels outside capture; arm them on success.

    Success and failure are cached per (vocab, device) and (device, dtype), so
    the decode path never retries a warmup; ``dtype`` is the hidden-state dtype
    the stop row is written in, i.e. the specialization the served graph replays.
    """
    if device.type != "cuda" or torch.version.hip is not None or not dtype.is_floating_point:
        return False
    keys = (("advance", int(vocab), device.index or 0), ("stop", device.index or 0, dtype))
    if all(_STATE.get(key, False) for key in keys):
        return True
    if any(_STATE.get(key) is False for key in keys):
        return False  # a failed warmup is final for these keys
    if not _KERNELS:
        _STATE.update(dict.fromkeys(keys, False))
        return False
    if torch.cuda.is_current_stream_capturing():
        # A compile here would be recorded into the capture and could poison it.
        logger.warning("Talker fused codec-frame state warmed inside capture; using eager")
        return False

    def zeros(*shape: int, dtype: torch.dtype = torch.long) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    rows = 2
    probe = SimpleNamespace(
        tokens=zeros(2, rows),
        emits=zeros(2, rows, dtype=torch.bool),
        stops=zeros(2, rows, dtype=torch.bool),
        steps=zeros(rows),
        finished=zeros(rows, dtype=torch.bool),
        last_tokens=zeros(rows),
        history=zeros(rows, _WINDOW),
        stop_mask=zeros(rows, int(vocab), dtype=torch.bool),
        max_tokens=torch.ones(rows, dtype=torch.long, device=device),
    )
    try:
        advance_frame(probe, zeros(rows), 0, eos_token_id)
        _KERNELS[1][(rows,)](zeros(rows, 2, dtype=dtype), _flags(probe.stops), 0, rows, num_warps=1)
        torch.cuda.current_stream(device).synchronize()
    except Exception as exc:  # a failure here must fall back to eager, not abort startup
        logger.warning("Talker fused codec-frame state disabled after a kernel failure: %s", exc)
        _STATE.update(dict.fromkeys(keys, False))
        return False
    _STATE.update(dict.fromkeys(keys, True))
    logger.info_once("[talker-frame-state] fused codec-frame transition armed")
    return True
