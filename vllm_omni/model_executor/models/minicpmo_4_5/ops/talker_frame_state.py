# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA stop logits for MiniCPM-o K-step decoding."""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

if HAS_TRITON:

    @triton.jit(do_not_specialize=["frame", "rows"])
    def _stop_row_kernel(out_ptr, stops_ptr, frame, rows):
        """Write the ``-inf``/``0.0`` pair eager fills and then scatters."""
        row = tl.program_id(0)
        stop = tl.load(stops_ptr + frame * rows + row) != 0
        tl.store(out_ptr + row * 2, tl.where(stop, -float("inf"), 0.0).to(out_ptr.dtype.element_ty))
        tl.store(out_ptr + row * 2 + 1, tl.where(stop, 0.0, -float("inf")).to(out_ptr.dtype.element_ty))


_STATE: dict[tuple, bool] = {}


def _flags(tensor: torch.Tensor) -> torch.Tensor:
    """Bool storage as bytes: Triton takes integer pointers, not ``i1``."""
    return tensor.view(torch.uint8)


def stop_rows_supported(hidden: torch.Tensor, stops: torch.Tensor, frame: int) -> bool:
    """Whether the one-launch continue/stop row can run for this frame."""
    if not hidden.is_cuda or not hidden.dtype.is_floating_point or hidden.ndim != 2:
        return False
    rows = int(hidden.shape[0])
    if rows < 1 or stops.ndim != 2 or stops.dtype is not torch.bool or not stops.is_contiguous():
        return False
    if stops.device != hidden.device or int(stops.shape[1]) != rows or not 0 <= int(frame) < int(stops.shape[0]):
        return False
    return _STATE.get((hidden.device, hidden.dtype)) is True


def build_stop_rows(hidden: torch.Tensor, stops: torch.Tensor, frame: int) -> torch.Tensor:
    """Allocate the row and fill it with one launch; the caller checked support."""
    rows = int(hidden.shape[0])
    out = hidden.new_empty((rows, 2))
    _stop_row_kernel[(rows,)](out, _flags(stops), int(frame), rows, num_warps=1)
    return out


def warmup_stop_rows(hidden: torch.Tensor) -> bool:
    """Compile before graph capture and remember failures per device and dtype."""
    if not HAS_TRITON or not hidden.is_cuda or torch.version.hip is not None or not hidden.is_floating_point():
        return False
    key = (hidden.device, hidden.dtype)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        stops = torch.zeros((1, 2), dtype=torch.bool, device=hidden.device)
        build_stop_rows(hidden.new_empty((2, 2)), stops, 0)
        torch.cuda.current_stream(hidden.device).synchronize()
    except Exception as exc:
        logger.warning("Talker fused stop rows disabled after a kernel failure: %s", exc)
        _STATE[key] = False
        return False
    _STATE[key] = True
    return True
