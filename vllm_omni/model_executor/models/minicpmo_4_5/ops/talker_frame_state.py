# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

if HAS_TRITON:

    @triton.jit(do_not_specialize=["frame", "rows"])
    def _stop_row_kernel(out_ptr, stops_ptr, frame, rows):
        row = tl.program_id(0)
        stop = tl.load(stops_ptr + frame * rows + row) != 0
        tl.store(out_ptr + row * 2, tl.where(stop, -float("inf"), 0.0).to(out_ptr.dtype.element_ty))
        tl.store(out_ptr + row * 2 + 1, tl.where(stop, 0.0, -float("inf")).to(out_ptr.dtype.element_ty))


_STATE: dict[tuple, bool] = {}


def stop_rows_supported(hidden: torch.Tensor, stops: torch.Tensor, frame: int) -> bool:
    if hidden.ndim != 2 or not _STATE.get((hidden.device, hidden.dtype), False):
        return False
    rows = int(hidden.shape[0])
    if rows < 1 or stops.ndim != 2 or stops.dtype is not torch.bool or not stops.is_contiguous():
        return False
    if stops.device != hidden.device or int(stops.shape[1]) != rows or not 0 <= int(frame) < int(stops.shape[0]):
        return False
    return True


def _launch(out: torch.Tensor, stops: torch.Tensor, frame: int) -> torch.Tensor:
    rows = out.shape[0]
    _stop_row_kernel[(rows,)](out, stops.view(torch.uint8), int(frame), rows, num_warps=1)
    return out


def warmup_stop_rows(device: torch.device, dtype: torch.dtype) -> bool:
    if not HAS_TRITON or device.type != "cuda" or torch.version.hip is not None or not dtype.is_floating_point:
        return False
    if device.index is None:
        device = torch.device(device.type, torch.accelerator.current_device_index())
    key = (device, dtype)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        stops = torch.zeros((1, 2), dtype=torch.bool, device=device)
        _launch(torch.empty((2, 2), device=device, dtype=dtype), stops, 0)
        torch.cuda.current_stream(device).synchronize()
    except Exception as exc:
        logger.warning("Talker fused stop rows disabled after a kernel failure: %s", exc)
        _STATE[key] = False
        return False
    _STATE[key] = True
    return True


def build_stop_rows(hidden: torch.Tensor, stops: torch.Tensor, frame: int) -> torch.Tensor:
    if stop_rows_supported(hidden, stops, frame):
        try:
            return _launch(hidden.new_empty((hidden.shape[0], 2)), stops, frame)
        except Exception as exc:
            _STATE[hidden.device, hidden.dtype] = False
            logger.warning("Talker stop-row launch failed, reverting to eager: %s", exc)
    out = hidden.new_full((hidden.shape[0], 2), float("-inf"))
    return out.scatter_(1, stops[frame, :, None].long(), 0.0)
