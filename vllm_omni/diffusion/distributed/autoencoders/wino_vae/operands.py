# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host-side checks of the operands a WinoVae kernel reads and writes by raw address.

The kernels trust what they are handed: a pointer on another device or in host memory, a start
off the alignment a kernel was compiled for, or an output overlapping an input another thread
still has to read is undefined behaviour on the device, not an error. The launchers run these
checks first. Torch only, so the call-site modules import without the CuTe DSL.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch


def check_aligned(align: int, **tensors: torch.Tensor | None) -> None:
    """Reject tensors whose data does not start on an ``align``-byte boundary (the kernels
    load and store whole vectors)."""
    for name, t in tensors.items():
        if t is not None and t.data_ptr() % align:
            raise ValueError(f"{name} must be {align}-byte aligned")


def check_device(device: torch.device, **tensors: torch.Tensor | None) -> int:
    """Every tensor given lives on ``device``, a CUDA device; returns its index."""
    if device.type != "cuda":
        raise ValueError(f"the WinoVae kernels run on CUDA tensors, got {device}")
    index = device.index if device.index is not None else torch.accelerator.current_device_index()
    for name, t in tensors.items():
        if t is not None and (t.device.type != "cuda" or t.device.index != index):
            raise ValueError(f"{name} is on {t.device}, the launch is on cuda:{index}")
    return index


def _span(t: torch.Tensor) -> tuple[int, int] | None:
    """The bytes ``[start, end)`` ``t``'s elements cover, None when it has none."""
    if t.numel() == 0:
        return None
    lo = hi = 0
    for size, stride in zip(t.shape, t.stride()):
        reach = (size - 1) * stride
        if reach < 0:
            lo += reach
        else:
            hi += reach
    item = t.element_size()
    return t.data_ptr() + lo * item, t.data_ptr() + (hi + 1) * item


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride() and a.dtype == b.dtype


def check_disjoint(
    writes: Mapping[str, torch.Tensor | None],
    reads: Mapping[str, torch.Tensor | None],
    in_place: Iterable[tuple[str, str]] = (),
) -> None:
    """No output shares a byte with an input or with another output. ``in_place`` names the
    ``(output, input)`` pairs a kernel may run in place on: each thread reads its element before
    it writes it, so the pair may be the very same view (any other overlap is still refused).
    Conservative: two views interleaving without a common element (every other row of one
    buffer, say) are refused too."""
    allowed = set(in_place)
    spans = {name: (t, _span(t)) for name, t in {**reads, **writes}.items() if t is not None}
    for out_name, out in writes.items():
        if out is None:
            continue
        out_span = spans[out_name][1]
        if out_span is None:
            continue
        for other_name, (other, other_span) in spans.items():
            if other_name == out_name or other_span is None:
                continue
            if out_span[0] >= other_span[1] or other_span[0] >= out_span[1]:
                continue
            if (out_name, other_name) in allowed and _same_view(out, other):
                continue
            kind = "output" if other_name in writes else "input"
            raise ValueError(f"{out_name} overlaps the {kind} {other_name}; the kernel would race on it")


__all__ = ["check_aligned", "check_device", "check_disjoint"]
