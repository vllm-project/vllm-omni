# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collectives for the Vidu S3 Pro four-rank sequence and head layouts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F


@contextmanager
def rank_local(cpu_group: dist.ProcessGroup | None, operation: str) -> Iterator[None]:
    """Report host-side failures to peers before their next device collective.

    Use the existing Gloo group so checking a small status word never drains
    the device stream. A failing rank keeps its original exception. Other
    profiles omit the group and perform no status exchange.
    """
    if cpu_group is None:
        yield
        return
    failed = torch.zeros(1, device="cpu", dtype=torch.int32)
    try:
        yield
    except Exception:
        failed.fill_(1)
        raise
    finally:
        dist.all_reduce(failed, group=cpu_group)
    if failed.item():
        raise RuntimeError(f"Vidu S3 {operation} failed on another TP rank")


def _pack(codes: Tensor, scales: Tensor, peers: int) -> Tensor:
    """Keep the exact FP32 scale bits next to the INT8 rows for each destination."""
    return torch.cat((codes.reshape(peers, -1), scales.contiguous().view(torch.int8).reshape(peers, -1)), dim=1)


def gather_rows(
    codes: Tensor,
    scales: Tensor,
    counts: tuple[int, ...],
    group: dist.ProcessGroup,
    *,
    audio: Tensor | None = None,
    source: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Gather row-quantized activations, optionally relaying the last layer's BF16 audio residual.

    The backbone uses one scale per row, the refiner one per group of 64
    channels. Pad only the wire packet when token counts differ by rank.
    Copy out the small residual so it cannot retain the full video packet.
    """
    rows, width = codes.shape
    groups = scales.numel() // rows
    stride = width + 4 * groups
    max_rows = max(counts)
    packet = _pack(codes, scales, 1).flatten()
    if rows < max_rows:
        packet = F.pad(packet, (0, (max_rows - rows) * stride))
    if source is not None and audio is not None:
        side = audio.contiguous().view(torch.int8).flatten()
        packet = torch.cat((packet, side if dist.get_rank(group) == source else torch.zeros_like(side)))
    received = packet.new_empty(len(counts) * packet.numel())
    dist.all_gather_into_tensor(received, packet, group=group)
    packets = received.view(len(counts), -1)
    if source is not None and audio is not None:
        audio = packets[source, max_rows * stride :].view(audio.dtype).view_as(audio).clone()
    if min(counts) == max_rows:
        quantized = packets[:, : max_rows * width].contiguous()
        scale_bytes = packets[:, max_rows * width : max_rows * stride].contiguous()
    else:
        quantized = torch.cat([part[: n * width] for part, n in zip(packets, counts, strict=True)])
        scale_bytes = torch.cat([part[n * width : n * stride] for part, n in zip(packets, counts, strict=True)])
    return quantized.view(-1, width), scale_bytes.view(torch.float32).view(-1, groups), audio


def exchange_heads(codes: Tensor, scales: Tensor, rows: int, group: dist.ProcessGroup) -> tuple[Tensor, Tensor]:
    """[global rows, local heads] -> [local rows, all heads], grouping scales in the same order."""
    peers = codes.shape[0] // rows
    width = codes.shape[1]
    send = _pack(codes, scales, peers)
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    local = received[:, : rows * width].view(peers, rows, width)
    factors = received[:, rows * width :].view(torch.float32).view(peers, rows, -1)
    return (
        local.transpose(0, 1).reshape(rows, -1).contiguous(),
        factors.transpose(1, 2).reshape(-1, rows).contiguous(),
    )


def split_experts(
    run: Callable[[Tensor, Tensor, Tensor], Tensor],
    group: dist.ProcessGroup,
    gathered: Tensor,
    weights: Tensor,
    indices: Tensor,
    *,
    audio: tuple[Tensor, tuple[int, ...], Callable[[Tensor], Tensor]] | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run the router once upstream, then overlap each reduction with independent work.

    Both halves must be rank-major. Splitting the global sequence at the
    midpoint would scatter each rank's output to the wrong destination.
    """
    rows, width = gathered.size(0) // 4, gathered.size(1)
    half = rows // 2
    result = gathered.new_empty((rows, width))

    def compute(offset: int) -> Tensor:
        x, w, i = (t.view(4, rows, -1)[:, offset : offset + half].flatten(0, 1) for t in (gathered, weights, indices))
        return run(x, w, i).contiguous()

    work = None
    if audio is not None:
        local, counts, project = audio
        stride = max(counts)
        padded = F.pad(local, (0, 0, 0, stride - local.size(0)))
        packed = local.new_empty((len(counts) * stride, local.size(1)))
        work = dist.all_gather_into_tensor(packed, padded, group=group, async_op=True)
    try:
        first = compute(0)
    finally:
        if work is not None:
            work.wait()

    work = dist.reduce_scatter_tensor(result[:half], first, group=group, async_op=True)
    try:
        second = compute(half)
    finally:
        work.wait()

    partial = None
    work = dist.reduce_scatter_tensor(result[half:], second, group=group, async_op=True)
    try:
        if audio is not None:
            inputs = torch.cat([packed[i * stride : i * stride + n] for i, n in enumerate(counts)])
            partial = project(inputs)
    finally:
        work.wait()
    return result, partial
