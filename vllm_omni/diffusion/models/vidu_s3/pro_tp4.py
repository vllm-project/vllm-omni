# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Collectives for the Vidu S3 Pro four-rank sequence and head layouts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .pro_transfer import before_collective, rank_local


def guard_text_reductions(encoder: nn.Module) -> None:
    """Vote after each local T5Gemma projection, before the usual vLLM TP reduction.

    Vidu uses a BF16 vocabulary shard and bias-free row projections on the
    default TP group. Return their partial outputs to a hook so a failed
    lookup, attention or MLP can stop the other ranks before AllReduce.
    """
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    def reduce_partial(module, args, output):
        if isinstance(output, tuple):
            partial, bias = output
            before_collective("text projection")
            return tensor_model_parallel_all_reduce(partial), bias
        before_collective("text embedding")
        return tensor_model_parallel_all_reduce(output)

    for layer in encoder.modules():
        if (
            isinstance(layer, (VocabParallelEmbedding, RowParallelLinear))
            and layer.tp_size > 1
            and layer.reduce_results
        ):
            layer.reduce_results = False
            layer.register_forward_hook(reduce_partial)


def _pack(codes: Tensor, scales: Tensor, peers: int) -> Tensor:
    """Keep the exact FP32 scale bits next to the INT8 rows for each destination."""
    return torch.cat((codes.reshape(peers, -1), scales.contiguous().view(torch.int8).reshape(peers, -1)), dim=1)


def gather_rows(
    quantize: Callable[[], tuple[Tensor, Tensor]],
    counts: tuple[int, ...],
    group: dist.ProcessGroup,
    *,
    cpu_group: dist.ProcessGroup,
    audio: Tensor | None = None,
    source: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Gather row-quantized activations, optionally relaying the last layer's BF16 audio residual.

    The backbone uses one scale per row, the refiner one per group of 64
    channels. Pad only the wire packet when token counts differ by rank.
    Copy out the small residual so it cannot retain the full video packet.
    """
    with rank_local(cpu_group, "INT8 gather preparation"):
        codes, scales = quantize()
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


def exchange_heads(
    quantize: Callable[[], tuple[Tensor, Tensor]],
    rows: int,
    group: dist.ProcessGroup,
    *,
    cpu_group: dist.ProcessGroup,
) -> tuple[Tensor, Tensor]:
    """[global rows, local heads] -> [local rows, all heads], grouping scales in the same order."""
    with rank_local(cpu_group, "INT8 head exchange preparation"):
        codes, scales = quantize()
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


@contextmanager
def _overlap(work: dist.Work | None, cpu_group: dist.ProcessGroup, operation: str) -> Iterator[None]:
    """Drain the previous collective and agree on local success before launching the next one."""
    with rank_local(cpu_group, operation):
        try:
            yield
        finally:
            if work is not None:
                work.wait()


def split_experts(
    run: Callable[[Tensor, Tensor, Tensor], Tensor],
    group: dist.ProcessGroup,
    gathered: Tensor,
    weights: Tensor,
    indices: Tensor,
    *,
    cpu_group: dist.ProcessGroup,
    audio: tuple[Tensor, tuple[int, ...], Callable[[Tensor], Tensor]] | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run the router once upstream, then overlap each reduction with independent work.

    Both halves must be rank-major. Splitting the global sequence at the
    midpoint would scatter each rank's output to the wrong destination.
    """
    rows, width = gathered.size(0) // 4, gathered.size(1)
    half = rows // 2

    def compute(offset: int) -> Tensor:
        x, w, i = (t.view(4, rows, -1)[:, offset : offset + half].flatten(0, 1) for t in (gathered, weights, indices))
        return run(x, w, i).contiguous()

    work = None
    if audio is not None:
        with rank_local(cpu_group, "MoE audio gather preparation"):
            local, counts, project = audio
            stride = max(counts)
            padded = F.pad(local, (0, 0, 0, stride - local.size(0)))
            packed = local.new_empty((len(counts) * stride, local.size(1)))
        work = dist.all_gather_into_tensor(packed, padded, group=group, async_op=True)
    with _overlap(work, cpu_group, "first MoE batch"):
        result = gathered.new_empty((rows, width))
        first_out, second_out = result[:half], result[half:]
        first = compute(0)

    work = dist.reduce_scatter_tensor(first_out, first, group=group, async_op=True)
    with _overlap(work, cpu_group, "second MoE batch"):
        second = compute(half)

    work = dist.reduce_scatter_tensor(second_out, second, group=group, async_op=True)
    if audio is None:
        work.wait()
        return result, None
    with _overlap(work, cpu_group, "MoE audio projection"):
        inputs = torch.cat([packed[i * stride : i * stride + n] for i, n in enumerate(counts)])
        partial = project(inputs)
    return result, partial
