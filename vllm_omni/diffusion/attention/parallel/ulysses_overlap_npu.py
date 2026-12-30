# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Head-chunked strict Ulysses with HCCL communication/compute overlap on Ascend NPU.

``ulysses_ce_overlap`` hides the exchange behind attention with NVIDIA copy engines and stream memory
operations. Ascend has neither, so the same pipeline is built from what it does provide: HCCL
collectives that run asynchronously while the compute stream keeps working, plus NPU stream events for
the kernel-to-collective direction.

The rank-local heads are cut into ``chunks`` groups, each exchanged with one ``all_to_all_single`` per
tensor. Chunk ``c``'s attention waits for chunk ``c``'s input exchange, and chunk ``c``'s output
exchange is issued right after chunk ``c``'s attention, so the output leaves while chunk ``c+1``
computes. Every head is still computed by the same kernel over the same K/V, so the result is
bit-identical to plain Ulysses whenever the kernel's per-head result does not depend on how many heads
one call covers; the caller verifies that per shape and kernel.

Ordering is asymmetric because the two directions have different primitives. An event recorded on the
compute stream after a kernel is faithfully observed by the side stream, so attention completion is
propagated with ``Event``. HCCL work submitted with ``async_op=True`` is *not* observable that way -- a
stream event recorded after the submission does not wait for the transfer -- so the communication
completion is taken from the returned ``Work`` objects with ``wait()``. On the tested configuration
(torch_npu 2.10.0.post7, torch 2.10.0, Ascend 910B, one HCCS domain, two ranks), ``wait()`` returns
after the collective completes and orders later work on the calling stream; whether the host thread
blocks or yields while waiting is runtime- and configuration-dependent. The pipeline only relies on
that completion/stream-ordering guarantee, not on host blocking: this chunk's collective has already
been submitted, so the device has queued work while the caller is inside ``wait()``, and the next
attention is enqueued immediately afterwards.

All staging buffers and the output are owned by the runner and reused across layers and calls.
The side stream waits for the compute stream to finish any prior reads before packing.
Each reverse exchange follows its attention event.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import accumulate

import torch
import torch.distributed as dist


class NPUOverlapUlysses:
    """One runner per (group, device); ``run`` once per attention layer from one compute stream."""

    def __init__(self, group: dist.ProcessGroup, *, device: torch.device) -> None:
        self.group = group
        self.n = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.device = torch.device(device)
        self.stream = torch.npu.Stream(device=self.device)
        self.ev_attn: list[torch.npu.Event] = []
        self.layout: tuple | None = None
        self.fwd_in: list[torch.Tensor] = []
        self.fwd_out: list[torch.Tensor] = []
        self.rev_staging: list[torch.Tensor] = []
        self.output: torch.Tensor

    def _configure(
        self,
        seq_local: int,
        heads: int,
        head_dim: int,
        chunks: int,
        dtype: torch.dtype,
        partitions: int = 1,
        chunk_sizes: tuple[int, ...] | None = None,
    ) -> None:
        """Rebuild the workspace when the QKV shape, dtype or ordered chunk layout changes.

        Raise ValueError if the chunks cannot partition each rank's heads.
        Drain queued work before replacing the buffers for a valid new layout.
        """
        layout = (seq_local, heads, head_dim, chunks, dtype, partitions, chunk_sizes)
        if layout == self.layout:
            return
        n = self.n
        if partitions > 1 and (partitions != n * chunks or chunk_sizes is not None):
            raise ValueError("Pre-partitioned QKV requires one equal partition per rank and chunk")
        if chunk_sizes is None:
            if chunks <= 0 or heads % (n * chunks):
                raise ValueError(f"heads {heads} not divisible by world size {n} x chunks {chunks}")
            chunk_sizes = (heads // (n * chunks),) * chunks
        elif (
            len(chunk_sizes) != chunks
            or any(type(w) is not int or w <= 0 for w in chunk_sizes)
            or sum(chunk_sizes) * n != heads
        ):
            raise ValueError(f"expected {chunks} positive chunk sizes covering {heads} heads across {n} ranks")
        # Preserve the previous buffers until no queued work can still touch them.
        torch.npu.synchronize(self.device)
        self.s, self.h, self.d = seq_local, heads, head_dim
        self.hpr = heads // n
        self.ranges = tuple(zip(accumulate(chunk_sizes, initial=0), chunk_sizes))
        self.dtype = dtype
        self.grouped = partitions > 1
        # Forward wire layout: [chunk] x {q,k,v}, each [dest rank, local seq, batch, chunk heads, D].
        self.fwd_out = [
            torch.empty((3, n, seq_local, 1, w, head_dim), dtype=dtype, device=self.device) for w in chunk_sizes
        ]
        self.fwd_in = [] if self.grouped else [torch.empty_like(x) for x in self.fwd_out]
        # Reverse wire layout: [chunk] [source rank, local seq, batch, chunk heads, D].
        self.rev_staging = [
            torch.empty((n, seq_local, 1, w, head_dim), dtype=dtype, device=self.device) for w in chunk_sizes
        ]
        self.output = torch.empty((1, seq_local, heads, head_dim), dtype=dtype, device=self.device)
        while len(self.ev_attn) < chunks:
            self.ev_attn.append(torch.npu.Event())
        self.layout = layout

    @torch.compiler.disable
    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Accept BSND or contiguous [chunks * ranks, S, chunk_heads, D] and restore BSND."""
        s, h, d, k = self.s, self.h, self.d, len(self.ranges)
        n, hpr, hc = self.n, self.hpr, self.ranges[0][1]
        expected = (k * n, s, hc, d) if self.grouped else (1, s, h, d)
        for x in (query, key, value):
            if tuple(x.shape) != expected or x.dtype != self.dtype or x.stride(-1) != 1 or x.stride(-2) != d:
                raise ValueError(
                    f"expected {expected} {self.dtype} with dense heads, got {tuple(x.shape)} {x.stride()}"
                )
            # The head block only has to be contiguous (stride(-2)=d, stride(-1)=1) for
            # ``.view(..., n, hpr, d)``; a slice of a fused QKV projection keeps a larger
            # stride(1) and is still copied correctly.

        compute = torch.npu.current_stream(self.device)
        side = self.stream
        side.wait_stream(compute)

        fwd_works: list[list] = []
        with torch.npu.stream(side):
            for c, (start, hc) in enumerate(self.ranges):
                works = []
                for t, tensor in enumerate((query, key, value)):
                    if self.grouped:
                        send = tensor.view(k, n, s, 1, hc, d)[c]
                    else:
                        send = self.fwd_in[c][t]
                        heads = tensor.view(1, s, n, hpr, d)
                        send.copy_(heads[:, :, :, start : start + hc, :].permute(2, 1, 0, 3, 4))
                    works.append(dist.all_to_all_single(self.fwd_out[c][t], send, group=self.group, async_op=True))
                fwd_works.append(works)

        # Attention chunk c waits only for its own exchange; its output exchange is submitted right after.
        rev_works: list = []
        if self.grouped:
            head_blocks = self.output.view(s, k, n, hc, d).unbind(1)
        else:
            blocks = self.output.view(s, n, hpr, d)
            head_blocks = tuple(blocks[:, :, start : start + width] for start, width in self.ranges)
        for c, (_, hc) in enumerate(self.ranges):
            for work in fwd_works[c]:
                work.wait()
            out = attn_fn(
                self.fwd_out[c][0].view(1, n * s, hc, d),
                self.fwd_out[c][1].view(1, n * s, hc, d),
                self.fwd_out[c][2].view(1, n * s, hc, d),
            )
            if out.stride(-1) != 1 or out.stride(-2) != d or out.stride(1) != hc * d:
                out = out.contiguous()
            self.ev_attn[c].record(compute)
            side.wait_event(self.ev_attn[c])
            with torch.npu.stream(side):
                rev_works.append(
                    dist.all_to_all_single(
                        self.rev_staging[c], out.view(n, s, 1, hc, d), group=self.group, async_op=True
                    )
                )

        # Chunk c gathers the same head slice from every rank into this rank's rows.
        for c, (_, hc) in enumerate(self.ranges):
            rev_works[c].wait()
            head_blocks[c].copy_(self.rev_staging[c].view(n, s, hc, d).permute(1, 0, 2, 3))
        return self.output


_RUNNERS: dict[tuple, NPUOverlapUlysses] = {}


def run_ulysses_overlap_npu(
    pg: dist.ProcessGroup,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    chunks: int,
    chunk_sizes: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Apply attn_fn to each exchanged QKV group and return the runner's reusable output.

    All ranks in pg must use the same chunks and ordered chunk_sizes.
    Invalid partitions raise ValueError before the first exchange.
    """
    partitions, s, heads_per_partition, d = query.shape
    cache_key = (pg.group_name, query.device)
    runner = _RUNNERS.get(cache_key)
    if runner is None:
        runner = _RUNNERS[cache_key] = NPUOverlapUlysses(pg, device=query.device)
    runner._configure(s, heads_per_partition * partitions, d, chunks, query.dtype, partitions, chunk_sizes)
    return runner.run(query, key, value, attn_fn)


def clear_ulysses_overlap_npu_runners() -> None:
    """Release the runners' staging buffers during worker shutdown."""
    if not _RUNNERS:
        return
    for device in {runner.device for runner in _RUNNERS.values()}:
        torch.npu.synchronize(device)
    _RUNNERS.clear()
