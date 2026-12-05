# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Head-chunked strict Ulysses with HCCL communication/compute overlap on Ascend NPU.

``ulysses_ce_overlap`` hides the exchange behind attention with NVIDIA copy engines and stream memory
operations. Ascend has neither, so the same pipeline is built from what it does provide: HCCL
collectives that run asynchronously while the compute stream keeps working, plus NPU stream events for
the kernel-to-collective direction.

The rank-local heads are cut into head groups (an equal chunk count, an explicit uneven width tuple, or
the result of the ``auto`` policy), each exchanged with one ``all_to_all_single`` per tensor. Group
``c``'s attention waits for group ``c``'s input exchange, and group ``c``'s output exchange is issued
right after group ``c``'s attention, so the output leaves while group ``c+1`` computes. Every head is
still computed by the same kernel over the same K/V, so the result is bit-identical to plain Ulysses
whenever the kernel's per-head result does not depend on how many heads one call covers; the caller
verifies that per shape and kernel.

The optional query tail overlaps the *last* group's output exchange, which has no following attention to
hide behind: the rows that leave this rank are computed first, one ordinary reverse all-to-all is
submitted with this rank's own block zeroed, the local rows are computed while the exchange runs, and
the local block is overwritten after it completes. HCCL point-to-point hangs here, so the tail keeps a
single collective of the same size.

Ordering is asymmetric because the two directions have different primitives. An event recorded on the
compute stream after a kernel is faithfully observed by the side stream, so attention completion is
propagated with ``Event``. HCCL work submitted with ``async_op=True`` is *not* observable that way -- a
stream event recorded after the submission does not wait for the transfer -- so the communication
completion is taken from the returned ``Work`` objects with ``wait()``. On the tested configuration
(torch_npu 2.10.0.post7, torch 2.10.0, Ascend 910B, one HCCS domain, two ranks), ``wait()`` returns
after the collective completes and orders later work on the calling stream; whether the host thread
blocks or yields while waiting is runtime- and configuration-dependent. The pipeline only relies on
that completion/stream-ordering guarantee, not on host blocking: this group's collective has already
been submitted, so the device has queued work while the caller is inside ``wait()``, and the next
attention is enqueued immediately afterwards.

All staging buffers and the output are owned by the runner and reused across layers and calls. Reuse is
safe because each call starts by ordering the side stream behind the compute stream, which already
contains every earlier read of them.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist

HeadGroups = int | Sequence[int]

# Mirror the dispatch gate: a smaller group's per-peer slice pays more HCCL fixed cost than the
# overlap can hide, so the auto policy only proposes groups that clear this floor.
_MIN_PEER_BYTES = 3 << 20


def _head_widths(heads: int, world: int, groups: HeadGroups) -> tuple[int, ...]:
    """Per-rank head widths for equal chunks (int) or explicit uneven groups."""
    if heads % world:
        raise ValueError(f"heads {heads} not divisible by world size {world}")
    heads_per_rank = heads // world
    if isinstance(groups, int):
        if groups <= 0 or heads % (world * groups):
            raise ValueError(f"heads {heads} not divisible by world size {world} x chunks {groups}")
        return (heads_per_rank // groups,) * groups
    widths = tuple(int(width) for width in groups)
    if not widths or any(width <= 0 for width in widths):
        raise ValueError(f"head group widths must be positive, got {widths}")
    if sum(widths) != heads_per_rank:
        raise ValueError(f"head group widths {widths} must sum to {heads_per_rank} (heads/world)")
    return widths


def auto_candidates(
    seq_local: int,
    heads_per_rank: int,
    head_dim: int,
    element_size: int,
    groups: int,
) -> list[tuple[tuple[int, ...], bool]]:
    """Equal and two uneven splits, each with and without the query tail.

    A candidate is kept only when every group's per-peer slice clears the HCCL cost floor.
    """
    widths: list[tuple[int, ...]] = []
    if groups > 0 and heads_per_rank % groups == 0:
        equal = (heads_per_rank // groups,) * groups
        widths.append(equal)
        if groups == 2 and heads_per_rank >= 3:
            first = max(1, min(heads_per_rank - 1, round(heads_per_rank * 0.6)))
            for candidate in ((first, heads_per_rank - first), (heads_per_rank - first, first)):
                if candidate not in widths:
                    widths.append(candidate)
    floor = -(-_MIN_PEER_BYTES // max(seq_local * head_dim * element_size, 1))
    widths = [w for w in widths if min(w) >= floor]
    if not widths:
        return []
    plans = [(width, False) for width in widths]
    if groups > 1:
        plans.extend((width, True) for width in widths)
    return plans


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
        self.output: torch.Tensor | None = None
        self.tail = False
        self.tail_full: torch.Tensor | None = None
        self.auto_key: tuple | None = None
        self.auto_plan: tuple[tuple[int, ...], bool] | None = None

    def _configure(
        self,
        seq_local: int,
        heads: int,
        head_dim: int,
        groups: HeadGroups,
        dtype: torch.dtype,
        *,
        tail: bool = False,
    ) -> None:
        widths = _head_widths(heads, self.n, groups)
        layout = (seq_local, heads, head_dim, widths, dtype, tail)
        if layout == self.layout:
            return
        n = self.n
        # Preserve the previous buffers until no queued work can still touch them.
        torch.npu.synchronize(self.device)
        self.s, self.h, self.d = seq_local, heads, head_dim
        self.hpr = heads // n
        self.widths = widths
        self.k = len(widths)
        self.offsets = tuple(sum(widths[:i]) for i in range(self.k))
        self.dtype = dtype
        # Forward wire layout: [group] x {q,k,v}, each [dest rank, local seq, batch, group heads, D].
        self.fwd_in = [
            torch.empty((3, n, seq_local, 1, width, head_dim), dtype=dtype, device=self.device) for width in widths
        ]
        self.fwd_out = [
            torch.empty((3, n, seq_local, 1, width, head_dim), dtype=dtype, device=self.device) for width in widths
        ]
        # Reverse wire layout: [group] [source rank, local seq, batch, group heads, D].
        self.rev_staging = [
            torch.empty((n, seq_local, 1, width, head_dim), dtype=dtype, device=self.device) for width in widths
        ]
        self.output = torch.empty((1, seq_local, heads, head_dim), dtype=dtype, device=self.device)
        self.tail = tail and self.k > 1 and n > 1
        self.tail_full = (
            torch.empty((1, n * seq_local, widths[-1], head_dim), dtype=dtype, device=self.device)
            if self.tail
            else None
        )
        while len(self.ev_attn) < self.k:
            self.ev_attn.append(torch.npu.Event())
        self.layout = layout

    def _auto_plan(
        self,
        seq_local: int,
        heads: int,
        head_dim: int,
        groups: int,
        dtype: torch.dtype,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[tuple[int, ...], bool]:
        """Time the candidate plans on the first call for a layout, then freeze the winner."""
        joint = getattr(self, "_joint_kv", None)
        prefix_rows = 0 if joint is None else int(joint[0].shape[1])
        cache_key = (
            seq_local,
            heads,
            head_dim,
            dtype,
            groups,
            prefix_rows,
            bool(getattr(self, "_joint_front", True)),
        )
        if self.auto_key == cache_key and self.auto_plan is not None:
            return self.auto_plan
        heads_per_rank = heads // self.n
        plans = auto_candidates(seq_local, heads_per_rank, head_dim, query.element_size(), groups)
        if joint is not None:
            # The replicated prefix path keeps the query-tail output ownership untested;
            # only time no-tail splits for it.
            plans = [plan for plan in plans if not plan[1]]
        if not plans:
            equal = (heads_per_rank // groups,) * groups if groups > 0 else (heads_per_rank,)
            self.auto_key, self.auto_plan = cache_key, (equal, False)
            return self.auto_plan
        times = []
        for widths, tail in plans:
            self._configure(seq_local, heads, head_dim, widths, dtype, tail=tail)
            self.run(query, key, value, attn_fn)  # warmup outside the timing window
            torch.npu.synchronize(self.device)
            dist.barrier()
            started = time.perf_counter()
            for _ in range(2):
                self.run(query, key, value, attn_fn)
            torch.npu.synchronize(self.device)
            ms = (time.perf_counter() - started) * 1000 / 2
            slowest = torch.tensor([ms], device=self.device, dtype=torch.float32)
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            times.append(float(slowest.item()))
        baseline = plans[0]
        best = min(range(len(plans)), key=times.__getitem__)
        plan = plans[best] if times[best] < times[0] * 0.98 else baseline
        self.auto_key, self.auto_plan = cache_key, plan
        if self.rank == 0:
            print(
                f"[npu-overlap-auto] heads/rank={heads_per_rank} plans={plans} "
                f"ms={[round(t, 3) for t in times]} -> {plan}",
                flush=True,
            )
        return plan

    @torch.compiler.disable
    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        joint_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        joint_front: bool | None = None,
    ) -> torch.Tensor:
        """(1, s, H, D) local Q/K/V -> (1, s, H, D) attention output (a view into the workspace).

        ``joint_kv`` carries the replicated prefix K/V ``(1, P, H, D)``: each head group
        concatenates its own prefix head slice to the exchanged image K/V, so every rank
        runs the same attention math as the standard joint exchange without exchanging
        the prefix.
        """
        s, h, d, k = self.s, self.h, self.d, self.k
        joint_kv = joint_kv if joint_kv is not None else getattr(self, "_joint_kv", None)
        joint_front = joint_front if joint_front is not None else getattr(self, "_joint_front", True)
        n, hpr, widths, offsets = self.n, self.hpr, self.widths, self.offsets
        rank = self.rank
        expected = (1, s, h, d)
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
        # The inputs were produced on the compute stream; everything queued there also covers the
        # previous call's reads of our staging buffers.
        side.wait_stream(compute)

        # Forward: every group's head slice is permuted and submitted; the next group's collective is
        # already on the side stream while the host waits for this one.
        fwd_works: list[list] = []
        with torch.npu.stream(side):
            for c in range(k):
                src = (query, key, value)
                start, width = offsets[c], widths[c]
                works = []
                for t in range(3):
                    # [1, s, H, D] -> this group's [dest rank, s, 1, width, D] block.
                    self.fwd_in[c][t].copy_(
                        src[t].view(1, s, n, hpr, d)[:, :, :, start : start + width, :].permute(2, 1, 0, 3, 4)
                    )
                    works.append(
                        dist.all_to_all_single(self.fwd_out[c][t], self.fwd_in[c][t], group=self.group, async_op=True)
                    )
                fwd_works.append(works)

        # Attention group c waits only for its own exchange; its output exchange is submitted right after.
        rev_works: list = []
        head_blocks = self.output.view(1, s, n, hpr, d)
        tail_local: torch.Tensor | None = None
        for c in range(k):
            width = widths[c]
            for work in fwd_works[c]:
                work.wait()
            q_full = self.fwd_out[c][0].view(1, n * s, width, d)
            k_full = self.fwd_out[c][1].view(1, n * s, width, d)
            v_full = self.fwd_out[c][2].view(1, n * s, width, d)
            k_att, v_att = k_full, v_full
            if joint_kv is not None:
                prefix_k, prefix_v = joint_kv
                start, width_c = offsets[c], width
                p = prefix_k.shape[1]
                prefix_k_c = prefix_k.reshape(1, p, n, hpr, d)[:, :, rank, start : start + width_c, :]
                prefix_v_c = prefix_v.reshape(1, p, n, hpr, d)[:, :, rank, start : start + width_c, :]
                if joint_front:
                    k_att = torch.cat([prefix_k_c, k_full], dim=1)
                    v_att = torch.cat([prefix_v_c, v_full], dim=1)
                else:
                    k_att = torch.cat([k_full, prefix_k_c], dim=1)
                    v_att = torch.cat([v_full, prefix_v_c], dim=1)
            if self.tail and c == k - 1:
                # Query tail: compute the rows that leave this rank first, submit the reverse
                # exchange with this rank's own block zeroed, then compute the local rows while
                # the exchange runs and overwrite that block after it completes.
                full = self.tail_full.view(1, n * s, width, d)
                for dest in range(n):
                    if dest == rank:
                        continue
                    block = attn_fn(q_full[:, dest * s : (dest + 1) * s], k_att, v_att)
                    full[:, dest * s : (dest + 1) * s].copy_(block.reshape(1, s, width, d))
                full[:, rank * s : (rank + 1) * s].zero_()
                self.ev_attn[c].record(compute)
                side.wait_event(self.ev_attn[c])
                with torch.npu.stream(side):
                    rev_works.append(
                        dist.all_to_all_single(
                            self.rev_staging[c], full.view(n, s, 1, width, d), group=self.group, async_op=True
                        )
                    )
                local = attn_fn(q_full[:, rank * s : (rank + 1) * s], k_att, v_att)
                if local.stride(-1) != 1 or local.stride(-2) != d or local.stride(1) != width * d:
                    local = local.contiguous()
                tail_local = local
                continue
            out = attn_fn(q_full, k_att, v_att)
            if out.stride(-1) != 1 or out.stride(-2) != d or out.stride(1) != width * d:
                out = out.contiguous()
            self.ev_attn[c].record(compute)
            side.wait_event(self.ev_attn[c])
            with torch.npu.stream(side):
                rev_works.append(
                    dist.all_to_all_single(
                        self.rev_staging[c], out.view(n, s, 1, width, d), group=self.group, async_op=True
                    )
                )

        # Group c gathers the same head slice from every rank into this rank's rows.
        for c in range(k):
            start, width = offsets[c], widths[c]
            rev_works[c].wait()
            target = head_blocks[0, :, :, start : start + width, :]
            if self.tail and c == k - 1 and tail_local is not None:
                local = tail_local.view(s, width, d)
                received = self.rev_staging[c].view(n, s, width, d)
                for src in range(n):
                    target[:, src].copy_(local if src == rank else received[src])
            else:
                target.copy_(self.rev_staging[c].view(n, s, width, d).permute(1, 0, 2, 3))
        return self.output


_RUNNERS: dict[tuple, NPUOverlapUlysses] = {}


def run_ulysses_overlap_npu(
    pg: dist.ProcessGroup,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    chunks: HeadGroups,
    auto: bool = False,
    tail: bool = False,
    joint_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    joint_front: bool = True,
) -> torch.Tensor:
    _, s, h, d = query.shape
    cache_key = (pg.group_name, query.device)
    runner = _RUNNERS.get(cache_key)
    if runner is None:
        runner = _RUNNERS[cache_key] = NPUOverlapUlysses(pg, device=query.device)
    # ``run`` and the auto plan resolve the prefix from the runner so every probe
    # uses the same joint math as the final call.
    runner._joint_kv = joint_kv
    runner._joint_front = joint_front
    if auto and isinstance(chunks, int):
        widths, tail = runner._auto_plan(s, h, d, chunks, query.dtype, query, key, value, attn_fn)
        runner._configure(s, h, d, widths, query.dtype, tail=tail)
    elif tail:
        runner._configure(s, h, d, chunks, query.dtype, tail=True)
    else:
        runner._configure(s, h, d, chunks, query.dtype)
    return runner.run(query, key, value, attn_fn)


def clear_ulysses_overlap_npu_runners() -> None:
    """Release the runners' staging buffers during worker shutdown."""
    if not _RUNNERS:
        return
    for device in {runner.device for runner in _RUNNERS.values()}:
        torch.npu.synchronize(device)
    _RUNNERS.clear()
