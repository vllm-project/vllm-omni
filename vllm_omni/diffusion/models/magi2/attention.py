# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""MAGI-2 packed-sequence metadata, model attention and Ulysses exchange."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

from .layers import varlen_attention_with_sink
from .parallel import (
    Magi2ParallelGroup,
    get_magi2_ulysses_group,
    scatter_heads_gather_seqlen,
    scatter_seqlen_gather_heads,
)

logger = logging.getLogger(__name__)

# Overlap the QKV pre all-to-all with attention by splitting the Ulysses
# head exchange into ``chunks`` groups on a side stream. Disabled by default
# (0/1 = off). Only the forward (pre) exchange is overlapped; ``post`` stays a
# single collective because its per-peer slice is below the ~3 MiB crossover
# where HCCL's fixed per-collective cost stops dominating.
_MAGI2_OVERLAP_CHUNKS_ENV = "MAGI2_ULYSSES_OVERLAP_CHUNKS"
_MAGI2_OVERLAP_CHECK_ENV = "MAGI2_ULYSSES_OVERLAP_CHECK"

_SIDE_STREAMS: dict = {}
_OVERLAP_VALIDATED: set = set()
_OVERLAP_BAD_LAYOUTS: set = set()

# CCU scheduling (Ascend 950): the overlapped pre all-to-all otherwise runs as an
# ``AivKernel`` on the AIV core and preempts the concurrent QKV ``Slice`` copies.
# ``hccl_op_expansion_mode=5`` (CCU_SCHED) moves it onto the CCU. Opt in with
# ``MAGI2_EP_CCU_SCHED=1``; override with ``MAGI2_EP_HCCL_EXPANSION_MODE`` (default 5).
_CCU_SCHED_ENV = "MAGI2_EP_CCU_SCHED"
_CCU_EXPANSION_MODE_ENV = "MAGI2_EP_HCCL_EXPANSION_MODE"
_CCU_GROUPS: dict[tuple[int, ...], dist.ProcessGroup] = {}
_CCU_DISABLED = False
_CCU_SUBGROUP_WARNED = False


def _ccu_alltoall_group(group: Magi2ParallelGroup) -> dist.ProcessGroup:
    """Return a CCU-scheduled HCCL group for the overlapped pre exchange.

    Falls back to ``group.group`` when disabled, unsupported, capturing a graph, or
    when the subgroup is not the full world (``dist.new_group`` is WORLD-wide).
    """

    global _CCU_DISABLED, _CCU_SUBGROUP_WARNED
    if _CCU_DISABLED or os.environ.get(_CCU_SCHED_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
        return group.group
    if group.group is None or group.world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return group.group
    if torch.npu.is_current_stream_capturing():
        # Never construct a process group while capturing a graph.
        return group.group
    try:
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL
    except Exception:
        logger.warning("%s set but torch_npu ProcessGroupHCCL is unavailable; using default group.", _CCU_SCHED_ENV)
        _CCU_DISABLED = True
        return group.group
    world = dist.get_world_size()
    ranks = tuple(dist.get_process_group_ranks(group.group))
    if set(ranks) != set(range(world)):
        if not _CCU_SUBGROUP_WARNED:
            logger.warning(
                "%s ignored: group ranks %s are not the full world of %d (needs TP=1, DP=1, CFG=1).",
                _CCU_SCHED_ENV,
                ranks,
                world,
            )
            _CCU_SUBGROUP_WARNED = True
        return group.group
    cached = _CCU_GROUPS.get(ranks)
    if cached is None:
        try:
            try:
                mode = int(os.environ.get(_CCU_EXPANSION_MODE_ENV, "5").strip())
            except ValueError:
                mode = 5
            options = ProcessGroupHCCL.Options()
            options.hccl_config = {**options.hccl_config, "hccl_op_expansion_mode": mode}
            cached = dist.new_group(ranks=list(ranks), backend="hccl", pg_options=options)
        except Exception as exc:
            logger.warning("%s group creation failed (%s); using default group.", _CCU_SCHED_ENV, exc)
            _CCU_DISABLED = True
            return group.group
        _CCU_GROUPS[ranks] = cached
    return cached


@dataclass(frozen=True)
class VarlenHandler:
    """Packed-sequence metadata consumed by MAGI-2 attention."""

    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_k: torch.Tensor | None
    max_seqlen_q: int | None = None
    max_seqlen_k: int | None = None

    def resolved(self, q_tokens: int, k_tokens: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        if self.cu_seqlens_q is None:
            cu_q = torch.tensor([0, q_tokens], device="cpu", dtype=torch.int32)
        else:
            cu_q = self.cu_seqlens_q
        if self.cu_seqlens_k is None:
            cu_k = torch.tensor([0, k_tokens], device="cpu", dtype=torch.int32)
        else:
            cu_k = self.cu_seqlens_k
        max_q = self.max_seqlen_q
        max_k = self.max_seqlen_k
        if max_q is None:
            max_q = int(torch.diff(cu_q).max().item()) if cu_q.numel() > 1 else 0
        if max_k is None:
            max_k = int(torch.diff(cu_k).max().item()) if cu_k.numel() > 1 else 0
        return cu_q, cu_k, max_q, max_k


def packed_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen: VarlenHandler,
    *,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the selected platform layer after Ulysses head exchange."""

    bounds_q, bounds_k, max_q, max_k = varlen.resolved(q.shape[0], k.shape[0])
    return varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=bounds_q,
        cu_seqlens_k=bounds_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        softcap=softcap,
        sink=sink,
    )


def _overlap_chunks_from_env() -> int:
    raw = os.environ.get(_MAGI2_OVERLAP_CHUNKS_ENV, "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _exactness_check_from_env() -> bool:
    return os.environ.get(_MAGI2_OVERLAP_CHECK_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _overlap_mismatch_agreed(mismatch: bool, device: torch.device, group: Magi2ParallelGroup | None) -> bool:
    """Reduce the local exactness-mismatch flag over the Ulysses group.

    ``torch.equal`` only sees this rank's output shard, so the fallback
    decision must be collective: without the reduction, a rank whose shard
    matched would keep the chunked exchange while a mismatching rank falls
    back to ``plain()``, splitting the group across two different collective
    sequences and hanging the next all-to-all.
    """

    if group is None or group.world_size <= 1 or group.group is None:
        return mismatch
    if not (dist.is_available() and dist.is_initialized()):
        return mismatch
    flag = torch.tensor(int(mismatch), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.group)
    return bool(flag.item())


def _get_side_stream(device: torch.device):
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _SIDE_STREAMS[device] = stream
    return stream


def _overlap_layout(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    split_sizes: list[int],
    group: Magi2ParallelGroup,
    chunks: int,
    *,
    sink: torch.Tensor | None,
):
    """Return a cache key for the overlapped path, or None when it does not apply."""

    if chunks <= 1 or group.world_size <= 1:
        return None
    if q.device.type != "npu":
        return None
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return None
    if not (q.dtype == k.dtype == v.dtype):
        return None
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        return None
    if sink is not None and sink.shape[-1] != q.shape[1]:
        return None
    world = group.world_size
    if len(split_sizes) != world or split_sizes[group.rank] != q.shape[0]:
        return None
    if k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0]:
        return None
    if k.shape[2] != q.shape[2] or v.shape[2] != q.shape[2]:
        return None
    for tensor in (q, k, v):
        if tensor.shape[1] % (world * chunks):
            return None
    return (sum(split_sizes), q.shape[1], k.shape[1], v.shape[1], q.shape[2], q.dtype, chunks, tuple(split_sizes))


def _ulysses_packed_attention_plain(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen: VarlenHandler,
    split_sizes: list[int],
    *,
    softcap: float,
    sink: torch.Tensor | None,
    group: Magi2ParallelGroup,
) -> torch.Tensor:
    """Current synchronous Ulysses path (also the exactness reference)."""

    if group.world_size > 1:
        q, k, v = scatter_heads_gather_seqlen((q, k, v), split_sizes, group)
        if sink is not None:
            if sink.shape[-1] % group.world_size:
                raise ValueError("attention sink heads must divide across Ulysses ranks")
            sink = torch.chunk(sink, group.world_size, dim=-1)[group.rank].contiguous()
    output = packed_attention_with_sink(q, k, v, varlen, softcap=softcap, sink=sink)
    if group.world_size > 1:
        output = scatter_seqlen_gather_heads(output.contiguous(), split_sizes, group)
        assert isinstance(output, torch.Tensor)
    return output


def _ulysses_packed_attention_overlap(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen: VarlenHandler,
    split_sizes: list[int],
    *,
    softcap: float,
    sink: torch.Tensor | None,
    group: Magi2ParallelGroup,
    chunks: int,
) -> torch.Tensor:
    """Chunked QKV pre exchange overlapped with attention; single post at the end.

    Mirrors ``scatter_heads_gather_seqlen`` but only for a head sub-range per
    chunk, keeping Q/K/V fused into one ``all_to_all_single`` per chunk and the
    uneven sequence ``split_sizes``. The attention output of every chunk keeps
    the framework's ``[S_total, heads_per_rank, D]`` layout so the existing
    ``scatter_seqlen_gather_heads`` post exchange stays unchanged.
    """

    world = group.world_size
    device = q.device
    s_rank = q.shape[0]
    s_total = sum(split_sizes)
    head_dim = q.shape[2]
    hq, hk, hv = q.shape[1], k.shape[1], v.shape[1]
    hpr_q, hpr_k, hpr_v = hq // world, hk // world, hv // world
    hc_q, hc_k, hc_v = hpr_q // chunks, hpr_k // chunks, hpr_v // chunks
    fused_hc = hc_q + hc_k + hc_v

    compute = torch.npu.current_stream(device)
    side = _get_side_stream(device)
    # Inputs were produced on the compute stream; make the side stream observe them.
    side.wait_stream(compute)
    # Optionally move the collective off the AIV core (CCU scheduling). Resolve
    # before entering the side stream so any process-group creation stays off it.
    comm_group = _ccu_alltoall_group(group)

    outs = [torch.empty((s_total, fused_hc, head_dim), dtype=q.dtype, device=device) for _ in range(chunks)]
    works: list = []
    # Keep every fused pre-input alive until the matching async exchange is
    # waited on; ``permute().reshape()`` + ``torch.cat`` materialises a fresh
    # buffer per chunk, so the tensor must outlive the in-flight all-to-all.
    pre_inputs: list[torch.Tensor] = []
    with torch.npu.stream(side):
        for c in range(chunks):
            # Fuse this chunk's Q/K/V head range into one contiguous pre buffer.
            # ``permute().reshape()`` + ``torch.cat`` is cheaper on NPU than a
            # strided ``copy_`` into a persistent buffer (which lowers to a slow
            # ViewCopy), so keep the materialising path.
            parts = [
                tensor.view(s_rank, world, hpr, head_dim)[:, :, c * hc : (c + 1) * hc, :]
                .permute(1, 0, 2, 3)
                .reshape(world * s_rank, hc, head_dim)
                for tensor, hpr, hc in ((q, hpr_q, hc_q), (k, hpr_k, hc_k), (v, hpr_v, hc_v))
            ]
            fused = torch.cat(parts, dim=1).contiguous()
            pre_inputs.append(fused)
            works.append(
                dist.all_to_all_single(
                    outs[c],
                    fused,
                    output_split_sizes=split_sizes,
                    input_split_sizes=[s_rank] * world,
                    group=comm_group,
                    async_op=True,
                )
            )

    chunk_outputs: list[torch.Tensor] = []
    for c in range(chunks):
        works[c].wait()
        block = outs[c]
        # Keep the three cheap slice copies. A single permute-copy to
        # [3, S_total, hc, D] lowers to a bandwidth-poor Transpose kernel on NPU
        # (measured ~1 ms/op, ~+90 ms/step), far worse than these slices.
        q_c = block[:, :hc_q, :].contiguous()
        k_c = block[:, hc_q : hc_q + hc_k, :].contiguous()
        v_c = block[:, hc_q + hc_k :, :].contiguous()
        sink_c = None
        if sink is not None:
            base = group.rank * hpr_q
            sink_c = sink[:, base + c * hc_q : base + (c + 1) * hc_q].contiguous()
        chunk_outputs.append(packed_attention_with_sink(q_c, k_c, v_c, varlen, softcap=softcap, sink=sink_c))

    # Concatenating the per-chunk outputs restores the plain-Ulysses per-rank
    # head layout, so the existing (unchunked) post exchange applies as-is.
    merged = torch.cat(chunk_outputs, dim=1).contiguous()
    return scatter_seqlen_gather_heads(merged, split_sizes, group)


def ulysses_packed_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen: VarlenHandler,
    split_sizes: list[int] | torch.Tensor,
    *,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    group: Magi2ParallelGroup | None = None,
) -> torch.Tensor:
    """MAGI-2 attention with Ulysses CP/head exchange.

    Set ``MAGI2_ULYSSES_OVERLAP_CHUNKS=N`` (N>1, NPU) to hide the QKV pre
    all-to-all behind attention; default off keeps the synchronous path.
    ``MAGI2_ULYSSES_OVERLAP_CHECK=1`` runs the plain path per new shape and
    falls back for that shape on any mismatch (bit-exact guard).
    """

    group = group or get_magi2_ulysses_group()
    if isinstance(split_sizes, torch.Tensor):
        split_sizes = [int(v) for v in split_sizes.detach().cpu().tolist()]

    chunks = _overlap_chunks_from_env()
    layout = _overlap_layout(q, k, v, split_sizes, group, chunks, sink=sink)

    def plain() -> torch.Tensor:
        return _ulysses_packed_attention_plain(
            q, k, v, varlen, split_sizes, softcap=softcap, sink=sink, group=group
        )

    if layout is None or layout in _OVERLAP_BAD_LAYOUTS:
        return plain()

    output = _ulysses_packed_attention_overlap(
        q, k, v, varlen, split_sizes, softcap=softcap, sink=sink, group=group, chunks=chunks
    )

    if _exactness_check_from_env() and layout not in _OVERLAP_VALIDATED:
        _OVERLAP_VALIDATED.add(layout)
        reference = plain()
        mismatch = _overlap_mismatch_agreed(not torch.equal(output, reference), output.device, group)
        if mismatch:
            _OVERLAP_BAD_LAYOUTS.add(layout)
            logger.warning(
                "MAGI-2 Ulysses overlap output differs from plain Ulysses for layout %r; "
                "disabling overlap for this shape (set %s=0 to silence).",
                layout,
                _MAGI2_OVERLAP_CHUNKS_ENV,
            )
            return reference
    return output


class Magi2PackedAttentionKernel(nn.Module):
    """Model kernel plugged into the shared diffusion Attention contract."""

    def __init__(self, softcap: float) -> None:
        super().__init__()
        self.softcap = softcap

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            raise ValueError("MAGI-2 packed attention requires attention metadata")
        varlen = attn_metadata.extra.get("magi2_varlen")
        split_sizes = attn_metadata.extra.get("magi2_split_sizes")
        sink = attn_metadata.extra.get("magi2_sink")
        if not isinstance(varlen, VarlenHandler):
            raise TypeError("magi2_varlen must be a VarlenHandler")
        if not isinstance(split_sizes, (list, torch.Tensor)):
            raise TypeError("magi2_split_sizes must be a list or tensor")
        if sink is not None and not isinstance(sink, torch.Tensor):
            raise TypeError("magi2_sink must be a tensor or None")
        return ulysses_packed_attention_with_sink(
            query,
            key,
            value,
            varlen,
            split_sizes,
            softcap=self.softcap,
            sink=sink,
        )


__all__ = [
    "VarlenHandler",
    "Magi2PackedAttentionKernel",
    "packed_attention_with_sink",
    "ulysses_packed_attention_with_sink",
]
