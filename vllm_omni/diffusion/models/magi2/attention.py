# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""MAGI-2 packed-sequence metadata, model attention and Ulysses exchange."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

from .configuration_magi2 import Magi2NpuOptions
from .layers import varlen_attention_with_sink
from .parallel import (
    Magi2ParallelGroup,
    get_magi2_ulysses_group,
    scatter_heads_gather_seqlen,
    scatter_seqlen_gather_heads,
)

logger = logging.getLogger(__name__)

_SIDE_STREAMS: dict = {}
_OVERLAP_CHECK_TIMEOUT_S = 60.0
_OVERLAP_VALIDATED: set = set()
_OVERLAP_BAD_LAYOUTS: set = set()

_CCU_GROUPS: dict[dist.ProcessGroup, dist.ProcessGroup] = {}
_CCU_SUBGROUP_WARNED = False


def _ccu_options():
    from torch_npu._C._distributed_c10d import ProcessGroupHCCL

    options = ProcessGroupHCCL.Options()
    options.hccl_config = {**options.hccl_config, "hccl_op_expansion_mode": 5}
    return options


def _ccu_alltoall_group(group: Magi2ParallelGroup, device: torch.device) -> dist.ProcessGroup:
    global _CCU_SUBGROUP_WARNED
    original = group.group
    if original is None or group.world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return original
    if torch.npu.is_current_stream_capturing():
        return original
    if original in _CCU_GROUPS:
        return _CCU_GROUPS[original]
    world = dist.get_world_size()
    ranks = tuple(dist.get_process_group_ranks(group.group))
    if set(ranks) != set(range(world)):
        if not _CCU_SUBGROUP_WARNED:
            logger.warning(
                "MAGI-2 overlap uses the original communicator for subgroup %s (world size %d).",
                ranks,
                world,
            )
            _CCU_SUBGROUP_WARNED = True
        return group.group
    try:
        options = _ccu_options()
    except Exception as exc:
        logger.warning("CCU options unavailable: %s", exc)
        options = None
    if _overlap_mismatch_agreed(options is None, device, group):
        _CCU_GROUPS[original] = original
        return original

    candidate = None
    error = None
    try:
        candidate = dist.new_group(ranks=list(ranks), backend="hccl", pg_options=options)
    except Exception as exc:
        error = exc
    if _overlap_mismatch_agreed(candidate is None, device, group):
        raise RuntimeError("MAGI-2 CCU group creation failed on at least one rank") from error
    _CCU_GROUPS[original] = candidate
    return candidate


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
    mxfp8: bool = False,
) -> torch.Tensor:
    """Run the selected platform layer after Ulysses head exchange."""

    bounds_q, bounds_k, max_q, max_k = varlen.resolved(q.shape[0], k.shape[0])
    if mxfp8:
        from .layers.npu.attention_ops import mxfp8_attention_with_sink

        if softcap > 0 or not torch.equal(bounds_q, bounds_k):
            raise NotImplementedError("Preview MXFP8 requires packed self-attention without softcap")
        return mxfp8_attention_with_sink(q, k, v, bounds_q, sink)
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


def _overlap_mismatch_agreed(mismatch: bool, device: torch.device, group: Magi2ParallelGroup | None) -> bool:
    """Reduce the local exactness-mismatch flag over the Ulysses group.

    ``torch.equal`` only sees this rank's shard: divergent fallback decisions
    would split the group across two collective sequences and hang the next
    all-to-all.
    """

    if group is None or group.world_size <= 1 or group.group is None:
        return mismatch
    if not (dist.is_available() and dist.is_initialized()):
        return mismatch
    flag = torch.tensor(int(mismatch), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group.group)
    return bool(flag.item())


def _start_overlap_watchdog() -> threading.Timer:
    watchdog = threading.Timer(_OVERLAP_CHECK_TIMEOUT_S, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    return watchdog


@contextmanager
def _overlap_check_deadline(group: Magi2ParallelGroup) -> Iterator[None]:
    """Cover the first exchange, reference, vote and cache update with one deadline."""
    if group.world_size <= 1:
        yield
        return

    watchdog = _start_overlap_watchdog()
    try:
        yield
    except Exception as exc:
        logger.exception("MAGI-2 distributed overlap validation failed on rank %d", group.rank)
        raise SystemExit(70) from exc
    watchdog.cancel()
    watchdog.join()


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
    if q.device.type != "npu" or torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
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
    return (group.group, q.shape[1], k.shape[1], v.shape[1], q.shape[2], q.dtype, chunks, tuple(split_sizes))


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
    mxfp8: bool = False,
) -> torch.Tensor:
    """Current synchronous Ulysses path (also the exactness reference)."""

    if group.world_size > 1:
        q, k, v = scatter_heads_gather_seqlen((q, k, v), split_sizes, group)
        if sink is not None:
            if sink.shape[-1] % group.world_size:
                raise ValueError("attention sink heads must divide across Ulysses ranks")
            sink = torch.chunk(sink, group.world_size, dim=-1)[group.rank].contiguous()
    output = packed_attention_with_sink(q, k, v, varlen, softcap=softcap, sink=sink, mxfp8=mxfp8)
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
    mxfp8: bool = False,
) -> torch.Tensor:
    """Chunked QKV pre exchange overlapped with attention; single post at the end.

    Q/K/V head sub-ranges are fused into one ``all_to_all_single`` per chunk;
    chunk outputs keep the per-rank head layout so the unchunked post exchange
    applies unchanged.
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
    side.wait_stream(compute)
    comm_group = _ccu_alltoall_group(group, device)

    outs = [torch.empty((s_total, fused_hc, head_dim), dtype=q.dtype, device=device) for _ in range(chunks)]
    works: list = []
    pre_inputs: list[torch.Tensor] = []
    with torch.npu.stream(side):
        for c in range(chunks):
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
            outs[c].record_stream(side)

    chunk_outputs: list[torch.Tensor] = []
    for c in range(chunks):
        works[c].wait()
        block = outs[c]
        q_c = block[:, :hc_q, :].contiguous()
        k_c = block[:, hc_q : hc_q + hc_k, :].contiguous()
        v_c = block[:, hc_q + hc_k :, :].contiguous()
        sink_c = None
        if sink is not None:
            base = group.rank * hpr_q
            sink_c = sink[:, base + c * hc_q : base + (c + 1) * hc_q].contiguous()
        chunk_outputs.append(
            packed_attention_with_sink(q_c, k_c, v_c, varlen, softcap=softcap, sink=sink_c, mxfp8=mxfp8)
        )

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
    options: Magi2NpuOptions = Magi2NpuOptions(),
    mxfp8: bool = False,
) -> torch.Tensor:
    """MAGI-2 attention with optional chunked Ulysses exchange."""

    group = group or get_magi2_ulysses_group()
    if isinstance(split_sizes, torch.Tensor):
        split_sizes = [int(v) for v in split_sizes.detach().cpu().tolist()]

    chunks = 2 if options.ulysses_overlap else 1
    layout = _overlap_layout(q, k, v, split_sizes, group, chunks, sink=sink)

    if layout is not None and mxfp8:
        layout = (layout, "mxfp8")

    def plain() -> torch.Tensor:
        return _ulysses_packed_attention_plain(
            q, k, v, varlen, split_sizes, softcap=softcap, sink=sink, group=group, mxfp8=mxfp8
        )

    if layout is None or layout in _OVERLAP_BAD_LAYOUTS:
        return plain()

    def overlap() -> torch.Tensor:
        return _ulysses_packed_attention_overlap(
            q, k, v, varlen, split_sizes, softcap=softcap, sink=sink, group=group, chunks=chunks, mxfp8=mxfp8
        )

    if layout in _OVERLAP_VALIDATED:
        try:
            return overlap()
        except Exception as exc:
            if group.world_size <= 1:
                raise
            _start_overlap_watchdog()
            logger.exception("MAGI-2 overlap exchange failed on rank %d", group.rank)
            raise SystemExit(70) from exc

    with _overlap_check_deadline(group):
        output = overlap()
        reference = plain()
        mismatch = _overlap_mismatch_agreed(not torch.equal(output, reference), output.device, group)
        if mismatch:
            _OVERLAP_BAD_LAYOUTS.add(layout)
            logger.warning(
                "MAGI-2 Ulysses overlap output differs from plain Ulysses for layout %r; "
                "disabling overlap for this shape.",
                layout,
            )
            return reference
        _OVERLAP_VALIDATED.add(layout)
    return output


class Magi2PackedAttentionKernel(nn.Module):
    """Model kernel plugged into the shared diffusion Attention contract.

    The ``diffusion_kv_cache_dtype`` selection is passed in at construction
    and owned by this kernel. MAGI-2 holds no persistent KV cache, so the
    selection only decides how Q/K/V are quantized at the attention boundary.
    """

    def __init__(
        self, softcap: float, options: Magi2NpuOptions = Magi2NpuOptions(), *, kv_quant_dtype: str | None = None
    ) -> None:
        super().__init__()
        if kv_quant_dtype not in (None, "mxfp8"):
            raise NotImplementedError("MAGI-2 Preview supports only MXFP8 quantized attention")
        self.options = options
        self.softcap = softcap
        self.mxfp8 = kv_quant_dtype == "mxfp8"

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
            options=self.options,
            sink=sink,
            mxfp8=self.mxfp8,
        )


__all__ = [
    "VarlenHandler",
    "Magi2PackedAttentionKernel",
    "packed_attention_with_sink",
    "ulysses_packed_attention_with_sink",
]
