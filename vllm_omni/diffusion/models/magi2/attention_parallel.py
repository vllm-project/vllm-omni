# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Group selection and self-attention exchanges for MAGI-2.

Sequence ranks own contiguous token rows. Within one contiguous Ulysses
subgroup, transpose those rows to local Q and KV heads. Orthogonal subgroups
then exchange K/V (Ring or AllGather-KV) for the same head slice. Apply the
sink exactly once, after combining all softmax partitions. MoE uses the full
SP group, independent of this attention decomposition.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

from . import execution_policy
from .parallel import (
    Magi2ParallelGroup,
    get_magi2_tp_group,
    scatter_heads_gather_seqlen,
    scatter_seqlen_gather_heads,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    from .configuration import Magi2Config

logger = init_logger(__name__)
_SINGLE = Magi2ParallelGroup(None, 1, 0)
AttentionFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor]
BlockFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def agree_enabled(group: Magi2ParallelGroup, enabled: bool) -> bool:
    """Freeze one decision for all participants before selecting different collective sequences."""
    if group.world_size == 1 or not dist.is_initialized():
        return enabled
    if group.group is None:
        raise ValueError("MAGI-2 needs a process group for distributed feature selection")
    device = (
        torch.device("cpu")
        if dist.get_backend(group.group) == "gloo"
        else torch.device(current_omni_platform.device_type, torch.accelerator.current_device_index())
    )
    with torch.inference_mode(False):
        flag = torch.tensor(int(enabled), dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.group)
    return bool(flag.item())


def _copy_engine_ready() -> bool:
    """Test local runtime symbols before any peer starts a symmetric-memory rendezvous."""
    try:
        from vllm_omni.diffusion.distributed.a2a_permute import ensure_a2a_permute_available, symm_mem

        ensure_a2a_permute_available()
        return callable(symm_mem.rendezvous) and callable(symm_mem._SymmetricMemory.empty_strided_p2p)
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        logger.warning_once("MAGI-2 copy-engine initialization failed (%s), using NCCL", exc)
        return False


def validate_parallel(parallel: DiffusionParallelConfig, config: Magi2Config) -> int:
    """Validate the model's sharding contract before materializing any weights."""
    sp = int(parallel.sequence_parallel_size or 1)
    tp = int(parallel.tensor_parallel_size or 1)
    u = int(parallel.ulysses_degree or 1)
    ring = int(parallel.ring_degree or 1)
    ag = int(parallel.allgather_degree or 1)
    advanced = getattr(parallel, "ulysses_mode", "strict") == "advanced_uaa"
    backend = getattr(parallel, "ulysses_a2a_backend", "auto")
    chunks = int(getattr(parallel, "ulysses_overlap_chunks", 0) or 0)
    if min(sp, tp, u, ring, ag) < 1 or sp != u * ring * ag:
        raise ValueError("MAGI-2 requires sequence_parallel_size == ulysses_degree * ring_degree * allgather_degree")
    if ring > 1 and ag > 1:
        raise ValueError("MAGI-2 cannot combine Ring and AllGather-KV")
    if dist.is_available() and dist.is_initialized():
        standalone = getattr(parallel, "use_hsdp", False) and tp * sp == 1
        if standalone:
            if dist.get_world_size() != parallel.hsdp_shard_size * parallel.hsdp_replicate_size:
                raise ValueError("MAGI-2 HSDP shards × replicas must cover the worker world")
        elif dist.get_world_size() != tp * sp:
            raise ValueError(
                f"MAGI-2 requires TP × SP to cover the worker world; got world_size={dist.get_world_size()}, "
                f"tensor_parallel_size={tp}, sequence_parallel_size={sp}."
            )
    if config.num_heads_kv % tp or (not advanced and config.num_heads_kv % (tp * u)):
        raise ValueError(
            f"MAGI-2 splits {config.num_heads_kv} key / value heads over TP={tp} and Ulysses={u}; "
            "TP must divide KV heads; use advanced_uaa for non-divisible Ulysses."
        )
    if config.moe.num_heads % tp or (not advanced and config.moe.num_heads % (tp * sp)):
        raise ValueError("MAGI-2 MoE heads must divide evenly over TP × SP, or use advanced_uaa for SP padding")
    if backend == "copy_engine" or chunks:
        if advanced or u <= 1 or ring > 1 or ag > 1:
            raise ValueError("MAGI-2 copy engine and overlap require strict, pure Ulysses with degree > 1")
        if chunks and (chunks < 0 or backend == "nccl" or config.num_heads_q % (tp * u * chunks)):
            raise ValueError("MAGI-2 overlap requires copy-engine transport and chunks dividing local query heads")
    return sp


@dataclass(frozen=True)
class BaseParallel:
    """Reference existing process groups. Never create a private model group."""

    sp: Magi2ParallelGroup
    ulysses: Magi2ParallelGroup
    tp: Magi2ParallelGroup = _SINGLE
    outer: Magi2ParallelGroup = _SINGLE
    ring: bool = False
    advanced: bool = False
    copy_engine: bool = False
    overlap: int = 0

    @classmethod
    def resolve(cls, ulysses: Magi2ParallelGroup, cfg: DiffusionParallelConfig | None) -> BaseParallel:
        if cfg is None:
            return cls(ulysses, ulysses)
        sp = ulysses
        tp = get_magi2_tp_group()
        outer = _SINGLE
        ring = cfg.ring_degree > 1
        if ring or cfg.allgather_degree > 1:
            from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

            coordinator = get_sp_group()
            sp = Magi2ParallelGroup(coordinator.device_group, coordinator.world_size, coordinator.rank_in_group)
            outer_pg = coordinator.ring_group if ring else coordinator.allgather_group
            outer = Magi2ParallelGroup(outer_pg, dist.get_world_size(outer_pg), dist.get_rank(outer_pg))
            if sp.rank != outer.rank * ulysses.world_size + ulysses.rank:
                raise ValueError("MAGI-2 attention requires contiguous Ulysses subgroups in SP rank order")
        if (sp.world_size, tp.world_size, ulysses.world_size) != (
            cfg.sequence_parallel_size,
            cfg.tensor_parallel_size,
            cfg.ulysses_degree,
        ):
            raise ValueError("MAGI-2 configured TP/SP/Ulysses topology differs from the initialized groups")
        chunks = int(getattr(cfg, "ulysses_overlap_chunks", 0) or 0)
        advanced = cfg.ulysses_mode == "advanced_uaa"
        auto_copy_engine = not advanced and tp.world_size == outer.world_size == 1 and ulysses.world_size in (4, 8)
        backend = "copy_engine" if chunks else getattr(cfg, "ulysses_a2a_backend", "auto")
        ce = False
        if backend == "copy_engine" or (backend == "auto" and auto_copy_engine and current_omni_platform.is_cuda()):
            from vllm_omni.diffusion.distributed.ulysses_transport import select_transport

            if not current_omni_platform.is_cuda() or ulysses.group is None:
                raise ValueError("MAGI-2 copy-engine exchange requires a CUDA Ulysses group")
            ce = (
                select_transport(backend, ulysses.group, ulysses.world_size, cuda_graphs=False, strict_pure=True)
                == "copy_engine"
            )
        if ce and backend == "auto":
            ce = agree_enabled(ulysses, _copy_engine_ready())
        return cls(sp, ulysses, tp, outer, ring, advanced, ce, chunks)


def _preserve_ring_query_dtype(query: torch.Tensor, k: torch.Tensor) -> bool:
    if query.is_cuda:
        return True
    if query.device.type == "npu":
        from .modeling import _use_npu_kernels

        return _use_npu_kernels(query) and query.size(-1) == 128 and query.size(1) == k.size(1) * 8
    if query.device.type == "musa":
        from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_3_varlen_unsupported

        from .layers.musa.attention_ops import _MUSA_FA3_MIN_TOKENS
        from .modeling import _use_musa_kernels

        return (
            _use_musa_kernels(query)
            and query.shape[0] >= _MUSA_FA3_MIN_TOKENS
            and flash_attn_3_varlen_unsupported(False, True) is None
        )
    return False


def _regional_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    layout: BaseParallel,
    block: BlockFn,
) -> torch.Tensor:
    """Query one region against all valid keys, including a partial final region."""
    outer = layout.outer
    assert outer.group is not None
    rows = q.shape[0]
    local = max(0, min(rows, valid - outer.rank * rows))
    kv = torch.stack((k, v), dim=1)
    if not layout.ring:
        full = kv.new_empty((rows * outer.world_size, *kv.shape[1:]))
        dist.all_gather_into_tensor(full, kv, group=outer.group)
        if not local:
            return torch.zeros_like(q)
        result, lse = block(q[:local], full[:valid, 0], full[:valid, 1])
    elif q.device.type == "xpu":
        from .layers.xpu.attention_ops import ring_attention_with_lse

        rows = q.shape[0]
        kv_lens = [max(0, min(rows, valid - rank * rows)) for rank in range(outer.world_size)]
        result, lse = ring_attention_with_lse(q, k, v, kv_lens, outer.group)
        result, lse = result[:local], lse[:, :local]
    else:
        from vllm_omni.diffusion.distributed.comm import RingComm

        comm = RingComm(outer.group)
        query = q[:local]
        if not _preserve_ring_query_dtype(query, k):
            query = query.float()
        combined = total_lse = None
        for step in range(outer.world_size):
            if step < outer.world_size - 1:
                following = comm.send_recv(kv)
                comm.commit()
            owner = (outer.rank - step) % outer.world_size
            count = max(0, min(rows, valid - owner * rows))
            if local and count:
                out, denom = block(query, kv[:count, 0], kv[:count, 1])
                part = denom.float().T
                if combined is None:
                    combined, total_lse = out.float(), part
                else:
                    assert total_lse is not None
                    combined.lerp_(out.float(), torch.sigmoid(part - total_lse).unsqueeze(-1))
                    total_lse = torch.logaddexp(total_lse, part)
            if step < outer.world_size - 1:
                comm.wait()
                kv = following
        if combined is None:
            return torch.zeros_like(q)
        assert total_lse is not None
        result, lse = combined.to(q.dtype), total_lse.T
    weight = torch.sigmoid(lse.float().T - sinks.float())
    scaled = (result.float() * weight.unsqueeze(-1)).to(q.dtype)
    return F.pad(scaled, (0, 0, 0, 0, 0, rows - local))


def distributed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    layout: BaseParallel,
    attend: AttentionFn,
    block: BlockFn,
    *,
    overlap_key: tuple = (),
) -> torch.Tensor:
    """Map TP-local [rows, heads, width] through the SP attention groups."""
    group = layout.ulysses
    size = group.world_size
    splits = [q.shape[0]] * size
    orig_heads = q.shape[1]
    if layout.advanced and k.shape[1] % size:
        kv_pad = -k.shape[1] % size
        q_pad = kv_pad * (orig_heads // k.shape[1])
        q = F.pad(q, (0, 0, 0, q_pad))
        k = F.pad(k, (0, 0, 0, kv_pad))
        v = F.pad(v, (0, 0, 0, kv_pad))
        sinks = F.pad(sinks, (0, q_pad))
    if size > 1:
        sinks = sinks.chunk(size)[group.rank]
    if layout.copy_engine:
        from vllm_omni.diffusion.distributed.a2a_permute import ulysses_o_rev, ulysses_qkv_fwd_group

        assert group.group is not None
        name = group.group.group_name

        def plain_ce() -> torch.Tensor:
            qt, kt, vt = ulysses_qkv_fwd_group(q[None], k[None], v[None], name, size, zero_copy=True)
            output = attend(qt[0], kt[0], vt[0], sinks, valid)
            return ulysses_o_rev(output[None], name, size)[0]

        if not layout.overlap:
            return plain_ce()
        key = (
            name,
            "magi2_video",
            attend.__qualname__,
            execution_policy.deterministic(),
            tuple(q.shape),
            k.shape[1],
            q.dtype,
            valid,
            layout.overlap,
            overlap_key,
        )
        return _checked_overlap(group.group, key, plain_ce, lambda: _overlap(q, k, v, sinks, valid, layout, attend))

    if size > 1:
        q, k, v = scatter_heads_gather_seqlen((q, k, v), splits, group)
    if layout.outer.world_size > 1:
        output = _regional_attention(q, k, v, sinks, valid, layout, block)
    else:
        output = attend(q, k, v, sinks, valid)
    if size > 1:
        output = scatter_seqlen_gather_heads(output.contiguous(), splits, group)
    return output[:, :orig_heads]


def _checked_overlap(
    group: dist.ProcessGroup,
    key: tuple,
    plain: Callable[[], torch.Tensor],
    overlap: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Make the same per-shape exactness check as the shared Ulysses layer.

    A GQA kernel may change its reduction order when it receives fewer
    query heads. One rank observing a difference vetoes overlap on all
    ranks, so every peer executes the same transport on future layers.
    """
    from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import VERDICTS

    if key in VERDICTS:
        return overlap() if VERDICTS[key] else plain()
    candidate = overlap().clone()
    reference = plain()
    same = torch.eq(candidate, reference).all().int()
    dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group)
    VERDICTS[key] = bool(same.item())
    if dist.get_rank(group) == 0:
        logging.getLogger(__name__).info(
            "MAGI-2 CE overlap %s for %s",
            "active (bit-identical)" if VERDICTS[key] else "disabled (numerical difference; using plain CE)",
            key,
        )
    return reference


def _overlap(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    layout: BaseParallel,
    attend: AttentionFn,
) -> torch.Tensor:
    from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import run_ulysses_ce_overlap

    sink_chunks = iter(sinks.chunk(layout.overlap))

    def run_chunk(qi: torch.Tensor, ki: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
        return attend(qi[0], ki[0], vi[0], next(sink_chunks), valid)[None]

    return run_ulysses_ce_overlap(layout.ulysses.group, q[None], k[None], v[None], run_chunk, chunks=layout.overlap)[0]
