# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 admission for the complete MindIE-SD attention executor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.distributed_sparse_attention import MindIEParallelResource
from vllm_omni.diffusion.forward_context import get_ulysses_mode
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionBackend, AttentionImpl, AttentionMetadata
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionAttentionImpl as RFImpl
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionPlan as RFPlan
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator as Coordinator

    _MindIECall = tuple[RFImpl, Coordinator, dist.ProcessGroup, dist.ProcessGroup | None, RFPlan, bool]


def supports_mindiesd_ulysses(strategy) -> bool:
    """One topology contract for request reorder and per-layer SDK admission."""
    if strategy.name not in ("ulysses", "ulysses_allgather_kv"):
        return False
    hybrid = strategy.name == "ulysses_allgather_kv"
    ulysses = strategy._ulysses if hybrid else strategy
    coordinator = ulysses._sp_group
    if hybrid and (strategy._sp_group is not coordinator or coordinator.ulysses_group is not ulysses._ulysses_pg):
        return False
    return (
        get_ulysses_mode(default="strict") == "strict"
        and ulysses._ulysses_pg is not None
        and coordinator.ring_world_size == 1
        and (
            coordinator.allgather_world_size > 1
            and coordinator.ulysses_world_size > 1
            and coordinator.allgather_group is not None
            if hybrid
            else coordinator.allgather_world_size == 1
        )
        and ulysses._scatter_idx == 2
        and ulysses._gather_idx == 1
        and not ulysses._ulysses_a2a_permute
    )


def _validate_mindiesd_parameters(attention, query, key, value, metadata, resolved) -> _MindIECall | None:
    if not current_omni_platform.is_npu():
        return None
    impl, backend, _ = resolved if resolved is not None else attention.effective_attention()
    if backend is None or backend.get_name() != "RAINFUSION_ATTN" or impl.rainfusion.parallel is None:
        return None
    precision = impl.rainfusion.precision
    if (
        attention.causal
        or attention.qkv_layout != "BSND"
        or attention._has_custom_attention
        or attention.is_paged_kv_active()
        or attention.paged_kv_cache_role is not None
        or query.ndim != 4
        or query.shape[0] != 1
        or query.dtype not in ((torch.bfloat16, torch.float16) if precision == "fp16" else (torch.bfloat16,))
        or any(t.shape != query.shape or t.dtype != query.dtype or t.device != query.device for t in (key, value))
        or metadata.full_attn_spans is not None
        or metadata.attn_mask is not None
    ):
        return None
    joint = (metadata.joint_query, metadata.joint_key, metadata.joint_value, metadata.joint_attn_mask)
    if any(t is not None for t in joint) or any(
        metadata.extra.get(name) is not None
        for name in (
            REFERENCE_ISOLATION,
            "minimax_h3_reference_kv_post_parallel",
            "minimax_h3_compact_reference_rows",
            "gate_compress",
            "vdn_window",
        )
    ):
        return None
    strategy = attention._get_active_parallel_strategy()
    if not supports_mindiesd_ulysses(strategy) or not dist.is_initialized():
        return None
    ulysses = strategy._ulysses if strategy.name == "ulysses_allgather_kv" else strategy
    coordinator = ulysses._sp_group
    cp_group = coordinator.allgather_group if coordinator.allgather_world_size > 1 else None
    world = dist.get_world_size(ulysses._ulysses_pg)
    if world <= 1 or query.shape[2] % world:
        return None
    effective_metadata = attention._with_kv_cache_dtype(metadata)
    plan = impl._resolve_plan(effective_metadata)
    cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
    if plan is None or not 0 < plan.used_len <= world * cp_size * query.shape[1]:
        return None
    if effective_metadata.extra.get("kv_cache_dtype", "float") not in ("float", "bf16", precision):
        raise ValueError(
            "MindIE parallel precision must be selected by block_sparse.precision without a conflicting KV dtype"
        )
    pre_rearranged = bool(getattr(metadata.video_layout, "pre_rearranged", False))
    if cp_group is not None:
        if not pre_rearranged:
            raise ValueError("CP x Ulysses requires globally pre_rearranged=True input shards")
        if query.shape[-1] != 128 or dist.get_world_size() != world * cp_size:
            raise ValueError("MindIE CP x Ulysses requires D128 and one complete sequence world")
    if precision == "mxfp8" and query.shape[-1] != 128:
        raise ValueError("native MXFP8 BSA requires head_dim=128")
    return impl, coordinator, ulysses._ulysses_pg, cp_group, plan, pre_rearranged


def try_distributed_sparse_attention(
    attention: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: AttentionMetadata,
    *,
    resolved_attention: tuple[AttentionImpl | torch.nn.Module, type[AttentionBackend] | None, object] | None = None,
) -> torch.Tensor | None:
    """Execute a validated request with the complete MindIE-SD executor."""
    prepared = _validate_mindiesd_parameters(attention, query, key, value, metadata, resolved_attention)
    if prepared is None:
        return None
    impl, coordinator, group, cp_group, plan, pre_rearranged = prepared
    rf = impl.rainfusion
    spans = plan.video_spans or [{"start": plan.prefix_len, "latent_shape": list(plan.latent_shape)}]
    resource = coordinator.resources.get_or_create(
        ("mindiesd", group, cp_group, query.device, rf.sparse_type, rf.precision, rf.bsa_backend),
        lambda: MindIEParallelResource(group, query.device, rf, cp_group),
    )
    if resource.config != rf.parallel:
        raise RuntimeError("MindIE parallel configuration must agree across layers sharing a communicator/device")
    tensors = (query, key, value)
    if rf.precision == "fp16" and query.dtype != torch.float16:
        tensors = (query.to(torch.float16), key.to(torch.float16), value.to(torch.float16))
    return resource.execute(
        *tensors,
        spans,
        used_len=plan.used_len,
        scale=impl.softmax_scale,
        sparsity=rf.sparsity,
        pre_rearranged=pre_rearranged,
    ).to(query.dtype)
