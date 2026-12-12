# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Own and execute MindIE-SD distributed sparse attention resources."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_omni import platforms
from vllm_omni.diffusion.forward_context import get_ulysses_mode
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION

if TYPE_CHECKING:
    from mindiesd.parallel import ParallelState

    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionAttentionImpl as RFImpl
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionConfig
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionPlan as RFPlan
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator as Coordinator

    _MindIECall = tuple[RFImpl, Coordinator, dist.ProcessGroup, dist.ProcessGroup | None, RFPlan, bool]

logger = init_logger(__name__)


class MindIEParallelResource:
    """Own SDK state; drain work before collecting cached buffers at teardown."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        rf: RainFusionConfig,
        cp_group: dist.ProcessGroup | None,
        ring_degree: int = 1,
    ):
        self.device = device
        self.config = config = rf.parallel
        assert config is not None
        self.precision = rf.precision
        self.sparse_type = rf.sparse_type
        from mindiesd.parallel import ParallelState

        self.state: ParallelState | None = ParallelState(
            group=group,
            cp_group=cp_group,
            overlap_comm=config.overlap_comm,
            optimize_attention_pipeline=config.optimize_attention_pipeline,
            bsa_backend=rf.bsa_backend,
            quantized_comm=config.quantized_comm,
            **({"ring_degree": ring_degree} if ring_degree > 1 else {}),
        )
        self.failed = False
        self.active = False
        self.completed_calls = 0

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        spans: list,
        *,
        used_len: int,
        scale: float,
        sparsity: float,
        pre_rearranged: bool,
    ) -> torch.Tensor:
        if self.state is None or self.failed:
            raise RuntimeError("MindIE parallel resource is closed or failed; recreate the worker")
        if self.active:
            raise RuntimeError("concurrent calls cannot share a MindIE parallel resource")
        from mindiesd.parallel import distributed_sparse_attention

        self.active = True
        try:
            output = distributed_sparse_attention(
                q,
                k,
                v,
                spans,
                state=self.state,
                sparse_type=self.sparse_type,
                used_len=used_len,
                precision=self.precision,
                scale=scale,
                sparsity=sparsity,
                pre_rearranged=pre_rearranged,
            )
            self.completed_calls += 1
            return output
        except Exception:
            self.failed = True
            raise
        finally:
            self.active = False

    def close(self) -> None:
        if self.state is None:
            return
        if self.active:
            raise RuntimeError("cannot close active MindIE parallel resource")
        with torch.npu.device(self.device):
            platforms.current_omni_platform.synchronize()
        logger.debug("MindIE-SD pipeline closed.", extra={"completed_calls": self.completed_calls})
        self.state = None
        gc.collect()


def supports_mindiesd_ulysses(strategy) -> bool:
    """One topology contract for request reorder and per-layer SDK admission."""
    if strategy.name not in ("ulysses", "ulysses_allgather_kv"):
        return False
    hybrid = strategy.name == "ulysses_allgather_kv"
    ulysses = strategy._ulysses if hybrid else strategy
    coordinator = ulysses._sp_group
    if hybrid and (strategy._sp_group is not coordinator or coordinator.ulysses_group is not ulysses._ulysses_pg):
        return False
    if coordinator.ring_world_size > 1 and (
        hybrid
        or getattr(coordinator, "ring_group", None) is None
        or coordinator.ulysses_world_size <= 1
        or coordinator.ulysses_group is not ulysses._ulysses_pg
    ):
        return False
    return (
        get_ulysses_mode(default="strict") == "strict"
        and ulysses._ulysses_pg is not None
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
    impl, backend, _ = resolved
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
        or query.dtype not in ((torch.bfloat16, torch.float16) if precision in ("bf16", "fp16") else (torch.bfloat16,))
        or any(t.shape != query.shape or t.dtype != query.dtype or t.device != query.device for t in (key, value))
        or metadata.full_attn_spans is not None
        or metadata.attn_mask is not None
    ):
        return None
    valid = metadata.extra.get("valid_kv_length")
    boundaries = 3 if isinstance(valid, int) and valid == metadata.extra.get("max_seqlen_q") else 2
    for name in ("cu_seqlens_q", "cu_seqlens_k"):
        offsets = metadata.extra.get(name)
        if offsets is not None and len(offsets) > boundaries:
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
    cp_group = coordinator.ring_group if coordinator.ring_world_size > 1 else None
    if coordinator.allgather_world_size > 1:
        cp_group = coordinator.allgather_group
    world = dist.get_world_size(ulysses._ulysses_pg)
    if world <= 1 or query.shape[2] % world:
        return None
    effective_metadata = attention._with_kv_cache_dtype(metadata)
    plan = impl._resolve_plan(effective_metadata)
    cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
    if plan is None or not 0 < plan.used_len <= world * cp_size * query.shape[1]:
        return None
    if effective_metadata.extra.get("kv_cache_dtype", "float") not in ("float", precision):
        raise ValueError("MindIE parallel block_sparse.precision conflicts with kv_cache_dtype")
    pre_rearranged = bool(getattr(metadata.video_layout, "pre_rearranged", False))
    if cp_group is not None:
        if not pre_rearranged:
            raise ValueError("CP x Ulysses requires globally pre_rearranged=True input shards")
        if query.shape[-1] != 128 or dist.get_world_size() != world * cp_size:
            raise ValueError("MindIE CP x Ulysses requires D128 and one complete sequence world")
        if coordinator.ring_world_size > 1:
            capacity = world * query.shape[1]
            if capacity % 128 or plan.used_len <= (cp_size - 1) * capacity:
                raise ValueError("MindIE Ring requires whole 128-row CP segments with valid rows in each segment")
    if precision == "mxfp8" and query.shape[-1] != 128:
        raise ValueError("native MXFP8 BSA requires head_dim=128")
    return impl, coordinator, ulysses._ulysses_pg, cp_group, plan, pre_rearranged


def try_distributed_sparse_attention(
    attention: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: AttentionMetadata,
) -> torch.Tensor | None:
    """Execute a validated request with the complete MindIE-SD executor."""
    resolved_attention = attention.effective_attention()
    prepared = _validate_mindiesd_parameters(attention, query, key, value, metadata, resolved_attention)
    if prepared is None:
        impl, backend, _ = resolved_attention
        if getattr(metadata.video_layout, "pre_rearranged", False) and (
            backend is None
            or backend.get_name() != "RAINFUSION_ATTN"
            or cast("RFImpl", impl)._resolve_plan(metadata) is not None
        ):
            raise ValueError("RF-reordered sparse rows require the admitted MindIE parallel executor")
        return None
    impl, coordinator, group, cp_group, plan, pre_rearranged = prepared
    rf = impl.rainfusion
    spans = plan.video_spans
    if not spans:
        assert plan.latent_shape is not None
        spans = [{"start": plan.prefix_len, "latent_shape": list(plan.latent_shape)}]
    cache_key = ("mindiesd", group, cp_group, query.device, rf.sparse_type, rf.precision, rf.bsa_backend)
    if coordinator.ring_world_size > 1:
        cache_key += ("ring", coordinator.ring_world_size)
    resource = coordinator.resources.get_or_create(
        cache_key,
        lambda: MindIEParallelResource(group, query.device, rf, cp_group, coordinator.ring_world_size),
    )
    if resource.config != rf.parallel:
        raise RuntimeError("MindIE parallel configuration must agree across layers sharing a communicator/device")
    tensors = (query, key, value)
    if rf.precision in ("bf16", "fp16"):
        dtype = torch.float16 if rf.precision == "fp16" else torch.bfloat16
        tensors = (query.to(dtype), key.to(dtype), value.to(dtype))
    return resource.execute(
        *tensors,
        spans,
        used_len=plan.used_len,
        scale=impl.softmax_scale,
        sparsity=rf.sparsity,
        pre_rearranged=pre_rearranged,
    ).to(query.dtype)
