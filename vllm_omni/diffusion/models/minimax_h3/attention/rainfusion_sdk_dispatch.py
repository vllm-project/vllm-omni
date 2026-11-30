# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 admission for the complete MindIE-SD attention executor."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.distributed_sparse_attention import MindIEParallelResource
from vllm_omni.diffusion.forward_context import get_ulysses_mode
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.layer import Attention


def supports_mindiesd_ulysses(strategy) -> bool:
    """One topology contract for request reorder and per-layer SDK admission."""
    if strategy.name not in ("ulysses", "ulysses_allgather_kv"):
        return False
    ulysses = strategy._ulysses if strategy.name == "ulysses_allgather_kv" else strategy
    coordinator = ulysses._sp_group
    if strategy.name == "ulysses_allgather_kv" and (
        strategy._sp_group is not coordinator or coordinator.ulysses_group is not ulysses._ulysses_pg
    ):
        return False
    return (
        get_ulysses_mode(default="strict") == "strict"
        and ulysses._ulysses_pg is not None
        and coordinator.ring_world_size == 1
        and (
            (strategy.name == "ulysses" and coordinator.allgather_world_size == 1)
            or (
                strategy.name == "ulysses_allgather_kv"
                and coordinator.allgather_world_size in (2, 4)
                and coordinator.ulysses_world_size in (4, 8)
                and coordinator.allgather_group is not None
            )
        )
        and ulysses._scatter_idx == 2
        and ulysses._gather_idx == 1
        and not ulysses._ulysses_a2a_permute
    )


def reference_packet_row_orders(permutation, reference_positions, *, compact):
    """Map physically ordered Ulysses packets to the attention layout and back."""
    if compact:
        reference_positions = tuple(reference_positions)
        reference_set = set(reference_positions)
        active = [label for row, label in enumerate(permutation) if row not in reference_set]
        query_order = sorted(range(len(active)), key=active.__getitem__)
        reference_order = sorted(reference_positions, key=permutation.__getitem__)
        reference_index = {row: index for index, row in enumerate(reference_positions)}
        key_order = [reference_index[row] for row in reference_order]
        key_order.extend(len(reference_positions) + row for row in query_order)
    else:
        query_order = sorted(range(len(permutation)), key=permutation.__getitem__)
        key_order = query_order
    output_order = [0] * len(query_order)
    for canonical_row, physical_row in enumerate(query_order):
        output_order[physical_row] = canonical_row
    return query_order, key_order, output_order


def try_distributed_sparse_attention(
    attention: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: AttentionMetadata,
) -> torch.Tensor | None:
    """Run the full executor, or decline before state allocation/communication."""
    impl, backend, _ = attention.effective_attention()
    if not current_omni_platform.is_npu() or backend is None or backend.get_name() != "RAINFUSION_ATTN":
        return None
    config = impl.rainfusion.parallel
    if config is None:
        return None
    precision = impl.rainfusion.precision
    sparse_type = impl.rainfusion.sparse_type
    backend = impl.rainfusion.bsa_backend
    allowed_dtypes = (torch.bfloat16, torch.float16) if precision == "fp16" else (torch.bfloat16,)
    if (
        attention.causal
        or attention.qkv_layout != "BSND"
        or attention._has_custom_attention
        or attention.is_paged_kv_active()
        or attention.paged_kv_cache_role is not None
        or query.ndim != 4
        or query.shape[0] != 1
        or query.shape != key.shape
        or query.shape != value.shape
        or any(
            t.dtype not in allowed_dtypes or t.dtype != query.dtype or t.device != query.device
            for t in (query, key, value)
        )
        or metadata.full_attn_spans is not None
        or metadata.attn_mask is not None
    ):
        return None
    if any(
        t is not None
        for t in (metadata.joint_query, metadata.joint_key, metadata.joint_value, metadata.joint_attn_mask)
    ):
        return None
    if any(
        metadata.extra.get(name) is not None
        for name in (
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
    group = ulysses._ulysses_pg
    cp_group = coordinator.allgather_group if coordinator.allgather_world_size > 1 else None
    world = dist.get_world_size(group)
    if world <= 1 or query.shape[2] % world:
        return None
    effective_metadata = attention._with_kv_cache_dtype(metadata)
    plan = impl._resolve_plan(effective_metadata)
    cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
    if plan is None or not 0 < plan.used_len <= world * cp_size * query.shape[1]:
        return None
    cache_precision = effective_metadata.extra.get("kv_cache_dtype", "float")
    reference_kv = effective_metadata.extra.get("minimax_h3_reference_kv_post_parallel")
    if reference_kv is None and cache_precision not in ("float", "bf16", precision):
        raise ValueError(
            "MindIE parallel precision must be selected by block_sparse.precision without a conflicting KV dtype"
        )
    pre_rearranged = bool(getattr(metadata.video_layout, "pre_rearranged", False))
    packet_attention = None
    if reference_kv is not None:
        from mindiesd.utils.get_platform import is_a5_device

        state, layer_index, compact = reference_kv
        if (
            not state.is_device_resident
            or not is_a5_device()
            or effective_metadata.extra.get(REFERENCE_ISOLATION) is not None
            or precision != "mix"
            or sparse_type != "rf_v3"
            or cache_precision not in ("float", "bf16")
            or config.quantized_comm
            or cp_group is not None
            or (pre_rearranged and not metadata.video_layout.rf_permutation)
        ):
            return None

        row_orders = None
        if pre_rearranged:
            orders = getattr(state, "_rf_packet_row_orders", None)
            if orders is None:
                orders = state._rf_packet_row_orders = {}
            if compact not in orders:
                permutation = metadata.video_layout.rf_permutation
                physical_refs = state.global_reference_positions.tolist() if compact else ()
                orders[compact] = tuple(
                    torch.tensor(order, dtype=torch.long, device=query.device)
                    for order in reference_packet_row_orders(permutation, physical_refs, compact=compact)
                )
            row_orders = orders[compact]
            effective_metadata = replace(
                effective_metadata,
                video_layout=replace(metadata.video_layout, pre_rearranged=False, rf_permutation=()),
            )

        physical_plan_cache = None
        if row_orders is not None and compact and os.getenv("VLLM_OMNI_H3_REF_LAYOUT_COMPOSE") == "1":
            geometry = (
                effective_metadata.extra["max_seqlen_q"],
                effective_metadata.extra["max_seqlen_k"],
            )
            caches = getattr(state, "_rf_physical_plan_caches", None)
            if caches is None:
                caches = state._rf_physical_plan_caches = {}
            if geometry not in caches:
                host_orders = reference_packet_row_orders(permutation=metadata.video_layout.rf_permutation,
                                                          reference_positions=state.global_reference_positions.tolist(),
                                                          compact=True)
                valid_padding = all(
                    0 < used <= len(order) and order[used:] == list(range(used, len(order)))
                    for order, used in zip(host_orders[:2], geometry)
                )
                caches[geometry] = {} if valid_padding else None
            physical_plan_cache = caches[geometry]

        next_chunk = 0

        def packet_attention(chunk, chunks, packet_q, packet_k, packet_v):
            nonlocal next_chunk
            if chunk != next_chunk:
                raise RuntimeError("Ulysses reference KV packets must execute in order")
            next_chunk += 1
            packet_k, packet_v = state.process_post_ulysses_packet(
                layer_index, chunk, chunks, packet_k, packet_v, compact=compact
            )
            if row_orders is None:
                return impl.forward_npu(packet_q, packet_k, packet_v, effective_metadata)
            query_order, key_order, output_order = row_orders
            if physical_plan_cache is not None:
                return impl.forward_npu(
                    packet_q[:, :query_order.numel()],
                    packet_k[:, :key_order.numel()],
                    packet_v[:, :key_order.numel()],
                    effective_metadata,
                    physical_rows=(query_order, key_order, output_order, physical_plan_cache),
                )
            output = impl.forward_npu(
                packet_q.index_select(1, query_order),
                packet_k.index_select(1, key_order),
                packet_v.index_select(1, key_order),
                effective_metadata,
            )
            return output.index_select(1, output_order)

    elif effective_metadata.extra.get("minimax_h3_compact_reference_rows"):
        return None
    if cp_group is not None:
        if not pre_rearranged:
            raise ValueError("CP x Ulysses requires globally pre_rearranged=True input shards")
        if query.shape[-1] != 128 or dist.get_world_size() != world * cp_size or world * cp_size not in (8, 16, 32):
            raise ValueError("MindIE CP x Ulysses requires D128 and one complete 8/16/32-rank sequence world")
    if precision == "mxfp8" and query.shape[-1] != 128:
        raise ValueError("native MXFP8 BSA requires head_dim=128")
    spans = plan.video_spans or [{"start": plan.prefix_len, "latent_shape": list(plan.latent_shape)}]
    resource = coordinator.resources.get_or_create(
        ("mindiesd", group, cp_group, query.device, sparse_type, precision, backend),
        lambda: MindIEParallelResource(
            group,
            query.device,
            config,
            cp_group=cp_group,
            precision=precision,
            sparse_type=sparse_type,
            bsa_backend=backend,
        ),
    )
    if resource.config != config:
        raise RuntimeError("MindIE parallel configuration must agree across layers sharing a communicator/device")
    tensors = (query, key, value)
    if precision == "fp16" and query.dtype != torch.float16:
        # H3's BF16 producer stays unchanged; this explicit mode selects FP16
        # attention operands and restores the producer dtype on return.
        tensors = (query.to(torch.float16), key.to(torch.float16), value.to(torch.float16))
    return resource.execute(
        *tensors,
        spans,
        used_len=plan.used_len,
        scale=impl.softmax_scale,
        sparsity=impl.rainfusion.sparsity_for_current_step(),
        pre_rearranged=pre_rearranged and packet_attention is None,
        **(
            {"image_spans": plan.image_spans, "image_sparsity": impl.rainfusion.image_sparsity}
            if packet_attention is None and plan.image_spans
            else {}
        ),
        **({"post_ulysses_attention": packet_attention} if packet_attention is not None else {}),
    ).to(query.dtype)
