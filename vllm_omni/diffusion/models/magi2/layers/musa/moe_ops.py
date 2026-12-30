# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""BF16 grouped GEMMs for the released MAGI-2 routed experts."""

from __future__ import annotations

from collections.abc import Callable

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_ALIGNMENT = 128
_MIN_TOKEN_CHUNK = 1024
_MAX_TOKEN_CHUNK = 49152
_ACT_CHUNK = 8192


def _token_chunk(x: torch.Tensor, top_k: int, intermediate: int) -> int:
    """Bound the BF16 gate/up and activation or FP32 route reduction by available memory."""
    tokens, heads, width = x.shape
    if tokens <= _MIN_TOKEN_CHUNK:
        return tokens
    try:
        free = current_omni_platform.get_free_memory(x.device)
        cached = torch.accelerator.memory_reserved(x.device) - torch.accelerator.memory_allocated(x.device)
    except RuntimeError as exc:
        logger.warning_once("MAGI-2 MoE memory query failed, using %d tokens: %s", _MIN_TOKEN_CHUNK, exc)
        return _MIN_TOKEN_CHUNK

    budget = int((free + max(0, cached)) * 0.55)
    bytes_per_route = max(3 * intermediate * x.element_size(), width * (x.element_size() + 3 * 4)) + 16
    chunk = min(tokens, _MAX_TOKEN_CHUNK)
    while chunk > _MIN_TOKEN_CHUNK and chunk * heads * top_k * bytes_per_route > budget:
        chunk = max(_MIN_TOKEN_CHUNK, chunk // 2)
    return chunk


def routed_experts_bf16(
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor | None:
    """Apply the two grouped GEMMs while preserving the Base routing and SwiGLU."""
    tokens, heads, width = x.shape
    experts, projected, _ = gate_up_weight.shape
    intermediate = down_weight.shape[-1]
    top_k = ids.shape[-1]
    if (
        tokens == 0
        or experts % heads != 0
        or width % _ALIGNMENT != 0
        or intermediate % _ALIGNMENT != 0
        or projected != 2 * intermediate
        or any(w.dtype != torch.bfloat16 or not w.is_contiguous() for w in (gate_up_weight, down_weight))
    ):
        return None

    try:
        from deep_gemm import m_grouped_bf16_gemm_nt_contiguous
        from vllm_musa.jit_kernel.tilelang.deep_gemm_contig_preprocess import (
            can_use_bf16_tilelang,
            deep_gemm_contig_preprocess_bf16_tilelang,
        )
    except ImportError as exc:
        logger.warning_once("MAGI-2 MUSA BF16 grouped MoE is unavailable: %s", exc)
        return None

    if not can_use_bf16_tilelang(x[0], ids[0], experts):
        return None
    head_offsets = torch.arange(heads, device=x.device, dtype=torch.int32) * (experts // heads)
    output = torch.empty_like(x)
    chunk = _token_chunk(x, top_k, intermediate)
    logger.info_once("Using MUSA BF16 per-expert GEMMs for MAGI-2 with %d tokens per chunk.", chunk)

    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        hidden = x[start:end].reshape(-1, width).contiguous()
        route_ids = ids[:, start:end].transpose(0, 1).to(torch.int32) + head_offsets[None, :, None]
        route_ids = route_ids.reshape(-1, top_k).contiguous()

        capacity = route_ids.numel()
        permuted = x.new_empty(capacity, width)
        layout = route_ids.new_empty(capacity)
        src_to_dest = route_ids.new_empty(capacity)
        counts = route_ids.new_empty(experts)
        cursor = torch.empty_like(counts)
        deep_gemm_contig_preprocess_bf16_tilelang(
            hidden,
            route_ids,
            permuted,
            layout,
            src_to_dest,
            torch.empty_like(route_ids),
            counts,
            cursor,
            experts,
            1,
        )
        del hidden, route_ids, layout, cursor

        gate_up = x.new_empty(capacity, projected)
        m_grouped_bf16_gemm_nt_contiguous(permuted, gate_up_weight, gate_up, counts, grouped_mode="per_expert")
        del permuted
        activated = x.new_empty(capacity, intermediate)
        for offset in range(0, capacity, _ACT_CHUNK):
            block = slice(offset, offset + _ACT_CHUNK)
            activated[block].copy_(activation(gate_up[block]))
        del gate_up

        down = x.new_empty(capacity, width)
        m_grouped_bf16_gemm_nt_contiguous(activated, down_weight, down, counts, grouped_mode="per_expert")
        del activated
        routed = down.index_select(0, src_to_dest).reshape(end - start, heads, top_k, width)
        del down, src_to_dest, counts
        weights = probs[:, start:end].transpose(0, 1).unsqueeze(-1)
        output[start:end].copy_((routed.float() * weights.float()).sum(dim=2))
        del routed
    return output


def routed_experts_w8a8(
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_scale_inv: torch.Tensor,
    down_scale_inv: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor | None:
    """Routed experts through MATE's per-expert W8A8 grouped GEMM.

    The sorted route order and the weighted sum follow the MAGI-2 reference.
    Expert banks are consumed in small chunks so the gate/up result stays
    bounded on long sequences. ``None`` leaves the reference path in charge.
    """

    from .fp8_ops import (
        musa_w8a8_grouped_linear,
        musa_w8a8_grouped_linear_quantized_input,
        musa_w8a8_grouped_linear_swiglu,
    )
    from .offline_fp8 import FP8_BLOCK_SIZE

    rows, local_heads, d_head = x.shape
    if gate_up_weight.dtype != torch.float8_e4m3fn or down_weight.dtype != torch.float8_e4m3fn:
        return None
    if local_heads == 0 or gate_up_weight.ndim != 3 or down_weight.ndim != 3:
        return None
    total_experts, projected, width = gate_up_weight.shape
    if total_experts % local_heads or down_weight.shape[0] != total_experts or width != d_head:
        return None
    num_experts = total_experts // local_heads
    d_expert = down_weight.shape[-1]
    if projected != 2 * d_expert or down_weight.shape[1] != d_head:
        return None
    top_k = ids.shape[-1]

    out = torch.zeros(rows, local_heads, d_head, dtype=torch.float32, device=x.device)
    chunk_size = 16
    for head in range(local_heads):
        flat = ids[head].flatten()
        order = torch.argsort(flat, stable=True)
        tokens = order // top_k
        weights = probs[head].flatten()[order]
        counts = torch.bincount(flat, minlength=num_experts)
        counts_cpu = counts.tolist()
        counts_i32 = counts.to(torch.int32)
        inputs = x[:, head].index_select(0, tokens)
        offset = 0
        base = head * num_experts
        for chunk_start in range(0, num_experts, chunk_size):
            chunk_end = min(chunk_start + chunk_size, num_experts)
            chunk_count = sum(counts_cpu[chunk_start:chunk_end])
            if chunk_count == 0:
                continue
            n_chunk = chunk_end - chunk_start
            fused = musa_w8a8_grouped_linear_swiglu(
                inputs[offset : offset + chunk_count],
                gate_up_weight[base + chunk_start : base + chunk_end].view(n_chunk * 2 * d_expert, d_head),
                gate_up_scale_inv[base + chunk_start : base + chunk_end].view(
                    n_chunk * (2 * d_expert // FP8_BLOCK_SIZE), d_head // FP8_BLOCK_SIZE
                ),
                num_modality=n_chunk,
                group_sizes=counts_i32[chunk_start:chunk_end],
            )
            if fused is not None:
                hidden_q, hidden_scale = fused
                down = musa_w8a8_grouped_linear_quantized_input(
                    hidden_q,
                    hidden_scale,
                    down_weight[base + chunk_start : base + chunk_end].view(n_chunk * d_head, d_expert),
                    down_scale_inv[base + chunk_start : base + chunk_end].view(
                        n_chunk * (d_head // FP8_BLOCK_SIZE), d_expert // FP8_BLOCK_SIZE
                    ),
                    num_modality=n_chunk,
                    group_sizes=counts_i32[chunk_start:chunk_end],
                )
                if down is None:
                    return None
            else:
                gate_up = musa_w8a8_grouped_linear(
                    inputs[offset : offset + chunk_count],
                    gate_up_weight[base + chunk_start : base + chunk_end].view(n_chunk * 2 * d_expert, d_head),
                    gate_up_scale_inv[base + chunk_start : base + chunk_end].view(
                        n_chunk * (2 * d_expert // FP8_BLOCK_SIZE), d_head // FP8_BLOCK_SIZE
                    ),
                    num_modality=n_chunk,
                    group_sizes=counts_i32[chunk_start:chunk_end],
                )
                if gate_up is None:
                    return None
                hidden = activation(gate_up)
                down = musa_w8a8_grouped_linear(
                    hidden,
                    down_weight[base + chunk_start : base + chunk_end].view(n_chunk * d_head, d_expert),
                    down_scale_inv[base + chunk_start : base + chunk_end].view(
                        n_chunk * (d_head // FP8_BLOCK_SIZE), d_expert // FP8_BLOCK_SIZE
                    ),
                    num_modality=n_chunk,
                    group_sizes=counts_i32[chunk_start:chunk_end],
                )
                if down is None:
                    return None
            out[:, head].index_add_(
                0,
                tokens[offset : offset + chunk_count],
                down.float() * weights[offset : offset + chunk_count, None],
            )
            offset += chunk_count
    return out.to(x.dtype)


def routed_experts(
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
    *,
    gate_up_scale_inv: torch.Tensor | None = None,
    down_scale_inv: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Dispatch BF16 or offline block-128 routed experts on MUSA."""
    if gate_up_weight.dtype == torch.bfloat16:
        return routed_experts_bf16(x, probs, ids, gate_up_weight, down_weight, activation)
    if gate_up_weight.dtype == torch.float8_e4m3fn:
        if gate_up_scale_inv is None or down_scale_inv is None:
            return None
        return routed_experts_w8a8(
            x,
            probs,
            ids,
            gate_up_weight,
            down_weight,
            gate_up_scale_inv,
            down_scale_inv,
            activation,
        )
    return None
