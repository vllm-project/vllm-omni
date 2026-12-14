# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Ascend NPU multi-head MoE implementation for MAGI-2 Preview."""

from __future__ import annotations

import torch
import torch_npu

from ..native.mh_moe import (
    Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE,
)
from ..native.mh_moe import global_sort_routes, swiglu7_pair


def npu_mh_moe_mx_quant_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
) -> torch.Tensor:
    """W8A8 MXFP8 expert path: per-flat-expert dense MX quantized GEMMs.

    First-integration correctness path: routing/CSR matches the native oracle
    (``torch_mh_moe_forward``) while each non-empty flat expert runs three
    dense ``npu_quant_matmul`` calls against its prepared MX FP8 weight
    chunks. The grouped-MatMul kernel has no per-32 E8M0 block-scale mode, so
    this loop trades launch overhead for the MX format; fusing it is future
    work.
    """
    from vllm_omni.quantization.mx_ops import npu_mx_quant_matmul, npu_mx_quantize

    return _npu_mh_moe_quant_forward_impl(
        x,
        gather_ids,
        probs,
        expert_offsets,
        (w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale),
        npu_mx_quantize,
        npu_mx_quant_matmul,
    )


def npu_mh_moe_int8_quant_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
) -> torch.Tensor:
    """W8A8 INT8 expert path: same routing as MXFP8, integer quantized GEMMs.

    Shares the routing, top-k duplication and expert-sort semantics with the
    MXFP8 path; only the quantization format differs — symmetric int8 with
    per-token activation scales and per-output-channel weight scales.
    """
    from vllm_omni.quantization.int8_ops import npu_int8_quant_matmul, npu_int8_quantize

    return _npu_mh_moe_quant_forward_impl(
        x,
        gather_ids,
        probs,
        expert_offsets,
        (w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale),
        npu_int8_quantize,
        npu_int8_quant_matmul,
    )


def npu_mh_moe_w4a8_quant_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
) -> torch.Tensor:
    """W4 INT4 expert path: int4x8-packed weights, fused dequant GEMMs.

    Same routing/top-k semantics as the W8A8 paths. The activation side of
    the op pair is an identity (BF16 activations — the SoC rejects the fused
    activation-quant input), so only the weight operands differ.
    """
    from vllm_omni.quantization.w4a8_ops import npu_w4_quant_matmul, npu_w4_quantize

    return _npu_mh_moe_quant_forward_impl(
        x,
        gather_ids,
        probs,
        expert_offsets,
        (w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale),
        npu_w4_quantize,
        npu_w4_quant_matmul,
    )


def npu_mh_moe_w4a8_mx_quant_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
) -> torch.Tensor:
    """W4A8 MX expert path: MXFP4 weights, MX FP8 activations.

    Same routing/top-k semantics as the W8A8 paths. Weight operands are
    per-expert N-major MXFP4 chunks with E8M0 block scales (the
    ``w4a8_mxfp4`` preset); the activation side quantizes to MX FP8 with
    per-token E8M0 scales (``mx_ops.npu_w4a8_quantize``).
    """
    from vllm_omni.quantization.mx_ops import npu_w4a8_quant_matmul, npu_w4a8_quantize

    return _npu_mh_moe_quant_forward_impl(
        x,
        gather_ids,
        probs,
        expert_offsets,
        (w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale),
        npu_w4a8_quantize,
        npu_w4a8_quant_matmul,
    )


_EXPERT_M_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def _bucket_expert_rows(rows: int) -> int:
    """Round a per-expert GEMM row count up to a reusable bucket size.

    Without the buckets every expert's variable token count allocates a
    fresh output shape each step; under eager execution with
    ``expandable_segments`` the caching allocator only grows across layers
    and denoise steps (the W8A8 E2E memory blockage). Rounding M up to the
    ``_EXPERT_M_BUCKETS`` ladder collapses the per-forward allocation set to
    a handful of reusable sizes. Padded rows are zeros and sliced away
    before routing.
    """
    for bucket in _EXPERT_M_BUCKETS:
        if rows <= bucket:
            return bucket
    return rows


def _pad_quant_rows(
    x_q: torch.Tensor, x_scale: torch.Tensor | None, rows: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-pad the leading (token) dim of a quantized operand to ``rows``."""
    pad = rows - x_q.shape[0]
    if pad <= 0:
        return x_q, x_scale
    x_q = torch.cat([x_q, x_q.new_zeros((pad, *x_q.shape[1:]))], dim=0)
    if x_scale is not None:
        x_scale = torch.cat([x_scale, x_scale.new_zeros((pad, *x_scale.shape[1:]))], dim=0)
    return x_q, x_scale


def _npu_mh_moe_quant_forward_impl(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    quantize,
    quant_matmul,
) -> torch.Tensor:
    """Shared quantized expert loop for every expert quantization format.

    ``weights`` is ``(w_gate, gate_scale, w_up, up_scale, w_down, down_scale)``
    with per-flat-expert GEMM operands (K/N orientation per format).
    Activation scales are computed after the token/head gather, so they
    always correspond to the expert-sorted rows each GEMM consumes.

    Allocation hygiene (the W8A8 E2E memory-blockage fixes, shared by all
    formats): the expert offsets are copied to the host once per forward
    instead of two ``.item()`` syncs per expert, and every GEMM's row count
    is rounded up to a bucket (``_EXPERT_M_BUCKETS``) with zero padding so
    the caching allocator sees a small, repeating set of shapes instead of
    one fresh size per expert per step.
    """
    w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale = weights
    if x.ndim != 3:
        raise ValueError("multi-head MoE input must be [tokens,heads,head_dim]")
    output = torch.zeros_like(x)
    experts_per_head = (expert_offsets.numel() - 1) // x.shape[1]
    offsets = expert_offsets.tolist()
    for flat_expert in range(len(offsets) - 1):
        begin, end = offsets[flat_expert], offsets[flat_expert + 1]
        if begin == end:
            continue
        rows = _bucket_expert_rows(end - begin)
        head = flat_expert // experts_per_head
        token_ids = gather_ids[begin:end].long()
        expert_input = x.index_select(0, token_ids)[:, head]
        x_q, x_scale = quantize(expert_input)
        x_q, x_scale = _pad_quant_rows(x_q, x_scale, rows)
        gate = quant_matmul(x_q, x_scale, w_gate[flat_expert], w_gate_scale[flat_expert], output_dtype=x.dtype)
        up = quant_matmul(x_q, x_scale, w_up[flat_expert], w_up_scale[flat_expert], output_dtype=x.dtype)
        hidden = swiglu7_pair(gate, up)[: end - begin]
        h_q, h_scale = quantize(hidden)
        h_q, h_scale = _pad_quant_rows(h_q, h_scale, rows)
        expert_output = quant_matmul(h_q, h_scale, w_down[flat_expert], w_down_scale[flat_expert], output_dtype=x.dtype)
        expert_output = expert_output[: end - begin] * probs[begin:end, None].to(expert_output.dtype)
        output[:, head].index_add_(0, token_ids, expert_output)
    return output


def npu_mh_moe_forward(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Ascend grouped-MatMul path for independently routed MAGI-2 MoE heads."""

    if x.ndim != 3:
        raise ValueError("multi-head MoE input must be [tokens,heads,head_dim]")
    sequence, heads, head_dim = x.shape
    if topk_probs.shape != topk_indices.shape or topk_indices.ndim != 3:
        raise ValueError("top-k probabilities and indices must have [heads,tokens,k]")
    if topk_indices.shape[:2] != (heads, sequence):
        raise ValueError(
            "top-k routing shape does not match the multi-head MoE input: "
            f"{tuple(topk_indices.shape)} vs {tuple(x.shape)}"
        )
    num_flat_experts = heads * num_experts
    if num_flat_experts > 1024:
        raise ValueError(
            "Ascend grouped MatMul supports at most 1024 local expert groups; "
            f"got {heads} heads x {num_experts} experts. Use SP/TP head sharding."
        )
    if w_gate.shape[0] != num_flat_experts:
        raise ValueError(f"expected {num_flat_experts} flattened experts, got {w_gate.shape[0]}")

    top_k = topk_indices.shape[-1]
    flat_x = x.reshape(sequence * heads, head_dim).contiguous()
    head_offsets = torch.arange(heads, device=x.device, dtype=topk_indices.dtype).view(1, heads, 1).mul(num_experts)
    flat_ids = (topk_indices.permute(1, 0, 2).contiguous() + head_offsets).reshape(sequence * heads, top_k)
    flat_ids = flat_ids.to(torch.int32).contiguous()
    flat_probs = topk_probs.permute(1, 0, 2).contiguous().reshape(sequence * heads, top_k)

    routed = torch_npu.npu_moe_init_routing_v2(
        flat_x,
        flat_ids,
        scale=None,
        active_num=flat_x.shape[0] * top_k,
        expert_num=num_flat_experts,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_flat_experts],
        quant_mode=-1,
        row_idx_type=0,
    )
    sorted_hidden, expanded_row_idx, expert_tokens = routed[:3]
    grouped_kwargs = {
        "split_item": 2,
        "group_list_type": 0,
        "group_type": 0,
        "group_list": expert_tokens.to(torch.int64),
    }
    gate = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden],
        weight=[w_gate],
        **grouped_kwargs,
    )[0]
    up = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden],
        weight=[w_up],
        **grouped_kwargs,
    )[0]
    hidden = swiglu7_pair(gate, up)
    sorted_output = torch_npu.npu_grouped_matmul(
        x=[hidden],
        weight=[w_down],
        **grouped_kwargs,
    )[0]
    output = torch_npu.npu_moe_token_unpermute(
        permuted_tokens=sorted_output,
        sorted_indices=torch.abs(expanded_row_idx),
        probs=flat_probs.to(sorted_output.dtype),
    )
    return output.view_as(x)


class Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Checkpoint-compatible MAGI-2 MoE with Ascend fused local kernels."""

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        if x_heads.device.type != "npu":
            return super()._local_forward(x_heads)
        if self.quant_experts:
            probabilities, indices = self._route(x_heads)
            gather_ids, sorted_probs, offsets = global_sort_routes(probabilities, indices, self.num_experts)
            if self.quant_format == "mxfp8":
                quant_forward = npu_mh_moe_mx_quant_forward
            elif self.quant_format == "mxfp4":
                quant_forward = npu_mh_moe_w4a8_mx_quant_forward
            elif self.quant_format == "w4a8":
                quant_forward = npu_mh_moe_w4a8_quant_forward
            else:
                quant_forward = npu_mh_moe_int8_quant_forward
            return quant_forward(
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                self.W_gate,
                self.W_gate_scale,
                self.W_up,
                self.W_up_scale,
                self.W_down,
                self.W_down_scale,
            )
        probabilities, indices = self._route(x_heads)
        return npu_mh_moe_forward(
            x_heads,
            probabilities,
            indices,
            self.num_experts,
            self.W_gate,
            self.W_up,
            self.W_down,
        )


__all__ = ["Magi2MultiHeadMoE"]
