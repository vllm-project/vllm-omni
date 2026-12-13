# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# ruff: noqa: N803

"""CUDA/MUSA BF16 routed GEMMs for the MAGI-2 fast path.

The BF16 grouped GEMM is adapted from SGLang's Apache-2.0 implementation at
``d533d3bf464d280f180e18d4d396e613a5998502``. This module implements only
MAGI-2's interleaved gate/up GEMM with SwiGLU7 and routed down GEMM.
CUDA and MUSA share these kernels, with launch settings owned by each backend.
The SandAI-derived Triton reference kernel supports resource-aware tile selection.
The pure-Torch reference implementation is owned by the native backend.
"""

from __future__ import annotations

import math

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ..native.mh_moe import torch_mh_moe_forward

logger = init_logger(__name__)


@triton.jit
def _write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    compute_type,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, accumulator, mask=token_mask[:, None] & (offs_cn[None, :] < N))


@triton.jit
def _fused_moe_bf16_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    even_Ks: tl.constexpr,
    FUSE_SWIGLU: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
):
    # Group program IDs to preserve the original L2 reuse order.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts_i32 = tl.load(expert_ids_ptr + pid_m)
    off_experts = off_experts_i32.to(tl.int64)
    if off_experts == -1:
        if FUSE_SWIGLU:
            # The filtered down GEMM never reads these half-width rows.
            return
        _write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_SIZE_K):
        if even_Ks:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k_start),
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k_start, other=0.0)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator *= moe_weight[:, None]
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if FUSE_SWIGLU:
        # Keep GEMM accumulators in FP32 through SwiGLU7.
        acc_pairs = tl.reshape(accumulator, (BLOCK_SIZE_M, BLOCK_SIZE_N // 2, 2))
        gate, up = tl.split(acc_pairs)
        gate_c = tl.minimum(gate, SWIGLU_LIMIT)
        up_c = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        out_act = (gate_c * tl.sigmoid(SWIGLU_ALPHA * gate_c) * (up_c + 1.0)).to(compute_type)
        offs_half = pid_n * (BLOCK_SIZE_N // 2) + tl.arange(0, BLOCK_SIZE_N // 2)
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_half[None, :]
        tl.store(c_ptrs, out_act, mask=token_mask[:, None] & (offs_half[None, :] < N // 2))
    else:
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        tl.store(c_ptrs, accumulator.to(compute_type), mask=token_mask[:, None] & (offs_cn[None, :] < N))


def invoke_fused_moe_bf16(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k: int,
    config: dict[str, int],
    fuse_swiglu: bool,
) -> None:
    """Launch one BF16 MAGI-2 GEMM in the original route order.

    Gate/up calls use interleaved ``B=[experts, 2*intermediate, hidden]`` and
    retain FP32 accumulators through SwiGLU7 before writing BF16
    ``C=[routes, intermediate]``. Down calls use ``B=[experts, hidden,
    intermediate]`` and write ``C=[tokens, router_top_k, hidden]``. The latter
    multiplies routing weights in FP32 before the BF16 output cast.
    """
    if any(t.dtype != torch.bfloat16 for t in (A, B, C)):
        raise ValueError("MAGI-2 fused MoE requires BF16 activations, weights, and output")
    if A.ndim != 2 or B.ndim != 3 or topk_weights.ndim != 2:
        raise ValueError("MAGI-2 fused MoE expects A [tokens, K], B [experts, N, K], and 2D routing weights")
    if not isinstance(fuse_swiglu, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("fuse_swiglu must be a bool and top_k must be a positive integer")
    expected_top_k = topk_weights.shape[1] if fuse_swiglu else 1
    if top_k != expected_top_k or A.shape[0] * top_k != topk_weights.numel():
        raise ValueError("top_k and activation rows do not match the gate/up or down routing layout")
    if B.shape[1] == 0 or B.shape[2] == 0 or A.shape[1] != B.shape[2]:
        raise ValueError("MAGI-2 fused MoE requires matching nonempty GEMM dimensions")
    if fuse_swiglu and B.shape[1] % 2:
        raise ValueError("SwiGLU7 requires an even number of interleaved gate/up rows")
    expected_shape = (topk_weights.numel(), B.shape[1] // 2) if fuse_swiglu else (*topk_weights.shape, B.shape[1])
    if C.shape != expected_shape or not C.is_contiguous():
        raise ValueError("MAGI-2 fused MoE output must have the contiguous routed output layout")
    if not topk_weights.is_floating_point() or not topk_weights.is_contiguous():
        raise ValueError("routing weights must be a contiguous floating-point tensor")
    for name, tensor in (
        ("sorted_token_ids", sorted_token_ids),
        ("expert_ids", expert_ids),
    ):
        if tensor.ndim != 1 or not tensor.is_contiguous() or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a contiguous 1D integer tensor")
    if num_tokens_post_padded.numel() != 1 or num_tokens_post_padded.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("num_tokens_post_padded must contain one integer")
    tensors = (B, C, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded)
    if any(t.device != A.device for t in tensors):
        raise ValueError("MAGI-2 fused MoE tensors must share a device")

    supported_config = {
        "BLOCK_SIZE_M": (128,),
        "BLOCK_SIZE_N": (64, 128, 256, 512),
        "BLOCK_SIZE_K": (16, 32, 64, 128),
        "GROUP_SIZE_M": (16,),
        "num_warps": (4, 8, 16, 32),
        "num_stages": (1, 2, 3, 4),
    }
    if config.keys() != supported_config.keys() or any(
        type(config[key]) is not int or config[key] not in values for key, values in supported_config.items()
    ):
        raise ValueError("invalid MAGI-2 BF16 MoE launch config")
    if expert_ids.numel() < triton.cdiv(sorted_token_ids.numel(), config["BLOCK_SIZE_M"]):
        raise ValueError("expert_ids must contain one expert per padded token block")
    if sorted_token_ids.numel() % config["BLOCK_SIZE_M"]:
        raise ValueError("sorted_token_ids capacity must be block aligned")

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (
            triton.cdiv(sorted_token_ids.shape[0], meta["BLOCK_SIZE_M"])
            * triton.cdiv(B.shape[1], meta["BLOCK_SIZE_N"]),
        )

    _fused_moe_bf16_kernel[grid](
        A,
        B,
        C,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.shape[1],
        B.shape[2],
        sorted_token_ids.shape[0],
        topk_weights.numel(),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(-2),
        C.stride(-1),
        MUL_ROUTED_WEIGHT=not fuse_swiglu,
        top_k=top_k,
        compute_type=tl.bfloat16,
        even_Ks=B.shape[2] % config["BLOCK_SIZE_K"] == 0,
        FUSE_SWIGLU=fuse_swiglu,
        SWIGLU_ALPHA=1.702 if fuse_swiglu else 0.0,
        SWIGLU_LIMIT=7.0 if fuse_swiglu else 0.0,
        **config,
    )


@triton.jit
def _grouped_gemm_bf16_sorted_kernel(
    X,
    W,
    Z,
    P,
    Routes,
    Experts,
    Total,
    Y,
    S: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    DE: tl.constexpr,
    CAP: tl.constexpr,
    XS: tl.constexpr,
    XH: tl.constexpr,
    XD: tl.constexpr,
    PH: tl.constexpr,
    PS: tl.constexpr,
    PK: tl.constexpr,
    WE: tl.constexpr,
    WI: tl.constexpr,
    WN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    GATE: tl.constexpr,
):
    """Grouped BF16 GEMM writing/reading a contiguous sorted-padded intermediate."""
    N: tl.constexpr = 2 * DE if GATE else D
    KK: tl.constexpr = D if GATE else DE
    EVEN_K: tl.constexpr = KK % BK == 0
    EVEN_N: tl.constexpr = N % BN == 0
    NM: tl.constexpr = CAP // BM
    NN: tl.constexpr = triton.cdiv(N, BN)
    pid = tl.program_id(0)
    first = pid // (GM * NN) * GM
    group_m = tl.minimum(NM - first, GM)
    mi = first + pid % (GM * NN) % group_m
    ni = pid % (GM * NN) // group_m
    if mi * BM >= tl.load(Total):
        return
    rows = mi * BM + tl.arange(0, BM)
    routes = tl.load(Routes + rows)
    valid = routes < S * H * K
    expert = tl.load(Experts + mi).to(tl.int64)
    ns = tl.max_contiguous(tl.multiple_of(ni * BN + tl.arange(0, BN), BN), BN)
    ks = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    head = routes // (S * K)
    token = routes // K % S
    if GATE:
        ap = X + token[:, None].to(tl.int64) * XS + head[:, None].to(tl.int64) * XH + ks[None, :] * XD
    else:
        ap = Z + rows[:, None].to(tl.int64) * DE + ks[None, :]
    bp = W + expert * WE + ks[:, None].to(tl.int64) * WI + ns[None, :].to(tl.int64) * WN
    acc = tl.zeros((BM, BN), tl.float32)
    for inner in range(triton.cdiv(KK, BK)):
        if EVEN_K:
            a = tl.load(ap, valid[:, None], other=0)
        else:
            a = tl.load(ap, valid[:, None] & (inner * BK + ks < KK)[None, :], other=0)
        if EVEN_K and EVEN_N:
            b = tl.load(bp)
        elif EVEN_K:
            b = tl.load(bp, (ns < N)[None, :], other=0)
        elif EVEN_N:
            b = tl.load(bp, (inner * BK + ks < KK)[:, None], other=0)
        else:
            b = tl.load(bp, (inner * BK + ks < KK)[:, None] & (ns < N)[None, :], other=0)
        acc = tl.dot(a, b, acc)
        ap += BK * (XD if GATE else 1)
        bp += BK * WI
    if GATE:
        gate, up = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = tl.minimum(gate, 7.0)
        u = tl.maximum(tl.minimum(up, 7.0), -7.0)
        hidden = (g * tl.sigmoid(1.702 * g) * (u + 1.0)).to(tl.bfloat16)
        nc = ni * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(
            Z + rows[:, None].to(tl.int64) * DE + nc[None, :],
            hidden,
            valid[:, None] & (nc < DE)[None, :],
        )
    else:
        choice = (routes % K).to(tl.int64)
        prob = tl.load(
            P + head.to(tl.int64) * PH + token.to(tl.int64) * PS + choice * PK,
            valid,
            other=0,
        ).to(tl.float32)
        dest = ((token.to(tl.int64) * H + head.to(tl.int64)) * K + choice) * D
        tl.store(
            Y + dest[:, None] + ns[None, :],
            (acc * prob[:, None]).to(tl.bfloat16),
            valid[:, None] & (ns < D)[None, :],
        )


@triton.jit
def _reduce_bf16_routes_kernel(R, Y, T: tl.constexpr, K: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    """Deterministically sum ``K`` weighted route outputs per ``[token, head]`` in FP32."""
    pos = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
    token, d = pos // D, pos % D
    acc = tl.zeros((B,), dtype=tl.float32)
    for choice in tl.static_range(K):
        acc += tl.load(R + (token * K + choice) * D + d, token < T, other=0).to(tl.float32)
    tl.store(Y + pos, acc.to(tl.bfloat16), token < T)


_RESOLVED_SORTED_BF16_CONFIG: dict[tuple[torch.device, int, int, int, bool], tuple[int, int, int, int]] = {}


def _sorted_bf16_candidates(bn: int, bk: int, num_warps: int, num_stages: int) -> tuple[tuple[int, int, int, int], ...]:
    candidates: list[tuple[int, int, int, int]] = [(bn, bk, num_warps, num_stages)]
    if bn >= 256:
        candidates.append((256, min(bk, 32), min(num_warps, 8), 2))
    if bn >= 256 or bk >= 64:
        candidates.append((min(bn, 128), min(bk, 64), 4, 2))
    candidates.append((min(bn, 128), min(bk, 32), 4, 2))
    return tuple(dict.fromkeys(candidates))


def invoke_fused_moe_bf16_sorted(
    x: torch.Tensor,
    w: torch.Tensor,
    z: torch.Tensor,
    probabilities: torch.Tensor,
    routes: torch.Tensor,
    experts: torch.Tensor,
    total_padded: torch.Tensor,
    routed_output: torch.Tensor,
    *,
    num_tokens: int,
    num_heads: int,
    num_experts: int,
    top_k: int,
    d_head: int,
    d_expert: int,
    capacity: int,
    bm: int,
    bn: int,
    bk: int,
    gm: int,
    num_warps: int,
    num_stages: int,
    fuse_swiglu: bool,
) -> None:
    """Launch the contiguous-sorted-intermediate BF16 grouped GEMM kernel."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or z.dtype != torch.bfloat16:
        raise ValueError("invoke_fused_moe_bf16_sorted requires BF16 tensors")
    if routed_output.dtype != torch.bfloat16:
        raise ValueError("invoke_fused_moe_bf16_sorted requires BF16 routed_output")
    if x.ndim != 3 or w.ndim != 3 or z.ndim != 2 or probabilities.ndim != 3 or routed_output.ndim != 2:
        raise ValueError("invoke_fused_moe_bf16_sorted expects 3D x/w/probabilities and 2D z/routed_output")
    if not isinstance(fuse_swiglu, bool):
        raise ValueError("fuse_swiglu must be a bool")
    if any(
        type(val) is not int or val < 1
        for val in (num_tokens, num_heads, num_experts, top_k, d_head, d_expert, capacity)
    ):
        raise ValueError("invoke_fused_moe_bf16_sorted dimensions must be positive integers")
    if x.shape != (num_tokens, num_heads, d_head) or probabilities.shape != (num_heads, num_tokens, top_k):
        raise ValueError(
            "x must have shape (num_tokens, num_heads, d_head) and probabilities (num_heads, num_tokens, top_k)"
        )
    if not probabilities.is_floating_point():
        raise ValueError("probabilities must be a floating-point tensor")
    expected_w_shape = (
        (num_heads * num_experts, 2 * d_expert, d_head)
        if fuse_swiglu
        else (
            num_heads * num_experts,
            d_head,
            d_expert,
        )
    )
    if w.shape != expected_w_shape:
        raise ValueError(f"weight shape {tuple(w.shape)} does not match expected {expected_w_shape}")
    if z.shape != (capacity, d_expert) or routed_output.shape != (num_tokens * num_heads * top_k, d_head):
        raise ValueError("z or routed_output shape does not match routed GEMM layout")
    if not z.is_contiguous() or not routed_output.is_contiguous():
        raise ValueError("sorted intermediate and routed output must be contiguous")
    for name, tensor in (("routes", routes), ("experts", experts)):
        if tensor.ndim != 1 or not tensor.is_contiguous() or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a contiguous 1D integer tensor")
    if total_padded.numel() != 1 or total_padded.dtype not in (torch.int32, torch.int64):
        raise ValueError("total_padded must contain one integer")
    if any(t.device != x.device for t in (w, z, probabilities, routes, experts, total_padded, routed_output)):
        raise ValueError("invoke_fused_moe_bf16_sorted tensors must share a device")
    if bm not in (16, 32, 64, 128) or bn not in (64, 128, 256, 512) or bk not in (16, 32, 64, 128):
        raise ValueError("invalid MAGI-2 sorted BF16 MoE tile dimensions")
    if gm not in (8, 16) or num_warps not in (4, 8, 16, 32) or num_stages not in (1, 2, 3, 4):
        raise ValueError("invalid MAGI-2 sorted BF16 MoE launch parameters")
    if capacity % bm or routes.numel() < capacity or experts.numel() < capacity // bm:
        raise ValueError("capacity must be block aligned and backed by routes/experts buffers")
    n_out = 2 * d_expert if fuse_swiglu else d_head
    cache_key = (x.device, d_head, d_expert, bm, fuse_swiglu)
    candidates = _sorted_bf16_candidates(bn, bk, num_warps, num_stages)
    resolved = _RESOLVED_SORTED_BF16_CONFIG.get(cache_key)
    if resolved is not None and resolved in candidates:
        candidates = candidates[candidates.index(resolved) :]
    out_of_resources = getattr(getattr(getattr(triton, "runtime", None), "errors", None), "OutOfResources", None)
    for idx, (cand_bn, cand_bk, cand_warps, cand_stages) in enumerate(candidates):
        grid = (capacity // bm * triton.cdiv(n_out, cand_bn),)
        try:
            _grouped_gemm_bf16_sorted_kernel[grid](
                x,
                w,
                z,
                probabilities,
                routes,
                experts,
                total_padded,
                routed_output,
                num_tokens,
                num_heads,
                num_experts,
                top_k,
                d_head,
                d_expert,
                capacity,
                *x.stride(),
                *probabilities.stride(),
                w.stride(0),
                w.stride(2),
                w.stride(1),
                bm,
                cand_bn,
                cand_bk,
                gm,
                fuse_swiglu,
                num_warps=cand_warps,
                num_stages=cand_stages,
            )
        except Exception as exc:
            if out_of_resources is not None and isinstance(exc, out_of_resources) and idx + 1 < len(candidates):
                continue
            raise
        _RESOLVED_SORTED_BF16_CONFIG[cache_key] = (cand_bn, cand_bk, cand_warps, cand_stages)
        return


def invoke_reduce_bf16_routes(
    routed_output: torch.Tensor,
    output: torch.Tensor,
    *,
    num_tokens: int,
    num_heads: int,
    top_k: int,
    d_head: int,
    block_size: int,
    num_warps: int,
) -> None:
    """Reduce ``[S * H * K, D]`` route outputs to ``[S, H, D]`` in FP32."""
    total_heads = num_tokens * num_heads
    if total_heads == 0:
        return
    grid = (triton.cdiv(total_heads * d_head, block_size),)
    _reduce_bf16_routes_kernel[grid](
        routed_output,
        output,
        total_heads,
        top_k,
        d_head,
        block_size,
        num_warps=num_warps,
    )


@triton.jit
def _route_gather_kernel(
    order_ptr,
    probs_ptr,
    gather_ids_ptr,
    sorted_probs_ptr,
    num_routes,
    routes_per_head,
    top_k,
    block: tl.constexpr,
):
    """Materialize the CSR payload from a permutation without a token index buffer."""

    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < num_routes
    source = tl.load(order_ptr + offsets, mask=mask, other=0)
    # The pre-sort layout is [head, token, route], so the token id of a flat
    # position is implied by the position itself.
    tl.store(gather_ids_ptr + offsets, ((source % routes_per_head) // top_k).to(tl.int32), mask=mask)
    tl.store(sorted_probs_ptr + offsets, tl.load(probs_ptr + source, mask=mask, other=0.0), mask=mask)


def _reference_global_sort_routes(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unfused reference layout builder.  Kept as the oracle for the fast path."""

    heads, sequence, top_k = topk_indices.shape
    device = topk_indices.device
    head_offset = torch.arange(heads, device=device).view(heads, 1, 1) * num_experts
    flattened_experts = (topk_indices + head_offset).reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_tokens = torch.arange(sequence, device=device).view(1, sequence, 1).expand(heads, sequence, top_k).reshape(-1)
    order = flattened_experts.argsort(stable=True)
    gather_ids = flat_tokens[order].to(torch.int32)
    sorted_probs = flat_probs[order].float()
    counts = torch.bincount(flattened_experts, minlength=heads * num_experts)
    offsets = torch.zeros(heads * num_experts + 1, device=device, dtype=torch.long)
    offsets[1:] = counts.cumsum(0)
    return gather_ids, sorted_probs, offsets


def global_sort_routes(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert per-head routes into a stable flattened-expert CSR layout.

    Bit-identical to :func:`_reference_global_sort_routes`, but the flattened
    expert keys are sorted in the narrowest integer type that holds them, the
    token ids are derived from the permutation instead of being gathered from a
    materialized index tensor, and the CSR offsets come from a binary search
    over the sorted keys rather than from ``torch.bincount``, which synchronizes.
    """

    if topk_probs.shape != topk_indices.shape or topk_indices.ndim != 3:
        raise ValueError("top-k probabilities and indices must have the same [H,S,K] shape")
    heads, sequence, top_k = topk_indices.shape
    device = topk_indices.device
    flat_experts = heads * num_experts
    if not topk_indices.is_cuda or sequence == 0:
        return _reference_global_sort_routes(topk_probs, topk_indices, num_experts)

    # int16 halves the radix-sort key traffic and is exact while the largest
    # flattened expert id stays inside a signed 16-bit value.
    key_dtype = torch.int16 if flat_experts <= torch.iinfo(torch.int16).max else torch.int32
    head_offset = torch.arange(heads, device=device, dtype=key_dtype).view(heads, 1, 1) * num_experts
    keys = (topk_indices.to(key_dtype) + head_offset).reshape(-1)
    sorted_keys, order = torch.sort(keys, stable=True)

    num_routes = order.numel()
    gather_ids = torch.empty(num_routes, device=device, dtype=torch.int32)
    sorted_probs = torch.empty(num_routes, device=device, dtype=torch.float32)
    block = 1024
    _route_gather_kernel[(triton.cdiv(num_routes, block),)](
        order,
        topk_probs.reshape(-1).contiguous(),
        gather_ids,
        sorted_probs,
        num_routes,
        sequence * top_k,
        top_k,
        block,
    )
    bounds = torch.arange(flat_experts + 1, device=device, dtype=key_dtype)
    offsets = torch.searchsorted(sorted_keys, bounds)
    return gather_ids, sorted_probs, offsets


# Keep these compile-time constants portable across Triton 3.2 and 3.7 while
# allowing CPU-only imports through vLLM's no-Triton placeholder.
_SWIGLU7_ALPHA = tl.constexpr(1.702) if HAS_TRITON else 1.702
_SWIGLU7_LIMIT = tl.constexpr(7.0) if HAS_TRITON else 7.0
_SWIGLU7_BIAS = tl.constexpr(1.0) if HAS_TRITON else 1.0


@triton.jit
def _swiglu7_kernel(gate, up, out_dtype: tl.constexpr):
    gate_clamped = tl.minimum(gate, _SWIGLU7_LIMIT)
    up_clamped = tl.maximum(tl.minimum(up, _SWIGLU7_LIMIT), -_SWIGLU7_LIMIT)
    sigmoid = tl.sigmoid(_SWIGLU7_ALPHA * gate_clamped)
    swish = gate_clamped * sigmoid
    return (swish * (up_clamped + _SWIGLU7_BIAS)).to(out_dtype)


@triton.jit
def _binary_search_expert(
    cumulative_tiles,
    tile_id,
    num_experts: tl.constexpr,
    log2_num_experts: tl.constexpr,
):
    lo = 0
    hi = num_experts
    for _ in tl.static_range(0, log2_num_experts + 1):
        mid = (lo + hi + 1) // 2
        below = tl.load(cumulative_tiles + mid) <= tile_id
        lo = tl.where(below, mid, lo)
        hi = tl.where(below, hi, mid - 1)
    return lo


@triton.jit
def _mh_moe_kernel(
    x_ptr,
    wg_ptr,
    wu_ptr,
    wd_ptr,
    y_ptr,
    gather_ids_ptr,
    probs_ptr,
    expert_offsets_ptr,
    cumulative_tiles_ptr,
    stride_x_s,
    stride_x_h,
    stride_x_dh,
    stride_wg_e,
    stride_wg_dh,
    stride_wg_de,
    stride_wu_e,
    stride_wu_dh,
    stride_wu_de,
    stride_wd_e,
    stride_wd_de,
    stride_wd_dh,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    d_head: tl.constexpr,
    d_expert: tl.constexpr,
    num_heads: tl.constexpr,
    num_flat_experts: tl.constexpr,
    log2_num_experts: tl.constexpr,
    block_t: tl.constexpr,
    block_dh: tl.constexpr,
    block_de: tl.constexpr,
    acc_dtype: tl.constexpr,
    deterministic: tl.constexpr = False,
):
    tile_id = tl.program_id(0)
    total_tiles = tl.load(cumulative_tiles_ptr + num_flat_experts)
    if tile_id >= total_tiles:
        return

    expert = _binary_search_expert(cumulative_tiles_ptr, tile_id, num_flat_experts, log2_num_experts)
    expert_i64 = expert.to(tl.int64)
    head = expert // (num_flat_experts // num_heads)
    tile_in_expert = tile_id - tl.load(cumulative_tiles_ptr + expert)
    token_start = tl.load(expert_offsets_ptr + expert) + tile_in_expert * block_t
    expert_end = tl.load(expert_offsets_ptr + expert + 1)
    count = tl.minimum(token_start + block_t, expert_end) - token_start

    dh_block_offsets = tl.arange(0, block_dh)
    de_block_offsets = tl.arange(0, block_de)
    token_offsets = tl.arange(0, block_t)
    dh_offsets = tl.arange(0, d_head)

    token_positions = token_start + token_offsets
    token_mask = token_offsets < count
    # Token indices fit in int32, but multiplying a large packed-batch index by
    # the hidden-width stride does not. Promote before computing element offsets.
    gather_ids = tl.load(gather_ids_ptr + token_positions, mask=token_mask, other=0).to(tl.int64)
    probabilities = tl.load(probs_ptr + token_positions, mask=token_mask, other=0.0)
    x_base = gather_ids * stride_x_s + head * stride_x_h
    output_acc = tl.zeros([block_t, d_head], dtype=acc_dtype)

    for de_start in tl.range(0, d_expert, block_de):
        de_offsets = de_start + de_block_offsets
        gate_acc = tl.zeros([block_t, block_de], dtype=acc_dtype)
        up_acc = tl.zeros([block_t, block_de], dtype=acc_dtype)
        for dh_start in tl.static_range(0, d_head, block_dh):
            local_dh = dh_start + dh_block_offsets
            x_block = tl.load(
                x_ptr + x_base[:, None] + local_dh[None, :] * stride_x_dh,
                mask=token_mask[:, None],
                other=0.0,
            )
            wg = tl.load(
                wg_ptr
                + expert_i64 * stride_wg_e
                + local_dh[:, None] * stride_wg_dh
                + de_offsets[None, :] * stride_wg_de
            )
            wu = tl.load(
                wu_ptr
                + expert_i64 * stride_wu_e
                + local_dh[:, None] * stride_wu_dh
                + de_offsets[None, :] * stride_wu_de
            )
            gate_acc += tl.dot(x_block, wg)
            up_acc += tl.dot(x_block, wu)
        hidden = _swiglu7_kernel(gate_acc, up_acc, wd_ptr.dtype.element_ty)
        down = tl.load(
            wd_ptr + expert_i64 * stride_wd_e + de_offsets[:, None] * stride_wd_de + dh_offsets[None, :] * stride_wd_dh
        )
        output_acc += tl.dot(hidden, down)
    output_acc = output_acc * probabilities[:, None]

    if deterministic:
        output_ptrs = y_ptr + token_positions[:, None] * stride_y_s + dh_offsets[None, :] * stride_y_dh
        tl.store(output_ptrs, output_acc.to(y_ptr.dtype.element_ty), mask=token_mask[:, None])
    else:
        output_base = gather_ids * stride_y_s + head * stride_y_h
        output_ptrs = y_ptr + output_base[:, None] + dh_offsets[None, :] * stride_y_dh
        tl.atomic_add(output_ptrs, output_acc.to(y_ptr.dtype.element_ty), mask=token_mask[:, None])


def _deterministic_scatter(
    sorted_output: torch.Tensor,
    reference: torch.Tensor,
    gather_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    num_flat_experts = expert_offsets.numel() - 1
    experts_per_head = num_flat_experts // reference.shape[1]
    expert_lengths = torch.diff(expert_offsets)
    head_values = torch.arange(num_flat_experts, device=gather_ids.device) // experts_per_head
    head_ids = torch.repeat_interleave(head_values, expert_lengths)
    scatter_ids = gather_ids.long() * reference.shape[1] + head_ids.long()
    output = torch.zeros_like(reference).view(-1, reference.shape[-1])
    output.scatter_add_(0, scatter_ids[:, None].expand_as(sorted_output), sorted_output.to(output.dtype))
    return output.view_as(reference)


# Cache successful tiles separately for each device, dtype, expert shape and
# scatter mode. Resource requirements can differ between kernel specializations.
_RESOLVED_BLOCK_CONFIG: dict[tuple[torch.device, torch.dtype, int, int, bool], tuple[int, int, int, int, int]] = {}


def _block_config_candidates(device_id: int) -> tuple[tuple[int, int, int, int, int], ...]:
    """Return supported reference-kernel tiles in preference order."""

    capability = current_omni_platform.get_device_capability(device_id)
    if capability is not None and capability.major >= 10:  # Blackwell
        # The [block_t, d_head] accumulator can exceed Blackwell tensor memory.
        return ((128, 64, 32, 2, 8), (64, 64, 32, 2, 8), (64, 64, 32, 2, 4))
    # BLOCK_T=128 needs 122,880 bytes of shared memory and is not safe on the
    # qualified L20X path.  This is the reference kernel's portable config.
    return ((64, 64, 32, 2, 4),)


def triton_mh_moe_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    deterministic: bool = False,
) -> torch.Tensor:
    """Fused gather/expert/scatter kernel for released MAGI dimensions."""

    routed_tokens = gather_ids.numel()
    if routed_tokens == 0:
        return torch.zeros_like(x)
    d_head, d_expert = x.shape[-1], w_down.shape[1]
    if d_head % 64 or d_expert % 32:
        return torch_mh_moe_forward(x, gather_ids, probs, expert_offsets, w_gate, w_up, w_down)

    if deterministic:
        output = torch.empty((routed_tokens, 1, d_head), device=x.device, dtype=x.dtype)
    else:
        output = torch.zeros_like(x)
    num_flat_experts = expert_offsets.numel() - 1
    log2_experts = max(1, math.ceil(math.log2(max(num_flat_experts, 1) + 1)))
    cache_key = (x.device, x.dtype, d_head, d_expert, deterministic)
    device_id = 0 if x.device.index is None else x.device.index
    candidates = _block_config_candidates(device_id)
    resolved = _RESOLVED_BLOCK_CONFIG.get(cache_key)
    if resolved is not None:
        try:
            candidates = candidates[candidates.index(resolved) :]
        except ValueError:
            # Cached tile is no longer offered for this device; restart.
            _RESOLVED_BLOCK_CONFIG.pop(cache_key, None)
    for candidate in candidates:
        block_t, block_dh, block_de, num_stages, num_warps = candidate
        expert_tiles = (torch.diff(expert_offsets) + block_t - 1) // block_t
        cumulative_tiles = torch.cat(
            (torch.zeros(1, dtype=torch.int32, device=x.device), expert_tiles.cumsum(0, dtype=torch.int32))
        )
        # Empty/excess programs return after comparing against the tile count.
        grid = ((routed_tokens + block_t - 1) // block_t + num_flat_experts,)
        try:
            _mh_moe_kernel[grid](
                x,
                w_gate,
                w_up,
                w_down,
                output,
                gather_ids,
                probs,
                expert_offsets,
                cumulative_tiles,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                w_gate.stride(0),
                w_gate.stride(1),
                w_gate.stride(2),
                w_up.stride(0),
                w_up.stride(1),
                w_up.stride(2),
                w_down.stride(0),
                w_down.stride(1),
                w_down.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                d_head,
                d_expert,
                x.shape[1],
                num_flat_experts,
                log2_experts,
                block_t,
                block_dh,
                block_de,
                tl.float32,
                deterministic,
                num_stages=num_stages,
                num_warps=num_warps,
            )
        except triton.runtime.errors.OutOfResources as error:
            # Resource rejection happens before launch, so output is untouched.
            # Drop a rejected cache entry so later calls resume remaining tiles
            # instead of replaying the failing specialization.
            if _RESOLVED_BLOCK_CONFIG.get(cache_key) == candidate:
                _RESOLVED_BLOCK_CONFIG.pop(cache_key, None)
            if candidate == candidates[-1]:
                raise
            logger.warning(
                "MAGI-2 expert tile %s exceeds device resources (%s); trying the next candidate",
                candidate,
                error,
            )
            continue
        _RESOLVED_BLOCK_CONFIG[cache_key] = candidate
        break
    if deterministic:
        return _deterministic_scatter(output.view(routed_tokens, d_head), x, gather_ids, expert_offsets)
    return output
