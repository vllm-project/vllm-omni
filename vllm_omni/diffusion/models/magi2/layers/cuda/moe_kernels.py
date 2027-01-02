# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# ruff: noqa: N803

"""Routed-expert grouped GEMMs for the released MAGI-2 weight layout.

The released checkpoint stores each expert's gate rows before its up rows
(``W_gate_up [experts, 2 * F, D]``) and the down projection as ``W_down
[experts, D, F]``. The MAGI-2 Preview kernels in ``fused_moe_kernels`` read
gate / up as interleaved row pairs, which would need a second copy of the
largest weights of the model; these kernels read the released layout in place.

Both kernels support BF16 weights and online per-output-row weight-only FP8
(``float8_e4m3fn`` weights with FP32 output-row scales and BF16 activations on
SM89+ CUDA devices). FP8 weight tiles are dequantized to BF16 in registers
before ``tl.dot`` and the FP32 accumulators are multiplied by the per-row FP32
scales before SwiGLU7 / routing.

Adapted from SGLang's Apache-2.0 grouped GEMM at
``d533d3bf464d280f180e18d4d396e613a5998502`` (see ``fused_moe_kernels``).

Numerics, compared with the per-expert reference loop of the model: the gate
and up GEMMs keep their FP32 accumulators through scale multiplication and
SwiGLU7 instead of rounding them to BF16 first, and each route is weighted and
summed over a token's routes in FP32 before the one BF16 rounding of the
output. The result is not bit-identical to the reference loop; it is closer to
the exact value.
"""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from .mh_moe import _align_bf16_routes

try:  # Triton's precise exp; ``tl.sigmoid`` lowers to the 29-ULP ex2 approximation.
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-CUDA Triton builds
    _tl_libdevice = None

logger = init_logger(__name__)

_HAS_PRECISE_EXP = _tl_libdevice is not None and hasattr(_tl_libdevice, "exp")

_BLOCK_M = 128
_GROUP_M = 16
# (gate/up BLOCK_N, gate/up BLOCK_K, down BLOCK_N, down BLOCK_K, num_warps, num_stages), in preference order.
# Later entries need less shared memory.
_TILE_CANDIDATES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (64, 64, 128, 64, 4, 3),
    (64, 32, 128, 32, 4, 3),
    (64, 32, 64, 32, 4, 2),
)
_RESOLVED_TILES: dict[tuple[torch.device, torch.dtype, int, int], tuple[int, int, int, int, int, int]] = {}

# The gate/up output ``[routes, F]`` is the largest temporary. Tokens are
# processed in chunks that keep it under this size.
_MAX_INTERMEDIATE_BYTES = 4 << 30


def _device_supports_fp8_e4m3(device: torch.device) -> bool:
    """Triton only lowers ``float8_e4m3fn`` (``fp8e4nv``) on NVIDIA SM89+."""
    if not current_omni_platform.is_cuda():
        return False
    device_id = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_id)
    if capability is None:
        return False
    return (capability.major, capability.minor) >= (8, 9)


@triton.jit
def _grouped_pid(pid, EM, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    # Group program ids so neighbouring programs share an expert's weights in L2.
    num_pid_m = tl.cdiv(EM, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _routed_gate_up_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    sorted_route_ids_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    F,
    K,
    EM,
    num_routes,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bs_e,
    stride_bs_n,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    top_k: tl.constexpr,
    precise_exp: tl.constexpr,
    PAIRED: tl.constexpr,
):
    """``C[route] = bf16(swiglu7(A[route // top_k] @ gate^T, A[route // top_k] @ up^T))``.

    ``B`` is ``[experts, 2 * F, K]``: the gate rows, then the up rows. When
    ``b_scale_ptr`` is provided, ``B`` holds ``float8_e4m3fn`` values and
    ``b_scale_ptr`` holds FP32 per-output-row scales ``[experts, 2 * F]``. Both
    GEMMs accumulate in FP32 and stay FP32 through scale multiplication and
    SwiGLU7.
    """

    pid_m, pid_n = _grouped_pid(tl.program_id(axis=0), EM, F, BLOCK_M, BLOCK_N, GROUP_M)
    if pid_m * BLOCK_M >= tl.load(num_padded_ptr):
        return
    offs_route = tl.load(sorted_route_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)).to(tl.int64)
    route_mask = offs_route < num_routes
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    f_i64 = tl.cast(F, tl.int64)
    s_am = tl.cast(stride_am, tl.int64)
    s_ak = tl.cast(stride_ak, tl.int64)
    s_be = tl.cast(stride_be, tl.int64)
    s_bn = tl.cast(stride_bn, tl.int64)
    s_bk = tl.cast(stride_bk, tl.int64)
    s_cm = tl.cast(stride_cm, tl.int64)
    s_cn = tl.cast(stride_cn, tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    a_ptrs = a_ptr + (offs_route[:, None] // top_k) * s_am + offs_k[None, :] * s_ak
    a_step = tl.cast(BLOCK_K, tl.int64) * s_ak
    b_step = tl.cast(BLOCK_K, tl.int64) * s_bk
    if PAIRED:
        col = tl.arange(0, 2 * BLOCK_N).to(tl.int64)
        paired_rows = pid_n * BLOCK_N + col // 2 + (col % 2) * f_i64
        b_ptrs = b_ptr + expert * s_be + paired_rows[None, :] * s_bn + offs_k[:, None] * s_bk
        acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for _ in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=route_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.load(b_ptrs), acc)
            a_ptrs += a_step
            b_ptrs += b_step
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N, 2)))
    else:
        gate_ptrs = b_ptr + expert * s_be + offs_n[None, :] * s_bn + offs_k[:, None] * s_bk
        up_ptrs = gate_ptrs + f_i64 * s_bn
        gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K, BLOCK_K):
            a = tl.load(a_ptrs, mask=route_mask[:, None], other=0.0)
            gate_w = tl.load(gate_ptrs).to(a.dtype)
            up_w = tl.load(up_ptrs).to(a.dtype)
            gate += tl.dot(a, gate_w)
            up += tl.dot(a, up_w)
            a_ptrs += a_step
            gate_ptrs += b_step
            up_ptrs += b_step

    if b_scale_ptr is not None:
        s_bs_e = tl.cast(stride_bs_e, tl.int64)
        s_bs_n = tl.cast(stride_bs_n, tl.int64)
        gate_scale = tl.load(b_scale_ptr + expert * s_bs_e + offs_n * s_bs_n)
        up_scale = tl.load(b_scale_ptr + expert * s_bs_e + (f_i64 + offs_n) * s_bs_n)
        gate = gate * gate_scale[None, :]
        up = up * up_scale[None, :]

    gate = tl.minimum(gate, 7.0)
    up = tl.maximum(tl.minimum(up, 7.0), -7.0)
    if precise_exp:
        sigmoid = 1.0 / (1.0 + _tl_libdevice.exp(-1.702 * gate))
    else:
        sigmoid = tl.sigmoid(1.702 * gate)
    hidden = (gate * sigmoid * (up + 1.0)).to(tl.bfloat16)
    c_ptrs = c_ptr + offs_route[:, None] * s_cm + offs_n[None, :] * s_cn
    tl.store(c_ptrs, hidden, mask=route_mask[:, None])


@triton.jit
def _routed_down_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    route_weights_ptr,
    sorted_route_ids_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    N,
    K,
    EM,
    num_routes,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bs_e,
    stride_bs_n,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """``C[route] = (A[route] @ down^T) * weight[route]`` in FP32. ``B`` is ``[experts, N, K]``."""

    pid_m, pid_n = _grouped_pid(tl.program_id(axis=0), EM, N, BLOCK_M, BLOCK_N, GROUP_M)
    if pid_m * BLOCK_M >= tl.load(num_padded_ptr):
        return
    offs_route = tl.load(sorted_route_ids_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)).to(tl.int64)
    route_mask = offs_route < num_routes
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    s_am = tl.cast(stride_am, tl.int64)
    s_ak = tl.cast(stride_ak, tl.int64)
    s_be = tl.cast(stride_be, tl.int64)
    s_bn = tl.cast(stride_bn, tl.int64)
    s_bk = tl.cast(stride_bk, tl.int64)
    s_cm = tl.cast(stride_cm, tl.int64)
    s_cn = tl.cast(stride_cn, tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    a_ptrs = a_ptr + offs_route[:, None] * s_am + offs_k[None, :] * s_ak
    b_ptrs = b_ptr + expert * s_be + offs_n[None, :] * s_bn + offs_k[:, None] * s_bk
    a_step = tl.cast(BLOCK_K, tl.int64) * s_ak
    b_step = tl.cast(BLOCK_K, tl.int64) * s_bk
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=route_mask[:, None], other=0.0)
        weight = tl.load(b_ptrs).to(a.dtype)
        a_ptrs += a_step
        b_ptrs += b_step
        accumulator += tl.dot(a, weight)
    if b_scale_ptr is not None:
        s_bs_e = tl.cast(stride_bs_e, tl.int64)
        s_bs_n = tl.cast(stride_bs_n, tl.int64)
        down_scale = tl.load(b_scale_ptr + expert * s_bs_e + offs_n * s_bs_n)
        accumulator = accumulator * down_scale[None, :]
    accumulator *= tl.load(route_weights_ptr + offs_route, mask=route_mask, other=0.0)[:, None]
    c_ptrs = c_ptr + offs_route[:, None] * s_cm + offs_n[None, :] * s_cn
    tl.store(c_ptrs, accumulator, mask=route_mask[:, None])


def routed_experts_supported(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    w_gate_up_scale: torch.Tensor | None = None,
    w_down_scale: torch.Tensor | None = None,
) -> bool:
    """Whether :func:`routed_experts` can run these BF16 or weight-only FP8 tensors."""

    if not HAS_TRITON or x.device.type != "cuda":
        return False
    if x.dtype != torch.bfloat16:
        return False
    if x.ndim != 3 or w_gate_up.ndim != 3 or w_down.ndim != 3:
        return False
    if x.device != w_gate_up.device or x.device != w_down.device or w_down.shape[0] != w_gate_up.shape[0]:
        return False
    if w_gate_up.dtype == torch.bfloat16 and w_down.dtype == torch.bfloat16:
        if w_gate_up_scale is not None or w_down_scale is not None:
            return False
    elif w_gate_up.dtype == torch.float8_e4m3fn and w_down.dtype == torch.float8_e4m3fn:
        if not _device_supports_fp8_e4m3(x.device):
            return False
        if w_gate_up_scale is None or w_down_scale is None:
            return False
        if w_gate_up_scale.device != x.device or w_down_scale.device != x.device:
            return False
        if w_gate_up_scale.dtype != torch.float32 or w_down_scale.dtype != torch.float32:
            return False
        if w_gate_up_scale.shape != w_gate_up.shape[:-1] or w_down_scale.shape != w_down.shape[:-1]:
            return False
    else:
        return False
    num_heads, d_head = x.shape[1], x.shape[2]
    num_experts, d_expert = w_gate_up.shape[0], w_down.shape[-1]
    if num_heads <= 0 or num_experts <= 0 or d_head <= 0 or d_expert <= 0:
        return False
    if num_experts % num_heads != 0:
        return False
    if w_gate_up.shape[1:] != (2 * d_expert, d_head) or w_down.shape[1] != d_head:
        return False
    # The kernels load whole weight tiles without bounds masks.
    return d_head % 128 == 0 and d_expert % 128 == 0


def _launch(
    hidden: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    w_gate_up_scale: torch.Tensor | None,
    w_down_scale: torch.Tensor | None,
    intermediate: torch.Tensor,
    routed: torch.Tensor,
    route_weights: torch.Tensor,
    routes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    top_k: int,
    tiles: tuple[int, int, int, int, int, int],
) -> None:
    sorted_ids, expert_ids, num_padded = routes
    block_n, block_k, down_block_n, down_block_k, num_warps, num_stages = tiles
    d_head, d_expert = hidden.shape[1], intermediate.shape[1]
    num_routes, capacity = routed.shape[0], sorted_ids.numel()
    paired = (
        w_gate_up.dtype == torch.bfloat16
        and tiles == _TILE_CANDIDATES[0]
        and (d_head, d_expert, top_k) == (512, 2048, 8)
        and current_omni_platform.is_cuda()
        and current_omni_platform.get_device_capability(hidden.device.index) == (12, 0)
    )
    gu_s0, gu_s1 = (w_gate_up_scale.stride(0), w_gate_up_scale.stride(1)) if w_gate_up_scale is not None else (0, 0)
    dn_s0, dn_s1 = (w_down_scale.stride(0), w_down_scale.stride(1)) if w_down_scale is not None else (0, 0)
    _routed_gate_up_kernel[(triton.cdiv(capacity, _BLOCK_M) * triton.cdiv(d_expert, block_n),)](
        hidden,
        w_gate_up,
        w_gate_up_scale,
        intermediate,
        sorted_ids,
        expert_ids,
        num_padded,
        d_expert,
        d_head,
        capacity,
        num_routes,
        hidden.stride(0),
        hidden.stride(1),
        w_gate_up.stride(0),
        w_gate_up.stride(1),
        w_gate_up.stride(2),
        gu_s0,
        gu_s1,
        intermediate.stride(0),
        intermediate.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8 if paired else _GROUP_M,
        top_k=top_k,
        precise_exp=_HAS_PRECISE_EXP,
        PAIRED=paired,
        num_warps=num_warps,
        num_stages=2 if paired else num_stages,
    )
    _routed_down_kernel[(triton.cdiv(capacity, _BLOCK_M) * triton.cdiv(d_head, down_block_n),)](
        intermediate,
        w_down,
        w_down_scale,
        routed,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        d_head,
        d_expert,
        capacity,
        num_routes,
        intermediate.stride(0),
        intermediate.stride(1),
        w_down.stride(0),
        w_down.stride(1),
        w_down.stride(2),
        dn_s0,
        dn_s1,
        routed.stride(0),
        routed.stride(1),
        BLOCK_M=_BLOCK_M,
        BLOCK_N=down_block_n,
        BLOCK_K=down_block_k,
        GROUP_M=_GROUP_M,
        num_warps=num_warps,
        num_stages=num_stages,
    )


_SUPPORTED_INDEX_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def routed_experts(
    x: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    w_gate_up_scale: torch.Tensor | None = None,
    w_down_scale: torch.Tensor | None = None,
    max_intermediate_bytes: int | None = None,
) -> torch.Tensor:
    """Weighted sum of every token's routed experts (BF16 or per-row weight-only FP8).

    ``x`` is ``[tokens, heads, D]`` BF16, ``probabilities`` / ``indices`` are
    ``[heads, tokens, top_k]`` with head-local expert ids in ``[0, experts)``,
    ``w_gate_up`` is ``[heads * experts, 2 * F, D]`` and ``w_down`` is
    ``[heads * experts, D, F]``. When weights are ``float8_e4m3fn``,
    ``w_gate_up_scale`` ``[heads * experts, 2 * F]`` and ``w_down_scale``
    ``[heads * experts, D]`` supply per-output-row FP32 scales. Returns
    ``[tokens, heads, D]`` BF16.
    """

    if not routed_experts_supported(x, w_gate_up, w_down, w_gate_up_scale, w_down_scale):
        raise ValueError("unsupported MAGI-2 routed-expert tensors")
    num_tokens, num_heads, d_head = x.shape
    if probabilities.ndim != 3 or indices.ndim != 3:
        raise ValueError("probabilities and indices must be 3D [heads, tokens, top_k] tensors")
    if probabilities.device != x.device or indices.device != x.device:
        raise ValueError("probabilities and indices must reside on the same device as x")
    if not probabilities.is_floating_point():
        raise ValueError(f"probabilities must be floating point, got {probabilities.dtype}")
    if indices.dtype not in _SUPPORTED_INDEX_DTYPES:
        raise ValueError(f"indices must be an integer tensor, got {indices.dtype}")
    top_k = probabilities.shape[-1]
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    num_experts = w_gate_up.shape[0]
    experts_per_head = num_experts // num_heads
    if top_k > experts_per_head:
        raise ValueError(f"top_k ({top_k}) cannot exceed experts per head ({experts_per_head})")
    expected_route_shape = (num_heads, num_tokens, top_k)
    if probabilities.shape != expected_route_shape or indices.shape != expected_route_shape:
        raise ValueError(
            f"expected probabilities/indices shape {expected_route_shape}, "
            f"got {tuple(probabilities.shape)} and {tuple(indices.shape)}"
        )
    d_expert = w_down.shape[-1]
    output = torch.empty_like(x)
    if num_tokens == 0:
        return output
    head_offsets = torch.arange(0, num_experts, num_experts // num_heads, device=x.device, dtype=torch.int32)
    bytes_per_token = num_heads * top_k * d_expert * x.element_size()
    limit = _MAX_INTERMEDIATE_BYTES if max_intermediate_bytes is None else max_intermediate_bytes
    chunk = max(1, min(num_tokens, limit // bytes_per_token))

    cache_key = (x.device, w_gate_up.dtype, d_head, d_expert)
    candidates = _TILE_CANDIDATES
    resolved = _RESOLVED_TILES.get(cache_key)
    if resolved is not None:
        candidates = candidates[candidates.index(resolved) :]

    for start in range(0, num_tokens, chunk):
        rows = min(chunk, num_tokens - start)
        # Routes are token-major (token * heads + head), so both GEMMs address
        # ``x`` and the output in their [tokens, heads] layout.
        token_major = indices[:, start : start + rows].transpose(0, 1)
        route_ids = token_major.to(torch.int32, memory_format=torch.contiguous_format) + head_offsets.view(1, -1, 1)
        route_weights = probabilities[:, start : start + rows].transpose(0, 1).reshape(-1).contiguous().float()
        keys = route_ids.view(rows * num_heads, top_k)
        routes = _align_bf16_routes(keys, num_experts, _BLOCK_M)
        num_routes = rows * num_heads * top_k
        hidden = x[start : start + rows].reshape(rows * num_heads, d_head)
        intermediate = torch.empty((num_routes, d_expert), device=x.device, dtype=x.dtype)
        routed = torch.empty((num_routes, d_head), device=x.device, dtype=torch.float32)
        while True:
            tiles = candidates[0]
            try:
                _launch(
                    hidden,
                    w_gate_up,
                    w_down,
                    w_gate_up_scale,
                    w_down_scale,
                    intermediate,
                    routed,
                    route_weights,
                    routes,
                    top_k,
                    tiles,
                )
            except triton.runtime.errors.OutOfResources as error:
                # Rejected before launch, so no output was written.
                if len(candidates) == 1:
                    raise
                logger.warning(
                    "MAGI-2 routed-expert tile %s exceeds device resources (%s); trying the next", tiles, error
                )
                candidates = candidates[1:]
                continue
            _RESOLVED_TILES[cache_key] = tiles
            break
        del intermediate
        output[start : start + rows].copy_(routed.view(rows, num_heads, top_k, d_head).sum(dim=2))
        del routed
    return output


routed_experts_bf16 = routed_experts

__all__ = ["routed_experts", "routed_experts_bf16", "routed_experts_supported"]
