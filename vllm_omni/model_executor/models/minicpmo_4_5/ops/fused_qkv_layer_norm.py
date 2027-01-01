# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# ruff: noqa: N803

"""Fused packed-QKV split + per-head LayerNorm of q/k into the CFM KV cache."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from .fused_residual_layer_norm import _use_triton


def _use_npu_triton(
    qkv: torch.Tensor,
    kv: torch.Tensor,
    q_norm: torch.nn.LayerNorm,
    k_norm: torch.nn.LayerNorm,
    head_dim: int,
) -> bool:
    """Accept matching FP32 or FP16 storage for per-head FP32 LayerNorm math."""
    if not (HAS_TRITON and qkv.device.type == "npu" and kv.device == qkv.device) or torch.is_grad_enabled():
        return False
    if qkv.dtype not in (torch.float32, torch.float16) or kv.dtype != qkv.dtype:
        return False
    for norm in (q_norm, k_norm):
        if type(norm) is not torch.nn.LayerNorm or norm.normalized_shape != (head_dim,):
            return False
        if (norm.weight is None) != (norm.bias is None):
            return False
        for value in (norm.weight, norm.bias):
            if value is not None and (
                value.device != qkv.device or value.dtype != qkv.dtype or not value.is_contiguous()
            ):
                return False
    return True


@triton.jit
def _head_layer_norm(x, mask, dims, weight_ptr, bias_ptr, eps, HEAD_DIM: tl.constexpr, HAS_AFFINE: tl.constexpr):
    """LayerNorm over the last axis of ``(heads, dims)`` in fp32, with an optional per-dim affine."""
    x = x.to(tl.float32)
    mean = tl.sum(x, axis=1) / HEAD_DIM
    centered = tl.where(mask, x - mean[:, None], 0.0)
    variance = tl.sum(centered * centered, axis=1) / HEAD_DIM
    x = centered * tl.rsqrt(variance + eps)[:, None]
    if HAS_AFFINE:
        x = x * tl.load(weight_ptr + dims, mask=dims < HEAD_DIM, other=1.0).to(tl.float32)[None, :]
        x = x + tl.load(bias_ptr + dims, mask=dims < HEAD_DIM, other=0.0).to(tl.float32)[None, :]
    return x


@triton.jit
def _qkv_head_layer_norm_kernel(
    q_out_ptr,
    kv_ptr,
    qkv_ptr,
    projection_bias_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    rows_ptr,
    positions_ptr,
    q_active_rows_ptr,
    frames,
    stride_qkv_n,
    stride_qkv_t,
    stride_qn,
    stride_qh,
    stride_qt,
    stride_kv2,
    stride_kvn,
    stride_kvh,
    stride_kvt,
    q_eps,
    k_eps,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PROJECTION_BIAS: tl.constexpr,
    HAS_Q_AFFINE: tl.constexpr,
    HAS_K_AFFINE: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    SCATTER_Q_POOL: tl.constexpr,
):
    row = tl.program_id(0)
    n = row // frames
    t = row % frames
    heads = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, BLOCK_D)
    mask = (heads[:, None] < HEADS) & (dims[None, :] < HEAD_DIM)
    inner = HEADS * HEAD_DIM
    src = qkv_ptr + n * stride_qkv_n + t * stride_qkv_t + heads[:, None] * HEAD_DIM + dims[None, :]
    kv_row = n
    if HAS_ROWS:
        kv_row = tl.load(rows_ptr + n).to(tl.int64)

    q = tl.load(src, mask=mask, other=0.0)
    if HAS_PROJECTION_BIAS:
        bias = tl.load(projection_bias_ptr + heads[:, None] * HEAD_DIM + dims[None, :], mask=mask, other=0)
        q = (q.to(tl.float32) + bias.to(tl.float32)).to(q.dtype)
    q = _head_layer_norm(q, mask, dims, q_weight_ptr, q_bias_ptr, q_eps, HEAD_DIM, HAS_Q_AFFINE)
    if SCATTER_Q_POOL:
        is_active = tl.load(q_active_rows_ptr + n) != 0
        q_dst = q_out_ptr + kv_row * stride_qn + heads[:, None] * stride_qh + t * stride_qt + dims[None, :]
        tl.store(q_dst, q, mask=mask & is_active)
    else:
        tl.store(q_out_ptr + n * stride_qn + heads[:, None] * stride_qh + t * stride_qt + dims[None, :], q, mask=mask)

    k = tl.load(src + inner, mask=mask, other=0.0)
    if HAS_PROJECTION_BIAS:
        bias = tl.load(projection_bias_ptr + inner + heads[:, None] * HEAD_DIM + dims[None, :], mask=mask, other=0)
        k = (k.to(tl.float32) + bias.to(tl.float32)).to(k.dtype)
    k = _head_layer_norm(k, mask, dims, k_weight_ptr, k_bias_ptr, k_eps, HEAD_DIM, HAS_K_AFFINE)
    frame = t
    if HAS_POSITIONS:
        frame = tl.load(positions_ptr + row).to(tl.int64)
        mask = mask & (frame >= 0)
    dst = kv_ptr + kv_row * stride_kvn + heads[:, None] * stride_kvh + frame * stride_kvt + dims[None, :]
    tl.store(dst, k, mask=mask)

    v = tl.load(src + 2 * inner, mask=mask, other=0.0)
    if HAS_PROJECTION_BIAS:
        bias = tl.load(projection_bias_ptr + 2 * inner + heads[:, None] * HEAD_DIM + dims[None, :], mask=mask, other=0)
        v = (v.to(tl.float32) + bias.to(tl.float32)).to(v.dtype)
    tl.store(dst + stride_kv2, v, mask=mask)


def qkv_head_layer_norm(
    qkv: torch.Tensor,
    kv: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    q_norm: torch.nn.LayerNorm,
    k_norm: torch.nn.LayerNorm,
    projection_bias: torch.Tensor | None = None,
    rows: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    q_pool: torch.Tensor | None = None,
    q_active_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split packed ``qkv``, LayerNorm q/k per head, write q (or direct ``q_pool``) and ``kv``."""
    batch, frames, width = (int(dim) for dim in qkv.shape)
    inner = num_heads * head_dim
    if projection_bias is not None and (
        projection_bias.shape != (width,) or projection_bias.stride(0) != 1 or projection_bias.device != qkv.device
    ):
        raise ValueError("expected a contiguous packed QKV bias on the projection device")
    if width != 3 * inner or qkv.stride(2) != 1:
        raise ValueError(f"qkv_head_layer_norm: qkv must be (N, T, 3*{inner}) with contiguous channels")
    if (
        kv.dim() != 5
        or kv.shape[0] != 2
        or (rows is None and int(kv.shape[1]) != batch)
        or int(kv.shape[2]) != num_heads
        or (positions is None and int(kv.shape[3]) < frames)
        or int(kv.shape[4]) != head_dim
        or kv.stride(4) != 1
    ):
        raise ValueError(f"qkv_head_layer_norm: kv must be (2, N, H, >= T, D), got {tuple(kv.shape)}")
    if rows is not None and (
        tuple(rows.shape) != (batch,)
        or rows.dtype not in (torch.int32, torch.int64)
        or rows.device != qkv.device
        or not rows.is_contiguous()
    ):
        raise ValueError(f"qkv_head_layer_norm: rows must be contiguous int32/int64 ({batch},) on qkv.device")
    if positions is not None and (tuple(positions.shape) != (batch, frames) or not positions.is_contiguous()):
        raise ValueError(f"qkv_head_layer_norm: positions must be contiguous ({batch}, {frames})")
    if (q_pool is None) != (q_active_rows is None):
        raise ValueError("qkv_head_layer_norm: q_pool and q_active_rows must be supplied together")
    if q_pool is not None:
        assert q_active_rows is not None
        if rows is None:
            raise ValueError("qkv_head_layer_norm: q_pool direct scatter requires rows")
        # Each program writes Q and KV concurrently. An expanded pool or a view
        # into either buffer would race even with unique active row indices.
        pool_ptr = q_pool.untyped_storage().data_ptr()
        if (
            q_pool.ndim != 4
            or int(q_pool.shape[0]) != int(kv.shape[1])
            or int(q_pool.shape[1]) != num_heads
            or int(q_pool.shape[2]) != frames
            or int(q_pool.shape[3]) != head_dim
            or not q_pool.is_contiguous()
            or q_pool.device != qkv.device
            or q_pool.dtype != qkv.dtype
            or pool_ptr == qkv.untyped_storage().data_ptr()
            or pool_ptr == kv.untyped_storage().data_ptr()
        ):
            raise ValueError(
                f"qkv_head_layer_norm: q_pool must be contiguous (P, {num_heads}, {frames}, {head_dim}) "
                "matching qkv with separate storage from qkv and kv"
            )
        if (
            tuple(q_active_rows.shape) != (batch,)
            or q_active_rows.device != qkv.device
            or q_active_rows.dtype != torch.bool
            or not q_active_rows.is_contiguous()
        ):
            raise ValueError(f"qkv_head_layer_norm: q_active_rows must be contiguous bool ({batch},)")
        q_out = q_pool
    else:
        q_out = torch.empty((batch, num_heads, frames, head_dim), device=qkv.device, dtype=qkv.dtype)

    npu_triton = (
        rows is None and positions is None and q_pool is None and _use_npu_triton(qkv, kv, q_norm, k_norm, head_dim)
    )
    if not (_use_triton(qkv) or npu_triton):
        if projection_bias is not None:
            qkv = (qkv + projection_bias).to(qkv.dtype)
        heads = qkv.view(batch, frames, 3, num_heads, head_dim)
        q_normed = q_norm(heads[:, :, 0].transpose(1, 2))
        keys = k_norm(heads[:, :, 1].transpose(1, 2))
        values = heads[:, :, 2].transpose(1, 2)
        if rows is None and positions is None:
            q_out.copy_(q_normed)
            kv[0, :, :, :frames].copy_(keys)
            kv[1, :, :, :frames].copy_(values)
            return q_out
        if q_pool is None:
            q_out.copy_(q_normed)
        pool_rows = rows.tolist() if rows is not None else range(batch)
        active_flags = q_active_rows.tolist() if q_active_rows is not None else None
        # ``positions`` rows come from ``flatnonzero`` of the free-frame mask, so
        # frame targets never repeat; a duplicate would make the winning write
        # undefined here (last wins) and racy in the parallel Triton kernel.
        for n, pool_row in enumerate(pool_rows):
            if q_pool is not None and active_flags is not None and active_flags[n]:
                q_pool[pool_row].copy_(q_normed[n])
            frame_index = positions[n] if positions is not None else torch.arange(frames, device=kv.device)
            written = frame_index >= 0
            destination = frame_index[written].to(kv.device)
            kv[0, pool_row, :, destination] = keys[n][:, written]
            kv[1, pool_row, :, destination] = values[n][:, written]
        return q_out
    if batch * frames == 0:
        return q_out
    q_weight, q_bias, q_eps = q_norm.weight, q_norm.bias, float(q_norm.eps)
    k_weight, k_bias, k_eps = k_norm.weight, k_norm.bias, float(k_norm.eps)
    if (q_weight is None) != (q_bias is None) or (k_weight is None) != (k_bias is None):
        raise ValueError("qkv_head_layer_norm: LayerNorm affine needs both weight and bias")
    # Keep CUDA's launch policy unchanged. Do not introduce implicit
    # multiply/add contraction in the NPU normalization epilogue.
    launch_kwargs = {"enable_fp_fusion": False} if npu_triton else {}
    _qkv_head_layer_norm_kernel[(batch * frames,)](
        q_out,
        kv,
        qkv,
        projection_bias if projection_bias is not None else qkv,
        q_weight if q_weight is not None else qkv,
        q_bias if q_bias is not None else qkv,
        k_weight if k_weight is not None else qkv,
        k_bias if k_bias is not None else qkv,
        rows if rows is not None else qkv,
        positions if positions is not None else qkv,
        q_active_rows if q_active_rows is not None else qkv,
        frames,
        qkv.stride(0),
        qkv.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        kv.stride(0),
        kv.stride(1),
        kv.stride(2),
        kv.stride(3),
        q_eps,
        k_eps,
        HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_H=triton.next_power_of_2(num_heads),
        BLOCK_D=triton.next_power_of_2(head_dim),
        HAS_PROJECTION_BIAS=projection_bias is not None,
        HAS_Q_AFFINE=q_weight is not None,
        HAS_K_AFFINE=k_weight is not None,
        HAS_ROWS=rows is not None,
        HAS_POSITIONS=positions is not None,
        SCATTER_Q_POOL=q_pool is not None,
        num_warps=4,
        **launch_kwargs,
    )
    return q_out
