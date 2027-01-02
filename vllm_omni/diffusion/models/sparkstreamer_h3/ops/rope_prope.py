# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# ruff: noqa: N803
"""Model-owned Triton kernels for SparkStreamer-H3 RoPE+PRoPE and RoLA gate fusion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from ..config import SparkStreamerConfig

_BS: int = 8
_WARPS: int = 4
_FAST_BS = 8
_FAST_WARPS = 4


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    global _BS, _WARPS
    _BS = cfg.fused_bs
    _WARPS = cfg.fused_warps


@triton.jit(do_not_specialize=["N"])
def _transform2(
    X,
    C,
    S,
    M,
    Y,
    N,
    XB,
    XH,
    XS,
    YB,
    YH,
    YS,
    CB,
    CI,
    CJ,
    H: tl.constexpr,
    R: tl.constexpr,
    SILU: tl.constexpr,
    ROPE: tl.constexpr,
    BS: tl.constexpr,
):
    bh = tl.program_id(0)
    row = tl.program_id(1) * BS + tl.arange(0, BS)
    b = bh // H
    h = bh % H
    c = tl.arange(0, 128)
    valid = row < N
    base = b * XB + h * XH + row[:, None] * XS
    x = tl.load(X + base + c[None, :], valid[:, None], 0).to(tl.float32)
    if SILU:
        x = (x * tl.sigmoid(x)).to(Y.dtype.element_ty).to(tl.float32)
    if ROPE:
        partner = tl.where(c < R // 2, c + R // 2, c - R // 2)
        z = tl.load(X + base + partner[None, :], valid[:, None] & (c[None, :] < R), 0).to(tl.float32)
        if SILU:
            z = (z * tl.sigmoid(z)).to(Y.dtype.element_ty).to(tl.float32)
        co = (
            tl.load(C + row[:, None] * R + c[None, :], valid[:, None] & (c[None, :] < R), 0)
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
        si = (
            tl.load(S + row[:, None] * R + c[None, :], valid[:, None] & (c[None, :] < R), 0)
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
        z = tl.where(c[None, :] < R // 2, -z, z)
        a = (x * co).to(Y.dtype.element_ty).to(tl.float32)
        d = (z * si).to(Y.dtype.element_ty).to(tl.float32)
        x = tl.where(c[None, :] < R, (a + d).to(Y.dtype.element_ty).to(tl.float32), x)
    group = 96 + ((c - 96) // 4) * 4
    acc = tl.full((BS, 128), 0, tl.float32)
    for j in tl.static_range(4):
        z = tl.load(X + base + group[None, :] + j, valid[:, None] & (c[None, :] >= 96), 0).to(tl.float32)
        if SILU:
            z = (z * tl.sigmoid(z)).to(Y.dtype.element_ty).to(tl.float32)
        m = tl.load(
            M + b * CB + row[:, None] * 16 + (c[None, :] % 4) * CI + j * CJ, valid[:, None] & (c[None, :] >= 96), 0
        ).to(tl.float32)
        acc = acc + z * m
    x = tl.where(c[None, :] >= 96, acc, x)
    tl.store(Y + b * YB + h * YH + row[:, None] * YS + c[None, :], x, valid[:, None])


def fused_rope_prope(x, cos, sin, cam, *, rot=96, silu=False, out=None, rope=True):
    if x.shape[-1] != 128 or cam is None:
        raise ValueError("H3 fused transform requires width128 and camera matrix")
    if x.requires_grad and torch.is_grad_enabled():
        raise RuntimeError("H3 fused transform is inference-only")
    b, h, n, d = x.shape
    if out is None:
        out = torch.empty((b, h, n, d), device=x.device, dtype=x.dtype)
    if n == 0:
        return out
    if cam.stride(1) != 16:
        raise ValueError("camera row stride must be 16")
    _transform2[(b * h, triton.cdiv(n, _BS))](
        x,
        cos,
        sin,
        cam,
        out,
        n,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        cam.stride(0),
        cam.stride(2),
        cam.stride(3),
        H=h,
        R=rot,
        SILU=silu,
        ROPE=rope,
        BS=_BS,
        num_warps=_WARPS,
        enable_fp_fusion=False,
    )
    return out


def can_fuse(query, rotary, matrix) -> bool:
    if torch.is_grad_enabled() or not query.is_cuda or query.dtype != torch.bfloat16:
        return False
    if query.ndim != 4 or query.shape[-1] != 128 or query.stride(-1) != 1:
        return False
    if rotary is None or len(rotary) != 2:
        return False
    cos, sin = rotary
    if cos.shape != sin.shape or any(x.device != query.device or not x.is_contiguous() for x in rotary):
        return False
    if cos.shape[-1] != 96 or cos.shape[0] != query.shape[2]:
        return False
    if matrix is None or matrix.device != query.device or matrix.stride(1) != 16:
        return False
    return True


@triton.jit(do_not_specialize=["N"])
def _gate_fusion(
    S,
    L,
    G,
    B,
    OUT,
    N,
    HO,
    SB,
    SH,
    SS,
    LB,
    LH,
    LS,
    H: tl.constexpr,
):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    d = tl.arange(0, 128)
    s = tl.load(S + (bh // H) * SB + (bh % H) * SH + row * SS + d).to(tl.float32)
    lr = tl.load(L + (bh // H) * LB + (bh % H) * LH + row * LS + d).to(tl.float32)
    g = tl.load(G + bh * N + row).to(tl.float32)
    bias = tl.load(B + HO + bh % H).to(tl.float32)
    g = (g + bias).to(OUT.dtype.element_ty).to(tl.float32)
    g = tl.sigmoid(g).to(OUT.dtype.element_ty).to(tl.float32)
    sq = (s * s).to(OUT.dtype.element_ty).to(tl.float32)
    mean = (tl.sum(sq, 0) / 128).to(OUT.dtype.element_ty).to(tl.float32)
    scale = tl.sqrt((mean + 1e-5).to(OUT.dtype.element_ty).to(tl.float32)).to(OUT.dtype.element_ty).to(tl.float32)
    z = ((s / scale) + g * lr) * scale
    tl.store(OUT + (bh * N + row) * 128 + d, z)


def fused_gate(sparse, lowrank, logits, bias, head_offset):
    b, h, n, d = sparse.shape
    if d != 128:
        raise ValueError(f"fused_gate expects head_dim=128, got {d}")
    if sparse.stride(-1) != 1:
        sparse = sparse.contiguous()
    if lowrank.stride(-1) != 1:
        lowrank = lowrank.contiguous()
    logits = logits.contiguous()
    bias = bias.contiguous()
    out = torch.empty((b, h, n, d), device=sparse.device, dtype=sparse.dtype)
    _gate_fusion[(n, b * h)](
        sparse,
        lowrank,
        logits,
        bias,
        out,
        n,
        head_offset,
        *sparse.stride()[:3],
        *lowrank.stride()[:3],
        H=h,
        enable_fp_fusion=False,
    )
    return out


def transform_into(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cam: torch.Tensor,
    out: torch.Tensor,
    *,
    rope: bool = True,
    silu: bool = False,
) -> torch.Tensor:
    b, h, n, d = x.shape
    if n == 0:
        return out
    if d != 128 or tuple(out.shape) != (b, h, n, d) or x.stride(3) != 1 or out.stride(3) != 1:
        raise ValueError("transform_into expects matching [B,H,N,128] views with unit channel stride")
    if cam.stride(1) != 16 or (rope and (cos.stride(0) != 96 or cos.stride(1) != 1 or sin.stride() != cos.stride())):
        raise ValueError("transform_into expects [N,96] row-major tables and a stride-16 camera matrix")
    _transform2[(b * h, triton.cdiv(n, _FAST_BS))](
        x,
        cos,
        sin,
        cam,
        out,
        n,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        cam.stride(0),
        cam.stride(2),
        cam.stride(3),
        H=h,
        R=96,
        SILU=silu,
        ROPE=rope,
        BS=_FAST_BS,
        num_warps=_FAST_WARPS,
        enable_fp_fusion=False,
    )
    return out
