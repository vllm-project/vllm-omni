# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend 910B video Q/K preprocessing for the Vidu S3 dense refiner."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton

from vllm_omni.platforms.npu.models.vidu_s3 import supports_refiner_video_qk

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases


@triton.jit
def _project_band(x, w, out, base, dest, inv, c, s, d, valid, start: tl.constexpr, half: tl.constexpr):
    a = tl.load(x + base + start + d[None, :], valid, 0).to(tl.float32)
    b = tl.load(x + base + start + half + d[None, :], valid, 0).to(tl.float32)
    wl = tl.load(w + start + d, d < half, 0).to(tl.float32)
    wr = tl.load(w + start + half + d, d < half, 0).to(tl.float32)
    left = a * inv[:, None] * wl[None, :]
    right = b * inv[:, None] * wr[None, :]
    tl.store(out + dest + start + d[None, :], left * c - right * s, valid)
    tl.store(out + dest + start + half + d[None, :], right * c + left * s, valid)


@triton.jit
def _joint_band(
    x,
    qw,
    kw,
    qo,
    ko,
    cos,
    sin,
    src,
    dest,
    token,
    live,
    iq,
    ik,
    cs: tl.constexpr,
    ss: tl.constexpr,
    component: tl.constexpr,
    start: tl.constexpr,
    half: tl.constexpr,
    pad: tl.constexpr,
):
    d = tl.arange(0, pad)
    valid = live & (d[None, :] < half)
    phase = start // 2 + d[None, :]
    c = tl.load(cos + token[:, None] * cs + phase, valid, 0).to(tl.float32)
    s = tl.load(sin + token[:, None] * ss + phase, valid, 0).to(tl.float32)
    _project_band(x, qw, qo, src, dest, iq, c, s, d, valid, start, half)
    _project_band(x, kw, ko, src + component, dest, ik, c, s, d, valid, start, half)


@triton.jit
def _refiner_video_qk(
    qkv,
    q_weight,
    k_weight,
    cos,
    sin,
    q_out,
    k_out,
    tokens: tl.constexpr,
    heads: tl.constexpr,
    token_stride: tl.constexpr,
    head_stride: tl.constexpr,
    qkv_stride: tl.constexpr,
    cos_stride: tl.constexpr,
    sin_stride: tl.constexpr,
    block: tl.constexpr,
    tiles: tl.constexpr,
    out_head_stride: tl.constexpr,
    out_token_stride: tl.constexpr,
):
    d = tl.arange(0, 128)
    for tile in range(tl.program_id(0), heads * tiles, tl.num_programs(0)):
        head = tile // tiles
        token = (tile % tiles) * block + tl.arange(0, block)
        live = token[:, None] < tokens
        src = token[:, None] * token_stride + head * head_stride
        dest = head * out_head_stride + token[:, None] * out_token_stride
        a = tl.load(qkv + src + d[None, :], live, 0).to(tl.float32)
        b = tl.load(qkv + src + qkv_stride + d[None, :], live, 0).to(tl.float32)
        iq = tl.rsqrt(tl.sum(a * a, 1) * (1.0 / 128.0) + 1e-6)
        ik = tl.rsqrt(tl.sum(b * b, 1) * (1.0 / 128.0) + 1e-6)
        _joint_band(
            qkv,
            q_weight,
            k_weight,
            q_out,
            k_out,
            cos,
            sin,
            src,
            dest,
            token,
            live,
            iq,
            ik,
            cos_stride,
            sin_stride,
            qkv_stride,
            0,
            16,
            16,
        )
        _joint_band(
            qkv,
            q_weight,
            k_weight,
            q_out,
            k_out,
            cos,
            sin,
            src,
            dest,
            token,
            live,
            iq,
            ik,
            cos_stride,
            sin_stride,
            qkv_stride,
            32,
            24,
            32,
        )
        _joint_band(
            qkv,
            q_weight,
            k_weight,
            q_out,
            k_out,
            cos,
            sin,
            src,
            dest,
            token,
            live,
            iq,
            ik,
            cos_stride,
            sin_stride,
            qkv_stride,
            80,
            24,
            32,
        )


def try_refiner_video_qk(
    qkv: Tensor, q_weight: Tensor, k_weight: Tensor, phases: "RotaryPhases"
) -> tuple[Tensor, Tensor] | None:
    """Read [tokens, heads, batch, 3, 128] and write two [1, heads, tokens, 128] tensors."""
    cosine, sine, widths = phases
    tokens, heads = qkv.shape[:2]
    if (
        qkv.shape[2:] != (1, 3, 128)
        or not tokens
        or not heads
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or widths != (32, 48, 48)
        or any(
            w is None
            or w.shape != (128,)
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.device != qkv.device
            for w in (q_weight, k_weight)
        )
        or any(
            t.shape != (tokens, 64) or t.dtype != torch.float32 or not t.is_contiguous() or t.device != qkv.device
            for t in (cosine, sine)
        )
        or not supports_refiner_video_qk(qkv.device)
    ):
        return None

    q, k = (qkv.new_empty((1, heads, tokens, 128)) for _ in range(2))
    block = 32
    tiles = triton.cdiv(tokens, block)
    _refiner_video_qk[(min(40, heads * tiles),)](
        qkv,
        q_weight,
        k_weight,
        cosine,
        sine,
        q,
        k,
        tokens,
        heads,
        qkv.stride(0),
        qkv.stride(1),
        qkv.stride(3),
        cosine.stride(0),
        sine.stride(0),
        block,
        tiles,
        q.stride(1),
        q.stride(2),
        enable_fp_fusion=False,
    )
    return q, k
