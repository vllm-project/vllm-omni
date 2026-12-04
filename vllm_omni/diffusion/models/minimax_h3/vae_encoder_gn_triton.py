# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused GroupNorm -> SiLU for the MiniMax H3 video VAE encoder (Triton).

``fused_group_norm_silu(x, norm, out, per_frame)`` writes
``silu(group_norm(x))`` into ``out`` (any strided (B, C, D, H, W) view, e.g.
the interior of a padded conv input buffer), reading ``x`` twice and writing
once. The checkpoint path does permute -> GroupNorm -> permute -> SiLU -> pad,
which is ~6 full passes.

``per_frame=True`` is ``TemporalIsolatedSpatialParallelGroupNorm`` (statistics
per frame and group), ``False`` the plain GroupNorm over (C/G, D, H, W).

Both kernels tile [CC channels x BLOCK_HW pixels] of one frame. The tile shape
follows the layout: few channels by many pixels for channels-first, many
channels by few pixels for channels-last, so each tile row is contiguous. The
stats kernel stores per-channel partial sum / sum of squares (fp32). Torch
reduces them to group (and frame) statistics, which is a tiny tensor. The
apply kernel then does normalise + affine + SiLU and stores in ``out``'s dtype.

Numerics: fp32 accumulation like the reference, but a different summation
order and E[x^2] - E[x]^2 variance, so results are close to the reference
but not bitwise identical.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from vllm.triton_utils import HAS_TRITON, tl, triton

_HAVE_TRITON = HAS_TRITON

_TARGET_PROGRAMS = 2048
CHUNK_BYTES = 384 << 20


def available() -> bool:
    return _HAVE_TRITON


def supports(x: torch.Tensor, norm: nn.GroupNorm) -> bool:
    """Whether ``fused_group_norm_silu`` takes this input: Triton present, 5D, power-of-two channels per group."""
    if not _HAVE_TRITON or x.dim() != 5 or x.shape[1] % norm.num_groups:
        return False
    cpg = x.shape[1] // norm.num_groups
    return cpg & (cpg - 1) == 0


if _HAVE_TRITON:

    @triton.jit
    def _gn_partial_kernel(
        x_ptr,
        part_ptr,
        n_ch,
        width,
        n_hw,
        chunk,
        n_split,
        s_c,
        s_d,
        s_h,
        s_w,
        cc: tl.constexpr,
        block_hw: tl.constexpr,
    ):
        d = tl.program_id(0)
        cb = tl.program_id(1)
        sp = tl.program_id(2)
        c = cb * cc + tl.arange(0, cc)
        cmask = c < n_ch
        base = x_ptr + d.to(tl.int64) * s_d
        c_off = c.to(tl.int64) * s_c
        hw_start = sp * chunk
        hw_end = tl.minimum(hw_start + chunk, n_hw)
        acc = tl.zeros([cc, block_hw], dtype=tl.float32)
        acc2 = tl.zeros([cc, block_hw], dtype=tl.float32)
        for start in range(hw_start, hw_end, block_hw):
            hw = start + tl.arange(0, block_hw)
            hmask = hw < hw_end
            h = hw // width
            w = hw - h * width
            off = c_off[:, None] + (h.to(tl.int64) * s_h + w.to(tl.int64) * s_w)[None, :]
            v = tl.load(base + off, mask=cmask[:, None] & hmask[None, :], other=0.0).to(tl.float32)
            acc += v
            acc2 += v * v
        s1 = tl.sum(acc, axis=1)
        s2 = tl.sum(acc2, axis=1)
        p = part_ptr + ((d.to(tl.int64) * n_ch + c) * n_split + sp) * 2
        tl.store(p, s1, mask=cmask)
        tl.store(p + 1, s2, mask=cmask)

    @triton.jit
    def _gn_apply_silu_kernel(
        x_ptr,
        out_ptr,
        scale_ptr,
        shift_ptr,
        n_ch,
        height,
        width,
        out_width,
        n_hw_out,
        top,
        left,
        chunk,
        s_c,
        s_d,
        s_h,
        s_w,
        o_c,
        o_d,
        o_h,
        o_w,
        cc: tl.constexpr,
        block_hw: tl.constexpr,
        reflect: tl.constexpr,
    ):
        """Writes every pixel of the (optionally spatially padded) output frame: border pixels read their
        reflected source pixel (``reflect``) or are zero, which is F.pad of the SiLU output."""
        d = tl.program_id(0)
        cb = tl.program_id(1)
        sp = tl.program_id(2)
        c = cb * cc + tl.arange(0, cc)
        cmask = c < n_ch
        scale = tl.load(scale_ptr + d * n_ch + c, mask=cmask, other=0.0)
        shift = tl.load(shift_ptr + d * n_ch + c, mask=cmask, other=0.0)
        xb = x_ptr + d.to(tl.int64) * s_d
        ob = out_ptr + d.to(tl.int64) * o_d
        xc = c.to(tl.int64) * s_c
        oc = c.to(tl.int64) * o_c
        hw_start = sp * chunk
        hw_end = tl.minimum(hw_start + chunk, n_hw_out)
        for start in range(hw_start, hw_end, block_hw):
            hw = start + tl.arange(0, block_hw)
            hmask = hw < hw_end
            ho = hw // out_width
            wo = hw - ho * out_width
            hs = ho - top
            ws = wo - left
            if reflect:
                hs = tl.abs(hs)
                hs = tl.where(hs >= height, 2 * (height - 1) - hs, hs)
                ws = tl.abs(ws)
                ws = tl.where(ws >= width, 2 * (width - 1) - ws, ws)
                valid = hmask
            else:
                valid = hmask & (hs >= 0) & (hs < height) & (ws >= 0) & (ws < width)
            m = cmask[:, None] & valid[None, :]
            src = xc[:, None] + (hs.to(tl.int64) * s_h + ws.to(tl.int64) * s_w)[None, :]
            v = tl.load(xb + src, mask=m, other=0.0).to(tl.float32)
            y = v * scale[:, None] + shift[:, None]
            y = y / (1.0 + tl.exp(-y))
            y = tl.where(m, y, 0.0)
            dst = oc[:, None] + (ho.to(tl.int64) * o_h + wo.to(tl.int64) * o_w)[None, :]
            tl.store(ob + dst, y.to(out_ptr.dtype.element_ty), mask=cmask[:, None] & hmask[None, :])


if _HAVE_TRITON:

    @triton.jit
    def _gn_finalize_kernel(
        part_ptr,
        gamma_ptr,
        beta_ptr,
        scale_ptr,
        shift_ptr,
        n_ch,
        depth,
        n_split,
        inv_count,
        eps,
        cpg: tl.constexpr,
        block_s: tl.constexpr,
        per_frame: tl.constexpr,
        has_gamma: tl.constexpr,
        has_beta: tl.constexpr,
    ):
        """part [D, C, n_split, 2] -> scale/shift [D, C] for one (frame, group), or one group if not per_frame."""
        d = tl.program_id(0)
        g = tl.program_id(1)
        c = g * cpg + tl.arange(0, cpg)
        sp = tl.arange(0, block_s)
        s1 = tl.zeros([cpg, block_s], dtype=tl.float32)
        s2 = tl.zeros([cpg, block_s], dtype=tl.float32)
        d_lo = d
        d_hi = d + 1
        if not per_frame:
            d_lo = 0
            d_hi = depth
        for dd in range(d_lo, d_hi):
            for s0 in range(0, n_split, block_s):
                m = (s0 + sp) < n_split
                off = ((dd * n_ch + c)[:, None] * n_split + (s0 + sp)[None, :]) * 2
                s1 += tl.load(part_ptr + off, mask=m[None, :], other=0.0)
                s2 += tl.load(part_ptr + off + 1, mask=m[None, :], other=0.0)
        mean = tl.sum(tl.sum(s1, axis=1), axis=0) * inv_count
        var = tl.maximum(tl.sum(tl.sum(s2, axis=1), axis=0) * inv_count - mean * mean, 0.0)
        rstd = 1.0 / tl.sqrt(var + eps)
        scale = tl.zeros([cpg], dtype=tl.float32) + rstd
        if has_gamma:
            scale = scale * tl.load(gamma_ptr + c).to(tl.float32)
        shift = -mean * scale
        if has_beta:
            shift += tl.load(beta_ptr + c).to(tl.float32)
        for dd in range(d_lo, d_hi):
            tl.store(scale_ptr + dd * n_ch + c, scale)
            tl.store(shift_ptr + dd * n_ch + c, shift)


def _tiling(x: torch.Tensor) -> tuple[int, int, int]:
    """(channels per tile, pixels per tile, warps), tuned on Intel XPU for the H3 encoder shapes."""
    channels, hw = x.shape[1], x.shape[3] * x.shape[4]
    if x.stride(1) == 1:
        if hw >= 4096 and channels >= 128:
            return 128, 32, 16
        if hw >= 1024 and channels >= 512:
            return 256, 8, 8
        return min(64, triton.next_power_of_2(channels)), 16, 8
    return 4, 256, 8


def _grid(depth: int, channels: int, hw: int, cc: int, block_hw: int) -> tuple[int, int]:
    """(chunk, n_split): pixels per program and programs per (frame, channel block)."""
    base = depth * triton.cdiv(channels, cc)
    n_split = max(1, min(triton.cdiv(hw, block_hw), triton.cdiv(_TARGET_PROGRAMS, base)))
    chunk = triton.cdiv(triton.cdiv(hw, n_split), block_hw) * block_hw
    return chunk, triton.cdiv(hw, chunk)


def fused_group_norm_silu(
    x: torch.Tensor,
    norm: nn.GroupNorm,
    out: torch.Tensor,
    *,
    per_frame: bool,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    reflect: bool = False,
) -> None:
    """``out.copy_(F.pad(silu(group_norm(x)), pads, "reflect" if reflect else "constant"))``.

    ``pads`` = (left, right, top, bottom) on H/W; group statistics per frame if ``per_frame``.
    """
    left, right, top, bottom = pads
    expect = (*x.shape[:3], x.shape[3] + top + bottom, x.shape[4] + left + right)
    if tuple(out.shape) != expect:
        raise ValueError(f"fused_group_norm_silu: bad shapes x {tuple(x.shape)} out {tuple(out.shape)} pads {pads}")
    if reflect and (max(top, bottom) >= x.shape[3] or max(left, right) >= x.shape[4]):
        raise ValueError("fused_group_norm_silu: reflect pad wider than the input")
    if per_frame and x.shape[0] > 1 and x.shape[2] == 1:
        x, out = x.transpose(0, 2), out.transpose(0, 2)
    if per_frame and x.shape[2] > 1:
        frame_bytes = x[:, :, 0].numel() * x.element_size()
        step = max(1, CHUNK_BYTES // max(1, frame_bytes))
        if step < x.shape[2]:
            for d0 in range(0, x.shape[2], step):
                _fused(x[:, :, d0 : d0 + step], norm, out[:, :, d0 : d0 + step], True, pads, reflect)
            return
    _fused(x, norm, out, per_frame, pads, reflect)


def _fused(
    x: torch.Tensor,
    norm: nn.GroupNorm,
    out: torch.Tensor,
    per_frame: bool,
    pads: tuple[int, int, int, int],
    reflect: bool,
) -> None:
    left, right, top, bottom = pads
    batch, channels, depth, height, width = x.shape
    groups = norm.num_groups
    if channels % groups:
        raise ValueError(f"fused_group_norm_silu: bad shapes x {tuple(x.shape)} out {tuple(out.shape)}")
    cc, block_hw, warps = _tiling(x)
    hw = height * width
    chunk, n_split = _grid(depth, channels, hw, cc, block_hw)
    grid = (depth, triton.cdiv(channels, cc), n_split)
    out_width = width + left + right
    hw_out = (height + top + bottom) * out_width
    chunk_out, n_split_out = _grid(depth, channels, hw_out, cc, block_hw)
    cpg = channels // groups
    if cpg & (cpg - 1):
        raise ValueError(f"fused_group_norm_silu: channels per group {cpg} is not a power of two")
    count = cpg * height * width * (1 if per_frame else depth)
    for b in range(batch):
        xb, ob = x[b], out[b]
        n_part = depth * channels * n_split * 2
        work = torch.empty(n_part + 2 * depth * channels, dtype=torch.float32, device=x.device)
        part = work[:n_part]
        scale = work[n_part : n_part + depth * channels]
        shift = work[n_part + depth * channels :]
        _gn_partial_kernel[grid](
            xb, part, channels, width, hw, chunk, n_split, *xb.stride(), cc=cc, block_hw=block_hw, num_warps=warps
        )
        _gn_finalize_kernel[(depth if per_frame else 1, groups)](
            part,
            part if norm.weight is None else norm.weight,
            part if norm.bias is None else norm.bias,
            scale,
            shift,
            channels,
            depth,
            n_split,
            1.0 / count,
            float(norm.eps),
            cpg=cpg,
            block_s=min(64, triton.next_power_of_2(n_split)),
            per_frame=per_frame,
            has_gamma=norm.weight is not None,
            has_beta=norm.bias is not None,
            num_warps=1,
        )
        _gn_apply_silu_kernel[(depth, grid[1], n_split_out)](
            xb,
            ob,
            scale,
            shift,
            channels,
            height,
            width,
            out_width,
            hw_out,
            top,
            left,
            chunk_out,
            *xb.stride(),
            *ob.stride(),
            cc=cc,
            block_hw=block_hw,
            reflect=reflect,
            num_warps=warps,
        )
