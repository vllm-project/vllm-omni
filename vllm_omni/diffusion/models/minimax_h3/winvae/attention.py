# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hardware-pluggable 3D clamped-window + grid-register attention backends for MiniMax-H3 VAE.

This module isolates the 3D sliding-window attention operator used by
``winvae/decoder.py`` behind a flat backend registry (mirroring ``dispatch.py``)
so new hardware targets (e.g. SM89/SM90/SM100/SM120 tuned Triton/CUTLASS,
ROCm/HIP, or Ascend NPU kernels) can be plugged in without modifying the
decoder execution path.

Resolution order in ``WIN3D_ATTENTION_BACKENDS`` is most-specific to
most-general, terminating in an always-available pure-PyTorch fallback
(``pytorch_fallback``) that never OOMs on high-resolution latents.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.models.minimax_h3.winvae.attention_sm90 import (
    supports_cuda_sm90_triton,
    win3d_sm90_triton_forward,
    win3d_sm90_triton_forward_into,
)
from vllm_omni.platforms import current_omni_platform

_SUPPORTED_HEAD_DIM = 64
_SUPPORTED_MAX_REGISTERS = 16
_RCP_LN2 = 1.4426950408889634
_DENSE_REFERENCE_MAX_TOKENS = 2048


class Win3DAttentionFn(Protocol):
    """Protocol for 3D clamped-window + grid-register attention returning ``[B, H, N_p, D]``."""

    def __call__(
        self,
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
        bilinear: bool,
    ) -> torch.Tensor | None: ...


class Win3DAttentionIntoFn(Protocol):
    """Protocol for zero-copy 3D clamped-window + grid-register attention into ``[B, N_p, H, D]``."""

    def __call__(
        self,
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        out_bnhd: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
        bilinear: bool,
    ) -> bool: ...


@dataclass(frozen=True)
class Win3DAttentionBackend:
    """One hardware implementation of 3D clamped-window + grid-register attention.

    New hardware backends only need to implement ``forward`` (returning
    ``[B, H, N_p, D]``, or ``None`` to fall through to the next backend).
    Implementing ``forward_into`` is optional and enables zero-copy writes
    directly into ``[B, N_p, H, D]`` on the eager decoder hot path.
    """

    name: str
    supports: Callable[[torch.device], bool]
    forward: Win3DAttentionFn
    forward_into: Win3DAttentionIntoFn | None = None
    is_accelerated: bool = True
    supports_single_frame: bool = True
    is_experimental: bool = False


@dataclass(frozen=True)
class Win3DTritonConfig:
    """Per-architecture Triton launch schedule for the Shared-KV 3D attention kernel."""

    bt_3d: int = 8
    bh_3d: int = 4
    bw_3d: int = 4
    block_k_3d: int = 64
    num_warps_3d: int = 4
    num_stages_3d: int = 2
    bt_2d: int = 1
    bh_2d: int = 8
    bw_2d: int = 8
    block_k_2d: int = 64
    num_warps_2d: int = 4
    num_stages_2d: int = 3

    def for_t(self, t_lat: int) -> tuple[int, int, int, int, int, int]:
        if t_lat > 1:
            return (
                self.bt_3d,
                self.bh_3d,
                self.bw_3d,
                self.block_k_3d,
                self.num_warps_3d,
                self.num_stages_3d,
            )
        return (
            self.bt_2d,
            self.bh_2d,
            self.bw_2d,
            self.block_k_2d,
            self.num_warps_2d,
            self.num_stages_2d,
        )


if HAS_TRITON:

    @triton.jit
    def _win3d_clamped_gridreg_fwd_kernel(
        q_rot_ptr,
        k_rot_ptr,
        v_p_ptr,
        k_reg_grid_ptr,
        v_reg_grid_ptr,
        gy_centers_ptr,
        gx_centers_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_gb,
        stride_gh,
        stride_ggy,
        stride_ggx,
        stride_gr,
        stride_gd,
        stride_ob,
        stride_oh,
        stride_on,
        stride_od,
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        sm_scale_log2,
        win_w: tl.constexpr,
        n_reg: tl.constexpr,
        bt: tl.constexpr,
        bh: tl.constexpr,
        bw: tl.constexpr,
        block_k: tl.constexpr,
        head_dim: tl.constexpr,
        bilinear: tl.constexpr,
    ):
        """Fused 3D clamped-window + Exact-RoPE 4-anchor log2(w) online-softmax attention.

        ``k_reg_grid_ptr`` stores register keys pre-rotated by exact anchor spatial RoPE
        coordinates ``(0, cy_anchor[g], cx_anchor[g])``, so patch queries reuse ``q_rot``
        directly without a separate ``q_reg`` buffer. Each query attends to up to 4
        surrounding anchors as independent softmax keys weighted by ``+log2(w_a)`` where
        ``w_a`` uses C^1 smoothstep weights (``3u^2 - 2u^3``) when ``bilinear=True`` or
        exact nearest-anchor selection when ``bilinear=False``.
        """
        pid_tile = tl.program_id(0)
        pid_bh = tl.program_id(1)
        n_tiles_y = tl.cdiv(h_lat, bh)
        n_tiles_x = tl.cdiv(w_lat, bw)
        tiles_per_frame = n_tiles_y * n_tiles_x

        tb = pid_tile // tiles_per_frame
        rem = pid_tile % tiles_per_frame
        ty = rem // n_tiles_x
        tx = rem % n_tiles_x

        bhbw: tl.constexpr = bh * bw
        offs_q = tl.arange(0, bt * bh * bw)
        qt = tb * bt + (offs_q // bhbw)
        sp = offs_q % bhbw
        qy = ty * bh + (sp // bw)
        qx = tx * bw + (sp % bw)
        q_valid = (qt < t_lat) & (qy < h_lat) & (qx < w_lat)
        hw = h_lat * w_lat
        q_idx = qt * hw + qy * w_lat + qx

        offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, head_dim), head_dim), head_dim)
        stride_qn_a = tl.multiple_of(stride_qn, 64)
        stride_kn_a = tl.multiple_of(stride_kn, 64)
        stride_on_a = tl.multiple_of(stride_on, 64)
        q_base = tl.multiple_of(pid_bh * stride_qh, 64)
        k_base = tl.multiple_of(pid_bh * stride_kh, 64)
        g_base = tl.multiple_of(pid_bh * stride_gh, 64)
        o_base = tl.multiple_of(pid_bh * stride_oh, 64)

        q_rot = tl.load(
            q_rot_ptr + q_base + q_idx[:, None] * stride_qn_a + offs_d[None, :] * stride_qd,
            mask=q_valid[:, None],
            other=0.0,
        )
        q_rot = (q_rot.to(tl.float32) * sm_scale_log2).to(q_rot.dtype)

        y_min = (ty * bh).to(tl.float32)
        y_max = tl.minimum((ty + 1) * bh - 1, h_lat - 1).to(tl.float32)
        x_min = (tx * bw).to(tl.float32)
        x_max = tl.minimum((tx + 1) * bw - 1, w_lat - 1).to(tl.float32)

        sy_lo = tl.zeros([], dtype=tl.int32)
        sy_hi = tl.zeros([], dtype=tl.int32)
        for idx in range(0, gh):
            c_val = tl.load(gy_centers_ptr + idx)
            sy_lo += tl.where(y_min > c_val, 1, 0)
            sy_hi += tl.where(y_max > c_val, 1, 0)
        gy_lo = tl.minimum(tl.maximum(sy_lo - 1, 0), tl.maximum(gh - 1, 0))
        gy_hi = tl.minimum(sy_hi, tl.maximum(gh - 1, 0))

        sx_lo = tl.zeros([], dtype=tl.int32)
        sx_hi = tl.zeros([], dtype=tl.int32)
        for idx in range(0, gw):
            c_val = tl.load(gx_centers_ptr + idx)
            sx_lo += tl.where(x_min > c_val, 1, 0)
            sx_hi += tl.where(x_max > c_val, 1, 0)
        gx_lo = tl.minimum(tl.maximum(sx_lo - 1, 0), tl.maximum(gw - 1, 0))
        gx_hi = tl.minimum(sx_hi, tl.maximum(gw - 1, 0))

        qy_f = qy.to(tl.float32)
        qx_f = qx.to(tl.float32)
        sy_q = tl.full([bt * bh * bw], gy_lo, dtype=tl.int32)
        for idx in range(gy_lo, gy_hi + 1):
            c_val = tl.load(gy_centers_ptr + idx)
            sy_q = tl.where(qy_f > c_val, idx + 1, sy_q)
        iy1 = tl.minimum(tl.maximum(sy_q, 1), tl.maximum(gh - 1, 0))
        iy0 = tl.maximum(iy1 - 1, 0)
        c0_y = tl.load(gy_centers_ptr + iy0)
        c1_y = tl.load(gy_centers_ptr + iy1)
        uy = tl.where(
            gh > 1,
            tl.minimum(tl.maximum((qy_f - c0_y) / tl.maximum(c1_y - c0_y, 1e-6), 0.0), 1.0),
            0.0,
        )
        if bilinear:
            uy = uy * uy * (3.0 - 2.0 * uy)
            wy1 = tl.where(gh > 1, uy, 0.0)
            wy0 = 1.0 - wy1
        else:
            pick1_y = (gh > 1) & (uy >= 0.5)
            wy1 = tl.where(pick1_y, 1.0, 0.0)
            wy0 = 1.0 - wy1

        sx_q = tl.full([bt * bh * bw], gx_lo, dtype=tl.int32)
        for idx in range(gx_lo, gx_hi + 1):
            c_val = tl.load(gx_centers_ptr + idx)
            sx_q = tl.where(qx_f > c_val, idx + 1, sx_q)
        ix1 = tl.minimum(tl.maximum(sx_q, 1), tl.maximum(gw - 1, 0))
        ix0 = tl.maximum(ix1 - 1, 0)
        c0_x = tl.load(gx_centers_ptr + ix0)
        c1_x = tl.load(gx_centers_ptr + ix1)
        ux = tl.where(
            gw > 1,
            tl.minimum(tl.maximum((qx_f - c0_x) / tl.maximum(c1_x - c0_x, 1e-6), 0.0), 1.0),
            0.0,
        )
        if bilinear:
            ux = ux * ux * (3.0 - 2.0 * ux)
            wx1 = tl.where(gw > 1, ux, 0.0)
            wx0 = 1.0 - wx1
        else:
            pick1_x = (gw > 1) & (ux >= 0.5)
            wx1 = tl.where(pick1_x, 1.0, 0.0)
            wx0 = 1.0 - wx1

        offs_r = tl.arange(0, 16)
        r_valid = offs_r < n_reg
        reg_inner = offs_r[:, None] * stride_gr + offs_d[None, :] * stride_gd

        m_i = tl.full([bt * bh * bw], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([bt * bh * bw], dtype=tl.float32)
        acc = tl.zeros([bt * bh * bw, head_dim], dtype=tl.float32)

        for ay in range(gy_lo, gy_hi + 1):
            w_y = tl.where(ay == iy0, wy0, 0.0) + tl.where((ay == iy1) & (iy1 != iy0), wy1, 0.0)
            for ax in range(gx_lo, gx_hi + 1):
                w_x = tl.where(ax == ix0, wx0, 0.0) + tl.where((ax == ix1) & (ix1 != ix0), wx1, 0.0)
                w_a = w_y * w_x
                oa = g_base + ay * stride_ggy + ax * stride_ggx + reg_inner
                kr_a = tl.load(k_reg_grid_ptr + oa, mask=r_valid[:, None], other=0.0)
                vr_a = tl.load(v_reg_grid_ptr + oa, mask=r_valid[:, None], other=0.0)

                qk_a = tl.dot(q_rot, tl.trans(kr_a)).to(tl.float32)
                log2_w = tl.math.log2(tl.maximum(w_a, 1e-12))
                valid_a = r_valid[None, :] & (w_a[:, None] > 1e-12)
                qk_a = tl.where(valid_a, qk_a + log2_w[:, None], -float("inf"))

                m_new = tl.maximum(m_i, tl.max(qk_a, axis=1))
                alpha = tl.where(m_new > -1e30, tl.math.exp2(m_i - m_new), 0.0)
                p_a = tl.where(valid_a, tl.math.exp2(qk_a - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p_a, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p_a.to(vr_a.dtype), vr_a).to(tl.float32)
                m_i = m_new

        half_lo: tl.constexpr = (win_w - 1) // 2
        max_y0 = tl.maximum(0, h_lat - win_w)
        max_x0 = tl.maximum(0, w_lat - win_w)
        y0_q = tl.minimum(tl.maximum(qy - half_lo, 0), max_y0)
        x0_q = tl.minimum(tl.maximum(qx - half_lo, 0), max_x0)

        ky0 = tl.minimum(tl.maximum(ty * bh - half_lo, 0), max_y0)
        ky1 = tl.minimum(tl.minimum(tl.maximum((ty + 1) * bh - 1 - half_lo, 0), max_y0) + win_w, h_lat)
        kx0 = tl.minimum(tl.maximum(tx * bw - half_lo, 0), max_x0)
        kx1 = tl.minimum(tl.minimum(tl.maximum((tx + 1) * bw - 1 - half_lo, 0), max_x0) + win_w, w_lat)
        kw = kx1 - kx0
        kh = ky1 - ky0
        spatial_k = kh * kw

        offs_k = tl.arange(0, block_k)
        k_head_ptr = k_rot_ptr + k_base
        v_head_ptr = v_p_ptr + k_base
        hw_stride = hw * stride_kn_a

        for sp_start in range(0, spatial_k, block_k):
            sp_lin = sp_start + offs_k
            sp_in = sp_lin < spatial_k
            ky = ky0 + (sp_lin // kw)
            kx = kx0 + (sp_lin % kw)
            row_off = (ky * w_lat + kx) * stride_kn_a

            for _kt in range(0, t_lat):
                k_row_off = row_off[:, None] + offs_d[None, :] * stride_kd
                k_blk = tl.load(
                    k_head_ptr + k_row_off,
                    mask=sp_in[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                qk = tl.dot(q_rot, tl.trans(k_blk))
                dy = (ky[None, :] - y0_q[:, None]).to(tl.uint32)
                dx = (kx[None, :] - x0_q[:, None]).to(tl.uint32)
                allowed = sp_in[None, :] & (dy < win_w) & (dx < win_w)
                qk = tl.where(allowed, qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.math.exp2(m_i - m_ij)
                p = tl.math.exp2(qk - m_ij[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc *= alpha[:, None]
                v_blk = tl.load(
                    v_head_ptr + k_row_off,
                    mask=sp_in[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = tl.dot(p.to(v_blk.dtype), v_blk, acc)
                m_i = m_ij
                row_off += hw_stride

        out_val = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + o_base + q_idx[:, None] * stride_on_a + offs_d[None, :] * stride_od,
            out_val,
            mask=q_valid[:, None],
        )


def _triton_inputs_supported(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    out: torch.Tensor | None = None,
) -> bool:
    """Validate runtime tensor contract for the Triton Shared-KV kernel."""
    if not HAS_TRITON or not qp_rot.is_cuda:
        return False
    dtype = qp_rot.dtype
    device = qp_rot.device
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if (
        kp_rot.dtype != dtype
        or vp.dtype != dtype
        or kr_grid.dtype != dtype
        or vr_grid.dtype != dtype
        or kp_rot.device != device
        or vp.device != device
        or kr_grid.device != device
        or vr_grid.device != device
        or gy_centers.device != device
        or gx_centers.device != device
        or not gy_centers.is_contiguous()
        or not gx_centers.is_contiguous()
    ):
        return False
    if qp_rot.shape[-1] != _SUPPORTED_HEAD_DIM:
        return False
    n_reg = kr_grid.shape[4]
    if n_reg <= 0 or n_reg > _SUPPORTED_MAX_REGISTERS:
        return False
    if (
        qp_rot.stride(-1) != 1
        or kp_rot.stride(-1) != 1
        or vp.stride(-1) != 1
        or kr_grid.stride(-1) != 1
        or vr_grid.stride(-1) != 1
    ):
        return False
    if out is not None and (
        out.dtype != dtype
        or out.device != device
        or out.stride(-1) != 1
        or out.stride(1) % 64 != 0
        or out.stride(2) % 64 != 0
    ):
        return False
    if (
        kp_rot.stride() != vp.stride()
        or kr_grid.stride() != vr_grid.stride()
        or qp_rot.shape[0] != 1
        or qp_rot.stride(1) % 64 != 0
        or qp_rot.stride(2) % 64 != 0
        or kp_rot.stride(1) % 64 != 0
        or kp_rot.stride(2) % 64 != 0
        or kr_grid.stride(1) % 64 != 0
    ):
        return False
    return True


def _launch_triton_win3d(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    out: torch.Tensor,
    *,
    out_strides_bhnd: tuple[int, int, int, int],
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
    config: Win3DTritonConfig,
) -> None:
    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    bt, bh, bw, block_k, num_warps, num_stages = config.for_t(t_lat)
    grid = (triton.cdiv(t_lat, bt) * triton.cdiv(h_lat, bh) * triton.cdiv(w_lat, bw), batch_size * num_heads)
    _win3d_clamped_gridreg_fwd_kernel[grid](
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        out,
        qp_rot.stride(0),
        qp_rot.stride(1),
        qp_rot.stride(2),
        qp_rot.stride(3),
        kp_rot.stride(0),
        kp_rot.stride(1),
        kp_rot.stride(2),
        kp_rot.stride(3),
        kr_grid.stride(0),
        kr_grid.stride(1),
        kr_grid.stride(2),
        kr_grid.stride(3),
        kr_grid.stride(4),
        kr_grid.stride(5),
        out_strides_bhnd[0],
        out_strides_bhnd[1],
        out_strides_bhnd[2],
        out_strides_bhnd[3],
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        _RCP_LN2 / math.sqrt(head_dim),
        win_w=win_w,
        n_reg=n_reg,
        bt=bt,
        bh=bh,
        bw=bw,
        block_k=block_k,
        head_dim=head_dim,
        bilinear=bilinear,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def make_triton_win3d_backend(
    name: str,
    supports: Callable[[torch.device], bool],
    config: Win3DTritonConfig,
    *,
    is_experimental: bool = False,
) -> Win3DAttentionBackend:
    """Create a Triton ``Win3DAttentionBackend`` bound to a hardware launch schedule."""

    def _forward(
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
        bilinear: bool,
    ) -> torch.Tensor | None:
        if not _triton_inputs_supported(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy_centers, gx_centers):
            return None
        out = torch.empty_like(qp_rot)
        _launch_triton_win3d(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out,
            out_strides_bhnd=(out.stride(0), out.stride(1), out.stride(2), out.stride(3)),
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=win_w,
            bilinear=bilinear,
            config=config,
        )
        return out

    def _forward_into(
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        out_bnhd: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
        bilinear: bool,
    ) -> bool:
        if not _triton_inputs_supported(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy_centers, gx_centers, out=out_bnhd):
            return False
        _launch_triton_win3d(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out_bnhd,
            out_strides_bhnd=(out_bnhd.stride(0), out_bnhd.stride(2), out_bnhd.stride(1), out_bnhd.stride(3)),
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=win_w,
            bilinear=bilinear,
            config=config,
        )
        return True

    return Win3DAttentionBackend(
        name=name,
        supports=supports,
        forward=_forward,
        forward_into=_forward_into,
        is_accelerated=True,
        supports_single_frame=True,
        is_experimental=is_experimental,
    )


def _anchor_weights_1d(
    coords: torch.Tensor,
    centers: torch.Tensor,
    *,
    bilinear: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact per-coordinate ``(i0, i1, w0, w1)`` using searchsorted + smoothstep."""
    n = centers.numel()
    if n <= 1:
        z = torch.zeros_like(coords, dtype=torch.long)
        return z, z, torch.ones_like(coords, dtype=torch.float32), torch.zeros_like(coords, dtype=torch.float32)
    i1 = torch.searchsorted(centers, coords).clamp(1, n - 1)
    i0 = i1 - 1
    c0 = centers[i0]
    c1 = centers[i1]
    u = ((coords - c0) / (c1 - c0).clamp(min=1e-6)).clamp(0.0, 1.0)
    if bilinear:
        u = u * u * (3.0 - 2.0 * u)
        return i0, i1, 1.0 - u, u
    pick1 = (u >= 0.5).to(torch.float32)
    return i0, i1, 1.0 - pick1, pick1


def _pack_4anchor_indices_and_logw(
    iy0: torch.Tensor,
    iy1: torch.Tensor,
    wy0: torch.Tensor,
    wy1: torch.Tensor,
    ix0: torch.Tensor,
    ix1: torch.Tensor,
    wx0: torch.Tensor,
    wx1: torch.Tensor,
    gw: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deduplicated 4-anchor flat indices ``[..., 4]`` and ``log(w)`` biases ``[..., 4]``."""
    g00 = iy0 * gw + ix0
    g01 = iy0 * gw + ix1
    g10 = iy1 * gw + ix0
    g11 = iy1 * gw + ix1
    w00 = wy0 * wx0
    w01 = wy0 * wx1
    w10 = wy1 * wx0
    w11 = wy1 * wx1

    same_y = iy0 == iy1
    w00 = torch.where(same_y, w00 + w10, w00)
    w01 = torch.where(same_y, w01 + w11, w01)
    w10 = torch.where(same_y, torch.zeros_like(w10), w10)
    w11 = torch.where(same_y, torch.zeros_like(w11), w11)

    same_x = ix0 == ix1
    w00 = torch.where(same_x, w00 + w01, w00)
    w10 = torch.where(same_x, w10 + w11, w10)
    w01 = torch.where(same_x, torch.zeros_like(w01), w01)
    w11 = torch.where(same_x, torch.zeros_like(w11), w11)

    g_all = torch.stack([g00, g01, g10, g11], dim=-1)
    w_all = torch.stack([w00, w01, w10, w11], dim=-1)
    eps_w = 1e-12
    log_w = torch.where(w_all > eps_w, torch.log(w_all.clamp(min=eps_w)), torch.full_like(w_all, float("-inf")))
    return g_all, log_w


def win3d_clamped_gridreg_reference(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    *,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    """Exact PyTorch FP32-accumulated reference matching ``_win3d_clamped_gridreg_fwd_kernel``."""
    batch_size, num_heads, n_p, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    sm_scale = 1.0 / math.sqrt(head_dim)
    half_lo = (win_w - 1) // 2
    max_y0 = max(0, h_lat - win_w)
    max_x0 = max(0, w_lat - win_w)
    device = qp_rot.device

    yy = torch.arange(h_lat, device=device)
    xx = torch.arange(w_lat, device=device)
    y0_all = torch.clamp(yy - half_lo, 0, max_y0)
    x0_all = torch.clamp(xx - half_lo, 0, max_x0)
    y1_all = torch.clamp(y0_all + win_w, max=h_lat)
    x1_all = torch.clamp(x0_all + win_w, max=w_lat)

    ky_grid = yy.view(1, h_lat, 1).expand(t_lat, h_lat, w_lat).reshape(n_p)
    kx_grid = xx.view(1, 1, w_lat).expand(t_lat, h_lat, w_lat).reshape(n_p)

    y0_q = y0_all[ky_grid]
    y1_q = y1_all[ky_grid]
    x0_q = x0_all[kx_grid]
    x1_q = x1_all[kx_grid]

    allowed = (
        (ky_grid[None, :] >= y0_q[:, None])
        & (ky_grid[None, :] < y1_q[:, None])
        & (kx_grid[None, :] >= x0_q[:, None])
        & (kx_grid[None, :] < x1_q[:, None])
    )

    scores_pp = torch.matmul(qp_rot.float(), kp_rot.float().transpose(-1, -2)) * sm_scale
    scores_pp = scores_pp.masked_fill(~allowed[None, None, :, :], float("-inf"))

    iy0, iy1, wy0, wy1 = _anchor_weights_1d(yy.float(), gy_centers.float(), bilinear=bilinear)
    ix0, ix1, wx0, wx1 = _anchor_weights_1d(xx.float(), gx_centers.float(), bilinear=bilinear)
    g_all, log_w = _pack_4anchor_indices_and_logw(
        iy0[ky_grid],
        iy1[ky_grid],
        wy0[ky_grid],
        wy1[ky_grid],
        ix0[kx_grid],
        ix1[kx_grid],
        wx0[kx_grid],
        wx1[kx_grid],
        gw,
    )

    kr_flat = kr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    vr_flat = vr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    kr_q = kr_flat[:, :, g_all, :, :].reshape(batch_size, num_heads, n_p, 4 * n_reg, head_dim)
    vr_q = vr_flat[:, :, g_all, :, :].reshape(batch_size, num_heads, n_p, 4 * n_reg, head_dim)

    log_w_rep = log_w.unsqueeze(-1).expand(n_p, 4, n_reg).reshape(1, 1, n_p, 4 * n_reg)
    scores_pr = torch.einsum("bhnd,bhnkd->bhnk", qp_rot.float(), kr_q.float()) * sm_scale + log_w_rep
    scores = torch.cat([scores_pr, scores_pp], dim=-1)
    probs = torch.softmax(scores, dim=-1)
    n_reg_4 = 4 * n_reg
    out_reg = torch.einsum("bhnk,bhnkd->bhnd", probs[..., :n_reg_4], vr_q.float())
    out_patch = torch.matmul(probs[..., n_reg_4:], vp.float())
    return (out_reg + out_patch).to(qp_rot.dtype)


def _win3d_clamped_gridreg_tiled_fallback(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    *,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
    tile_bh: int | None = None,
    tile_bw: int | None = None,
) -> torch.Tensor:
    """Memory-safe pure-PyTorch tiled fallback matching Exact-RoPE 4-anchor log(w) semantics.

    Operates one ``tile_bh x tile_bw`` spatial tile at a time across all ``t_lat`` frames,
    so peak memory stays O(t_lat * win_w^2) on any device (CPU, NPU, XPU, ROCm, or CUDA).
    """
    if tile_bh is None:
        tile_bh = 4 if t_lat > 1 else 8
    if tile_bw is None:
        tile_bw = 4 if t_lat > 1 else 8
    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    n_reg_4 = 4 * n_reg
    sm_scale = 1.0 / math.sqrt(head_dim)
    half_lo = (win_w - 1) // 2
    max_y0 = max(0, h_lat - win_w)
    max_x0 = max(0, w_lat - win_w)
    device = qp_rot.device

    qp_rot_5d = qp_rot.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    kp_rot_5d = kp_rot.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    vp_5d = vp.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    kr_flat = kr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    vr_flat = vr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    out_5d = torch.empty_like(qp_rot_5d)

    yy = torch.arange(h_lat, device=device, dtype=torch.float32)
    xx = torch.arange(w_lat, device=device, dtype=torch.float32)
    iy0_all, iy1_all, wy0_all, wy1_all = _anchor_weights_1d(yy, gy_centers.float(), bilinear=bilinear)
    ix0_all, ix1_all, wx0_all, wx1_all = _anchor_weights_1d(xx, gx_centers.float(), bilinear=bilinear)

    n_tiles_y = math.ceil(h_lat / tile_bh)
    n_tiles_x = math.ceil(w_lat / tile_bw)

    for ty in range(n_tiles_y):
        qy0 = ty * tile_bh
        qy1 = min(qy0 + tile_bh, h_lat)
        th = qy1 - qy0

        ky0 = min(max(qy0 - half_lo, 0), max_y0)
        ky1 = min(min(max((ty + 1) * tile_bh - 1 - half_lo, 0), max_y0) + win_w, h_lat)
        ky_vec = torch.arange(ky0, ky1, device=device)
        qy_vec = torch.arange(qy0, qy1, device=device)
        y0_vec = torch.clamp(qy_vec - half_lo, 0, max_y0)
        y1_vec = torch.clamp(y0_vec + win_w, max=h_lat)

        for tx in range(n_tiles_x):
            qx0 = tx * tile_bw
            qx1 = min(qx0 + tile_bw, w_lat)
            tw = qx1 - qx0

            kx0 = min(max(qx0 - half_lo, 0), max_x0)
            kx1 = min(min(max((tx + 1) * tile_bw - 1 - half_lo, 0), max_x0) + win_w, w_lat)
            kx_vec = torch.arange(kx0, kx1, device=device)
            qx_vec = torch.arange(qx0, qx1, device=device)
            x0_vec = torch.clamp(qx_vec - half_lo, 0, max_x0)
            x1_vec = torch.clamp(x0_vec + win_w, max=w_lat)

            y_ok = (ky_vec[None, :] >= y0_vec[:, None]) & (ky_vec[None, :] < y1_vec[:, None])
            x_ok = (kx_vec[None, :] >= x0_vec[:, None]) & (kx_vec[None, :] < x1_vec[:, None])
            kh, kw = ky1 - ky0, kx1 - kx0
            sp_mask = (y_ok[:, None, :, None] & x_ok[None, :, None, :]).reshape(th * tw, kh * kw)
            full_mask = (
                sp_mask.view(1, th * tw, 1, kh * kw)
                .expand(t_lat, th * tw, t_lat, kh * kw)
                .reshape(t_lat * th * tw, t_lat * kh * kw)
            )

            q_rot_blk = qp_rot_5d[:, :, :, qy0:qy1, qx0:qx1, :].reshape(
                batch_size, num_heads, t_lat * th * tw, head_dim
            )
            k_blk = kp_rot_5d[:, :, :, ky0:ky1, kx0:kx1, :].reshape(batch_size, num_heads, t_lat * kh * kw, head_dim)
            v_blk = vp_5d[:, :, :, ky0:ky1, kx0:kx1, :].reshape(batch_size, num_heads, t_lat * kh * kw, head_dim)

            gy_sub = qy_vec[:, None].expand(th, tw).reshape(th * tw)
            gx_sub = qx_vec[None, :].expand(th, tw).reshape(th * tw)
            g_sub, log_w_sub = _pack_4anchor_indices_and_logw(
                iy0_all[gy_sub],
                iy1_all[gy_sub],
                wy0_all[gy_sub],
                wy1_all[gy_sub],
                ix0_all[gx_sub],
                ix1_all[gx_sub],
                wx0_all[gx_sub],
                wx1_all[gx_sub],
                gw,
            )
            kr_sub = kr_flat[:, :, g_sub, :, :].reshape(batch_size, num_heads, th * tw, n_reg_4, head_dim)
            vr_sub = vr_flat[:, :, g_sub, :, :].reshape(batch_size, num_heads, th * tw, n_reg_4, head_dim)
            log_w_rep = log_w_sub.unsqueeze(-1).expand(th * tw, 4, n_reg).reshape(1, 1, 1, th * tw, n_reg_4)

            q_t_sp = q_rot_blk.view(batch_size, num_heads, t_lat, th * tw, head_dim)
            scores_pr = (
                torch.einsum("bhtsd,bhskd->bhtsk", q_t_sp.float(), kr_sub.float()) * sm_scale + log_w_rep
            ).reshape(batch_size, num_heads, t_lat * th * tw, n_reg_4)
            scores_pp = torch.matmul(q_rot_blk.float(), k_blk.float().transpose(-1, -2)) * sm_scale
            scores_pp = scores_pp.masked_fill(~full_mask[None, None, :, :], float("-inf"))

            probs = torch.softmax(torch.cat([scores_pr, scores_pp], dim=-1), dim=-1)
            p_reg = probs[..., :n_reg_4].view(batch_size, num_heads, t_lat, th * tw, n_reg_4)
            out_reg = torch.einsum("bhtsk,bhskd->bhtsd", p_reg, vr_sub.float()).reshape(
                batch_size, num_heads, t_lat * th * tw, head_dim
            )
            out_blk = out_reg + torch.matmul(probs[..., n_reg_4:], v_blk.float())
            out_5d[:, :, :, qy0:qy1, qx0:qx1, :] = out_blk.to(qp_rot.dtype).view(
                batch_size, num_heads, t_lat, th, tw, head_dim
            )

    return out_5d.view(batch_size, num_heads, t_lat * h_lat * w_lat, head_dim)


def win3d_clamped_gridreg_fallback(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    """Default hardware-agnostic PyTorch fallback for 3D clamped-window attention."""
    n_p = t_lat * h_lat * w_lat
    if n_p <= _DENSE_REFERENCE_MAX_TOKENS:
        return win3d_clamped_gridreg_reference(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=win_w,
            bilinear=bilinear,
        )
    return _win3d_clamped_gridreg_tiled_fallback(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=win_w,
        bilinear=bilinear,
    )


def _supports_cuda_capability(device: torch.device, expected: int) -> bool:
    if (
        not HAS_TRITON
        or device.type != "cuda"
        or torch.version.hip is not None
        or not current_omni_platform.is_cuda()
        or not current_omni_platform.is_available()
    ):
        return False
    device_index = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_index)
    return capability is not None and int(capability.to_int()) == expected


def _supports_cuda_sm80(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 80)


def _supports_cuda_sm90(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 90)


def _supports_triton_gpu(device: torch.device) -> bool:
    if (
        not HAS_TRITON
        or device.type != "cuda"
        or not current_omni_platform.is_available()
        or not current_omni_platform.is_cuda_alike()
    ):
        return False
    if torch.version.hip is not None:
        return True
    device_index = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_index)
    return capability is not None and int(capability.to_int()) >= 80


def _supports_any_device(_device: torch.device) -> bool:
    return True


_SM80_TRITON_CONFIG = Win3DTritonConfig(
    bt_3d=8,
    bh_3d=4,
    bw_3d=4,
    block_k_3d=64,
    num_warps_3d=4,
    num_stages_3d=2,
    bt_2d=1,
    bh_2d=8,
    bw_2d=8,
    block_k_2d=64,
    num_warps_2d=4,
    num_stages_2d=3,
)

_GENERIC_TRITON_CONFIG = Win3DTritonConfig(
    bt_3d=8,
    bh_3d=4,
    bw_3d=4,
    block_k_3d=64,
    num_warps_3d=4,
    num_stages_3d=2,
    bt_2d=1,
    bh_2d=8,
    bw_2d=8,
    block_k_2d=64,
    num_warps_2d=4,
    num_stages_2d=2,
)

PYTORCH_FALLBACK_BACKEND = Win3DAttentionBackend(
    name="pytorch_fallback",
    supports=_supports_any_device,
    forward=win3d_clamped_gridreg_fallback,
    forward_into=None,
    is_accelerated=False,
)

_SM90_TRITON_BACKEND = Win3DAttentionBackend(
    name="cuda_sm90_triton",
    supports=supports_cuda_sm90_triton,
    forward=win3d_sm90_triton_forward,
    forward_into=win3d_sm90_triton_forward_into,
    is_accelerated=True,
    supports_single_frame=False,
)

WIN3D_ATTENTION_BACKENDS: tuple[Win3DAttentionBackend, ...] = (
    _SM90_TRITON_BACKEND,
    make_triton_win3d_backend("cuda_sm80_triton", _supports_cuda_sm80, _SM80_TRITON_CONFIG),
    make_triton_win3d_backend("triton_generic", _supports_cuda_sm90, _GENERIC_TRITON_CONFIG),
    make_triton_win3d_backend(
        "triton_generic",
        _supports_triton_gpu,
        _GENERIC_TRITON_CONFIG,
        is_experimental=True,
    ),
    PYTORCH_FALLBACK_BACKEND,
)


def resolve_win3d_attention_backend(
    device: torch.device,
    *,
    single_frame: bool = False,
    allow_experimental_devices: bool = False,
) -> Win3DAttentionBackend:
    """Return the highest-priority 3D window attention backend supporting ``device``."""
    for backend in WIN3D_ATTENTION_BACKENDS:
        if backend.is_experimental and not allow_experimental_devices:
            continue
        if single_frame and not backend.supports_single_frame:
            continue
        if backend.supports(device):
            return backend
    return PYTORCH_FALLBACK_BACKEND


def has_accelerated_win3d_attention_backend(
    device: torch.device,
    *,
    single_frame: bool = False,
    allow_experimental_devices: bool = False,
) -> bool:
    """Return True when ``device`` has a hardware-accelerated 3D window attention backend."""
    return resolve_win3d_attention_backend(
        device,
        single_frame=single_frame,
        allow_experimental_devices=allow_experimental_devices,
    ).is_accelerated


def win3d_clamped_gridreg_attn(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    *,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    """Dispatch 3D clamped-window attention across ``WIN3D_ATTENTION_BACKENDS`` with fallback."""
    device = qp_rot.device
    for backend in WIN3D_ATTENTION_BACKENDS:
        if t_lat < 2 and not backend.supports_single_frame:
            continue
        if not backend.supports(device):
            continue
        out = backend.forward(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            t_lat,
            h_lat,
            w_lat,
            win_w,
            bilinear,
        )
        if out is not None:
            return out
    return win3d_clamped_gridreg_fallback(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        t_lat,
        h_lat,
        w_lat,
        win_w,
        bilinear,
    )


def win3d_clamped_gridreg_attn_into(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    out_bnhd: torch.Tensor,
    *,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> None:
    """Dispatch 3D clamped-window attention writing into a ``[B, N_p, H, D]`` output slice."""
    device = qp_rot.device
    for backend in WIN3D_ATTENTION_BACKENDS:
        if t_lat < 2 and not backend.supports_single_frame:
            continue
        if not backend.supports(device):
            continue
        if backend.forward_into is not None and backend.forward_into(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out_bnhd,
            t_lat,
            h_lat,
            w_lat,
            win_w,
            bilinear,
        ):
            return
        out = backend.forward(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            t_lat,
            h_lat,
            w_lat,
            win_w,
            bilinear,
        )
        if out is not None:
            out_bnhd.copy_(out.transpose(1, 2))
            return
    out = win3d_clamped_gridreg_fallback(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        t_lat,
        h_lat,
        w_lat,
        win_w,
        bilinear,
    )
    out_bnhd.copy_(out.transpose(1, 2))


@torch.library.custom_op("vllm_omni::minimax_h3_win3d_clamped_gridreg", mutates_args=())
def win3d_clamped_gridreg_op(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    """Compile-friendly custom op dispatching 3D clamped-window + Exact-RoPE 4-anchor attention."""
    return win3d_clamped_gridreg_attn(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        t_lat=t_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        win_w=win_w,
        bilinear=bilinear,
    )


@win3d_clamped_gridreg_op.register_fake
def _win3d_clamped_gridreg_fake(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    return torch.empty_like(qp_rot)


__all__ = [
    "PYTORCH_FALLBACK_BACKEND",
    "WIN3D_ATTENTION_BACKENDS",
    "Win3DAttentionBackend",
    "Win3DAttentionFn",
    "Win3DAttentionIntoFn",
    "Win3DTritonConfig",
    "has_accelerated_win3d_attention_backend",
    "make_triton_win3d_backend",
    "resolve_win3d_attention_backend",
    "win3d_clamped_gridreg_attn",
    "win3d_clamped_gridreg_attn_into",
    "win3d_clamped_gridreg_fallback",
    "win3d_clamped_gridreg_op",
    "win3d_clamped_gridreg_reference",
]
