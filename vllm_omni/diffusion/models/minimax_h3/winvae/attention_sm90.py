# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hopper SM90 pure-Triton Interior-First L1-Table 3D sliding-window attention backend.

Zero external dependencies beyond Triton (no CuTe DSL / cuda-python required).

Architecture summary (Hopper ``sm_90``, ``head_dim=64``):
- Tight ``BLOCK_M=64`` spatio-temporal query tiling tailored to ``t_lat``
  (e.g. ``3×3`` for ``t_lat=7`` -> ``63/64 = 98.4%`` WGMMA M-fill and ``1.228×``
  union-window FLOP ratio, ``5×2`` for ``t_lat=6``, ``4×3`` for ``t_lat=5``).
- Precomputed L1-resident relative element-offset and packed ``(dy, dx)`` tables
  ordered **interior-first** in spatial-contiguous ``(t, y, x)`` layout:
    * Phase 1 (unmasked interior, 60%–100% of blocks): zero integer divisions,
      zero coordinate masks, zero ``tl.where``, pre-scaled offsets, 3-stage
      ``cp.async`` overlapping K/V loads with WGMMA.
    * Phase 2 (masked border): zero integer divisions, padded sentinel entries
      eliminate ``in_tot`` load masks.
- Packed 32-row register prologue computes all surrounding Exact-RoPE 4-anchor
  C^1 smoothstep ``log2(w)`` registers in a single dot per 32 tokens.
- ``num_warps=4``, ``num_stages=3``, ``maxnreg=120`` (FP16) / ``128`` (BF16)
  achieves **4 CTAs/SM (25% occupancy, 49.2 KB SMEM/CTA)** for cross-CTA
  Tensor Core / Softmax overlap.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

_SUPPORTED_HEAD_DIM = 64
_BLOCK_M = 64
_BLOCK_K = 64
_RCP_LN2 = 1.4426950408889634
_TABLE_CACHE_MAX_ENTRIES = 32

_TABLE_CACHE: OrderedDict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, int]] = OrderedDict()


def clear_sm90_triton_cache() -> None:
    """Release cached GPU L1 lookup tables."""
    _TABLE_CACHE.clear()


def _is_sm90_cuda_device(device: torch.device) -> bool:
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
    return capability is not None and int(capability.to_int()) == 90


def supports_cuda_sm90_triton(device: torch.device) -> bool:
    """Return True when the Hopper SM90 pure-Triton backend is available."""
    return _is_sm90_cuda_device(device)


def _select_sm90_triton_tile(t_lat: int) -> tuple[int, int, int]:
    """Select ``(bt, bh, bw)`` maximizing ``BLOCK_M=64`` fill while minimizing union-window overhead."""
    if t_lat == 7:
        return (7, 3, 3)
    if t_lat == 6:
        return (6, 5, 2)
    if t_lat == 5:
        return (5, 4, 3)
    if t_lat == 4:
        return (4, 4, 4)
    if t_lat == 3:
        return (3, 5, 4)
    if t_lat == 2:
        return (2, 6, 5)
    return (8, 2, 4)


def _get_or_build_l1_tables(
    t_lat: int,
    w_lat: int,
    hw: int,
    bh: int,
    bw: int,
    win_w: int,
    stride_kn: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Return cached L1-resident relative element-offset and packed ``(dy, dx)`` tables."""
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, t_lat, w_lat, hw, bh, bw, win_w, stride_kn)
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        _TABLE_CACHE.move_to_end(key)
        return cached

    if current_omni_platform.is_graph_capturing():
        return None

    max_kh = win_w + bh - 1
    max_kw = win_w + bw - 1
    max_k = ((t_lat * max_kh * max_kw + _BLOCK_K - 1) // _BLOCK_K) * _BLOCK_K
    tbl_off_cpu = torch.zeros((bh * bw, max_k), dtype=torch.int32)
    tbl_yx_cpu = torch.full((bh * bw, max_k), 0x7F7F, dtype=torch.int32)

    for kh_i in range(bh):
        kh = win_w + kh_i
        y_in_lo, y_in_hi = kh - win_w, win_w
        for kw_i in range(bw):
            kw = win_w + kw_i
            x_in_lo, x_in_hi = kw - win_w, win_w
            cid = kh_i * bw + kw_i

            in_pts = [(dy, dx) for dy in range(y_in_lo, y_in_hi) for dx in range(x_in_lo, x_in_hi)]
            bd_pts = [
                (dy, dx)
                for dy in range(kh)
                for dx in range(kw)
                if not (y_in_lo <= dy < y_in_hi and x_in_lo <= dx < x_in_hi)
            ]

            offs: list[int] = []
            yxs: list[int] = []
            for kt in range(t_lat):
                t_base = kt * hw
                for dy, dx in in_pts:
                    offs.append((t_base + dy * w_lat + dx) * stride_kn)
                    yxs.append((dy << 8) | dx)
            for kt in range(t_lat):
                t_base = kt * hw
                for dy, dx in bd_pts:
                    offs.append((t_base + dy * w_lat + dx) * stride_kn)
                    yxs.append((dy << 8) | dx)

            n = len(offs)
            tbl_off_cpu[cid, :n] = torch.tensor(offs, dtype=torch.int32)
            tbl_yx_cpu[cid, :n] = torch.tensor(yxs, dtype=torch.int32)

    entry = (tbl_off_cpu.to(device=device), tbl_yx_cpu.to(device=device), max_k)
    if len(_TABLE_CACHE) >= _TABLE_CACHE_MAX_ENTRIES:
        _TABLE_CACHE.popitem(last=False)
    _TABLE_CACHE[key] = entry
    return entry


if HAS_TRITON:

    @triton.jit
    def _win3d_sm90_l1_interior_first_kernel(
        q_rot_ptr,
        k_rot_ptr,
        v_p_ptr,
        k_reg_grid_ptr,
        v_reg_grid_ptr,
        gy_centers_ptr,
        gx_centers_ptr,
        tbl_off_ptr,
        tbl_yx_ptr,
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
        tbl_stride,
        num_heads,
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        sm_scale_log2,
        win_w: tl.constexpr,
        n_reg: tl.constexpr,
        block_m: tl.constexpr,
        bt: tl.constexpr,
        bh: tl.constexpr,
        bw: tl.constexpr,
        block_k: tl.constexpr,
        head_dim: tl.constexpr,
        bilinear: tl.constexpr,
    ):
        """Hopper SM90 pure-Triton interior-first 3D clamped-window + Exact-RoPE 4-anchor attention."""
        pid_tile = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // num_heads
        pid_h = pid_bh % num_heads

        n_tiles_y = tl.cdiv(h_lat, bh)
        n_tiles_x = tl.cdiv(w_lat, bw)
        tiles_per_t = n_tiles_y * n_tiles_x
        tb = pid_tile // tiles_per_t
        rem = pid_tile % tiles_per_t
        ty = rem // n_tiles_x
        tx = rem % n_tiles_x

        bhbw: tl.constexpr = bh * bw
        offs_m = tl.arange(0, block_m)
        qt = tb * bt + (offs_m // bhbw)
        sp = offs_m % bhbw
        qy = ty * bh + (sp // bw)
        qx = tx * bw + (sp % bw)
        q_valid = (qt < t_lat) & (qy < h_lat) & (qx < w_lat)
        hw = h_lat * w_lat
        q_idx = qt * hw + qy * w_lat + qx

        offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, head_dim), head_dim), head_dim)
        stride_qn_a = tl.multiple_of(stride_qn, 64)
        stride_kn_a = tl.multiple_of(stride_kn, 64)
        stride_on_a = tl.multiple_of(stride_on, 64)
        q_base = tl.multiple_of(pid_b * stride_qb + pid_h * stride_qh, 64)
        k_base = tl.multiple_of(pid_b * stride_kb + pid_h * stride_kh, 64)
        g_base = tl.multiple_of(pid_b * stride_gb + pid_h * stride_gh, 64)
        o_base = tl.multiple_of(pid_b * stride_ob + pid_h * stride_oh, 64)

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
        sy_q = tl.full([block_m], gy_lo, dtype=tl.int32)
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
            wy1 = tl.where((gh > 1) & (uy >= 0.5), 1.0, 0.0)
            wy0 = 1.0 - wy1

        sx_q = tl.full([block_m], gx_lo, dtype=tl.int32)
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
            wx1 = tl.where((gw > 1) & (ux >= 0.5), 1.0, 0.0)
            wx0 = 1.0 - wx1

        ny_a = gy_hi - gy_lo + 1
        nx_a = gx_hi - gx_lo + 1
        n_anchor = ny_a * nx_a
        n_reg_tot = n_anchor * n_reg
        offs_p0 = tl.arange(0, 32)

        m_i = tl.full([block_m], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([block_m], dtype=tl.float32)
        acc = tl.zeros([block_m, head_dim], dtype=tl.float32)

        for p_start in range(0, n_reg_tot, 32):
            offs_p = p_start + offs_p0
            slot = offs_p // n_reg
            r_idx = offs_p % n_reg
            p_valid = slot < n_anchor
            ay_p = gy_lo + (slot // nx_a)
            ax_p = gx_lo + (slot % nx_a)
            oa_p = (
                g_base
                + ay_p[:, None] * stride_ggy
                + ax_p[:, None] * stride_ggx
                + r_idx[:, None] * stride_gr
                + offs_d[None, :] * stride_gd
            )
            kr_p = tl.load(k_reg_grid_ptr + oa_p, mask=p_valid[:, None], other=0.0)
            vr_p = tl.load(v_reg_grid_ptr + oa_p, mask=p_valid[:, None], other=0.0)
            qk_p = tl.dot(q_rot, tl.trans(kr_p)).to(tl.float32)
            wy_p = tl.where(ay_p[None, :] == iy0[:, None], wy0[:, None], 0.0) + tl.where(
                (ay_p[None, :] == iy1[:, None]) & (iy1[:, None] != iy0[:, None]), wy1[:, None], 0.0
            )
            wx_p = tl.where(ax_p[None, :] == ix0[:, None], wx0[:, None], 0.0) + tl.where(
                (ax_p[None, :] == ix1[:, None]) & (ix1[:, None] != ix0[:, None]), wx1[:, None], 0.0
            )
            wa_p = wy_p * wx_p
            valid_p = p_valid[None, :] & (wa_p > 1e-12)
            qk_p = tl.where(valid_p, qk_p + tl.math.log2(tl.maximum(wa_p, 1e-12)), -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk_p, axis=1))
            alpha_r = tl.where(m_new > -1e30, tl.math.exp2(m_i - m_new), 0.0)
            p_p = tl.where(valid_p, tl.math.exp2(qk_p - m_new[:, None]), 0.0)
            l_i = l_i * alpha_r + tl.sum(p_p, axis=1)
            acc = acc * alpha_r[:, None] + tl.dot(p_p.to(vr_p.dtype), vr_p).to(tl.float32)
            m_i = m_new

        half_lo: tl.constexpr = (win_w - 1) // 2
        max_y0 = tl.maximum(0, h_lat - win_w)
        max_x0 = tl.maximum(0, w_lat - win_w)
        ky0 = tl.minimum(tl.maximum(ty * bh - half_lo, 0), max_y0)
        ky1 = tl.minimum(tl.minimum(tl.maximum((ty + 1) * bh - 1 - half_lo, 0), max_y0) + win_w, h_lat)
        kx0 = tl.minimum(tl.maximum(tx * bw - half_lo, 0), max_x0)
        kx1 = tl.minimum(tl.minimum(tl.maximum((tx + 1) * bw - 1 - half_lo, 0), max_x0) + win_w, w_lat)
        kh = ky1 - ky0
        kw = kx1 - kx0
        cid = (kh - win_w) * bw + (kw - win_w)
        t_off_base = tbl_off_ptr + cid * tbl_stride
        t_yx_base = tbl_yx_ptr + cid * tbl_stride

        base_k_idx = ky0 * w_lat + kx0
        k_head_ptr = k_rot_ptr + k_base + base_k_idx * stride_kn_a
        v_head_ptr = v_p_ptr + k_base + base_k_idx * stride_kn_a

        total_k = t_lat * kh * kw
        in_k = t_lat * (2 * win_w - kh) * (2 * win_w - kw)
        n_in_full = (in_k // block_k) * block_k
        offs_k = tl.arange(0, block_k)

        for k_start in tl.range(0, n_in_full, block_k, num_stages=3):
            rel_off = tl.load(t_off_base + k_start + offs_k, cache_modifier=".ca")
            k_row_off = tl.multiple_of(rel_off, 64)[:, None] + offs_d[None, :] * stride_kd
            k_blk = tl.load(k_head_ptr + k_row_off, eviction_policy="evict_first")
            v_blk = tl.load(v_head_ptr + k_row_off, eviction_policy="evict_first")
            qk = tl.dot(q_rot, tl.trans(k_blk))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(v_blk.dtype), v_blk, acc)
            m_i = m_ij

        if n_in_full < total_k:
            y0_rel = tl.minimum(tl.maximum(qy - half_lo, 0), max_y0) - ky0
            x0_rel = tl.minimum(tl.maximum(qx - half_lo, 0), max_x0) - kx0
            for k_start in tl.range(n_in_full, total_k, block_k, num_stages=3):
                lin = k_start + offs_k
                rel_off = tl.load(t_off_base + lin, cache_modifier=".ca")
                yx = tl.load(t_yx_base + lin, cache_modifier=".ca")
                k_row_off = tl.multiple_of(rel_off, 64)[:, None] + offs_d[None, :] * stride_kd
                k_blk = tl.load(k_head_ptr + k_row_off, eviction_policy="evict_first")
                v_blk = tl.load(v_head_ptr + k_row_off, eviction_policy="evict_first")
                qk = tl.dot(q_rot, tl.trans(k_blk))
                dy_rel = yx >> 8
                dx_rel = yx & 255
                dy = (dy_rel[None, :] - y0_rel[:, None]).to(tl.uint32)
                dx = (dx_rel[None, :] - x0_rel[:, None]).to(tl.uint32)
                qk = tl.where((dy < win_w) & (dx < win_w), qk, -float("inf"))
                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.math.exp2(m_i - m_ij)
                p = tl.math.exp2(qk - m_ij[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v_blk.dtype), v_blk, acc)
                m_i = m_ij

        out_val = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + o_base + q_idx[:, None] * stride_on_a + offs_d[None, :] * stride_od,
            out_val,
            mask=q_valid[:, None],
        )


def _sm90_inputs_supported(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    out: torch.Tensor | None,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
) -> tuple[int, int, int] | None:
    if not HAS_TRITON or not _is_sm90_cuda_device(qp_rot.device):
        return None
    if t_lat < 2 or h_lat < win_w or w_lat < win_w or win_w < 8:
        return None
    dev = qp_rot.device
    if (
        kp_rot.device != dev
        or vp.device != dev
        or kr_grid.device != dev
        or vr_grid.device != dev
        or gy_centers.device != dev
        or gx_centers.device != dev
    ):
        return None
    if out is not None and out.device != dev:
        return None
    dtype = qp_rot.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if kp_rot.dtype != dtype or vp.dtype != dtype or kr_grid.dtype != dtype or vr_grid.dtype != dtype:
        return None
    if out is not None and out.dtype != dtype:
        return None
    if gy_centers.dtype != torch.float32 or gx_centers.dtype != torch.float32:
        return None
    if not gy_centers.is_contiguous() or not gx_centers.is_contiguous():
        return None
    if qp_rot.ndim != 4 or qp_rot.shape[-1] != _SUPPORTED_HEAD_DIM:
        return None
    batch_size, num_heads, n_p, head_dim = qp_rot.shape
    if n_p != t_lat * h_lat * w_lat or kp_rot.shape != qp_rot.shape or vp.shape != qp_rot.shape:
        return None
    if kr_grid.ndim != 6 or vr_grid.shape != kr_grid.shape:
        return None
    if kr_grid.shape[0] != batch_size or kr_grid.shape[1] != num_heads or kr_grid.shape[-1] != head_dim:
        return None
    if kr_grid.shape[2] <= 0 or kr_grid.shape[3] <= 0:
        return None
    if n_p * kp_rot.stride(2) >= (1 << 31):
        return None
    if gy_centers.ndim != 1 or gx_centers.ndim != 1:
        return None
    if gy_centers.numel() != kr_grid.shape[2] or gx_centers.numel() != kr_grid.shape[3]:
        return None
    n_reg = int(kr_grid.shape[4])
    if n_reg <= 0 or n_reg > 16:
        return None
    if (
        qp_rot.stride(-1) != 1
        or kp_rot.stride(-1) != 1
        or vp.stride(-1) != 1
        or kr_grid.stride(-1) != 1
        or vr_grid.stride(-1) != 1
    ):
        return None
    if (
        kp_rot.stride() != vp.stride()
        or kr_grid.stride() != vr_grid.stride()
        or qp_rot.stride(0) % 64 != 0
        or qp_rot.stride(1) % 64 != 0
        or qp_rot.stride(2) % 64 != 0
        or kp_rot.stride(0) % 64 != 0
        or kp_rot.stride(1) % 64 != 0
        or kp_rot.stride(2) % 64 != 0
        or kr_grid.stride(0) % 64 != 0
        or kr_grid.stride(1) % 64 != 0
    ):
        return None
    if out is not None and (
        out.shape != (batch_size, n_p, num_heads, head_dim)
        or out.stride(-1) != 1
        or out.stride(0) % 64 != 0
        or out.stride(1) % 64 != 0
        or out.stride(2) % 64 != 0
    ):
        return None

    bt, bh, bw = _select_sm90_triton_tile(t_lat)
    if win_w < bh or win_w < bw or (win_w + bh - 1) >= 127 or (win_w + bw - 1) >= 127:
        return None
    return bt, bh, bw


def _launch_sm90_triton(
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
    bt: int,
    bh: int,
    bw: int,
) -> bool:
    tables = _get_or_build_l1_tables(
        t_lat=t_lat,
        w_lat=w_lat,
        hw=h_lat * w_lat,
        bh=bh,
        bw=bw,
        win_w=win_w,
        stride_kn=kp_rot.stride(2),
        device=qp_rot.device,
    )
    if tables is None:
        return False
    tbl_off, tbl_yx, tbl_stride = tables

    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = int(kr_grid.shape[2]), int(kr_grid.shape[3]), int(kr_grid.shape[4])
    grid = (
        triton.cdiv(t_lat, bt) * triton.cdiv(h_lat, bh) * triton.cdiv(w_lat, bw),
        batch_size * num_heads,
    )
    maxnreg = 120 if qp_rot.dtype == torch.float16 else 128
    _win3d_sm90_l1_interior_first_kernel[grid](
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        tbl_off,
        tbl_yx,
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
        tbl_stride,
        num_heads,
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        _RCP_LN2 / math.sqrt(head_dim),
        win_w=win_w,
        n_reg=n_reg,
        block_m=_BLOCK_M,
        bt=bt,
        bh=bh,
        bw=bw,
        block_k=_BLOCK_K,
        head_dim=head_dim,
        bilinear=bilinear,
        num_warps=4,
        num_stages=3,
        maxnreg=maxnreg,
    )
    return True


def win3d_sm90_triton_forward(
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
    """Forward entry returning ``[B, H, N_p, D]`` or ``None`` to fall through."""
    tile = _sm90_inputs_supported(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        None,
        t_lat,
        h_lat,
        w_lat,
        win_w,
    )
    if tile is None:
        return None
    bt, bh, bw = tile
    out = torch.empty_like(qp_rot)
    ok = _launch_sm90_triton(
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
        bt=bt,
        bh=bh,
        bw=bw,
    )
    return out if ok else None


def win3d_sm90_triton_forward_into(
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
    """Zero-copy forward entry writing directly into ``[B, N_p, H, D]``."""
    tile = _sm90_inputs_supported(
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
    )
    if tile is None:
        return False
    bt, bh, bw = tile
    return _launch_sm90_triton(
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
        bt=bt,
        bh=bh,
        bw=bw,
    )


__all__ = [
    "clear_sm90_triton_cache",
    "supports_cuda_sm90_triton",
    "win3d_sm90_triton_forward",
    "win3d_sm90_triton_forward_into",
]
