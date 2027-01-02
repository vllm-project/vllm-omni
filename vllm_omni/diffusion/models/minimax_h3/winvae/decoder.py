# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in WinVAE shift-equivariant sliding-window + grid-register decoder for MiniMax-H3 Video VAE.

MiniMax-H3's 36-layer 2.42B ViT3DDecoder is trained on 256x256 (16x16 latent) tiles
with length-normalized [-1, 1] 3D RoPE and 5 suffix tokens (4 register + 1 zero cls)
anchored at coordinate (0, 0, 0). High-resolution decoding therefore falls back to
overlapping 256px tiling (64px overlap), repeating ~1.78x-1.99x FFN and QKV compute
across 15-60 tiles per clip.

This module provides an opt-in window-register decoding path that eliminates
overlapping tile compute while preserving near-lossless visual fidelity:
  1. Stride-matched FP32 spatial RoPE (step = 2/16) preserves local relative phase.
  2. Exact-cardinality clamped WxW sliding window attention gives every interior and
     border patch an identical WxW spatial receptive field (default 16x16 = 256 keys).
  3. Exact-RoPE spatially-anchored Grid Registers (default grid_stride=12) rotate
     each anchor's register keys by exact anchor coordinates ``(0, cy_anchor[g], cx_anchor[g])``
     so patches reuse ``qp_rot`` directly (no separate ``qp_reg``) and attend to up to 4
     surrounding anchors as independent softmax keys biased by C^1 smoothstep ``+log(w_a)``.
     This eliminates both anchor-midpoint seams and moving-object jelly/smear.
  4. Per-frame pure-spatial 16px patch-edge coherent deblocking (``deblock_16px=True``)
     removes subtle sliding-window patch-boundary sawtooth on smooth gradients (skin, sky,
     sclera) without temporal coupling or softening sharp micro-textures.
  5. Multi-GPU parallel_tiling partitions the latent frame across an aspect-aware
     2D spatial grid (P_h x P_w = sp_size, e.g. 1x2/2x1 on 2 GPUs, 2x2 on 4 GPUs,
     2x4/4x2 on 8 GPUs) with a narrow seam halo (default 4 latent tokens = 64px),
     requiring zero inter-layer communication and one all_gather + 2D feather blend.

Because window-register decoding is near-lossless (~37-43 dB PSNR vs tiled)
rather than bitwise-identical to overlapping 256px tiling, it is strictly opt-in via
``additional_config.video_vae_winvae=True``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MethodType
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.distributed.utils import sync_stage_errors
from vllm_omni.diffusion.layers.activation import SiluAndMul

from ..ops.vae.scaled_residual import try_scaled_residual_exact
from .attention import (
    has_accelerated_win3d_attention_backend,
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn_into,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
)
from .attention_sm90 import clear_sm90_triton_cache
from .deblock import _resolve_channel_scale_255, deblock_patch_edges_2d

logger = init_logger(__name__)

_DEFAULT_TILE_LATENT = 16
_SUPPORTED_HEAD_DIM = 64
_SUPPORTED_MAX_REGISTERS = 16


@dataclass(frozen=True)
class WinVAEConfig:
    """Configuration for opt-in shift-equivariant window-register MiniMax-H3 VAE decode."""

    window_size: int = 16
    grid_stride: int = 12
    bilinear: bool = True
    halo_lat: int = 4
    deblock_16px: bool = True
    experimental_devices: bool = False

    def __post_init__(self) -> None:
        if self.window_size <= 0:
            raise ValueError(f"window_size must be positive, got {self.window_size}")
        if self.grid_stride <= 0:
            raise ValueError(f"grid_stride must be positive, got {self.grid_stride}")
        if self.halo_lat < 0 or self.halo_lat % 2 != 0:
            raise ValueError(f"halo_lat must be a non-negative even integer, got {self.halo_lat}")


def resolve_winvae_config(
    additional: Mapping[str, object] | None = None,
    *,
    key_prefix: str,
    default_grid_stride: int,
) -> WinVAEConfig | None:
    """Resolve opt-in WinVAE settings from ``additional_config``."""
    cfg = additional or {}

    if key_prefix not in cfg:
        return None
    enabled = cfg[key_prefix]
    if not isinstance(enabled, bool):
        raise ValueError(f"MiniMax H3 additional_config.{key_prefix} must be a boolean")
    if not enabled:
        return None

    stride_key = f"{key_prefix}_grid_stride"
    grid_stride = cfg.get(stride_key, default_grid_stride)
    if isinstance(grid_stride, bool) or not isinstance(grid_stride, int):
        raise ValueError(f"MiniMax H3 additional_config.{stride_key} must be an int")

    halo_key = f"{key_prefix}_halo_lat"
    halo_lat = cfg.get(halo_key, 4)
    if isinstance(halo_lat, bool) or not isinstance(halo_lat, int):
        raise ValueError(f"MiniMax H3 additional_config.{halo_key} must be an int")

    deblock_key = f"{key_prefix}_deblock_16px"
    deblock_16px = cfg.get(deblock_key, True)
    if not isinstance(deblock_16px, bool):
        raise ValueError(f"MiniMax H3 additional_config.{deblock_key} must be a boolean")

    exp_key = f"{key_prefix}_experimental_devices"
    experimental_devices = cfg.get(exp_key, False)
    if not isinstance(experimental_devices, bool):
        raise ValueError(f"MiniMax H3 additional_config.{exp_key} must be a boolean")

    return WinVAEConfig(
        grid_stride=grid_stride,
        halo_lat=halo_lat,
        deblock_16px=deblock_16px,
        experimental_devices=experimental_devices,
    )


if HAS_TRITON:

    @triton.jit
    def _qkv_patch_qk_norm_rope_kernel(
        qkv_ptr,
        cos_full_ptr,
        sin_full_ptr,
        qp_rot_ptr,
        kp_rot_ptr,
        vp_ptr,
        kp_norm_ptr,
        stride_qkv_n,
        stride_qkv_h,
        stride_cos_n,
        stride_out_h,
        stride_out_n,
        stride_kn_n,
        stride_kn_h,
        n_p,
        eps_q,
        eps_k,
        block_n: tl.constexpr,
        head_dim: tl.constexpr,
        rot_half: tl.constexpr,
        rot_pow2: tl.constexpr,
        pass_dim: tl.constexpr,
        pass_pow2: tl.constexpr,
        has_pass: tl.constexpr,
    ):
        """Fused QK unit-RMSNorm + full 3D half-split RoPE + [B,N,H,D]->[B,H,N,D] layout split."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = pid_n * block_n + tl.arange(0, block_n)
        n_valid = offs_n < n_p

        offs_r = tl.arange(0, rot_pow2)
        r_valid = offs_r < rot_half
        mr = n_valid[:, None] & r_valid[None, :]

        base_qkv = offs_n[:, None] * stride_qkv_n + pid_h * stride_qkv_h
        q1_raw = tl.load(qkv_ptr + base_qkv + offs_r[None, :], mask=mr, other=0.0).to(tl.float32)
        q2_raw = tl.load(qkv_ptr + base_qkv + (rot_half + offs_r[None, :]), mask=mr, other=0.0).to(tl.float32)
        k1_raw = tl.load(qkv_ptr + base_qkv + (head_dim + offs_r[None, :]), mask=mr, other=0.0).to(tl.float32)
        k2_raw = tl.load(qkv_ptr + base_qkv + (head_dim + rot_half + offs_r[None, :]), mask=mr, other=0.0).to(
            tl.float32
        )

        q_ss = tl.sum(q1_raw * q1_raw, axis=1) + tl.sum(q2_raw * q2_raw, axis=1)
        k_ss = tl.sum(k1_raw * k1_raw, axis=1) + tl.sum(k2_raw * k2_raw, axis=1)

        if has_pass:
            offs_p = tl.arange(0, pass_pow2)
            p_valid = offs_p < pass_dim
            mp = n_valid[:, None] & p_valid[None, :]
            rot_dim = 2 * rot_half
            qp_raw = tl.load(qkv_ptr + base_qkv + (rot_dim + offs_p[None, :]), mask=mp, other=0.0).to(tl.float32)
            kp_raw = tl.load(qkv_ptr + base_qkv + (head_dim + rot_dim + offs_p[None, :]), mask=mp, other=0.0).to(
                tl.float32
            )
            q_ss += tl.sum(qp_raw * qp_raw, axis=1)
            k_ss += tl.sum(kp_raw * kp_raw, axis=1)

        q_rstd = tl.rsqrt(q_ss / head_dim + eps_q)[:, None]
        k_rstd = tl.rsqrt(k_ss / head_dim + eps_k)[:, None]
        out_ty = qp_rot_ptr.dtype.element_ty

        q1 = (q1_raw * q_rstd).to(out_ty).to(tl.float32)
        q2 = (q2_raw * q_rstd).to(out_ty).to(tl.float32)
        k1 = (k1_raw * k_rstd).to(out_ty).to(tl.float32)
        k2 = (k2_raw * k_rstd).to(out_ty).to(tl.float32)

        base_kn = offs_n[:, None] * stride_kn_n + pid_h * stride_kn_h
        tl.store(kp_norm_ptr + base_kn + offs_r[None, :], k1.to(out_ty), mask=mr)
        tl.store(kp_norm_ptr + base_kn + (rot_half + offs_r[None, :]), k2.to(out_ty), mask=mr)

        base_cos = offs_n[:, None] * stride_cos_n
        cf1 = tl.load(cos_full_ptr + base_cos + offs_r[None, :], mask=mr, other=1.0).to(out_ty).to(tl.float32)
        cf2 = (
            tl.load(cos_full_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=1.0)
            .to(out_ty)
            .to(tl.float32)
        )
        sf1 = tl.load(sin_full_ptr + base_cos + offs_r[None, :], mask=mr, other=0.0).to(out_ty).to(tl.float32)
        sf2 = (
            tl.load(sin_full_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=0.0)
            .to(out_ty)
            .to(tl.float32)
        )

        base_out = pid_h * stride_out_h + offs_n[:, None] * stride_out_n
        tl.store(qp_rot_ptr + base_out + offs_r[None, :], (q1 * cf1 - q2 * sf1).to(out_ty), mask=mr)
        tl.store(qp_rot_ptr + base_out + (rot_half + offs_r[None, :]), (q2 * cf2 + q1 * sf2).to(out_ty), mask=mr)
        tl.store(kp_rot_ptr + base_out + offs_r[None, :], (k1 * cf1 - k2 * sf1).to(out_ty), mask=mr)
        tl.store(kp_rot_ptr + base_out + (rot_half + offs_r[None, :]), (k2 * cf2 + k1 * sf2).to(out_ty), mask=mr)

        if has_pass:
            rot_dim = 2 * rot_half
            q_pass = (qp_raw * q_rstd).to(out_ty)
            k_pass = (kp_raw * k_rstd).to(out_ty)
            tl.store(kp_norm_ptr + base_kn + (rot_dim + offs_p[None, :]), k_pass, mask=mp)
            tl.store(qp_rot_ptr + base_out + (rot_dim + offs_p[None, :]), q_pass, mask=mp)
            tl.store(kp_rot_ptr + base_out + (rot_dim + offs_p[None, :]), k_pass, mask=mp)

        offs_d = tl.arange(0, head_dim)
        v_raw = tl.load(qkv_ptr + base_qkv + (2 * head_dim + offs_d[None, :]), mask=n_valid[:, None], other=0.0)
        tl.store(vp_ptr + base_out + offs_d[None, :], v_raw, mask=n_valid[:, None])

    @triton.jit
    def _qkv_reg_norm_grid_kernel(
        qkv_reg_ptr,
        cos_anchor_ptr,
        sin_anchor_ptr,
        qr_sdpa_ptr,
        kr_grid_ptr,
        vr_grid_ptr,
        k_sdpa_ptr,
        v_sdpa_ptr,
        stride_qkv_n,
        stride_qkv_h,
        stride_anchor_g,
        stride_qr_g,
        stride_qr_h,
        stride_qr_r,
        stride_gr_h,
        stride_gr_g,
        stride_gr_r,
        stride_ks_g,
        stride_ks_h,
        stride_ks_n,
        n_box,
        n_s,
        eps_q,
        eps_k,
        r_pow2: tl.constexpr,
        head_dim: tl.constexpr,
        rot_half: tl.constexpr,
        rot_pow2: tl.constexpr,
        pass_dim: tl.constexpr,
        pass_pow2: tl.constexpr,
        has_pass: tl.constexpr,
    ):
        """Fuse register Q/K unit-RMSNorm, anchor-RoPE kr_grid pack, and unrotated SDPA tail fill."""
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_r = tl.arange(0, r_pow2)
        r_valid = offs_r < n_s
        offs_d = tl.arange(0, head_dim)
        m = r_valid[:, None]

        tok_idx = pid_g * n_s + offs_r
        base_qkv = tok_idx[:, None] * stride_qkv_n + pid_h * stride_qkv_h
        q_raw = tl.load(qkv_reg_ptr + base_qkv + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
        v_raw = tl.load(qkv_reg_ptr + base_qkv + (2 * head_dim + offs_d[None, :]), mask=m, other=0.0)

        out_ty = qr_sdpa_ptr.dtype.element_ty
        q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / head_dim + eps_q)[:, None]
        q_norm = (q_raw * q_rstd).to(out_ty)

        tl.store(
            qr_sdpa_ptr + pid_g * stride_qr_g + pid_h * stride_qr_h + offs_r[:, None] * stride_qr_r + offs_d[None, :],
            q_norm,
            mask=m,
        )
        gr_base = pid_h * stride_gr_h + pid_g * stride_gr_g + offs_r[:, None] * stride_gr_r
        sdpa_base = pid_g * stride_ks_g + pid_h * stride_ks_h + (n_box + offs_r[:, None]) * stride_ks_n
        tl.store(vr_grid_ptr + gr_base + offs_d[None, :], v_raw, mask=m)
        tl.store(v_sdpa_ptr + sdpa_base + offs_d[None, :], v_raw, mask=m)

        offs_rot = tl.arange(0, rot_pow2)
        rot_valid = offs_rot < rot_half
        mr = r_valid[:, None] & rot_valid[None, :]
        k1_raw = tl.load(qkv_reg_ptr + base_qkv + (head_dim + offs_rot[None, :]), mask=mr, other=0.0).to(tl.float32)
        k2_raw = tl.load(qkv_reg_ptr + base_qkv + (head_dim + rot_half + offs_rot[None, :]), mask=mr, other=0.0).to(
            tl.float32
        )
        k_ss = tl.sum(k1_raw * k1_raw, axis=1) + tl.sum(k2_raw * k2_raw, axis=1)

        if has_pass:
            offs_p = tl.arange(0, pass_pow2)
            p_valid = offs_p < pass_dim
            mp = r_valid[:, None] & p_valid[None, :]
            rot_dim = 2 * rot_half
            kp_raw = tl.load(qkv_reg_ptr + base_qkv + (head_dim + rot_dim + offs_p[None, :]), mask=mp, other=0.0).to(
                tl.float32
            )
            k_ss += tl.sum(kp_raw * kp_raw, axis=1)

        k_rstd = tl.rsqrt(k_ss / head_dim + eps_k)[:, None]
        k1 = (k1_raw * k_rstd).to(out_ty).to(tl.float32)
        k2 = (k2_raw * k_rstd).to(out_ty).to(tl.float32)

        tl.store(k_sdpa_ptr + sdpa_base + offs_rot[None, :], k1.to(out_ty), mask=mr)
        tl.store(k_sdpa_ptr + sdpa_base + (rot_half + offs_rot[None, :]), k2.to(out_ty), mask=mr)

        anchor_base = pid_g * stride_anchor_g
        ca1 = (
            tl.load(cos_anchor_ptr + anchor_base + offs_rot, mask=rot_valid, other=1.0)
            .to(out_ty)
            .to(tl.float32)[None, :]
        )
        ca2 = (
            tl.load(cos_anchor_ptr + anchor_base + (rot_half + offs_rot), mask=rot_valid, other=1.0)
            .to(out_ty)
            .to(tl.float32)[None, :]
        )
        sa1 = (
            tl.load(sin_anchor_ptr + anchor_base + offs_rot, mask=rot_valid, other=0.0)
            .to(out_ty)
            .to(tl.float32)[None, :]
        )
        sa2 = (
            tl.load(sin_anchor_ptr + anchor_base + (rot_half + offs_rot), mask=rot_valid, other=0.0)
            .to(out_ty)
            .to(tl.float32)[None, :]
        )
        tl.store(kr_grid_ptr + gr_base + offs_rot[None, :], (k1 * ca1 - k2 * sa1).to(out_ty), mask=mr)
        tl.store(kr_grid_ptr + gr_base + (rot_half + offs_rot[None, :]), (k2 * ca2 + k1 * sa2).to(out_ty), mask=mr)

        if has_pass:
            rot_dim = 2 * rot_half
            k_pass = (kp_raw * k_rstd).to(out_ty)
            tl.store(k_sdpa_ptr + sdpa_base + (rot_dim + offs_p[None, :]), k_pass, mask=mp)
            tl.store(kr_grid_ptr + gr_base + (rot_dim + offs_p[None, :]), k_pass, mask=mp)

    @triton.jit
    def _reg_box_gather_rope_kernel(
        kp_norm_ptr,
        vp_ptr,
        flat_box_idx_ptr,
        cos_tile_ptr,
        sin_tile_ptr,
        k_sdpa_ptr,
        v_sdpa_ptr,
        stride_kn_n,
        stride_kn_h,
        stride_vp_h,
        stride_vp_n,
        stride_cos_n,
        stride_ks_g,
        stride_ks_h,
        stride_ks_n,
        n_box,
        num_heads,
        block_b: tl.constexpr,
        head_dim: tl.constexpr,
        rot_half: tl.constexpr,
        rot_pow2: tl.constexpr,
        pass_dim: tl.constexpr,
        pass_pow2: tl.constexpr,
        has_pass: tl.constexpr,
    ):
        """Fuse local register-box gather, tile RoPE, and BHND SDPA packing into one launch."""
        pid_b = tl.program_id(0)
        pid_gh = tl.program_id(1)
        pid_g = pid_gh // num_heads
        pid_h = pid_gh % num_heads

        offs_b = pid_b * block_b + tl.arange(0, block_b)
        b_valid = offs_b < n_box
        idx = tl.load(flat_box_idx_ptr + pid_g * n_box + offs_b, mask=b_valid, other=0)

        offs_r = tl.arange(0, rot_pow2)
        r_valid = offs_r < rot_half
        mr = b_valid[:, None] & r_valid[None, :]

        out_ty = k_sdpa_ptr.dtype.element_ty
        base_kn = idx[:, None] * stride_kn_n + pid_h * stride_kn_h
        k1 = tl.load(kp_norm_ptr + base_kn + offs_r[None, :], mask=mr, other=0.0).to(tl.float32)
        k2 = tl.load(kp_norm_ptr + base_kn + (rot_half + offs_r[None, :]), mask=mr, other=0.0).to(tl.float32)

        base_cos = offs_b[:, None] * stride_cos_n
        c1 = tl.load(cos_tile_ptr + base_cos + offs_r[None, :], mask=mr, other=1.0).to(out_ty).to(tl.float32)
        c2 = (
            tl.load(cos_tile_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=1.0)
            .to(out_ty)
            .to(tl.float32)
        )
        s1 = tl.load(sin_tile_ptr + base_cos + offs_r[None, :], mask=mr, other=0.0).to(out_ty).to(tl.float32)
        s2 = (
            tl.load(sin_tile_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=0.0)
            .to(out_ty)
            .to(tl.float32)
        )

        base_out = pid_g * stride_ks_g + pid_h * stride_ks_h + offs_b[:, None] * stride_ks_n
        tl.store(k_sdpa_ptr + base_out + offs_r[None, :], (k1 * c1 - k2 * s1).to(out_ty), mask=mr)
        tl.store(k_sdpa_ptr + base_out + (rot_half + offs_r[None, :]), (k2 * c2 + k1 * s2).to(out_ty), mask=mr)

        if has_pass:
            offs_p = tl.arange(0, pass_pow2)
            p_valid = offs_p < pass_dim
            mp = b_valid[:, None] & p_valid[None, :]
            rot_dim = 2 * rot_half
            kp_val = tl.load(kp_norm_ptr + base_kn + (rot_dim + offs_p[None, :]), mask=mp, other=0.0)
            tl.store(k_sdpa_ptr + base_out + (rot_dim + offs_p[None, :]), kp_val, mask=mp)

        offs_d = tl.arange(0, head_dim)
        v_val = tl.load(
            vp_ptr + pid_h * stride_vp_h + idx[:, None] * stride_vp_n + offs_d[None, :],
            mask=b_valid[:, None],
            other=0.0,
        )
        tl.store(v_sdpa_ptr + base_out + offs_d[None, :], v_val, mask=b_valid[:, None])

    @triton.jit
    def _fused_scaled_res_rmsnorm_kernel(
        residual_ptr,
        branch_ptr,
        scale_ptr,
        norm_w_ptr,
        out_nx_ptr,
        stride_res_row,
        stride_br_row,
        stride_out_row,
        eps,
        hidden_size: tl.constexpr,
        block_n: tl.constexpr,
        has_branch: tl.constexpr,
        has_scale: tl.constexpr,
        has_norm: tl.constexpr,
        has_norm_w: tl.constexpr,
    ):
        """Fuse in-place scaled residual update (FP32) + weighted RMSNorm + FP16/BF16 cast."""
        row = tl.program_id(0)
        cols = tl.arange(0, block_n)
        mask = cols < hidden_size

        h = tl.load(residual_ptr + row * stride_res_row + cols, mask=mask, other=0.0).to(tl.float32)
        if has_branch:
            b = tl.load(branch_ptr + row * stride_br_row + cols, mask=mask, other=0.0).to(tl.float32)
            if has_scale:
                s = tl.load(scale_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                h = h + b * s
            else:
                h = h + b
            tl.store(residual_ptr + row * stride_res_row + cols, h.to(residual_ptr.dtype.element_ty), mask=mask)

        if has_norm:
            rstd = tl.rsqrt(tl.sum(h * h, axis=0) / hidden_size + eps)
            nx = h * rstd
            if has_norm_w:
                nw = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                nx = nx * nw
            tl.store(out_nx_ptr + row * stride_out_row + cols, nx.to(out_nx_ptr.dtype.element_ty), mask=mask)


def _try_fused_qkv_patch_prep(
    qkv: torch.Tensor,
    cos_full_2d: torch.Tensor,
    sin_full_2d: torch.Tensor,
    *,
    n_p: int,
    eps_q: float,
    eps_k: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused QK unit-RMSNorm + full 3D RoPE + BHND transpose for patch tokens."""
    if (
        not HAS_TRITON
        or not qkv.is_cuda
        or qkv.dtype not in (torch.float16, torch.bfloat16)
        or qkv.shape[0] != 1
        or qkv.stride(-1) != 1
    ):
        return None
    _, _, num_heads, three_d = qkv.shape
    head_dim = three_d // 3
    rot_dim = cos_full_2d.shape[-1]
    if head_dim not in (64, 128) or rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
        return None

    rot_half = rot_dim // 2
    rot_pow2 = 1 << (rot_half - 1).bit_length()
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    pass_pow2 = 1 << (pass_dim - 1).bit_length() if has_pass else 1

    qp_rot = torch.empty((1, num_heads, n_p, head_dim), device=qkv.device, dtype=qkv.dtype)
    kp_rot = torch.empty_like(qp_rot)
    vp = torch.empty_like(qp_rot)
    kp_norm = torch.empty((1, n_p, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)

    block_n = 16
    grid = (triton.cdiv(n_p, block_n), num_heads)
    _qkv_patch_qk_norm_rope_kernel[grid](
        qkv,
        cos_full_2d,
        sin_full_2d,
        qp_rot,
        kp_rot,
        vp,
        kp_norm,
        qkv.stride(1),
        qkv.stride(2),
        cos_full_2d.stride(0),
        qp_rot.stride(1),
        qp_rot.stride(2),
        kp_norm.stride(1),
        kp_norm.stride(2),
        n_p,
        eps_q,
        eps_k,
        block_n=block_n,
        head_dim=head_dim,
        rot_half=rot_half,
        rot_pow2=rot_pow2,
        pass_dim=pass_dim,
        pass_pow2=pass_pow2,
        has_pass=has_pass,
        num_warps=4,
    )
    return qp_rot, kp_rot, vp, kp_norm


def _try_fused_reg_prep(
    qkv: torch.Tensor,
    cos_anchor_2d: torch.Tensor,
    sin_anchor_2d: torch.Tensor,
    *,
    n_p: int,
    gh: int,
    gw: int,
    n_s: int,
    n_box: int,
    eps_q: float,
    eps_k: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse register Q/K unit-RMSNorm, anchor-RoPE grid pack, and unrotated SDPA tail fill."""
    if (
        not HAS_TRITON
        or not qkv.is_cuda
        or qkv.dtype not in (torch.float16, torch.bfloat16)
        or qkv.shape[0] != 1
        or qkv.stride(-1) != 1
        or n_s <= 0
        or n_s > _SUPPORTED_MAX_REGISTERS
    ):
        return None
    _, _, num_heads, three_d = qkv.shape
    head_dim = three_d // 3
    rot_dim = cos_anchor_2d.shape[-1]
    if head_dim not in (64, 128) or rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
        return None

    rot_half = rot_dim // 2
    rot_pow2 = 1 << (rot_half - 1).bit_length()
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    pass_pow2 = 1 << (pass_dim - 1).bit_length() if has_pass else 1

    n_g = gh * gw
    r_pow2 = max(2, 1 << (n_s - 1).bit_length())
    qkv_reg = qkv[0, n_p:]
    qr_sdpa = torch.empty((n_g, num_heads, n_s, head_dim), device=qkv.device, dtype=qkv.dtype)
    kr_grid = torch.empty((1, num_heads, gh, gw, n_s, head_dim), device=qkv.device, dtype=qkv.dtype)
    vr_grid = torch.empty_like(kr_grid)
    k_sdpa = torch.empty((n_g, num_heads, n_box + n_s, head_dim), device=qkv.device, dtype=qkv.dtype)
    v_sdpa = torch.empty_like(k_sdpa)

    kr_flat = kr_grid.view(num_heads, n_g, n_s, head_dim)
    vr_flat = vr_grid.view(num_heads, n_g, n_s, head_dim)
    _qkv_reg_norm_grid_kernel[(n_g, num_heads)](
        qkv_reg,
        cos_anchor_2d,
        sin_anchor_2d,
        qr_sdpa,
        kr_flat,
        vr_flat,
        k_sdpa,
        v_sdpa,
        qkv_reg.stride(0),
        qkv_reg.stride(1),
        cos_anchor_2d.stride(0),
        qr_sdpa.stride(0),
        qr_sdpa.stride(1),
        qr_sdpa.stride(2),
        kr_flat.stride(0),
        kr_flat.stride(1),
        kr_flat.stride(2),
        k_sdpa.stride(0),
        k_sdpa.stride(1),
        k_sdpa.stride(2),
        n_box,
        n_s,
        eps_q,
        eps_k,
        r_pow2=r_pow2,
        head_dim=head_dim,
        rot_half=rot_half,
        rot_pow2=rot_pow2,
        pass_dim=pass_dim,
        pass_pow2=pass_pow2,
        has_pass=has_pass,
        num_warps=2,
    )
    return qr_sdpa, kr_grid, vr_grid, k_sdpa, v_sdpa


def _try_fused_reg_box_gather_rope(
    kp_norm: torch.Tensor,
    vp: torch.Tensor,
    flat_box_idx: torch.Tensor,
    cos_tile_2d: torch.Tensor,
    sin_tile_2d: torch.Tensor,
    k_sdpa: torch.Tensor,
    v_sdpa: torch.Tensor,
    *,
    n_g: int,
    n_box: int,
) -> bool:
    """Fill the patch portion of ``k_sdpa`` and ``v_sdpa`` via one fused gather+RoPE kernel."""
    if (
        not HAS_TRITON
        or not kp_norm.is_cuda
        or kp_norm.dtype not in (torch.float16, torch.bfloat16)
        or kp_norm.shape[0] != 1
        or vp.shape[0] != 1
    ):
        return False
    _, num_heads, _, head_dim = vp.shape
    rot_dim = cos_tile_2d.shape[-1]
    if head_dim not in (64, 128) or rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
        return False

    rot_half = rot_dim // 2
    rot_pow2 = 1 << (rot_half - 1).bit_length()
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    pass_pow2 = 1 << (pass_dim - 1).bit_length() if has_pass else 1
    block_b = 32
    grid = (triton.cdiv(n_box, block_b), n_g * num_heads)
    _reg_box_gather_rope_kernel[grid](
        kp_norm,
        vp,
        flat_box_idx,
        cos_tile_2d,
        sin_tile_2d,
        k_sdpa,
        v_sdpa,
        kp_norm.stride(1),
        kp_norm.stride(2),
        vp.stride(1),
        vp.stride(2),
        cos_tile_2d.stride(0),
        k_sdpa.stride(0),
        k_sdpa.stride(1),
        k_sdpa.stride(2),
        n_box,
        num_heads,
        block_b=block_b,
        head_dim=head_dim,
        rot_half=rot_half,
        rot_pow2=rot_pow2,
        pass_dim=pass_dim,
        pass_pow2=pass_pow2,
        has_pass=has_pass,
        num_warps=4,
    )
    return True


def _try_fused_scaled_res_rmsnorm(
    residual: torch.Tensor,
    branch: torch.Tensor | None,
    scale: torch.Tensor | None,
    norm: nn.Module | None,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """In-place FP32 scaled residual add + fused RMSNorm + cast to ``out_dtype``."""
    if not HAS_TRITON or not residual.is_cuda or not residual.is_contiguous() or residual.ndim < 2:
        return None
    hidden_size = int(residual.shape[-1])
    if hidden_size <= 0 or hidden_size > 8192:
        return None
    if branch is not None and (
        not branch.is_cuda
        or branch.device != residual.device
        or not branch.is_contiguous()
        or branch.shape != residual.shape
    ):
        return None
    if scale is not None and (not scale.is_cuda or scale.device != residual.device or scale.numel() != hidden_size):
        return None
    if norm is not None and (not isinstance(norm, nn.RMSNorm) or tuple(norm.normalized_shape) != (hidden_size,)):
        return None

    res_2d = residual.reshape(-1, hidden_size)
    rows = res_2d.shape[0]
    br_2d = branch.reshape(rows, hidden_size) if branch is not None else res_2d
    scale_1d = scale.reshape(hidden_size).contiguous() if scale is not None else res_2d
    has_norm = norm is not None
    norm_w = getattr(norm, "weight", None) if has_norm else None
    if norm_w is not None and (not norm_w.is_cuda or norm_w.device != residual.device):
        return None
    has_norm_w = norm_w is not None
    norm_w_1d = norm_w.reshape(hidden_size).contiguous() if has_norm_w else res_2d
    eps = float(norm.eps) if (has_norm and norm.eps is not None) else torch.finfo(torch.float32).eps

    out_nx = torch.empty(residual.shape, device=residual.device, dtype=out_dtype) if has_norm else residual
    out_2d = out_nx.reshape(rows, hidden_size)
    block_n = triton.next_power_of_2(hidden_size)
    num_warps = 8 if block_n >= 2048 else 4
    _fused_scaled_res_rmsnorm_kernel[(rows,)](
        res_2d,
        br_2d,
        scale_1d,
        norm_w_1d,
        out_2d,
        res_2d.stride(0),
        br_2d.stride(0),
        out_2d.stride(0),
        eps,
        hidden_size=hidden_size,
        block_n=block_n,
        has_branch=branch is not None,
        has_scale=scale is not None,
        has_norm=has_norm,
        has_norm_w=has_norm_w,
        num_warps=num_warps,
    )
    return out_nx if has_norm else residual


def build_grid_anchors(
    h_lat: int,
    w_lat: int,
    grid_stride: int,
    *,
    tile_lat: int = _DEFAULT_TILE_LATENT,
    device: torch.device | str = "cpu",
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    """Compute evenly spaced ``tile_lat x tile_lat`` register anchor boxes inside ``(h_lat, w_lat)``."""

    def _axis_starts(length: int) -> list[int]:
        if length <= tile_lat:
            return [0]
        count = max(2, math.ceil((length - tile_lat) / grid_stride) + 1)
        return [int(round(i * (length - tile_lat) / (count - 1))) for i in range(count)]

    ys = _axis_starts(h_lat)
    xs = _axis_starts(w_lat)
    gy_centers = torch.tensor(
        [y + 0.5 * (min(y + tile_lat, h_lat) - y - 1) for y in ys],
        device=device,
        dtype=torch.float32,
    )
    gx_centers = torch.tensor(
        [x + 0.5 * (min(x + tile_lat, w_lat) - x - 1) for x in xs],
        device=device,
        dtype=torch.float32,
    )
    return ys, xs, gy_centers, gx_centers


def compute_split_halo_slices(
    axis_len: int,
    world_size: int,
    halo_lat: int,
) -> tuple[list[tuple[int, int]], int]:
    """Compute equal-length 1D latent slices for multi-GPU split-halo decode.

    Returns ``(slices, strip_len)`` where each ``(start, end)`` has exact
    length ``strip_len`` so ``dist.all_gather`` uses uniform tensor shapes across all
    ranks, while guaranteeing every adjacent seam has overlap ``>= halo_lat`` whenever
    ``strip_len < axis_len``.
    """
    if world_size <= 1:
        return [(0, axis_len)], axis_len
    strip_len = min(axis_len, math.ceil((axis_len + (world_size - 1) * halo_lat) / world_size))
    if strip_len <= 0:
        raise ValueError(f"invalid strip length for axis_len={axis_len}, world_size={world_size}")

    span = axis_len - strip_len
    slices: list[tuple[int, int]] = []
    for rank in range(world_size):
        start = (rank * span) // (world_size - 1)
        slices.append((start, start + strip_len))
    return slices, strip_len


def compute_split_halo_grid_2d(
    h_lat: int,
    w_lat: int,
    world_size: int,
    window_size: int,
    halo_lat: int,
) -> tuple[int, int, list[tuple[int, int]], list[tuple[int, int]]] | None:
    """Choose the minimum-redundancy 2D spatial grid ``(P_h, P_w)`` with ``P_h * P_w == world_size``.

    Supports arbitrary factorizable GPU counts (e.g., 2 -> 1x2/2x1, 4 -> 2x2, 8 -> 2x4/4x2)
    for both landscape and portrait aspect ratios while enforcing:
      1. Every split axis has local strip length ``>= window_size`` and ``< axis_len``.
      2. No triple-overlap across non-adjacent strips so sequential 2-way feather blending
         is exact on every seam.

    Returns ``(ph, pw, h_slices, w_slices)`` or ``None`` if no valid factorization exists.
    """
    if world_size <= 1:
        return 1, 1, [(0, h_lat)], [(0, w_lat)]

    best: tuple[tuple[int, int, int], int, int, list[tuple[int, int]], list[tuple[int, int]]] | None = None
    for ph in range(1, world_size + 1):
        if world_size % ph != 0:
            continue
        pw = world_size // ph
        h_slices, strip_h = compute_split_halo_slices(h_lat, ph, halo_lat)
        w_slices, strip_w = compute_split_halo_slices(w_lat, pw, halo_lat)
        if ph > 1 and (strip_h < window_size or strip_h >= h_lat):
            continue
        if pw > 1 and (strip_w < window_size or strip_w >= w_lat):
            continue
        if any(h_slices[i + 2][0] < h_slices[i][1] for i in range(ph - 2)):
            continue
        if any(w_slices[i + 2][0] < w_slices[i][1] for i in range(pw - 2)):
            continue
        score = (strip_h * strip_w, (ph - 1) + (pw - 1), abs(strip_h - strip_w))
        if best is None or score < best[0]:
            best = (score, ph, pw, h_slices, w_slices)

    if best is None:
        return None
    _, ph, pw, h_slices, w_slices = best
    return ph, pw, h_slices, w_slices


class _BlendFn(Protocol):
    def __call__(self, a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor: ...


def merge_split_halo_strips(
    strips: list[torch.Tensor],
    slices: list[tuple[int, int]],
    vae_ratio: int,
    blend_fn: _BlendFn,
    *,
    dim: int = -1,
) -> torch.Tensor:
    """Feather-blend 1D split decoded strips along ``dim`` (``-1`` for W, ``-2`` for H)."""
    if dim not in (-1, -2):
        raise ValueError(f"merge_split_halo_strips only supports dim=-1 or dim=-2, got {dim}")
    if len(strips) == 1:
        return strips[0]
    acc = strips[0]
    acc_end_lat = slices[0][1]
    for strip, (start_lat, end_lat) in zip(strips[1:], slices[1:]):
        ov_lat = acc_end_lat - start_lat
        if ov_lat <= 0:
            acc = torch.cat([acc, strip], dim=dim)
        else:
            ov_px = ov_lat * vae_ratio
            if dim == -1:
                blended = blend_fn(acc[..., -ov_px:], strip[..., :ov_px], ov_px, dim=-1)
                acc = torch.cat([acc[..., :-ov_px], blended, strip[..., ov_px:]], dim=-1)
            else:
                blended = blend_fn(acc[..., -ov_px:, :], strip[..., :ov_px, :], ov_px, dim=-2)
                acc = torch.cat([acc[..., :-ov_px, :], blended, strip[..., ov_px:, :]], dim=-2)
        acc_end_lat = end_lat
    return acc


def resolve_split_halo_error_sync(
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    explicit_error_group: dist.ProcessGroup | None = None,
) -> tuple[dist.ProcessGroup, torch.Tensor]:
    """Resolve the process group and pre-allocated status scalar for ``sync_stage_errors``."""
    expected_world = dist.get_world_size(group)
    error_group: dist.ProcessGroup | None = None
    if explicit_error_group is not None and dist.get_world_size(explicit_error_group) == expected_world:
        error_group = explicit_error_group
    else:
        backend = ""
        try:
            backend = str(dist.get_backend(group)).lower()
        except Exception:
            backend = ""
        if backend == "gloo":
            error_group = group
        else:
            try:
                from vllm_omni.diffusion.distributed.parallel_state import (
                    get_sp_group,
                    get_world_group,
                )

                for coord_fn in (get_world_group, get_sp_group):
                    try:
                        coord = coord_fn()
                    except Exception:
                        continue
                    cpu_group = getattr(coord, "cpu_group", None)
                    if (
                        getattr(coord, "device_group", None) is group
                        and cpu_group is not None
                        and dist.get_world_size(cpu_group) == expected_world
                    ):
                        error_group = cpu_group
                        break
            except Exception:
                pass

    if error_group is None:
        error_group = group

    error_backend = ""
    try:
        error_backend = str(dist.get_backend(error_group)).lower()
    except Exception:
        error_backend = ""
    status_device = torch.device("cpu") if error_backend == "gloo" else device
    return error_group, torch.zeros((), dtype=torch.int32, device=status_device)


def merge_split_halo_grid_2d(
    tiles: list[torch.Tensor],
    h_slices: list[tuple[int, int]],
    w_slices: list[tuple[int, int]],
    vae_ratio: int,
    blend_fn: _BlendFn,
) -> torch.Tensor:
    """Feather-blend a row-major ``(P_h x P_w)`` list of decoded tiles back to the full frame."""
    ph, pw = len(h_slices), len(w_slices)
    if len(tiles) != ph * pw:
        raise ValueError(f"expected {ph * pw} tiles for {ph}x{pw} grid, got {len(tiles)}")
    rows = [
        merge_split_halo_strips(tiles[row * pw : (row + 1) * pw], w_slices, vae_ratio, blend_fn, dim=-1)
        for row in range(ph)
    ]
    return merge_split_halo_strips(rows, h_slices, vae_ratio, blend_fn, dim=-2)


def _apply_rope_inline(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos_t = cos.to(x.dtype)
    sin_t = sin.to(x.dtype)
    rot_dim = cos_t.shape[-1]
    if rot_dim < x.shape[-1]:
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        x1, x2 = x_rot.chunk(2, dim=-1)
        x_rot = x_rot * cos_t + torch.cat((-x2, x1), dim=-1) * sin_t
        return torch.cat((x_rot, x_pass), dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos_t + torch.cat((-x2, x1), dim=-1) * sin_t


class _WinVAETransformerBlock(nn.Module):
    """Eager fused wrapper around one MiniMax-H3 ViT decoder transformer block."""

    def __init__(self, block: nn.Module, *, force_silu_and_mul: bool = False) -> None:
        super().__init__()
        self.block = block
        ff = getattr(block, "ff", None)
        w1 = getattr(ff, "w1", None)
        w2 = getattr(ff, "w2", None)
        is_gated_silu = force_silu_and_mul or (
            getattr(ff, "use_gated", False) and isinstance(getattr(ff, "act_fn", None), nn.SiLU)
        )
        self._use_silu_and_mul = bool(
            isinstance(ff, nn.Module)
            and is_gated_silu
            and isinstance(w1, nn.Linear)
            and isinstance(w2, nn.Linear)
            and w1.out_features == 2 * w2.in_features
        )
        self._silu_and_mul = SiluAndMul() if self._use_silu_and_mul else None
        attn = getattr(block, "attn", None)
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        self._unit_qk_norm = bool(
            isinstance(norm_q, nn.RMSNorm)
            and isinstance(norm_k, nn.RMSNorm)
            and norm_q.weight is None
            and norm_k.weight is None
        )

    def _run_attention(
        self,
        hidden: torch.Tensor,
        nx_in: torch.Tensor | None,
        cos_full: torch.Tensor,
        sin_full: torch.Tensor,
        cos_anchor: torch.Tensor,
        sin_anchor: torch.Tensor,
        cos_full_2d: torch.Tensor,
        sin_full_2d: torch.Tensor,
        cos_anchor_2d: torch.Tensor,
        sin_anchor_2d: torch.Tensor,
        cos_tile: torch.Tensor,
        sin_tile: torch.Tensor,
        cos_tile_2d: torch.Tensor,
        sin_tile_2d: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        flat_box_idx: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        n_p: int,
        gh: int,
        gw: int,
        n_s: int,
        win_w: int,
        bilinear: bool,
    ) -> torch.Tensor:
        batch_size = hidden.shape[0]
        n_g = gh * gw
        n_reg_total = n_g * n_s
        blk = self.block
        attn = blk.attn

        nx = nx_in if nx_in is not None else blk.norm1(hidden.float()).to(hidden.dtype)
        qkv = attn.to_qkv(nx).view(batch_size, n_p + n_reg_total, attn.heads, 3 * attn.dim_head)
        del nx

        eps_q = (
            float(attn.norm_q.eps)
            if (attn.norm_q is not None and attn.norm_q.eps is not None)
            else torch.finfo(torch.float32).eps
        )
        eps_k = (
            float(attn.norm_k.eps)
            if (attn.norm_k is not None and attn.norm_k.eps is not None)
            else torch.finfo(torch.float32).eps
        )
        fused_prep = None
        if self._unit_qk_norm:
            fused_prep = _try_fused_qkv_patch_prep(
                qkv,
                cos_full_2d,
                sin_full_2d,
                n_p=n_p,
                eps_q=eps_q,
                eps_k=eps_k,
            )

        if fused_prep is not None:
            qp_rot, kp_rot, vp, kp_n = fused_prep
            n_box = flat_box_idx.shape[0] // n_g
            reg_prep = _try_fused_reg_prep(
                qkv,
                cos_anchor_2d,
                sin_anchor_2d,
                n_p=n_p,
                gh=gh,
                gw=gw,
                n_s=n_s,
                n_box=n_box,
                eps_q=eps_q,
                eps_k=eps_k,
            )
            if reg_prep is not None:
                qr_sdpa, kr_grid, vr_grid, k_sdpa, v_sdpa = reg_prep
                box_ok = _try_fused_reg_box_gather_rope(
                    kp_n,
                    vp,
                    flat_box_idx,
                    cos_tile_2d,
                    sin_tile_2d,
                    k_sdpa,
                    v_sdpa,
                    n_g=n_g,
                    n_box=n_box,
                )
                if box_ok:
                    del qkv, kp_n
                    out_bnhd = torch.empty(
                        (batch_size, n_p + n_reg_total, attn.heads, attn.dim_head),
                        device=qp_rot.device,
                        dtype=qp_rot.dtype,
                    )
                    win3d_clamped_gridreg_attn_into(
                        qp_rot,
                        kp_rot,
                        vp,
                        kr_grid,
                        vr_grid,
                        gy_centers,
                        gx_centers,
                        out_bnhd[:, :n_p],
                        t_lat=t_lat,
                        h_lat=h_lat,
                        w_lat=w_lat,
                        win_w=win_w,
                        bilinear=bilinear,
                    )
                    del qp_rot, kp_rot, vp, kr_grid, vr_grid
                    out_g = F.scaled_dot_product_attention(qr_sdpa, k_sdpa, v_sdpa)
                    del qr_sdpa, k_sdpa, v_sdpa
                    out_bnhd[:, n_p:].copy_(
                        out_g.transpose(1, 2).reshape(batch_size, n_reg_total, attn.heads, attn.dim_head)
                    )
                    del out_g
                    return attn.to_out(out_bnhd.reshape(batch_size, n_p + n_reg_total, -1))
                del qr_sdpa, kr_grid, vr_grid, k_sdpa, v_sdpa
            del qp_rot, kp_rot, vp, kp_n

        q_raw, k_raw, v_all = torch.chunk(qkv, 3, dim=-1)
        q_n = attn.norm_q(q_raw.float()).to(q_raw.dtype) if attn.norm_q is not None else q_raw
        k_n = attn.norm_k(k_raw.float()).to(k_raw.dtype) if attn.norm_k is not None else k_raw

        qp_n, qr_n = q_n[:, :n_p], q_n[:, n_p:]
        kp_n, kr_n = k_n[:, :n_p], k_n[:, n_p:]
        vp_all, vr_all = v_all[:, :n_p], v_all[:, n_p:]

        qp_rot = _apply_rope_inline(qp_n, cos_full, sin_full).transpose(1, 2).contiguous()
        kp_rot = _apply_rope_inline(kp_n, cos_full, sin_full).transpose(1, 2).contiguous()
        vp = vp_all.transpose(1, 2).contiguous()

        kr_rot = _apply_rope_inline(
            kr_n.view(batch_size, n_g, n_s, attn.heads, attn.dim_head),
            cos_anchor.unsqueeze(2),
            sin_anchor.unsqueeze(2),
        )
        kr_grid = kr_rot.view(batch_size, gh, gw, n_s, attn.heads, attn.dim_head).permute(0, 4, 1, 2, 3, 5).contiguous()
        vr_grid = vr_all.view(batch_size, gh, gw, n_s, attn.heads, attn.dim_head).permute(0, 4, 1, 2, 3, 5).contiguous()

        out_p = win3d_clamped_gridreg_op(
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

        n_box = flat_box_idx.shape[0] // n_g
        kp_box = _apply_rope_inline(
            kp_n[:, flat_box_idx].view(batch_size * n_g, n_box, attn.heads, attn.dim_head),
            cos_tile,
            sin_tile,
        )
        vp_box = vp_all[:, flat_box_idx].view(batch_size * n_g, n_box, attn.heads, attn.dim_head)
        qr_g = qr_n.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
        kr_g = kr_n.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
        vr_g = vr_all.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
        out_g = F.scaled_dot_product_attention(
            qr_g.transpose(1, 2),
            torch.cat([kp_box, kr_g], dim=1).transpose(1, 2),
            torch.cat([vp_box, vr_g], dim=1).transpose(1, 2),
        )
        out_s = (
            out_g.view(batch_size, n_g, attn.heads, n_s, attn.dim_head)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch_size, attn.heads, n_reg_total, attn.dim_head)
        )

        out = torch.cat([out_p, out_s], dim=2)
        return attn.to_out(out.transpose(1, 2).reshape(batch_size, n_p + n_reg_total, -1))

    def _run_ffn(self, hidden: torch.Tensor, nx_in: torch.Tensor | None = None) -> torch.Tensor:
        blk = self.block
        nx = nx_in if nx_in is not None else blk.norm2(hidden.float()).to(hidden.dtype)
        if self._silu_and_mul is not None:
            w1_out = blk.ff.w1(nx)
            del nx
            if w1_out.is_cuda and w1_out.dtype in (torch.float16, torch.bfloat16):
                act = self._silu_and_mul(w1_out)
                del w1_out
                return blk.ff.w2(act)
            gate, up = w1_out.chunk(2, dim=-1)
            act_fn = getattr(blk.ff, "act_fn", F.silu)
            return blk.ff.w2(act_fn(gate) * up)
        return blk.ff(nx)

    def forward(
        self,
        hidden: torch.Tensor,
        cos_full: torch.Tensor,
        sin_full: torch.Tensor,
        cos_anchor: torch.Tensor,
        sin_anchor: torch.Tensor,
        cos_full_2d: torch.Tensor,
        sin_full_2d: torch.Tensor,
        cos_anchor_2d: torch.Tensor,
        sin_anchor_2d: torch.Tensor,
        cos_tile: torch.Tensor,
        sin_tile: torch.Tensor,
        cos_tile_2d: torch.Tensor,
        sin_tile_2d: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        flat_box_idx: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        n_p: int,
        gh: int,
        gw: int,
        n_s: int,
        win_w: int,
        bilinear: bool,
        nx_in: torch.Tensor | None = None,
        next_norm: nn.Module | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        blk = self.block
        a_out = self._run_attention(
            hidden,
            nx_in,
            cos_full,
            sin_full,
            cos_anchor,
            sin_anchor,
            cos_full_2d,
            sin_full_2d,
            cos_anchor_2d,
            sin_anchor_2d,
            cos_tile,
            sin_tile,
            cos_tile_2d,
            sin_tile_2d,
            gy_centers,
            gx_centers,
            flat_box_idx,
            t_lat,
            h_lat,
            w_lat,
            n_p,
            gh,
            gw,
            n_s,
            win_w,
            bilinear,
        )
        del nx_in
        use_scale = bool(getattr(blk, "use_scale", getattr(blk, "scale1", None) is not None))
        scale1 = getattr(blk, "scale1", None) if use_scale else None
        out_dt = compute_dtype if compute_dtype is not None else a_out.dtype

        nx2 = _try_fused_scaled_res_rmsnorm(hidden, a_out, scale1, blk.norm2, out_dtype=out_dt)
        if nx2 is None:
            if scale1 is not None:
                updated = try_scaled_residual_exact(hidden, a_out, scale1)
                if updated is not None:
                    hidden = updated
                else:
                    hidden.add_(a_out * scale1)
            else:
                hidden.add_(a_out)
        del a_out

        f_out = self._run_ffn(hidden, nx2)
        del nx2
        scale2 = getattr(blk, "scale2", None) if use_scale else None
        next_nx = _try_fused_scaled_res_rmsnorm(
            hidden,
            f_out,
            scale2,
            next_norm,
            out_dtype=out_dt,
        )
        if next_nx is not None:
            del f_out
            return hidden, (next_nx if next_norm is not None else None)

        if scale2 is not None:
            updated = try_scaled_residual_exact(hidden, f_out, scale2)
            if updated is not None:
                return updated, None
            hidden.add_(f_out * scale2)
            return hidden, None
        hidden.add_(f_out)
        return hidden, None


def _validate_vit3d_decoder_contract(klvae: nn.Module) -> bool:
    """Verify the checkpoint exposes the expected non-causal ViT3DDecoder layout."""
    if not getattr(klvae, "use_vit_decoder", False):
        return False
    if not isinstance(getattr(klvae, "post_quant_conv", None), nn.Module):
        return False
    decoder = getattr(klvae, "decoder", None)
    if not isinstance(decoder, nn.Module):
        return False
    if bool(getattr(decoder, "t_causal", False)) or bool(getattr(decoder, "spatial_parallel", False)):
        return False
    blocks = getattr(decoder, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        return False
    if not isinstance(getattr(decoder, "x_embedder", None), nn.Linear):
        return False
    if not isinstance(getattr(decoder, "proj_out", None), nn.Linear):
        return False
    if not callable(getattr(decoder, "pos_embed", None)):
        return False
    if not isinstance(getattr(decoder, "norm_out", None), nn.Module):
        return False
    num_reg = getattr(decoder, "num_register_tokens", None)
    if not isinstance(num_reg, int) or num_reg <= 0 or (1 + num_reg) > _SUPPORTED_MAX_REGISTERS:
        return False
    if not isinstance(getattr(decoder, "register_tokens", None), torch.Tensor):
        return False
    cfg = getattr(decoder, "config", None)
    if cfg is None or not isinstance(getattr(cfg, "patch_size", None), int):
        return False
    if not isinstance(getattr(cfg, "patch_size_t", None), int):
        return False
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        if attn is None or getattr(attn, "dim_head", None) != _SUPPORTED_HEAD_DIM:
            return False
        if not isinstance(getattr(attn, "heads", None), int):
            return False
        if not all(hasattr(attn, attr) for attr in ("to_qkv", "to_out", "norm_q", "norm_k")):
            return False
    return True


def _linear_with_weight_dtype(linear: nn.Linear, tensor: torch.Tensor) -> torch.Tensor:
    target_dtype = linear.weight.dtype
    out = linear(tensor.to(target_dtype))
    return out.to(tensor.dtype) if out.dtype != tensor.dtype else out


class _WinVAERunner:
    """State holder and cached geometry table for window-register MiniMax-H3 video VAE decode."""

    def __init__(
        self,
        klvae: nn.Module,
        reference_tiled_decode: Callable[..., torch.Tensor],
        config: WinVAEConfig,
    ) -> None:
        self.klvae = klvae
        self.reference_tiled_decode = reference_tiled_decode
        self.config = config
        self._blocks: list[_WinVAETransformerBlock] = [
            _WinVAETransformerBlock(blk) for blk in klvae.decoder.transformer_blocks
        ]
        self._geom_cache: dict[tuple[int, int, int, str, int | None], dict[str, Any]] = {}

    def clear_cache(self) -> None:
        self._geom_cache.clear()
        clear_sm90_triton_cache()

    def _get_geometry(
        self,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        device: torch.device,
    ) -> dict[str, Any]:
        key = (t_lat, h_lat, w_lat, device.type, device.index)
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached

        dec = self.klvae.decoder
        win_w = self.config.window_size
        tile_h = min(win_w, h_lat)
        tile_w = min(win_w, w_lat)
        ys, xs, gy_centers, gx_centers = build_grid_anchors(
            h_lat,
            w_lat,
            self.config.grid_stride,
            tile_lat=win_w,
            device=device,
        )
        gh, gw = len(ys), len(xs)

        dy = 2.0 / float(tile_h)
        dx = 2.0 / float(tile_w)
        ct = 2.0 * (torch.arange(0.5, t_lat, dtype=torch.float32, device=device) / t_lat) - 1.0
        cy_full = (torch.arange(0.5, h_lat, dtype=torch.float32, device=device) - h_lat / 2.0) * dy
        cx_full = (torch.arange(0.5, w_lat, dtype=torch.float32, device=device) - w_lat / 2.0) * dx
        ids_full = torch.stack(torch.meshgrid(ct, cy_full, cx_full, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0)
        cos_full, sin_full = dec.pos_embed(ids_full)

        cy_anchor = (gy_centers + 0.5 - h_lat / 2.0) * dy
        cx_anchor = (gx_centers + 0.5 - w_lat / 2.0) * dx
        gy_mesh, gx_mesh = torch.meshgrid(cy_anchor, cx_anchor, indexing="ij")
        ids_anchor = torch.stack([torch.zeros_like(gy_mesh), gy_mesh, gx_mesh], dim=-1).flatten(0, 1).unsqueeze(0)
        cos_anchor, sin_anchor = dec.pos_embed(ids_anchor)

        cy_t = 2.0 * (torch.arange(0.5, tile_h, dtype=torch.float32, device=device) / tile_h) - 1.0
        cx_t = 2.0 * (torch.arange(0.5, tile_w, dtype=torch.float32, device=device) / tile_w) - 1.0
        ids_tile = torch.stack(torch.meshgrid(ct, cy_t, cx_t, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0)
        cos_tile, sin_tile = dec.pos_embed(ids_tile)

        tt = torch.arange(t_lat, device=device)[:, None, None]
        box_idx_list = [
            (
                tt * (h_lat * w_lat)
                + torch.arange(y0_g, y0_g + tile_h, device=device)[None, :, None] * w_lat
                + torch.arange(x0_g, x0_g + tile_w, device=device)[None, None, :]
            ).reshape(-1)
            for y0_g in ys
            for x0_g in xs
        ]
        flat_box_idx = torch.stack(box_idx_list, dim=0).reshape(-1)

        cos_full = cos_full.contiguous()
        sin_full = sin_full.contiguous()
        cos_anchor = cos_anchor.contiguous()
        sin_anchor = sin_anchor.contiguous()
        cos_tile = cos_tile.contiguous()
        sin_tile = sin_tile.contiguous()

        n_p = t_lat * h_lat * w_lat
        n_g = gh * gw
        entry = {
            "gh": gh,
            "gw": gw,
            "gy_centers": gy_centers,
            "gx_centers": gx_centers,
            "cos_full": cos_full,
            "sin_full": sin_full,
            "cos_anchor": cos_anchor,
            "sin_anchor": sin_anchor,
            "cos_full_2d": cos_full.reshape(n_p, -1),
            "sin_full_2d": sin_full.reshape(n_p, -1),
            "cos_anchor_2d": cos_anchor.reshape(n_g, -1),
            "sin_anchor_2d": sin_anchor.reshape(n_g, -1),
            "cos_tile": cos_tile,
            "sin_tile": sin_tile,
            "cos_tile_2d": cos_tile.reshape(t_lat * tile_h * tile_w, -1),
            "sin_tile_2d": sin_tile.reshape(t_lat * tile_h * tile_w, -1),
            "flat_box_idx": flat_box_idx,
        }
        if len(self._geom_cache) >= 4:
            self._geom_cache.clear()
        self._geom_cache[key] = entry
        return entry

    def _decode_single_chunk(self, z_chunk: torch.Tensor) -> torch.Tensor:
        klvae = self.klvae
        dec = klvae.decoder
        x = klvae.post_quant_conv(z_chunk)
        batch_size, channels, t_lat, h_lat, w_lat = x.shape
        patch_size = int(dec.config.patch_size)
        patch_size_t = int(dec.config.patch_size_t)
        n_s = 1 + int(dec.num_register_tokens)

        hidden_p = x.permute(0, 2, 3, 4, 1).reshape(batch_size, t_lat * h_lat * w_lat, channels)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hidden_p = _linear_with_weight_dtype(dec.x_embedder, hidden_p)
        n_p = hidden_p.shape[1]

        geom = self._get_geometry(t_lat, h_lat, w_lat, x.device)
        gh, gw = geom["gh"], geom["gw"]
        n_g = gh * gw

        reg_tokens = dec.register_tokens.to(device=hidden_p.device, dtype=hidden_p.dtype).expand(batch_size, -1, -1)
        reg_one = torch.cat([reg_tokens, torch.zeros_like(hidden_p[:, 0:1, :])], dim=1)
        hidden = torch.cat([hidden_p, reg_one.repeat(1, n_g, 1)], dim=1)

        compute_dtype = (
            torch.get_autocast_dtype(hidden.device.type)
            if torch.is_autocast_enabled(hidden.device.type)
            else self._blocks[0].block.attn.to_qkv.weight.dtype
        )
        nx_in = _try_fused_scaled_res_rmsnorm(hidden, None, None, self._blocks[0].block.norm1, out_dtype=compute_dtype)
        n_blocks = len(self._blocks)
        for idx, blk in enumerate(self._blocks):
            next_norm = self._blocks[idx + 1].block.norm1 if (idx + 1 < n_blocks) else None
            hidden, nx_in = blk(
                hidden,
                geom["cos_full"],
                geom["sin_full"],
                geom["cos_anchor"],
                geom["sin_anchor"],
                geom["cos_full_2d"],
                geom["sin_full_2d"],
                geom["cos_anchor_2d"],
                geom["sin_anchor_2d"],
                geom["cos_tile"],
                geom["sin_tile"],
                geom["cos_tile_2d"],
                geom["sin_tile_2d"],
                geom["gy_centers"],
                geom["gx_centers"],
                geom["flat_box_idx"],
                t_lat,
                h_lat,
                w_lat,
                n_p,
                gh,
                gw,
                n_s,
                self.config.window_size,
                self.config.bilinear,
                nx_in=nx_in,
                next_norm=next_norm,
                compute_dtype=compute_dtype,
            )

        hidden = dec.norm_out(hidden.float()).to(hidden.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = _linear_with_weight_dtype(dec.proj_out, hidden[:, :n_p, :])

        out_ch = out.shape[-1] // (patch_size_t * patch_size * patch_size)
        decoded = (
            out.view(batch_size, t_lat, h_lat, w_lat, out_ch, patch_size_t, patch_size, patch_size)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .contiguous()
            .reshape(batch_size, out_ch, t_lat * patch_size_t, h_lat * patch_size, w_lat * patch_size)
        )
        if self.config.deblock_16px:
            decoded = deblock_patch_edges_2d(
                decoded,
                patch_size=patch_size,
                channel_scale_255=_resolve_channel_scale_255(klvae, out_ch),
            )
        return decoded

    def _parallel_state(self) -> tuple[int, int, Any]:
        if not bool(getattr(self.klvae, "parallel_tiling", False)):
            return 0, 1, None
        module_globals = getattr(self.reference_tiled_decode, "__globals__", {})
        get_state = module_globals.get("get_parallel_state")
        if not callable(get_state):
            return 0, 1, None
        state = get_state()
        sp_size = int(state.get("sp_size", 1))
        sp_rank = int(state.get("sp_rank", 0))
        group = state.get("sp_process_group")
        if sp_size <= 1 or group is None or not dist.is_initialized():
            return 0, 1, None
        return sp_rank, sp_size, group

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Drop-in replacement for ``klvae.tiled_decode(z)`` with conservative fallback."""
        dec = self.klvae.decoder
        fp32_without_autocast = (
            z.is_cuda and not torch.is_autocast_enabled(z.device.type) and dec.x_embedder.weight.dtype == torch.float32
        )
        if (
            self.klvae.training
            or z.ndim != 5
            or z.shape[0] != 1
            or not has_accelerated_win3d_attention_backend(
                z.device,
                allow_experimental_devices=self.config.experimental_devices,
            )
            or fp32_without_autocast
            or (z.shape[-2] <= self.config.window_size and z.shape[-1] <= self.config.window_size)
        ):
            return self.reference_tiled_decode(z)

        sp_rank, sp_size, group = self._parallel_state()
        if sp_size <= 1:
            return self._decode_single_chunk(z)

        h_lat, w_lat = int(z.shape[-2]), int(z.shape[-1])
        grid = compute_split_halo_grid_2d(h_lat, w_lat, sp_size, self.config.window_size, self.config.halo_lat)
        if grid is None:
            return self.reference_tiled_decode(z)

        _, pw, h_slices, w_slices = grid
        row_idx, col_idx = divmod(sp_rank, pw)
        h_start, h_end = h_slices[row_idx]
        w_start, w_end = w_slices[col_idx]
        error_group, error_status = resolve_split_halo_error_sync(group, z.device)
        local_dec: torch.Tensor | None = None
        gathered: list[torch.Tensor] | None = None
        with sync_stage_errors("MiniMax-H3 Video WinVAE split-halo", error_group, error_status):
            local_dec = self._decode_single_chunk(z[..., h_start:h_end, w_start:w_end].contiguous()).contiguous()
            gathered = [torch.empty_like(local_dec) for _ in range(sp_size)]
        assert local_dec is not None and gathered is not None
        dist.all_gather(gathered, local_dec, group=group)
        return merge_split_halo_grid_2d(gathered, h_slices, w_slices, int(self.klvae.vae_ratio), self.klvae.blend)


def install_h3_winvae(
    klvae: nn.Module,
    *,
    device: torch.device,
    config: WinVAEConfig | None = None,
) -> bool:
    """Install the opt-in shift-equivariant window-register decoder on ``klvae``."""
    if getattr(klvae, "_omni_h3_winvae_installed", False):
        return True
    cfg = config or WinVAEConfig()
    if not has_accelerated_win3d_attention_backend(
        device,
        allow_experimental_devices=cfg.experimental_devices,
    ):
        if has_accelerated_win3d_attention_backend(device, allow_experimental_devices=True):
            logger.warning(
                "Skipping MiniMax-H3 WinVAE decoder on unvalidated device %s "
                "(validated: NVIDIA SM80/SM90; set additional_config.video_vae_winvae_experimental_devices=True "
                "to opt into experimental triton_generic dispatch)",
                device,
            )
        return False
    if not _validate_vit3d_decoder_contract(klvae):
        logger.warning(
            "Skipping MiniMax-H3 WinVAE decoder: checkpoint %s does not match ViT3DDecoder contract",
            type(klvae).__name__,
        )
        return False

    reference_tiled_decode = klvae.tiled_decode
    runner = _WinVAERunner(
        klvae,
        reference_tiled_decode,
        cfg,
    )

    def _patched_tiled_decode(_self: nn.Module, z: torch.Tensor) -> torch.Tensor:
        return runner.decode(z)

    klvae._omni_reference_tiled_decode = reference_tiled_decode
    klvae._omni_winvae_runner = runner
    klvae.tiled_decode = MethodType(_patched_tiled_decode, klvae)
    klvae._omni_h3_winvae_installed = True
    backend = resolve_win3d_attention_backend(
        device,
        allow_experimental_devices=cfg.experimental_devices,
    )
    logger.info(
        "Installed MiniMax-H3 opt-in WinVAE decoder: "
        "window_size=%d grid_stride=%d bilinear=%s halo_lat=%d deblock_16px=%s device=%s attn_backend=%s",
        cfg.window_size,
        cfg.grid_stride,
        cfg.bilinear,
        cfg.halo_lat,
        cfg.deblock_16px,
        device,
        backend.name,
    )
    return True


__all__ = [
    "WinVAEConfig",
    "build_grid_anchors",
    "compute_split_halo_grid_2d",
    "compute_split_halo_slices",
    "deblock_patch_edges_2d",
    "install_h3_winvae",
    "merge_split_halo_grid_2d",
    "merge_split_halo_strips",
    "resolve_winvae_config",
    "win3d_clamped_gridreg_op",
    "win3d_clamped_gridreg_reference",
]
