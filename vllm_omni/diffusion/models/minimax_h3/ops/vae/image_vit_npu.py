# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Ascend NPU fused Triton operators for the MiniMax-H3-Image 2D ViT VAE decoder.

The released ``MiniMaxH3ImageVAE`` decoder is a 24-layer 2D ViT (``dim=1024``,
``heads=16``, ``dim_head=64``, ``rope_dim=32``, ``eps=1e-5``) run over 256px
tiles under BF16 autocast with FP32 norms and FP32 2D RoPE bases. This module
provides opt-in, pure-BF16-IO Triton kernels that preserve exact FP32 norm/RoPE
reductions and intermediate BF16 rounding boundaries:

1. ``triton_vae_fp32_rms_norm``: Single-pass FP32 RMSNorm for BF16 activations,
   eliminating full-tensor ``x.float()`` HBM round-trips.
2. ``triton_vae_qkv_rmsnorm_2drope_bnsd``: Persistent-grid kernel fusing Q/K/V
   split from interleaved ``[B, S, H * 192]``, non-affine FP32 Q/K RMSNorm,
   32-dim half-split 2D RoPE, and contiguous ``BNSD`` layout output.
3. ``triton_vae_res_scale_rmsnorm``: Persistent-grid kernel fusing
   ``x + (branch * scale).to(bf16)`` with the next block's FP32 RMSNorm.
4. ``triton_vae_swiglu``: Persistent-grid BF16 SwiGLU matching the native
   ``F.silu(gate).mul_(up)`` BF16 intermediate rounding boundary.
5. ``install_h3_image_vae_npu_ops``: Contract-checked installer that routes
   ``_FeedForward`` through ``triton_vae_swiglu`` (falling back to
   ``torch_npu.npu_swiglu``) and caches 2D RoPE tables and FP32 norm weights
   with version-checked invalidation.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

_VAE_RMSNORM_DIMS = frozenset((64, 128, 256, 512, 768, 1024, 1152, 1280, 1536, 2048))
_DEFAULT_QKV_T_PER = 32
_DEFAULT_QKV_N_PROGS = 80
_DEFAULT_RES_T_PER = 12
_DEFAULT_RES_N_PROGS = 240
_DEFAULT_SWIGLU_BLOCK_R = 8
_DEFAULT_SWIGLU_BLOCK_D = 1024
_DEFAULT_SWIGLU_N_PROGS = 240
_MAX_ROPE_CACHE_ENTRIES = 16


if HAS_TRITON:

    @triton.jit(do_not_specialize=["n_rows"])
    def _vae_rmsnorm_1pass_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        n_rows,
        eps,
        stride_r,
        HAS_W: tl.constexpr,
        D: tl.constexpr,
        T_PER: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_offs = pid * T_PER + tl.arange(0, T_PER)
        rm = (t_offs < n_rows)[:, None]
        d_offs = tl.arange(0, D)
        offs = t_offs[:, None] * stride_r + d_offs[None, :]
        xf = tl.load(x_ptr + offs, mask=rm, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(xf * xf, axis=1) / D + eps)[:, None]
        if HAS_W:
            wf = tl.load(w_ptr + d_offs).to(tl.float32)[None, :]
            out = (xf * inv * wf).to(tl.bfloat16)
        else:
            out = (xf * inv).to(tl.bfloat16)
        tl.store(y_ptr + offs, out, mask=rm)

    @triton.jit(do_not_specialize=["B", "S"])
    def _vae_qkv_2a_persistent_tok_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        B,
        S,
        eps,
        stride_qkv_b,
        stride_qkv_s,
        stride_out_bh,
        stride_out_s,
        stride_rope_s,
        H: tl.constexpr,
        T_PER: tl.constexpr,
        N_PROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_sb = tl.cdiv(S, T_PER)
        total_bs = B * n_sb

        r0_offs = tl.arange(0, 16)[None, :]
        r1_offs = 16 + tl.arange(0, 16)[None, :]
        p_offs = 32 + tl.arange(0, 32)[None, :]
        d64_offs = tl.arange(0, 64)[None, :]

        for bs_idx in range(pid, total_bs, N_PROGS):
            b = bs_idx // n_sb
            sb = bs_idx - b * n_sb
            s_offs = sb * T_PER + tl.arange(0, T_PER)
            sm = (s_offs < S)[:, None]

            rope_base = s_offs[:, None] * stride_rope_s
            c0 = tl.load(cos_ptr + rope_base + r0_offs, mask=sm, other=0.0).to(tl.float32)
            c1 = tl.load(cos_ptr + rope_base + r1_offs, mask=sm, other=0.0).to(tl.float32)
            s0 = tl.load(sin_ptr + rope_base + r0_offs, mask=sm, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + rope_base + r1_offs, mask=sm, other=0.0).to(tl.float32)

            qkv_row = b * stride_qkv_b + s_offs[:, None] * stride_qkv_s
            out_row = s_offs[:, None] * stride_out_s
            for h in range(H):
                bh = b * H + h
                qkv_base = qkv_row + h * 192
                out_base = bh * stride_out_bh + out_row

                q0 = tl.load(qkv_ptr + qkv_base + r0_offs, mask=sm, other=0.0).to(tl.float32)
                q1 = tl.load(qkv_ptr + qkv_base + r1_offs, mask=sm, other=0.0).to(tl.float32)
                qp = tl.load(qkv_ptr + qkv_base + p_offs, mask=sm, other=0.0).to(tl.float32)
                inv_q = tl.rsqrt(
                    (tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(qp * qp, axis=1)) / 64.0 + eps
                )[:, None]
                # Match the native _fp32_norm -> BF16 -> _apply_rope rounding boundary:
                # rotated = t_rot * cos; rotated.add_(_rotate_half(t_rot) * sin).
                n0q = (q0 * inv_q).to(tl.bfloat16).to(tl.float32)
                n1q = (q1 * inv_q).to(tl.bfloat16).to(tl.float32)
                q_r0 = ((n0q * c0).to(tl.bfloat16).to(tl.float32) + ((-n1q) * s0).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                )
                q_r1 = ((n1q * c1).to(tl.bfloat16).to(tl.float32) + (n0q * s1).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                )
                tl.store(q_out_ptr + out_base + r0_offs, q_r0, mask=sm)
                tl.store(q_out_ptr + out_base + r1_offs, q_r1, mask=sm)
                tl.store(q_out_ptr + out_base + p_offs, (qp * inv_q).to(tl.bfloat16), mask=sm)

                k_base = qkv_base + 64
                k0 = tl.load(qkv_ptr + k_base + r0_offs, mask=sm, other=0.0).to(tl.float32)
                k1 = tl.load(qkv_ptr + k_base + r1_offs, mask=sm, other=0.0).to(tl.float32)
                kp = tl.load(qkv_ptr + k_base + p_offs, mask=sm, other=0.0).to(tl.float32)
                inv_k = tl.rsqrt(
                    (tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(kp * kp, axis=1)) / 64.0 + eps
                )[:, None]
                n0k = (k0 * inv_k).to(tl.bfloat16).to(tl.float32)
                n1k = (k1 * inv_k).to(tl.bfloat16).to(tl.float32)
                k_r0 = ((n0k * c0).to(tl.bfloat16).to(tl.float32) + ((-n1k) * s0).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                )
                k_r1 = ((n1k * c1).to(tl.bfloat16).to(tl.float32) + (n0k * s1).to(tl.bfloat16).to(tl.float32)).to(
                    tl.bfloat16
                )
                tl.store(k_out_ptr + out_base + r0_offs, k_r0, mask=sm)
                tl.store(k_out_ptr + out_base + r1_offs, k_r1, mask=sm)
                tl.store(k_out_ptr + out_base + p_offs, (kp * inv_k).to(tl.bfloat16), mask=sm)

                v_val = tl.load(qkv_ptr + qkv_base + 128 + d64_offs, mask=sm, other=0.0)
                tl.store(v_out_ptr + out_base + d64_offs, v_val, mask=sm)

    @triton.jit(do_not_specialize=["n_rows"])
    def _vae_res_scale_rmsnorm_persistent_kernel(
        x_ptr,
        br_ptr,
        sc_ptr,
        w_ptr,
        x_out_ptr,
        norm_out_ptr,
        n_rows,
        eps,
        D: tl.constexpr,
        T_PER: tl.constexpr,
        N_PROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_blocks = tl.cdiv(n_rows, T_PER)
        d_offs = tl.arange(0, D)
        scf = tl.load(sc_ptr + d_offs).to(tl.float32)[None, :]
        wf = tl.load(w_ptr + d_offs).to(tl.float32)[None, :]

        for blk in range(pid, n_blocks, N_PROGS):
            t_offs = blk * T_PER + tl.arange(0, T_PER)
            rm = (t_offs < n_rows)[:, None]
            offs = t_offs[:, None] * D + d_offs[None, :]
            xf = tl.load(x_ptr + offs, mask=rm, other=0.0).to(tl.float32)
            bf = tl.load(br_ptr + offs, mask=rm, other=0.0).to(tl.float32)
            # Match native BF16 rounding of (branch * scale) before residual add.
            scaled_bf = (bf * scf).to(tl.bfloat16).to(tl.float32)
            x_new_bf = (xf + scaled_bf).to(tl.bfloat16)
            tl.store(x_out_ptr + offs, x_new_bf, mask=rm)

            nx = x_new_bf.to(tl.float32)
            inv = tl.rsqrt(tl.sum(nx * nx, axis=1) / D + eps)[:, None]
            tl.store(norm_out_ptr + offs, (nx * inv * wf).to(tl.bfloat16), mask=rm)

    @triton.jit(do_not_specialize=["M"])
    def _vae_swiglu_persistent_kernel(
        gate_up_ptr,
        out_ptr,
        M,
        H_DIM: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N_PROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_d_blocks = H_DIM // BLOCK_D
        total_tasks = tl.cdiv(M, BLOCK_R) * n_d_blocks
        task = pid
        d_offs = tl.arange(0, BLOCK_D)
        while task < total_tasks:
            rb = task // n_d_blocks
            db = task - rb * n_d_blocks
            r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
            rmask = r_offs[:, None] < M
            col_offs = db * BLOCK_D + d_offs
            base = r_offs[:, None] * (2 * H_DIM) + col_offs[None, :]
            g = tl.load(gate_up_ptr + base, mask=rmask, other=0.0).to(tl.float32)
            u = tl.load(gate_up_ptr + base + H_DIM, mask=rmask, other=0.0).to(tl.float32)
            # Match F.silu(gate).mul_(up) BF16 intermediate rounding boundary.
            silu_bf = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
            out = (silu_bf * u).to(tl.bfloat16)
            tl.store(out_ptr + r_offs[:, None] * H_DIM + col_offs[None, :], out, mask=rmask)
            task += N_PROGS


def _runtime_allows_fused_ops() -> bool:
    return HAS_TRITON and not torch.is_grad_enabled() and not torch.compiler.is_compiling()


def triton_vae_fp32_rms_norm(
    x: torch.Tensor,
    weight_f32: torch.Tensor | None,
    eps: float,
) -> torch.Tensor | None:
    """Single-pass Triton FP32 RMSNorm for BF16 VAE activations, or ``None``."""
    if not _runtime_allows_fused_ops() or x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim < 1:
        return None
    d = int(x.shape[-1])
    if d not in _VAE_RMSNORM_DIMS:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    rows = xc.numel() // d
    if rows == 0:
        return torch.empty_like(xc)
    t_per = 16 if d <= 256 else 8
    grid = triton.cdiv(rows, t_per)
    if grid > 65535:
        return None
    has_w = weight_f32 is not None
    if has_w:
        if (
            weight_f32.ndim != 1
            or weight_f32.shape[0] != d
            or weight_f32.dtype != torch.float32
            or weight_f32.device != xc.device
        ):
            return None
        w_arg = weight_f32 if weight_f32.is_contiguous() else weight_f32.contiguous()
    else:
        w_arg = xc
    y = torch.empty_like(xc)
    _vae_rmsnorm_1pass_kernel[(grid,)](
        xc,
        w_arg,
        y,
        rows,
        float(eps),
        d,
        HAS_W=has_w,
        D=d,
        T_PER=t_per,
    )
    return y


def triton_vae_qkv_rmsnorm_2drope_bnsd(
    qkv: torch.Tensor,
    cos_2d: torch.Tensor,
    sin_2d: torch.Tensor,
    heads: int,
    eps: float,
    *,
    t_per: int = _DEFAULT_QKV_T_PER,
    n_progs: int = _DEFAULT_QKV_N_PROGS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused VAE QKV split + FP32 QK-RMSNorm + 32-dim 2D-RoPE -> contiguous BNSD."""
    if (
        not _runtime_allows_fused_ops()
        or heads <= 0
        or t_per <= 0
        or n_progs <= 0
        or qkv.device.type != "npu"
        or qkv.dtype != torch.bfloat16
        or qkv.ndim != 3
        or not qkv.is_contiguous()
        or not cos_2d.is_contiguous()
        or not sin_2d.is_contiguous()
        or not cos_2d.is_floating_point()
        or not sin_2d.is_floating_point()
        or cos_2d.device != qkv.device
        or sin_2d.device != qkv.device
    ):
        return None
    b_dim, s_dim, d_total = int(qkv.shape[0]), int(qkv.shape[1]), int(qkv.shape[2])
    if b_dim == 0 or s_dim == 0 or d_total != heads * 192:
        return None
    if cos_2d.shape != (s_dim, 32) or sin_2d.shape != (s_dim, 32):
        return None
    q_out = torch.empty((b_dim, heads, s_dim, 64), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((b_dim, heads, s_dim, 64), dtype=qkv.dtype, device=qkv.device)
    v_out = torch.empty((b_dim, heads, s_dim, 64), dtype=qkv.dtype, device=qkv.device)
    _vae_qkv_2a_persistent_tok_kernel[(n_progs,)](
        qkv,
        cos_2d,
        sin_2d,
        q_out,
        k_out,
        v_out,
        b_dim,
        s_dim,
        float(eps),
        qkv.stride(0),
        qkv.stride(1),
        q_out.stride(1),
        q_out.stride(2),
        cos_2d.stride(0),
        H=heads,
        T_PER=t_per,
        N_PROGS=n_progs,
    )
    return q_out, k_out, v_out


def triton_vae_res_scale_rmsnorm(
    x: torch.Tensor,
    branch: torch.Tensor,
    scale: torch.Tensor,
    w_f32: torch.Tensor,
    eps: float,
    *,
    t_per: int = _DEFAULT_RES_T_PER,
    n_progs: int = _DEFAULT_RES_N_PROGS,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused VAE ``x + (branch * scale).to(bf16)`` followed by FP32 RMSNorm."""
    if (
        not _runtime_allows_fused_ops()
        or t_per <= 0
        or n_progs <= 0
        or x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.shape != branch.shape
        or x.ndim < 1
        or not x.is_contiguous()
        or not branch.is_contiguous()
    ):
        return None
    d = int(x.shape[-1])
    if d not in _VAE_RMSNORM_DIMS or d > 1024:
        return None
    if (
        scale.shape != (d,)
        or scale.device != x.device
        or not scale.is_contiguous()
        or w_f32.shape != (d,)
        or w_f32.dtype != torch.float32
        or w_f32.device != x.device
        or not w_f32.is_contiguous()
    ):
        return None
    rows = x.numel() // d
    if rows == 0:
        return torch.empty_like(x), torch.empty_like(x)
    x_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    _vae_res_scale_rmsnorm_persistent_kernel[(n_progs,)](
        x,
        branch,
        scale,
        w_f32,
        x_out,
        norm_out,
        rows,
        float(eps),
        D=d,
        T_PER=t_per,
        N_PROGS=n_progs,
    )
    return x_out, norm_out


def triton_vae_swiglu(
    gate_up: torch.Tensor,
    *,
    block_r: int = _DEFAULT_SWIGLU_BLOCK_R,
    block_d: int = _DEFAULT_SWIGLU_BLOCK_D,
    n_progs: int = _DEFAULT_SWIGLU_N_PROGS,
) -> torch.Tensor | None:
    """Persistent-grid BF16 SwiGLU matching ``F.silu(gate).mul_(up)`` rounding."""
    if (
        not _runtime_allows_fused_ops()
        or block_r <= 0
        or block_d <= 0
        or n_progs <= 0
        or gate_up.device.type != "npu"
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim < 2
        or not gate_up.is_contiguous()
    ):
        return None
    last_dim = int(gate_up.shape[-1])
    if last_dim <= 0 or (last_dim % (2 * block_d)) != 0:
        return None
    h_dim = last_dim // 2
    rows = gate_up.numel() // last_dim
    out_shape = (*gate_up.shape[:-1], h_dim)
    if rows == 0:
        return torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    out = torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    _vae_swiglu_persistent_kernel[(n_progs,)](
        gate_up,
        out,
        rows,
        H_DIM=h_dim,
        BLOCK_R=block_r,
        BLOCK_D=block_d,
        N_PROGS=n_progs,
    )
    return out


def _validate_image_vit_decoder_contract(decoder: nn.Module) -> bool:
    """Return True iff ``decoder`` matches the fused kernel contract on every block."""
    required = (
        "pos_embed",
        "x_embedder",
        "register_tokens",
        "norm_out",
        "proj_out",
        "patch_size",
        "transformer_blocks",
    )
    if not all(hasattr(decoder, name) for name in required):
        return False
    if not callable(getattr(decoder, "_linear_no_autocast", None)):
        return False
    pos_embed = decoder.pos_embed
    if int(getattr(pos_embed, "dim", 0)) != 32 or not hasattr(pos_embed, "inv_freq"):
        return False
    blocks = decoder.transformer_blocks
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        return False
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        ff = getattr(blk, "ff", None)
        norm1 = getattr(blk, "norm1", None)
        norm2 = getattr(blk, "norm2", None)
        scale1 = getattr(blk, "scale1", None)
        scale2 = getattr(blk, "scale2", None)
        if attn is None or ff is None or norm1 is None or norm2 is None or scale1 is None or scale2 is None:
            return False
        if not (hasattr(attn, "to_qkv") and hasattr(attn, "to_out") and hasattr(ff, "w1") and hasattr(ff, "w2")):
            return False
        heads = int(getattr(attn, "heads", 0))
        dim_head = int(getattr(attn, "dim_head", 0))
        if heads <= 0 or dim_head != 64:
            return False
        dim = heads * 64
        if dim not in _VAE_RMSNORM_DIMS or dim > 1024:
            return False
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        if norm_q is None or norm_k is None:
            return False
        if getattr(norm_q, "weight", None) is not None or getattr(norm_k, "weight", None) is not None:
            return False
        if float(getattr(norm_q, "eps", -1.0)) != float(getattr(norm_k, "eps", -2.0)):
            return False
        w1 = getattr(norm1, "weight", None)
        w2 = getattr(norm2, "weight", None)
        if w1 is None or w2 is None or tuple(w1.shape) != (dim,) or tuple(w2.shape) != (dim,):
            return False
        if tuple(scale1.shape) != (dim,) or tuple(scale2.shape) != (dim,):
            return False
    return True


def _cache_signature(decoder: nn.Module) -> tuple[Any, ...]:
    inv_freq = decoder.pos_embed.inv_freq
    block_sigs = tuple(
        (
            int(b.norm1.weight.data_ptr()),
            int(b.norm1.weight._version),
            b.norm1.weight.dtype,
            int(b.norm2.weight.data_ptr()),
            int(b.norm2.weight._version),
            b.norm2.weight.dtype,
        )
        for b in decoder.transformer_blocks
    )
    return (
        (id(inv_freq), int(inv_freq.data_ptr()), int(inv_freq._version), inv_freq.dtype, inv_freq.device),
        block_sigs,
    )


def _make_npu_ff_forward(orig_forward: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    def fast_ff_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.device.type == "npu"
        ):
            gate_up = self.w1(x)
            act = triton_vae_swiglu(gate_up)
            if act is not None:
                return self.w2(act)
            try:
                import torch_npu
            except ImportError:
                return orig_forward(x)
            swiglu = getattr(torch_npu, "npu_swiglu", None)
            if callable(swiglu):
                return self.w2(swiglu(gate_up, dim=-1))
        return orig_forward(x)

    return fast_ff_forward


def install_h3_image_vae_npu_ops(vae: nn.Module) -> bool:
    """Install opt-in fused Triton operators on a ``MiniMaxH3ImageVAE`` decoder.

    Returns ``True`` when installed (or already installed), ``False`` when the
    decoder does not match the validated contract (leaving ``vae`` untouched).
    """
    decoder = getattr(vae, "decoder", None)
    if decoder is None or not _validate_image_vit_decoder_contract(decoder):
        logger.debug("Skipping MiniMax-H3-Image NPU VAE ViT ops: decoder contract mismatch.")
        return False
    if getattr(decoder, "_h3_image_vit_npu_ops_installed", False):
        return True

    from vllm_omni.diffusion.models.minimax_h3.image_vae import _token_ids_2d

    for blk in decoder.transformer_blocks:
        blk.ff.forward = MethodType(_make_npu_ff_forward(blk.ff.forward), blk.ff)

    orig_decoder_forward = decoder.forward

    def fast_vit_decoder_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not HAS_TRITON
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
        ):
            return orig_decoder_forward(x)

        blocks = self.transformer_blocks
        batch, _, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        hidden = self._linear_no_autocast(self.x_embedder, tokens, tokens.dtype)
        num_patches = hidden.shape[1]
        suffix = [self.register_tokens.expand(batch, -1, -1), torch.zeros_like(hidden[:, :1])]
        hidden = torch.cat([hidden, *suffix], dim=1)
        seq_len = int(hidden.shape[1])

        sig = _cache_signature(self)
        cache: dict[str, Any] | None = getattr(self, "_h3_vit_fuse_cache", None)
        if cache is None or cache.get("sig") != sig:
            cache = {
                "sig": sig,
                "rope_cache": OrderedDict(),
                "n1_ws": [b.norm1.weight.detach().float().contiguous() for b in blocks],
                "n1_eps": [float(b.norm1.eps) for b in blocks],
                "n2_ws": [b.norm2.weight.detach().float().contiguous() for b in blocks],
                "n2_eps": [float(b.norm2.eps) for b in blocks],
                "qk_eps": [float(b.attn.norm_q.eps) for b in blocks],
            }
            self._h3_vit_fuse_cache = cache

        rope_dtype = (
            torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else hidden.dtype
        )
        rk = (int(height), int(width), x.device, x.dtype, rope_dtype)
        rope_cache: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = cache["rope_cache"]
        rope = rope_cache.get(rk)
        if rope is None:
            ids = _token_ids_2d(height, width, x.device, x.dtype)
            ids = torch.cat([ids, ids.new_zeros(1, seq_len - num_patches, 2)], dim=1)
            cos_t, sin_t = self.pos_embed(ids)
            rope = (
                cos_t.to(rope_dtype).reshape(-1, cos_t.shape[-1]).contiguous(),
                sin_t.to(rope_dtype).reshape(-1, sin_t.shape[-1]).contiguous(),
            )
            if len(rope_cache) >= _MAX_ROPE_CACHE_ENTRIES:
                rope_cache.popitem(last=False)
            rope_cache[rk] = rope
        cos_2d, sin_2d = rope

        n1_ws = cache["n1_ws"]
        n1_eps = cache["n1_eps"]
        n2_ws = cache["n2_ws"]
        n2_eps = cache["n2_eps"]
        qk_eps = cache["qk_eps"]

        h_norm = triton_vae_fp32_rms_norm(hidden, n1_ws[0], n1_eps[0])
        if h_norm is None:
            return orig_decoder_forward(x)

        n_blks = len(blocks)
        for idx, blk in enumerate(blocks):
            attn = blk.attn
            qkv = attn.to_qkv(h_norm)
            qkv_out = triton_vae_qkv_rmsnorm_2drope_bnsd(qkv, cos_2d, sin_2d, int(attn.heads), qk_eps[idx])
            if qkv_out is None:
                return orig_decoder_forward(x)
            q, k, v = qkv_out
            aout = F.scaled_dot_product_attention(q, k, v)
            attn_out = attn.to_out(aout.transpose(1, 2).reshape(batch, seq_len, -1))
            res1 = triton_vae_res_scale_rmsnorm(hidden, attn_out, blk.scale1, n2_ws[idx], n2_eps[idx])
            if res1 is None:
                return orig_decoder_forward(x)
            hidden, h_norm2 = res1
            ff_out = blk.ff(h_norm2)
            if idx + 1 < n_blks:
                res2 = triton_vae_res_scale_rmsnorm(hidden, ff_out, blk.scale2, n1_ws[idx + 1], n1_eps[idx + 1])
                if res2 is None:
                    return orig_decoder_forward(x)
                hidden, h_norm = res2
            else:
                hidden = hidden + ff_out * blk.scale2

        hidden = self.norm_out(hidden)
        out = self._linear_no_autocast(self.proj_out, hidden, hidden.dtype)[:, :num_patches]
        patch = self.patch_size
        out = out.view(batch, height, width, -1, patch, patch).permute(0, 3, 1, 4, 2, 5)
        return out.reshape(batch, -1, height * patch, width * patch)

    decoder.forward = MethodType(fast_vit_decoder_forward, decoder)
    decoder._h3_image_vit_npu_ops_installed = True
    logger.info("Installed opt-in Ascend NPU fused Triton ops on MiniMax-H3-Image 2D ViT VAE decoder")
    return True


__all__ = [
    "install_h3_image_vae_npu_ops",
    "triton_vae_fp32_rms_norm",
    "triton_vae_qkv_rmsnorm_2drope_bnsd",
    "triton_vae_res_scale_rmsnorm",
    "triton_vae_swiglu",
]
