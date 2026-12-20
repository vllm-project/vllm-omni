# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in persistent Triton-Ascend fusion kernels for MiniMax-H3-Image 2D-ViT VAE."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)

_DEFAULT_VAE_VIT_NPROGS = 40

if HAS_TRITON:

    @triton.jit
    def _vae_qkv_bnsd_persist_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        batch_size,
        seq_len: tl.constexpr,
        num_heads: tl.constexpr,
        eps: tl.constexpr,
        num_progs: tl.constexpr,
    ):
        """Fuse interleaved QKV split + QK FP32 RMSNorm + 2D RoPE -> BNSD output."""
        pid = tl.program_id(0)
        total = batch_size * seq_len
        rows_per_prog = (total + num_progs - 1) // num_progs
        r_start = pid * rows_per_prog
        r_end = tl.minimum(r_start + rows_per_prog, total)
        if r_start < r_end:
            c16 = tl.arange(0, 16)
            c32 = tl.arange(0, 32)
            c64 = tl.arange(0, 64)
            h16 = tl.arange(0, 16)
            for row in range(r_start, r_end):
                b = row // seq_len
                s = row - b * seq_len
                cos0 = tl.load(cos_ptr + s * 32 + c16).to(tl.float32)[None, :]
                cos1 = tl.load(cos_ptr + s * 32 + 16 + c16).to(tl.float32)[None, :]
                sin0 = tl.load(sin_ptr + s * 32 + c16).to(tl.float32)[None, :]
                sin1 = tl.load(sin_ptr + s * 32 + 16 + c16).to(tl.float32)[None, :]
                base_in = row * (num_heads * 192) + h16[:, None] * 192
                base_out = ((b * num_heads + h16[:, None]) * seq_len + s) * 64

                q0 = tl.load(qkv_ptr + base_in + c16[None, :]).to(tl.float32)
                q1 = tl.load(qkv_ptr + base_in + 16 + c16[None, :]).to(tl.float32)
                qp = tl.load(qkv_ptr + base_in + 32 + c32[None, :]).to(tl.float32)
                qrstd = tl.rsqrt(
                    (tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + tl.sum(qp * qp, axis=1)) / 64.0 + eps
                )[:, None]
                q0 = q0 * qrstd
                q1 = q1 * qrstd
                qp = qp * qrstd
                tl.store(q_out_ptr + base_out + c16[None, :], (q0 * cos0 - q1 * sin0).to(tl.bfloat16))
                tl.store(q_out_ptr + base_out + 16 + c16[None, :], (q1 * cos1 + q0 * sin1).to(tl.bfloat16))
                tl.store(q_out_ptr + base_out + 32 + c32[None, :], qp.to(tl.bfloat16))

                k0 = tl.load(qkv_ptr + base_in + 64 + c16[None, :]).to(tl.float32)
                k1 = tl.load(qkv_ptr + base_in + 80 + c16[None, :]).to(tl.float32)
                kp = tl.load(qkv_ptr + base_in + 96 + c32[None, :]).to(tl.float32)
                krstd = tl.rsqrt(
                    (tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + tl.sum(kp * kp, axis=1)) / 64.0 + eps
                )[:, None]
                k0 = k0 * krstd
                k1 = k1 * krstd
                kp = kp * krstd
                tl.store(k_out_ptr + base_out + c16[None, :], (k0 * cos0 - k1 * sin0).to(tl.bfloat16))
                tl.store(k_out_ptr + base_out + 16 + c16[None, :], (k1 * cos1 + k0 * sin1).to(tl.bfloat16))
                tl.store(k_out_ptr + base_out + 32 + c32[None, :], kp.to(tl.bfloat16))

                v = tl.load(qkv_ptr + base_in + 128 + c64[None, :])
                tl.store(v_out_ptr + base_out + c64[None, :], v)

    @triton.jit
    def _vae_scale_add_rmsnorm_kernel(
        res_out_ptr,
        norm_out_ptr,
        res_ptr,
        br_ptr,
        scale_ptr,
        norm_w_ptr,
        num_rows,
        dim: tl.constexpr,
        eps: tl.constexpr,
        num_progs: tl.constexpr,
    ):
        """Fuse ``(residual + branch * scale).bf16`` with the next sublayer's FP32 RMSNorm."""
        pid = tl.program_id(0)
        rows_per_prog = (num_rows + num_progs - 1) // num_progs
        r_start = pid * rows_per_prog
        r_end = tl.minimum(r_start + rows_per_prog, num_rows)
        if r_start < r_end:
            cols = tl.arange(0, dim)
            sc = tl.load(scale_ptr + cols).to(tl.float32)
            nw = tl.load(norm_w_ptr + cols).to(tl.float32)
            for r in range(r_start, r_end):
                off = r * dim + cols
                res = tl.load(res_ptr + off).to(tl.float32)
                br = tl.load(br_ptr + off).to(tl.float32)
                upd_bf = (res + br * sc).to(tl.bfloat16)
                tl.store(res_out_ptr + off, upd_bf)
                upd = upd_bf.to(tl.float32)
                rstd = tl.rsqrt(tl.sum(upd * upd, axis=0) / dim + eps)
                tl.store(norm_out_ptr + off, (upd * rstd * nw).to(tl.bfloat16))


def triton_vae_qkv_norm_rope_bnsd(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    eps: float,
    *,
    num_progs: int = _DEFAULT_VAE_VIT_NPROGS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """NPUGraph-safe persistent Triton QKV-Norm-RoPE -> BNSD kernel for H3 2D-ViT VAE."""
    if (
        not HAS_TRITON
        or qkv.device.type != "npu"
        or qkv.dtype != torch.bfloat16
        or qkv.ndim != 3
        or heads != 16
        or qkv.shape[2] != 3072
        or not qkv.is_contiguous()
        or cos.device != qkv.device
        or sin.device != qkv.device
        or not cos.is_contiguous()
        or not sin.is_contiguous()
        or cos.shape[-1] != 32
        or sin.shape[-1] != 32
        or cos.numel() != qkv.shape[1] * 32
        or sin.numel() != qkv.shape[1] * 32
    ):
        return None
    batch_size, seq_len, _ = int(qkv.shape[0]), int(qkv.shape[1]), int(qkv.shape[2])
    if batch_size == 0 or seq_len == 0:
        return None
    q = torch.empty((batch_size, heads, seq_len, 64), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    _vae_qkv_bnsd_persist_kernel[(num_progs,)](
        qkv, cos, sin, q, k, v, batch_size, seq_len, heads, float(eps), num_progs
    )
    return q, k, v


def triton_vae_scale_add_rmsnorm(
    residual: torch.Tensor,
    branch: torch.Tensor,
    scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    num_progs: int = _DEFAULT_VAE_VIT_NPROGS,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """NPUGraph-safe persistent Triton ``(residual + branch * scale) + RMSNorm`` kernel."""
    if (
        not HAS_TRITON
        or residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or branch.dtype != torch.bfloat16
        or residual.shape != branch.shape
        or residual.shape[-1] != 1024
        or residual.numel() == 0
        or scale.ndim != 1
        or scale.shape[0] != 1024
        or norm_weight.ndim != 1
        or norm_weight.shape[0] != 1024
        or not residual.is_contiguous()
        or not branch.is_contiguous()
        or not scale.is_contiguous()
        or not norm_weight.is_contiguous()
    ):
        return None
    num_rows = int(residual.numel() // 1024)
    res_out = torch.empty_like(residual)
    norm_out = torch.empty_like(residual)
    _vae_scale_add_rmsnorm_kernel[(num_progs,)](
        res_out, norm_out, residual, branch, scale, norm_weight, num_rows, 1024, float(eps), num_progs
    )
    return res_out, norm_out


def _run_fused_vit_blocks(
    blocks: nn.ModuleList,
    hidden: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    fp32_norm_fn: Any,
    *,
    num_progs: int = _DEFAULT_VAE_VIT_NPROGS,
) -> torch.Tensor | None:
    """Run all 2D-ViT decoder blocks fusing every inter-sublayer residual add + RMSNorm."""
    if not (len(blocks) > 0 and hidden.dtype == torch.bfloat16 and hidden.shape[-1] == 1024 and hidden.is_contiguous()):
        return None

    first_norm = blocks[0].norm1
    n1 = fp32_norm_fn(first_norm, hidden)
    for idx, blk in enumerate(blocks):
        attn_out = blk.attn(n1, rope)
        fused1 = triton_vae_scale_add_rmsnorm(
            hidden, attn_out, blk.scale1, blk.norm2.weight, float(blk.norm2.eps), num_progs=num_progs
        )
        if fused1 is not None:
            hidden, n2 = fused1
        else:
            hidden = hidden + attn_out * blk.scale1
            n2 = fp32_norm_fn(blk.norm2, hidden)
        ff_out = blk.ff(n2)
        if idx + 1 < len(blocks):
            nxt = blocks[idx + 1]
            fused2 = triton_vae_scale_add_rmsnorm(
                hidden, ff_out, blk.scale2, nxt.norm1.weight, float(nxt.norm1.eps), num_progs=num_progs
            )
            if fused2 is not None:
                hidden, n1 = fused2
            else:
                hidden = hidden + ff_out * blk.scale2
                n1 = fp32_norm_fn(nxt.norm1, hidden)
        else:
            hidden = hidden + ff_out * blk.scale2
    return hidden


def apply_minimax_h3_image_vae_kernels(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    """Install opt-in persistent Ascend Triton kernels + SwiGLU on MiniMax-H3-Image VAE."""
    additional = od_config.additional_config or {}
    enabled = additional.get("npu_vae_vit_fused", False)
    if type(enabled) is not bool:
        raise ValueError("npu_vae_vit_fused must be a bool")
    num_progs = additional.get("npu_vae_vit_num_progs", _DEFAULT_VAE_VIT_NPROGS)
    if type(num_progs) is not int or num_progs <= 0:
        raise ValueError("npu_vae_vit_num_progs must be a positive int")
    if not enabled:
        return

    from vllm_omni.diffusion.models.minimax_h3 import image_vae as image_vae_mod
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

    if not isinstance(model, MiniMaxH3ImagePipeline):
        return
    vae = getattr(model, "vae", None)
    decoder = getattr(vae, "decoder", None)
    if decoder is None or getattr(decoder, "_npu_vit_fused_installed", False):
        return

    for blk in decoder.transformer_blocks:
        attn = blk.attn
        orig_attn_forward = attn.forward

        def _fused_attn_forward(
            self: Any,
            x: torch.Tensor,
            rope: tuple[torch.Tensor, torch.Tensor],
            _orig: Any = orig_attn_forward,
        ) -> torch.Tensor:
            if x.device.type == "npu" and x.dtype == torch.bfloat16 and self.heads == 16 and self.dim_head == 64:
                qkv = self.to_qkv(x)
                cos, sin = rope
                fused = triton_vae_qkv_norm_rope_bnsd(
                    qkv, cos.contiguous(), sin.contiguous(), self.heads, float(self.norm_q.eps), num_progs=num_progs
                )
                if fused is not None:
                    q, k, v = fused
                    out = F.scaled_dot_product_attention(q, k, v)
                    return self.to_out(out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))
            return _orig(x, rope)

        attn.forward = MethodType(_fused_attn_forward, attn)

        ff = blk.ff
        orig_ff_forward = ff.forward

        def _fused_ff_forward(self: Any, x: torch.Tensor, _orig: Any = orig_ff_forward) -> torch.Tensor:
            if x.device.type == "npu":
                try:
                    import torch_npu

                    return self.w2(torch_npu.npu_swiglu(self.w1(x), dim=-1))
                except (ImportError, AttributeError):
                    pass
            return _orig(x)

        ff.forward = MethodType(_fused_ff_forward, ff)

    orig_decoder_forward = decoder.forward

    def _fused_decoder_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "npu":
            return orig_decoder_forward(x)
        batch, _, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        hidden = self._linear_no_autocast(self.x_embedder, tokens, tokens.dtype)
        num_patches = hidden.shape[1]
        suffix = [self.register_tokens.expand(batch, -1, -1), torch.zeros_like(hidden[:, :1])]
        hidden = torch.cat([hidden, *suffix], dim=1)
        ids = image_vae_mod._token_ids_2d(height, width, x.device, x.dtype)
        ids = torch.cat([ids, ids.new_zeros(1, hidden.shape[1] - num_patches, 2)], dim=1)
        rope_dtype = (
            torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else hidden.dtype
        )
        cos, sin = self.pos_embed(ids)
        rope = (cos.to(rope_dtype).contiguous(), sin.to(rope_dtype).contiguous())
        fused_hidden = _run_fused_vit_blocks(
            self.transformer_blocks, hidden, rope, image_vae_mod._fp32_norm, num_progs=num_progs
        )
        if fused_hidden is not None:
            hidden = fused_hidden
        else:
            for block in self.transformer_blocks:
                hidden = block(hidden, rope)
        hidden = self.norm_out(hidden)
        out = self._linear_no_autocast(self.proj_out, hidden, hidden.dtype)[:, :num_patches]
        patch = self.patch_size
        out = out.view(batch, height, width, -1, patch, patch).permute(0, 3, 1, 4, 2, 5)
        return out.reshape(batch, -1, height * patch, width * patch)

    decoder.forward = MethodType(_fused_decoder_forward, decoder)
    decoder._npu_vit_fused_installed = True
    logger.debug("Installed opt-in Ascend Triton 2D-ViT fusion kernels on MiniMax-H3-Image VAE (nprogs=%d)", num_progs)
