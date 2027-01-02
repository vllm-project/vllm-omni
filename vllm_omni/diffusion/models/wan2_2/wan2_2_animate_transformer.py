# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan-Animate-2 3D Diffusion Transformer with in-context driving-video KV caching.

Implements ``WanAnimate2Transformer3DModel`` matching the Diffusers checkpoint layout
of ``Wan-AI/Wan2.2-Animate-2-14B-Diffusers`` (``IncontextAttentionBlock`` with
``forward_ref`` / ``forward_gen``), plus three inference optimizations:
  1. Cache post-RoPE reference keys in ``forward_ref`` to avoid repeating RoPE every step.
  2. Reuse pre-allocated 128-aligned workspace buffers across layers/steps.
  3. Cache ``freqs`` / ``freqs_ref`` tables per device and reference offset.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.platforms import current_omni_platform

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask,
        flex_attention,
    )

    _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=False)
    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover
    create_block_mask = None
    flex_attention = None
    _HAS_FLEX_ATTENTION = False


def _score_mod_impl(
    score: torch.Tensor,
    b_idx: torch.Tensor,
    h_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    hw: int,
    log_scale: float,
) -> torch.Tensor:
    condition = (kv_idx >= hw) & (kv_idx < 2 * hw)
    return torch.where(condition, score + log_scale, score)


@lru_cache(maxsize=32)
def _get_score_mod(hw: int, log_scale: float):
    return partial(_score_mod_impl, hw=hw, log_scale=log_scale)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError(f"sinusoidal_embedding_1d dim must be even, got {dim}")
    half = dim // 2
    pos = position.to(torch.float64)
    freqs = torch.pow(10000.0, -torch.arange(half, device=pos.device, dtype=torch.float64) / half)
    sinusoid = torch.outer(pos, freqs)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def compute_rope_params(
    max_seq_len: int,
    dim: int,
    theta: float = 10000.0,
    offset: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError(f"RoPE dim must be even, got {dim}")
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float64) + offset
    inv_freq = 1.0 / torch.pow(theta, torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim)
    freqs = torch.outer(positions, inv_freq)
    return torch.polar(torch.ones_like(freqs), freqs)


def _split_wan_rope_freqs(
    freqs: torch.Tensor,
    half_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_hw = half_head_dim // 3
    c_t = half_head_dim - 2 * c_hw
    if freqs.size(1) != half_head_dim:
        raise ValueError(f"Expected RoPE frequency width {half_head_dim}, got {freqs.size(1)}")
    f_t, f_h, f_w = freqs.split([c_t, c_hw, c_hw], dim=1)
    return f_t, f_h, f_w


def apply_wan_rope(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    time_stride: int = 1,
) -> torch.Tensor:
    """Apply 3D factorized complex RoPE matching Wan-Animate-2."""
    n_heads = x.size(2)
    half_head_dim = x.size(3) // 2
    f_t, f_h, f_w = _split_wan_rope_freqs(freqs, half_head_dim)

    outputs: list[torch.Tensor] = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(seq_len, n_heads, half_head_dim, 2))
        freqs_i = torch.cat(
            [
                f_t[: f * time_stride : time_stride].view(f, 1, 1, -1).expand(f, h, w, -1),
                f_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                f_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, half_head_dim)
        x_rot = torch.view_as_real(x_i * freqs_i).flatten(2)
        if seq_len < x.size(1):
            x_rot = torch.cat([x_rot, x[i, seq_len:].to(x_rot.dtype)], dim=0)
        outputs.append(x_rot)
    return torch.stack(outputs, dim=0).to(x.dtype)


def apply_wan_rope_fp32(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    time_stride: int = 1,
) -> torch.Tensor:
    """Vectorized FP32 real-valued 3D RoPE avoiding sm_89 1/64-rate FP64 complex ops."""
    half_head_dim = x.size(3) // 2
    f_t, f_h, f_w = _split_wan_rope_freqs(freqs, half_head_dim)

    f, h, w = grid_sizes[0].tolist()
    seq_len = f * h * w
    freqs_3d = torch.cat(
        [
            f_t[: f * time_stride : time_stride].view(f, 1, 1, -1).expand(f, h, w, -1),
            f_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            f_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(1, seq_len, 1, half_head_dim)
    cos = freqs_3d.real.to(torch.float32)
    sin = freqs_3d.imag.to(torch.float32)

    x_valid = x[:, :seq_len].to(torch.float32)
    x_even = x_valid[..., 0::2]
    x_odd = x_valid[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    x_rot = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2).to(x.dtype)
    if seq_len < x.size(1):
        return torch.cat([x_rot, x[:, seq_len:]], dim=1)
    return x_rot


@dataclass
class WanAnimate2KVCache:
    """Per-request driving-video KV cache and reusable in-context attention workspace."""

    k_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    v_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    cross_kv_cache: dict[tuple[int, str], tuple[torch.Tensor, ...]] = field(default_factory=dict)
    k_is_post_rope: bool = False
    grid_sizes_ref: torch.Tensor | None = None
    _q_buf: torch.Tensor | None = None
    _k_buf: torch.Tensor | None = None
    _v_buf: torch.Tensor | None = None

    def get_workspace(
        self,
        batch_size: int,
        target_q_len: int,
        target_kv_len: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_shape = (batch_size, target_q_len, num_heads, head_dim)
        kv_shape = (batch_size, target_kv_len, num_heads, head_dim)
        if (
            self._q_buf is None
            or self._q_buf.shape != q_shape
            or self._q_buf.device != device
            or self._q_buf.dtype != dtype
        ):
            self._q_buf = torch.zeros(q_shape, device=device, dtype=dtype)
        else:
            self._q_buf.zero_()

        if (
            self._k_buf is None
            or self._k_buf.shape != kv_shape
            or self._k_buf.device != device
            or self._k_buf.dtype != dtype
        ):
            self._k_buf = torch.zeros(kv_shape, device=device, dtype=dtype)
            self._v_buf = torch.zeros(kv_shape, device=device, dtype=dtype)
        else:
            self._k_buf.zero_()
            assert self._v_buf is not None
            self._v_buf.zero_()

        assert self._v_buf is not None
        return self._q_buf, self._k_buf, self._v_buf

    def clear(self) -> None:
        self.k_cache.clear()
        self.v_cache.clear()
        self.cross_kv_cache.clear()
        self.grid_sizes_ref = None
        self._q_buf = None
        self._k_buf = None
        self._v_buf = None


class WanAnimate2RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class WanAnimate2SelfAttention(nn.Module):
    """Matches Diffusers keys: to_q, to_k, to_v, to_out.0, norm_q, norm_k."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])
        self.norm_q = WanAnimate2RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanAnimate2RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = x.shape
        q = self.norm_q(self.to_q(x)).view(b, s, self.num_heads, self.head_dim)
        k = self.norm_k(self.to_k(x)).view(b, s, self.num_heads, self.head_dim)
        v = self.to_v(x).view(b, s, self.num_heads, self.head_dim)
        return q, k, v

    def project_out(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_out[0](x.flatten(2))


class WanAnimate2CrossAttention(nn.Module):
    """Matches Diffusers keys: to_{q,k,v}, to_out.0, add_{k,v}_proj, norm_{q,k,added_k}."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qk_norm: bool = True,
        use_img_emb: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_img_emb = use_img_emb
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])
        self.norm_q = WanAnimate2RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanAnimate2RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        if use_img_emb:
            self.add_k_proj = nn.Linear(dim, dim)
            self.add_v_proj = nn.Linear(dim, dim)
            self.norm_added_k = WanAnimate2RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        img_context_len: int = 257,
        kv_cache: WanAnimate2KVCache | None = None,
        cache_key: tuple[int, str] | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.norm_q(self.to_q(x)).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)

        cached = kv_cache.cross_kv_cache.get(cache_key) if kv_cache is not None and cache_key is not None else None

        if self.use_img_emb and context.size(1) > img_context_len:
            if cached is not None and len(cached) == 4:
                k_txt, v_txt, k_img, v_img = cached
            else:
                ctx_img = context[:, :img_context_len]
                ctx_txt = context[:, img_context_len:]
                k_txt = self.norm_k(self.to_k(ctx_txt)).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
                v_txt = self.to_v(ctx_txt).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
                k_img = (
                    self.norm_added_k(self.add_k_proj(ctx_img))
                    .view(b, -1, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v_img = self.add_v_proj(ctx_img).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
                if kv_cache is not None and cache_key is not None:
                    kv_cache.cross_kv_cache[cache_key] = (k_txt, v_txt, k_img, v_img)
            out_txt = F.scaled_dot_product_attention(q, k_txt, v_txt)
            out_img = F.scaled_dot_product_attention(q, k_img, v_img)
            out = (out_txt + out_img).transpose(1, 2).contiguous()
        else:
            if cached is not None and len(cached) == 2:
                k, v = cached
            else:
                k = self.norm_k(self.to_k(context)).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
                v = self.to_v(context).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
                if kv_cache is not None and cache_key is not None:
                    kv_cache.cross_kv_cache[cache_key] = (k, v)
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()

        return self.to_out[0](out.flatten(2))


class WanAnimate2Block(nn.Module):
    """Single Incontext Attention block matching Diffusers ``blocks.{i}.*`` keys."""

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: bool = True,
        cross_attn_norm: bool = True,
        use_img_emb: bool = True,
        refer_stride: int = 1,
        log_scale: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.refer_stride = refer_stride
        self.log_scale = log_scale
        self._use_compiled_flex = True
        self._use_fp32_rope = True
        self._cache_cross_kv = True

        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.self_attn = WanAnimate2SelfAttention(dim, num_heads, qk_norm=qk_norm, eps=eps)
        self.norm3 = nn.LayerNorm(dim, eps=eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanAnimate2CrossAttention(dim, num_heads, qk_norm=qk_norm, use_img_emb=use_img_emb, eps=eps)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / (dim**0.5))

    def forward(self, *args: Any, method: str = "forward_gen", **kwargs: Any) -> torch.Tensor:
        return getattr(self, method)(*args, **kwargs)

    def _split_modulation(self, e: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self.modulation + e).chunk(6, dim=1)

    def _finish_cross_and_ffn(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        e_parts: tuple[torch.Tensor, ...],
        img_context_len: int,
        kv_cache: WanAnimate2KVCache | None = None,
        cache_key: tuple[int, str] | None = None,
    ) -> torch.Tensor:
        norm3_out = (
            F.layer_norm(x.float(), (self.dim,), self.norm3.weight.float(), self.norm3.bias.float(), self.norm3.eps).to(
                x.dtype
            )
            if isinstance(self.norm3, nn.LayerNorm)
            else x
        )
        x = x + self.cross_attn(norm3_out, context, img_context_len, kv_cache=kv_cache, cache_key=cache_key)
        ffn_in = self.norm2(x.float()) * (1.0 + e_parts[4].float()) + e_parts[3].float()
        y_ffn = self.ffn(ffn_in.to(x.dtype))
        return (x.float() + y_ffn.float() * e_parts[5].float()).to(x.dtype)

    def forward_ref(
        self,
        x_ref: torch.Tensor,
        layer_idx: int,
        kv_cache: WanAnimate2KVCache,
        context_ref: torch.Tensor,
        freqs_ref: torch.Tensor,
        grid_sizes_ref: torch.Tensor,
        e_ref: torch.Tensor,
        img_context_len: int = 257,
        cache_post_rope_k: bool = True,
    ) -> torch.Tensor:
        e_parts = self._split_modulation(e_ref)
        h_in = (self.norm1(x_ref.float()) * (1.0 + e_parts[1].float()) + e_parts[0].float()).to(x_ref.dtype)
        q_ref, k_ref, v_ref = self.self_attn.project_qkv(h_in)

        rope_fn = apply_wan_rope_fp32 if self._use_fp32_rope else apply_wan_rope
        q_ref_rope = rope_fn(q_ref, grid_sizes_ref, freqs_ref, self.refer_stride)
        k_ref_rope = rope_fn(k_ref, grid_sizes_ref, freqs_ref, self.refer_stride)

        if cache_post_rope_k:
            kv_cache.k_cache[layer_idx] = k_ref_rope
            kv_cache.k_is_post_rope = True
        else:
            kv_cache.k_cache[layer_idx] = k_ref
            kv_cache.k_is_post_rope = False
        kv_cache.v_cache[layer_idx] = v_ref

        attn_out = (
            F.scaled_dot_product_attention(
                q_ref_rope.transpose(1, 2),
                k_ref_rope.transpose(1, 2),
                v_ref.transpose(1, 2),
            )
            .transpose(1, 2)
            .contiguous()
        )

        y_ref = self.self_attn.project_out(attn_out)
        x_ref = (x_ref.float() + y_ref.float() * e_parts[2].float()).to(x_ref.dtype)
        return self._finish_cross_and_ffn(x_ref, context_ref, e_parts, img_context_len)

    def _run_incontext_attention(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        block_mask: Any,
        origin_latent_hw: int,
        q_limit: int,
        k_limit: int,
        q_total: int,
    ) -> torch.Tensor:
        """Run flex_attention with sm_89 64x64 tile guard or dense SDPA fallback."""
        if _HAS_FLEX_ATTENTION and block_mask is not None and q_in.is_cuda:
            score_mod = _get_score_mod(hw=origin_latent_hw, log_scale=self.log_scale)
            attn_fn = _COMPILED_FLEX_ATTENTION if self._use_compiled_flex else flex_attention
            kernel_opts = None
            if self._use_compiled_flex and current_omni_platform.is_cuda():
                smem_limit = torch.cuda.get_device_properties(q_in.device).shared_memory_per_block_optin
                if smem_limit < 110000:
                    kernel_opts = {"BLOCK_M": 64, "BLOCK_N": 64}
            out = attn_fn(
                q_in.transpose(1, 2),
                k_in.transpose(1, 2),
                v_in.transpose(1, 2),
                block_mask=block_mask,
                score_mod=score_mod,
                kernel_options=kernel_opts,
            )
            return out.transpose(1, 2).contiguous()

        q_t = q_in.transpose(1, 2)
        k_t = k_in.transpose(1, 2)
        v_t = v_in.transpose(1, 2)
        q_len = q_in.size(1)
        kv_len = k_in.size(1)
        q_idx = torch.arange(q_len, device=q_in.device)[:, None]
        kv_idx = torch.arange(kv_len, device=q_in.device)[None, :]

        q_valid = q_idx < q_limit
        is_base = kv_idx < q_limit
        q_frame = q_idx // origin_latent_hw
        is_first = kv_idx < q_total
        kv_frame_1 = kv_idx // origin_latent_hw
        kv_valid_1 = kv_idx < q_limit
        rel_kv = kv_idx - q_total
        kv_frame_2 = (rel_kv // origin_latent_hw) + 1
        kv_valid_2 = (rel_kv >= 0) & (rel_kv < k_limit)
        kv_frame = torch.where(is_first, kv_frame_1, kv_frame_2)
        kv_valid = torch.where(is_first, kv_valid_1, kv_valid_2)
        allowed = q_valid & (is_base | ((q_frame == kv_frame) & kv_valid))

        attn_bias = torch.full((q_len, kv_len), float("-inf"), device=q_in.device, dtype=torch.float32)
        attn_bias = attn_bias.masked_fill(allowed, 0.0)
        scale_region = allowed & (kv_idx >= origin_latent_hw) & (kv_idx < 2 * origin_latent_hw)
        attn_bias = torch.where(scale_region, attn_bias + self.log_scale, attn_bias)
        invalid_rows = ~q_valid.squeeze(1)
        if invalid_rows.any():
            attn_bias[invalid_rows, 0] = 0.0

        out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_bias.to(q_t.dtype))
        return out.transpose(1, 2).contiguous()

    def forward_gen(
        self,
        x: torch.Tensor,
        layer_idx: int,
        kv_cache: WanAnimate2KVCache,
        block_mask: Any,
        context: torch.Tensor,
        freqs: torch.Tensor,
        freqs_ref: torch.Tensor,
        grid_sizes: torch.Tensor,
        grid_sizes_ref: torch.Tensor,
        origin_len: int,
        origin_area: tuple[int, int],
        e: torch.Tensor,
        img_context_len: int = 257,
        reuse_workspace: bool = True,
        cross_cache_tag: str = "cond",
    ) -> torch.Tensor:
        origin_latent_f = origin_len // 4 + 1
        origin_latent_hw = (origin_area[0] * origin_area[1]) // 256
        origin_max_len = (origin_latent_f + 1) * origin_latent_hw
        origin_ref_max_len = origin_latent_f * origin_latent_hw

        f, h, w = grid_sizes[0].tolist()
        valid_len = f * h * w
        hw = h * w
        ref_f, ref_h, ref_w = grid_sizes_ref[0].tolist()
        ref_valid_len = ref_f * ref_h * ref_w
        ref_hw = ref_h * ref_w

        e_parts = self._split_modulation(e)
        h_in = (self.norm1(x.float()) * (1.0 + e_parts[1].float()) + e_parts[0].float()).to(x.dtype)
        q, k, v = self.self_attn.project_qkv(h_in)

        rope_fn = apply_wan_rope_fp32 if self._use_fp32_rope else apply_wan_rope
        q = rope_fn(q, grid_sizes, freqs)
        k = rope_fn(k, grid_sizes, freqs)

        k_ref = kv_cache.k_cache[layer_idx]
        v_ref = kv_cache.v_cache[layer_idx]
        if not kv_cache.k_is_post_rope:
            k_ref = rope_fn(k_ref, grid_sizes_ref, freqs_ref, self.refer_stride)

        b, _, n_heads, head_dim = q.shape
        target_q_len = math.ceil(origin_max_len / 128) * 128
        target_ref_len = math.ceil(origin_ref_max_len / 128) * 128
        target_kv_len = target_q_len + target_ref_len

        q_padding = q[:, valid_len:].clone()

        if reuse_workspace:
            q_in, k_in, v_in = kv_cache.get_workspace(
                b, target_q_len, target_kv_len, n_heads, head_dim, q.device, q.dtype
            )
        else:
            q_in = torch.zeros(b, target_q_len, n_heads, head_dim, device=q.device, dtype=q.dtype)
            k_in = torch.zeros(b, target_kv_len, n_heads, head_dim, device=q.device, dtype=q.dtype)
            v_in = torch.zeros(b, target_kv_len, n_heads, head_dim, device=q.device, dtype=q.dtype)

        q_in[:, : f * origin_latent_hw].view(b, f, origin_latent_hw, n_heads, head_dim)[:, :, :hw] = q[
            :, :valid_len
        ].view(b, f, hw, n_heads, head_dim)
        k_in[:, : f * origin_latent_hw].view(b, f, origin_latent_hw, n_heads, head_dim)[:, :, :hw] = k[
            :, :valid_len
        ].view(b, f, hw, n_heads, head_dim)
        v_in[:, : f * origin_latent_hw].view(b, f, origin_latent_hw, n_heads, head_dim)[:, :, :hw] = v[
            :, :valid_len
        ].view(b, f, hw, n_heads, head_dim)

        k_in[:, target_q_len : target_q_len + ref_f * origin_latent_hw].view(
            b, ref_f, origin_latent_hw, n_heads, head_dim
        )[:, :, :ref_hw] = k_ref[:, :ref_valid_len].view(b, ref_f, ref_hw, n_heads, head_dim)
        v_in[:, target_q_len : target_q_len + ref_f * origin_latent_hw].view(
            b, ref_f, origin_latent_hw, n_heads, head_dim
        )[:, :, :ref_hw] = v_ref[:, :ref_valid_len].view(b, ref_f, ref_hw, n_heads, head_dim)

        xout_full = self._run_incontext_attention(
            q_in,
            k_in,
            v_in,
            block_mask=block_mask,
            origin_latent_hw=origin_latent_hw,
            q_limit=origin_max_len,
            k_limit=origin_ref_max_len,
            q_total=target_q_len,
        )

        xout_valid = xout_full[:, : f * origin_latent_hw].view(b, f, origin_latent_hw, n_heads, head_dim)[:, :, :hw]
        xout = torch.cat([xout_valid.reshape(b, valid_len, n_heads, head_dim), q_padding], dim=1)

        y = self.self_attn.project_out(xout)
        x = (x.float() + y.float() * e_parts[2].float()).to(x.dtype)
        ck = (layer_idx, cross_cache_tag) if self._cache_cross_kv else None
        return self._finish_cross_and_ffn(x, context, e_parts, img_context_len, kv_cache=kv_cache, cache_key=ck)


class WanAnimate2Head(nn.Module):
    """Matches Diffusers keys: head.head.{weight,bias}, head.modulation."""

    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / (dim**0.5))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        h = self.norm(x.float()) * (1.0 + scale.float()) + shift.float()
        return self.head(h.to(x.dtype))


class WanAnimate2MLPProj(nn.Module):
    """Matches Diffusers keys: img_emb.proj.{0,1,3,4}.{weight,bias}."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        return self.proj(image_embeds)


class _UnsetType:
    pass


_UNSET = _UnsetType()


class WanAnimate2Transformer3DModel(nn.Module):
    _layerwise_offload_blocks_attrs: ClassVar[list[str]] = ["blocks"]
    _MAX_CACHE_ENTRIES: ClassVar[int] = 16

    """Wan-Animate-2 DiT compatible with Wan-AI/Wan2.2-Animate-2-14B-Diffusers."""

    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_len: int = 512,
        in_dim: int = 36,
        dim: int = 5120,
        ffn_dim: int = 13824,
        freq_dim: int = 256,
        text_dim: int = 4096,
        out_dim: int = 16,
        num_heads: int = 40,
        num_layers: int = 40,
        qk_norm: bool = True,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
        use_img_emb: bool = True,
        img_emb_dim: int = 1280,
        img_context_len: int = 257,
        refer_offset_t: int = 1,
        refer_offset_h: int = 0,
        refer_offset_w: int = -1,
        refer_stride: int = 1,
        log_scale: float = 0.0,
        slg_layer_idx: int | None = 9,
    ) -> None:
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.freq_dim = freq_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_img_emb = use_img_emb
        self.img_context_len = img_context_len
        self.refer_offset_t = refer_offset_t
        self.refer_offset_h = refer_offset_h
        self.refer_offset_w = refer_offset_w
        self.refer_stride = refer_stride
        self.log_scale = log_scale
        self.slg_layer_idx = slg_layer_idx

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )
        self.blocks = nn.ModuleList(
            [
                WanAnimate2Block(
                    dim=dim,
                    ffn_dim=ffn_dim,
                    num_heads=num_heads,
                    qk_norm=qk_norm,
                    cross_attn_norm=cross_attn_norm,
                    use_img_emb=use_img_emb,
                    refer_stride=refer_stride,
                    log_scale=log_scale,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = WanAnimate2Head(dim, out_dim, self.patch_size, eps=eps)
        if use_img_emb:
            self.img_emb = WanAnimate2MLPProj(img_emb_dim, dim)

        self._freqs_cache: OrderedDict[tuple[torch.device, int, int, int], torch.Tensor] = OrderedDict()
        self._block_mask_cache: OrderedDict[tuple[int, int, int, torch.device], Any] = OrderedDict()

    def _get_freqs(
        self,
        device: torch.device,
        offset_t: int = 0,
        offset_h: int = 0,
        offset_w: int = 0,
    ) -> torch.Tensor:
        key = (device, offset_t, offset_h, offset_w)
        if key in self._freqs_cache:
            self._freqs_cache.move_to_end(key)
            return self._freqs_cache[key]
        d = self.dim // self.num_heads
        freqs = torch.cat(
            [
                compute_rope_params(512, d - 4 * (d // 6), offset=offset_t, device=device),
                compute_rope_params(512, 2 * (d // 6), offset=offset_h, device=device),
                compute_rope_params(512, 2 * (d // 6), offset=offset_w, device=device),
            ],
            dim=1,
        )
        self._freqs_cache[key] = freqs
        while len(self._freqs_cache) > self._MAX_CACHE_ENTRIES:
            self._freqs_cache.popitem(last=False)
        return freqs

    def _resolve_ref_offsets(self, grid_sizes: torch.Tensor) -> tuple[int, int, int]:
        offset_t = self.refer_offset_t if self.refer_offset_t >= 0 else int(grid_sizes[0][0].item())
        offset_h = self.refer_offset_h if self.refer_offset_h >= 0 else int(grid_sizes[0][1].item())
        offset_w = self.refer_offset_w if self.refer_offset_w >= 0 else int(grid_sizes[0][2].item())
        return offset_t, offset_h, offset_w

    def _get_block_mask(self, origin_len: int, origin_area: tuple[int, int], device: torch.device) -> Any:
        if not (_HAS_FLEX_ATTENTION and device.type == "cuda"):
            return None
        key = (origin_len, origin_area[0], origin_area[1], device)
        if key in self._block_mask_cache:
            self._block_mask_cache.move_to_end(key)
            return self._block_mask_cache[key]
        origin_latent_f = origin_len // 4 + 1
        hw = (origin_area[0] * origin_area[1]) // 256
        q_limit = (origin_latent_f + 1) * hw
        k_limit = origin_latent_f * hw
        q_total = math.ceil(q_limit / 128) * 128
        k_extra = math.ceil(k_limit / 128) * 128

        def mask_mod(b, h, q_idx, kv_idx):
            q_valid = q_idx < q_limit
            is_base = kv_idx < q_limit
            q_frame = q_idx // hw
            is_first = kv_idx < q_total
            kv_frame_1 = kv_idx // hw
            kv_valid_1 = kv_idx < q_limit
            rel_kv = kv_idx - q_total
            kv_frame_2 = (rel_kv // hw) + 1
            kv_valid_2 = rel_kv < k_limit
            kv_frame = torch.where(is_first, kv_frame_1, kv_frame_2)
            kv_valid = torch.where(is_first, kv_valid_1, kv_valid_2)
            return q_valid & (is_base | ((q_frame == kv_frame) & kv_valid))

        block_mask = create_block_mask(
            mask_mod,
            B=None,
            H=None,
            Q_LEN=q_total,
            KV_LEN=q_total + k_extra,
            device=device,
        )
        self._block_mask_cache[key] = block_mask
        while len(self._block_mask_cache) > self._MAX_CACHE_ENTRIES:
            self._block_mask_cache.popitem(last=False)
        return block_mask

    def _encode_context(self, context: torch.Tensor, clip_fea: torch.Tensor | None) -> torch.Tensor:
        ctx = self.text_embedding(context)
        if self.use_img_emb and clip_fea is not None:
            ctx = torch.cat([self.img_emb(clip_fea), ctx], dim=1)
        return ctx

    def forward_ref(
        self,
        x_ref: torch.Tensor,
        grid_sizes: torch.Tensor,
        kv_cache: WanAnimate2KVCache,
        context_ref: torch.Tensor,
        t: torch.Tensor,
        clip_fea_ref: torch.Tensor | None = None,
        cache_post_rope_k: bool = True,
    ) -> WanAnimate2KVCache:
        """Populate driving-video KV cache once per request, keeping grid shape metadata on CPU."""
        device = x_ref.device
        x_emb = self.patch_embedding(x_ref)
        grid_sizes_ref = torch.tensor([list(x_emb.shape[2:]) for _ in range(x_emb.size(0))], dtype=torch.long)
        kv_cache.grid_sizes_ref = grid_sizes_ref
        tokens = x_emb.flatten(2).transpose(1, 2)

        offset_t, offset_h, offset_w = self._resolve_ref_offsets(grid_sizes)
        freqs_ref = self._get_freqs(device, offset_t, offset_h, offset_w)

        t_ref = sinusoidal_embedding_1d(self.freq_dim, t * 0 + 1).to(dtype=self.time_embedding[0].weight.dtype)
        e_ref = self.time_embedding(t_ref)
        e0_ref = self.time_projection(e_ref).unflatten(1, (6, self.dim))
        ctx_ref = self._encode_context(context_ref, clip_fea_ref)

        for idx, block in enumerate(self.blocks):
            tokens = block(
                tokens,
                method="forward_ref",
                layer_idx=idx,
                kv_cache=kv_cache,
                context_ref=ctx_ref,
                freqs_ref=freqs_ref,
                grid_sizes_ref=grid_sizes_ref,
                e_ref=e0_ref,
                img_context_len=self.img_context_len,
                cache_post_rope_k=cache_post_rope_k,
            )
        return kv_cache

    def forward_gen(
        self,
        x: torch.Tensor,
        kv_cache: WanAnimate2KVCache,
        context: torch.Tensor,
        t: torch.Tensor,
        origin_len: int,
        origin_area: tuple[int, int],
        clip_fea: torch.Tensor | None = None,
        is_uncondition: bool = False,
        reuse_workspace: bool = True,
        slg_layer_idx: int | None | _UnsetType = _UNSET,
    ) -> torch.Tensor:
        """Denoise one step using cached driving-video KV, keeping grid shape metadata on CPU."""
        if kv_cache.grid_sizes_ref is None:
            raise RuntimeError("forward_ref must be called before forward_gen")
        device = x.device
        x_emb = self.patch_embedding(x)
        grid_sizes = torch.tensor([list(x_emb.shape[2:]) for _ in range(x_emb.size(0))], dtype=torch.long)
        tokens = x_emb.flatten(2).transpose(1, 2)

        freqs = self._get_freqs(device, 0, 0, 0)
        offset_t, offset_h, offset_w = self._resolve_ref_offsets(grid_sizes)
        freqs_ref = self._get_freqs(device, offset_t, offset_h, offset_w)
        block_mask = self._get_block_mask(origin_len, origin_area, device)

        t_emb = sinusoidal_embedding_1d(self.freq_dim, t).to(dtype=self.time_embedding[0].weight.dtype)
        e = self.time_embedding(t_emb)
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        ctx = self._encode_context(context, clip_fea)

        active_slg_layer_idx = self.slg_layer_idx if isinstance(slg_layer_idx, _UnsetType) else slg_layer_idx
        for idx, block in enumerate(self.blocks):
            if is_uncondition and active_slg_layer_idx is not None and idx == active_slg_layer_idx:
                continue
            tokens = block(
                tokens,
                method="forward_gen",
                layer_idx=idx,
                kv_cache=kv_cache,
                block_mask=block_mask,
                context=ctx,
                freqs=freqs,
                freqs_ref=freqs_ref,
                grid_sizes=grid_sizes,
                grid_sizes_ref=kv_cache.grid_sizes_ref,
                origin_len=origin_len,
                origin_area=origin_area,
                e=e0,
                img_context_len=self.img_context_len,
                reuse_workspace=reuse_workspace,
                cross_cache_tag="uncond" if is_uncondition else "cond",
            )

        out = self.head(tokens, e)
        return self._unpatchify(out, grid_sizes)

    def _unpatchify(self, x: torch.Tensor, grid_sizes: torch.Tensor) -> torch.Tensor:
        pt, ph, pw = self.patch_size
        f, h, w = grid_sizes[0].tolist()
        b = x.size(0)
        x = x[:, : f * h * w].view(b, f, h, w, pt, ph, pw, self.out_dim)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return x.view(b, self.out_dim, f * pt, h * ph, w * pw)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load transformer parameters, rejecting unknown keys and shape mismatches."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        unknown: list[str] = []
        for name, tensor in weights:
            if name not in params:
                unknown.append(name)
                continue
            target = params[name]
            if target.shape != tensor.shape:
                raise ValueError(
                    f"Shape mismatch for weight {name!r}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
                )
            target.data.copy_(tensor.to(dtype=target.dtype))
            loaded.add(name)
        if unknown:
            raise ValueError(f"Unexpected WanAnimate2Transformer3DModel weight(s): {unknown[:10]}")
        return loaded
