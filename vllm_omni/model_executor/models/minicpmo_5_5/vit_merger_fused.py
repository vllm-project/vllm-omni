# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Triton & cuBLASLt kernels for uniform-grid MiniCPM-o 5.5 vision tower.

Accelerates batched (``B >= 2``) BF16/FP16 uniform-grid vision encoding on CUDA:
1. ``fused_vit_merger_uniform``:
   - Fused 2x2 window permute + ``layer_norm1`` (single HBM read).
   - 1-warp register-resident ``L=4`` window self-attention on packed QKV.
   - Fused residual add + 4-token mean downsample + ``pre_norm``.
   - cuBLASLt fused ``linear_1 + gelu_pytorch_tanh`` epilogue.
2. ``fused_vpm_encoder_layers``:
   - Fused residual add + ``LayerNorm`` across all ``Idefics2EncoderLayer``
     blocks (and optional ``post_layernorm``), eliminating 50+ separate
     residual-add / LayerNorm HBM round-trips per frame.
   - cuBLASLt fused ``fc1 + gelu_pytorch_tanh`` epilogue for unquantized TP=1
     ``Idefics2VisionMLP`` blocks.

``B == 1`` and all non-matching configurations fall back cleanly to stock PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeGuard

import torch
from torch import nn
from vllm import envs
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.models.idefics2_vision_model import (
    Idefics2EncoderLayer,
    Idefics2VisionAttention,
    Idefics2VisionMLP,
)
from vllm.model_executor.models.minicpmv4_6 import (
    MiniCPMV4_6ViTWindowAttentionMerger,
    MiniCPMV4_6ViTWindowAttentionSelfAttn,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

try:
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func as _flash_attn_varlen_func
except ImportError:
    _flash_attn_varlen_func = None

from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _win2x2_permute_ln1_kernel(
        hs_ptr,
        w_ptr,
        b_ptr,
        res_ptr,
        out_ptr,
        stride_b,
        stride_s,
        stride_d,
        n_win_per_img,
        nw,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        win = pid >> 2
        loc = pid & 3
        dw = loc & 1
        dh = loc >> 1
        bw = win // n_win_per_img
        rem = win % n_win_per_img
        ih = rem // nw
        iw = rem % nw
        w_full = nw * 2
        src_s = (ih * 2 + dh) * w_full + (iw * 2 + dw)

        offs = tl.arange(0, block_d).to(tl.int64)
        mask = offs < d_dim
        src_ptr = hs_ptr + bw * stride_b + src_s * stride_s + offs * stride_d
        x = tl.load(src_ptr, mask=mask, other=0.0)
        dst_off = pid * d_dim + offs
        tl.store(res_ptr + dst_off, x, mask=mask)

        xf = x.to(tl.float32)
        mean = tl.sum(xf, axis=0) / d_dim
        diff = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / d_dim
        inv = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (diff * inv * w + b).to(x.dtype)
        tl.store(out_ptr + dst_off, y, mask=mask)

    @triton.jit
    def _win4_attn_packed_qkv_kernel(
        qkv_ptr,
        out_ptr,
        stride_n,
        stride_l,
        stride_d,
        qkv_stride,
        out_stride_n,
        out_stride_l,
        scale,
        d_head: tl.constexpr,
        block_d: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, block_d).to(tl.int64)
        mask = offs < d_head

        h_off = h * d_head + offs
        stride_l = tl.full((), 0, tl.int64) + stride_l
        base = n * stride_n
        q_base = base + h_off * stride_d
        k_base = base + (qkv_stride + h_off) * stride_d
        v_base = base + (2 * qkv_stride + h_off) * stride_d

        q0_raw = tl.load(qkv_ptr + q_base + 0 * stride_l, mask=mask, other=0.0)
        out_dtype = q0_raw.dtype
        q0 = q0_raw.to(tl.float32)
        q1 = tl.load(qkv_ptr + q_base + 1 * stride_l, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(qkv_ptr + q_base + 2 * stride_l, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(qkv_ptr + q_base + 3 * stride_l, mask=mask, other=0.0).to(tl.float32)

        k0 = tl.load(qkv_ptr + k_base + 0 * stride_l, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(qkv_ptr + k_base + 1 * stride_l, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(qkv_ptr + k_base + 2 * stride_l, mask=mask, other=0.0).to(tl.float32)
        k3 = tl.load(qkv_ptr + k_base + 3 * stride_l, mask=mask, other=0.0).to(tl.float32)

        v0 = tl.load(qkv_ptr + v_base + 0 * stride_l, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(qkv_ptr + v_base + 1 * stride_l, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(qkv_ptr + v_base + 2 * stride_l, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(qkv_ptr + v_base + 3 * stride_l, mask=mask, other=0.0).to(tl.float32)

        out_base = n * out_stride_n + h_off

        # Query 0
        s0 = tl.sum(q0 * k0) * scale
        s1 = tl.sum(q0 * k1) * scale
        s2 = tl.sum(q0 * k2) * scale
        s3 = tl.sum(q0 * k3) * scale
        m = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
        p0 = tl.exp(s0 - m)
        p1 = tl.exp(s1 - m)
        p2 = tl.exp(s2 - m)
        p3 = tl.exp(s3 - m)
        inv = 1.0 / (p0 + p1 + p2 + p3)
        o0 = ((p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3) * inv).to(out_dtype)
        tl.store(out_ptr + out_base + 0 * out_stride_l, o0, mask=mask)

        # Query 1
        s0 = tl.sum(q1 * k0) * scale
        s1 = tl.sum(q1 * k1) * scale
        s2 = tl.sum(q1 * k2) * scale
        s3 = tl.sum(q1 * k3) * scale
        m = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
        p0 = tl.exp(s0 - m)
        p1 = tl.exp(s1 - m)
        p2 = tl.exp(s2 - m)
        p3 = tl.exp(s3 - m)
        inv = 1.0 / (p0 + p1 + p2 + p3)
        o1 = ((p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3) * inv).to(out_dtype)
        tl.store(out_ptr + out_base + 1 * out_stride_l, o1, mask=mask)

        # Query 2
        s0 = tl.sum(q2 * k0) * scale
        s1 = tl.sum(q2 * k1) * scale
        s2 = tl.sum(q2 * k2) * scale
        s3 = tl.sum(q2 * k3) * scale
        m = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
        p0 = tl.exp(s0 - m)
        p1 = tl.exp(s1 - m)
        p2 = tl.exp(s2 - m)
        p3 = tl.exp(s3 - m)
        inv = 1.0 / (p0 + p1 + p2 + p3)
        o2 = ((p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3) * inv).to(out_dtype)
        tl.store(out_ptr + out_base + 2 * out_stride_l, o2, mask=mask)

        # Query 3
        s0 = tl.sum(q3 * k0) * scale
        s1 = tl.sum(q3 * k1) * scale
        s2 = tl.sum(q3 * k2) * scale
        s3 = tl.sum(q3 * k3) * scale
        m = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
        p0 = tl.exp(s0 - m)
        p1 = tl.exp(s1 - m)
        p2 = tl.exp(s2 - m)
        p3 = tl.exp(s3 - m)
        inv = 1.0 / (p0 + p1 + p2 + p3)
        o3 = ((p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3) * inv).to(out_dtype)
        tl.store(out_ptr + out_base + 3 * out_stride_l, o3, mask=mask)

    @triton.jit
    def _win4_res_mean_prenorm_kernel(
        res_ptr,
        x_ptr,
        pw_ptr,
        pb_ptr,
        down_ptr,
        prenorm_out_ptr,
        x_stride_n,
        x_stride_l,
        x_stride_d,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, block_d).to(tl.int64)
        mask = offs < d_dim
        base = n * (4 * d_dim)
        x_stride_l = tl.full((), 0, tl.int64) + x_stride_l
        x_base = n * x_stride_n + offs * x_stride_d

        r0 = tl.load(res_ptr + base + 0 * d_dim + offs, mask=mask, other=0.0)
        x0 = tl.load(x_ptr + x_base + 0 * x_stride_l, mask=mask, other=0.0)
        y0_low = (r0 + x0).to(r0.dtype)
        y0 = y0_low.to(tl.float32)

        r1 = tl.load(res_ptr + base + 1 * d_dim + offs, mask=mask, other=0.0)
        x1 = tl.load(x_ptr + x_base + 1 * x_stride_l, mask=mask, other=0.0)
        y1 = (r1 + x1).to(r0.dtype).to(tl.float32)

        r2 = tl.load(res_ptr + base + 2 * d_dim + offs, mask=mask, other=0.0)
        x2 = tl.load(x_ptr + x_base + 2 * x_stride_l, mask=mask, other=0.0)
        y2 = (r2 + x2).to(r0.dtype).to(tl.float32)

        r3 = tl.load(res_ptr + base + 3 * d_dim + offs, mask=mask, other=0.0)
        x3 = tl.load(x_ptr + x_base + 3 * x_stride_l, mask=mask, other=0.0)
        y3 = (r3 + x3).to(r0.dtype).to(tl.float32)

        down = ((y0 + y1 + y2 + y3) * 0.25).to(r0.dtype)
        tl.store(down_ptr + n * d_dim + offs, down, mask=mask)

        inv_4d = 1.0 / (4.0 * d_dim)
        mean = (tl.sum(y0) + tl.sum(y1) + tl.sum(y2) + tl.sum(y3)) * inv_4d
        d0 = tl.where(mask, y0 - mean, 0.0)
        d1 = tl.where(mask, y1 - mean, 0.0)
        d2 = tl.where(mask, y2 - mean, 0.0)
        d3 = tl.where(mask, y3 - mean, 0.0)
        var = (tl.sum(d0 * d0) + tl.sum(d1 * d1) + tl.sum(d2 * d2) + tl.sum(d3 * d3)) * inv_4d
        inv = tl.rsqrt(var + eps)

        w0 = tl.load(pw_ptr + 0 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(pb_ptr + 0 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(prenorm_out_ptr + base + 0 * d_dim + offs, (d0 * inv * w0 + b0).to(r0.dtype), mask=mask)

        w1 = tl.load(pw_ptr + 1 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        b1 = tl.load(pb_ptr + 1 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(prenorm_out_ptr + base + 1 * d_dim + offs, (d1 * inv * w1 + b1).to(r0.dtype), mask=mask)

        w2 = tl.load(pw_ptr + 2 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(pb_ptr + 2 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(prenorm_out_ptr + base + 2 * d_dim + offs, (d2 * inv * w2 + b2).to(r0.dtype), mask=mask)

        w3 = tl.load(pw_ptr + 3 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        b3 = tl.load(pb_ptr + 3 * d_dim + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(prenorm_out_ptr + base + 3 * d_dim + offs, (d3 * inv * w3 + b3).to(r0.dtype), mask=mask)

    @triton.jit
    def _fused_add_layernorm_kernel(
        res_ptr,
        add_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        n_rows,
        d_dim: tl.constexpr,
        block_d: tl.constexpr,
        eps: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, block_d).to(tl.int64)
        mask = offs < d_dim
        base = row * d_dim + offs
        r = tl.load(res_ptr + base, mask=mask, other=0.0)
        a = tl.load(add_ptr + base, mask=mask, other=0.0)
        h = (r.to(tl.float32) + a.to(tl.float32)).to(r.dtype)
        tl.store(res_ptr + base, h, mask=mask)
        hf = h.to(tl.float32)
        mean = tl.sum(hf, axis=0) / d_dim
        diff = tl.where(mask, hf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / d_dim
        inv = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (diff * inv * w + b).to(r.dtype)
        tl.store(out_ptr + base, y, mask=mask)


_MAX_GRID_X = (1 << 31) - 1


def _can_fuse_input(x: torch.Tensor) -> bool:
    """Limit raw Triton launches to uninstrumented, uniform CUDA inference."""
    if not HAS_TRITON or not x.is_cuda or x.ndim != 3 or torch.version.cuda is None:
        return False
    batch, length, dim = x.shape
    hooks = nn.modules.module
    return (
        batch >= 2
        and 0 < batch * length <= _MAX_GRID_X
        and 0 < dim <= 2048
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.layout == torch.strided
        and not x.is_neg()
        and min(x.stride()) >= 0
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not hooks._global_forward_hooks
        and not hooks._global_forward_pre_hooks
        and not hooks._global_backward_hooks
        and not hooks._global_backward_pre_hooks
        and not envs.VLLM_BATCH_INVARIANT
        and hasattr(torch, "_addmm_activation")
    )


def _plain_eval_tree(module: nn.Module) -> bool:
    """Reject overrides and hooks that could observe bypassed calls or reused buffers."""
    return all(
        not child.training
        and "forward" not in vars(child)
        and child._compiled_call_impl is None
        and not child._forward_hooks
        and not child._forward_pre_hooks
        and not child._backward_hooks
        and not child._backward_pre_hooks
        and not nn.utils.parametrize.is_parametrized(child)
        for child in module.modules()
    )


def _matches(tensor: object, shape: tuple[int, ...], ref: torch.Tensor) -> TypeGuard[torch.Tensor]:
    """Check every externally produced tensor before indexing its storage."""
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.shape == shape
        and tensor.device == ref.device
        and tensor.dtype == ref.dtype
        and tensor.layout == torch.strided
        and not tensor.is_neg()
        and min(tensor.stride()) >= 0
    )


def _standard_norm(norm: nn.Module, dim: int, ref: torch.Tensor) -> TypeGuard[nn.LayerNorm]:
    if type(norm) is not nn.LayerNorm or not norm.elementwise_affine or norm.normalized_shape != (dim,):
        return False
    weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
    return (
        _matches(weight, (dim,), ref)
        and _matches(bias, (dim,), ref)
        and weight.is_contiguous()
        and bias.is_contiguous()
    )


def _standard_projection(proj: nn.Module, cls: type[nn.Module]) -> bool:
    return (
        type(proj) is cls
        and type(getattr(proj, "quant_method", None)) is UnquantizedLinearMethod
        and "apply" not in vars(proj.quant_method)
        and getattr(proj, "tp_size", None) == 1
        and getattr(proj, "return_bias", False)
        and not getattr(proj, "skip_bias_add", True)
        and (cls is RowParallelLinear or not getattr(proj, "gather_output", True))
        and getattr(proj, "bias", None) is not None
    )


def _standard_fc1(fc1: nn.Module, in_dim: int, ref: torch.Tensor) -> bool:
    weight, bias = getattr(fc1, "weight", None), getattr(fc1, "bias", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and weight.shape[0] > 0
        and _matches(weight, (weight.shape[0], in_dim), ref)
        and _matches(bias, (weight.shape[0],), ref)
        and weight.is_contiguous()
        and bias.is_contiguous()
    )


def _standard_attention(attn: nn.Module, cls: type[nn.Module], dim: int) -> bool:
    """Only the unsharded, unquantized, unmasked stock attention contract is supported."""
    if type(attn) is not cls or type(attn.attn) is not MMEncoderAttention:
        return False
    inner = attn.attn
    heads, head_dim = attn.num_heads_per_partition, attn.head_dim
    return (
        type(heads) is int
        and type(head_dim) is int
        and heads > 0
        and 0 < head_dim <= 128
        and heads * head_dim == dim
        and inner.num_heads == inner.num_kv_heads == heads
        and inner.head_size == head_dim
        and inner.scale == attn.scale == head_dim**-0.5
        and not inner.fp8_enabled
        and getattr(attn, "dropout", 0.0) == 0.0
        and _standard_projection(attn.qkv_proj, QKVParallelLinear)
        and _standard_projection(attn.out_proj, RowParallelLinear)
    )


def fused_vit_merger_uniform(
    vit_merger: nn.Module,
    hidden_states: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor | None:
    """Fuse eligible stock 2x2 window mergers, returning None for the uniform PyTorch fallback."""
    if not _can_fuse_input(hidden_states) or type(vit_merger) is not MiniCPMV4_6ViTWindowAttentionMerger:
        return None
    batch_size, seq_len, dim = hidden_states.shape
    if vit_merger.window_kernel_size != (2, 2) or h <= 0 or w <= 0 or (h & 1) or (w & 1) or seq_len < h * w:
        return None
    layer_norm1, pre_norm = vit_merger.layer_norm1, vit_merger.pre_norm
    self_attn = vit_merger.self_attn
    linear_1, act, linear_2 = vit_merger.linear_1, vit_merger.act, vit_merger.linear_2
    if not (
        _plain_eval_tree(vit_merger)
        and _standard_norm(layer_norm1, dim, hidden_states)
        and _standard_norm(pre_norm, 4 * dim, hidden_states)
        and _standard_attention(self_attn, MiniCPMV4_6ViTWindowAttentionSelfAttn, dim)
        and type(linear_1) is nn.Linear
        and _standard_fc1(linear_1, 4 * dim, hidden_states)
        and type(act) is nn.GELU
        and type(linear_2) is nn.Linear
    ):
        return None

    device, dtype = hidden_states.device, hidden_states.dtype
    num_heads, head_dim = self_attn.num_heads_per_partition, self_attn.head_dim
    nh, nw = h // 2, w // 2
    n_win = batch_size * nh * nw
    block_d = triton.next_power_of_2(dim)
    block_hd = triton.next_power_of_2(head_dim)

    with torch.accelerator.device_index(device.index):
        res_win = torch.empty((n_win, 4, dim), device=device, dtype=dtype)
        ln1_out = torch.empty((n_win, 4, dim), device=device, dtype=dtype)
        stride_b, stride_s, stride_d = hidden_states.stride()
        _win2x2_permute_ln1_kernel[(n_win * 4,)](
            hidden_states,
            layer_norm1.weight,
            layer_norm1.bias,
            res_win,
            ln1_out,
            stride_b,
            stride_s,
            stride_d,
            nh * nw,
            nw,
            d_dim=dim,
            block_d=block_d,
            eps=float(layer_norm1.eps),
            num_warps=4,
        )

        qkv, _ = self_attn.qkv_proj(ln1_out)
        del ln1_out
        if not _matches(qkv, (n_win, 4, 3 * dim), hidden_states):
            return None

        attn_out = torch.empty((n_win, 4, dim), device=device, dtype=dtype)
        qkv_sn, qkv_sl, qkv_sd = qkv.stride()
        out_sn, out_sl, _ = attn_out.stride()
        _win4_attn_packed_qkv_kernel[(n_win, num_heads)](
            qkv,
            attn_out,
            qkv_sn,
            qkv_sl,
            qkv_sd,
            dim,
            out_sn,
            out_sl,
            float(self_attn.attn.scale),
            d_head=head_dim,
            block_d=block_hd,
            num_warps=1,
        )
        del qkv

        x, _ = self_attn.out_proj(attn_out)
        del attn_out
        if not _matches(x, (n_win, 4, dim), hidden_states):
            return None

        down_res = torch.empty((n_win, dim), device=device, dtype=dtype)
        prenorm_out = torch.empty((n_win, 4 * dim), device=device, dtype=dtype)
        x_sn, x_sl, x_sd = x.stride()
        _win4_res_mean_prenorm_kernel[(n_win,)](
            res_win,
            x,
            pre_norm.weight,
            pre_norm.bias,
            down_res,
            prenorm_out,
            x_sn,
            x_sl,
            x_sd,
            d_dim=dim,
            block_d=block_d,
            eps=float(pre_norm.eps),
            num_warps=4,
        )
        del res_win, x

        if act.approximate == "tanh":
            h1 = torch._addmm_activation(linear_1.bias, prenorm_out, linear_1.weight.t(), use_gelu=True)
        else:
            h1 = act(linear_1(prenorm_out))
        del prenorm_out
        y = linear_2(h1)
        del h1
        return (y + down_res).view(batch_size, nh * nw, dim)


def _fused_add_layernorm(res: torch.Tensor, add: torch.Tensor, ln: nn.LayerNorm, out: torch.Tensor) -> None:
    d = res.shape[-1]
    n_rows = res.numel() // d
    _fused_add_layernorm_kernel[(n_rows,)](
        res,
        add,
        ln.weight,
        ln.bias,
        out,
        n_rows,
        d_dim=d,
        block_d=triton.next_power_of_2(d),
        eps=float(ln.eps),
        num_warps=4,
    )


def _standard_layer(layer: nn.Module, dim: int, ref: torch.Tensor) -> bool:
    """Validate the entire block before running any projection."""
    return (
        type(layer) is Idefics2EncoderLayer
        and _plain_eval_tree(layer)
        and _standard_norm(layer.layer_norm1, dim, ref)
        and _standard_norm(layer.layer_norm2, dim, ref)
        and _standard_attention(layer.self_attn, Idefics2VisionAttention, dim)
        and type(layer.mlp) is Idefics2VisionMLP
        and _standard_projection(layer.mlp.fc1, ColumnParallelLinear)
        and _standard_fc1(layer.mlp.fc1, dim, ref)
        and type(layer.mlp.activation_fn) is nn.GELU
        and _standard_projection(layer.mlp.fc2, RowParallelLinear)
    )


_STOCK_FORWARD = getattr(MMEncoderAttention, "forward", None)
_STOCK_CUDA = getattr(MMEncoderAttention, "forward_cuda", None)
_STOCK_FA = getattr(MMEncoderAttention, "_forward_fa", None)
_STOCK_VIEW_QKV = getattr(MMEncoderAttention, "view_qkv_to_4d", None)
_STOCK_VISION_FORWARD = getattr(Idefics2VisionAttention, "forward", None)


def _can_use_strided_fa2(layer: Idefics2EncoderLayer) -> bool:
    """Check stock FA2 dispatch after the input, hook and projection guards."""
    if (
        _flash_attn_varlen_func is None
        or _STOCK_FORWARD is None
        or _STOCK_CUDA is None
        or _STOCK_FA is None
        or _STOCK_VIEW_QKV is None
        or _STOCK_VISION_FORWARD is None
        or torch.version.cuda is None
        or getattr(torch.version, "hip", None)
    ):
        return False
    inner = layer.self_attn.attn
    dispatch = getattr(inner, "_forward_method", None)
    return (
        type(inner) is MMEncoderAttention
        and inner.is_flash_attn_backend is True
        and inner.attn_backend is AttentionBackendEnum.FLASH_ATTN
        and inner._fa_version == 2
        and not inner.fp8_enabled
        and inner.head_size % 8 == 0
        and getattr(dispatch, "__self__", None) is inner
        and getattr(dispatch, "__func__", None) is _STOCK_CUDA
        and "_forward_fa" not in vars(inner)
        and "view_qkv_to_4d" not in vars(inner)
        and getattr(MMEncoderAttention, "forward", None) is _STOCK_FORWARD
        and getattr(MMEncoderAttention, "_forward_fa", None) is _STOCK_FA
        and getattr(MMEncoderAttention, "view_qkv_to_4d", None) is _STOCK_VIEW_QKV
        and getattr(Idefics2VisionAttention, "forward", None) is _STOCK_VISION_FORWARD
    )


def fused_vpm_encoder_layers(
    layers: Sequence[nn.Module] | nn.ModuleList,
    hidden_states: torch.Tensor,
    *,
    post_layernorm: nn.Module | None = None,
) -> torch.Tensor | None:
    """Fuse uniform inference blocks on private residual and norm buffers, or return None."""
    if not layers or not _can_fuse_input(hidden_states):
        return None
    dim = hidden_states.shape[-1]
    if post_layernorm is not None and not (
        _plain_eval_tree(post_layernorm) and _standard_norm(post_layernorm, dim, hidden_states)
    ):
        return None
    if not all(_standard_layer(layer, dim, hidden_states) for layer in layers):
        return None

    with torch.accelerator.device_index(hidden_states.device.index):
        res = hidden_states.clone(memory_format=torch.contiguous_format)
        norm_buf = layers[0].layer_norm1(res).contiguous()
        batch_size, seq_len, _ = res.shape
        num_heads = layers[0].self_attn.num_heads_per_partition
        head_dim = layers[0].self_attn.head_dim
        use_strided_fa2 = all(
            layer.self_attn.num_heads_per_partition == num_heads
            and layer.self_attn.head_dim == head_dim
            and _can_use_strided_fa2(layer)
            for layer in layers
        )
        cu_seqlens: torch.Tensor | None = None
        attn_buf: torch.Tensor | None = None
        if use_strided_fa2:
            cu_seqlens = torch.arange(
                0,
                (batch_size + 1) * seq_len,
                step=seq_len,
                dtype=torch.int32,
                device=res.device,
            )
            attn_buf = torch.empty((batch_size * seq_len, num_heads, head_dim), dtype=res.dtype, device=res.device)
        for idx, layer in enumerate(layers):
            if attn_buf is not None:
                self_attn = layer.self_attn
                qkv, _ = self_attn.qkv_proj(norm_buf)
                if _matches(qkv, (batch_size, seq_len, 3 * dim), res) and qkv.is_contiguous():
                    qkv_4d = qkv.view(batch_size * seq_len, 3, num_heads, head_dim)
                    _flash_attn_varlen_func(
                        qkv_4d[:, 0],
                        qkv_4d[:, 1],
                        qkv_4d[:, 2],
                        cu_seqlens_q=cu_seqlens,
                        cu_seqlens_k=cu_seqlens,
                        max_seqlen_q=seq_len,
                        max_seqlen_k=seq_len,
                        dropout_p=0.0,
                        softmax_scale=self_attn.attn.scale,
                        causal=False,
                        fa_version=2,
                        out=attn_buf,
                    )
                    del qkv_4d
                    context = attn_buf.view(batch_size, seq_len, dim)
                else:
                    context = self_attn.attn(*qkv.chunk(3, dim=-1))
                del qkv
                attn_out, _ = self_attn.out_proj(context)
                del context
            else:
                attn_out = layer.self_attn(norm_buf, attention_mask=None, varlen=None)
            if not _matches(attn_out, res.shape, res):
                return None
            _fused_add_layernorm(res, attn_out.contiguous(), layer.layer_norm2, norm_buf)
            del attn_out

            mlp = layer.mlp
            if mlp.activation_fn.approximate == "tanh":
                fc1 = mlp.fc1
                act = torch._addmm_activation(fc1.bias, norm_buf.view(-1, dim), fc1.weight.t(), use_gelu=True)
                mlp_out, _ = mlp.fc2(act.view(*res.shape[:2], -1))
                del act
            else:
                mlp_out = mlp(norm_buf)
            if not _matches(mlp_out, res.shape, res):
                return None

            next_norm = layers[idx + 1].layer_norm1 if idx + 1 < len(layers) else post_layernorm
            if next_norm is None:
                return res.add_(mlp_out)
            _fused_add_layernorm(res, mlp_out.contiguous(), next_norm, norm_buf)
            del mlp_out

        return norm_buf
