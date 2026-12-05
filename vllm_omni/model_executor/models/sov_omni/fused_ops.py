# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Generic fused Triton operators for multimodal audio encoders, connectors, and LLMs.

Five reusable, CUDA-graph-safe fused kernels with exact PyTorch fallbacks:
  1. ``fused_pad_stack_rms_norm``: fuses right-padding, ``stack_factor`` frame
     stacking, and RMSNorm into a single memory pass with zero intermediate
     padded tensor allocation.
  2. ``fused_mul_and_silu_rms_norm``: fuses ``MulAndSilu`` (SwiGLU with gate on
     second half: ``val * silu(gate)``) and ``RMSNorm`` into a single pass,
     eliminating the intermediate ``[B, T, D]`` DRAM write/read round-trip.
  3. ``fused_residual_layer_norm_``: in-place ``residual = residual + x`` fused
     with ``LayerNorm(residual, weight, bias, eps)``, returning
     ``(normed, updated_residual)`` — eliminates 2N HBM round-trips across
     N-layer pre-LN Transformer encoders (e.g., 64 passes in 32-layer Whisper).
  4. ``fused_gelu_transpose_add_pos``: fuses ``gelu(x).transpose(1, 2) + pos``
     directly from NCHW ``(B, D, T)`` conv output to contiguous ``(B * T, D)``.
  5. ``fused_logit_softcap_``: in-place ``logits = cap * tanh((logits * scale) / cap)``
     for softcapped LLMs (Gemma 2/3/4, Grok), eliminating 3 intermediate
     ``[B, vocab_size]`` allocations and cutting softcap HBM traffic by 3x.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _fused_pad_stack_rms_norm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        T_in,
        T_out,
        D: tl.constexpr,
        STACK: tl.constexpr,
        OUT_DIM: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        b = row_idx // T_out
        t_out = row_idx % T_out
        t_in_base = t_out * STACK

        # Pass 1: accumulate sum of squares across all STACK * D elements.
        sq_sum = tl.zeros((), dtype=tl.float32)
        for offs in tl.static_range(0, OUT_DIM, BLOCK_K):
            k = offs + tl.arange(0, BLOCK_K)
            valid_k = k < OUT_DIM
            s = k // D
            d = k - s * D
            t_in = t_in_base + s.to(tl.int64)
            in_bounds = valid_k & (t_in < T_in)
            x_idx = (b * T_in + t_in) * D + d.to(tl.int64)
            val = tl.load(x_ptr + x_idx, mask=in_bounds, other=0.0).to(tl.float32)
            sq_sum += tl.sum(val * val, axis=0)

        rstd = tl.rsqrt(sq_sum / OUT_DIM + EPS)

        # Pass 2: normalize and scale by weight, write contiguous row.
        out_base = row_idx * OUT_DIM
        for offs in tl.static_range(0, OUT_DIM, BLOCK_K):
            k = offs + tl.arange(0, BLOCK_K)
            valid_k = k < OUT_DIM
            s = k // D
            d = k - s * D
            t_in = t_in_base + s.to(tl.int64)
            in_bounds = valid_k & (t_in < T_in)
            x_idx = (b * T_in + t_in) * D + d.to(tl.int64)
            val = tl.load(x_ptr + x_idx, mask=in_bounds, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + k, mask=valid_k, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_base + k.to(tl.int64), val * rstd * w, mask=valid_k)

    @triton.jit
    def _fused_mul_and_silu_rms_norm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        stride_x_row,
        stride_out_row,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * stride_x_row
        out_row = out_ptr + row * stride_out_row

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        val = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(x_row + D + offs, mask=mask, other=0.0).to(tl.float32)
        act = val * (gate * tl.sigmoid(gate))

        var = tl.sum(act * act, axis=0) / D
        rstd = tl.rsqrt(var + EPS)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + offs, act * rstd * w, mask=mask)

    @triton.jit
    def _fused_residual_layer_norm_inplace_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        b_ptr,
        norm_out_ptr,
        N_rows,
        D: tl.constexpr,
        EPS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        CHUNK_D: tl.constexpr,
    ):
        # 128-bit vectorized, exact-D static-chunk kernel with in-place residual update.
        # For D=1280, CHUNK_D=256 runs 5 unmasked chunks (0% wasted lanes, 16-byte aligned).
        pid = tl.program_id(0).to(tl.int64)
        row_ids = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA).to(tl.int64)
        row_mask = row_ids < N_rows
        row_bases = row_ids[:, None] * D

        # Pass 1: in-place residual add + single-pass sum and sum-of-squares accumulation
        s_sum = tl.zeros((ROWS_PER_CTA,), dtype=tl.float32)
        sq_sum = tl.zeros((ROWS_PER_CTA,), dtype=tl.float32)
        for c_off in tl.static_range(0, D, CHUNK_D):
            cols = c_off + tl.arange(0, CHUNK_D)
            col_mask = cols < D
            mask = row_mask[:, None] & col_mask[None, :]
            ptrs = row_bases + cols[None, :]
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(res_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            s = x + r
            tl.store(res_ptr + ptrs, s, mask=mask)
            s_sum += tl.sum(s, axis=1)
            sq_sum += tl.sum(s * s, axis=1)

        mean = s_sum / D
        var = tl.maximum(sq_sum / D - mean * mean, 0.0)
        rstd = tl.rsqrt(var + EPS)

        # Pass 2: normalize with weight/bias (reused across all ROWS_PER_CTA rows)
        for c_off in tl.static_range(0, D, CHUNK_D):
            cols = c_off + tl.arange(0, CHUNK_D)
            col_mask = cols < D
            mask = row_mask[:, None] & col_mask[None, :]
            ptrs = row_bases + cols[None, :]
            s = tl.load(res_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=col_mask, other=1.0).to(tl.float32)
            y = (s - mean[:, None]) * rstd[:, None] * w[None, :]
            if HAS_BIAS:
                b = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                y = y + b[None, :]
            tl.store(norm_out_ptr + ptrs, y, mask=mask)

    @triton.jit
    def _fused_gelu_transpose_add_pos_2d_kernel(
        x_ptr,
        pos_ptr,
        out_ptr,
        stride_b,
        stride_d,
        stride_t,
        T,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Coalesced 2D tiled transpose: reads contiguous T slices [BLOCK_D, BLOCK_T],
        # applies exact GELU, transposes in registers, adds pos[t, d], writes [BLOCK_T, BLOCK_D].
        pid_b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2).to(tl.int64)

        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        t_mask = t_offs < T
        d_mask = d_offs < D

        # Coalesced load along T (innermost dimension of NCHW input)
        in_ptrs = (
            x_ptr + pid_b * stride_b + d_offs[:, None].to(tl.int64) * stride_d + t_offs[None, :].to(tl.int64) * stride_t
        )
        v = tl.load(in_ptrs, mask=d_mask[:, None] & t_mask[None, :], other=0.0).to(tl.float32)
        gelu_v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))

        # Register transpose [BLOCK_D, BLOCK_T] -> [BLOCK_T, BLOCK_D]
        gelu_t = tl.trans(gelu_v)
        pos_ptrs = pos_ptr + t_offs[:, None].to(tl.int64) * D + d_offs[None, :].to(tl.int64)
        pos = tl.load(pos_ptrs, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

        out_rows = pid_b * T + t_offs.to(tl.int64)
        out_ptrs = out_ptr + out_rows[:, None] * D + d_offs[None, :].to(tl.int64)
        tl.store(out_ptrs, gelu_t + pos, mask=t_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _fused_logit_softcap_inplace_2d_kernel(
        logits_ptr,
        stride_row,
        n_rows,
        n_cols,
        inv_soft_cap,
        out_scale,
        BLOCK_COL: tl.constexpr,
    ):
        # 2D int64-indexed kernel handles both contiguous and strided padded-vocab slices
        # without int32 overflow even at large prompt_logprobs batches (>= 8192 x 262144).
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)
        cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL).to(tl.int64)
        mask = (row < n_rows) & (cols < n_cols)
        ptrs = logits_ptr + row * stride_row + cols

        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        z = x * inv_soft_cap
        abs_z = tl.abs(z)
        e = tl.exp(-2.0 * abs_z)
        t = (1.0 - e) / (1.0 + e)
        tanh_z = tl.where(z >= 0.0, t, -t)
        tl.store(ptrs, tanh_z * out_scale, mask=mask)


def fused_pad_stack_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    stack_factor: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fuse ``pad + stack(stack_factor) + RMSNorm(weight, eps)`` on ``(B, T, D)``."""
    bsz, t_in, dim = x.shape
    t_out = (t_in + stack_factor - 1) // stack_factor
    out_dim = dim * stack_factor

    if _HAS_TRITON and x.is_cuda and x.is_contiguous() and weight.is_contiguous():
        out = torch.empty((bsz, t_out, out_dim), device=x.device, dtype=x.dtype)
        grid = (bsz * t_out,)
        block_k = 1024 if out_dim >= 1024 else triton.next_power_of_2(out_dim)
        _fused_pad_stack_rms_norm_kernel[grid](
            x,
            weight,
            out,
            t_in,
            t_out,
            D=dim,
            STACK=stack_factor,
            OUT_DIM=out_dim,
            EPS=eps,
            BLOCK_K=block_k,
        )
        return out

    t_pad = t_out * stack_factor
    if t_pad != t_in:
        x = F.pad(x, (0, 0, 0, t_pad - t_in))
    stacked = x.reshape(bsz, t_out, out_dim)
    x_f32 = stacked.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rstd).to(x.dtype) * weight


def fused_mul_and_silu_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fuse ``MulAndSilu`` (``x[..., :D] * silu(x[..., D:])``) + ``RMSNorm(weight, eps)``."""
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    dim = out_shape[-1]

    if _HAS_TRITON and x.is_cuda and dim <= 8192:
        x_2d = x.reshape(-1, 2 * dim).contiguous()
        out_2d = torch.empty((x_2d.shape[0], dim), device=x.device, dtype=x.dtype)
        block_d = triton.next_power_of_2(dim)
        _fused_mul_and_silu_rms_norm_kernel[(x_2d.shape[0],)](
            x_2d,
            weight.contiguous(),
            out_2d,
            x_2d.stride(0),
            out_2d.stride(0),
            D=dim,
            EPS=eps,
            BLOCK_D=block_d,
        )
        return out_2d.view(out_shape)

    val, gate = x.chunk(2, dim=-1)
    act = val.float() * F.silu(gate.float())
    rstd = torch.rsqrt(act.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (act * rstd).to(x.dtype) * weight


def fused_residual_layer_norm_(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place residual add ``residual += x`` fused with ``LayerNorm(residual, weight, bias, eps)``.

    Returns ``(normed, residual)`` where ``residual`` has been updated in-place.
    """
    dim = x.shape[-1]
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.shape == residual.shape
        and x.dtype == residual.dtype
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
        and (bias is None or bias.is_contiguous())
        and dim <= 8192
    ):
        x_2d = x.view(-1, dim)
        r_2d = residual.view(-1, dim)
        n_rows = x_2d.shape[0]
        norm_out = torch.empty_like(x_2d)
        # Pick exact divisor chunk when possible (e.g. 256 divides 1280 -> 0% wasted lanes).
        chunk_d = 256 if (dim >= 256 and dim % 256 == 0) else min(512, triton.next_power_of_2(dim))
        rows_per_cta = 4
        grid = (triton.cdiv(n_rows, rows_per_cta),)
        _fused_residual_layer_norm_inplace_kernel[grid](
            x_2d,
            r_2d,
            weight,
            bias if bias is not None else weight,
            norm_out,
            n_rows,
            D=dim,
            EPS=eps,
            HAS_BIAS=bias is not None,
            ROWS_PER_CTA=rows_per_cta,
            CHUNK_D=chunk_d,
            num_warps=4,
        )
        return norm_out.view_as(x), residual

    residual.add_(x)
    normed = F.layer_norm(residual, (dim,), weight, bias, eps)
    return normed, residual


def fused_gelu_transpose_add_pos(
    x_nchw: torch.Tensor,
    pos_embed: torch.Tensor,
) -> torch.Tensor:
    """Fuse ``F.gelu(x_nchw).permute(0, 2, 1) + pos_embed`` into contiguous ``(B * T, D)``."""
    bsz, dim, seq_len = x_nchw.shape
    if _HAS_TRITON and x_nchw.is_cuda and pos_embed.is_contiguous() and dim <= 8192:
        out = torch.empty((bsz * seq_len, dim), device=x_nchw.device, dtype=x_nchw.dtype)
        block_t = 32
        block_d = 64
        grid = (bsz, triton.cdiv(seq_len, block_t), triton.cdiv(dim, block_d))
        _fused_gelu_transpose_add_pos_2d_kernel[grid](
            x_nchw,
            pos_embed,
            out,
            x_nchw.stride(0),
            x_nchw.stride(1),
            x_nchw.stride(2),
            seq_len,
            D=dim,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    y = F.gelu(x_nchw).permute(0, 2, 1)
    y = (y + pos_embed).to(x_nchw.dtype)
    return y.reshape(bsz * seq_len, dim).contiguous()


def _is_leading_contiguous(tensor: torch.Tensor) -> bool:
    """Return True if leading dims ``0..ndim-2`` can be collapsed into one 2D row dim."""
    if tensor.ndim <= 2:
        return True
    expected_stride = tensor.stride(-2)
    for dim in range(tensor.ndim - 2, -1, -1):
        size = tensor.shape[dim]
        if size == 1:
            continue
        if tensor.stride(dim) != expected_stride:
            return False
        expected_stride *= size
    return True


def fused_logit_softcap_(
    logits: torch.Tensor,
    soft_cap: float,
    scale: float = 1.0,
) -> torch.Tensor:
    """In-place fused ``logits = soft_cap * tanh((logits * scale) / soft_cap)``.

    Matches vLLM ``LogitsProcessor`` semantics (scale applied before softcap),
    uses 2D int64 indexing to support non-contiguous padded-vocab slices and
    large batches without int32 overflow, and cuts HBM traffic 3x.
    """
    if _HAS_TRITON and logits.is_cuda and logits.stride(-1) == 1 and _is_leading_contiguous(logits):
        if logits.numel() == 0:
            return logits
        logits_2d = (
            logits.view(-1, logits.shape[-1])
            if logits.ndim > 2
            else (logits.unsqueeze(0) if logits.ndim == 1 else logits)
        )
        n_rows, n_cols = logits_2d.shape
        block_col = 1024
        grid = (n_rows, triton.cdiv(n_cols, block_col))
        _fused_logit_softcap_inplace_2d_kernel[grid](
            logits_2d,
            logits_2d.stride(0),
            n_rows,
            n_cols,
            float(scale) / float(soft_cap),
            float(soft_cap),
            BLOCK_COL=block_col,
        )
        return logits

    if scale != 1.0:
        logits.mul_(scale)
    logits.div_(soft_cap).tanh_().mul_(soft_cap)
    return logits
