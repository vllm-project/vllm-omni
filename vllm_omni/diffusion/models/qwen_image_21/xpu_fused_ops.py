# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Fused Triton kernels for the Qwen-Image-2.1 DiT block on Intel XPU.

Each op covers one stretch of the block that Inductor would otherwise split into several kernels, or launch with a
build-dependent autotuned config:

- `ln_modulate`: per token row of a (B, S, D) BF16 tensor,

      x   = hidden                                  (update is None)
      x   = hidden + select(gate) * update          (fp32, not rounded, like Inductor's fusion of the residual)
      out = bf16( (x - mean(x)) * rsqrt(var(x) + eps) * (1 + select(scale)) )

  where select(p) picks the modulation row of `_select_modulation_rows`: with a token mask, row b for target tokens
  and the trailing row for the others; without a mask, row b. The whole row stays in registers (one read of each
  input), where Inductor's looped Welford reduction for D = 4096 reads the inputs twice. The mean and variance are
  two-pass sums in fp32, so about 0.001 % of the outputs differ from Inductor's by one BF16 ulp.
- `gated_residual`: h + select(g1) * attn + tanh(select(g2)) * mlp in fp32 with one rounding.
- `gated_residual_ln`: `gated_residual`, plus the next block's norm1 + (1 + scale1) of the stored BF16 row (every
  block shares the modulation).
- `silu_mul`: silu(gate) * up of the two MLP projections.

The ops are registered with `torch.library.triton_op`, so they trace into the regional torch.compile graph without a
graph break, with fixed launch configs. Callers check the `*_eligible` helpers and otherwise keep the reference path.
"""

from __future__ import annotations

import torch
from torch.library import triton_op, wrap_triton
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:
    from torch._inductor.runtime.triton_helpers import libdevice

if HAS_TRITON:

    @triton.jit
    def _ln_modulate_kernel(
        hidden_ptr,
        update_ptr,
        mod_ptr,
        mask_ptr,
        out_ptr,
        seq_len,
        mod_rows,
        mod_stride,
        gate_col,
        scale_col,
        eps,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = row // seq_len
        t = row - b * seq_len
        cols = tl.arange(0, BLOCK)
        cmask = cols < D
        base = row * D
        x = tl.load(hidden_ptr + base + cols, mask=cmask, other=0.0).to(tl.float32)
        if HAS_MASK:
            is_target = tl.load(mask_ptr + t).to(tl.int1)
            mrow = tl.where(is_target, b, mod_rows - 1)
        else:
            mrow = b
        mbase = mrow * mod_stride
        if HAS_RES:
            y = tl.load(update_ptr + base + cols, mask=cmask, other=0.0).to(tl.float32)
            g = tl.load(mod_ptr + mbase + gate_col + cols, mask=cmask, other=0.0).to(tl.float32)
            x = x + g * y
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(cmask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = libdevice.rsqrt(var + eps)
        s = tl.load(mod_ptr + mbase + scale_col + cols, mask=cmask, other=0.0).to(tl.float32)
        out = (xc * rstd) * (s + 1.0)
        tl.store(out_ptr + base + cols, out.to(tl.bfloat16), mask=cmask)


@triton_op("qi21_xpu::ln_modulate", mutates_args={})
def ln_modulate(
    hidden: torch.Tensor,
    update: torch.Tensor | None,
    modulation: torch.Tensor,
    mask: torch.Tensor | None,
    gate_col: int,
    scale_col: int,
    eps: float,
) -> torch.Tensor:
    batch, seq_len, dim = hidden.shape
    out = torch.empty_like(hidden)
    block = triton.next_power_of_2(dim)
    has_res = update is not None
    has_mask = mask is not None
    wrap_triton(_ln_modulate_kernel)[(batch * seq_len,)](
        hidden,
        update if has_res else hidden,
        modulation,
        mask if has_mask else hidden,
        out,
        seq_len,
        modulation.shape[0],
        modulation.stride(0),
        gate_col,
        scale_col,
        eps,
        D=dim,
        BLOCK=block,
        HAS_RES=has_res,
        HAS_MASK=has_mask,
        num_warps=8,
    )
    return out


def ln_modulate_eligible(hidden: torch.Tensor, modulation: torch.Tensor, mask: torch.Tensor | None) -> bool:
    """The dense BF16 XPU layout: (B, S, D) rows and a (rows, 4 * D) modulation with unit column stride."""
    return (
        HAS_TRITON
        and hidden.device.type == "xpu"
        and hidden.dtype == torch.bfloat16
        and modulation.dtype == torch.bfloat16
        and hidden.ndim == 3
        and hidden.is_contiguous()
        and modulation.ndim == 2
        and modulation.stride(1) == 1
        and hidden.shape[-1] <= 8192
        and (mask is None or (mask.ndim == 1 and mask.dtype == torch.bool and mask.shape[0] == hidden.shape[1]))
        and (mask is not None or modulation.shape[0] == hidden.shape[0])
        and not torch.is_grad_enabled()
    )


# ---------------------------------------------------------------------------------------------------------------
# SwiGLU silu(gate) * up and the block's final gated residual, with fixed launch configs.
# Inductor generates the same arithmetic, but its pointwise autotune picks the launch config at compile time and
# the pick varied between builds (silu*mul 935 vs 1253 us, residual 302 vs 533 us per call at S = 16384, same
# generated source): fixed configs make the time reproducible.
# ---------------------------------------------------------------------------------------------------------------
_PW_BLOCK = 1024
_PW_WARPS = 8

if HAS_TRITON:

    @triton.jit
    def _silu_mul_kernel(gate_ptr, up_ptr, out_ptr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(gate_ptr + i).to(tl.float32)
        u = tl.load(up_ptr + i).to(tl.float32)
        tl.store(out_ptr + i, (g / (tl.exp(-g) + 1.0) * u).to(tl.bfloat16))

    @triton.jit
    def _gated_residual_kernel(
        hidden_ptr,
        attn_ptr,
        mlp_ptr,
        mod_ptr,
        mask_ptr,
        out_ptr,
        seq_len,
        mod_rows,
        mod_stride,
        gate1_col,
        gate2_col,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_MASK: tl.constexpr,
        TANH_G2: tl.constexpr,
    ):
        # out = h + g1 * a + g2 * m (fp32, one rounding); BLOCK divides D, so one program stays in one row.
        pid = tl.program_id(0).to(tl.int64)
        start = pid * BLOCK
        row = start // D
        c = (start - row * D) + tl.arange(0, BLOCK)
        b = row // seq_len
        t = row - b * seq_len
        if HAS_MASK:
            mrow = tl.where(tl.load(mask_ptr + t).to(tl.int1), b, mod_rows - 1)
        else:
            mrow = b
        g1 = tl.load(mod_ptr + mrow * mod_stride + gate1_col + c).to(tl.float32)
        g2 = tl.load(mod_ptr + mrow * mod_stride + gate2_col + c).to(tl.float32)
        if TANH_G2:
            g2 = libdevice.tanh(g2)
        i = start + tl.arange(0, BLOCK)
        h = tl.load(hidden_ptr + i).to(tl.float32)
        a = tl.load(attn_ptr + i).to(tl.float32)
        m = tl.load(mlp_ptr + i).to(tl.float32)
        tl.store(out_ptr + i, (h + g1 * a + g2 * m).to(tl.bfloat16))


@triton_op("qi21_xpu::silu_mul", mutates_args={})
def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(gate)
    wrap_triton(_silu_mul_kernel)[(gate.numel() // _PW_BLOCK,)](gate, up, out, BLOCK=_PW_BLOCK, num_warps=_PW_WARPS)
    return out


def silu_mul_eligible(gate: torch.Tensor, up: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and gate.device.type == "xpu"
        and gate.dtype == torch.bfloat16
        and up.dtype == gate.dtype
        and gate.shape == up.shape
        and gate.is_contiguous()
        and up.is_contiguous()
        and gate.shape[-1] % _PW_BLOCK == 0
        and not torch.is_grad_enabled()
    )


@triton_op("qi21_xpu::gated_residual", mutates_args={})
def gated_residual(
    hidden: torch.Tensor,
    attn: torch.Tensor,
    mlp: torch.Tensor,
    modulation: torch.Tensor,
    mask: torch.Tensor | None,
    gate1_col: int,
    gate2_col: int,
    tanh_gate2: bool,
) -> torch.Tensor:
    batch, seq_len, dim = hidden.shape
    out = torch.empty_like(hidden)
    wrap_triton(_gated_residual_kernel)[(hidden.numel() // _PW_BLOCK,)](
        hidden,
        attn,
        mlp,
        modulation,
        mask if mask is not None else hidden,
        out,
        seq_len,
        modulation.shape[0],
        modulation.stride(0),
        gate1_col,
        gate2_col,
        D=dim,
        BLOCK=_PW_BLOCK,
        HAS_MASK=mask is not None,
        TANH_G2=tanh_gate2,
        num_warps=_PW_WARPS,
    )
    return out


if HAS_TRITON:

    @triton.jit
    def _tanh_bf16_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + i, mask=i < n, other=0.0).to(tl.float32)
        tl.store(out_ptr + i, libdevice.tanh(x).to(tl.bfloat16), mask=i < n)


def tanh_bf16(x: torch.Tensor) -> torch.Tensor:
    """bf16(tanh(fp32(x))) with Triton's libdevice tanh: the values Inductor's fused kernel stores for gate1."""
    if not (HAS_TRITON and x.device.type == "xpu" and x.dtype == torch.bfloat16):
        return x.tanh()
    x = x.contiguous()
    out = torch.empty_like(x)
    _tanh_bf16_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), BLOCK=1024)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Block boundary: final gated residual of block i fused with norm1 + (1 + scale1) of block i + 1 (the modulation is
# shared by all blocks). Same arithmetic as gated_residual followed by ln_modulate on the stored bf16 row.
# ---------------------------------------------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _gated_residual_ln_kernel(
        hidden_ptr,
        attn_ptr,
        mlp_ptr,
        mod_ptr,
        mask_ptr,
        out_ptr,
        mod_out_ptr,
        seq_len,
        mod_rows,
        mod_stride,
        gate1_col,
        gate2_col,
        scale_col,
        eps,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_MASK: tl.constexpr,
        TANH_G2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = row // seq_len
        t = row - b * seq_len
        cols = tl.arange(0, BLOCK)
        cmask = cols < D
        base = row * D
        if HAS_MASK:
            mrow = tl.where(tl.load(mask_ptr + t).to(tl.int1), b, mod_rows - 1)
        else:
            mrow = b
        mbase = mrow * mod_stride
        g1 = tl.load(mod_ptr + mbase + gate1_col + cols, mask=cmask, other=0.0).to(tl.float32)
        g2 = tl.load(mod_ptr + mbase + gate2_col + cols, mask=cmask, other=0.0).to(tl.float32)
        if TANH_G2:
            g2 = libdevice.tanh(g2)
        h = tl.load(hidden_ptr + base + cols, mask=cmask, other=0.0).to(tl.float32)
        a = tl.load(attn_ptr + base + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(mlp_ptr + base + cols, mask=cmask, other=0.0).to(tl.float32)
        o = (h + g1 * a + g2 * m).to(tl.bfloat16)
        tl.store(out_ptr + base + cols, o, mask=cmask)
        x = o.to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(cmask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = libdevice.rsqrt(var + eps)
        s = tl.load(mod_ptr + mbase + scale_col + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(mod_out_ptr + base + cols, ((xc * rstd) * (s + 1.0)).to(tl.bfloat16), mask=cmask)


@triton_op("qi21_xpu::gated_residual_ln", mutates_args={})
def gated_residual_ln(
    hidden: torch.Tensor,
    attn: torch.Tensor,
    mlp: torch.Tensor,
    modulation: torch.Tensor,
    mask: torch.Tensor | None,
    gate1_col: int,
    gate2_col: int,
    scale_col: int,
    tanh_gate2: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq_len, dim = hidden.shape
    out = torch.empty_like(hidden)
    mod_out = torch.empty_like(hidden)
    wrap_triton(_gated_residual_ln_kernel)[(batch * seq_len,)](
        hidden,
        attn,
        mlp,
        modulation,
        mask if mask is not None else hidden,
        out,
        mod_out,
        seq_len,
        modulation.shape[0],
        modulation.stride(0),
        gate1_col,
        gate2_col,
        scale_col,
        eps,
        D=dim,
        BLOCK=triton.next_power_of_2(dim),
        HAS_MASK=mask is not None,
        TANH_G2=tanh_gate2,
        num_warps=8,
    )
    return out, mod_out


def fused_block_eligible(hidden: torch.Tensor, modulation: torch.Tensor, mask: torch.Tensor | None) -> bool:
    """Whether a whole DiT block can use `ln_modulate` + `gated_residual(_ln)`: the fixed-config residual kernels
    need whole BLOCK-wide column tiles per row."""
    return (
        ln_modulate_eligible(hidden, modulation, mask)
        and modulation.shape[-1] == 4 * hidden.shape[-1]
        and hidden.shape[-1] % _PW_BLOCK == 0
    )
