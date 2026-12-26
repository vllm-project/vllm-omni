# ruff: noqa: N803
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bitwise-exact fused Triton kernels for Snake and SnakeBeta activations.

Supports:
- Channel-axis Snake / SnakeBeta on ``(B, C, ...)`` tensors (used by
  ``audio8_tts`` ``ArkttsSnake1d`` and ``ace_music_flash`` ``SnakeBeta1d`` /
  1D ``_FoldedSnake``).
- Last-dimension SnakeBeta on 4D ``(B, C, T, F)`` tensors in both NCHW
  contiguous and NHWC ``channels_last`` memory formats without layout
  transposes (used by ``ace_music_flash`` ``SnakeBeta2d`` and 2D
  ``_FoldedSnake``).

Every intermediate is rounded to the tensor dtype at the exact points where
eager PyTorch rounds (``enable_fp_fusion=False``, ``enable_reflect_ftz=False``
on CUDA, ``tldevice``/``libdevice`` ``sin`` and ``exp``), preserving bitwise
parity across ``bf16``, ``fp16``, and ``fp32`` with no inline PTX.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    from vllm.triton_utils import tl, tldevice, triton

    HAS_TRITON = True
except Exception:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice as tldevice

        HAS_TRITON = True
    except Exception:  # pragma: no cover
        triton = None
        tl = None
        tldevice = None
        HAS_TRITON = False

SNAKE_BLOCK_SIZE = 2048
MAX_SNAKE_LENGTH = 65535 * SNAKE_BLOCK_SIZE
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_HAS_ACCELERATOR = hasattr(torch, "accelerator")
_IS_HIP_BACKEND = torch.version.hip is not None
_TRITON_LAUNCH_KWARGS: dict[str, object] = (
    {"enable_fp_fusion": False} if _IS_HIP_BACKEND else {"enable_fp_fusion": False, "enable_reflect_ftz": False}
)


def _valid_1d_param_shape(param: Tensor, size: int) -> bool:
    return param.shape in ((size,), (size, 1), (1, size, 1), (1, 1, 1, size))


def snake_channel_eager(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor | None = None,
    *,
    logscale: bool = False,
    is_inverse_beta: bool = False,
    eps: float = 1e-9,
) -> Tensor:
    shape = x.shape
    flat = x.reshape(shape[0], shape[1], -1)
    alpha_view = alpha.reshape(1, -1, 1)
    if logscale:
        alpha_view = torch.exp(alpha_view)
    if is_inverse_beta:
        assert beta is not None
        inv_beta_view = beta.reshape(1, -1, 1)
    else:
        if beta is None:
            beta_view = alpha_view
        else:
            beta_view = beta.reshape(1, -1, 1)
            if logscale:
                beta_view = torch.exp(beta_view)
        inv_beta_view = (beta_view + eps).reciprocal()
    sine = torch.sin(flat * alpha_view)
    out = flat + (sine * sine) * inv_beta_view
    return out.reshape(shape)


def snake_last_dim_eager(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor,
    *,
    logscale: bool = False,
    is_inverse_beta: bool = False,
    eps: float = 1e-9,
) -> Tensor:
    shape = (1,) * (x.ndim - 1) + (-1,)
    alpha_view = alpha.reshape(shape)
    if logscale:
        alpha_view = torch.exp(alpha_view)
    if is_inverse_beta:
        inv_beta_view = beta.reshape(shape)
    else:
        beta_view = beta.reshape(shape)
        if logscale:
            beta_view = torch.exp(beta_view)
        inv_beta_view = (beta_view + eps).reciprocal()
    sine = torch.sin(x * alpha_view)
    return x + (sine * sine) * inv_beta_view


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "channels",
            "length",
            "stride_b",
            "stride_c",
            "stride_out_b",
            "stride_out_c",
            "eps",
        ]
    )
    def _snake_channel_kernel(
        x_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        channels,
        stride_b,
        stride_c,
        stride_out_b,
        stride_out_c,
        length,
        eps,
        BLOCK: tl.constexpr,
        HAS_BETA: tl.constexpr,
        LOGSCALE: tl.constexpr,
        IS_INVERSE_BETA: tl.constexpr,
        USE_TRITON_DIV_RN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        batch = row // channels
        channel = row % channels
        pos = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = pos < length
        x_off = batch * stride_b + channel * stride_c + pos
        out_off = batch * stride_out_b + channel * stride_out_c + pos

        x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        dtype = x.dtype
        xf = x.to(tl.float32)

        alpha = tl.load(alpha_ptr + channel).to(tl.float32)
        if LOGSCALE:
            alpha = tldevice.exp(alpha).to(dtype).to(tl.float32)

        if IS_INVERSE_BETA:
            inv_beta = tl.load(beta_ptr + channel).to(tl.float32)
        else:
            if HAS_BETA:
                beta = tl.load(beta_ptr + channel).to(tl.float32)
                if LOGSCALE:
                    beta = tldevice.exp(beta).to(dtype).to(tl.float32)
            else:
                beta = alpha
            denom = (beta + eps).to(dtype).to(tl.float32)
            if USE_TRITON_DIV_RN:
                inv_beta = tl.div_rn(1.0, denom).to(dtype).to(tl.float32)
            else:
                inv_beta = tldevice.div_rn(1.0, denom).to(dtype).to(tl.float32)

        scaled = (xf * alpha).to(dtype).to(tl.float32)
        sine = tldevice.sin(scaled).to(dtype).to(tl.float32)
        square = (sine * sine).to(dtype).to(tl.float32)
        term = (square * inv_beta).to(dtype).to(tl.float32)
        out = (xf + term).to(dtype)
        tl.store(out_ptr + out_off, out, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "num_freq",
            "channels",
            "eps",
        ]
    )
    def _snake_nhwc_freq_kernel(
        x_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        num_freq,
        channels,
        eps,
        BLOCK: tl.constexpr,
        LOGSCALE: tl.constexpr,
        IS_INVERSE_BETA: tl.constexpr,
        USE_TRITON_DIV_RN: tl.constexpr,
    ):
        """Coalesced channels_last (B, C, T, F) kernel: 1 scalar freq load per block."""
        row = tl.program_id(0).to(tl.int64)
        freq_idx = row % num_freq
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = col < channels
        off = row * channels + col

        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        dtype = x.dtype
        xf = x.to(tl.float32)

        alpha = tl.load(alpha_ptr + freq_idx).to(tl.float32)
        if LOGSCALE:
            alpha = tldevice.exp(alpha).to(dtype).to(tl.float32)

        if IS_INVERSE_BETA:
            inv_beta = tl.load(beta_ptr + freq_idx).to(tl.float32)
        else:
            beta = tl.load(beta_ptr + freq_idx).to(tl.float32)
            if LOGSCALE:
                beta = tldevice.exp(beta).to(dtype).to(tl.float32)
            denom = (beta + eps).to(dtype).to(tl.float32)
            if USE_TRITON_DIV_RN:
                inv_beta = tl.div_rn(1.0, denom).to(dtype).to(tl.float32)
            else:
                inv_beta = tldevice.div_rn(1.0, denom).to(dtype).to(tl.float32)

        scaled = (xf * alpha).to(dtype).to(tl.float32)
        sine = tldevice.sin(scaled).to(dtype).to(tl.float32)
        square = (sine * sine).to(dtype).to(tl.float32)
        term = (square * inv_beta).to(dtype).to(tl.float32)
        out = (xf + term).to(dtype)
        tl.store(out_ptr + off, out, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "num_freq",
            "eps",
        ]
    )
    def _snake_nchw_freq_kernel(
        x_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        num_freq,
        eps,
        BLOCK: tl.constexpr,
        LOGSCALE: tl.constexpr,
        IS_INVERSE_BETA: tl.constexpr,
        USE_TRITON_DIV_RN: tl.constexpr,
    ):
        """Coalesced contiguous last-dim kernel with zero per-element div/mod."""
        row = tl.program_id(0).to(tl.int64)
        freq_idx = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = freq_idx < num_freq
        off = row * num_freq + freq_idx

        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        dtype = x.dtype
        xf = x.to(tl.float32)

        alpha = tl.load(alpha_ptr + freq_idx, mask=mask, other=0.0).to(tl.float32)
        if LOGSCALE:
            alpha = tldevice.exp(alpha).to(dtype).to(tl.float32)

        if IS_INVERSE_BETA:
            inv_beta = tl.load(beta_ptr + freq_idx, mask=mask, other=0.0).to(tl.float32)
        else:
            beta = tl.load(beta_ptr + freq_idx, mask=mask, other=0.0).to(tl.float32)
            if LOGSCALE:
                beta = tldevice.exp(beta).to(dtype).to(tl.float32)
            denom = (beta + eps).to(dtype).to(tl.float32)
            if USE_TRITON_DIV_RN:
                inv_beta = tl.div_rn(1.0, denom).to(dtype).to(tl.float32)
            else:
                inv_beta = tldevice.div_rn(1.0, denom).to(dtype).to(tl.float32)

        scaled = (xf * alpha).to(dtype).to(tl.float32)
        sine = tldevice.sin(scaled).to(dtype).to(tl.float32)
        square = (sine * sine).to(dtype).to(tl.float32)
        term = (square * inv_beta).to(dtype).to(tl.float32)
        out = (xf + term).to(dtype)
        tl.store(out_ptr + off, out, mask=mask)

    def _launch_snake_channel(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor | None,
        logscale: bool,
        is_inverse_beta: bool,
        eps: float,
    ) -> Tensor:
        shape = x.shape
        flat = x.reshape(shape[0], shape[1], -1)
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        alpha_1d = alpha.reshape(-1)
        if alpha_1d.stride(0) != 1:
            alpha_1d = alpha_1d.contiguous()
        has_beta = beta is not None
        if has_beta:
            beta_1d = beta.reshape(-1)
            if beta_1d.stride(0) != 1:
                beta_1d = beta_1d.contiguous()
        else:
            beta_1d = alpha_1d

        batch_size, channels, length = flat.shape
        out = torch.empty_like(flat)
        if flat.numel() > 0:
            block = min(triton.next_power_of_2(length), SNAKE_BLOCK_SIZE)
            grid = (batch_size * channels, triton.cdiv(length, block))
            dev_idx = flat.device.index
            prev_idx = (
                torch.accelerator.current_device_index() if (_HAS_ACCELERATOR and dev_idx is not None) else dev_idx
            )
            switched = dev_idx is not None and dev_idx != prev_idx
            if switched:
                torch.accelerator.set_device_index(dev_idx)
            try:
                _snake_channel_kernel[grid](
                    flat,
                    alpha_1d,
                    beta_1d,
                    out,
                    channels,
                    flat.stride(0),
                    flat.stride(1),
                    out.stride(0),
                    out.stride(1),
                    length,
                    float(eps),
                    BLOCK=block,
                    HAS_BETA=has_beta,
                    LOGSCALE=logscale,
                    IS_INVERSE_BETA=is_inverse_beta,
                    USE_TRITON_DIV_RN=_IS_HIP_BACKEND,
                    **_TRITON_LAUNCH_KWARGS,
                )
            finally:
                if switched:
                    torch.accelerator.set_device_index(prev_idx)
        return out.reshape(shape)

    def _launch_snake_last_dim(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor,
        logscale: bool,
        is_inverse_beta: bool,
        eps: float,
    ) -> Tensor:
        alpha_1d = alpha.reshape(-1)
        if alpha_1d.stride(0) != 1:
            alpha_1d = alpha_1d.contiguous()
        beta_1d = beta.reshape(-1)
        if beta_1d.stride(0) != 1:
            beta_1d = beta_1d.contiguous()

        is_cl = x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last)
        work = x if (is_cl or x.is_contiguous()) else x.contiguous()
        out = torch.empty_like(work)
        total_numel = work.numel()
        if total_numel > 0:
            num_freq = work.shape[-1]
            dev_idx = work.device.index
            prev_idx = (
                torch.accelerator.current_device_index() if (_HAS_ACCELERATOR and dev_idx is not None) else dev_idx
            )
            switched = dev_idx is not None and dev_idx != prev_idx
            if switched:
                torch.accelerator.set_device_index(dev_idx)
            try:
                if is_cl:
                    channels = work.shape[1]
                    num_rows = total_numel // channels
                    block = min(triton.next_power_of_2(channels), SNAKE_BLOCK_SIZE)
                    grid = (num_rows, triton.cdiv(channels, block))
                    _snake_nhwc_freq_kernel[grid](
                        work,
                        alpha_1d,
                        beta_1d,
                        out,
                        num_freq,
                        channels,
                        float(eps),
                        BLOCK=block,
                        LOGSCALE=logscale,
                        IS_INVERSE_BETA=is_inverse_beta,
                        USE_TRITON_DIV_RN=_IS_HIP_BACKEND,
                        **_TRITON_LAUNCH_KWARGS,
                    )
                else:
                    num_rows = total_numel // num_freq
                    block = min(triton.next_power_of_2(num_freq), SNAKE_BLOCK_SIZE)
                    grid = (num_rows, triton.cdiv(num_freq, block))
                    _snake_nchw_freq_kernel[grid](
                        work,
                        alpha_1d,
                        beta_1d,
                        out,
                        num_freq,
                        float(eps),
                        BLOCK=block,
                        LOGSCALE=logscale,
                        IS_INVERSE_BETA=is_inverse_beta,
                        USE_TRITON_DIV_RN=_IS_HIP_BACKEND,
                        **_TRITON_LAUNCH_KWARGS,
                    )
            finally:
                if switched:
                    torch.accelerator.set_device_index(prev_idx)
        return out

    @torch.library.custom_op("vllm_omni::snake_channel", mutates_args=(), device_types="cuda")
    def _snake_channel_op(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor | None,
        logscale: bool,
        is_inverse_beta: bool,
        eps: float,
    ) -> Tensor:
        return _launch_snake_channel(x, alpha, beta, logscale, is_inverse_beta, eps)

    @_snake_channel_op.register_fake
    def _snake_channel_fake(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor | None,
        logscale: bool,
        is_inverse_beta: bool,
        eps: float,
    ) -> Tensor:
        del alpha, beta, logscale, is_inverse_beta, eps
        return torch.empty_like(x)

    @torch.library.custom_op("vllm_omni::snake_last_dim", mutates_args=(), device_types="cuda")
    def _snake_last_dim_op(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor,
        logscale: bool,
        is_inverse_beta: bool,
        eps: float,
    ) -> Tensor:
        return _launch_snake_last_dim(x, alpha, beta, logscale, is_inverse_beta, eps)

    @_snake_last_dim_op.register_fake
    def _snake_last_dim_fake(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor,
        logscale: bool,
        is_inverse_beta: bool,
        eps: float,
    ) -> Tensor:
        del alpha, beta, logscale, is_inverse_beta, eps
        return torch.empty_like(x)

else:
    _launch_snake_channel = None
    _launch_snake_last_dim = None
    _snake_channel_op = None
    _snake_last_dim_op = None


def can_use_triton_snake_channel(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor | None = None,
    *,
    is_inverse_beta: bool = False,
) -> bool:
    if not HAS_TRITON or _snake_channel_op is None:
        return False
    if not x.is_cuda or alpha.device != x.device:
        return False
    if x.dtype != alpha.dtype or x.dtype not in SUPPORTED_DTYPES:
        return False
    if x.ndim < 2 or not _valid_1d_param_shape(alpha, x.shape[1]):
        return False
    if is_inverse_beta and beta is None:
        return False
    if beta is not None and (
        beta.device != x.device or beta.dtype != x.dtype or not _valid_1d_param_shape(beta, x.shape[1])
    ):
        return False
    if torch.is_grad_enabled() and (
        x.requires_grad or alpha.requires_grad or (beta is not None and beta.requires_grad)
    ):
        return False
    if x.numel() == 0:
        return True
    length = x.numel() // (x.shape[0] * x.shape[1])
    return length <= MAX_SNAKE_LENGTH


def can_use_triton_snake_last_dim(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor,
) -> bool:
    if not HAS_TRITON or _snake_last_dim_op is None:
        return False
    if not x.is_cuda or alpha.device != x.device or beta.device != x.device:
        return False
    if x.dtype != alpha.dtype or x.dtype != beta.dtype or x.dtype not in SUPPORTED_DTYPES:
        return False
    if x.ndim < 2:
        return False
    num_freq = x.shape[-1]
    if not _valid_1d_param_shape(alpha, num_freq) or not _valid_1d_param_shape(beta, num_freq):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or alpha.requires_grad or beta.requires_grad):
        return False
    if x.numel() == 0:
        return True
    is_cl = x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last)
    inner = x.shape[1] if is_cl else num_freq
    return inner <= MAX_SNAKE_LENGTH


def fused_snake_channel(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor | None = None,
    *,
    logscale: bool = False,
    is_inverse_beta: bool = False,
    eps: float = 1e-9,
) -> Tensor:
    """Compute channel-axis Snake / SnakeBeta using the fused Triton kernel on CUDA."""
    if can_use_triton_snake_channel(x, alpha, beta, is_inverse_beta=is_inverse_beta):
        assert _snake_channel_op is not None
        assert _launch_snake_channel is not None
        if torch.compiler.is_compiling():
            return _snake_channel_op(x, alpha, beta, logscale, is_inverse_beta, float(eps))
        return _launch_snake_channel(x, alpha, beta, logscale, is_inverse_beta, float(eps))
    return snake_channel_eager(
        x,
        alpha,
        beta,
        logscale=logscale,
        is_inverse_beta=is_inverse_beta,
        eps=eps,
    )


def fused_snake_last_dim(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor,
    *,
    logscale: bool = False,
    is_inverse_beta: bool = False,
    eps: float = 1e-9,
) -> Tensor:
    """Compute last-dimension SnakeBeta (NCHW or channels_last) using Triton on CUDA."""
    if can_use_triton_snake_last_dim(x, alpha, beta):
        assert _snake_last_dim_op is not None
        assert _launch_snake_last_dim is not None
        if torch.compiler.is_compiling():
            return _snake_last_dim_op(x, alpha, beta, logscale, is_inverse_beta, float(eps))
        return _launch_snake_last_dim(x, alpha, beta, logscale, is_inverse_beta, float(eps))
    return snake_last_dim_eager(
        x,
        alpha,
        beta,
        logscale=logscale,
        is_inverse_beta=is_inverse_beta,
        eps=eps,
    )


__all__ = [
    "HAS_TRITON",
    "MAX_SNAKE_LENGTH",
    "SNAKE_BLOCK_SIZE",
    "can_use_triton_snake_channel",
    "can_use_triton_snake_last_dim",
    "fused_snake_channel",
    "fused_snake_last_dim",
    "snake_channel_eager",
    "snake_last_dim_eager",
]
