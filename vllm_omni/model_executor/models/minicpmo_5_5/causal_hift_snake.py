# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zero-ULP IEEE-754 FP32 fused Triton Snake activation for CausalHiFTGenerator."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)

_TRITON_KERNEL: Any = None  # None=uninitialized, False=unavailable, callable=ready
_TRITON_LAUNCH_FAILED = False


def _get_snake_fp32_kernel() -> Any:
    global _TRITON_KERNEL
    if _TRITON_KERNEL is not None:
        return None if _TRITON_KERNEL is False else _TRITON_KERNEL
    if torch.version.hip is not None:
        _TRITON_KERNEL = False
        return None
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:
        _TRITON_KERNEL = False
        return None

    @triton.jit
    def _snake_fp32_exact_kernel(
        x_ptr,
        alpha_ptr,
        y_ptr,
        c_dim,
        t_dim,
        eps,
        logscale: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        channel = row % c_dim
        alpha = tl.load(alpha_ptr + channel)
        if logscale:
            alpha = libdevice.exp(alpha)
        # Single scalar IEEE-754 division per CTA (amortized over block elements);
        # stateless so in-place alpha updates or reloads never stale a cache.
        inv_alpha = tl.div_rn(1.0, alpha + eps)
        offs = tl.program_id(1).to(tl.int64) * block + tl.arange(0, block)
        mask = offs < t_dim
        ptrs = row * t_dim + offs
        xv = tl.load(x_ptr + ptrs, mask=mask, other=0.0)
        sn = libdevice.sin(xv * alpha)
        sq = sn * sn
        prod = inv_alpha * sq
        # Prevent LLVM/PTX FMA contraction of (xv + inv_alpha * sq) so output
        # matches PyTorch eager FP32 mul.rn + add.rn to exact 0 ULP.
        y = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [xv, prod],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        tl.store(y_ptr + ptrs, y, mask=mask)

    _TRITON_KERNEL = _snake_fp32_exact_kernel
    return _TRITON_KERNEL


def _block_size(t_dim: int) -> int:
    if t_dim <= 256:
        return 256
    if t_dim <= 512:
        return 512
    return 1024


def fused_snake_fp32_exact(
    x: torch.Tensor,
    alpha: torch.Tensor,
    *,
    eps: float = 1e-9,
    logscale: bool = False,
) -> torch.Tensor | None:
    """Run exact 0-ULP FP32 Snake ``x + (1/(alpha_eff+eps)) * sin(x*alpha_eff)^2`` on CUDA."""
    if not x.is_cuda or x.dtype != torch.float32:
        return None
    kernel = _get_snake_fp32_kernel()
    if kernel is None:
        return None
    if x.ndim != 3 or not x.is_contiguous() or x.numel() == 0:
        return None
    if (
        not isinstance(alpha, torch.Tensor)
        or not alpha.is_cuda
        or alpha.dtype != torch.float32
        or alpha.device != x.device
        or alpha.ndim != 1
        or not alpha.is_contiguous()
    ):
        return None
    batch, channels, t_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if alpha.shape != (channels,):
        return None
    rows = batch * channels
    if rows <= 0 or rows > 0x7FFFFFFF or t_dim <= 0:
        return None
    block = _block_size(t_dim)
    grid_t = (t_dim + block - 1) // block
    if grid_t > 0xFFFF:
        return None
    global _TRITON_LAUNCH_FAILED
    if _TRITON_LAUNCH_FAILED:
        return None
    out = torch.empty_like(x)
    # Triton uses the active CUDA device for its launch.  The tensor device is
    # not necessarily the thread's current device in multi-GPU serving.
    try:
        with torch.accelerator.device_index(x.device.index):
            kernel[(rows, grid_t)](
                x,
                alpha,
                out,
                channels,
                t_dim,
                float(eps),
                logscale=bool(logscale),
                block=block,
            )
    except Exception as exc:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise
        if not isinstance(exc, torch.OutOfMemoryError):
            _TRITON_LAUNCH_FAILED = True
            logger.warning("Disabling fused Snake Triton kernel after runtime error: %s", exc)
        # A missing CUDA/PTX feature or an incompatible Triton version must
        # preserve the original Snake path rather than break model serving.
        return None
    return out


def patch_causal_hift_snakes(hift: nn.Module) -> int:
    """Patch ``stepaudio2.causal_vocoder.activation.Snake`` layers with 0-ULP Triton fusion."""
    if _get_snake_fp32_kernel() is None:
        return 0
    try:
        from stepaudio2.causal_vocoder.activation import Snake as CausalSnake
    except Exception:
        return 0

    patched = 0
    for module in hift.modules():
        if type(module) is not CausalSnake:
            continue
        if getattr(module, "_omni_snake_fused", False):
            continue
        orig_forward = module.forward

        def _make_forward(orig_fn):
            def _fast_snake_forward(self_m: nn.Module, x: torch.Tensor) -> torch.Tensor:
                if (
                    not self_m.training
                    and not torch.is_grad_enabled()
                    and not torch.compiler.is_compiling()
                    and x.is_cuda
                    and x.dtype == torch.float32
                    and x.ndim == 3
                    and x.is_contiguous()
                    and x.numel() > 0
                ):
                    alpha = getattr(self_m, "alpha", None)
                    if alpha is not None:
                        out = fused_snake_fp32_exact(
                            x,
                            alpha,
                            eps=float(getattr(self_m, "no_div_by_zero", 1e-9)),
                            logscale=bool(getattr(self_m, "alpha_logscale", False)),
                        )
                        if out is not None:
                            return out
                return orig_fn(x)

            return _fast_snake_forward

        module.forward = _make_forward(orig_forward).__get__(module, type(module))
        module._omni_snake_bound_forward = module.forward
        module._omni_snake_fused = True
        patched += 1
    return patched
