# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict IEEE-754 FP32 Triton implicit-GEMM CausalConv1d for CausalHiFTGenerator."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)

_TRITON_KERNEL: Any = None  # None=uninitialized, False=unavailable, callable=ready
_TRITON_LAUNCH_FAILED = False


def _get_causal_conv1d_ieee_kernel() -> Any:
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
    def _causal_conv1d_ieee_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        res_ptr,
        snake_alpha_ptr,
        y_ptr,
        c_out,
        c_in,
        t_dim,
        k_size,
        dilation,
        snake_eps,
        has_bias: tl.constexpr,
        has_res: tl.constexpr,
        has_snake: tl.constexpr,
        snake_logscale: tl.constexpr,
        block_m: tl.constexpr,
        block_n: tl.constexpr,
        block_k: tl.constexpr,
        y_snake_ptr=None,
        t_in_dim=0,
        upsample_factor: tl.constexpr = 1,
        has_dual_snake: tl.constexpr = False,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        b_idx = tl.program_id(2).to(tl.int64)

        m_offs = pid_m * block_m + tl.arange(0, block_m)
        t_offs = pid_n * block_n + tl.arange(0, block_n)
        t_out_mask = t_offs < t_dim

        acc = tl.zeros((block_m, block_n), dtype=tl.float32)
        c_in_i64 = c_in.to(tl.int64)
        c_out_i64 = c_out.to(tl.int64)
        t_dim_i64 = t_dim.to(tl.int64)
        if upsample_factor > 1:
            t_in_i64 = t_in_dim.to(tl.int64)
        else:
            t_in_i64 = t_dim_i64
        x_base = x_ptr + b_idx * c_in_i64 * t_in_i64
        w_tap_stride = c_out_i64 * c_in_i64

        for tap in range(k_size):
            shift = (k_size - 1 - tap) * dilation
            # Cast before subtraction: t_offs is normally int32, while a
            # large causal shift must not wrap before the bounds check.
            t_src = t_offs.to(tl.int64) - shift
            t_valid = (t_src >= 0) & (t_src < t_dim_i64)
            # Keep masked loads from forming a negative address even when
            # the causal shift is larger than the entire input.
            safe_t_src = tl.maximum(t_src, 0)
            if upsample_factor > 1:
                # t_dim <= 1 << 30 guarantees safe_t_src fits in int32; fast
                # 32-bit constant division avoids slow 64-bit div.s64.
                safe_t_load = (safe_t_src.to(tl.int32) // upsample_factor).to(tl.int64)
            else:
                safe_t_load = safe_t_src
            w_tap = w_ptr + tap * w_tap_stride
            for c0 in range(0, c_in, block_k):
                k_offs = c0 + tl.arange(0, block_k)
                w_tile = tl.load(w_tap + m_offs[:, None].to(tl.int64) * c_in_i64 + k_offs[None, :].to(tl.int64))
                x_ptrs = x_base + k_offs[:, None].to(tl.int64) * t_in_i64 + safe_t_load[None, :]
                x_tile = tl.load(x_ptrs, mask=t_valid[None, :], other=0.0)
                acc = tl.dot(w_tile, x_tile, acc, input_precision="ieee")

        if has_bias:
            bias = tl.load(b_ptr + m_offs)
            acc = acc + bias[:, None]
        if has_res:
            r_ptrs = (
                res_ptr + (b_idx * c_out_i64 + m_offs[:, None].to(tl.int64)) * t_dim_i64 + t_offs[None, :].to(tl.int64)
            )
            acc = acc + tl.load(r_ptrs, mask=t_out_mask[None, :], other=0.0)
        y_ptrs = y_ptr + (b_idx * c_out_i64 + m_offs[:, None].to(tl.int64)) * t_dim_i64 + t_offs[None, :].to(tl.int64)
        if has_dual_snake:
            tl.store(y_ptrs, acc, mask=t_out_mask[None, :])
            alpha = tl.load(snake_alpha_ptr + m_offs)
            if snake_logscale:
                alpha = libdevice.exp(alpha)
            inv_alpha = tl.div_rn(1.0, alpha + snake_eps)
            sn = libdevice.sin(acc * alpha[:, None])
            sq = sn * sn
            prod = inv_alpha[:, None] * sq
            acc_s = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [acc, prod],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            ys_ptrs = (
                y_snake_ptr
                + (b_idx * c_out_i64 + m_offs[:, None].to(tl.int64)) * t_dim_i64
                + t_offs[None, :].to(tl.int64)
            )
            tl.store(ys_ptrs, acc_s, mask=t_out_mask[None, :])
        else:
            if has_snake:
                alpha = tl.load(snake_alpha_ptr + m_offs)
                if snake_logscale:
                    alpha = libdevice.exp(alpha)
                inv_alpha = tl.div_rn(1.0, alpha + snake_eps)
                sn = libdevice.sin(acc * alpha[:, None])
                sq = sn * sn
                prod = inv_alpha[:, None] * sq
                # Match causal_hift_snake.py exact 0-ULP FP32 mul.rn + add.rn without FMA contraction.
                acc = tl.inline_asm_elementwise(
                    "add.rn.f32 $0, $1, $2;",
                    "=f,f,f",
                    [acc, prod],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
            tl.store(y_ptrs, acc, mask=t_out_mask[None, :])

    _TRITON_KERNEL = _causal_conv1d_ieee_kernel
    return _TRITON_KERNEL


def _has_hooks_or_parametrizations(conv: nn.Module) -> bool:
    return bool(
        getattr(conv, "_forward_pre_hooks", None)
        or getattr(conv, "_forward_hooks", None)
        or getattr(conv, "parametrizations", None)
    )


def _is_eligible_left_causal_conv(conv: nn.Module) -> bool:
    if not isinstance(conv, nn.Conv1d) or _has_hooks_or_parametrizations(conv):
        return False
    c_in = int(conv.in_channels)
    c_out = int(conv.out_channels)
    k_size = int(conv.kernel_size[0])
    dilation = int(conv.dilation[0])
    return (
        c_in > 0
        and c_in % 16 == 0
        and c_out > 0
        and c_out % 64 == 0
        and k_size > 0
        and dilation > 0
        and conv.stride == (1,)
        and conv.groups == 1
        and conv.padding == (0,)
        and conv.padding_mode == "zeros"
        and int(getattr(conv, "causal_padding", -1)) == (k_size - 1) * dilation
    )


def _get_packed_weight_koc(conv: nn.Conv1d) -> torch.Tensor | None:
    """Return contiguous ``(K, C_out, C_in)`` FP32 weight, refreshing on weight mutation."""
    weight = conv.weight
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda or weight.dtype != torch.float32 or weight.ndim != 3:
        return None
    is_inf = weight.is_inference()
    sig = (
        id(weight),
        int(weight.data_ptr()),
        None if is_inf else int(getattr(weight, "_version", -1)),
        str(weight.device),
        weight.dtype,
        tuple(weight.shape),
    )
    cached = getattr(conv, "_omni_packed_weight_koc", None)
    if not is_inf and getattr(conv, "_omni_packed_weight_sig", None) == sig and cached is not None:
        return cached

    # Inference tensors have no version counter, so an in-place update made in
    # inference mode cannot invalidate a persistent packed copy.  Repack them
    # on every use, and query capture state on the weight's device so a graph
    # pool allocation is never retained on the module.
    with torch.accelerator.device_index(weight.device.index):
        is_capturing = torch.cuda.is_current_stream_capturing()
    with torch.no_grad():
        packed = weight.detach().permute(2, 0, 1).contiguous()
    if not is_inf and not is_capturing:
        conv._omni_packed_weight_sig = sig
        conv._omni_packed_weight_koc = packed
    return packed


def _select_causal_conv_tile(
    b_dim: int,
    c_in: int,
    c_out: int,
    t_dim: int,
    *,
    dual_snake: bool = False,
) -> tuple[int, int, int, int, int]:
    """Select strict-IEEE FP32 Triton tile/stage schedule without altering K-order."""
    if b_dim <= 2 and c_in % 32 == 0:
        if t_dim <= 128:
            return 16, 32, 32, 8, 3
        if c_out >= 256 and t_dim <= 512:
            return 16, 32, 32, 4, 3
        if t_dim <= 1024:
            return 32, 32, 32, 4, 3
        return 32, 64, 32, 4, 3
    if not dual_snake and b_dim >= 16 and c_in >= 512 and c_out >= 256 and t_dim >= 256:
        return 64, 128, 16, 4, 3
    return 64, 64, 16, 4, 3


def _fused_nearest_upsample_factor(module: nn.Module) -> int:
    """Return integer nearest-neighbor scale factor in [2, 5] when fusion beats separate upsample."""
    up = getattr(module, "upsample", None)
    if (
        type(up) is not nn.Upsample
        or up.training
        or _has_hooks_or_parametrizations(up)
        or getattr(up, "mode", None) != "nearest"
        or getattr(up, "size", None) is not None
    ):
        return 1
    sf = getattr(up, "scale_factor", None)
    if isinstance(sf, (int, float)) and not isinstance(sf, bool):
        sf_int = int(sf)
        if sf == sf_int and 2 <= sf_int <= 5:
            return sf_int
    return 1


def fused_causal_conv1d_ieee(
    x: torch.Tensor,
    weight_koc: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int = 1,
    residual: torch.Tensor | None = None,
    snake_alpha: torch.Tensor | None = None,
    snake_eps: float = 1e-9,
    snake_logscale: bool = False,
    dual_snake: bool = False,
    upsample_factor: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Strict IEEE-754 FP32 left-padded CausalConv1d (+ optional residual / 0-ULP Snake / nearest upsample)."""
    if not x.is_cuda or x.dtype != torch.float32:
        return None
    kernel = _get_causal_conv1d_ieee_kernel()
    if kernel is None:
        return None
    if x.ndim != 3 or not x.is_contiguous() or x.numel() == 0:
        return None
    if (
        not weight_koc.is_cuda
        or weight_koc.dtype != torch.float32
        or weight_koc.device != x.device
        or weight_koc.ndim != 3
        or not weight_koc.is_contiguous()
    ):
        return None

    up_factor = int(upsample_factor)
    if up_factor <= 0 or (dual_snake and snake_alpha is None):
        return None

    b_dim, c_in, t_in_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    t_dim = t_in_dim * up_factor
    k_size, c_out, w_cin = int(weight_koc.shape[0]), int(weight_koc.shape[1]), int(weight_koc.shape[2])
    if (
        w_cin != c_in
        or c_in <= 0
        or c_in % 16 != 0
        or c_in > 0x7FFFFFFF
        or c_out <= 0
        or c_out % 64 != 0
        or t_in_dim <= 0
        or t_dim <= 0
        or t_dim > (1 << 30)
        or k_size <= 0
        or k_size > 0x7FFFFFFF
        or dilation <= 0
        or dilation > 0x7FFFFFFF
        or 1 + (k_size - 1) * dilation > 0x7FFFFFFF
    ):
        return None

    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.float32
        or bias.device != x.device
        or not bias.is_contiguous()
        or bias.shape != (c_out,)
    ):
        return None

    if residual is not None and (
        not residual.is_cuda
        or residual.dtype != torch.float32
        or residual.device != x.device
        or not residual.is_contiguous()
        or residual.shape != (b_dim, c_out, t_dim)
    ):
        return None

    if snake_alpha is not None and (
        not isinstance(snake_alpha, torch.Tensor)
        or not snake_alpha.is_cuda
        or snake_alpha.dtype != torch.float32
        or snake_alpha.device != x.device
        or snake_alpha.ndim != 1
        or not snake_alpha.is_contiguous()
        or snake_alpha.shape != (c_out,)
    ):
        return None

    max_i64 = (1 << 63) - 1
    if b_dim * c_in * t_in_dim > max_i64 or k_size * c_out * c_in > max_i64 or b_dim * c_out * t_dim > max_i64:
        return None

    block_m, block_n, block_k, num_warps, num_stages = _select_causal_conv_tile(
        b_dim, c_in, c_out, t_dim, dual_snake=dual_snake
    )

    grid_n = (t_dim + block_n - 1) // block_n
    grid_m = c_out // block_m
    if grid_n <= 0 or grid_n > 0x7FFFFFFF or grid_m <= 0 or grid_m > 0xFFFF or b_dim > 0xFFFF:
        return None

    global _TRITON_LAUNCH_FAILED
    if _TRITON_LAUNCH_FAILED:
        return None
    out = torch.empty((b_dim, c_out, t_dim), device=x.device, dtype=x.dtype)
    out_snake = torch.empty((b_dim, c_out, t_dim), device=x.device, dtype=x.dtype) if dual_snake else out
    try:
        with torch.accelerator.device_index(x.device.index):
            kernel[(grid_n, grid_m, b_dim)](
                x,
                weight_koc,
                bias if bias is not None else x,
                residual if residual is not None else x,
                snake_alpha if snake_alpha is not None else x,
                out,
                c_out,
                c_in,
                t_dim,
                k_size,
                int(dilation),
                float(snake_eps),
                has_bias=bias is not None,
                has_res=residual is not None,
                has_snake=(snake_alpha is not None) and (not dual_snake),
                snake_logscale=bool(snake_logscale),
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                y_snake_ptr=out_snake,
                t_in_dim=t_in_dim,
                upsample_factor=up_factor,
                has_dual_snake=bool(dual_snake),
                num_warps=num_warps,
                num_stages=num_stages,
            )
    except Exception as exc:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise
        if not isinstance(exc, torch.OutOfMemoryError):
            _TRITON_LAUNCH_FAILED = True
            logger.warning("Disabling fused CausalConv1d Triton kernel after runtime error: %s", exc)
        return None
    return (out, out_snake) if dual_snake else out


def _try_conv_module(
    conv: nn.Conv1d,
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    snake_alpha: torch.Tensor | None = None,
    snake_eps: float = 1e-9,
    snake_logscale: bool = False,
    dual_snake: bool = False,
    upsample_factor: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    if (
        conv.training
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or _has_hooks_or_parametrizations(conv)
        or not x.is_cuda
        or x.dtype != torch.float32
    ):
        return None
    w_koc = _get_packed_weight_koc(conv)
    if w_koc is None:
        return None
    return fused_causal_conv1d_ieee(
        x,
        w_koc,
        conv.bias,
        dilation=int(conv.dilation[0]),
        residual=residual,
        snake_alpha=snake_alpha,
        snake_eps=snake_eps,
        snake_logscale=snake_logscale,
        dual_snake=dual_snake,
        upsample_factor=upsample_factor,
    )


def _extract_eligible_snake(
    act: nn.Module,
    x: torch.Tensor,
    snake_cls: type[nn.Module] | None,
) -> tuple[torch.Tensor, float, bool] | None:
    if snake_cls is None or type(act) is not snake_cls or act.training or _has_hooks_or_parametrizations(act):
        return None
    if "forward" in act.__dict__ and act.forward != getattr(act, "_omni_snake_bound_forward", None):
        return None
    alpha = getattr(act, "alpha", None)
    if (
        not isinstance(alpha, torch.Tensor)
        or not alpha.is_cuda
        or alpha.dtype != torch.float32
        or alpha.device != x.device
        or alpha.ndim != 1
        or not alpha.is_contiguous()
    ):
        return None
    return (
        alpha,
        float(getattr(act, "no_div_by_zero", 1e-9)),
        bool(getattr(act, "alpha_logscale", False)),
    )


def patch_causal_hift_convs(hift: nn.Module) -> int:
    """Patch eligible FP32 CausalHiFT ResBlocks and CausalConv1dUpsample modules."""
    if _get_causal_conv1d_ieee_kernel() is None:
        return 0
    try:
        from stepaudio2.causal_vocoder.convolution import CausalConv1d, CausalConv1dUpsample
        from stepaudio2.causal_vocoder.generator import ResBlock
    except Exception:
        return 0
    try:
        from stepaudio2.causal_vocoder.activation import Snake as CausalSnake
    except Exception:
        CausalSnake = None

    patched = 0
    patched_conv_ids: set[int] = set()

    # 1. Patch ResBlocks (72 CausalConv1d + 36 fused 0-ULP Snake epilogues + 36 fused residual adds).
    for module in hift.modules():
        if type(module) is not ResBlock or getattr(module, "_omni_conv_fused", False):
            continue
        convs1 = list(module.convs1)
        convs2 = list(module.convs2)
        if not convs1 or len(convs1) != len(convs2):
            continue
        if not all(
            type(c) is CausalConv1d and getattr(c, "causal_type", None) == "left" and _is_eligible_left_causal_conv(c)
            for c in (*convs1, *convs2)
        ):
            continue
        for c in (*convs1, *convs2):
            _get_packed_weight_koc(c)
            c._omni_conv_fused = True
            patched_conv_ids.add(id(c))
        orig_rb_forward = module.forward

        def _make_rb_forward(orig_fn):
            def _fast_rb_forward(self_rb: nn.Module, x: torch.Tensor) -> torch.Tensor:
                if (
                    self_rb.training
                    or torch.is_grad_enabled()
                    or torch.compiler.is_compiling()
                    or not x.is_cuda
                    or x.dtype != torch.float32
                ):
                    return orig_fn(x)
                n_layers = len(self_rb.convs1)
                # Gate dual-output c2+Snake off for B>16 & C<128 where 64x128 tiles
                # without dual store avoid register pressure on stage 2.
                use_dual = x.ndim == 3 and (int(x.shape[0]) <= 16 or int(x.shape[1]) >= 128)
                xt_next: torch.Tensor | None = None
                for idx in range(n_layers):
                    c1 = self_rb.convs1[idx]
                    c2 = self_rb.convs2[idx]
                    act2 = self_rb.activations2[idx]
                    xt = self_rb.activations1[idx](x) if xt_next is None else xt_next
                    xt_next = None
                    snake_cfg = _extract_eligible_snake(act2, xt, CausalSnake)
                    if snake_cfg is not None:
                        out1 = _try_conv_module(
                            c1,
                            xt,
                            snake_alpha=snake_cfg[0],
                            snake_eps=snake_cfg[1],
                            snake_logscale=snake_cfg[2],
                        )
                        if isinstance(out1, torch.Tensor):
                            xt = out1
                        else:
                            out1 = _try_conv_module(c1, xt)
                            xt = act2(out1 if isinstance(out1, torch.Tensor) else c1(xt))
                    else:
                        out1 = _try_conv_module(c1, xt)
                        xt = act2(out1 if isinstance(out1, torch.Tensor) else c1(xt))
                    if use_dual and idx + 1 < n_layers:
                        next_snake = _extract_eligible_snake(self_rb.activations1[idx + 1], x, CausalSnake)
                        if next_snake is not None:
                            dual_out = _try_conv_module(
                                c2,
                                xt,
                                residual=x,
                                snake_alpha=next_snake[0],
                                snake_eps=next_snake[1],
                                snake_logscale=next_snake[2],
                                dual_snake=True,
                            )
                            if isinstance(dual_out, tuple):
                                x, xt_next = dual_out
                                continue
                    out2 = _try_conv_module(c2, xt, residual=x)
                    x = out2 if isinstance(out2, torch.Tensor) else (c2(xt) + x)
                return x

            return _fast_rb_forward

        module.forward = _make_rb_forward(orig_rb_forward).__get__(module, type(module))
        module._omni_conv_fused = True
        patched += len(convs1) + len(convs2)

    # 2. Patch CausalConv1dUpsample (ups.0/1/2) and remaining standalone left CausalConv1d.
    for module in hift.modules():
        if id(module) in patched_conv_ids or getattr(module, "_omni_conv_fused", False):
            continue
        if (
            type(module) is CausalConv1dUpsample
            and getattr(module, "causal_type", "left") == "left"
            and _is_eligible_left_causal_conv(module)
        ):
            _get_packed_weight_koc(module)
            orig_up_forward = module.forward

            def _make_up_forward(orig_fn):
                def _fast_up_forward(self_m: nn.Module, x: torch.Tensor, cache: torch.Tensor | None = None):
                    if (
                        (cache is None or (cache.ndim >= 3 and cache.size(2) == 0))
                        and not self_m.training
                        and not torch.is_grad_enabled()
                        and not torch.compiler.is_compiling()
                        and x.is_cuda
                        and x.dtype == torch.float32
                    ):
                        up_factor = _fused_nearest_upsample_factor(self_m)
                        if up_factor > 1:
                            out = _try_conv_module(self_m, x, upsample_factor=up_factor)
                            if isinstance(out, torch.Tensor):
                                return out
                        xu = self_m.upsample(x)
                        out = _try_conv_module(self_m, xu)
                        if isinstance(out, torch.Tensor):
                            return out
                    return orig_fn(x) if cache is None else orig_fn(x, cache)

                return _fast_up_forward

            module.forward = _make_up_forward(orig_up_forward).__get__(module, type(module))
            module._omni_conv_fused = True
            patched += 1
        elif (
            type(module) is CausalConv1d
            and getattr(module, "causal_type", None) == "left"
            and _is_eligible_left_causal_conv(module)
        ):
            _get_packed_weight_koc(module)
            orig_c_forward = module.forward

            def _make_c_forward(orig_fn):
                def _fast_c_forward(self_m: nn.Module, x: torch.Tensor, cache: torch.Tensor | None = None):
                    if cache is None or (cache.ndim >= 3 and cache.size(2) == 0):
                        out = _try_conv_module(self_m, x)
                        if out is not None:
                            return out
                    return orig_fn(x) if cache is None else orig_fn(x, cache)

                return _fast_c_forward

            module.forward = _make_c_forward(orig_c_forward).__get__(module, type(module))
            module._omni_conv_fused = True
            patched += 1

    return patched
