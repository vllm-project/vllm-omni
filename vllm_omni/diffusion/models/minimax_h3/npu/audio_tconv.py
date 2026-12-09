# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import os
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

logger = init_logger(__name__)

AUDIO_TCONV_CONV1D_DISABLE_ENV = "VLLM_OMNI_MINIMAX_H3_DISABLED_AUDIO_TCONV_CONV1D"


_SUPPORTED_INPUT_DTYPES = (torch.float32, torch.bfloat16)


def _tconv_enabled_on_input(x: torch.Tensor) -> bool:
    return x.device.type == "npu" and x.dtype in _SUPPORTED_INPUT_DTYPES


def _conv_transpose1d_as_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: int,
    padding: int,
) -> torch.Tensor:
    out_dtype = x.dtype
    fp32_accum = out_dtype == torch.bfloat16 and bias is not None
    if fp32_accum:
        x, weight, bias = x.float(), weight.float(), bias.float()
    batch, _, length = x.shape
    kernel_size = weight.shape[-1]
    if kernel_size % stride:
        weight = F.pad(weight, (0, -kernel_size % stride))
    phase_taps = weight.shape[-1] // stride
    in_channels, out_channels = weight.shape[0], weight.shape[1]
    phase_weight = (
        weight.reshape(in_channels, out_channels, phase_taps, stride)
        .permute(1, 3, 0, 2)
        .flip(-1)
        .reshape(out_channels * stride, in_channels, phase_taps)
    )
    out = F.conv1d(x, phase_weight, padding=phase_taps - 1)
    out = out.reshape(batch, out_channels, stride, -1).transpose(2, 3).reshape(batch, out_channels, -1)
    output_length = (length - 1) * stride - 2 * padding + kernel_size
    out = out[..., padding : padding + output_length]
    if bias is not None:
        out = out + bias.reshape(1, -1, 1)
    if fp32_accum:
        out = out.to(out_dtype)
    return out


def _depthwise_upsample_as_conv1d(
    x: torch.Tensor,
    filter_: torch.Tensor,
    stride: int,
    pad: int,
    pad_left: int,
    pad_right: int,
    ratio: float,
) -> torch.Tensor:
    batch, channels, _ = x.shape
    kernel = filter_.expand(channels, -1, -1) if filter_.shape[0] == 1 else filter_
    original_kernel_size = kernel.shape[-1]
    kernel_size = original_kernel_size
    if kernel_size % stride:
        kernel = F.pad(kernel, (0, -kernel_size % stride))
    phase_taps = kernel.shape[-1] // stride
    phase_weight = (
        kernel.reshape(channels, 1, phase_taps, stride)
        .permute(0, 3, 1, 2)
        .flip(-1)
        .reshape(channels * stride, 1, phase_taps)
    )
    x = F.pad(x, (pad, pad), mode="replicate")
    out = F.conv1d(x, phase_weight, padding=phase_taps - 1, groups=channels)
    out = out.reshape(batch, channels, stride, -1).transpose(2, 3).reshape(batch, channels, -1)
    out = out * ratio
    stock_length = out.shape[-1] - (-original_kernel_size % stride)
    return out[..., pad_left : stock_length - pad_right]


def _patched_conv_transpose_forward(
    self: nn.ConvTranspose1d, x: torch.Tensor, output_size: list[int] | None = None
) -> torch.Tensor:
    if (
        _tconv_enabled_on_input(x)
        and x.dim() == 3
        and self.groups == 1
        and self.dilation[0] == 1
        and self.output_padding[0] == 0
        and output_size is None
    ):
        weight = self.weight
        if weight.dtype == x.dtype:
            return _conv_transpose1d_as_conv1d(x, weight, self.bias, self.stride[0], self.padding[0])
    return self._h3_orig_forward(x, output_size)


def _patched_upsample1d_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    if _tconv_enabled_on_input(x) and self.filter.dtype == x.dtype:
        return _depthwise_upsample_as_conv1d(
            x,
            self.filter,
            self.stride,
            self.pad,
            self.pad_left,
            self.pad_right,
            self.ratio,
        )
    return self._h3_orig_forward(x)


def _is_remote_upsample1d(module: nn.Module) -> bool:
    return (
        type(module).__name__ == "UpSample1d"
        and isinstance(getattr(module, "filter", None), torch.Tensor)
        and getattr(module, "filter").dim() == 3
        and hasattr(module, "pad_left")
        and hasattr(module, "ratio")
    )


def _capture_original_forward(module: nn.Module) -> None:
    if not hasattr(module, "_h3_orig_forward"):
        module._h3_orig_forward = module.forward


def _audio_tconv_disabled() -> bool:
    return os.environ.get(AUDIO_TCONV_CONV1D_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def install_audio_vae_tconv_conv1d(model: nn.Module) -> tuple[int, int]:
    if _audio_tconv_disabled():
        logger.info(
            "MiniMax-H3 audio VAE transposed-conv replacement disabled by %s=%s",
            AUDIO_TCONV_CONV1D_DISABLE_ENV,
            os.environ.get(AUDIO_TCONV_CONV1D_DISABLE_ENV),
        )
        return 0, 0
    upsample_patched = transpose_patched = 0
    for module in model.modules():
        if isinstance(module, nn.ConvTranspose1d):
            _capture_original_forward(module)
            module.forward = types.MethodType(_patched_conv_transpose_forward, module)
            transpose_patched += 1
        elif _is_remote_upsample1d(module):
            _capture_original_forward(module)
            module.forward = types.MethodType(_patched_upsample1d_forward, module)
            upsample_patched += 1
    logger.info(
        "MiniMax-H3 audio VAE transposed-conv replacement installed "
        "(default, kill switch %s): %d stage ConvTranspose1d + %d UpSample1d "
        "resamplers now evaluate as phase-decomposed conv1d on NPU FP32/BF16",
        AUDIO_TCONV_CONV1D_DISABLE_ENV,
        transpose_patched,
        upsample_patched,
    )
    return upsample_patched, transpose_patched


__all__ = [
    "AUDIO_TCONV_CONV1D_DISABLE_ENV",
    "install_audio_vae_tconv_conv1d",
]
