# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend A3 native INT4/INT8 linear modules and TP linear method."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import TypeVar

import torch
from torch import nn
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import BaseInt8LinearMethod, DiffusionInt8Config

_M = TypeVar("_M", bound=nn.Module)
_TFn = Callable[[torch.Tensor], torch.Tensor]
_PRESERVED_PARAMS = ("weight_scale", "qmm_scale", "weight", "packed_weight")


def _apply_preserving_scales(module: _M, original: Callable[[_TFn, bool], _M], fn: _TFn, recurse: bool = True) -> _M:
    """Preserve FP32 scales and packed integer dtypes across .to(device)/dtype casts."""
    saved = {k: module._parameters.pop(k) for k in _PRESERVED_PARAMS if k in module._parameters}
    try:
        result = original(fn, recurse)
        probe = next((v for v in saved.values() if v is not None), None)
        if probe is not None:
            target_dev = fn(torch.empty(0, device=probe.device)).device
            for v in saved.values():
                if v is not None and v.device != target_dev:
                    v.data = v.data.to(device=target_dev)
        return result
    finally:
        for k, v in saved.items():
            module.register_parameter(k, v)


def _integer_layer_apply(module: nn.Module, fn: _TFn, recurse: bool = True) -> nn.Module:
    orig: Callable[[_TFn, bool], nn.Module] = getattr(module, "_integer_original_apply")
    return _apply_preserving_scales(module, orig, fn, recurse)


class NativeIntLinear(nn.Module):
    """Quantized Linear storing packed_weight and FP32 channel scales without mutating globals."""

    def __init__(self, linear: nn.Linear, bits: int, weight: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        from vllm_omni.platforms.npu.quant.minimax_h3_int import prepare_integer_weight

        self.in_features, self.out_features, self.bits = linear.in_features, linear.out_features, bits
        if weight.shape != (self.out_features, self.in_features):
            raise ValueError("integer checkpoint does not match Linear shape")
        q, s, qs = prepare_integer_weight(weight, scale, bits)
        dev = linear.weight.device
        self.packed_weight = nn.Parameter(q.to(dev), requires_grad=False)
        self.weight_scale = nn.Parameter(s.to(dev), requires_grad=False)
        self.register_parameter("qmm_scale", None if qs is None else nn.Parameter(qs.to(dev), requires_grad=False))
        self.register_parameter("bias", linear.bias)

    def _apply(self, fn: _TFn, recurse: bool = True) -> NativeIntLinear:
        return _apply_preserving_scales(self, super()._apply, fn, recurse)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm_omni.platforms.npu.quant.minimax_h3_int import native_int_linear

        n, k = self.out_features, self.in_features
        return native_int_linear(x, self.packed_weight, self.weight_scale, self.bits, self.bias, n, k, self.qmm_scale)


class NativeIntLinearMethod(BaseInt8LinearMethod):
    """TP-aware serialized INT4/INT8 method preserving exact codes and FP32 scales."""

    def __init__(self, bits: int) -> None:
        super().__init__(DiffusionInt8Config(is_checkpoint_int8_serialized=True))
        if bits not in (4, 8):
            raise ValueError("native integer method requires bits=4 or 8")
        self.bits = bits

    def create_weights(self, layer: nn.Module, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        layer._integer_original_apply = layer._apply
        layer._apply = MethodType(_integer_layer_apply, layer)  # type: ignore[method-assign]

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        from vllm_omni.platforms.npu.quant.minimax_h3_int import prepare_integer_weight

        q, s, qs = prepare_integer_weight(layer.weight, layer.weight_scale, self.bits)
        dev = layer.weight.device
        replace_parameter(layer, "weight", q.to(dev))
        replace_parameter(layer, "weight_scale", s.to(dev))
        layer.register_parameter("qmm_scale", None if qs is None else nn.Parameter(qs.to(dev), requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm_omni.platforms.npu.quant.minimax_h3_int import native_int_linear

        n, k = layer.output_size_per_partition, layer.input_size_per_partition
        return native_int_linear(x, layer.weight, layer.weight_scale, self.bits, bias, n, k, layer.qmm_scale)
