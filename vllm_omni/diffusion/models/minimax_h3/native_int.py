# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-local H3 checkpoint contract and Ascend A3 INT4/INT8 dispatch."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import TYPE_CHECKING, TypeVar

import torch
from torch import nn
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import BaseInt8LinearMethod, DiffusionInt8Config

from .native_mx import H3NativeMXConfig, NativeMXLinear, _install_native_mx_audio_attention, logger
from .offline_quantization import INT4_SCHEME, INT8_SCHEME, INT_SCHEMES, require_native_int_device

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint

_M = TypeVar("_M", bound=nn.Module)


def _prepare_npu_int_weight(
    weight: torch.Tensor, scale: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from vllm_omni.platforms.npu.quant.minimax_h3_int import prepare_integer_weight

    return prepare_integer_weight(weight, scale, bits)


def _dispatch_npu_int_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    bias: torch.Tensor | None,
    logical_n: int,
    logical_k: int,
    qmm_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    from vllm_omni.platforms.npu.quant.minimax_h3_int import native_int_linear

    return native_int_linear(x, weight, scale, bits, bias, logical_n, logical_k, qmm_scale)


def _apply_preserving_scales(
    module: _M,
    original: Callable[[Callable[[torch.Tensor], torch.Tensor], bool], _M],
    fn: Callable[[torch.Tensor], torch.Tensor],
    recurse: bool = True,
) -> _M:
    """Keep FP32 weight_scale/qmm_scale out of .half()/.bfloat16() casts, syncing device only."""
    scales = {k: module._parameters.pop(k) for k in ("weight_scale", "qmm_scale") if k in module._parameters}
    try:
        result = original(fn, recurse)
        weight = module._parameters.get("weight")
        if weight is None:
            weight = module._parameters.get("packed_weight")
        for k, v in scales.items():
            if v is not None and weight is not None:
                v.data = v.data.to(device=weight.device)
            module.register_parameter(k, v)
        return result
    except BaseException:
        module._parameters.update(scales)
        raise


def _integer_layer_apply(
    module: nn.Module, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
) -> nn.Module:
    original: Callable[[Callable[[torch.Tensor], torch.Tensor], bool], nn.Module] = getattr(
        module, "_h3_integer_original_apply"
    )
    return _apply_preserving_scales(module, original, fn, recurse)


class NativeIntLinear(NativeMXLinear):
    """VAE Linear storing packed_weight and FP32 channel scales without mutating globals."""

    def __init__(self, linear: nn.Linear, bits: int, weight: torch.Tensor, scale: torch.Tensor) -> None:
        nn.Module.__init__(self)
        self.in_features, self.out_features, self.bits = linear.in_features, linear.out_features, bits
        if weight.shape != (self.out_features, self.in_features):
            raise ValueError("integer VAE checkpoint does not match Linear shape")
        q, s, qs = _prepare_npu_int_weight(weight, scale, bits)
        dev = linear.weight.device
        self.packed_weight = nn.Parameter(q.to(dev), requires_grad=False)
        self.weight_scale = nn.Parameter(s.to(dev), requires_grad=False)
        self.register_parameter("qmm_scale", None if qs is None else nn.Parameter(qs.to(dev), requires_grad=False))
        self.register_parameter("bias", linear.bias)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> NativeIntLinear:
        return _apply_preserving_scales(self, super()._apply, fn, recurse)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("native INT input does not match logical Linear width")
        return _dispatch_npu_int_linear(
            x,
            self.packed_weight,
            self.weight_scale,
            self.bits,
            self.bias,
            self.out_features,
            self.in_features,
            self.qmm_scale,
        )


def install_native_int_vae(model: nn.Module, checkpoint: OfflineComponentCheckpoint, device: torch.device) -> int:
    """Replace delivery-quantized VAE Linear modules before transfer or staging."""
    require_native_int_device(device)
    count = 0
    for name in checkpoint.tensors:
        scheme = checkpoint.description.get(name, "FLOAT")
        if not name.endswith(".weight") or scheme not in INT_SCHEMES:
            continue
        path = name.removesuffix(".weight")
        linear = model.get_submodule(path)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"native INT VAE weight does not target Linear: {path}")
        weight, scale = checkpoint.integer_weight(name)
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child, NativeIntLinear(linear, 4 if scheme == INT4_SCHEME else 8, weight, scale))
        count += 1
    if count:
        _install_native_mx_audio_attention(model)
    logger.info("Installed H3 native INT VAE mode=%s matrices=%d", checkpoint.execution_mode, count)
    return count


class NativeIntLinearMethod(BaseInt8LinearMethod):
    """TP-aware serialized INT4/INT8 method preserving exact codes and FP32 scales."""

    def __init__(self, bits: int) -> None:
        super().__init__(DiffusionInt8Config(is_checkpoint_int8_serialized=True))
        if bits not in (4, 8):
            raise ValueError("native integer method requires bits=4 or 8")
        self.bits = bits

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: object,
    ) -> None:
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        layer._h3_integer_original_apply = layer._apply
        layer._apply = MethodType(_integer_layer_apply, layer)  # type: ignore[method-assign]

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        q, s, qs = _prepare_npu_int_weight(layer.weight, layer.weight_scale, self.bits)
        dev = layer.weight.device
        replace_parameter(layer, "weight", q.to(dev))
        replace_parameter(layer, "weight_scale", s.to(dev))
        layer.register_parameter("qmm_scale", None if qs is None else nn.Parameter(qs.to(dev), requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return _dispatch_npu_int_linear(
            x,
            layer.weight,
            layer.weight_scale,
            self.bits,
            bias,
            layer.output_size_per_partition,
            layer.input_size_per_partition,
            layer.qmm_scale,
        )


class H3NativeIntConfig(H3NativeMXConfig):
    """Delivery-driven model-local dynamic INT4/INT8 config for Ascend A3."""

    _method_cls = NativeIntLinearMethod

    @classmethod
    def _scheme_bits(cls, scheme: str) -> int | None:
        return 4 if scheme == INT4_SCHEME else (8 if scheme == INT8_SCHEME else None)

    def get_name(self) -> str:
        return "h3_native_int"
