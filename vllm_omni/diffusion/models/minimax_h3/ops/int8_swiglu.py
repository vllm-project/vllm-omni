# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in H3 DiT INT8 dispatch. MindIE-SD owns the hardware kernel."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn
from vllm.lora.layers import BaseLayerWithLoRA

from vllm_omni.quantization.int8_config import NPUInt8OnlineLinearMethod

_K = 5376
_F = 14336


@dataclass
class _Call:
    fc1: nn.Module
    fc2: nn.Module
    x: torch.Tensor
    activation: tuple[torch.Tensor, torch.Tensor] | None = None


_active: ContextVar[_Call | None] = ContextVar("h3_int8_mlp", default=None)


class _GateUp:
    def pack(self, weight: torch.Tensor) -> torch.Tensor:
        from mindiesd.layers.h3_fc1_swiglu_quant import pack_weight

        return pack_weight(weight).view(_K, 2 * _F)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
        import torch_npu
        from mindiesd.layers.h3_fc1_swiglu_quant import h3_fc1_swiglu_quant

        packed = layer.weight.view(2 * _F // 32, _K // 16, 16, 32)
        call = _active.get()
        if (
            call is not None
            and call.fc1 is layer
            and x is call.x
            and bias is None
            and layer.weight_scale.dtype == torch.float32
            and layer.weight_scale.numel() == 2 * _F
            and layer.weight_scale.is_contiguous()
            and layer.weight_scale.device == x.device
            and torch_npu.get_npu_format(layer.weight_scale) == 2
            and torch_npu.get_npu_format(x) in (0, 2)
            and torch_npu.get_npu_format(layer.weight) in (0, 2)
        ):
            call.activation = h3_fc1_swiglu_quant(x, packed, layer.weight_scale)
            return call.activation[0]

        weight = packed.permute(1, 2, 0, 3).contiguous().view(_K, 2 * _F)
        q, scales = torch_npu.npu_dynamic_quant(x.reshape(-1, _K))
        out = torch_npu.npu_quant_matmul(
            q, weight, layer.weight_scale, bias=bias, pertoken_scale=scales, output_dtype=x.dtype
        )
        return out.view(*x.shape[:-1], 2 * _F)


class _Down:
    def pack(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.t().contiguous().t()

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
        call = _active.get()
        if call is None or layer is not call.fc2 or call.activation is None:
            return None
        values, scales = call.activation
        if x is not values:
            raise ValueError("FC2 input changed after H3 quantization")

        import torch_npu

        weight = layer.weight
        if weight.stride() != (1, _F):
            weight = weight.t().contiguous().t()
        out = torch_npu.npu_quant_matmul(
            x.reshape(-1, _F),
            weight,
            layer.weight_scale,
            bias=bias,
            pertoken_scale=scales.reshape(-1),
            output_dtype=call.x.dtype,
        )
        return out.view(*x.shape[:-1], _K)


def configure_int8_mlp(mlp: nn.Module) -> bool:
    """Select the optional ABI before loading the unsharded gate/up projection."""
    fc1, fc2 = mlp.fc1, mlp.fc2
    if isinstance(fc1, BaseLayerWithLoRA) or isinstance(fc2, BaseLayerWithLoRA):
        return False
    if any(
        type(getattr(layer, "quant_method", None)) is not NPUInt8OnlineLinearMethod
        or layer.bias is not None
        or getattr(layer, "_already_called_process_weights_after_loading", False)
        for layer in (fc1, fc2)
    ):
        return False
    if fc1.gather_output or not fc2.input_is_parallel or fc1.quant_method is fc2.quant_method:
        return False
    if list(fc1.logical_widths) != [_F, _F] or fc1.input_size_per_partition != _K:
        return False
    if fc2.input_size_per_partition != _F or fc2.output_size_per_partition != _K:
        return False
    try:
        from mindiesd.layers.h3_fc1_swiglu_quant import h3_fc1_swiglu_quant, is_available, pack_weight

        available = is_available()
    except (ImportError, OSError):
        return False
    if not callable(h3_fc1_swiglu_quant) or not callable(pack_weight) or not available:
        return False
    fc1.quant_method.weight_layout = _GateUp()
    fc2.quant_method.weight_layout = _Down()
    return True


def try_int8_mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Preserve both parallel linear forwards, including offload and reduction hooks."""
    if isinstance(mlp.fc1, BaseLayerWithLoRA) or isinstance(mlp.fc2, BaseLayerWithLoRA):
        return None
    if not _eligible(x):
        return None
    up = getattr(mlp.fc1, "quant_method", None)
    down = getattr(mlp.fc2, "quant_method", None)
    if not isinstance(getattr(up, "weight_layout", None), _GateUp) or not isinstance(
        getattr(down, "weight_layout", None), _Down
    ):
        return None
    call = _Call(mlp.fc1, mlp.fc2, x)
    token = _active.set(call)
    try:
        hidden, _ = mlp.fc1(x)
        if call.activation is None:
            hidden = mlp.act_fn(hidden)
        elif hidden is not call.activation[0]:
            raise ValueError("FC1 output changed after H3 quantization")
        out, _ = mlp.fc2(hidden)
        return out
    finally:
        _active.reset(token)


def _eligible(x: torch.Tensor) -> bool:
    return (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and not x.requires_grad
        and x.ndim >= 2
        and x.shape[-1] == _K
        and x.is_contiguous()
        and 4096 <= x.numel() // _K <= 65536
        and not torch.compiler.is_compiling()
    )
