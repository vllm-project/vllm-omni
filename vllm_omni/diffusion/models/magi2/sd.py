# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 grouped MX weight loading and MindIE-SD expert dispatch."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec


def _local_moe_names(mixed: bool) -> tuple[str, str]:
    if mixed:
        return "local_moe_ffn_mixed_w4a4_w8a8", "aclnnLocalMoeFfnMixedW4a4W8a8"
    return "local_moe_ffn_bf16", "aclnnLocalMoeFfnBf16"


def local_moe_op(mixed: bool):
    """Resolve the public Preview kernel lazily for CPU checkpoint tools."""
    name, _ = _local_moe_names(mixed)
    try:
        op = getattr(import_module("mindiesd.layers.mhmoe"), name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"MAGI-2 Preview requires MindIE-SD with mindiesd.layers.mhmoe.{name}") from exc
    if not callable(op):
        raise RuntimeError(f"Expected a callable mindiesd.layers.mhmoe.{name}")
    return op


def check_local_moe_backend(mixed: bool) -> None:
    """Check the d256 implementation before allocating the Preview transformer."""
    from vllm_omni.platforms.npu import is_a5

    if not is_a5():
        raise RuntimeError("MAGI-2 Preview fused MindIE-SD MoE requires Ascend 950 (A5)")
    local_moe_op(mixed)
    from mindiesd.layers.mhmoe.mhmoe_common import is_op_backend_available

    name, symbol = _local_moe_names(mixed)
    if not is_op_backend_available(name, symbol):
        raise RuntimeError(f"MAGI-2 Preview requires the Ascend 950 MindIE-SD operator {name} ({symbol})")


class Magi2MXMethod(QuantizeMethodBase):
    """Allocate packed shards directly and convert floating rows as they arrive."""

    def __init__(self, spec: GroupedMXWeightSpec) -> None:
        if (spec.method, spec.act_quant) not in (("mxfp4", "fp4"), ("mxfp8", "fp8")):
            raise NotImplementedError(
                f"MAGI-2 {type(self).__name__} does not support {spec.method} weights with {spec.act_quant} activations"
            )
        self.spec = spec
        self.shapes: dict[str, tuple[int, ...]] = {}

    def create_weights(self, layer: nn.Module, name: str, shape: tuple[int, ...], device=None) -> None:
        data_shape, scale_shape = self.spec.storage_shapes(shape)
        data = torch.empty(data_shape, dtype=self.spec.weight_dtype, device=device)
        scale = torch.empty(scale_shape, dtype=torch.uint8, device=device)
        layer.register_parameter(name, nn.Parameter(data, requires_grad=False))
        layer.register_parameter(name + "_scale", nn.Parameter(scale, requires_grad=False))
        self.shapes[name] = shape

    @torch.no_grad()
    def load_online(self, layer: nn.Module, name: str, tensor: torch.Tensor) -> None:
        if tensor.ndim == 3:
            tensor = tensor.transpose(-1, -2)
        if tuple(tensor.shape) != self.shapes[name]:
            raise ValueError(f"Invalid MAGI-2 logical shape for {name}: {tensor.shape}, expected {self.shapes[name]}")
        target = getattr(layer, name)
        device = current_omni_platform.get_torch_device() if target.is_cpu else target.device
        weight, scale = self.spec.prepare(tensor.to(device))
        target.copy_(weight)
        getattr(layer, name + "_scale").copy_(scale)


class GroupedLinearMXMethod(Magi2MXMethod):
    def apply(self, layer: nn.Module, x: torch.Tensor, group_sizes: list[int]) -> torch.Tensor:
        from .layers.npu.mx_linear import grouped_linear

        shape = (layer.num_experts, layer.local_out_features, -1)
        return grouped_linear(
            x,
            spec=self.spec,
            weight=layer.weight.view(shape),
            weight_scale=layer.weight_scale.view(shape),
            group_sizes=group_sizes,
        )


class ExpertMXMethod(Magi2MXMethod):
    def apply(self, layer: nn.Module, x: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if self.spec.method != "mxfp4" or self.spec.scale_alg != 2:
            raise ValueError("Preview d256 quantized MH-MoE requires routed MXFP4 with mxfp4_scale_alg=2")
        return local_moe_op(True)(x, **kwargs)
