# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standard vLLM projections for MAGI-2's rank-local, TP1 DiT."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from .common_layers import ModalityDispatcher, make_grouped_linear
from .parallel import get_magi2_tp_group


def _make_linear(
    inputs: int,
    outputs: int,
    dtype: torch.dtype,
    prefix: str,
    quant_config: QuantizationConfig | None,
    device: torch.device,
) -> ReplicatedLinear:
    stage = quant_config is not None and device.type == "cpu" and quant_config.get_name() in ("mxfp8", "int8")
    with torch.device("npu") if stage else torch.device(device):
        linear = ReplicatedLinear(
            inputs,
            outputs,
            bias=False,
            params_dtype=dtype,
            prefix=prefix,
            quant_config=quant_config,
            return_bias=False,
            disable_tp=True,
        )
    if stage:
        if getattr(linear.quant_method, "supports_offload_after_quant", False):
            linear.quant_method.enable_offload_after_quant()
        elif linear.weight.is_meta:
            raise ValueError(f"Cannot stream online quantization for {prefix}")
        else:
            linear.cpu()
    return linear


@torch.no_grad()
def load_linear(layer: ReplicatedLinear, weight: torch.Tensor, name: str) -> set[str]:
    """Load a logical [N,K] matrix, then inspect the *new* runtime parameters."""
    expected = (layer.output_size, layer.input_size)
    if tuple(weight.shape) != expected:
        raise ValueError(f"MAGI-2 {name}.weight has shape {tuple(weight.shape)}, expected {expected}")
    layer.weight.weight_loader(layer.weight, weight)
    if layer.weight.is_meta:
        raise RuntimeError(f"MAGI-2 {name} was not materialized")
    if getattr(layer.quant_method, "uses_meta_device", False):
        scale = getattr(layer, "weight_scale", None)
        if layer.weight.element_size() != 1 or scale is None or scale.is_meta or scale.device != layer.weight.device:
            raise RuntimeError(f"MAGI-2 {name} did not produce colocated W8 weights and scales")
    return {f"{name}.{key}" for key, _ in layer.named_parameters()}


class Magi2ModalityLinear(nn.Module):
    """Only for three stacked projections, in video/audio/text row order."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.in_features = inputs
        self.out_features = outputs
        self.linears = nn.ModuleList(
            _make_linear(inputs, outputs, dtype, f"{prefix}.linears.{i}", quant_config, device) for i in range(3)
        )

    def load_projection(self, weight: torch.Tensor, name: str) -> set[str]:
        shape = (len(self.linears) * self.out_features, self.in_features)
        if tuple(weight.shape) != shape:
            raise ValueError(f"MAGI-2 {name}.weight has shape {tuple(weight.shape)}, expected {shape}")
        loaded = set()
        for i, (layer, rows) in enumerate(zip(self.linears, weight.split(self.out_features), strict=True)):
            loaded.update(load_linear(layer, rows, f"{name}.linears.{i}"))
        return loaded

    def forward(self, tensor: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        if modality_dispatcher is None or modality_dispatcher.num_modalities != len(self.linears):
            raise ValueError("MAGI-2 standard projection needs a matching modality dispatcher")
        parts = modality_dispatcher.dispatch(tensor)
        return torch.cat(
            [
                layer(part) if part.shape[0] else part.new_empty((0, self.out_features))
                for layer, part in zip(self.linears, parts, strict=True)
            ],
            dim=0,
        )


@dataclass(frozen=True)
class Magi2Projections:
    """Build only explicitly named projections. Never infer expert ownership from shape."""

    config: QuantizationConfig | None = None
    device: torch.device | None = None
    prefix: str = ""

    def child(self, name: str) -> Magi2Projections:
        return replace(self, prefix=f"{self.prefix}.{name}")

    def linear(self, name: str, inputs: int, outputs: int, *, num_experts: int = 1, **kwargs) -> nn.Module:
        config = self.config
        if config is None:
            return make_grouped_linear(inputs, outputs, num_experts=num_experts, **kwargs)
        prefix = f"{self.prefix}.{name}"
        if get_magi2_tp_group().world_size != 1 or kwargs.get("bias"):
            raise ValueError(f"{prefix} requires TP1 and bias-free weights")
        args = (inputs, outputs, kwargs["dtype"], prefix, config, self.device or torch.empty(0).device)
        if num_experts == 1:
            return _make_linear(*args)
        if num_experts == 3:
            return Magi2ModalityLinear(*args)
        raise ValueError(f"Invalid modality count for {prefix}: {num_experts}")
