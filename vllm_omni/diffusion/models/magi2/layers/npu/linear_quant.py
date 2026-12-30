# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online MXFP8 attention projections for MAGI-2 on Ascend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config, NPUMxfp8OnlineLinearMethod

if TYPE_CHECKING:
    from ...common_layers import ModalityDispatcher
    from ...modeling import Magi2GroupedLinear, Magi2Transformer


# torch_npu.npu_grouped_matmul ABI for contiguous modality segments.
_GROUP_BY_ROWS = 0
_GROUP_LIST_COUNTS = 1
_SINGLE_OUTPUT = 2


class GroupedMXFP8Method:
    """Pack projections once and use the layer's current DLO buffers on every call."""

    def __init__(self) -> None:
        self.linear_method = NPUMxfp8OnlineLinearMethod(DiffusionMXFP8Config())

    @torch.inference_mode(False)
    @torch.no_grad()
    def process_weights_after_loading(self, layer: Magi2GroupedLinear) -> None:
        if layer.tp_group.world_size != 1 or layer.weight.dtype != torch.bfloat16 or layer.bias is not None:
            raise ValueError("MAGI-2 MXFP8 attention projections require TP1 and bias-free BF16 weights")
        weights = layer.weight.unflatten(0, (layer.num_modality, layer.out_features))
        if layer.num_modality == 1:
            packed, scale = self._pack(weights[0])
        else:
            # Stack on the host once, before DLO inventories and binds the buffers.
            parts, scales = zip(*(self._pack(weight) for weight in weights), strict=True)
            packed, scale = torch.stack(parts), torch.stack(scales)
        # Keep the original projection, including its hooks and sharding metadata.
        del layer.weight
        layer.register_buffer("weight", packed, persistent=False)
        layer.register_buffer("weight_scale", scale, persistent=False)

    def _pack(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert one modality at a time to the shared NPU linear method's K-major format."""
        staging = nn.Module()
        staging.weight = nn.Parameter(weight.to(current_omni_platform.device_type), requires_grad=False)
        self.linear_method.process_weights_after_loading(staging)
        return staging.weight.detach().cpu(), staging.weight_scale.detach().cpu()

    def apply(
        self, layer: Magi2GroupedLinear, x: torch.Tensor, sizes: ModalityDispatcher | list[int] | None
    ) -> torch.Tensor:
        if not x.shape[0]:
            return x.new_empty((0, layer.out_features))
        if layer.num_modality == 1:
            return self.linear_method.apply(layer, x)
        if not hasattr(sizes, "npu_group_counts"):
            raise ValueError("MAGI-2 MXFP8 grouped projections require device-resident modality counts")

        import torch_npu

        # Quantize all rows together along K. Read the currently bound DLO tensors.
        xq, xs = self.linear_method._quantize_activation(x)
        return torch_npu.npu_grouped_matmul(
            [xq],
            [layer.weight],
            scale=[layer.weight_scale],
            per_token_scale=[xs],
            group_list=sizes.npu_group_counts,
            group_type=_GROUP_BY_ROWS,
            group_list_type=_GROUP_LIST_COUNTS,
            split_item=_SINGLE_OUTPUT,
            output_dtype=x.dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]


def finalize_mx_projections(transformer: Magi2Transformer) -> None:
    """Pack only QKV and output projections. DLO needs normal, rebindable tensors."""
    for block in transformer.layers:
        attention = block.attention
        for layer in (attention.linear_qkv, attention.linear_proj):
            method = GroupedMXFP8Method()
            method.process_weights_after_loading(layer)
            layer.quant_method = method
