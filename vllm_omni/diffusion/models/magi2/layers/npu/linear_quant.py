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
    from ...modeling import Magi2GroupedLinear, Magi2Transformer, _ModalitySizes


# torch_npu.npu_grouped_matmul ABI for contiguous modality segments.
_GROUP_BY_ROWS = 0
_GROUP_LIST_COUNTS = 1
_SINGLE_OUTPUT = 2


class Magi2MXProjection(nn.Module):
    """Use one weight per modality, in the same order as the sorted input rows."""

    def __init__(self, source: Magi2GroupedLinear) -> None:
        super().__init__()
        if source.tp_group.world_size != 1 or source.weight.dtype != torch.bfloat16 or source.bias is not None:
            raise ValueError("MAGI-2 MXFP8 attention projections require TP1 and bias-free BF16 weights")
        self.out_features = source.out_features
        self.num_modality = source.num_modality
        self.method = NPUMxfp8OnlineLinearMethod(DiffusionMXFP8Config())
        weights = source.weight.unflatten(0, (self.num_modality, self.out_features))
        if self.num_modality == 1:
            packed, scale = self._pack(weights[0])
        else:
            # Stack on the host once, before DLO inventories and binds the buffers.
            parts, scales = zip(*(self._pack(weight) for weight in weights), strict=True)
            packed, scale = torch.stack(parts), torch.stack(scales)
        self.register_buffer("weight", packed, persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)
        self.train(source.training)

    def _pack(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert one modality at a time to the shared NPU linear method's K-major format."""
        staging = nn.Module()
        staging.weight = nn.Parameter(weight.to(current_omni_platform.device_type), requires_grad=False)
        self.method.process_weights_after_loading(staging)
        return staging.weight.detach().cpu(), staging.weight_scale.detach().cpu()

    def forward(self, x: torch.Tensor, sizes: _ModalitySizes) -> torch.Tensor:
        if not x.shape[0]:
            return x.new_empty((0, self.out_features))
        if self.num_modality == 1:
            return self.method.apply(self, x)

        import torch_npu

        # Quantize all rows together along K. Read the currently bound DLO tensors.
        xq, xs = self.method._quantize_activation(x)
        return torch_npu.npu_grouped_matmul(
            [xq],
            [self.weight],
            scale=[self.weight_scale],
            per_token_scale=[xs],
            group_list=sizes.counts,
            group_type=_GROUP_BY_ROWS,
            group_list_type=_GROUP_LIST_COUNTS,
            split_item=_SINGLE_OUTPUT,
            output_dtype=x.dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]


@torch.inference_mode(False)
@torch.no_grad()
def finalize_mx_projections(transformer: Magi2Transformer) -> None:
    """Pack only QKV and output projections. DLO needs normal, rebindable tensors."""
    for block in transformer.layers:
        attention = block.attention
        attention.linear_qkv = Magi2MXProjection(attention.linear_qkv)
        attention.linear_proj = Magi2MXProjection(attention.linear_proj)
