# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load Vidu's BF16 projection shards through Omni's online linear methods."""

import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from .layers import GroupedBF16Linear


class ViduOnlineLinear(ReplicatedLinear):
    """The rank-local shard is already selected by Vidu's checkpoint loader."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.output_size))
        return super().forward(x)


@torch.no_grad()
def quantize_backbone(
    blocks: nn.ModuleList, config: QuantizationConfig, device: torch.device, source_precision: str
) -> None:
    if source_precision != "bf16":
        raise ValueError("Vidu S3 online quantization requires BF16 backbone weights")
    for index, block in enumerate(blocks):
        for name, layer in block.named_modules():
            parent, _, leaf = name.rpartition(".")
            prefix = f"transformer.vidu_blocks.{index}.{name}"
            if isinstance(layer, GroupedBF16Linear):
                from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

                from vllm_omni.platforms.npu.models.vidu_s3 import ViduGroupedMXFP8Linear

                if not is_layer_skipped(
                    prefix=prefix,
                    ignored_layers=config.ignored_layers,
                    fused_mapping=config.packed_modules_mapping,
                    match_mode=config.ignored_layers_match_mode,
                ):
                    setattr(block.get_submodule(parent), leaf, ViduGroupedMXFP8Linear(layer.weight, device))
                continue
            if not isinstance(layer, nn.Linear) or parent not in ("self_attention", "x_mlp", "a_mlp", "c_mlp"):
                continue
            with torch.device(device):
                target = ViduOnlineLinear(
                    layer.in_features,
                    layer.out_features,
                    bias=layer.bias is not None,
                    params_dtype=layer.weight.dtype,
                    quant_config=config,
                    prefix=prefix,
                    return_bias=False,
                    disable_tp=True,
                )
            # Omni's weight loader materializes and quantizes one complete local
            # matrix. Calling load_state_dict(assign=True) here would bypass it.
            target.weight.weight_loader(target.weight, layer.weight)
            if layer.bias is not None:
                target.bias.weight_loader(target.bias, layer.bias)
            setattr(block.get_submodule(parent), leaf, target)
