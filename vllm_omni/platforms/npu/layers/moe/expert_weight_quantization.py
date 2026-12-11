# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Floating-point checkpoint staging and online quantization of logical NPU expert shards."""

import torch
import torch_npu
from torch import nn
from vllm.model_executor.model_loader.reload.layerwise import initialize_online_processing
from vllm.model_executor.utils import set_weight_attrs


def _load_float_expert(param, loaded_weight, *args, **kwargs):
    if loaded_weight.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Online Ascend MoE expects FP16 or BF16 checkpoint shards, got {loaded_weight.dtype}")
    return param._ascend_expert_loader(param, loaded_weight, *args, **kwargs)


def create_expert_staging_weights(
    layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs
):
    """Register local gate/up and down tensors for the existing expert shard loader."""
    attrs["_ascend_expert_loader"] = attrs["weight_loader"]
    attrs["weight_loader"] = _load_float_expert
    for name, shape in (
        ("w13_weight", (num_experts, 2 * intermediate_size_per_partition, hidden_size)),
        ("w2_weight", (num_experts, hidden_size, intermediate_size_per_partition)),
    ):
        param = nn.Parameter(torch.empty(shape, dtype=params_dtype, device="meta"), requires_grad=False)
        layer.register_parameter(name, param)
        set_weight_attrs(param, attrs)
    initialize_online_processing(layer)


def quantize_expert_weight(weight: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one logical [N, K] matrix before backend-specific packing.

    MXFP8 returns E8M0 scale bytes per 32 inputs, INT8 a floating scale per row.
    """
    if mode == "mxfp8":
        quantized, scale = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn)
        return quantized, scale.view(torch.uint8).reshape(weight.shape[0], -1)
    if mode == "int8":
        quantized, scale = torch_npu.npu_dynamic_quant(weight, dst_type=torch.int8)
        return quantized, scale.reshape(weight.shape[0], 1)
    raise ValueError(f"Unsupported online NPU expert quantization {mode!r}")
