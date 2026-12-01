# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from torch import nn
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

from vllm_omni.platforms.npu.layers.expert_weight_quantization import (
    create_expert_staging_weights,
    quantize_expert_weight,
)

logger = init_logger(__name__)


class AscendOnlineMoEMethod(AscendFusedMoEMethod):
    """Load logical expert shards and hand quantized weights to the native Ascend scheme."""

    uses_meta_device = True
    supports_online_expert_reload = True

    def __init__(self, mode, moe_config):
        if envs.VLLM_RELOAD_MODE == "direct":
            raise ValueError("Online Ascend MoE requires layerwise weight processing")
        device = get_ascend_device_type()
        if mode == "mxfp8" and device == AscendDeviceType.A5:
            from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod

            scheme = AscendW8A8MXFP8DynamicFusedMoEMethod()
        elif mode == "int8" and device in (AscendDeviceType.A2, AscendDeviceType.A3):
            from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

            scheme = AscendW8A8DynamicFusedMoEMethod()
        else:
            raise ValueError(f"Unsupported online MoE quantization {mode!r} on {device.name}")
        super().__init__(scheme, moe_config)
        self.mode = mode
        logger.info_once("Using online %s routed-expert weights with %s", mode, type(scheme).__name__)

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs):
        if params_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Online Ascend MoE requires FP16 or BF16 expert weights")
        if self.moe.has_bias or self.moe.w13_num_shards != 2:
            raise ValueError("Online Ascend MoE requires bias-free gated experts")
        if self.mode == "mxfp8" and (hidden_size % 64 or intermediate_size_per_partition % 64):
            raise ValueError("MXFP8 requires both local GMM input widths to be multiples of 64")
        self.quant_method.validate_weight_shapes(layer, intermediate_size_per_partition)
        create_expert_staging_weights(
            layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **attrs
        )

    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None and info.load_numel < info.load_numel_total:
            raise ValueError("Reload all local W13 and W2 shards of each updated online-quantized expert layer")
        w13, w2 = layer.w13_weight, layer.w2_weight
        experts, hidden, intermediate = w2.shape
        with torch.device(w2.device):
            weights = self.quant_method.get_weight(experts, intermediate, hidden, w2.dtype)
            scales = self.quant_method.get_dynamic_quant_param(experts, intermediate, hidden, w2.dtype)
        for name, source in (("w13_weight", w13), ("w2_weight", w2)):
            for idx, expert in enumerate(source.unbind()):
                quantized, scale = quantize_expert_weight(expert, self.mode)
                weights[name][idx].copy_(quantized)
                dest = scales[name + "_scale"][idx]
                dest.copy_(scale.reshape_as(dest))
            if name + "_offset" in scales:
                scales[name + "_offset"].zero_()
        for name, tensor in (weights | scales).items():
            layer.register_parameter(name, nn.Parameter(tensor, requires_grad=False))
        if self.mode == "mxfp8":
            layer._mxfp8_transformed = False
        previous_scales = (
            {
                name: getattr(layer, name)
                for name in ("w13_weight_scale_fp32", "fused_w1_scale", "fused_w2_scale")
                if hasattr(layer, name)
            }
            if self.mode == "int8"
            else {}
        )
        super().process_weights_after_loading(layer)
        for name, previous in previous_scales.items():
            previous.copy_(getattr(layer, name))
            setattr(layer, name, previous)
        layer._already_called_process_weights_after_loading = True
