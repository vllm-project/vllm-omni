# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import get_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8StaticChannelSym, kMxfp8Static

from vllm_omni.platforms.npu.layers.moe.online_moe import AscendOnlineMoEMethod


class AscendOnlineQuantizationConfig(OnlineQuantizationConfig):
    """Use upstream online selection rules with native Ascend expert methods."""

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)

        resolved = self.resolve_quant_method_cls(RoutedExperts, prefix)
        if resolved is None:
            from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

            return AscendUnquantizedFusedMoEMethod(layer.moe_config)

        source, key, pattern, spec, _ = resolved
        hf_config = get_current_vllm_config().model_config.hf_config
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(f"{prefix}: online Ascend MoE requires floating-point checkpoint weights")
        if spec.weight == kMxfp8Static:
            mode = "mxfp8"
        elif spec.weight == kInt8StaticChannelSym:
            mode = "int8"
        else:
            raise ValueError(f"{prefix}: unsupported Ascend online MoE weight spec {spec.weight}")
        method = AscendOnlineMoEMethod(mode, layer.moe_config)
        self.quantized_layers[prefix] = (source.value, key, pattern)
        return method


def prepare_model_quant_config(quant_config, *, model_config=None):
    if type(quant_config) is OnlineQuantizationConfig:
        config = AscendOnlineQuantizationConfig(quant_config.args)
        config.quantized_layers = quant_config.quantized_layers
        config.packed_modules_mapping = quant_config.packed_modules_mapping
        return config
    # AR can carry the parsed online spec without a constructed quant_config.
    args = getattr(model_config, "quantization_config", None)
    if quant_config is None and isinstance(args, QuantizationConfigArgs):
        return AscendOnlineQuantizationConfig(args)
    return quant_config
