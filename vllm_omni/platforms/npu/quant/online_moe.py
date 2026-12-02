# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_omni.quantization.int8_config import DiffusionInt8Config


class AscendOnlineInt8ExpertConfig(DiffusionInt8Config):
    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            from vllm_omni.platforms.npu.layers.online_moe import AscendOnlineMoEMethod

            return AscendOnlineMoEMethod("int8", layer.moe_config)
        return super().get_quant_method(layer, prefix)


def resolve_expert_quant_config(quant_config, prefix):
    """Translate upstream online routed-expert specs to the Ascend method."""
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

    config = get_current_vllm_config().model_config
    if isinstance(quant_config, OnlineQuantizationConfig):
        online = quant_config
    elif quant_config is None and isinstance(config.quantization_config, QuantizationConfigArgs):
        online = OnlineQuantizationConfig(config.quantization_config)
    else:
        return quant_config
    mode = resolve_online_expert_mode(online, prefix, config.hf_config)
    if mode is None:
        return None
    if mode == "mxfp8":
        from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

        return DiffusionMXFP8Config()
    return AscendOnlineInt8ExpertConfig()


def resolve_online_expert_mode(online, prefix: str, hf_config) -> str | None:
    """Resolve the requested online precision independently of the expert runner."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8StaticChannelSym, kMxfp8Static

    resolved = online.resolve_quant_method_cls(RoutedExperts, prefix)
    if resolved is None:
        return None
    source, key, pattern, spec, _ = resolved
    if getattr(hf_config, "quantization_config", None):
        raise ValueError(f"{prefix}: online Ascend MoE requires floating-point checkpoint weights")
    if spec.weight == kMxfp8Static:
        mode = "mxfp8"
    elif spec.weight == kInt8StaticChannelSym:
        mode = "int8"
    else:
        raise ValueError(f"{prefix}: unsupported Ascend online MoE weight spec {spec.weight}")
    online.quantized_layers[prefix] = (source.value, key, pattern)
    return mode
