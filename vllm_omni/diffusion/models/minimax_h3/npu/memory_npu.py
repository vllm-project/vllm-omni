# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT, OffloadStrategy, resolve_offload

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig


def should_stage_language_tower_on_cpu(
    config: OmniDiffusionConfig,
    *,
    device_type: str,
    modular: bool,
    partition: str,
    transformer_quant: QuantizationConfig | None,
    text_encoder_quant: QuantizationConfig | None,
) -> bool:
    """Request CPU construction for native FL2VA, Ref2VA and combined video on NPU.

    Only online INT8 DiT loading without HSDP can benefit here. The language
    tower must be unquantized and staged by ordinary or distributed layerwise
    offload. Legacy video pipelines stage the encoder manually even though
    the default component selection lists only the DiT. The encoder also
    checks the checkpoint for serialized weights.
    """
    if device_type != "npu" or modular or partition not in ("fl2va", "ref2va", "combined"):
        return False
    if config.parallel_config.use_hsdp or text_encoder_quant is not None:
        return False

    from vllm_omni.quantization.int8_config import DiffusionInt8Config

    if not isinstance(transformer_quant, DiffusionInt8Config) or transformer_quant.is_checkpoint_int8_serialized:
        return False

    offload = resolve_offload(config)
    if offload.strategy not in (OffloadStrategy.LAYER_WISE, OffloadStrategy.DISTRIBUTED_LAYER_WISE):
        return False
    return offload.public is None or offload.offloads(TEXT_ENCODER_COMPONENT)
