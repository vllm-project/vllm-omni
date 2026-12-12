# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT, OffloadMode, resolve_offload

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig


def should_stage_language_tower_on_cpu(
    config: OmniDiffusionConfig, transformer_quant: QuantizationConfig | None
) -> bool:
    """Avoid allocating offloaded language weights on NPU while the DiT is quantized there."""
    from vllm_omni.quantization.int8_config import DiffusionInt8Config

    if config.parallel_config.use_hsdp or not isinstance(transformer_quant, DiffusionInt8Config):
        return False
    offload = resolve_offload(config)
    return (
        not transformer_quant.is_checkpoint_int8_serialized
        and offload.public is not None
        and offload.public.mode is OffloadMode.LAYER
        and offload.offloads(TEXT_ENCODER_COMPONENT)
    )
