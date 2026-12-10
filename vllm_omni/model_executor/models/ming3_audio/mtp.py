# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve the Ming-3.0 audio MTP layer as a vLLM speculative drafter.

Ming-3.0-audio checkpoints store the Bailing-MoE-v3 text backbone, including
its ``num_nextn_predict_layers`` MTP layer, under ``text_config``. vLLM only
maps the text-only and VL Bailing-v3 architectures to ``BailingMoeV3MTPModel``,
so the audio composite config would otherwise reach the drafter unchanged.
"""

from __future__ import annotations

import copy
from typing import Any

from transformers import PretrainedConfig
from vllm.config.speculative import SpeculativeConfig

MING3_AUDIO_ARCHITECTURE = "BailingMoeV3AudioForConditionalGeneration"

_upstream_hf_config_override = SpeculativeConfig.hf_config_override


def _text_backbone_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    """Return a copy of ``text_config`` that upstream resolves as Bailing-v3.

    The top-level quantization config is carried over when the text config has
    none, and the architecture is set to the text-only ``BailingMoeV3ForCausalLM``
    that the upstream override maps to ``BailingMoeV3MTPModel``.
    """
    text_config = copy.deepcopy(hf_config.text_config)
    quantization_config = getattr(hf_config, "quantization_config", None)
    if quantization_config is not None and getattr(text_config, "quantization_config", None) is None:
        text_config.quantization_config = copy.deepcopy(quantization_config)
    text_config.architectures = ["BailingMoeV3ForCausalLM"]
    return text_config


def hf_config_override(
    hf_config: PretrainedConfig,
    transformers_mtp_overrides: dict[str, Any] | None = None,
) -> PretrainedConfig:
    """``SpeculativeConfig.hf_config_override`` with the Ming-3.0 audio case.

    Args:
        hf_config: The target model config passed to the draft model config.
        transformers_mtp_overrides: Upstream's Transformers-backend MTP
            overrides. When set, upstream builds the draft from the target
            config as is, so the config passes through unchanged.

    Returns:
        The draft config from the upstream override. A config whose primary
        architecture is the Ming-3.0 audio composite is first replaced by its
        text backbone. Only the primary architecture is checked, as the
        upstream override also keys on ``architectures[0]``.
    """
    architectures = getattr(hf_config, "architectures", None) or ()
    if transformers_mtp_overrides is None and MING3_AUDIO_ARCHITECTURE in architectures[:1]:
        hf_config = _text_backbone_config(hf_config)
    return _upstream_hf_config_override(hf_config, transformers_mtp_overrides)


def apply_ming3_audio_mtp_patch() -> None:
    """Install :func:`hf_config_override` on ``SpeculativeConfig``.

    The draft ``hf_overrides`` is a ``functools.partial`` over this attribute
    and is pickled to engine-core processes, so the override is a module-level
    function. It can be removed once vLLM maps this architecture itself.
    """
    SpeculativeConfig.hf_config_override = staticmethod(hf_config_override)
