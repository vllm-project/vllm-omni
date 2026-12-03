# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eligibility for replaying a short Talker graph on a full-context worker."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SHORT_CONTEXT = 512
MODEL_CONTEXT = 4096


def is_minicpmo_talker(config: "VllmConfig") -> bool:
    model = config.model_config
    return getattr(model, "model_stage", None) == "tts" and "MiniCPMO45OmniForConditionalGeneration" in (
        model.architectures or ()
    )


def talker_optimization_enabled(config: "VllmConfig", key: str) -> bool:
    options = config.additional_config or {}
    if key in options:
        return options[key] is True
    return is_minicpmo_talker(config)


def hybrid_enabled(runner):
    if runner.model_config.max_model_len != MODEL_CONTEXT:
        return False
    return talker_optimization_enabled(runner.vllm_config, "minicpmo_talker_hybrid_context")


def scheduled_length(batch, rows, width):
    """Use the host length at the end of the reserved K-step, including speculative slots."""
    lengths = getattr(batch, "seq_lens_np", None)
    if lengths is None or len(lengths) < rows:
        return None
    lengths = lengths[:rows]
    if int(lengths.min()) < width:
        return None
    return int(lengths.max())
