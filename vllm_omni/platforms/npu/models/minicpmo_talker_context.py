# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eligibility for replaying a short MiniCPM-o Talker graph on Ascend."""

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


def hybrid_enabled(runner):
    if runner.model_config.max_model_len != MODEL_CONTEXT:
        return False
    return is_minicpmo_talker(runner.vllm_config)


def split_turn_enabled(runner):
    extra = getattr(runner.vllm_config, "additional_config", None)
    if not isinstance(extra, dict) or getattr(runner.model_config, "session_mode", None) != "turn":
        return False
    route = extra.get("replica_routing_policy")
    if route is None:
        route = extra.get("minicpmo_talker_replica_route")
    return route in ("alternate", "half")


def scheduled_length(batch, rows, width):
    """Use the host length at the end of the reserved K-step, including speculative slots."""
    lengths = getattr(batch, "seq_lens_np", None)
    if lengths is None or len(lengths) < rows:
        return None
    lengths = lengths[:rows]
    if int(lengths.min()) < width:
        return None
    return int(lengths.max())
