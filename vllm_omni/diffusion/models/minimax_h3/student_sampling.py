# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request checks shared by the Pika and DMAD re-noising samplers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def check_student_sampling(
    sampling: OmniDiffusionSamplingParams, *, name: str, steps: int, audio_shift: float, step_execution: bool
) -> None:
    scale = sampling.lora_scale
    if isinstance(scale, list):
        active = [value for value in scale if value != 0.0]
        if len(active) != 1:
            raise ValueError(f"{name} requires a single adapter scale")
        scale = active[0]
    if float(scale) != 1.0:
        raise ValueError(f"{name} requires lora_scale=1 (or 0 to disable the adapter)")
    if sampling.timesteps is not None or sampling.sigmas is not None:
        raise ValueError(f"{name} uses its released grid and does not accept custom timesteps or sigmas")
    guidance = (sampling.guidance_scale, sampling.guidance_scale_2, sampling.true_cfg_scale)
    if any(value not in (None, 1.0) for value in guidance):
        raise ValueError(f"{name} requires CFG 1")
    if sampling.num_inference_steps is not None and sampling.num_inference_steps != steps:
        raise ValueError(f"{name} requires num_inference_steps={steps}")
    if step_execution and sampling.num_inference_steps is None:
        raise ValueError(f"{name} step execution requires explicit num_inference_steps={steps}")
    extra = sampling.extra_args or {}
    for key, expected in (("flow_shift", 12.0), ("audio_flow_shift", audio_shift)):
        if float(extra.get(key, expected)) != expected:
            raise ValueError(f"{name} requires {key}={expected:g}")
    if extra.get("sampler", "euler") != "euler":
        raise ValueError(f"{name} selects its own re-noising sampler")
    if extra.get("audio_mode", "native") != "native":
        raise ValueError(f"{name} requires audio_mode=native")
    if (
        extra.get("long_video_mode", "full") != "full"
        or extra.get("continuation_prompts") is not None
        or extra.get("continue_from") is not None
    ):
        raise ValueError(f"{name} does not support continuation")
