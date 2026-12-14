# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regenerate IC checkpoint discovery and video API defaults."""

import json
from collections.abc import Mapping
from pathlib import Path

from vllm_omni.errors import OmniClientError
from vllm_omni.model_extras.video_generation import VideoGenerationDefaults

IC_MODEL_ID = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC"
IC_REVISION = "54a7104b204fb46486cf85c2f600942118186d57"

IC_DEFAULT_OUTPUT_SIZE = (2560, 1440)
_IC_OUTPUT_SIZES = {"1920x1080": (1920, 1080), "2560x1440": IC_DEFAULT_OUTPUT_SIZE, "3840x2160": (3840, 2160)}


def resolve_ic_output_size(extra: Mapping[str, object]) -> tuple[int, int]:
    if "latent_upscale" in extra:
        raise OmniClientError("Set output_size to select the IC output dimensions.")
    size = extra.get("output_size")
    if size is None:
        return IC_DEFAULT_OUTPUT_SIZE
    if not isinstance(size, str) or size not in _IC_OUTPUT_SIZES:
        raise OmniClientError(f"IC output_size must be one of {', '.join(_IC_OUTPUT_SIZES)}.")
    return _IC_OUTPUT_SIZES[size]


def is_regenerate_ic_model(model: str) -> bool:
    if model.rstrip("/") == IC_MODEL_ID:
        return True
    path = Path(model) / "config.json"
    try:
        config = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and config.get("name") == "Open-H3-Regenerate-2K-IC"


def get_regenerate_ic_video_generation_defaults(
    extra_body: Mapping[str, object] | None = None,
) -> VideoGenerationDefaults:
    width, height = resolve_ic_output_size(extra_body or {})
    return VideoGenerationDefaults(
        width=1344,
        height=768,
        num_frames=124,
        num_inference_steps=3,
        fps=24.0,
        flow_shift=12.0,
        dimension_multiple=32,
        output_size=f"{width}x{height}",
        output="regenerate-ic.mp4",
        default_negative_prompt=None,
    )
