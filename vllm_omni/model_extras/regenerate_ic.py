# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regenerate IC checkpoint discovery and video API defaults."""

import json
from collections.abc import Mapping
from pathlib import Path

from vllm_omni.model_extras.video_generation import VideoGenerationDefaults

IC_MODEL_ID = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC"
IC_REVISION = "54a7104b204fb46486cf85c2f600942118186d57"


def is_regenerate_ic_model(model: str) -> bool:
    if model.rstrip("/") == IC_MODEL_ID:
        return True
    path = Path(model) / "config.json"
    if not path.is_file():
        return False
    try:
        config = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and config.get("name") == "Open-H3-Regenerate-2K-IC"


def get_regenerate_ic_video_generation_defaults(
    extra_body: Mapping[str, object] | None = None,
) -> VideoGenerationDefaults:
    del extra_body
    return VideoGenerationDefaults(
        width=1344,
        height=768,
        num_frames=124,
        num_inference_steps=3,
        fps=24.0,
        flow_shift=12.0,
        dimension_multiple=32,
        output="regenerate-ic-2k.mp4",
        default_negative_prompt=None,
    )
