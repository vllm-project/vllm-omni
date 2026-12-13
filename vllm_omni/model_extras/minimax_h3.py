# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 checkpoint discovery and video API defaults."""

import json
from collections.abc import Mapping
from pathlib import Path

from vllm_omni.model_extras.video_generation import VideoGenerationDefaults

PIKA_MODEL_ID = "Pika-Labs/Pika-H3-Flex"
PIKA_REVISION = "3ff166447d5edb1406107ab8370c42000ce173e4"
IC_MODEL_ID = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC"
IC_REVISION = "54a7104b204fb46486cf85c2f600942118186d57"


def minimax_h3_transformer_subfolder(*, model: str | None, revision: str | None = None) -> str:
    from vllm_omni.model_executor.models.minimax_h3.checkpoint import minimax_h3_transformer_subfolder as resolve

    return resolve(model=model, revision=revision)


def is_pika_h3_model(model: str) -> bool:
    if model.rstrip("/") == PIKA_MODEL_ID:
        return True
    root = Path(model)
    if not root.is_dir():
        return False
    for path in (root / "manifest.json", root / "fl2va/manifest.json", root / "ref2va/manifest.json"):
        if path.is_file():
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if isinstance(manifest, dict) and manifest.get("model") == "pika-flex":
                return True
    return False


def get_pika_h3_video_generation_defaults(
    extra_body: Mapping[str, object] | None = None,
) -> VideoGenerationDefaults:
    del extra_body
    return VideoGenerationDefaults(
        width=832,
        height=480,
        num_frames=124,
        num_inference_steps=6,
        fps=24.0,
        flow_shift=12.0,
        dimension_multiple=32,
        output="pika.mp4",
        default_negative_prompt=None,
    )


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
