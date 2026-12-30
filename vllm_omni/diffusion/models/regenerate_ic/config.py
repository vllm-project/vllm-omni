# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regenerate IC checkpoint discovery and video API defaults."""

import json
from collections.abc import Mapping
from pathlib import Path

from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.errors import OmniClientError

IC_MODEL_ID = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC"
IC_REVISION = "54a7104b204fb46486cf85c2f600942118186d57"


def resolve_ic_output_size(extra: Mapping[str, object]) -> tuple[int, int]:
    if "latent_upscale" in extra:
        raise OmniClientError("Set output_size to select the IC output dimensions.")
    sizes = get_diffusion_model_metadata("RegenerateH3Pipeline").refinement_output_sizes
    size = extra.get("output_size")
    if size is None:
        size = sizes[0]
    if not isinstance(size, str) or size not in sizes:
        raise OmniClientError(f"IC output_size must be one of {', '.join(sizes)}.")
    width, height = size.split("x")
    return int(width), int(height)


def is_regenerate_ic_model(model: str) -> bool:
    if model.rstrip("/") == IC_MODEL_ID:
        return True
    path = Path(model) / "config.json"
    try:
        config = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and config.get("name") == "Open-H3-Regenerate-2K-IC"
