# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""SenseNova-Vision-7B-MoT config helpers.

SenseNova-Vision stores its real Qwen2/SigLIP parameters in sibling
``llm_config.json`` / ``vit_config.json`` (BAGEL-fork layout) while the
top-level ``config.json`` is metadata-only. ``BagelConfig`` builds proper
``Qwen2Config`` / ``SiglipVisionConfig`` from the nested ``llm_config`` /
``vit_config`` keys, so this helper merges the sibling configs into a patched
``config.json`` before vLLM parses it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

logger = init_logger(__name__)

# In-memory SigLIP defaults for checkpoints without preprocessor_config.json.
# Matches ByteDance-Seed/BAGEL-7B-MoT.
SENSENOVA_VISION_PREPROCESSOR_CONFIG: dict[str, Any] = {
    "image_processor_type": "SiglipImageProcessor",
    "size": {"height": 980, "width": 980},
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
}


def prepare_sensenova_vision_config(model: str, temp_config_dir: str | None, revision: str | None) -> None:
    """Register the tokenizer and merge split configs only into the engine's temporary copy."""
    from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
        register_vllm_sensenova_vision_tokenizer,
    )

    register_vllm_sensenova_vision_tokenizer()
    if not temp_config_dir:
        return

    llm_config = get_hf_file_to_dict("llm_config.json", model, revision=revision)
    vit_config = get_hf_file_to_dict("vit_config.json", model, revision=revision)
    if not llm_config or not vit_config:
        logger.warning("SenseNova-Vision: could not load llm_config.json/vit_config.json for %s", model)
        return

    config_path = Path(temp_config_dir) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(llm_config=llm_config, vit_config=vit_config)
    config_path.write_text(json.dumps(config), encoding="utf-8")
