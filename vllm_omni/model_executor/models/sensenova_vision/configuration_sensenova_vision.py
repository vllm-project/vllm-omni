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
import os
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# BAGEL-compatible image-processor defaults used to patch SenseNova-Vision
# checkpoints that do not ship a preprocessor_config.json.  Transcribed from
# ByteDance-Seed/BAGEL-7B-MoT's preprocessor_config.json so the patched file
# drives SiglipImageProcessor exactly like the upstream BAGEL checkpoint.
# This is the canonical copy shared by the AR stage
# (vllm_omni/engine/arg_utils.py) and the DiT stage
# (vllm_omni/diffusion/models/sensenova_vision/pipeline_sensenova_vision.py)
# so the two stages stay in lockstep.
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


def ensure_sensenova_preprocessor_config(config_dir: str) -> bool:
    """Write ``preprocessor_config.json`` into ``config_dir`` if it is missing.

    Args:
        config_dir: A directory that otherwise mirrors the checkpoint (e.g. a
            temp dir containing symlinks to the checkpoint files).

    Returns:
        True if the file was written, False if it already existed.
    """
    config_path = os.path.join(config_dir, "preprocessor_config.json")
    if os.path.isfile(config_path):
        return False
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(SENSENOVA_VISION_PREPROCESSOR_CONFIG, f)
    logger.info(
        "SenseNova-Vision: wrote BAGEL-compatible preprocessor_config.json at %s",
        config_path,
    )
    return True


def prepare_sensenova_vision_config(model: str, hf_config_path: str | None, revision: str | None) -> None:
    """Prepare the AR config and processor from the same checkpoint revision."""
    from vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision import (
        register_vllm_sensenova_vision_tokenizer,
    )

    if not os.path.isdir(model):
        from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

        model = download_weights_from_hf_specific(model, cache_dir=None, allow_patterns=["*"], revision=revision)

    if hf_config_path:
        _merge_sensenova_split_configs(model, hf_config_path)
    # OmniBagelProcessor reads from the checkpoint, even with a patched HF config.
    ensure_sensenova_preprocessor_config(model)
    # Preserve added token IDs within the checkpoint's embedding vocabulary.
    register_vllm_sensenova_vision_tokenizer()


def _merge_sensenova_split_configs(config_root: str, hf_config_path: str) -> None:
    """Populate BagelConfig's nested configs from the local checkpoint files."""
    config_path = os.path.join(hf_config_path, "config.json")
    if not os.path.isfile(config_path):
        return
    try:
        with open(config_path) as f:
            config_dict = json.load(f)
    except (OSError, ValueError):
        return

    def _load_sibling(name: str) -> dict | None:
        try:
            with open(os.path.join(config_root, name)) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    llm_config = _load_sibling("llm_config.json")
    vit_config = _load_sibling("vit_config.json")
    if not llm_config or not vit_config:
        logger.warning(
            "SenseNova-Vision: could not load llm_config.json/vit_config.json for %s",
            config_root,
        )
        return

    config_dict["llm_config"] = llm_config
    config_dict["vit_config"] = vit_config
    with open(config_path, "w") as f:
        json.dump(config_dict, f)
    logger.info("Merged SenseNova-Vision split configs (llm_config/vit_config) into patched config")
