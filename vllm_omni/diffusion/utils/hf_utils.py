# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
from collections.abc import Mapping
from functools import lru_cache

from vllm.logger import init_logger
from vllm.transformers_utils.config import get_hf_file_to_dict

logger = init_logger(__name__)

DIFFUSION_MODEL_INDEX_FILES = (
    "model_index.json",
    "modular_model_index.json",
)

_MAGI2_MODEL_ID = "sand-ai/MAGI-2-preview"
_MAGI2_REQUIRED_FILES = (
    "preview/model.safetensors.index.json",
    "text_encoder/config.json",
    "vae/Wan2.2_VAE.pth",
    "turbo_vae/checkpoint.ckpt",
)

# The released MAGI-2 keeps its transformer under ``base/``; the local
# checkpoint directory also holds the text encoder and the codecs.
_MAGI2_VIDEO_MODEL_ID = "sand-ai/MAGI-2"
_MAGI2_VIDEO_REQUIRED_FILES = (
    "base/model.safetensors.index.json",
    "turbo_vae/model.safetensors",
)

# Stability ships SA3 in its own format: ``model_config.json`` + weights, with
# no Diffusers index and no root ``config.json``.
_STABLE_AUDIO_3_MODEL_IDS = frozenset(
    {
        "stabilityai/stable-audio-3-medium",
        "stabilityai/stable-audio-3-small-music",
        "stabilityai/stable-audio-3-small-sfx",
    }
)


def get_diffusion_model_index(
    model_name: str,
    *,
    revision: str | None = None,
) -> dict | None:
    """Read the first standard Diffusers pipeline index available."""
    for filename in DIFFUSION_MODEL_INDEX_FILES:
        config = get_hf_file_to_dict(filename, model_name, revision=revision)
        if isinstance(config, Mapping):
            return dict(config)
    return None


def load_diffusers_config(model_name: str, *, revision: str | None = None) -> dict:
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline

    config = DiffusionPipeline.load_config(model_name, revision=revision)
    return config


def _looks_like_bagel(model_name: str, *, revision: str | None = None) -> bool:
    """Best-effort detection for Bagel (non-diffusers) diffusion models."""
    try:
        cfg = get_hf_file_to_dict("config.json", model_name, revision=revision)
        model_type = cfg.get("model_type")
        if model_type == "bagel":
            return True
        architectures = cfg.get("architectures") or []
        return "BagelForConditionalGeneration" in architectures
    except Exception:
        return False


def _looks_like_magi2_checkpoint(model_name: str, model_id: str, required_files: tuple[str, ...]) -> bool:
    normalized = str(model_name).strip().rstrip("/")
    hub_prefix = "https://huggingface.co/"
    if normalized.lower().startswith(hub_prefix):
        normalized = normalized[len(hub_prefix) :]
        normalized = normalized.split("/tree/", 1)[0]
    if normalized.lower() == model_id.lower():
        return True
    return os.path.isdir(normalized) and all(
        os.path.isfile(os.path.join(normalized, *relative.split("/"))) for relative in required_files
    )


def _looks_like_magi2(model_name: str) -> bool:
    """Detect the official Hub ID or a complete local Preview checkpoint."""
    return _looks_like_magi2_checkpoint(model_name, _MAGI2_MODEL_ID, _MAGI2_REQUIRED_FILES)


def _looks_like_magi2_video(model_name: str) -> bool:
    """Detect the released MAGI-2 by its Hub ID or by the transformer and decoder of a local checkpoint.

    The pipeline reports whichever of the separately downloaded text encoder
    and codecs a local directory still lacks.
    """
    return _looks_like_magi2_checkpoint(model_name, _MAGI2_VIDEO_MODEL_ID, _MAGI2_VIDEO_REQUIRED_FILES)


def _looks_like_stable_audio_3(model_name: str) -> bool:
    """Detect an official SA3 Hub ID or a local copy of its native checkpoint.

    Hub IDs match case-insensitively, as the Hub resolves them. A local
    directory must have SA3's native ``model_config.json`` layout (diffusion,
    pretransform and a T5Gemma text conditioner, which Stable Audio Open's
    ``t5`` lacks) and no Diffusers index, which stays authoritative. An existing
    directory is always read as one, even when its path spells an official ID.
    """
    model_dir = str(model_name)
    if not os.path.isdir(model_dir):
        return model_dir.lower() in _STABLE_AUDIO_3_MODEL_IDS
    config_path = os.path.join(model_dir, "model_config.json")
    if not os.path.isfile(config_path):
        return False
    if any(os.path.isfile(os.path.join(model_dir, index)) for index in DIFFUSION_MODEL_INDEX_FILES):
        return False
    try:
        with open(config_path, encoding="utf-8") as f:
            model = json.load(f)["model"]
        if "diffusion" not in model or "pretransform" not in model:
            return False
        return any(cond.get("type") == "t5gemma" for cond in model["conditioning"]["configs"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def is_dm1_flash_config(cfg: Mapping[str, object]) -> bool:
    """Recognize the released policy without importing its model implementation."""
    architectures = cfg.get("architectures")
    return (
        cfg.get("model_type") == "dm1_flash"
        and isinstance(architectures, (list, tuple))
        and "DM1FlashForCausalLM" in architectures
    )


def _looks_like_native_policy_or_praxis(model_name: str, *, revision: str | None = None) -> bool:
    """Read the root config once for native checkpoints without a Diffusers index."""
    try:
        cfg = get_hf_file_to_dict("config.json", model_name, revision=revision)
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, Mapping):
        return False
    return cfg.get("model_type") == "praxis" or is_dm1_flash_config(cfg)


def _looks_like_flux3(model_name: str, config: Mapping | None = None, *, revision: str | None = None) -> bool:
    """Detect the Flux3 package schema."""
    from vllm_omni.diffusion.utils.flux3_package import _is_flux3_package_config

    try:
        cfg = config if config is not None else get_hf_file_to_dict("config.json", model_name, revision=revision)
    except Exception:
        return False
    if not isinstance(cfg, Mapping):
        return False
    return _is_flux3_package_config(cfg)


def resolve_native_diffusion_model_class(model_name: str) -> str | None:
    """Resolve native checkpoints whose root has no HF or Diffusers config that names their pipeline."""
    from vllm_omni.diffusion.models.depth_anything_3.checkpoints import resolve_variant
    from vllm_omni.diffusion.models.invoker_render.assets import (
        INVOKER_RENDER_PIPELINE_CLASS_NAME,
        is_invoker_render_bundle,
    )
    from vllm_omni.diffusion.models.kyutai_aura.config import resolve_kyutai_aura_config, unsupported_kyutai_aura
    from vllm_omni.diffusion.models.regenerate_ic.config import is_regenerate_ic_model
    from vllm_omni.diffusion.models.sam3d_body.checkpoints import is_sam3d_body_checkpoint
    from vllm_omni.diffusion.models.video_depth_anything.checkpoints import resolve_checkpoint

    if is_invoker_render_bundle(model_name):
        return INVOKER_RENDER_PIPELINE_CLASS_NAME
    if is_regenerate_ic_model(model_name):
        return "RegenerateH3Pipeline"
    if resolve_kyutai_aura_config(model_name) is not None or unsupported_kyutai_aura(model_name) is not None:
        return "KyutaiAuraPipeline"  # the pipeline explains a checkpoint that is not supported yet
    if _looks_like_magi2(model_name):
        return "Magi2Pipeline"
    if _looks_like_magi2_video(model_name):
        return "Magi2VideoPipeline"
    if _looks_like_stable_audio_3(model_name):
        return "StableAudio3Pipeline"
    if resolve_checkpoint(model_name) is not None:
        return "VideoDepthAnythingPipeline"
    if resolve_variant(model_name) is not None:
        return "DepthAnything3Pipeline"
    if is_sam3d_body_checkpoint(model_name):
        return "Sam3DBodyPipeline"
    return None


def _looks_like_dreamzero(model_name: str, *, revision: str | None = None) -> bool:
    """Best-effort detection for DreamZero-style VLA diffusion checkpoints."""
    try:
        cfg = get_hf_file_to_dict("config.json", model_name, revision=revision)
        if cfg.get("model_type") != "vla":
            return False
        action_head_cfg = cfg.get("action_head_cfg") or {}
        if not isinstance(action_head_cfg, Mapping):
            return False
        action_head_config = action_head_cfg.get("config") or {}
        if not isinstance(action_head_config, Mapping):
            return False
        diffusion_model_cfg = action_head_config.get("diffusion_model_cfg") or {}
        if not isinstance(diffusion_model_cfg, Mapping):
            return False
        return (
            action_head_cfg.get("_target_")
            == "groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf.WANPolicyHead"
            and diffusion_model_cfg.get("_target_")
            == ("groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk.CausalWanModel")
        )
    except Exception:
        return False


HIDREAM_O1_SIGNATURE_WEIGHTS = (
    "model.final_layer2.linear.weight",
    "final_layer2.linear.weight",
)


def _looks_like_hidream_o1(model_name: str, config: Mapping | None = None, *, revision: str | None = None) -> bool:
    """Detect HiDream-O1 without matching regular Qwen3-VL checkpoints."""
    try:
        cfg = config if config is not None else get_hf_file_to_dict("config.json", model_name, revision=revision)
        if not isinstance(cfg, Mapping) or cfg.get("model_type") != "qwen3_vl":
            return False

        index = get_hf_file_to_dict("model.safetensors.index.json", model_name, revision=revision)
        if not isinstance(index, Mapping):
            return False
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, Mapping):
            return False
        return any(key in weight_map for key in HIDREAM_O1_SIGNATURE_WEIGHTS)
    except (AttributeError, OSError, TypeError, ValueError):
        return False


@lru_cache
def is_diffusion_model(model_name: str, *, revision: str | None = None) -> bool:
    """Check if a model is a diffusion model.

    Uses multiple fallback strategies to detect diffusion models:
    1. Check the local file system for a standard Diffusers index
    2. Check using vllm's get_hf_file_to_dict utility
    3. Try the standard diffusers approach (may fail due to import issues)
    """
    # Some native diffusion checkpoints have neither a standard Diffusers
    # index nor a root HF config. Recognize their exact Hub ID/local signature.
    if resolve_native_diffusion_model_class(model_name) is not None:
        return True

    # Strategy 1: Check local file system first (fastest, avoids import issues)
    if os.path.isdir(model_name):
        for filename in DIFFUSION_MODEL_INDEX_FILES:
            model_index_path = os.path.join(model_name, filename)
            if not os.path.exists(model_index_path):
                continue
            try:
                import json

                with open(model_index_path) as f:
                    config_dict = json.load(f)
                if config_dict.get("_class_name") and config_dict.get("_diffusers_version"):
                    logger.debug("Detected diffusion model via local %s", filename)
                    return True
            except Exception as e:
                logger.debug("Failed to read local %s: %s", filename, e)

    # Strategy 2: Check using vllm's utility (works for both local and remote models)
    # get_hf_file_to_dict can raise for local paths that don't resolve to a Hub
    # repo id (see resolve_model_class_name's identical guard for the same call).
    try:
        config_dict = get_diffusion_model_index(model_name, revision=revision)
    except Exception as e:
        logger.debug("Failed to fetch diffusion model index via vllm utility: %s", e)
        config_dict = None
    if config_dict is not None and config_dict.get("_class_name") and config_dict.get("_diffusers_version"):
        logger.debug("Detected diffusion model via a standard Diffusers index")
        return True

    # Strategy 3: Try the standard diffusers approach (may fail due to import issues)
    # This is last because it requires importing diffusers/xformers/flash_attn
    # which may have compatibility issues
    try:
        load_diffusers_config(model_name, revision=revision)
        return True
    except (ImportError, ModuleNotFoundError) as e:
        logger.debug("Failed to import diffusers dependencies: %s", e)
        logger.debug("This may be due to flash_attn/PyTorch version mismatch")
    except Exception as e:
        logger.debug("Failed to load diffusers config via DiffusionPipeline: %s", e)

    return (
        _looks_like_native_policy_or_praxis(model_name, revision=revision)
        or _looks_like_bagel(model_name, revision=revision)
        or _looks_like_dreamzero(model_name, revision=revision)
        or _looks_like_hidream_o1(model_name, revision=revision)
    )
