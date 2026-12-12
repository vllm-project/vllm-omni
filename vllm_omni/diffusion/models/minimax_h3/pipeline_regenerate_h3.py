# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serve the IC refiner through the existing Regenerate request path."""

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar

from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_extras.regenerate_h3 import IC_MODEL_ID, IC_REVISION

from .pika import PIKA_BASE_REVISION
from .pipeline_minimax_h3 import MiniMaxH3Pipeline, get_minimax_h3_post_process_func
from .regenerate import REGENERATE_UPSCALER_FILE
from .regenerate_ic import IC_HYPERFLOW_FILE, IC_LORA_FILE, IC_SHARP_FILE, IC_SILENCE_FILE

__all__ = ["RegenerateH3Pipeline", "get_minimax_h3_post_process_func"]


class RegenerateH3Pipeline(MiniMaxH3Pipeline):
    diffusion_lora_fixed_adapter: ClassVar[bool] = True
    default_num_inference_steps: ClassVar[int] = 3

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        if od_config.lora_path is not None or od_config.lora_scale != 1.0:
            raise ValueError("Regenerate IC bundles its three adapters; remove the startup LoRA override")
        root = Path(od_config.model)
        if not root.is_dir():
            if str(od_config.model).rstrip("/") != IC_MODEL_ID:
                raise ValueError(f"Expected {IC_MODEL_ID} or a local IC bundle")
            root = Path(
                download_weights_from_hf_specific(
                    model_name_or_path=IC_MODEL_ID,
                    cache_dir=None,
                    allow_patterns=[
                        "config.json",
                        IC_LORA_FILE,
                        IC_HYPERFLOW_FILE,
                        IC_SHARP_FILE,
                        IC_SILENCE_FILE,
                        REGENERATE_UPSCALER_FILE,
                        "lora/lora_config.json",
                        "LICENSE",
                        "NOTICE",
                    ],
                    revision=od_config.revision or IC_REVISION,
                    require_all=True,
                )
            )
        additional = od_config.additional_config or {}
        base = additional.get("regenerate_base_model_path")
        if base is None:
            base = download_weights_from_hf_specific(
                model_name_or_path="MiniMaxAI/MiniMax-H3",
                cache_dir=None,
                allow_patterns=["Ref2VA/**"],
                revision=PIKA_BASE_REVISION,
                require_all=True,
            )
        base = Path(base)
        if base.name != "Ref2VA":
            base = base / "Ref2VA"
        if not (base / "model_index.json").is_file():
            raise ValueError("IC needs the original native Ref2VA base")
        od_config.model = str(base)
        od_config.revision = None
        od_config.task_type = "ref2va"
        od_config.lora_path = str(root)
        od_config.set_tf_model_config(
            TransformerConfig.from_dict(json.loads((base / "transformer/config.json").read_text()))
        )
        cache = od_config.cache_config
        cache = dict(cache) if isinstance(cache, dict) else asdict(cache)
        cache.update(cache.pop("_extra_params", {}))
        od_config.cache_config = {
            **cache,
            "minimax_h3_adaln_cache": False,
            "minimax_h3_adaln_offload": False,
        }
        super().__init__(od_config=od_config, prefix=prefix)
        if not self.load_text_encoder or not self.load_vae_encoder or self._regenerate is None:
            raise ValueError("IC currently needs local text/vision and VAE encoding")

    def _prepare_request_inputs(self, raw_prompt, sampling):
        sampling = copy.copy(sampling)
        extra = dict(sampling.extra_args or {})
        if extra.get("regenerate") is not True:
            raise OmniClientError("IC needs source_video and regenerate=true")
        if extra.get("task", "ref2va") != "ref2va":
            raise OmniClientError("IC uses the Ref2VA task")
        if not isinstance(raw_prompt, dict):
            raise OmniClientError("IC needs a prompt with a source_video draft")
        media = dict(raw_prompt.get("multi_modal_data") or {})
        if any(media.get(key) is not None for key in ("image", "video", "audio", "source_audio")):
            raise OmniClientError("IC takes only the draft as source_video and its original prompt")
        if media.get("source_video") is None:
            raise OmniClientError("IC needs source_video")
        media["video"] = [media["source_video"]]
        sampling.extra_args = {**extra, "task": "ref2va", "regenerate_ic": True}
        return super()._prepare_request_inputs({**raw_prompt, "multi_modal_data": media}, sampling)
