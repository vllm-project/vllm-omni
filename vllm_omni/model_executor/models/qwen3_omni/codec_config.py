# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration shared by the Talker's first-frame decoder and the Code2Wav stage."""

from __future__ import annotations

import os
from collections import ChainMap
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from huggingface_hub.file_download import REGEX_COMMIT_HASH

if TYPE_CHECKING:
    from vllm_omni.config.omni_config import BaseVllmOmniStageConfig

_CODEC_KERNEL_DEFAULTS = {
    "codec_cudnn_fp32_fallback": True,
    "codec_cudnn_benchmark": False,
    "codec_fused_snake": False,
}


def codec_kernel_options(extra: Mapping[str, Any]) -> dict[str, bool]:
    return {key: extra.get(key, default) for key, default in _CODEC_KERNEL_DEFAULTS.items()}


def _remote_weight_source(stage: BaseVllmOmniStageConfig) -> tuple[tuple[str, ...], Path | None] | None:
    """Identify the worker's download backend, endpoint settings and snapshot cache."""
    env = ChainMap(stage.runtime_config.env or {}, os.environ)
    if str(env.get("VLLM_USE_MODELSCOPE", "")).strip().lower() in ("1", "true"):
        hub = ("modelscope", str(env.get("MODELSCOPE_DOMAIN", "")), str(env.get("MODELSCOPE_PREFER_AI_SITE", "")))
        # vLLM resolves the ModelScope repo before applying download_dir. Offline
        # ModelScope reads its cached files even when given a full commit hash.
        cache_settings = [("MODELSCOPE_CACHE", "")]
        home_suffix = ".cache/modelscope/hub"
    else:
        hub = ("huggingface", str(env.get("HF_ENDPOINT", "")), str(env.get("HUGGINGFACE_CO_STAGING", "")))
        if stage.load_config.download_dir is not None or REGEX_COMMIT_HASH.fullmatch(stage.model_config.revision or ""):
            return hub, None
        cache_settings = [
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", "hub"),
            ("XDG_CACHE_HOME", "huggingface/hub"),
        ]
        home_suffix = ".cache/huggingface/hub"

    for key, suffix in (*cache_settings, ("HOME", home_suffix)):
        if key in env:
            value = str(env[key])
            # Worker-specific expansions cannot be resolved in the launcher's environment.
            if "$" in value or value.startswith("~"):
                return None
            return hub, Path(value) / suffix
    return hub, Path.home() / home_suffix


def _same_weight_source(talker: BaseVllmOmniStageConfig, codec: BaseVllmOmniStageConfig) -> bool:
    if talker.load_config.download_dir != codec.load_config.download_dir:
        return False
    if (talker.runtime_config.env or {}) == (codec.runtime_config.env or {}):
        return True
    model = talker.model_config.model
    if model and Path(model).is_dir():
        return True
    source = _remote_weight_source(talker)
    return source is not None and source == _remote_weight_source(codec)


def first_frame_decoders_match(
    talker: BaseVllmOmniStageConfig,
    codec: BaseVllmOmniStageConfig,
    talker_spec: Mapping[str, Any],
    codec_spec: Mapping[str, Any],
) -> bool:
    talker_model, codec_model = talker.model_config, codec.model_config
    talker_extra, codec_extra = talker_spec.get("extra", {}), codec_spec.get("extra", {})
    devices = talker.runtime_config.devices
    return (
        # The cuDNN precision workaround depends on the GPU architecture.
        devices is not None
        and devices.isdecimal()
        and devices == codec.runtime_config.devices
        # A device ordinal can be a per-replica template. Ray and external
        # executors can also place the worker on another host.
        and all(
            stage.runtime_config.num_replicas == 1
            and stage.runtime_config.distributed_executor_backend in (None, "uni", "mp")
            and stage.parallel_config.world_size_across_dp == 1
            and stage.parallel_config.nnodes == 1
            for stage in (talker, codec)
        )
        and talker.weight_transfer_config is None
        and codec.weight_transfer_config is None
        and talker_model.model == codec_model.model
        and talker_model.model_subdir == codec_model.model_subdir
        and talker_model.model_arch == codec_model.model_arch
        and talker_model.revision == codec_model.revision
        and talker_model.code_revision == codec_model.code_revision
        and talker_model.trust_remote_code == codec_model.trust_remote_code
        and talker_model.dtype == codec_model.dtype
        and talker.quantization_config == codec.quantization_config
        and talker_model.hf_config_path == codec_model.hf_config_path
        and not callable(talker_model.hf_overrides)
        and (talker_model.hf_overrides or {}) == (codec_model.hf_overrides or {})
        and talker.load_config.config_format == codec.load_config.config_format
        and _same_weight_source(talker, codec)
        and talker.load_config.load_format == codec.load_config.load_format != "dummy"
        and talker.load_config.model_loader_extra_config == codec.load_config.model_loader_extra_config
        and codec_kernel_options(talker_extra) == codec_kernel_options(codec_extra)
    )
