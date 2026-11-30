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


def _hub_cache_dir(stage_env: dict[str, Any]) -> Path | None:
    # The Hub reads these in precedence order when the worker starts.
    env = ChainMap(stage_env, os.environ)
    for key, suffix in (
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", "hub"),
        ("XDG_CACHE_HOME", "huggingface/hub"),
        ("HOME", ".cache/huggingface/hub"),
    ):
        if key in env:
            value = str(env[key])
            # Worker-specific expansions cannot be resolved in the launcher's environment.
            if "$" in value or value.startswith("~"):
                return None
            return Path(value) / suffix
    return Path.home() / ".cache/huggingface/hub"


def _same_weight_cache(talker: BaseVllmOmniStageConfig, codec: BaseVllmOmniStageConfig) -> bool:
    if talker.load_config.download_dir is not None or codec.load_config.download_dir is not None:
        return talker.load_config.download_dir == codec.load_config.download_dir
    talker_env, codec_env = talker.runtime_config.env or {}, codec.runtime_config.env or {}
    if talker_env == codec_env:
        return True
    model = talker.model_config
    if (model.model and Path(model.model).is_dir()) or REGEX_COMMIT_HASH.fullmatch(model.revision or ""):
        return True
    # The same mutable revision can refer to different snapshots in two offline caches.
    talker_cache = _hub_cache_dir(talker_env)
    return talker_cache is not None and talker_cache == _hub_cache_dir(codec_env)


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
        and _same_weight_cache(talker, codec)
        and talker.load_config.load_format == codec.load_config.load_format != "dummy"
        and talker.load_config.model_loader_extra_config == codec.load_config.model_loader_extra_config
        and codec_kernel_options(talker_extra) == codec_kernel_options(codec_extra)
    )
