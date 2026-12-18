# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configuration shared by the Talker's first-frame decoder and the Code2Wav stage."""

from __future__ import annotations

import os
from collections import ChainMap
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from huggingface_hub.file_download import REGEX_COMMIT_HASH

from vllm_omni.model_executor.models.common.qwen3_config import parse_bool_config, stage_options
from vllm_omni.model_executor.models.common.talker_first_audio import supports_talker_first_audio
from vllm_omni.model_executor.stage_input_processors.chunk_size_utils import parse_chunk_ramp
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_omni.config.model import OmniModelConfig
    from vllm_omni.config.omni_config import BaseVllmOmniStageConfig
    from vllm_omni.engine.stage_init_utils import ReplicaInitPlan

# Written only by resolve_first_frame_connector_spec after the codec match. A
# pipeline that reuses this Talker without that hook keeps the Code2Wav path.
FIRST_FRAME_DECODER_VERIFIED_KEY = "_first_frame_decoder_verified"

_CODEC_KERNEL_DEFAULTS = {
    "codec_cudnn_fp32_fallback": True,
    "codec_cudnn_benchmark": False,
    "codec_fused_snake": False,
    "codec_time_major_conv": False,
}


def codec_kernel_options(extra: Mapping[str, Any]) -> dict[str, bool]:
    return {key: extra.get(key, default) for key, default in _CODEC_KERNEL_DEFAULTS.items()}


def talker_first_audio_enabled(vllm_config: VllmConfig) -> bool:
    """The launcher and worker use the same resolved configuration."""
    options = stage_options(
        getattr(vllm_config.model_config, "stage_connector_config", None),
        getattr(vllm_config, "additional_config", None),
    )
    if (
        not parse_bool_config(options.get("talker_first_audio"))
        or options.get(FIRST_FRAME_DECODER_VERIFIED_KEY) is not True
    ):
        return False
    if not current_omni_platform.is_cuda() and current_omni_platform.is_rocm():
        from vllm.triton_utils import HAS_TRITON

        connector_cfg = getattr(vllm_config.model_config, "stage_connector_config", None) or {}
        kernel_options = codec_kernel_options(connector_cfg.get("extra") or {})
        if not (
            HAS_TRITON and bool(kernel_options["codec_fused_snake"]) and kernel_options["codec_time_major_conv"] is True
        ):
            return False
    ramp = parse_chunk_ramp(options)
    initial_frames = ramp[0] if ramp else int(options.get("initial_codec_chunk_frames") or 0)
    return (
        initial_frames == 1
        and os.environ.get("VLLM_OMNI_TALKER_FIRST_AUDIO", "1") == "1"
        and supports_talker_first_audio(vllm_config, allow_rocm=True)
    )


def _remote_weight_source(
    env: Mapping[str, str], *, use_hub_cache: bool = True
) -> tuple[tuple[str, ...], Path | None] | None:
    """Identify a download backend, endpoint settings and snapshot cache."""
    if str(env.get("VLLM_USE_MODELSCOPE", "")).strip().lower() in ("1", "true"):
        hub = ("modelscope", str(env.get("MODELSCOPE_DOMAIN", "")), str(env.get("MODELSCOPE_PREFER_AI_SITE", "")))
        # vLLM resolves the ModelScope repo before applying download_dir. Offline
        # ModelScope reads its cached files even when given a full commit hash.
        cache_settings = [("MODELSCOPE_CACHE", "")]
        home_suffix = ".cache/modelscope/hub"
    else:
        hub = ("huggingface", str(env.get("HF_ENDPOINT", "")), str(env.get("HUGGINGFACE_CO_STAGING", "")))
        if not use_hub_cache:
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
    use_hub_cache = talker.load_config.download_dir is None and not REGEX_COMMIT_HASH.fullmatch(
        talker.model_config.revision or ""
    )
    source = _remote_weight_source(ChainMap(talker.runtime_config.env or {}, os.environ), use_hub_cache=use_hub_cache)
    return source is not None and source == _remote_weight_source(
        ChainMap(codec.runtime_config.env or {}, os.environ), use_hub_cache=use_hub_cache
    )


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


def resolve_first_frame_connector_spec(
    talker: Any,
    spec: dict[str, Any],
    local_stages: Sequence[Any],
    edge_spec: Callable[[int], dict[str, Any]],
) -> dict[str, Any]:
    """Link the Talker to a local Code2Wav whose decoder it can duplicate."""
    from vllm_omni.config.omni_config import BaseVllmOmniStageConfig

    extra = {key: value for key, value in spec.get("extra", {}).items() if key != FIRST_FRAME_DECODER_VERIFIED_KEY}
    spec["extra"] = extra
    # The Talker loads code2wav.* from its own checkpoint. A separately
    # launched or independently updated codec must render the entire stream.
    codec = (
        next(
            (
                stage
                for stage in local_stages
                if isinstance(stage, BaseVllmOmniStageConfig)
                and stage.model_stage == "code2wav"
                and talker.stage_id in stage.input_sources
            ),
            None,
        )
        if isinstance(talker, BaseVllmOmniStageConfig)
        else None
    )
    if (
        codec is not None
        and talker.connector_config.async_chunk
        and first_frame_decoders_match(talker, codec, spec, edge_spec(codec.stage_id))
    ):
        # The local control plane must retire the duplicate decoder before
        # either stage can change its weights independently.
        options = stage_options(spec, talker.runtime_config.additional_config)
        if parse_bool_config(options.get("talker_first_audio")):
            spec["first_frame_codec_stage_id"] = codec.stage_id
            spec["extra"] = {**extra, FIRST_FRAME_DECODER_VERIFIED_KEY: True}
        return spec
    spec["extra"] = {**spec.get("extra", {}), "talker_first_audio": False}
    return spec


def finalize_first_frame_decoder(talker: ReplicaInitPlan, codec: ReplicaInitPlan | None) -> None:
    """Confirm the actual worker settings and checkpoint after both stages resolve."""
    config = talker.stage_vllm_config
    assert config is not None and talker.engine_args_dict is not None
    if (
        codec is not None
        and codec.stage_vllm_config is not None
        and talker_first_audio_enabled(config)
        and _pin_matching_checkpoints(
            config.model_config, codec.stage_vllm_config.model_config, talker.stage_cfg, codec.stage_cfg
        )
    ):
        return

    # EngineArgs copied the connector extra into ModelConfig. Disable the
    # worker decoder and the pool's preflight dependency together before spawn.
    config.model_config.stage_connector_config["extra"]["talker_first_audio"] = False
    spec = talker.stage_connector_spec
    spec["extra"] = {**spec.get("extra", {}), "talker_first_audio": False}
    del spec["first_frame_codec_stage_id"]
    talker.engine_args_dict["stage_connector_spec"] = spec


def _hub_offline(env: Mapping[str, Any]) -> bool:
    # StageRuntime converts YAML scalars to strings before worker launch.
    value = str(env.get("HF_HUB_OFFLINE", "")) or str(env.get("TRANSFORMERS_OFFLINE", ""))
    return value.upper() in {"1", "ON", "YES", "TRUE"}


def _pin_matching_checkpoints(
    first: OmniModelConfig, second: OmniModelConfig, talker: BaseVllmOmniStageConfig, codec: BaseVllmOmniStageConfig
) -> bool:
    if first.model != second.model or first.model_weights or second.model_weights:
        return False
    # Offline vLLM replaces Hub IDs with the resolved snapshot directory.
    # This also covers explicitly shared local checkpoints and model subdirs.
    if Path(first.model).is_dir():
        return True
    pinned = REGEX_COMMIT_HASH.fullmatch(talker.model_config.revision or "") is not None
    launcher = _remote_weight_source(os.environ, use_hub_cache=not pinned)
    # ModelConfig resolves mutable refs in the launcher, before stage env is
    # applied. Even with a shared download_dir, that lookup uses the Hub cache.
    same_context = True
    for stage, model in ((talker, first), (codec, second)):
        env = ChainMap(stage.runtime_config.env or {}, os.environ)
        if (
            launcher is None
            or launcher[0][0] != "huggingface"
            or _remote_weight_source(env, use_hub_cache=not pinned) != launcher
            or (not pinned and _hub_offline(env) != _hub_offline(os.environ))
        ):
            # Hub loaders also use the commit attached to a ResolvedRevision.
            # Keep the requested branch string for this worker's own lookup.
            if getattr(model.revision, "resolved", None) is not None:
                model.revision = str(model.revision)
            same_context = False
    if not same_context:
        return False
    # Online vLLM keeps the requested branch as the revision's string value.
    # Pin the actual weight loaders to the commit resolved for the model repo.
    commit = getattr(first.revision, "resolved", first.revision)
    if not REGEX_COMMIT_HASH.fullmatch(commit or "") or commit != getattr(second.revision, "resolved", second.revision):
        return False
    first.revision = second.revision = commit
    return True
