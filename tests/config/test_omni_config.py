# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the additive structured Omni config."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import asdict, fields, replace
from inspect import Parameter, signature
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest
import torch
from pydantic import ValidationError
from pydantic.fields import FieldInfo
from transformers import Qwen3OmniMoeConfig
from vllm.config import CacheConfig as VllmCacheConfig
from vllm.config import CompilationConfig as VllmCompilationConfig
from vllm.config import LoadConfig as VllmLoadConfig
from vllm.config import LoRAConfig as VllmLoRAConfig
from vllm.config import ParallelConfig as VllmParallelConfig
from vllm.config import ProfilerConfig as VllmProfilerConfig
from vllm.config import SchedulerConfig as VllmSchedulerConfig

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni import platforms
from vllm_omni.config import omni_config as omni_config_module
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import (
    BaseVllmOmniStageConfig,
    OmniStageCacheConfig,
    OmniStageConnectorConfig,
    OmniStageDiffusionParallelConfig,
    OmniStageLoadConfig,
    OmniStageLoRAConfig,
    OmniStageModelConfig,
    OmniStageParallelConfig,
    OmniStageRuntimeConfig,
    OmniStageSchedulerConfig,
    VllmOmniARStageConfig,
    VllmOmniConfig,
    VllmOmniDiffusionStageConfig,
    VllmOmniGenerationStageConfig,
)
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.resolver import _apply_generic_stage_overrides, _flatten_stage_overrides
from vllm_omni.config.stage_config import (
    _STAGE_DEPLOY_FIELDS,
    NON_STAGE_OVERRIDE_FIELDS,
    PIPELINE_WIDE_ENGINE_FIELDS,
    SERVE_CLI_SCOPE_KEY,
    DeployConfig,
    DuplexSessionRuntimeConfig,
    PipelineConfig,
    StageDeployConfig,
    StageExecutionType,
    StagePipelineConfig,
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    resolve_deploy_yaml,
    update_deploy_config_async_chunk_enabled,
)
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.engine.stage_engine_startup import _serialize_stage_config
from vllm_omni.engine.stage_init_utils import (
    build_engine_args_dict_from_omni_stage_config,
    build_legacy_engine_args_dict,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEPLOY_DIR = Path(__file__).parents[2] / "vllm_omni" / "deploy"


@pytest.mark.parametrize("async_chunk", [None, False, True])
def test_native_kv_transfer_disables_async_chunk(async_chunk):
    """Ensure that a multistage pipeline that supports async chunk disables it if we have a kv transfer config."""
    pipeline = PipelineConfig(
        model_type="test",
        stages=(
            # async_chunk_process_next_stage_input_func doesn't matter, it just needs to exist for this test.
            StagePipelineConfig(stage_id=0, model_stage="ar", async_chunk_process_next_stage_input_func="foo.bar"),
            StagePipelineConfig(stage_id=1, model_stage="dit", input_sources=(0,), final_output=True),
        ),
    )
    kv_transfer_config = {"kv_connector": "MooncakeConnector"}
    deploy = DeployConfig(
        async_chunk=async_chunk,
        stages=[
            StageDeployConfig(stage_id=0, engine_extras={"kv_transfer_config": kv_transfer_config}),
            StageDeployConfig(stage_id=1, engine_extras={"kv_transfer_config": kv_transfer_config}),
        ],
    )
    update_deploy_config_async_chunk_enabled(pipeline, deploy)
    assert not deploy.async_chunk


@pytest.fixture(autouse=True)
def _stable_test_platform(monkeypatch):
    from vllm_omni import platforms

    platform = platforms.current_omni_platform
    monkeypatch.setattr(platform, "device_name", "cpu", raising=False)
    monkeypatch.setattr(platform, "device_type", "cpu", raising=False)


def _load_default_deploy(pipeline: PipelineConfig) -> DeployConfig:
    if pipeline.default_deploy_config_name is not None:
        return load_deploy_config(_DEPLOY_DIR / pipeline.default_deploy_config_name)
    return DeployConfig()


def _resolve_pipeline_or_skip(model_type: str, hf_config=None) -> PipelineConfig:
    pipeline = resolve_pipeline_config(model_type, hf_config)
    if pipeline is None:
        pytest.skip(f"Pipeline {model_type!r} requires an HF config to resolve")
    return pipeline


def _from_pipeline_key(
    model_type: str,
    hf_config=None,
    deploy_config_path: str | None = None,
    cli_overrides: dict | None = None,
) -> VllmOmniConfig:
    return VllmOmniConfig.from_pipeline_config(
        _resolve_pipeline_or_skip(model_type, hf_config),
        deploy_config_path=deploy_config_path,
        cli_overrides=cli_overrides,
    )


def test_aura_v2_dflash_only_overrides_thinker() -> None:
    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    base = _from_pipeline_key("aura_omni", deploy_config_path=get_deploy_config_path("aura_omni_v2_2gpu.yaml"))
    dflash = _from_pipeline_key("aura_omni", deploy_config_path=get_deploy_config_path("aura_omni_v2_2gpu_dflash.yaml"))
    for stage_id in range(4):
        original = base.stage_by_id(stage_id)
        candidate = dflash.stage_by_id(stage_id)
        expected = _project_omni_stage_engine_args(original)
        assert not expected.get("speculative_config")
        if stage_id == 1:
            expected["speculative_config"] = {
                "method": "dflash",
                "model": "z-lab/Qwen3.5-9B-DFlash",
                "revision": "5fc3b3d474760f18c516db87d84c37edbfd3ede6",
                "num_speculative_tokens": 3,
            }
        assert _project_omni_stage_engine_args(candidate) == expected
        assert candidate.model_config.default_sampling_params == original.model_config.default_sampling_params


@pytest.mark.parametrize("deploy_name", ["aura_omni_v2.yaml", "aura_omni_v2_2gpu.yaml"])
def test_aura_v2_thinker_projects_native_prefix_caching(deploy_name):
    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    plan = _from_pipeline_key("aura_omni", deploy_config_path=get_deploy_config_path(deploy_name))
    thinker = plan.stage_by_id(1)
    assert thinker.cache_config.enable_prefix_caching is True
    args = _project_omni_stage_engine_args(thinker)
    assert args["enable_prefix_caching"] is True
    assert "mamba_cache_mode" not in args


@pytest.mark.parametrize("deploy_name", ["aura_omni_v2.yaml", "aura_omni_v2_2gpu.yaml"])
def test_aura_v2_thinker_admits_video_history_through_pruning(deploy_name):
    from vllm.config.multimodal import MultiModalConfig

    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args
    from vllm_omni.model_executor.models.aura_omni.duplex.history import SessionHistory
    from vllm_omni.model_executor.models.aura_omni.qwen3_5 import AuraQwen3_5ProcessingInfo

    plan = _from_pipeline_key("aura_omni", deploy_config_path=get_deploy_config_path(deploy_name))
    args = _project_omni_stage_engine_args(plan.stage_by_id(1))
    mm_config = MultiModalConfig(limit_per_prompt=args.get("limit_mm_per_prompt") or {})
    info = AuraQwen3_5ProcessingInfo(SimpleNamespace(get_mm_config=lambda: mm_config))
    history = SessionHistory(session_id="aura-video")
    sizes = []
    for _ in range(history.max_video_rounds + 1):
        history.begin_user_turn("", video=object())
        clip_count = len(history.retained_videos()) + 1
        info.validate_num_items("video", clip_count)
        sizes.append(clip_count)
        history.commit_turn("<|silent|>")

    assert info.allowed_mm_limits["video"] == max(sizes) == history.max_video_rounds
    assert sizes[-1] == history.max_video_rounds + 1 - history.video_rounds_to_remove


@pytest.mark.parametrize("platform", ["cuda", "npu", "xpu"])
@pytest.mark.parametrize(
    "deploy_name,pipeline_key",
    [
        ("hunyuan_image3_ar.yaml", "hunyuan_image3_ar"),
        ("hunyuan_image_3_moe.yaml", "hunyuan_image_3_moe"),
        ("hunyuan-image-3-mooncakeconnector.yaml", "hunyuan_image_3_moe"),
    ],
)
def test_hunyuan_ar_platform_runner_defaults(platform, deploy_name, pipeline_key):
    pipeline = _resolve_pipeline_or_skip(pipeline_key)
    deploy = _apply_platform_overrides(load_deploy_config(_DEPLOY_DIR / deploy_name), platform=platform)
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert stages[0].yaml_engine_args["use_v2_model_runner"] is True
    assert stages[0].yaml_engine_args["supports_native_mrv2_data_plane"] is True


@pytest.mark.parametrize("platform", ["npu", "cuda", "xpu"])
def test_hunyuan_ar_a2_graph_profile(platform, monkeypatch, tmp_path):
    from vllm.config import CompilationMode, CUDAGraphMode

    from vllm_omni import platforms
    from vllm_omni.engine.arg_utils import OmniEngineArgs
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.entrypoints.utils import filter_dataclass_kwargs

    monkeypatch.setattr(platforms.current_omni_platform, "device_name", platform)
    monkeypatch.setattr(platforms.current_omni_platform, "device_type", platform)

    def resolve(filename):
        config = _from_pipeline_key("hunyuan_image3_ar", deploy_config_path=str(_DEPLOY_DIR / filename))
        args = build_engine_args_dict_from_omni_stage_config(config.stage_by_id(0), model=str(tmp_path))
        return OmniEngineArgs(**filter_dataclass_kwargs(OmniEngineArgs, args))

    default = resolve("hunyuan_image3_ar.yaml")
    resolved = resolve("hunyuan_image3_ar_a2_graph.yaml")
    base = _apply_platform_overrides(
        load_deploy_config(_DEPLOY_DIR / "hunyuan_image3_ar.yaml"),
        platform=platform,
    )
    graph = _apply_platform_overrides(
        load_deploy_config(_DEPLOY_DIR / "hunyuan_image3_ar_a2_graph.yaml"),
        platform=platform,
    )
    if platform != "npu":
        assert graph.stages == base.stages
        assert resolved.enforce_eager == default.enforce_eager
        assert asdict(resolved.compilation_config) == asdict(default.compilation_config)
        assert resolved.additional_config == default.additional_config
        return
    assert default.enforce_eager is True
    assert base.stages[0].compilation_config is None
    pipeline = _resolve_pipeline_or_skip("hunyuan_image3_ar")
    base_args = merge_pipeline_deploy(pipeline, base)[0].yaml_engine_args
    graph_args = merge_pipeline_deploy(pipeline, graph)[0].yaml_engine_args
    for key in ("use_v2_model_runner", "supports_native_mrv2_data_plane", "hf_overrides"):
        assert graph_args[key] == base_args[key]
    stage = graph.stages[0]
    assert stage.enforce_eager is False
    assert stage.devices == "0,1,2,3"
    assert stage.tensor_parallel_size == 4
    assert stage.max_num_seqs == 8
    assert stage.max_model_len == 4096
    assert stage.max_num_batched_tokens == 2048
    assert stage.gpu_memory_utilization == 0.90
    assert stage.skip_mm_profiling is True
    assert resolved.enforce_eager is False
    assert resolved.tensor_parallel_size == 4
    assert resolved.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert resolved.compilation_config.cudagraph_mode == CUDAGraphMode.FULL
    assert resolved.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8]
    assert resolved.limit_mm_per_prompt == {"image": 0, "img2img": 0}
    assert resolved.additional_config["ascend_compilation_config"] == {
        "enable_npugraph_ex": False,
        "enable_static_kernel": False,
        "enable_super_kernel": False,
        "fuse_norm_quant": False,
        "fuse_qknorm_rope": False,
        "fuse_muls_add": False,
    }


def test_higgs_default_profile_enables_mrv2_async_audio_payload() -> None:
    from vllm_omni.transformers_utils.configs import HiggsAudioV3Config

    deploy = load_deploy_config(_DEPLOY_DIR / "higgs_multimodal_qwen3.yaml")
    stage = deploy.stages[0]

    assert stage.async_scheduling is True
    options = HiggsAudioV3Config(**stage.engine_extras.get("hf_overrides", {})).resolve_audio_options()
    assert options.audio_async_prompt_mode is True
    assert options.audio_async_payload is True


@pytest.mark.parametrize("pending", [False, True])
def test_pending_generation_capability_reaches_both_engine_config_paths(pending, tmp_path):
    from vllm_omni.engine.arg_utils import OmniEngineArgs
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.entrypoints.utils import filter_dataclass_kwargs

    pipeline = PipelineConfig(
        model_type="test_pending_generation",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="codec",
                execution_type=StageExecutionType.LLM_GENERATION,
                supports_pending_generation=pending,
                final_output=True,
            ),
        ),
    )
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0)])
    legacy = merge_pipeline_deploy(pipeline, deploy)[0]
    assert legacy.yaml_engine_args.get("supports_pending_generation", False) is pending
    structured = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    args = build_engine_args_dict_from_omni_stage_config(structured.stage_by_id(0), model=str(tmp_path))
    assert OmniEngineArgs(**filter_dataclass_kwargs(OmniEngineArgs, args)).supports_pending_generation is pending


def test_mammothmoda2_diffusion_stage_projects_native_backend_config() -> None:
    config = _from_pipeline_key(
        "mammoth_moda2",
        cli_overrides={"model": "/models/MammothModa2-Preview"},
    )
    stage = config.stage_by_id(1)
    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.model_class_name == "MammothModa2DiTPipeline"
    assert stage.diffusion_config.model == "/models/MammothModa2-Preview"
    assert stage.diffusion_config.step_execution is False
    assert stage.scheduler_config.max_num_seqs == 8
    assert stage.connector_config.omni_kv_config == {"need_recv_cache": False}


@pytest.mark.parametrize("field", sorted(NON_STAGE_OVERRIDE_FIELDS))
def test_flatten_stage_overrides_warns_and_skips_non_stage_fields(field: str, caplog) -> None:
    cli_overrides: dict = {}
    stage_overrides = {"0": {field: {"value": 1}}}

    with caplog.at_level(logging.WARNING, logger="vllm_omni.config.resolver"):
        _flatten_stage_overrides(cli_overrides, stage_overrides)

    assert cli_overrides == {}
    assert "--stage-overrides['0']" in caplog.text
    assert field in caplog.text


def test_flatten_stage_overrides_warns_for_nested_duplex_session_key(caplog) -> None:
    cli_overrides: dict = {}
    stage_overrides = {"0": {"duplex_session.idle_ttl_s": 60}}

    with caplog.at_level(logging.WARNING, logger="vllm_omni.config.resolver"):
        _flatten_stage_overrides(cli_overrides, stage_overrides)

    assert cli_overrides == {}
    assert "duplex_session.idle_ttl_s" in caplog.text


def test_flatten_stage_overrides_preserves_supported_fields() -> None:
    cli_overrides: dict = {}
    stage_overrides = {
        "0": {
            "env": {"TEST_ENV": "1"},
            "extras": {"ltx2_use_conv_vae": True},
            "kv_cache_dtype": "fp8",
            "stage_connector_spec": {"name": "SharedMemoryConnector", "extra": {}},
        }
    }

    _flatten_stage_overrides(cli_overrides, stage_overrides)

    assert cli_overrides == {
        "stage_0_env": {"TEST_ENV": "1"},
        "stage_0_extras": {"ltx2_use_conv_vae": True},
        "stage_0_kv_cache_dtype": "fp8",
        "stage_0_stage_connector_spec": {"name": "SharedMemoryConnector", "extra": {}},
    }


def test_generic_stage_overrides_use_filtered_stage_overrides(caplog) -> None:
    registry_overrides: dict = {}
    generic_overrides: dict = {}
    stage_overrides = {"0": {"edges": [], "env": {"TEST_ENV": "1"}}}

    with caplog.at_level(logging.WARNING, logger="vllm_omni.config.resolver"):
        filtered_stage_overrides = _flatten_stage_overrides(registry_overrides, stage_overrides)
        _apply_generic_stage_overrides(generic_overrides, filtered_stage_overrides)

    assert generic_overrides == {"env": {"TEST_ENV": "1"}}
    assert "edges" in caplog.text


def test_diffusion_stage_cli_overrides_skip_default_sampling_params(caplog) -> None:
    cli_overrides = {"stage_0_default_sampling_params": {"guidance_scale": 7.5}}

    with caplog.at_level(logging.WARNING):
        overrides = omni_config_module._stage_cli_overrides(
            0,
            cli_overrides,
            execution_type=StageExecutionType.DIFFUSION,
        )

    assert overrides == {}
    warnings = [record for record in caplog.records if "default_sampling_params" in record.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].name == "vllm_omni.config.omni_config"


def test_diffusion_stage_cli_overrides_do_not_warn_for_valid_internal_fields(caplog) -> None:
    cli_overrides = {
        "stage_0_parallel_config": {"tensor_parallel_size": 2},
        "stage_0_num_gpus": 2,
    }

    with caplog.at_level(logging.WARNING):
        overrides = omni_config_module._stage_cli_overrides(
            0,
            cli_overrides,
            execution_type=StageExecutionType.DIFFUSION,
        )

    assert overrides["parallel_config"] == {"tensor_parallel_size": 2}
    assert overrides["num_gpus"] == 2
    assert "Ignoring --stage-overrides[0].parallel_config" not in caplog.text
    assert "Ignoring --stage-overrides[0].num_gpus" not in caplog.text


def test_minimax_h3_text_encoder_tp_targets_only_structured_stage_zero() -> None:
    config = _from_pipeline_key(
        "minimax_h3_disaggregated",
        cli_overrides={"text_encoder_tp_size": 4},
    )

    assert config.stage_by_id(0).parallel_config.tensor_parallel_size == 4
    assert config.stage_by_id(0).model_config.use_v2_model_runner is True
    diffusion = config.stage_by_id(1)
    assert diffusion.parallel_config.tensor_parallel_size == 1
    assert diffusion.parallel_config.text_encoder_tp_size == 1
    assert diffusion.model_config.use_v2_model_runner is False


def test_serve_allows_minimax_h3_tp_when_encoder_has_its_own_flag() -> None:
    config = _from_pipeline_key(
        "minimax_h3_disaggregated",
        cli_overrides={
            SERVE_CLI_SCOPE_KEY: True,
            "text_encoder_tp_size": 2,
            "tensor_parallel_size": 4,
        },
    )

    assert [stage.parallel_config.tensor_parallel_size for stage in config.stage_configs] == [2, 4]


def test_serve_allows_encoder_tp_alias_on_owning_stage() -> None:
    config = _from_pipeline_key(
        "minimax_h3_disaggregated",
        cli_overrides={SERVE_CLI_SCOPE_KEY: True, "stage_id": 0, "text_encoder_tp_size": 4},
    )

    assert [stage.parallel_config.tensor_parallel_size for stage in config.stage_configs] == [4, 1]


def test_serve_rejects_encoder_tp_alias_on_other_stage() -> None:
    with pytest.raises(ValueError, match=r"--text-encoder-tp-size is not used by stage 1.*stage 0"):
        _from_pipeline_key(
            "minimax_h3_disaggregated",
            cli_overrides={SERVE_CLI_SCOPE_KEY: True, "stage_id": 1, "text_encoder_tp_size": 4},
        )


def test_serve_routes_llm_only_cache_flag_in_mixed_pipeline() -> None:
    model_type = "minimax_h3_disaggregated"
    defaults = _from_pipeline_key(model_type)
    config = _from_pipeline_key(model_type, cli_overrides={SERVE_CLI_SCOPE_KEY: True, "block_size": 32})

    assert config.stage_by_id(0).cache_config.block_size == 32
    assert config.stage_by_id(1).cache_config.block_size == defaults.stage_by_id(1).cache_config.block_size


def test_serve_rejects_ambiguous_kv_cache_memory_budget() -> None:
    with pytest.raises(ValueError, match=r"--kv-cache-memory-bytes .*\[0, 1\].*--stage-overrides"):
        _from_pipeline_key(
            "qwen3_tts",
            cli_overrides={SERVE_CLI_SCOPE_KEY: True, "kv_cache_memory_bytes": 1048576},
        )


def test_serve_scopes_kv_cache_budget_and_keeps_pipeline_flags() -> None:
    config = _from_pipeline_key(
        "qwen3_tts",
        cli_overrides={
            SERVE_CLI_SCOPE_KEY: True,
            "stage_id": 0,
            "kv_cache_memory_bytes": 1048576,
            "dtype": "float16",
            "revision": "pinned-revision",
            "served_model_name": ["custom-tts"],
        },
    )

    assert [stage.cache_config.kv_cache_memory_bytes for stage in config.stage_configs] == [1048576, None]
    assert [stage.model_config.dtype for stage in config.stage_configs] == ["float16", "float16"]
    assert [stage.model_config.revision for stage in config.stage_configs] == ["pinned-revision"] * 2
    assert [stage.model_config.served_model_name for stage in config.stage_configs] == [["custom-tts"]] * 2


@pytest.mark.parametrize("model_type", ["qwen3_tts", "minimax_h3_disaggregated"])
@pytest.mark.parametrize("stage_id", ["1", "01"])
def test_serve_nested_stage_parallel_config_masks_flat_tp(model_type: str, stage_id: str) -> None:
    config = _from_pipeline_key(
        model_type,
        cli_overrides={
            SERVE_CLI_SCOPE_KEY: True,
            "tensor_parallel_size": 2,
            f"stage_{stage_id}_parallel_config": {"tensor_parallel_size": 1},
        },
    )

    assert [stage.parallel_config.tensor_parallel_size for stage in config.stage_configs] == [2, 1]


def test_serve_nested_null_does_not_mask_flat_llm_tp() -> None:
    with pytest.raises(ValueError, match=r"--tensor-parallel-size .*\[0, 1\].*--stage-overrides"):
        _from_pipeline_key(
            "qwen3_tts",
            cli_overrides={
                SERVE_CLI_SCOPE_KEY: True,
                "tensor_parallel_size": 2,
                "stage_1_parallel_config": {"tensor_parallel_size": None},
            },
        )


def test_serve_keeps_diffusion_only_routing_for_global_max_cpu_loras() -> None:
    config = _from_pipeline_key(
        "bagel",
        cli_overrides={SERVE_CLI_SCOPE_KEY: True, "max_cpu_loras": 4},
    )

    assert config.stage_by_id(0).lora_config is None
    assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 4


def test_direct_pipeline_config_keeps_global_stage_overrides() -> None:
    config = _from_pipeline_key("qwen2_5_omni", cli_overrides={"gpu_memory_utilization": 0.25})

    assert [stage.cache_config.gpu_memory_utilization for stage in config.stage_configs] == [0.25] * 3


def test_serve_counts_diffusion_flag_after_alias_normalization() -> None:
    pipeline = PipelineConfig(
        model_type="two_diffusion_stages",
        stages=(
            StagePipelineConfig(stage_id=0, model_stage="first", execution_type=StageExecutionType.DIFFUSION),
            StagePipelineConfig(
                stage_id=1,
                model_stage="second",
                execution_type=StageExecutionType.DIFFUSION,
                input_sources=(0,),
                final_output=True,
            ),
        ),
    )

    with pytest.raises(ValueError, match=r"--diffusion-attention-backend .*\[0, 1\].*--stage-overrides"):
        VllmOmniConfig.from_pipeline_config(
            pipeline,
            cli_overrides={
                SERVE_CLI_SCOPE_KEY: True,
                "diffusion_attention_backend": "FLASH_ATTN",
                "stage_0_fastvideo_vsa_topk": 0.5,
            },
        )


def test_personaplex_cuda_duplex_stage_settings(monkeypatch) -> None:
    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform.device_name", "cuda")
    omni_config = _from_pipeline_key("personaplex")
    talker, codec = omni_config.stage_configs

    assert [stage.model_config.duplex_max_sessions for stage in omni_config.stage_configs] == [2, 2]
    assert [stage.model_config.session_mode for stage in omni_config.stage_configs] == ["duplex", "duplex"]
    assert talker.scheduler_config.async_scheduling is False
    assert codec.scheduler_config.async_scheduling is True
    assert talker.scheduler_config.max_num_seqs == 8
    assert codec.scheduler_config.max_num_seqs == 10
    assert talker.model_config.hf_overrides["mimi_cuda_graphs"] is True
    assert talker.model_config.hf_overrides["depformer_cuda_graphs"] is True
    assert codec.model_config.hf_overrides["mimi_cuda_graphs"] is True
    assert codec.model_config.hf_overrides["mimi_decode_tf32"] is True


@pytest.mark.parametrize(
    ("session_mode", "placement", "expected"),
    [
        ("duplex", {}, 11),
        ("duplex", {"replica_policy": "legacy"}, 11),
        ("duplex", {"replica_policy": "legacy", "max_sessions_per_replica": 3}, 11),
        ("duplex", {"replica_policy": "least_sessions", "max_sessions_per_replica": 3}, 3),
        ("turn", {}, 1),
    ],
)
def test_duplex_worker_capacity_matches_both_config_build_paths(session_mode, placement, expected) -> None:
    pipeline = PipelineConfig(
        model_type="test-duplex-replica-capacity",
        stages=(
            StagePipelineConfig(stage_id=0, model_stage="ar"),
            StagePipelineConfig(
                stage_id=1,
                model_stage="codec",
                execution_type=StageExecutionType.LLM_GENERATION,
                input_sources=(0,),
                final_output=True,
            ),
        ),
    )
    deploy = DeployConfig(
        session_mode=session_mode,
        duplex_session=DuplexSessionRuntimeConfig(max_sessions=11, **placement),
        stages=[StageDeployConfig(stage_id=stage, num_replicas=2) for stage in (0, 1)],
    )

    # The legacy merge returns StageConfig; engine_args is exposed by its
    # config-only projection, which does not resolve or initialize workers.
    legacy_stages = [stage.to_omegaconf() for stage in merge_pipeline_deploy(pipeline, deploy)]
    structured = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)

    assert [stage.engine_args.get("duplex_max_sessions", 1) for stage in legacy_stages] == [expected, expected]
    assert [stage.engine_args.session_mode for stage in legacy_stages] == [session_mode, session_mode]
    assert [stage.model_config.duplex_max_sessions for stage in structured.stage_configs] == [expected, expected]
    assert [stage.model_config.session_mode for stage in structured.stage_configs] == [session_mode, session_mode]
    # Placement does not reinterpret the global frontend admission limit.
    assert deploy.duplex_session.max_sessions == 11


def test_non_duplex_deploy_keeps_model_session_capacity_at_one(tmp_path: Path) -> None:
    deploy_path = tmp_path / "personaplex-turn.yaml"
    deploy_path.write_text("session_mode: turn\n", encoding="utf-8")

    omni_config = _from_pipeline_key("personaplex", deploy_config_path=str(deploy_path))

    assert [stage.model_config.duplex_max_sessions for stage in omni_config.stage_configs] == [1, 1]
    assert [stage.model_config.session_mode for stage in omni_config.stage_configs] == ["turn", "turn"]


def test_nested_stage_override_deep_merges_structured_model_config() -> None:
    config = _from_pipeline_key(
        "cosmos3_policy",
        deploy_config_path=get_deploy_config_path("cosmos3_policy_droid.yaml"),
        cli_overrides={"stage_0_model_config": {"guardrails": False}},
    )

    model_config = config.stage_by_id(0).diffusion_config.model_config
    assert model_config["guardrails"] is False
    assert model_config["policy_server_config"]["action_space"] == "joint_position"


def test_global_model_config_override_deep_merges_structured_model_config() -> None:
    pipeline = _resolve_pipeline_or_skip("cosmos3_omni_deploy")
    # cosmos3_omni.yaml already ships ``guardrails: false``; flip it back to True
    # (plus a nested key) so the CLI override is observable.
    deploy = load_deploy_config(_DEPLOY_DIR / "cosmos3_omni.yaml")
    deploy.stages[0].engine_extras["model_config"] = {
        "guardrails": True,
        "inference_overrides": {"history_mode": "full"},
    }

    baseline = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    assert baseline.stage_by_id(0).diffusion_config.model_config["guardrails"] is True

    # --no-guardrails emits a global (not stage-scoped) model_config override.
    config = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=deploy,
        cli_overrides={"model_config": {"guardrails": False}},
    )

    model_config = config.stage_by_id(0).diffusion_config.model_config
    assert model_config["guardrails"] is False
    assert model_config["inference_overrides"]["history_mode"] == "full"


def test_global_model_config_override_skips_llm_stages() -> None:
    overrides = {"model_config": {"guardrails": False}}

    assert "model_config" not in omni_config_module._stage_cli_overrides(
        0, overrides, execution_type=StageExecutionType.LLM_AR
    )
    assert omni_config_module._stage_cli_overrides(0, overrides, execution_type=StageExecutionType.DIFFUSION)[
        "model_config"
    ] == {"guardrails": False}


def _build_single_diffusion_config(
    *,
    cli_overrides: dict | None = None,
    engine_extras: dict | None = None,
) -> VllmOmniConfig:
    pipeline = PipelineConfig(
        model_type="diffusion-owner-test",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="diffusion",
                execution_type=StageExecutionType.DIFFUSION,
                final_output=True,
            ),
        ),
    )
    deploy_stages = [StageDeployConfig(stage_id=0, engine_extras=engine_extras)] if engine_extras is not None else []
    return VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=DeployConfig(async_chunk=False, stages=deploy_stages),
        cli_overrides=cli_overrides,
    )


@pytest.mark.parametrize("model_type", sorted(OMNI_PIPELINES))
def test_vllm_omni_config_from_pipeline_config_matches_merge_pipeline_deploy(model_type: str):
    pipeline = _resolve_pipeline_or_skip(model_type)
    legacy_deploy = _load_default_deploy(pipeline)

    legacy_stages = merge_pipeline_deploy(pipeline, legacy_deploy)
    omni_config = VllmOmniConfig.from_pipeline_config(pipeline)

    assert omni_config.pipeline_config is pipeline
    assert len(omni_config.stage_configs) == len(legacy_stages)

    for legacy_stage, omni_stage in zip(legacy_stages, omni_config.stage_configs, strict=True):
        assert omni_config.stage_by_id(legacy_stage.stage_id) is omni_stage

        assert omni_stage.stage_pipeline_config is pipeline.get_stage(legacy_stage.stage_id)
        assert omni_stage.model_config.default_sampling_params == legacy_stage.yaml_extras.get(
            "default_sampling_params"
        )
        assert omni_stage.connector_config.output_connectors == legacy_stage.yaml_extras.get("output_connectors")
        assert omni_stage.connector_config.input_connectors == legacy_stage.yaml_extras.get("input_connectors")
        assert omni_stage.runtime_config.devices == legacy_stage.yaml_runtime.get("devices")
        assert omni_stage.runtime_config.num_replicas == legacy_stage.yaml_runtime.get("num_replicas", 1)

        engine_args = legacy_stage.yaml_engine_args
        assert omni_stage.model_config.duplex_max_sessions == engine_args.get("duplex_max_sessions", 1)
        assert omni_stage.model_config.session_mode == engine_args.get("session_mode", "turn")
        assert omni_stage.model_config.enforce_eager == engine_args.get("enforce_eager", False)
        assert omni_stage.load_config.load_format == engine_args.get("load_format", "auto")
        assert omni_stage.load_config.tokenizer_mode == engine_args.get("tokenizer_mode", "auto")
        assert omni_stage.cache_config.gpu_memory_utilization == engine_args.get("gpu_memory_utilization")
        assert omni_stage.cache_config.enable_prefix_caching == engine_args.get("enable_prefix_caching")
        expected_disable_hybrid = engine_args.get("disable_hybrid_kv_cache_manager")
        if omni_stage.stage_pipeline_config.execution_type == StageExecutionType.LLM_GENERATION:
            expected_disable_hybrid = True if expected_disable_hybrid is None else expected_disable_hybrid
        assert omni_stage.cache_config.disable_hybrid_kv_cache_manager == expected_disable_hybrid
        assert omni_stage.scheduler_config.max_num_seqs == engine_args.get("max_num_seqs")
        assert omni_stage.scheduler_config.max_num_batched_tokens == engine_args.get("max_num_batched_tokens")
        assert omni_stage.scheduler_config.enable_chunked_prefill == engine_args.get("enable_chunked_prefill")
        assert omni_stage.scheduler_config.async_scheduling == engine_args.get("async_scheduling")
        legacy_parallel_config = engine_args.get("parallel_config") or {}
        assert omni_stage.parallel_config.tensor_parallel_size == legacy_parallel_config.get(
            "tensor_parallel_size",
            engine_args.get("tensor_parallel_size", 1),
        )

        if omni_stage.stage_pipeline_config.execution_type == StageExecutionType.DIFFUSION:
            assert isinstance(omni_stage, VllmOmniDiffusionStageConfig)
            assert omni_stage.diffusion_config is not None
            assert omni_stage.diffusion_config.stage_id == legacy_stage.stage_id
            assert omni_stage.diffusion_config.model_arch == engine_args.get("model_arch")
            assert omni_stage.diffusion_config.stage_input_payload_keys == engine_args.get(
                "stage_input_payload_keys", ()
            )
            assert omni_stage.diffusion_config.stage_output_payload_keys == engine_args.get(
                "stage_output_payload_keys", ()
            )
        elif omni_stage.stage_pipeline_config.execution_type == StageExecutionType.LLM_AR:
            assert isinstance(omni_stage, VllmOmniARStageConfig)
            assert not hasattr(omni_stage, "diffusion_config")
        else:
            assert isinstance(omni_stage, VllmOmniGenerationStageConfig)
            assert not hasattr(omni_stage, "diffusion_config")


def test_stage_by_id_raises_for_unknown_stage():
    omni_config = _from_pipeline_key("qwen3_tts")

    with pytest.raises(KeyError, match="no stage 99"):
        omni_config.stage_by_id(99)


def test_resolve_execution_mode_rejects_unknown_execution_type():
    with pytest.raises(ValueError, match="Unsupported stage execution type"):
        omni_config_module._resolve_execution_mode("unknown_execution_type")


def test_from_pipeline_config_preserves_current_pipeline_config_object():
    pipeline = _resolve_pipeline_or_skip("minicpmo_4_5")
    omni_config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=DeployConfig())

    assert omni_config.pipeline_config is pipeline
    assert not hasattr(omni_config, "pipeline")
    assert "hf_config_predicate" in {f.name for f in fields(PipelineConfig)}
    assert omni_config.pipeline_config.hf_config_predicate is pipeline.hf_config_predicate


@pytest.mark.parametrize(
    "filename",
    [
        "minicpmo_4_5.yaml",
        "minicpmo_4_5_turn.yaml",
    ],
)
@pytest.mark.parametrize("cli_prefix", [None, "", "stage_0_"], ids=["defaults", "global-cli", "stage-cli"])
def test_minicpmo_cuda_profiles_resolve_compilation_defaults_and_allow_cli_overrides(
    filename, cli_prefix, monkeypatch, tmp_path
):
    from vllm.config import CUDAGraphMode
    from vllm.platforms import current_platform as host_platform

    from vllm_omni import platforms
    from vllm_omni.engine.arg_utils import OmniEngineArgs
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.entrypoints.utils import filter_dataclass_kwargs

    host_is_npu = host_platform.device_type == "npu"

    # Select CUDA before resolving a fresh deploy; the production merge applies its overlay once.
    monkeypatch.setattr(platforms.current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(platforms.current_omni_platform, "device_type", "cuda")
    cli = None
    if cli_prefix is not None:
        cli = {
            cli_prefix + "kernel_config": {
                "ir_op_priority": {"rms_norm": ["vllm_c", "native"], "fused_add_rms_norm": ["vllm_c", "native"]}
            },
            cli_prefix + "compilation_config": {
                "cudagraph_mode": "NONE",
                "custom_ops": ["none", "+rotary_embedding"],
                "pass_config": {"enable_qk_norm_rope_fusion": True},
            },
        }
    config = _from_pipeline_key("minicpmo_4_5", deploy_config_path=str(_DEPLOY_DIR / filename), cli_overrides=cli)
    # EngineArgs resolves model paths during construction. Keep this config-only
    # test local instead of attempting to download a fictitious Hub repository.
    args = build_engine_args_dict_from_omni_stage_config(config.stage_by_id(0), model=str(tmp_path))
    resolved = OmniEngineArgs(**filter_dataclass_kwargs(OmniEngineArgs, args))

    assert resolved.supports_local_pd_rotation is True
    assert resolved.scheduler_window_policy == (
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv.MiniCPMO45SchedulerWindowPolicy"
    )
    assert all(config.stage_by_id(i).model_config.scheduler_window_policy is None for i in (1, 2))

    if cli_prefix is not None:
        assert resolved.kernel_config.ir_op_priority.rms_norm == ["vllm_c", "native"]
        assert resolved.kernel_config.ir_op_priority.fused_add_rms_norm == ["vllm_c", "native"]
        assert resolved.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        assert resolved.compilation_config.custom_ops == ["none", "+rotary_embedding"]
        # All other CLI checks above must pass before marking this host limit.
        if host_is_npu and resolved.compilation_config.pass_config.enable_qk_norm_rope_fusion is not True:
            pytest.xfail(
                "Ascend host normalizes the CUDA-only QK norm/RoPE fusion flag despite the mocked Omni platform"
            )
        assert args["compilation_config"].pass_config.enable_qk_norm_rope_fusion is True
        assert resolved.compilation_config.pass_config.enable_qk_norm_rope_fusion is True
    else:
        defaults = OmniEngineArgs(model=str(tmp_path))
        assert asdict(resolved.kernel_config) == asdict(defaults.kernel_config)
        expected = asdict(defaults.compilation_config)
        if filename == "minicpmo_4_5.yaml":
            expected["cudagraph_mode"] = CUDAGraphMode.FULL
        assert asdict(resolved.compilation_config) == expected


def test_from_pipeline_config_normalizes_stage_engine_extras_without_expanding_stage_deploy_config():
    assert not hasattr(StageDeployConfig, "model_config")
    assert not hasattr(StageDeployConfig, "parallel_config")

    stage = _from_pipeline_key("dreamzero", deploy_config_path="dreamzero_tp1_cfg2").stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.parallel_config.tensor_parallel_size == 1
    assert stage.parallel_config.cfg_parallel_size == 2
    assert stage.diffusion_config.model_config["default_robot_embodiment"] == "roboarena"


@pytest.mark.parametrize("disabled", [True, False])
def test_frontend_log_stats_flag_is_not_an_unowned_stage_argument(disabled):
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    config = _from_pipeline_key("voxcpm2", cli_overrides={"disable_log_stats": disabled})
    assert config.stage_configs
    engine_args = build_engine_args_dict_from_omni_stage_config(config.stage_by_id(0), model="test-model")
    assert "disable_log_stats" not in engine_args


def test_from_pipeline_config_applies_cli_overrides_without_stage_config_runtime_bridge():
    omni_config = _from_pipeline_key(
        "qwen3_tts",
        cli_overrides={
            "stage_0_max_num_seqs": 7,
            "stage_1_tensor_parallel_size": 2,
        },
    )

    stage0 = omni_config.stage_by_id(0)
    stage1 = omni_config.stage_by_id(1)

    assert stage0.scheduler_config.max_num_seqs == 7
    assert stage1.parallel_config.tensor_parallel_size == 2
    assert stage1.runtime_config.num_gpus == stage1.parallel_config.world_size


def test_diffusion_cli_parallel_overrides_beat_nested_deploy_parallel_config():
    """Flat CLI parallel flags override the deploy YAML's nested parallel_config.

    Regression for the NPU nightly failure (#7778): hunyuan_image3_dit.yaml's
    platform section sets nested parallel_config.tensor_parallel_size=4 while
    the perf tests pass --tensor-parallel-size 2. The flat CLI value must win,
    mirroring StageConfig.to_omegaconf, or the stage demands more devices than
    the machine has (tp=4 x usp=2 = 8 on a 4-card box).
    """
    omni_config = VllmOmniConfig.from_pipeline_config(
        _resolve_pipeline_or_skip("hunyuan_image3_dit"),
        user_deploy_config=DeployConfig(
            stages=[StageDeployConfig(stage_id=0, engine_extras={"parallel_config": {"tensor_parallel_size": 4}})]
        ),
        cli_overrides={"tensor_parallel_size": 2, "ulysses_degree": 2},
    )

    stage = omni_config.stage_by_id(0)

    assert stage.parallel_config.tensor_parallel_size == 2
    assert stage.parallel_config.ulysses_degree == 2
    assert stage.parallel_config.world_size == 4


@pytest.mark.parametrize(
    "cli_overrides",
    [
        {"cpu_offload_gb": 4},
        {"stage_0_cpu_offload_gb": 4},
    ],
    ids=["global", "stage-scoped"],
)
def test_from_pipeline_config_rejects_explicit_unowned_engine_cli_fields(cli_overrides):
    with pytest.raises(ValueError, match=r"no structured config owner: cpu_offload_gb"):
        _from_pipeline_key("qwen3_tts", cli_overrides=cli_overrides)


def test_from_pipeline_config_accepts_frontend_consumed_reasoning_parser():
    """The API worker consumes --reasoning-parser, so stages must not claim it."""
    omni_config = _from_pipeline_key(
        "qwen3_omni_moe_thinker_only",
        cli_overrides={"reasoning_parser": "qwen3"},
    )

    assert omni_config.stage_by_id(0) is not None


@pytest.mark.parametrize(
    ("engine_extras", "unowned_field"),
    [
        ({"cpu_offload_gb": 4}, "cpu_offload_gb"),
        ({"parallel_config": {"cfg_parallel_size": 2}}, "parallel_config.cfg_parallel_size"),
    ],
    ids=["top-level", "nested-parallel-config"],
)
def test_from_pipeline_config_rejects_unowned_deploy_engine_extras(engine_extras, unowned_field):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0, engine_extras=engine_extras)])

    with pytest.raises(ValueError, match=rf"no structured config owner: {unowned_field}"):
        VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)


_MODEL_CLI_FLAGS = {
    "served_model_name": "omni",
    "allowed_local_media_path": "/data",
    "allowed_media_domains": ["example.com"],
    "max_logprobs": 7,
    "logprobs_mode": "processed_logprobs",
    "mm_processor_kwargs": {"max_slice_nums": 1},
    "mm_processor_cache_type": "shm",
    "hf_token": "hf_test",
    "hf_config_path": "/models/config",
    "generation_config": "vllm",
    "override_generation_config": {"temperature": 0.5},
    "enable_prompt_embeds": True,
}


@pytest.mark.parametrize("model_type", ["minicpmo_4_5", "qwen3_tts"])
@pytest.mark.parametrize(("field", "value"), list(_MODEL_CLI_FLAGS.items()), ids=list(_MODEL_CLI_FLAGS))
def test_from_pipeline_config_owns_model_cli_fields(model_type, field, value):
    config = VllmOmniConfig.from_pipeline_config(
        _resolve_pipeline_or_skip(model_type),
        user_deploy_config=DeployConfig(),
        cli_overrides={field: value},
    )

    for stage in config.stage_configs:
        assert getattr(stage.model_config, field) == value


def test_model_cli_fields_reach_typed_engine_args(monkeypatch):
    from vllm_omni.engine import stage_init_utils
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    # Worker discovery requires hardware support; this test covers config transport.
    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    config = VllmOmniConfig.from_pipeline_config(
        _resolve_pipeline_or_skip("minicpmo_4_5"),
        user_deploy_config=DeployConfig(),
        cli_overrides=dict(_MODEL_CLI_FLAGS),
    )

    engine_args = build_engine_args_dict_from_omni_stage_config(config.stage_by_id(0), model="test-model")

    assert {field: engine_args.get(field) for field in _MODEL_CLI_FLAGS} == _MODEL_CLI_FLAGS


_LORA_ENGINE_ARGS = {"enable_lora": True, "max_lora_rank": 64, "max_loras": 2, "lora_target_modules": ["o_proj"]}


@pytest.mark.parametrize("model_type", ["qwen3_tts", "bagel"])
@pytest.mark.parametrize("source", ["stage-cli", "deploy-engine-extras", "deploy-yaml"])
def test_stage_scoped_llm_lora_fields_build_typed_lora_config(model_type, source, tmp_path: Path):
    pipeline = _resolve_pipeline_or_skip(model_type)
    if source == "stage-cli":
        config = VllmOmniConfig.from_pipeline_config(
            pipeline, cli_overrides={f"stage_0_{name}": value for name, value in _LORA_ENGINE_ARGS.items()}
        )
    elif source == "deploy-engine-extras":
        deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0, engine_extras=dict(_LORA_ENGINE_ARGS))])
        config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    else:
        deploy_path = tmp_path / f"{model_type}_lora.yaml"
        deploy_path.write_text(
            f"""\
pipeline: {model_type}
stages:
  - stage_id: 0
    enable_lora: true
    max_lora_rank: 64
    max_loras: 2
    lora_target_modules: [o_proj]
"""
        )
        assert load_deploy_config(deploy_path).stages[0].engine_extras["enable_lora"] is True
        config = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(deploy_path))

    lora_config = config.stage_by_id(0).lora_config
    assert isinstance(lora_config, OmniStageLoRAConfig)
    assert lora_config.max_lora_rank == 64
    assert lora_config.max_loras == 2
    assert lora_config.target_modules == ["o_proj"]
    assert lora_config._omni_explicit_fields == {"max_lora_rank", "max_loras", "target_modules"}
    # vLLM resolves max_cpu_loras from max_loras in the engine process.
    assert lora_config.max_cpu_loras is None
    assert all(stage.lora_config is None for stage in config.stage_configs if stage.stage_id != 0)
    if model_type == "bagel":
        assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 1


@pytest.mark.parametrize(
    "stage_value,cli_value,expected",
    [
        (None, None, False),
        (False, None, False),
        (True, None, True),
        (None, True, True),
        (True, False, False),
        (False, True, True),
    ],
)
def test_diffusion_moe_lora_opt_in_precedence_and_transport(tmp_path, stage_value, cli_value, expected):
    import yaml

    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    stage_deploy = {"stage_id": 0}
    if stage_value is not None:
        stage_deploy["enable_moe_lora"] = stage_value
    deploy_path = tmp_path / "moe_lora.yaml"
    deploy_path.write_text(yaml.safe_dump({"pipeline": "hunyuan_image3_dit", "stages": [stage_deploy]}))
    cli = {} if cli_value is None else {"enable_moe_lora": cli_value}
    stage = _from_pipeline_key(
        "hunyuan_image3_dit",
        deploy_config_path=str(deploy_path),
        cli_overrides=cli,
    ).stage_by_id(0)

    assert stage.diffusion_config.enable_moe_lora is expected
    assert _project_omni_stage_engine_args(stage)["enable_moe_lora"] is expected
    serialized = _serialize_stage_config(stage)
    restored = omni_config_module._DiffusionConfigProjection.from_kwargs(**serialized["diffusion_config"])
    assert restored.enable_moe_lora is expected


def test_global_llm_lora_fields_apply_to_single_stage_pipeline():
    pipeline = PipelineConfig(
        model_type="single_stage",
        stages=(StagePipelineConfig(stage_id=0, model_stage="stage", final_output=True),),
    )

    config = VllmOmniConfig.from_pipeline_config(
        pipeline,
        cli_overrides={"enable_lora": True, "max_lora_rank": 64, "max_loras": 2, "max_cpu_loras": 4},
    )

    lora_config = config.stage_by_id(0).lora_config
    assert isinstance(lora_config, OmniStageLoRAConfig)
    assert (lora_config.max_lora_rank, lora_config.max_loras, lora_config.max_cpu_loras) == (64, 2, 4)
    assert lora_config._omni_explicit_fields == {"max_lora_rank", "max_loras", "max_cpu_loras"}


@pytest.mark.parametrize("global_first", [True, False], ids=["global-first", "stage-first"])
def test_stage_scoped_lora_values_override_globals_on_single_stage_pipeline(global_first):
    pipeline = PipelineConfig(
        model_type="single_stage",
        stages=(StagePipelineConfig(stage_id=0, model_stage="stage", final_output=True),),
    )
    global_overrides = {"enable_lora": True, "max_lora_rank": 16, "max_cpu_loras": 1}
    stage_overrides = {"stage_0_max_lora_rank": 64, "stage_0_max_loras": 2, "stage_0_max_cpu_loras": 4}
    if global_first:
        cli_overrides = {**global_overrides, **stage_overrides}
    else:
        cli_overrides = {**stage_overrides, **global_overrides}

    config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides=cli_overrides)

    lora_config = config.stage_by_id(0).lora_config
    assert isinstance(lora_config, OmniStageLoRAConfig)
    assert (lora_config.max_lora_rank, lora_config.max_loras, lora_config.max_cpu_loras) == (64, 2, 4)


@pytest.mark.parametrize("global_first", [True, False], ids=["global-first", "stage-first"])
def test_stage_scoped_disable_lora_overrides_global_enable_on_single_stage_pipeline(global_first):
    pipeline = PipelineConfig(
        model_type="single_stage",
        stages=(StagePipelineConfig(stage_id=0, model_stage="stage", final_output=True),),
    )
    global_overrides = {"enable_lora": True, "max_lora_rank": 64}
    stage_overrides = {"stage_0_enable_lora": False}
    if global_first:
        cli_overrides = {**global_overrides, **stage_overrides}
    else:
        cli_overrides = {**stage_overrides, **global_overrides}

    config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides=cli_overrides)

    assert config.stage_by_id(0).lora_config is None


@pytest.mark.parametrize(
    ("model_type", "cli_overrides"),
    [
        ("qwen3_tts", {"enable_lora": True}),
        ("qwen3_tts", {"max_lora_rank": 64}),
        ("qwen3_tts", {"max_cpu_loras": 4}),
        ("bagel", {"enable_lora": True}),
        ("bagel", {"max_lora_rank": 64}),
    ],
)
def test_global_llm_lora_fields_rejected_on_multi_stage_pipelines(model_type, cli_overrides):
    with pytest.raises(ValueError, match=r"set vLLM LoRA argument\(s\).*--stage-overrides"):
        _from_pipeline_key(model_type, cli_overrides=cli_overrides)


def test_global_max_cpu_loras_keeps_diffusion_meaning_on_mixed_pipeline():
    config = _from_pipeline_key("bagel", cli_overrides={"max_cpu_loras": 4})
    assert config.stage_by_id(0).lora_config is None
    assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 4

    # The AR stage sizes its vLLM LoRA cache only from stage-scoped keys.
    config = _from_pipeline_key(
        "bagel", cli_overrides={"max_cpu_loras": 1, "stage_0_enable_lora": True, "stage_0_max_loras": 2}
    )
    assert config.stage_by_id(0).lora_config.max_cpu_loras is None
    assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 1

    config = _from_pipeline_key(
        "bagel", cli_overrides={"max_cpu_loras": 1, "stage_0_enable_lora": True, "stage_0_max_cpu_loras": 4}
    )
    assert config.stage_by_id(0).lora_config.max_cpu_loras == 4
    assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 1

    config = _from_pipeline_key("bagel", cli_overrides={"stage_1_max_cpu_loras": 5})
    assert config.stage_by_id(0).lora_config is None
    assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 5


@pytest.mark.parametrize("global_first", [True, False], ids=["global-first", "stage-first"])
def test_llm_lora_cache_is_stage_scoped_regardless_of_cli_key_order(global_first):
    stage_overrides = {"stage_0_enable_lora": True, "stage_0_max_loras": 2, "stage_0_max_cpu_loras": 4}
    if global_first:
        cli_overrides = {"max_cpu_loras": 1, **stage_overrides}
    else:
        cli_overrides = {**stage_overrides, "max_cpu_loras": 1}

    config = _from_pipeline_key("bagel", cli_overrides=cli_overrides)

    assert config.stage_by_id(0).lora_config.max_loras == 2
    assert config.stage_by_id(0).lora_config.max_cpu_loras == 4
    assert config.stage_by_id(1).diffusion_config.max_cpu_loras == 1


def test_llm_lora_options_without_enable_lora_are_ignored():
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")

    for cli_overrides in ({"stage_0_max_lora_rank": 64}, {"stage_0_enable_lora": False, "stage_0_max_lora_rank": 64}):
        config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides=cli_overrides)
        assert config.stage_by_id(0).lora_config is None

    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0, engine_extras=dict(_LORA_ENGINE_ARGS))])
    config = VllmOmniConfig.from_pipeline_config(
        pipeline, user_deploy_config=deploy, cli_overrides={"stage_0_enable_lora": False}
    )
    assert config.stage_by_id(0).lora_config is None


def test_vllm_lora_fields_rejected_on_diffusion_stage():
    with pytest.raises(ValueError, match="enable_lora"):
        _from_pipeline_key("bagel", cli_overrides={"stage_1_enable_lora": True})


def test_omni_stage_lora_config_validates_without_resolving_deferred_fields(monkeypatch):
    with pytest.raises(ValueError):
        OmniStageLoRAConfig(max_lora_rank=48)
    with pytest.raises(ValueError, match="must be >= max_loras"):
        OmniStageLoRAConfig(max_loras=4, max_cpu_loras=2)
    assert OmniStageLoRAConfig(max_cpu_loras=0).max_cpu_loras == 0

    lora_config = OmniStageLoRAConfig()
    assert lora_config.max_cpu_loras is None
    assert lora_config._omni_explicit_fields == frozenset()

    # Platform and env checks belong to the engine process.
    monkeypatch.setenv("VLLM_LORA_ENABLE_DUAL_STREAM", "1")
    assert OmniStageLoRAConfig(fully_sharded_loras=True).fully_sharded_loras is True


@pytest.mark.parametrize("stage_id", [0, 2], ids=["ar", "generation"])
def test_llm_additional_config_roundtrip_and_isolation(stage_id, monkeypatch):
    from vllm_omni.engine import stage_init_utils
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    # Worker discovery requires hardware support; this test covers config transport.
    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    additional_config = {"backend_options": {"enabled": True}}
    pipeline = _resolve_pipeline_or_skip("minicpmo_4_5")
    deploy = DeployConfig(
        stages=[StageDeployConfig(stage_id=i, engine_extras={"additional_config": additional_config}) for i in (0, 2)]
    )
    config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    stage = config.stage_by_id(stage_id)
    assert stage.runtime_config.additional_config == additional_config
    engine_args = build_engine_args_dict_from_omni_stage_config(stage, model="test-model")
    assert engine_args["additional_config"] == additional_config

    engine_args["additional_config"]["backend_options"]["enabled"] = False
    assert stage.runtime_config.additional_config["backend_options"]["enabled"] is True
    stage.runtime_config.additional_config["backend_options"]["enabled"] = False
    assert config.stage_by_id(2 if stage_id == 0 else 0).runtime_config.additional_config == additional_config
    assert additional_config["backend_options"]["enabled"] is True


def test_minicpmo_two_card_npu_routing_reaches_engine_args(monkeypatch):
    from vllm_omni.engine import stage_init_utils
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    stage = _from_pipeline_key("minicpmo_4_5", deploy_config_path="minicpmo_4_5_2device").stage_by_id(2)
    engine_args = build_engine_args_dict_from_omni_stage_config(stage, model="test-model")
    assert engine_args["additional_config"] == stage.runtime_config.additional_config
    assert engine_args["additional_config"]["replica_routing_policy"] == "adaptive_secondary"


def test_minicpmo_two_card_npu_cli_legacy_null_disables_routing(tmp_path, monkeypatch):
    from vllm_omni.config.resolver import resolve_omni_config
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    (tmp_path / "config.json").write_text('{"model_type":"minicpmo_4_5"}', encoding="utf-8")
    resolution = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=False,
        deploy_config_path=str(_DEPLOY_DIR / "minicpmo_4_5_2device.yaml"),
        cli_overrides=None,
        stage_overrides={"2": {"additional_config": {"minicpmo_vocoder_replica_route": None}}},
        strategy_config_path=None,
    )
    options = resolution.stage_by_id(2).runtime_config.additional_config
    assert options["replica_routing_policy"] is None
    assert "minicpmo_vocoder_replica_route" not in options
    assert options["generation_max_regular_batch"] == 16


def test_diffusion_additional_config_keeps_diffusion_owner():
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    additional_config = {"torchair_graph_config": {"enabled": True}}
    stage = _from_pipeline_key("dreamzero", cli_overrides={"additional_config": additional_config}).stage_by_id(0)
    assert stage.runtime_config.additional_config is None
    assert stage.diffusion_config.additional_config == additional_config
    engine_args = build_engine_args_dict_from_omni_stage_config(stage, model="test-model")
    assert engine_args["additional_config"] == additional_config


@pytest.mark.parametrize(
    ("engine_extras", "cli_overrides"),
    [
        ({"requires_full_payload_input": False}, {}),
        ({}, {"stage_1_requires_full_payload_input": False}),
    ],
    ids=["deploy", "stage-cli"],
)
def test_from_pipeline_config_rejects_full_payload_input_capability_overrides(
    engine_extras,
    cli_overrides,
):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=1,
                engine_extras=engine_extras,
            )
        ]
    )

    with pytest.raises(ValueError, match=r"no structured config owner: requires_full_payload_input"):
        VllmOmniConfig.from_pipeline_config(
            pipeline,
            user_deploy_config=deploy,
            cli_overrides=cli_overrides,
        )


@pytest.mark.parametrize(
    ("cli_overrides", "stage_id"),
    [
        ({"kv_cache_dtype": "fp8"}, 0),
        ({"stage_0_kv_cache_dtype": "fp8"}, 0),
        ({"stage_1_kv_cache_dtype": "fp8"}, 1),
    ],
    ids=["global", "ar-stage", "generation-stage"],
)
def test_from_pipeline_config_accepts_upstream_cache_dtype_for_llm_stages(cli_overrides, stage_id):
    stage = _from_pipeline_key("qwen3_tts", cli_overrides=cli_overrides).stage_by_id(stage_id)

    assert stage.cache_config.cache_dtype == "fp8"
    assert "cache_dtype" in stage.cache_config._omni_explicit_fields


@pytest.mark.parametrize("field_name", ["data_parallel_master_ip", "data_parallel_address"])
def test_from_pipeline_config_normalizes_nested_parallel_config_aliases(field_name):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={"parallel_config": {field_name: "10.0.0.1"}},
            )
        ]
    )

    stage = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy).stage_by_id(0)

    assert stage.parallel_config.data_parallel_master_ip == "10.0.0.1"
    assert "data_parallel_master_ip" in stage.parallel_config._omni_explicit_fields


def test_from_pipeline_config_keeps_global_kv_cache_dtype_outside_diffusion_stage():
    stage = _from_pipeline_key(
        "dreamzero",
        deploy_config_path="dreamzero_tp1_cfg2",
        cli_overrides={"kv_cache_dtype": "fp8"},
    ).stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.diffusion_kv_cache_dtype is None


def test_stage_cli_field_selection_defers_ownership_validation_until_sources_are_merged():
    assert omni_config_module._stage_cli_overrides(
        0,
        {"cpu_offload_gb": 4},
    ) == {"cpu_offload_gb": 4}


@pytest.mark.parametrize(
    ("cli_overrides", "expected_dtype"),
    [
        ({}, torch.float32),
        ({"dtype": None}, torch.float32),
        ({"dtype": "float16"}, torch.float16),
        ({"dtype": "auto"}, torch.bfloat16),
        ({"stage_0_dtype": "bfloat16"}, torch.bfloat16),
    ],
)
def test_diffusion_deploy_dtype_survives_unset_cli_overrides(cli_overrides, expected_dtype):
    stage = _build_single_diffusion_config(
        engine_extras={"dtype": "float32", "cache_backend": "tea_cache"},
        cli_overrides=cli_overrides,
    ).stage_by_id(0)

    assert stage.diffusion_config.dtype == expected_dtype
    assert stage.diffusion_config.cache_backend == "tea_cache"


@pytest.mark.parametrize(
    "coordination_kwargs",
    [
        {"omni_master_address": "127.0.0.1", "omni_master_port": 30000},
        {"omni_dp_size_local": 2, "omni_heartbeat_timeout": 60.0, "omni_lb_policy": "random"},
    ],
)
def test_diffusion_ingress_routes_coordination_fields_away(coordination_kwargs):
    normalize = omni_config_module.normalize_and_validate_diffusion_engine_ingress_kwargs
    assert normalize({**coordination_kwargs, "enable_sleep_mode": True}, stage_id=0) == {"enable_sleep_mode": True}
    with pytest.raises(ValueError, match="omni_master_unknown_field"):
        normalize({**coordination_kwargs, "omni_master_unknown_field": "unknown"}, stage_id=0)


def test_diffusion_ingress_defers_defaults(monkeypatch):
    monkeypatch.setenv("DIFFUSION_CACHE_BACKEND", "tea_cache")

    assert omni_config_module.normalize_and_validate_diffusion_engine_ingress_kwargs({}, stage_id=0) == {}
    assert omni_config_module.normalize_and_validate_diffusion_engine_ingress_kwargs(
        {"dtype": None, "cache_backend": None}, stage_id=0
    ) == {"dtype": None, "cache_backend": None}


def test_diffusion_ingress_validator_reads_both_public_getters(monkeypatch):
    normalize = omni_config_module.normalize_and_validate_diffusion_engine_ingress_kwargs
    real_allowed = omni_config_module.diffusion_ingress_allowed_fields()
    real_stage_consumed = omni_config_module.diffusion_ingress_stage_consumed_fields()
    assert real_stage_consumed <= real_allowed

    kwargs = {"enable_sleep_mode": True, "omni_master_port": 30000}
    assert normalize(kwargs, stage_id=0) == {"enable_sleep_mode": True}

    # Validation follows the public allowlist: drop a field from it and the
    # same input is rejected.
    monkeypatch.setattr(
        omni_config_module, "diffusion_ingress_allowed_fields", lambda: real_allowed - {"enable_sleep_mode"}
    )
    with pytest.raises(ValueError, match="enable_sleep_mode"):
        normalize(kwargs, stage_id=0)

    # The return filter follows the public stage-consumed set: a field that is
    # still allowed but no longer stage-consumed is accepted and not returned.
    monkeypatch.setattr(omni_config_module, "diffusion_ingress_allowed_fields", lambda: real_allowed)
    monkeypatch.setattr(
        omni_config_module,
        "diffusion_ingress_stage_consumed_fields",
        lambda: real_stage_consumed - {"enable_sleep_mode"},
    )
    assert normalize(kwargs, stage_id=0) == {}


@pytest.mark.parametrize(
    ("model_type", "diffusion_stage_ids"),
    [
        ("bagel", {1}),
        ("bagel_think", {1}),
        ("bagel_single_stage", {0}),
    ],
)
def test_step_execution_cli_is_scoped_to_diffusion_stages(model_type, diffusion_stage_ids):
    omni_config = _from_pipeline_key(model_type, cli_overrides={"step_execution": True})

    for stage in omni_config.stage_configs:
        if stage.stage_id in diffusion_stage_ids:
            assert isinstance(stage, VllmOmniDiffusionStageConfig)
            assert stage.diffusion_config.step_execution is True
        else:
            assert not hasattr(stage, "diffusion_config")


def test_stage_scoped_step_execution_ignores_bagel_ar_stage():
    omni_config = _from_pipeline_key(
        "bagel",
        cli_overrides={
            "stage_0_step_execution": True,
            "stage_1_step_execution": True,
        },
    )

    assert omni_config.stage_by_id(1).diffusion_config.step_execution is True


def test_runtime_num_gpus_is_derived_from_parallel_world_size():
    omni_config = _from_pipeline_key("hunyuan_image3_dit")
    stage = omni_config.stage_by_id(0)

    assert stage.parallel_config.tensor_parallel_size == 4
    assert stage.parallel_config.world_size == 4
    assert stage.runtime_config.num_gpus == 4


def test_runtime_num_gpus_ignores_stale_runtime_override():
    omni_config = _from_pipeline_key(
        "hunyuan_image3_dit",
        cli_overrides={
            "stage_0_num_gpus": 1,
        },
    )
    stage = omni_config.stage_by_id(0)

    assert stage.parallel_config.world_size == 4
    assert stage.runtime_config.num_gpus == 4


def test_from_pipeline_config_does_not_route_server_cli_keys_to_diffusion_stage():
    omni_config = _from_pipeline_key(
        "dreamzero",
        deploy_config_path="dreamzero_tp1_cfg2",
        cli_overrides={
            "host": "0.0.0.0",
            "port": 8000,
            "api_key": "secret",
            "stage_0_host": "127.0.0.1",
            "stage_0_port": 23456,
        },
    )

    stage = omni_config.stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.host == "127.0.0.1"
    assert stage.diffusion_config.port == 23456
    assert not hasattr(stage.diffusion_config, "api_key")


def test_pipeline_deploy_cli_fields_reuse_legacy_pipeline_wide_engine_fields():
    assert omni_config_module._PIPELINE_DEPLOY_CLI_FIELDS is PIPELINE_WIDE_ENGINE_FIELDS
    assert "active_stream_window" in omni_config_module._PIPELINE_DEPLOY_CLI_FIELDS
    assert "custom_voice_dir" in omni_config_module._PIPELINE_DEPLOY_CLI_FIELDS


def test_pipeline_wide_model_fields_are_retained_on_structured_stage_configs(tmp_path):
    custom_voice_dir = tmp_path / "voices"
    omni_config = _from_pipeline_key(
        "qwen3_tts",
        cli_overrides={
            "active_stream_window": 2,
            "custom_voice_dir": str(custom_voice_dir),
        },
    )

    assert {stage.model_config.active_stream_window for stage in omni_config.stage_configs} == {2}
    assert {stage.model_config.custom_voice_dir for stage in omni_config.stage_configs} == {str(custom_voice_dir)}


def test_stage_deploy_engine_fields_reuse_legacy_stage_deploy_fields():
    assert omni_config_module._STAGE_DEPLOY_ENGINE_FIELDS == tuple(_STAGE_DEPLOY_FIELDS)
    assert "tensor_parallel_size" in omni_config_module._STAGE_DEPLOY_ENGINE_FIELDS
    assert "stage_id" not in omni_config_module._STAGE_DEPLOY_ENGINE_FIELDS


def test_public_config_exports_use_stage_specific_sub_config_names():
    import vllm_omni.config as config_pkg

    generic_names = {
        "CacheConfig",
        "ConnectorConfig",
        "LoadConfig",
        "ModelConfig",
        "OrchestratorConfig",
        "ParallelConfig",
        "RuntimeConfig",
        "SchedulerConfig",
    }

    assert generic_names.isdisjoint(config_pkg.__all__)
    assert {
        "OmniStageCacheConfig",
        "OmniStageConnectorConfig",
        "OmniStageDiffusionParallelConfig",
        "OmniStageLoadConfig",
        "OmniStageLoRAConfig",
        "OmniStageModelConfig",
        "VllmOmniOrchestratorConfig",
        "OmniStageParallelConfig",
        "OmniStageRuntimeConfig",
        "OmniStageSchedulerConfig",
        "StageConfigType",
    }.issubset(config_pkg.__all__)


def test_from_pipeline_config_keeps_worker_backend_separate_from_distributed_executor_backend():
    omni_config = _from_pipeline_key("dreamzero", deploy_config_path="dreamzero_tp1_cfg2")

    stage = omni_config.stage_by_id(0)
    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.distributed_executor_backend == "mp"
    assert omni_config.orchestrator_config.worker_backend == "multi_process"


def test_from_pipeline_config_maps_orchestrator_cli_overrides():
    omni_config = _from_pipeline_key(
        "qwen3_tts",
        cli_overrides={
            "stage_init_timeout": 1200,
            "init_timeout": 1800,
            "worker_backend": "ray",
            "ray_address": "ray://127.0.0.1:10001",
            "omni_master_address": "127.0.0.1",
            "omni_master_port": 12345,
            "omni_dp_size_local": 2,
            "omni_lb_policy": "round_robin",
            "omni_heartbeat_timeout": 9.5,
            "batch_timeout": 3,
        },
    )

    orchestrator_config = omni_config.orchestrator_config
    assert orchestrator_config.stage_init_timeout == 1200
    assert orchestrator_config.init_timeout == 1800
    assert orchestrator_config.worker_backend == "ray"
    assert orchestrator_config.ray_address == "ray://127.0.0.1:10001"
    assert orchestrator_config.omni_master_address == "127.0.0.1"
    assert orchestrator_config.omni_master_port == 12345
    assert orchestrator_config.omni_dp_size_local == 2
    assert orchestrator_config.omni_lb_policy == "round_robin"
    assert orchestrator_config.omni_heartbeat_timeout == 9.5
    assert orchestrator_config.batch_timeout == 3


def test_from_pipeline_config_records_loaded_deploy_path_on_orchestrator_config():
    omni_config = _from_pipeline_key("dreamzero", deploy_config_path="dreamzero_tp1_cfg2")

    assert omni_config.pipeline_config.model_type == "dreamzero"
    assert omni_config.orchestrator_config.deploy_config_path == str(_DEPLOY_DIR / "dreamzero_tp1_cfg2.yaml")


def test_from_pipeline_config_dispatches_async_chunk_processors_without_mutating_topology():
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")

    async_config = _from_pipeline_key("qwen3_tts")
    assert async_config.stage_by_id(0).custom_process_next_stage_input_func.endswith("talker2code2wav_async_chunk")
    assert async_config.stage_by_id(1).custom_process_input_func is None
    assert async_config.stage_by_id(1).model_config.requires_full_payload_input is True

    sync_config = _from_pipeline_key("qwen3_tts", cli_overrides={"async_chunk": False})
    assert sync_config.stage_by_id(0).custom_process_next_stage_input_func.endswith("talker2code2wav_full_payload")
    assert sync_config.stage_by_id(1).custom_process_input_func.endswith("talker2code2wav_token_only")
    assert sync_config.stage_by_id(1).model_config.requires_full_payload_input is True

    assert pipeline.get_stage(0).custom_process_next_stage_input_func.endswith("talker2code2wav_full_payload")
    assert pipeline.get_stage(1).custom_process_input_func is None


def test_from_pipeline_config_async_chunk_none_preserves_yaml_default():
    """Ensure passing None for async chunk in when creating from pipeline keeps yaml defaults."""
    config = _from_pipeline_key("qwen3_tts", cli_overrides={"async_chunk": None})
    talker_cfg = config.stage_by_id(0)
    custom_proc = talker_cfg.custom_process_next_stage_input_func
    assert custom_proc is not None
    assert custom_proc.endswith("talker2code2wav_async_chunk")


def test_from_pipeline_config_warns_when_single_stage_async_chunk_enabled(caplog: pytest.LogCaptureFixture):
    """Ensure that we get a warning indicating async chunk is disabled if requested for single stage models."""
    pipeline = PipelineConfig(
        model_type="single_stage",
        stages=(StagePipelineConfig(stage_id=0, model_stage="stage", final_output=True),),
    )

    with caplog.at_level(logging.WARNING, logger="vllm_omni.config.stage_config"):
        config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides={"async_chunk": True})

    assert config.stage_by_id(0).connector_config.async_chunk is False
    assert any(
        record.levelno == logging.WARNING
        and "async chunk is inapplicable to single stage models" in record.getMessage()
        for record in caplog.records
    )


def test_joyai_code2wav_waits_for_full_payload():
    config = _from_pipeline_key("joyai_vl_interaction")
    talker = config.stage_by_id(1)
    code2wav = config.stage_by_id(2)

    assert talker.custom_process_next_stage_input_func.endswith("talker2code2wav_full_payload")
    assert code2wav.custom_process_input_func.endswith("talker2code2wav_token_only")
    assert code2wav.connector_config.async_chunk is False
    assert code2wav.model_config.requires_full_payload_input is True


def test_joyai_asr_profile_topology():
    config = _from_pipeline_key("joyai_vl_interaction_asr")
    asr, joyai, talker, _ = (config.stage_by_id(i) for i in range(4))

    assert [stage.model_stage for stage in config.stage_configs] == ["asr", "joyvl", "qwen3_tts", "code2wav"]
    assert asr.bypass_without_modalities == ("audio",)
    assert joyai.model_config.model_arch == "Qwen3VLForConditionalGeneration"
    assert joyai.custom_process_input_func.endswith("joyai_vl_interaction.asr_to_joyai")
    assert talker.custom_process_input_func.endswith("joyai_vl_interaction.joyai_action_to_tts")


@pytest.mark.parametrize("path", sorted(_DEPLOY_DIR.glob("*.yaml")), ids=lambda path: path.name)
def test_bundled_deploy_omits_runner_selection(path):
    deploy = resolve_deploy_yaml(path)
    for section in (deploy, *(deploy.get("platforms") or {}).values()):
        section = section or {}
        assert "model_runner" not in section
        for stage in section.get("stages", []):
            assert "model_runner" not in stage
            assert "model_runner" not in (stage.get("engine_args") or {})
            assert "model_runner" not in (stage.get("engine_extras") or {})


@pytest.mark.parametrize("runner", ["v1", "v2"])
@pytest.mark.parametrize(
    "section",
    [
        "model_runner: RUNNER",
        "stages: [{stage_id: 0, model_runner: RUNNER}]",
        "platforms: {cuda: {model_runner: RUNNER}}",
        "platforms: {cuda: {stages: [{stage_id: 0, model_runner: RUNNER}]}}",
        "stages: [{stage_id: 0, engine_extras: {model_runner: RUNNER}}]",
        "stages: [{stage_id: 0, engine_args: {model_runner: RUNNER}}]",
    ],
)
def test_legacy_runner_pins_resolve_to_v2(tmp_path, runner, section, monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    path = tmp_path / "deploy.yaml"
    # Give platform overrides a base stage to merge into.
    base = "stages: [{stage_id: 0}]\n" if section.startswith("platforms:") else ""
    path.write_text(base + section.replace("RUNNER", runner))

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    from vllm_omni.config import stage_config as stage_config_module

    warnings_seen: list[str] = []
    monkeypatch.setattr(
        stage_config_module.logger, "warning_once", lambda msg, *args, **_: warnings_seen.append(msg % args)
    )
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    stages = merge_pipeline_deploy(pipeline, load_deploy_config(path))
    assert any("retired `model_runner`" in message for message in warnings_seen)
    assert all(stage.yaml_engine_args["use_v2_model_runner"] for stage in stages)
    assert all("model_runner" not in stage.yaml_engine_args for stage in stages)
    config = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(path))
    assert all(stage.model_config.use_v2_model_runner for stage in config.stage_configs)


def test_fish_omni_npu_profile_is_mrv2_tp_ep():
    deploy = _apply_platform_overrides(load_deploy_config(_DEPLOY_DIR / "fish_omni.yaml"), platform="npu")
    stage0, stage1 = deploy.stages
    assert stage0.tensor_parallel_size == 2
    assert stage0.enable_expert_parallel is True
    assert stage0.enforce_eager is False
    assert stage0.gpu_memory_utilization == 0.72
    assert stage0.devices == "0,1"
    assert stage1.gpu_memory_utilization == 0.1
    assert stage1.devices == "1"


def _qwen3_omni_pipeline() -> PipelineConfig:
    from dataclasses import replace

    pipeline = _resolve_pipeline_or_skip("qwen3_omni_moe", Qwen3OmniMoeConfig())
    return replace(pipeline, stages=tuple(replace(s, supports_native_mrv2_data_plane=True) for s in pipeline.stages))


@pytest.mark.parametrize("inherited", [False, True], ids=["default", "inherited"])
def test_qwen3_omni_cuda_projects_one_replica_per_stage(monkeypatch, tmp_path, inherited):
    from vllm_omni.engine.stage_init_utils import (
        build_engine_args_dict_from_omni_stage_config,
        get_stage_connector_spec,
        load_omni_transfer_config_for_model,
    )
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    path = _DEPLOY_DIR / "qwen3_omni_moe.yaml"
    if inherited:
        overlay = tmp_path / "speech.yaml"
        overlay.write_text(f"base_config: {path.as_posix()}\n")
        path = overlay
    deploy = load_deploy_config(path)
    pipeline = _qwen3_omni_pipeline()
    legacy = merge_pipeline_deploy(pipeline, deploy)
    structured = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(path))
    assert [s.yaml_runtime["devices"] for s in legacy] == ["0", "1", "0"]
    assert [s.runtime_config.devices for s in structured.stage_configs] == ["0", "1", "0"]
    for stage in structured.stage_configs:
        assert stage.runtime_config.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert legacy[0].yaml_engine_args["block_size"] == 16
    thinker_args = build_engine_args_dict_from_omni_stage_config(structured.stage_configs[0], model="test-model")
    assert thinker_args["block_size"] == 16
    assert all(s.runtime_config.cuda_mps and s.runtime_config.num_replicas == 1 for s in structured.stage_configs)
    assert all(s.yaml_runtime["num_replicas"] == 1 for s in legacy)
    extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    assert (extra["initial_codec_chunk_frames"], extra["codec_chunk_frames"]) == (4, 25)
    assert extra["codec_chunk_ramp"] is None
    assert extra["talker_first_audio"] is False
    assert extra["codec_state_slots"] == 64
    assert extra["codec_time_major_conv"] is True
    assert extra["talker_text_projection_cache"] is True
    assert extra["code_predictor_fused_seeded_uniforms"] is True
    assert thinker_args["gpu_memory_utilization"] == 0.92
    assert deploy.stages[2].gpu_memory_utilization == 0.06
    for stage, limit in zip(deploy.stages[:2], (1024, 224), strict=True):
        sizes = (stage.compilation_config or {}).get("prefill_cudagraph_capture_token_sizes", [])
        assert max(sizes, default=0) == limit
    assert deploy.stages[0].compilation_config["custom_ops"] == ["+rotary_embedding"]
    transfer = load_omni_transfer_config_for_model("test-model", str(path))
    for stage_id, stage in enumerate(structured.stage_configs):
        runtime = get_stage_connector_spec(
            transfer, stage_id, True, stage_config=stage, local_stages=structured.stage_configs
        )["extra"]
        assert runtime["codec_state_slots"] == extra["codec_state_slots"]
        for flag in ("atomic_chunk_shm", "inline_short_text", "talker_compact_frames"):
            assert runtime[flag] is True


@pytest.mark.parametrize("profile", ["moe", "moe_h200", "duplex"])
@pytest.mark.parametrize("platform_override", [False, True], ids=["top-level", "cuda"])
def test_qwen3_omni_cuda_stage_overlays(monkeypatch, tmp_path, profile, platform_override):
    from textwrap import indent

    from vllm.config import CUDAGraphMode

    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    overlay = tmp_path / "overlay.yaml"
    base = _DEPLOY_DIR / f"qwen3_omni_{profile}.yaml"
    stages = """stages:
  - stage_id: 1
    compilation_config:
      cudagraph_mode: NONE
      custom_ops: ["+rotary_embedding"]
  - stage_id: 2
    devices: "2"
    gpu_memory_utilization: 0.15
"""
    if platform_override:
        stages = "platforms:\n  cuda:\n" + indent(stages, "    ")
    overlay.write_text(f"base_config: {base.as_posix()}\n{stages}")
    config = VllmOmniConfig.from_pipeline_config(_qwen3_omni_pipeline(), deploy_config_path=str(overlay))
    thinker, talker = (
        build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))["compilation_config"]
        for stage in config.stage_configs[:2]
    )
    assert talker.cudagraph_mode == CUDAGraphMode.NONE
    assert talker.custom_ops == ["+rotary_embedding"]
    assert not talker.prefill_cudagraph_capture_token_sizes
    assert thinker.custom_ops == ["+rotary_embedding"]
    assert max(thinker.prefill_cudagraph_capture_token_sizes or [], default=0) == (0 if profile == "duplex" else 1024)
    decoder = config.stage_configs[2]
    assert decoder.runtime_config.devices == "2"
    assert decoder.cache_config.gpu_memory_utilization == 0.15


def test_qwen3_omni_cuda_connector_overlay(tmp_path):
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        f"base_config: {(_DEPLOY_DIR / 'qwen3_omni_moe.yaml').as_posix()}\n"
        "connectors:\n"
        "  connector_of_shared_memory:\n"
        "    extra: {talker_text_projection_cache_max_mib: 16}\n"
        "platforms:\n"
        "  cuda:\n"
        "    connectors:\n"
        "      connector_of_shared_memory:\n"
        "        extra: {codec_chunk_ramp: [1, 25], codec_state_slots: 0, talker_first_audio: true}\n"
    )
    resolved = _apply_platform_overrides(load_deploy_config(overlay), "cuda")
    extra = resolved.connectors["connector_of_shared_memory"]["extra"]
    assert extra["talker_text_projection_cache_max_mib"] == 16
    assert extra["codec_chunk_ramp"] == [1, 25]
    assert extra["codec_state_slots"] == 0
    assert extra["talker_first_audio"] is True


@pytest.mark.parametrize("platform", ["rocm", "npu", "xpu", "musa"])
def test_qwen3_omni_default_keeps_throughput_settings_cuda_only(platform):
    deploy = _apply_platform_overrides(load_deploy_config(_DEPLOY_DIR / "qwen3_omni_moe.yaml"), platform)
    extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    assert extra["codec_chunk_ramp"] == [1, 2, 4, 8, 16, 25]
    assert extra["talker_first_audio"] is True
    expected = {"npu": ("2", 0.3), "xpu": ("4", 0.3)}.get(platform, ("1", 0.1))
    assert (deploy.stages[2].devices, deploy.stages[2].gpu_memory_utilization) == expected
    assert not deploy.cuda_mps
    assert all("PYTORCH_CUDA_ALLOC_CONF" not in (s.env or {}) for s in deploy.stages)
    assert "codec_state_slots" not in extra
    assert not any(extra.get(flag) for flag in ("atomic_chunk_shm", "inline_short_text", "talker_compact_frames"))
    assert all("prefill_cudagraph_capture_token_sizes" not in (s.compilation_config or {}) for s in deploy.stages)
    assert "codec_time_major_conv" not in extra
    assert "code_predictor_fused_seeded_uniforms" not in extra
    assert "talker_text_projection_cache" not in extra


@pytest.mark.parametrize("profile", ["qwen3_omni_moe_h200.yaml", "qwen3_omni_duplex.yaml"])
def test_qwen3_omni_derived_cuda_profiles_keep_codec_ramp(monkeypatch, profile):
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    path = _DEPLOY_DIR / profile
    deploy = _apply_platform_overrides(load_deploy_config(path), "cuda")
    extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    single_gpu = profile == "qwen3_omni_moe_h200.yaml"
    assert [stage.devices for stage in deploy.stages] == (["0", "0", "0"] if single_gpu else ["0", "1", "1"])
    assert deploy.stages[2].gpu_memory_utilization == (0.06 if single_gpu else 0.10)
    assert extra["codec_state_slots"] == 0
    for flag in ("atomic_chunk_shm", "inline_short_text", "talker_compact_frames"):
        assert extra[flag] is single_gpu
    assert deploy.stages[0].compilation_config["custom_ops"] == ["+rotary_embedding"]
    for stage, limit in zip(deploy.stages[:2], (1024, 224), strict=True):
        sizes = (stage.compilation_config or {}).get("prefill_cudagraph_capture_token_sizes", [])
        assert max(sizes, default=0) == (limit if single_gpu else 0)
    config = VllmOmniConfig.from_pipeline_config(
        _qwen3_omni_pipeline(), deploy_config_path=str(path), cli_overrides={"model": "/checkpoint"}
    )
    stages = config.stage_configs
    for stage in stages:
        assert stage.runtime_config.env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    transfer = load_omni_transfer_config_for_model("/checkpoint", str(path))
    spec = get_stage_connector_spec(transfer, 1, True, stage_config=stages[1], local_stages=stages)
    assert spec["extra"]["talker_first_audio"] is True
    assert spec["first_frame_codec_stage_id"] == 2
    assert extra["codec_chunk_ramp"] == [1, 2, 4, 8, 16, 25]
    assert extra["talker_first_audio"] is True
    assert extra["code_predictor_fused_seeded_uniforms"] is False
    assert extra["talker_text_projection_cache"] is False
    assert extra["codec_time_major_conv"] is single_gpu


def test_qwen3_omni_downstream_mrv2_accepts_duplex_sessions():
    stages = [
        StageDeployConfig(stage_id=0),
        StageDeployConfig(stage_id=1),
        StageDeployConfig(stage_id=2),
    ]
    merged = merge_pipeline_deploy(_qwen3_omni_pipeline(), DeployConfig(stages=stages, session_mode="duplex"))
    assert [stage.yaml_engine_args["use_v2_model_runner"] for stage in merged] == [True, True, True]
    assert [stage.yaml_engine_args["session_mode"] for stage in merged] == ["duplex", "duplex", "duplex"]


@pytest.mark.parametrize("mooncake", [None, {"config_file": "/store.json", "namespace": "turn-test"}])
def test_mooncake_turn_acceptance_overrides_resolve(tmp_path, mooncake):
    from tests.engine.test_mooncake_turn_consistency_qwen3 import REVISION, WORKER, _stage_overrides
    from vllm_omni.config.resolver import resolve_omni_config

    Qwen3OmniMoeConfig(architectures=["Qwen3OmniMoeForConditionalGeneration"]).save_pretrained(tmp_path)
    resolution = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=True,
        deploy_config_path=str(_DEPLOY_DIR / "qwen3_omni_moe.yaml"),
        cli_overrides={"revision": REVISION},
        stage_overrides=_stage_overrides(mooncake),
        strategy_config_path=None,
    )
    thinker = resolution.stage_by_id(0)
    assert all(s.model_config.use_v2_model_runner for s in resolution.stage_configs)
    assert thinker.runtime_config.worker_cls == WORKER
    store = (thinker.connector_config.omni_kv_config or {}).get("kv_store_config", {})
    assert store.get("mooncake_config") == mooncake


@pytest.mark.parametrize(
    ("talker_model", "overrides", "headless", "enabled"),
    [
        (None, {}, False, True),
        (None, {"stage_1_revision": "rev-b", "stage_2_revision": "rev-b"}, False, True),
        (None, {"stage_2_revision": "rev-b"}, False, False),
        ("/alternate", {}, False, False),
        (None, {"stage_2_model_subdir": "alternate"}, False, False),
        (None, {"stage_2_dtype": "float32"}, False, False),
        (None, {"stage_2_hf_overrides": {"code2wav_config": {"rms_norm_eps": 0.001}}}, False, False),
        (None, {"hf_overrides": {"code2wav_config": {"rms_norm_eps": 0.001}}}, False, True),
        (None, {"stage_2_hf_config_path": "/alternate-config"}, False, False),
        (None, {"stage_2_trust_remote_code": False}, False, False),
        (None, {"stage_2_quantization": "fp8"}, False, False),
        (None, {"stage_2_devices": "3"}, False, False),
        (None, {"stage_2_distributed_executor_backend": "ray"}, False, False),
        (None, {"stage_2_distributed_executor_backend": "mp"}, False, True),
        (None, {"load_format": "dummy"}, False, False),
        (None, {"stage_1_download_dir": "/cache/a", "stage_2_download_dir": "/cache/b"}, False, False),
        (None, {"download_dir": "/cache/shared"}, False, True),
        (None, {"stage_2_weight_transfer_config": {"backend": "nccl"}}, False, False),
        (None, {}, True, False),
    ],
)
def test_qwen3_omni_first_frame_requires_matching_codec(tmp_path, talker_model, overrides, headless, enabled):
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model

    model = "/checkpoint"
    deploy = tmp_path / "deploy.yaml"
    base = _DEPLOY_DIR / "qwen3_omni_duplex.yaml"
    deploy.write_text(
        f"base_config: {base}\n"
        + (f"stages:\n  - stage_id: 1\n    engine_extras:\n      model: {talker_model}\n" if talker_model else "")
    )
    config = VllmOmniConfig.from_pipeline_config(
        _qwen3_omni_pipeline(),
        deploy_config_path=str(deploy),
        cli_overrides={"model": model, "revision": "rev-a", **overrides},
    )
    transfer = load_omni_transfer_config_for_model(model, config.orchestrator_config.deploy_config_path)
    talker = config.stage_configs[1]
    spec = get_stage_connector_spec(
        transfer,
        talker.stage_id,
        async_chunk=True,
        stage_config=talker,
        local_stages=() if headless else config.stage_configs,
    )
    assert spec["extra"]["talker_first_audio"] is enabled
    assert spec.get("first_frame_codec_stage_id") == (2 if enabled else None)
    assert spec["extra"]["codec_chunk_ramp"][0] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("pipeline_async", [False, True])
async def test_sync_talker_skips_first_frame_weight_rpc(tmp_path, pipeline_async, mocker):
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model
    from vllm_omni.engine.stage_pool import StagePool

    base = _DEPLOY_DIR / "qwen3_omni_duplex.yaml"
    deploy = tmp_path / "deploy.yaml"
    settings = (
        "async_chunk: false"
        if not pipeline_async
        else "stages:\n" + "".join(f"  - stage_id: {stage_id}\n    async_chunk: false\n" for stage_id in range(3))
    )
    deploy.write_text(f"base_config: {base}\n{settings}\n")
    config = VllmOmniConfig.from_pipeline_config(_qwen3_omni_pipeline(), deploy_config_path=str(deploy))
    transfer = load_omni_transfer_config_for_model("/checkpoint", str(deploy))
    talker = config.stage_by_id(1)
    assert not talker.connector_config.async_chunk
    spec = get_stage_connector_spec(transfer, 1, pipeline_async, stage_config=talker, local_stages=config.stage_configs)
    pool = StagePool(1, mocker.Mock(), first_frame_codec_stage_id=spec.get("first_frame_codec_stage_id"))
    rpc = mocker.patch.object(pool, "collective_rpc")
    assert await pool.prepare_first_frame_weight_change({2}, False, None) is None
    rpc.assert_not_awaited()
    assert spec["extra"]["talker_first_audio"] is False


@pytest.mark.parametrize(
    ("modelscope", "overrides", "enabled"),
    [
        (False, {"stage_2_env": {"HF_HUB_CACHE": "/other/hub"}}, False),
        (False, {"stage_2_env": {"HUGGINGFACE_HUB_CACHE": "/other/hub"}}, False),
        (False, {"stage_2_env": {"HF_HOME": "/other"}}, False),
        (False, {"stage_2_env": {"HF_HUB_CACHE": "/shared/hub"}}, True),
        (False, {"stage_2_env": {"OMP_NUM_THREADS": "2"}}, True),
        (False, {"stage_2_env": {"HF_HOME": "/other"}, "download_dir": "/weights"}, True),
        (False, {"stage_2_env": {"HF_HOME": "/other"}, "revision": "a" * 40}, True),
        (False, {"stage_2_env": {"HF_HOME": "/other"}, "revision": "abcde"}, False),
        (False, {"stage_2_env": {"HF_HOME": "/other"}, "model": "."}, True),
        (False, {"stage_2_env": {"HF_ENDPOINT": "https://mirror.example"}, "download_dir": "/weights"}, False),
        (False, {"stage_2_env": {"VLLM_USE_MODELSCOPE": "1"}, "download_dir": "/weights"}, False),
        (True, {"stage_2_env": {"VLLM_USE_MODELSCOPE": "true", "HF_HOME": "/other"}}, True),
        (True, {"stage_2_env": {"MODELSCOPE_CACHE": "/other"}}, False),
        (True, {"stage_2_env": {"MODELSCOPE_CACHE": "/other"}, "download_dir": "/weights"}, False),
        (True, {"stage_2_env": {"MODELSCOPE_CACHE": "/other"}, "revision": "a" * 40}, False),
        (True, {"stage_2_env": {"MODELSCOPE_DOMAIN": "mirror.example"}}, False),
        (True, {"stage_2_env": {"MODELSCOPE_CACHE": "/other"}, "model": "."}, True),
    ],
)
def test_first_frame_respects_worker_hub_cache(monkeypatch, modelscope, overrides, enabled):
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model

    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("MODELSCOPE_DOMAIN", raising=False)
    monkeypatch.setenv("HF_HOME", "/shared")
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "1" if modelscope else "0")
    monkeypatch.setenv("MODELSCOPE_CACHE", "/shared/modelscope")
    model = overrides.get("model", "org/Qwen3-Omni")
    deploy = str(_DEPLOY_DIR / "qwen3_omni_duplex.yaml")
    config = VllmOmniConfig.from_pipeline_config(
        _qwen3_omni_pipeline(), deploy_config_path=deploy, cli_overrides={"model": model, **overrides}
    )
    transfer = load_omni_transfer_config_for_model(model, deploy)
    spec = get_stage_connector_spec(
        transfer, 1, True, stage_config=config.stage_configs[1], local_stages=config.stage_configs
    )
    assert spec["extra"]["talker_first_audio"] is enabled
    assert spec.get("first_frame_codec_stage_id") == (2 if enabled else None)


@pytest.mark.parametrize("declares_hook", [True, False])
def test_first_frame_requires_codec_match_hook(monkeypatch, declares_hook):
    """A pipeline reusing the Qwen3-Omni Talker without the hook keeps Code2Wav."""
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model
    from vllm_omni.model_executor.models.qwen3_omni.codec_config import talker_first_audio_enabled
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    deploy = str(_DEPLOY_DIR / "qwen3_omni_duplex.yaml")
    config = VllmOmniConfig.from_pipeline_config(
        _qwen3_omni_pipeline(), deploy_config_path=deploy, cli_overrides={"model": "/checkpoint"}
    )
    talker = config.stage_configs[1]
    transfer = load_omni_transfer_config_for_model("/checkpoint", deploy)
    spec = get_stage_connector_spec(
        transfer,
        talker.stage_id,
        True,
        stage_config=talker if declares_hook else None,
        local_stages=config.stage_configs,
    )
    assert spec["extra"]["talker_first_audio"] is True
    worker_config, _ = _first_audio_test_config(talker, "/checkpoint", spec)
    assert talker_first_audio_enabled(worker_config) is declares_hook


def _first_audio_test_config(stage, model, stage_connector_spec, **kwargs):
    # Mirror the copy EngineArgs makes for a worker. Device eligibility can be
    # exercised on CPU without allocating a CUDA context.
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model,
            model_weights="",
            revision=stage.model_config.revision,
            stage_connector_config={"extra": dict(stage_connector_spec.get("extra", {}))},
            async_chunk=stage.connector_config.async_chunk,
            use_v2_model_runner=True,
        ),
        additional_config=stage.runtime_config.additional_config,
        device_config=SimpleNamespace(device="cuda"),
        cache_config=SimpleNamespace(enable_prefix_caching=stage.cache_config.enable_prefix_caching),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, distributed_executor_backend="uni"
        ),
    ), None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("distributed", "opt_in", "additional_opt_in", "talker_replicas", "codec_replicas", "enabled"),
    [
        (False, True, None, 1, 1, True),
        (True, True, None, 1, 1, False),
        (False, False, None, 1, 1, False),
        (False, "false", True, 1, 1, False),
        (False, 0, True, 1, 1, False),
        (False, None, None, 1, 1, False),
        (False, None, "on", 1, 1, True),
        (False, True, None, 2, 1, False),
        (False, True, None, 1, 2, False),
    ],
)
async def test_first_frame_stage_plans_require_static_membership(
    distributed, opt_in, additional_opt_in, talker_replicas, codec_replicas, enabled, monkeypatch, tmp_path, mocker
):
    from vllm_omni.engine import stage_runtime
    from vllm_omni.engine.stage_init_utils import compute_replica_layout, load_omni_transfer_config_for_model
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.model_executor.models.qwen3_omni.codec_config import talker_first_audio_enabled
    from vllm_omni.platforms import current_omni_platform

    deploy = str(_DEPLOY_DIR / "qwen3_omni_duplex.yaml")
    config = VllmOmniConfig.from_pipeline_config(
        _qwen3_omni_pipeline(),
        deploy_config_path=deploy,
        cli_overrides={
            "stage_1_devices": "0",
            "stage_2_devices": "0",
            "stage_1_num_replicas": talker_replicas,
            "stage_2_num_replicas": codec_replicas,
            "stage_1_additional_config": {"talker_first_audio": additional_opt_in},
        },
    )
    params = dict(
        stage_configs=config.stage_configs,
        model=str(tmp_path),
        config_path=deploy,
        stage_init_timeout=1,
        async_chunk=True,
    )
    if distributed:
        runtime = stage_runtime.DistStageRuntime(
            **params, single_stage_id_filter=None, omni_master_address="127.0.0.1", omni_master_port=9876
        )
    else:
        runtime = stage_runtime.StageRuntime(**params)
    monkeypatch.setattr(stage_runtime, "build_vllm_config", _first_audio_test_config)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    transfer = load_omni_transfer_config_for_model("/checkpoint", deploy)
    extra = transfer.connectors[("0", "1")].extra
    if opt_in is None:
        del extra["talker_first_audio"]
    else:
        extra["talker_first_audio"] = opt_in
    plans = runtime._build_logical_stage_init_plans(transfer, *compute_replica_layout(config.stage_configs))
    for stage_id, count in ((1, talker_replicas), (2, codec_replicas)):
        devices = [r.stage_cfg.runtime_config.devices for r in plans[stage_id].replicas]
        assert devices == [str(i) for i in range(count)]
    for replica in plans[1].replicas:
        assert replica.launch_mode == "local"
        assert talker_first_audio_enabled(replica.stage_vllm_config) is enabled
        codec_id = replica.stage_connector_spec.get("first_frame_codec_stage_id")
        assert codec_id == (2 if enabled else None)
        pool = StagePool(1, mocker.Mock(), first_frame_codec_stage_id=codec_id)
        rpc = mocker.patch.object(pool, "collective_rpc", return_value=[True])
        assert await pool.prepare_first_frame_weight_change({2}, False, None) is None
        assert rpc.await_count == int(enabled)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "advance_ref", "enabled"),
    [
        ("hub", False, True),
        ("hub", True, False),
        ("worker_cache", False, False),
        ("codec_cache", False, False),
        ("expanded_launcher_cache", False, False),
        ("worker_offline", False, False),
        ("path", False, True),
        ("path", True, False),
        ("unresolved", False, False),
    ],
)
async def test_first_audio_uses_resolved_worker_checkpoints(
    tmp_path, monkeypatch, mocker, source, advance_ref, enabled
):
    from huggingface_hub import constants
    from vllm.transformers_utils.repo_utils import get_model_path, resolve_revision

    from vllm_omni.engine import stage_runtime
    from vllm_omni.engine.stage_init_utils import compute_replica_layout, load_omni_transfer_config_for_model
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.model_executor.models.qwen3_omni.codec_config import talker_first_audio_enabled
    from vllm_omni.platforms import current_omni_platform

    model = "test/Qwen3-Omni"
    hub = tmp_path / "models--test--Qwen3-Omni"
    ref = hub / "refs" / "main"
    ref.parent.mkdir(parents=True)
    old, new = "a" * 40, "b" * 40
    for commit in (old, new):
        (hub / "snapshots" / commit).mkdir(parents=True)
    ref.write_text(old)
    overrides: dict[str, object] = {"model": model}
    worker_cache = tmp_path / "worker"
    if source in ("worker_cache", "codec_cache", "expanded_launcher_cache"):
        worker_repo = worker_cache / hub.name
        (worker_repo / "snapshots" / new).mkdir(parents=True)
        (worker_repo / "refs").mkdir()
        (worker_repo / "refs" / "main").write_text(new)
        overrides["stage_2_env"] = {"HF_HUB_CACHE": str(worker_cache)}
        if source != "codec_cache":
            overrides["stage_1_env"] = overrides["stage_2_env"]
        else:
            # The explicit weight download directory is shared, but the
            # launcher's revision resolver still uses its own Hub cache.
            overrides["download_dir"] = str(tmp_path / "weights")
    if source == "worker_offline":
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        overrides["stage_2_env"] = {"HF_HUB_OFFLINE": False}
    monkeypatch.setenv("LAUNCHER_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", "$LAUNCHER_CACHE" if source == "expanded_launcher_cache" else str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "0")
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)

    def build(stage, model, **kwargs):
        if advance_ref and stage.stage_id == 2:
            ref.write_text(new)
        config, executor = _first_audio_test_config(stage, model, **kwargs)
        if source == "path":
            config.model_config.model = get_model_path(model, None)
        elif source != "unresolved":
            config.model_config.revision = resolve_revision(model, None)
            assert config.model_config.revision.resolved == ref.read_text()
        return config, executor

    monkeypatch.setattr(stage_runtime, "build_vllm_config", build)
    deploy = str(_DEPLOY_DIR / "qwen3_omni_duplex.yaml")
    stages = VllmOmniConfig.from_pipeline_config(
        _qwen3_omni_pipeline(), deploy_config_path=deploy, cli_overrides=overrides
    ).stage_configs
    runtime = stage_runtime.StageRuntime(stages, model, deploy, stage_init_timeout=1, async_chunk=True)
    transfer = load_omni_transfer_config_for_model(model, deploy)
    plans = runtime._build_logical_stage_init_plans(transfer, *compute_replica_layout(stages))
    talker, codec = (plans[idx].replicas[0] for idx in (1, 2))
    assert talker_first_audio_enabled(talker.stage_vllm_config) is enabled
    codec_id = talker.stage_connector_spec.get("first_frame_codec_stage_id")
    assert codec_id == (2 if enabled else None)
    if source in ("worker_cache", "codec_cache", "expanded_launcher_cache"):
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(worker_cache))
        for replica in (codec,) if source == "codec_cache" else (talker, codec):
            loaded = replica.stage_vllm_config.model_config
            assert loaded.revision == "main"
            assert Path(get_model_path(loaded.model, loaded.revision)).name == new
    if enabled:
        ref.write_text(new)
        for replica in (talker, codec):
            loaded = replica.stage_vllm_config.model_config
            assert Path(get_model_path(loaded.model, loaded.revision)).name == old
    pool = StagePool(1, mocker.Mock(), first_frame_codec_stage_id=codec_id)
    rpc = mocker.patch.object(pool, "collective_rpc", return_value=[True])
    assert await pool.prepare_first_frame_weight_change({2}, False, None) is None
    assert rpc.await_count == int(enabled)


@pytest.mark.parametrize(
    "codec_options, enabled",
    [
        ({"codec_cudnn_fp32_fallback": False}, False),
        ({"codec_cudnn_benchmark": True}, False),
        ({"codec_fused_snake": False}, False),
        ({"codec_time_major_conv": True}, False),
        ({"codec_cudnn_fp32_fallback": True, "codec_graph_batch_sizes": [4]}, True),
    ],
)
def test_qwen3_omni_first_frame_checks_the_codec_incoming_connector(tmp_path, codec_options, enabled):
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec, load_omni_transfer_config_for_model

    deploy = tmp_path / "separate-connectors.yaml"
    deploy.write_text(
        f"base_config: {_DEPLOY_DIR / 'qwen3_omni_duplex.yaml'}\n"
        "connectors:\n  codec_edge:\n    name: SharedMemoryConnector\n"
        f"    extra: {json.dumps({'codec_fused_snake': True, **codec_options})}\n"
        "stages:\n  - stage_id: 2\n    input_connectors:\n      from_stage_1: codec_edge\n"
    )
    config = VllmOmniConfig.from_pipeline_config(_qwen3_omni_pipeline(), deploy_config_path=str(deploy))
    transfer = load_omni_transfer_config_for_model("/checkpoint", str(deploy))
    talker = config.stage_by_id(1)
    spec = get_stage_connector_spec(
        transfer, 1, async_chunk=True, stage_config=talker, local_stages=config.stage_configs
    )
    assert spec["extra"]["talker_first_audio"] is enabled


def test_qwen3_tts_b2_retunes_do_not_change_base_profile():
    default = resolve_deploy_yaml(_DEPLOY_DIR / "qwen3_tts_high_concurrency.yaml")
    tuned = resolve_deploy_yaml(_DEPLOY_DIR / "qwen3_tts_high_concurrency_b2.yaml")
    default_extra = default["connectors"]["connector_of_shared_memory"]["extra"]
    tuned_extra = tuned["connectors"]["connector_of_shared_memory"]["extra"]

    # B2 batch stays consistent with the graph buckets; the base profile is untouched.
    assert default_extra["decode_batch_max_size"] == 1
    assert tuned_extra["decode_batch_max_size"] == 2
    assert tuned_extra["decode_cudagraph_batch_sizes"] == [1, 2]
    assert tuned_extra["code_predictor_prefix_graphs"] is False
    assert tuned["stages"][1]["enforce_eager"] is False
    assert default["stages"][1]["enforce_eager"] is True


def test_qwen3_tts_high_concurrency_single_gpu_rocm_uses_mrv2_with_eager_code2wav():
    deploy_path = _DEPLOY_DIR / "qwen3_tts_high_concurrency_single_gpu.yaml"
    deploy = _apply_platform_overrides(load_deploy_config(deploy_path), platform="rocm")
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")

    assert deploy.cuda_mps is False
    assert deploy.stages[1].enforce_eager is True

    stages = merge_pipeline_deploy(pipeline, deploy)
    assert [stage.yaml_engine_args["use_v2_model_runner"] for stage in stages] == [True, True]
    assert stages[1].yaml_engine_args["enforce_eager"] is True
    assert [stage.yaml_runtime["devices"] for stage in stages] == ["0", "0"]
    assert all(stage.yaml_runtime.get("cuda_mps", False) is False for stage in stages)


def test_vllm_omni_stage_config_public_fields_use_typed_stage_realizations():
    assert not hasattr(BaseVllmOmniStageConfig, "from_stage_config")
    assert not hasattr(BaseVllmOmniStageConfig, "to_legacy_stage_config")

    public_fields = {f.name for f in fields(BaseVllmOmniStageConfig)}

    assert public_fields == {
        "stage_pipeline_config",
        "model_config",
        "load_config",
        "cache_config",
        "scheduler_config",
        "pooling_config",
        "connector_config",
        "runtime_config",
        "parallel_config",
        "lora_config",
        "compilation_config",
        "kernel_config",
        "profiler_config",
        "quantization_config",
        "weight_transfer_config",
        # Stage-level speculative_config is passed straight through to the
        # engine: the Talker K-step block is read by the engine, not unpacked
        # structurally like the other stage configs.
        "speculative_config",
    }
    assert "diffusion_config" not in public_fields
    assert {f.name for f in fields(VllmOmniDiffusionStageConfig)} == public_fields | {"diffusion_config"}
    assert {f.name for f in fields(VllmOmniARStageConfig)} == public_fields
    assert {f.name for f in fields(VllmOmniGenerationStageConfig)} == public_fields


def test_runtime_config_fields_match_structured_runtime_scope():
    assert {f.name for f in fields(OmniStageRuntimeConfig)} == {
        "shutdown_timeout",
        "cuda_mps",
        "additional_config",
        "distributed_executor_backend",
        "worker_cls",
        "devices",
        "num_replicas",
        "env",
        "num_gpus",
        "log_level",
        "log_stats",
    }


def test_upstream_config_compatible_fields_materialize_mapping_inputs():
    compilation_config = {"backend": "eager"}
    profiler_config = {"profiler": "cuda"}

    stage_config = VllmOmniARStageConfig(
        stage_pipeline_config=_resolve_pipeline_or_skip("qwen3_tts").stages[0],
        compilation_config=compilation_config,
        profiler_config=profiler_config,
    )

    assert isinstance(stage_config.compilation_config, VllmCompilationConfig)
    assert stage_config.compilation_config.backend == "eager"
    assert isinstance(stage_config.profiler_config, VllmProfilerConfig)
    assert stage_config.profiler_config.profiler == "cuda"


def test_upstream_config_compatible_fields_validate_mapping_inputs():
    with pytest.raises(ValidationError):
        VllmOmniARStageConfig(
            stage_pipeline_config=_resolve_pipeline_or_skip("qwen3_tts").stages[0],
            profiler_config={"delay_iterations": -1},
        )


def test_upstream_config_compatible_fields_keep_prebuilt_config_types():
    compilation_config = VllmCompilationConfig(backend="eager")
    profiler_config = VllmProfilerConfig(profiler="cuda")

    stage_config = VllmOmniARStageConfig(
        stage_pipeline_config=_resolve_pipeline_or_skip("qwen3_tts").stages[0],
        compilation_config=compilation_config,
        profiler_config=profiler_config,
    )

    assert stage_config.compilation_config is compilation_config
    assert stage_config.profiler_config is profiler_config


def test_sub_config_fields_match_structured_scopes():
    assert {f.name for f in fields(OmniStageModelConfig)} == {
        "model",
        "model_arch",
        "revision",
        "tokenizer_revision",
        "code_revision",
        "seed",
        "logits_processors",
        "trust_remote_code",
        "dtype",
        "attention_backend",
        "attention_config",
        "moe_backend",
        "linear_backend",
        "hf_overrides",
        "limit_mm_per_prompt",
        "mm_encoder_tp_mode",
        "interleave_mm_strings",
        "renderer_num_workers",
        "media_io_kwargs",
        "final_output",
        "has_downstream_stages",
        "supports_running_prefix_cache_reset",
        "supports_pending_generation",
        "recompute_preemption",
        "active_stream_window",
        "session_mode",
        "duplex_max_sessions",
        "enable_whisper_paged_kv",
        "use_v2_model_runner",
        "enable_sleep_mode",
        "default_sampling_params",
        "subtalker_sampling_params",
        "silence_ban_frames",
        "has_sampling_extra_args",
        "custom_voice_dir",
        "task_type",
        "codec_frame_rate_hz",
        "supports_native_mrv2_data_plane",
        "supports_duplex_mrv2",
        "duplex_verifier_method",
        "supports_resumable_speech",
        "supports_live_sessions",
        "enforce_eager",
        "max_cudagraph_capture_size",
        "enable_flashinfer_autotune",
        "enable_multithread_weight_load",
        "enable_broadcast_weight_load",
        "num_weight_load_threads",
        "disable_autocast",
        # Per-stage checkpoint resolution for repos whose stages live in
        # subfolders (e.g. Audex): mirrors StagePipelineConfig on the
        # legacy engine-args path.
        "model_subdir",
        "tokenizer_subdir",
        "requires_full_payload_input",
        "served_model_name",
        "allowed_local_media_path",
        "allowed_media_domains",
        "max_logprobs",
        "logprobs_mode",
        "mm_processor_kwargs",
        "mm_processor_cache_type",
        "hf_token",
        "hf_config_path",
        "generation_config",
        "override_generation_config",
        "enable_prompt_embeds",
        "dit_load_aware_config",
        "scheduling_metadata_adapter",
        "scheduler_window_policy",
        "supports_local_pd_rotation",
        "supports_parallel_graph_warmup",
    }
    vllm_load_fields = {f.name for f in fields(VllmLoadConfig)}
    assert issubclass(OmniStageLoadConfig, VllmLoadConfig)
    assert {f.name for f in fields(OmniStageLoadConfig)} == vllm_load_fields | {
        "tokenizer",
        "skip_tokenizer_init",
        "tokenizer_mode",
        "config_format",
        "skip_mm_profiling",
    }
    assert OmniStageLoadConfig(load_format="PT").load_format == "pt"
    assert issubclass(OmniStageCacheConfig, VllmCacheConfig)
    assert {f.name for f in fields(OmniStageCacheConfig)} == {f.name for f in fields(VllmCacheConfig)} | {
        "disable_hybrid_kv_cache_manager",
        "mm_processor_cache_gb",
        "mamba_ssm_cache_dtype",
    }
    assert issubclass(OmniStageSchedulerConfig, VllmSchedulerConfig)
    assert {f.name for f in fields(OmniStageSchedulerConfig)} == {f.name for f in fields(VllmSchedulerConfig)} | {
        "max_model_len",
    }
    assert {f.name for f in fields(OmniStageConnectorConfig)} == {
        "async_chunk",
        "omni_kv_config",
        "kv_transfer_config",
        "stage_connector",
        "output_connectors",
        "input_connectors",
    }
    assert issubclass(OmniStageLoRAConfig, VllmLoRAConfig)
    assert {f.name for f in fields(OmniStageLoRAConfig)} == {f.name for f in fields(VllmLoRAConfig)}
    vllm_parallel_fields = {f.name for f in fields(VllmParallelConfig)}
    assert issubclass(OmniStageParallelConfig, VllmParallelConfig)
    assert {f.name for f in fields(OmniStageParallelConfig)} == vllm_parallel_fields
    assert {f.name for f in fields(OmniStageDiffusionParallelConfig)} == vllm_parallel_fields | {
        "sequence_parallel_size",
        "ulysses_degree",
        "ring_degree",
        "allgather_degree",
        "ulysses_mode",
        "ulysses_overlap_chunks",
        "ulysses_a2a_backend",
        "cfg_parallel_size",
        "vae_patch_parallel_size",
        "vae_parallel_mode",
        "text_encoder_tp_size",
        "use_hsdp",
        "hsdp_data_parallel",
        "mask_sp_padding",
        "hsdp_shard_size",
        "hsdp_replicate_size",
        "hsdp_shard_layers",
    }


def test_inherited_sub_configs_initialize_transport_safe_derived_fields():
    scheduler_config = OmniStageSchedulerConfig(max_num_batched_tokens=4096)
    assert scheduler_config.max_num_encoder_input_tokens == 4096
    assert scheduler_config.encoder_cache_size == 4096

    unresolved_scheduler_config = OmniStageSchedulerConfig()
    assert unresolved_scheduler_config.max_num_encoder_input_tokens is None
    assert unresolved_scheduler_config.encoder_cache_size is None

    parallel_config = OmniStageParallelConfig(data_parallel_size=3, data_parallel_rank=2)
    assert parallel_config.data_parallel_index == 2

    diffusion_parallel_config = OmniStageDiffusionParallelConfig(data_parallel_size=3, data_parallel_rank=2)
    assert diffusion_parallel_config.data_parallel_index == 2


@pytest.mark.parametrize(
    "config_cls",
    [
        OmniStageLoadConfig,
        OmniStageCacheConfig,
        OmniStageSchedulerConfig,
        OmniStageLoRAConfig,
        OmniStageParallelConfig,
        OmniStageDiffusionParallelConfig,
    ],
)
def test_inherited_sub_configs_are_keyword_only(config_cls):
    assert all(parameter.kind is Parameter.KEYWORD_ONLY for parameter in signature(config_cls).parameters.values())

    with pytest.raises(TypeError):
        config_cls(1)


@pytest.mark.parametrize(
    "config_cls",
    [
        OmniStageLoadConfig,
        OmniStageCacheConfig,
        OmniStageSchedulerConfig,
        OmniStageLoRAConfig,
        OmniStageParallelConfig,
        OmniStageDiffusionParallelConfig,
    ],
)
def test_inherited_sub_configs_remain_msgpack_transport_safe(config_cls):
    config = config_cls()

    uninitialized_fields = [
        config_field.name
        for config_field in fields(config)
        if isinstance(getattr(config, config_field.name), FieldInfo)
    ]
    assert uninitialized_fields == []

    msgspec.msgpack.encode(_serialize_stage_config(config))


def test_structured_llm_stage_registration_payloads_remain_msgpack_transport_safe():
    omni_config = _from_pipeline_key("qwen3_tts")

    for stage_config in omni_config.stage_configs:
        payload = {
            "stage_id": stage_config.stage_id,
            "stage_config": _serialize_stage_config(stage_config),
        }
        msgspec.msgpack.encode(payload)


def test_structured_diffusion_torch_dtype_is_msgpack_transport_safe():
    stage_config = _from_pipeline_key(
        "hunyuan_image3_dit",
        cli_overrides={"dtype": torch.bfloat16},
    ).stage_by_id(0)

    serialized = _serialize_stage_config(stage_config)
    assert serialized["diffusion_config"]["dtype"] == "bfloat16"
    msgspec.msgpack.encode(serialized)


def test_diffusion_parallel_config_fields_cover_legacy_surface():
    legacy_fields = {f.name for f in fields(DiffusionParallelConfig)}
    structured_fields = {f.name for f in fields(OmniStageDiffusionParallelConfig)}
    expected_upstream_fields = {"mask_sp_padding"}
    vllm_parallel_fields = {f.name for f in fields(VllmParallelConfig)}

    assert legacy_fields | expected_upstream_fields <= structured_fields
    assert structured_fields - legacy_fields - expected_upstream_fields - vllm_parallel_fields == set()


@pytest.mark.parametrize(
    ("profile", "expected_tp", "expected_ulysses", "expected_vae_parallel"),
    [
        ("invoker_render_streaming", 1, 8, 1),
        ("invoker_render_streaming_4gpu", 4, 1, 4),
        ("invoker_render_streaming_4gpu_fp8", 4, 1, 4),
    ],
)
def test_invoker_render_deploy_projects_parallelism(profile, expected_tp, expected_ulysses, expected_vae_parallel):
    config = _from_pipeline_key("invoker_render", deploy_config_path=str(_DEPLOY_DIR / f"{profile}.yaml"))
    stage = config.stage_by_id(0)
    assert isinstance(stage, VllmOmniDiffusionStageConfig)

    engine_args = build_engine_args_dict_from_omni_stage_config(stage, "test-model")
    parallel = DiffusionParallelConfig.from_stage_overrides(engine_args)
    assert parallel.tensor_parallel_size == expected_tp
    assert parallel.ulysses_degree == expected_ulysses
    assert parallel.vae_patch_parallel_size == expected_vae_parallel


def test_diffusion_parallel_config_keeps_current_diffusion_parallel_surface():
    cfg = OmniStageDiffusionParallelConfig(
        pipeline_parallel_size=2,
        data_parallel_size=3,
        tensor_parallel_size=4,
        cfg_parallel_size=3,
        mask_sp_padding=True,
    )

    assert cfg.pipeline_parallel_size == 2
    assert cfg.data_parallel_size == 3
    assert cfg.cfg_parallel_size == 3
    assert cfg.mask_sp_padding is True
    assert cfg.world_size == 72


def test_parallel_config_derived_fields_are_not_init_inputs():
    with pytest.raises(ValidationError):
        OmniStageParallelConfig(world_size=4)

    with pytest.raises(ValidationError):
        OmniStageDiffusionParallelConfig(world_size=4)

    with pytest.raises(ValidationError):
        OmniStageDiffusionParallelConfig(sequence_parallel_size=2)


def test_diffusion_parallel_config_matches_diffusion_parallel_world_size_for_vae_patch_parallel():
    cfg = OmniStageDiffusionParallelConfig(
        tensor_parallel_size=2,
        cfg_parallel_size=2,
        vae_patch_parallel_size=4,
    )

    assert cfg.vae_patch_parallel_size == 4
    assert cfg.world_size == 4


def test_diffusion_parallel_config_supports_diffusion_hsdp_auto_sharding():
    cfg = OmniStageDiffusionParallelConfig(
        ulysses_degree=4,
        use_hsdp=True,
        hsdp_shard_size=-1,
        hsdp_replicate_size=2,
    )

    assert cfg.hsdp_shard_size == 2
    assert cfg.world_size == 4


def test_diffusion_parallel_config_supports_hsdp_rank_local_requests():
    cfg = OmniStageDiffusionParallelConfig(
        use_hsdp=True,
        hsdp_data_parallel=True,
        hsdp_shard_size=8,
    )

    assert cfg.world_size == 8
    assert cfg.data_parallel_size == 8
    assert cfg.text_encoder_tp_size == 1


@pytest.mark.parametrize("text_encoder_tp_size", [2, 4, 8])
def test_diffusion_parallel_config_rejects_hsdp_rank_local_requests_with_text_encoder_tp(text_encoder_tp_size):
    with pytest.raises(ValueError, match="hsdp_data_parallel requires text_encoder_tp_size to be 1"):
        OmniStageDiffusionParallelConfig(
            use_hsdp=True,
            hsdp_data_parallel=True,
            hsdp_shard_size=8,
            text_encoder_tp_size=text_encoder_tp_size,
        )


def test_diffusion_parallel_config_supports_hsdp_with_text_encoder_tp():
    cfg = OmniStageDiffusionParallelConfig(
        use_hsdp=True,
        hsdp_shard_size=8,
        text_encoder_tp_size=2,
    )

    assert cfg.world_size == 8
    assert cfg.data_parallel_size == 1
    assert cfg.text_encoder_tp_size == 2


def test_diffusion_parallel_config_rejects_hsdp_rank_local_requests_with_vae_patch_parallel():
    with pytest.raises(ValueError, match="vae_patch_parallel_size to be 1"):
        OmniStageDiffusionParallelConfig(
            use_hsdp=True,
            hsdp_data_parallel=True,
            hsdp_shard_size=8,
            vae_patch_parallel_size=8,
        )


def test_diffusion_parallel_config_rejects_hsdp_with_tp_or_dp():
    with pytest.raises(ValueError, match="not compatible with TP"):
        OmniStageDiffusionParallelConfig(tensor_parallel_size=2, use_hsdp=True, hsdp_shard_size=2)

    with pytest.raises(ValueError, match="not compatible with DP"):
        OmniStageDiffusionParallelConfig(data_parallel_size=2, use_hsdp=True, hsdp_shard_size=2)


@pytest.mark.parametrize("bad", [-2, 0])
def test_diffusion_parallel_config_rejects_invalid_shard_layer_counts(bad):
    """The stage config must not take a value DiffusionParallelConfig later rejects."""
    with pytest.raises(ValueError, match="hsdp_shard_layers"):
        OmniStageDiffusionParallelConfig(hsdp_shard_layers=bad)


def test_diffusion_parallel_config_rejects_shard_layers_without_hsdp():
    with pytest.raises(ValueError, match="requires use_hsdp"):
        OmniStageDiffusionParallelConfig(hsdp_shard_layers=18)


def test_from_pipeline_config_preserves_legacy_pp_dp_for_world_size():
    cfg = _from_pipeline_key("hunyuan_image3_dit").stage_by_id(0).parallel_config

    assert cfg.pipeline_parallel_size == 1
    assert cfg.data_parallel_size == 1
    assert cfg.tensor_parallel_size == 4
    assert cfg.world_size == 4


def test_from_pipeline_config_derives_sequence_parallel_size_from_degrees(tmp_path):
    deploy_path = tmp_path / "dreamzero_derived_parallel.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    parallel_config:",
                "      sequence_parallel_size: 99",
                "      ulysses_degree: 2",
                "      ring_degree: 3",
            ]
        )
    )

    stage = _from_pipeline_key("dreamzero", deploy_config_path=str(deploy_path)).stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.parallel_config.sequence_parallel_size == 6
    assert stage.parallel_config.world_size == 6


def test_from_pipeline_config_derives_sequence_parallel_size_from_allgather_degree(tmp_path):
    deploy_path = tmp_path / "dreamzero_allgather_parallel.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    parallel_config:",
                "      sequence_parallel_size: 99",
                "      allgather_degree: 2",
            ]
        )
    )

    stage = _from_pipeline_key("dreamzero", deploy_config_path=str(deploy_path)).stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.parallel_config.allgather_degree == 2
    assert stage.parallel_config.sequence_parallel_size == 2
    assert stage.parallel_config.world_size == 2


def test_from_pipeline_config_preserves_deployed_ulysses_a2a_backend() -> None:
    pipeline = _resolve_pipeline_or_skip("dreamzero")
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                ulysses_degree=2,
                ulysses_a2a_backend="copy_engine",
            )
        ]
    )

    stage = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy).stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.parallel_config.ulysses_a2a_backend == "copy_engine"


@pytest.mark.parametrize(
    "values, message",
    [
        ({"ulysses_a2a_backend": "nvshmem"}, "ulysses_a2a_backend must be one of"),
    ],
)
def test_diffusion_parallel_config_rejects_invalid_ulysses_a2a_backend(values, message):
    with pytest.raises(ValueError, match=message):
        OmniStageDiffusionParallelConfig(ulysses_degree=2, **values)


def test_diffusion_parallel_config_accepts_four_way_guidance_parallelism():
    cfg = OmniStageDiffusionParallelConfig(cfg_parallel_size=4)

    assert cfg.cfg_parallel_size == 4
    assert cfg.world_size == 4


def test_diffusion_parallel_config_accepts_ulysses_allgather_composition():
    cfg = OmniStageDiffusionParallelConfig(allgather_degree=2, ulysses_degree=2)

    assert cfg.sequence_parallel_size == 4
    assert cfg.world_size == 4


def test_diffusion_parallel_config_rejects_allgather_composed_with_ring():
    with pytest.raises(ValidationError, match="cannot be composed with ring_degree"):
        OmniStageDiffusionParallelConfig(allgather_degree=2, ring_degree=2)


def test_diffusion_parallel_config_derives_sequence_parallel_size_from_all_three_degrees():
    cfg = OmniStageDiffusionParallelConfig(ulysses_degree=2, ring_degree=2, allgather_degree=1)
    assert cfg.sequence_parallel_size == 4

    cfg = OmniStageDiffusionParallelConfig(ulysses_degree=2, allgather_degree=4)
    assert cfg.sequence_parallel_size == 8


def test_stage_realizations_use_stage_specific_parallel_config_types():
    qwen_config = _from_pipeline_key("qwen3_tts")
    ar_stage = qwen_config.stage_by_id(0)
    generation_stage = qwen_config.stage_by_id(1)
    diffusion_stage = _from_pipeline_key("hunyuan_image3_dit").stage_by_id(0)

    assert isinstance(ar_stage, VllmOmniARStageConfig)
    assert type(ar_stage.parallel_config) is OmniStageParallelConfig
    assert not hasattr(ar_stage.parallel_config, "cfg_parallel_size")
    assert not hasattr(ar_stage.parallel_config, "sequence_parallel_size")
    assert not hasattr(ar_stage.parallel_config, "ulysses_degree")

    assert isinstance(generation_stage, VllmOmniGenerationStageConfig)
    assert type(generation_stage.parallel_config) is OmniStageParallelConfig
    assert not hasattr(generation_stage.parallel_config, "cfg_parallel_size")
    assert not hasattr(generation_stage.parallel_config, "sequence_parallel_size")
    assert not hasattr(generation_stage.parallel_config, "ulysses_degree")

    assert isinstance(diffusion_stage, VllmOmniDiffusionStageConfig)
    assert isinstance(diffusion_stage.parallel_config, OmniStageDiffusionParallelConfig)
    assert diffusion_stage.parallel_config.cfg_parallel_size == 1
    assert diffusion_stage.parallel_config.sequence_parallel_size == 1
    assert diffusion_stage.parallel_config.ulysses_degree == 1


def test_from_pipeline_config_preserves_diffusion_parallel_mask_sp_padding(tmp_path):
    deploy_path = tmp_path / "dreamzero_mask_sp_padding.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    parallel_config:",
                "      mask_sp_padding: true",
            ]
        )
    )

    stage = _from_pipeline_key("dreamzero", deploy_config_path=str(deploy_path)).stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.parallel_config.mask_sp_padding is True


def test_from_pipeline_config_routes_regional_compile_dynamic(tmp_path):
    deploy_path = tmp_path / "dreamzero_compile.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    diffusion_compile_granularity: regional",
                "    diffusion_compile_dynamic: false",
            ]
        )
    )

    configured_stage = _from_pipeline_key("dreamzero", deploy_config_path=str(deploy_path)).stage_by_id(0)
    overridden_stage = _from_pipeline_key(
        "dreamzero",
        deploy_config_path=str(deploy_path),
        cli_overrides={
            "diffusion_compile_granularity": "full",
            "diffusion_compile_dynamic": True,
        },
    ).stage_by_id(0)

    assert configured_stage.diffusion_config.diffusion_compile_granularity == "regional"
    assert configured_stage.diffusion_config.diffusion_compile_dynamic is False
    assert overridden_stage.diffusion_config.diffusion_compile_granularity == "full"
    assert overridden_stage.diffusion_config.diffusion_compile_dynamic is True


def test_structured_diffusion_config_rejects_non_boolean_compile_dynamic():
    with pytest.raises(ValidationError, match="diffusion_compile_dynamic"):
        omni_config_module._DiffusionConfigProjection(diffusion_compile_dynamic="false")


def test_from_pipeline_config_routes_ltx2_conv_vae_extra(tmp_path):
    deploy_path = tmp_path / "dreamzero_ltx2_extras.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    extras:",
                "      ltx2_use_conv_vae: true",
            ]
        )
    )

    stage = _from_pipeline_key("dreamzero", deploy_config_path=str(deploy_path)).stage_by_id(0)

    assert stage.diffusion_config.extras["ltx2_use_conv_vae"] is True


def test_stage_override_routes_ltx2_conv_vae_extra():
    stage = _from_pipeline_key(
        "dreamzero",
        cli_overrides={"stage_0_extras": {"ltx2_use_conv_vae": True}},
    ).stage_by_id(0)

    assert stage.diffusion_config.extras["ltx2_use_conv_vae"] is True


def test_structured_diffusion_config_rejects_invalid_compile_granularity():
    with pytest.raises(ValidationError, match="diffusion_compile_granularity"):
        omni_config_module._DiffusionConfigProjection(diffusion_compile_granularity="block")


def test_from_pipeline_config_matches_stage_config_to_omegaconf_behavior_for_representative_stage():
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    legacy_stage = merge_pipeline_deploy(pipeline, _load_default_deploy(pipeline))[0]
    omega_stage = legacy_stage.to_omegaconf()
    omni_stage = _from_pipeline_key("qwen3_tts").stage_by_id(legacy_stage.stage_id)

    assert omega_stage.stage_id == omni_stage.stage_id
    assert omega_stage.stage_type == omni_stage.stage_type.value
    assert omega_stage.engine_input_source == omni_stage.input_sources
    assert omega_stage.final_output == omni_stage.final_output
    assert omega_stage.final_output_type == omni_stage.final_output_type
    assert omega_stage.is_comprehension == omni_stage.is_comprehension
    assert omega_stage.engine_args.model_stage == omni_stage.model_stage
    assert omega_stage.engine_args.worker_type == omni_stage.worker_type
    assert omega_stage.engine_args.scheduler_cls == omni_stage.scheduler_cls
    assert omega_stage.runtime.process is True
    assert omega_stage.runtime.requires_multimodal_data == omni_stage.requires_multimodal_data


def test_from_pipeline_config_uses_hf_config_for_callable_resolver():
    hf_config = Qwen3OmniMoeConfig()
    hf_config.enable_audio_output = False

    omni_config = _from_pipeline_key("qwen3_omni_moe", hf_config=hf_config)

    assert omni_config.pipeline_config.model_type == "qwen3_omni_moe_thinker_only"
    assert len(omni_config.stage_configs) == 1
    assert omni_config.orchestrator_config.deploy_config_path is None

    thinker = omni_config.stage_configs[0]
    assert thinker.model_stage == "thinker"
    assert thinker.model_config.default_sampling_params == {"detokenize": True}


def test_from_pipeline_config_accepts_pre_resolved_pipeline():
    resolved_pipeline = PipelineConfig(
        model_type="callable_resolved_variant",
        stages=(StagePipelineConfig(stage_id=0, model_stage="a", final_output=True),),
    )

    omni_config = VllmOmniConfig.from_pipeline_config(resolved_pipeline)

    assert omni_config.pipeline_config is resolved_pipeline


def test_from_pipeline_config_prefers_loaded_user_deploy_config(monkeypatch):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    user_deploy_config = DeployConfig(
        stages=[StageDeployConfig(stage_id=0, max_num_seqs=7)],
    )
    monkeypatch.setattr(
        omni_config_module,
        "load_deploy_config",
        lambda _path: pytest.fail("default deploy config should not be loaded"),
    )

    omni_config = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=user_deploy_config,
    )

    assert omni_config.stage_by_id(0).scheduler_config.max_num_seqs == 7


def test_from_pipeline_config_default_deploy_name_ignores_cwd(monkeypatch, tmp_path):
    default_name = "pipeline_default.yaml"
    (tmp_path / default_name).write_text("stages: []\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    pipeline = PipelineConfig(
        model_type="pipeline_with_default",
        default_deploy_config_name=default_name,
        stages=(StagePipelineConfig(stage_id=0, model_stage="a", final_output=True),),
    )
    loaded_paths = []

    def _load_deploy_config(path):
        loaded_paths.append(Path(path))
        return DeployConfig()

    monkeypatch.setattr(omni_config_module, "load_deploy_config", _load_deploy_config)

    omni_config = VllmOmniConfig.from_pipeline_config(pipeline)

    assert omni_config.orchestrator_config.deploy_config_path == str(_DEPLOY_DIR / default_name)
    assert loaded_paths == [_DEPLOY_DIR / default_name]


def test_from_pipeline_config_uses_resolved_deploy_pipeline():
    deploy_path = get_deploy_config_path("aura_omni.yaml")
    pipeline = _resolve_pipeline_or_skip("aura_omni")

    omni_config = VllmOmniConfig.from_pipeline_config(
        pipeline,
        deploy_config_path=str(deploy_path),
    )

    assert omni_config.pipeline_config.model_type == "aura_omni"
    assert [stage.model_stage for stage in omni_config.stage_configs] == [
        "asr",
        "aura",
        "qwen3_tts",
        "code2wav",
    ]


def test_from_pipeline_config_matches_to_omegaconf_diffusion_parallel_config():
    pipeline = _resolve_pipeline_or_skip("hunyuan_image3_dit")
    legacy_stage = merge_pipeline_deploy(pipeline, _load_default_deploy(pipeline))[0]
    omega_stage = legacy_stage.to_omegaconf()
    omni_stage = _from_pipeline_key("hunyuan_image3_dit").stage_by_id(legacy_stage.stage_id)

    assert (
        omega_stage.engine_args.parallel_config.pipeline_parallel_size
        == omni_stage.parallel_config.pipeline_parallel_size
    )
    assert omega_stage.engine_args.parallel_config.data_parallel_size == omni_stage.parallel_config.data_parallel_size
    assert (
        omega_stage.engine_args.parallel_config.tensor_parallel_size == omni_stage.parallel_config.tensor_parallel_size
    )
    assert (
        omega_stage.engine_args.parallel_config.sequence_parallel_size
        == omni_stage.parallel_config.sequence_parallel_size
    )
    assert omega_stage.engine_args.parallel_config.cfg_parallel_size == omni_stage.parallel_config.cfg_parallel_size
    assert (
        omega_stage.engine_args.parallel_config.vae_patch_parallel_size
        == omni_stage.parallel_config.vae_patch_parallel_size
    )


def test_from_pipeline_config_matches_build_engine_args_dict_behavior_for_representative_stage(monkeypatch):
    from vllm_omni.engine import stage_init_utils

    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda engine_args: None)
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    legacy_stage = merge_pipeline_deploy(pipeline, _load_default_deploy(pipeline))[0]
    omega_stage = legacy_stage.to_omegaconf()
    legacy_engine_args = build_legacy_engine_args_dict(
        omega_stage,
        model="/tmp/qwen3-tts",
        stage_connector_spec={"name": "SharedMemoryConnector", "extra": {}},
    )
    omni_stage = _from_pipeline_key("qwen3_tts").stage_by_id(legacy_stage.stage_id)

    assert legacy_engine_args["model"] == "/tmp/qwen3-tts"
    assert legacy_engine_args["stage_id"] == omni_stage.stage_id
    assert legacy_engine_args["model_stage"] == omni_stage.model_stage
    assert legacy_engine_args["worker_type"] == omni_stage.worker_type
    assert legacy_engine_args["scheduler_cls"] == omni_stage.scheduler_cls
    assert legacy_engine_args["stage_connector_spec"] == {"name": "SharedMemoryConnector", "extra": {}}
    assert legacy_engine_args["has_sampling_extra_args"] == bool(
        (omni_stage.model_config.default_sampling_params or {}).get("extra_args")
    )
    assert omni_stage.model_config.has_sampling_extra_args == legacy_engine_args["has_sampling_extra_args"]


def test_from_pipeline_config_derives_has_sampling_extra_args_from_stage_defaults():
    stage = _from_pipeline_key("voxtral_tts").stage_by_id(0)

    assert (stage.model_config.default_sampling_params or {}).get("extra_args")
    assert stage.model_config.has_sampling_extra_args is True


def test_diffusion_config_preserves_existing_coercion_hooks():
    import torch

    from vllm_omni.diffusion.data import AttentionConfig, DiffusionCacheConfig

    cfg = omni_config_module._DiffusionConfigProjection(
        dtype="float32",
        cache_config={"rel_l1_thresh": 0.3},
        diffusion_attention_config={"default": "flash_attn"},
        diffusion_kv_cache_skip_steps="0-2,4",
        diffusion_kv_cache_skip_layers=[1, 3],
    )

    assert cfg.dtype is torch.float32
    assert isinstance(cfg.cache_config, DiffusionCacheConfig)
    assert isinstance(cfg.diffusion_attention_config, AttentionConfig)
    assert cfg.diffusion_attention_config.default.backend == "flash_attn"
    assert cfg.diffusion_kv_cache_skip_step_indices == {0, 1, 2, 4}
    assert cfg.diffusion_kv_cache_skip_layer_indices == {1, 3}
    assert cfg.max_cpu_loras == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_diffusion_projection_retains_prefix_caching(enabled):
    projection = omni_config_module._DiffusionConfigProjection
    assert projection.from_kwargs().enable_prefix_caching is False
    config = projection.from_kwargs(
        diffusion_kv_mode="paged_scheduler",
        diffusion_kv_max_rows_per_request=2,
        enable_prefix_caching=enabled,
    )
    assert config.enable_prefix_caching is enabled


@pytest.mark.parametrize(
    "pipeline_value,stage_value,cli_value,expected",
    [
        (None, None, None, False),
        (True, None, None, True),
        (False, True, None, True),
        (True, False, None, False),
        (None, None, True, True),
        (True, True, False, False),
        (False, False, True, True),
    ],
)
def test_diffusion_prefix_caching_precedence_and_transport(
    tmp_path,
    pipeline_value,
    stage_value,
    cli_value,
    expected,
):
    import yaml

    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    stage_deploy = {
        "stage_id": 0,
        "diffusion_kv_mode": "paged_scheduler",
        "diffusion_kv_max_rows_per_request": 2,
    }
    deploy = {"pipeline": "hunyuan_image3_dit", "async_chunk": False, "stages": [stage_deploy]}
    if pipeline_value is not None:
        deploy["enable_prefix_caching"] = pipeline_value
    if stage_value is not None:
        stage_deploy["enable_prefix_caching"] = stage_value
    deploy_path = tmp_path / "prefix.yaml"
    deploy_path.write_text(yaml.safe_dump(deploy))
    cli = {} if cli_value is None else {"stage_0_enable_prefix_caching": cli_value}
    stage = _from_pipeline_key(
        "hunyuan_image3_dit",
        deploy_config_path=str(deploy_path),
        cli_overrides=cli,
    ).stage_by_id(0)

    assert bool(stage.cache_config.enable_prefix_caching) is expected
    assert stage.diffusion_config.enable_prefix_caching is expected
    assert _project_omni_stage_engine_args(stage)["enable_prefix_caching"] is expected
    serialized = _serialize_stage_config(stage)
    restored = omni_config_module._DiffusionConfigProjection.from_kwargs(**serialized["diffusion_config"])
    assert restored.enable_prefix_caching is expected


def test_diffusion_config_from_kwargs_reuses_legacy_normalization(monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setenv("DIFFUSION_CACHE_BACKEND", "TEA_CACHE")
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)

    with pytest.warns(FutureWarning):
        cfg = omni_config_module._DiffusionConfigProjection.from_kwargs(
            diffusion_attention_backend="flash_attn",
            fa_deterministic=True,
            kv_cache_dtype="fp8",
            kv_cache_skip_steps="0-1",
            kv_cache_skip_layers=[2],
            static_lora_scale=0.25,
            diffusion_kv_mode="paged_scheduler",
            diffusion_kv_max_rows_per_request=2,
            diffusers_load_kwargs=None,
            diffusers_call_kwargs=None,
        )

    assert cfg.diffusion_attention_config.default.backend == "flash_attn"
    assert cfg.fa_deterministic is True
    assert cfg.diffusion_kv_cache_dtype == "fp8"
    assert cfg.diffusion_kv_cache_skip_step_indices == {0, 1}
    assert cfg.diffusion_kv_cache_skip_layer_indices == {2}
    assert cfg.lora_scale == 0.25
    assert cfg.cache_backend == "tea_cache"
    assert cfg.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER
    assert cfg.diffusers_load_kwargs == {}
    assert cfg.diffusers_call_kwargs == {}


def test_diffusion_config_none_values_preserve_dataclass_defaults():
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    normalized = OmniDiffusionConfig.normalize_init_kwargs(
        {
            "lora_scale": None,
            "enable_sleep_mode": None,
            "diffusers_load_kwargs": None,
        }
    )

    assert "lora_scale" not in normalized
    assert "enable_sleep_mode" not in normalized
    assert normalized["diffusers_load_kwargs"] == {}

    config = OmniDiffusionConfig.from_kwargs(
        lora_scale=None,
        enable_sleep_mode=None,
    )
    assert config.lora_scale == 1.0
    assert config.enable_sleep_mode is False


def test_from_pipeline_config_normalizes_diffusion_config_aliases_from_engine_args(tmp_path, monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    deploy_path = tmp_path / "dreamzero_diffusion_aliases.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    diffusion_attention_backend: flash_attn",
                "    fa_deterministic: true",
                "    diffusion_kv_mode: paged_scheduler",
                "    diffusion_kv_max_rows_per_request: 2",
                "    kv_transfer_config:",
                "      kv_connector: MooncakeConnector",
                "      kv_role: kv_consumer",
                "      engine_id: dit-engine-1",
            ]
        )
    )

    with pytest.warns(FutureWarning):
        stage = _from_pipeline_key(
            "dreamzero",
            deploy_config_path=str(deploy_path),
        ).stage_by_id(0)

    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.diffusion_attention_config.default.backend == "flash_attn"
    assert stage.diffusion_config.fa_deterministic is True
    assert stage.diffusion_config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER
    assert stage.diffusion_config.diffusion_kv_max_rows_per_request == 2
    assert stage.diffusion_config.kv_transfer_config.engine_id == "dit-engine-1"

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    engine_args = build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))
    diffusion_kwargs = omni_config_module.extract_diffusion_stage_config_kwargs(
        engine_args, stage_id=stage.stage_id, include_engine_adapter_metadata=True
    )
    od_config = OmniDiffusionConfig.from_kwargs(**diffusion_kwargs)
    assert od_config.kv_transfer_config.engine_id == "dit-engine-1"


def test_from_pipeline_config_forwards_fastvideo_vsa_topk(tmp_path, monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    deploy_path = tmp_path / "dreamzero_fastvideo_vsa.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    diffusion_attention_backend: FASTVIDEO_VSA",
                "    fastvideo_vsa_topk: 96",
            ]
        )
    )

    stage = _from_pipeline_key(
        "dreamzero",
        deploy_config_path=str(deploy_path),
    ).stage_by_id(0)

    attention_config = stage.diffusion_config.diffusion_attention_config
    assert attention_config.default is not None
    assert attention_config.default.backend == "FASTVIDEO_VSA"
    assert attention_config.default.fastvideo_vsa_topk == 96


def test_from_pipeline_config_rejects_reserved_diffusion_kv_mode(tmp_path):
    deploy_path = tmp_path / "dreamzero_reserved_diffusion_kv.yaml"
    deploy_path.write_text(
        "\n".join(
            [
                "pipeline: dreamzero",
                "async_chunk: false",
                "stages:",
                "  - stage_id: 0",
                "    diffusion_kv_mode: paged_worker_local",
            ]
        )
    )

    with pytest.raises(ValueError, match="reserved but not implemented"):
        _from_pipeline_key(
            "dreamzero",
            deploy_config_path=str(deploy_path),
        )


@pytest.mark.parametrize("source", ["default", "topology", "deploy", "stage-cli"])
@pytest.mark.parametrize("key_container", [list, tuple])
def test_diffusion_stage_payload_keys_roundtrip(source, key_container, tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    topology_keys = {
        "stage_input_payload_keys": ("conditioning", "metadata"),
        "stage_input_optional_payload_keys": ("metadata",),
        "stage_output_payload_keys": ("latents",),
    }
    override_keys = {
        "stage_input_payload_keys": (),
        "stage_input_optional_payload_keys": (),
        "stage_output_payload_keys": ("audio", "video"),
    }
    pipeline = _resolve_pipeline_or_skip("dreamzero")
    topology = pipeline.get_stage(0)
    if source != "default":
        topology = replace(topology, **topology_keys)
    pipeline = replace(pipeline, stages=(topology,))
    deploy = _load_default_deploy(pipeline)
    cli_overrides = {}
    if source == "deploy":
        deploy = replace(deploy, stages=[StageDeployConfig(stage_id=0, engine_extras=override_keys)])
    elif source == "stage-cli":
        cli_overrides = {f"stage_0_{name}": value for name, value in override_keys.items()}

    stage = VllmOmniConfig.from_pipeline_config(
        pipeline, user_deploy_config=deploy, cli_overrides=cli_overrides
    ).stage_by_id(0)
    expected = topology_keys if source == "topology" else override_keys
    if source == "default":
        expected = dict.fromkeys(topology_keys, ())
    legacy_stage = merge_pipeline_deploy(pipeline, deploy)[0]
    legacy_args = {**legacy_stage.yaml_engine_args, **(override_keys if source == "stage-cli" else {})}
    restored_stage = ForkingPickler.loads(ForkingPickler.dumps(stage))
    engine_args = build_engine_args_dict_from_omni_stage_config(restored_stage, model=str(tmp_path))
    diffusion_kwargs = omni_config_module.extract_diffusion_stage_config_kwargs(
        engine_args, stage_id=restored_stage.stage_id, include_engine_adapter_metadata=True
    )
    for name in topology_keys:
        diffusion_kwargs[name] = key_container(diffusion_kwargs[name])
    od_config = OmniDiffusionConfig.from_kwargs(**diffusion_kwargs)

    for name, keys in expected.items():
        assert legacy_args.get(name, ()) == keys
        assert getattr(stage.diffusion_config, name) == keys
        assert engine_args[name] == keys
        assert getattr(od_config, name) == keys
    for name in topology_keys:
        assert getattr(topology, name) == (() if source == "default" else topology_keys[name])


@pytest.mark.parametrize("pipeline_key", ["wan2_2_eg", "wan2_2_egd"])
def test_wan_stage_roles_survive_structured_runtime_projection(pipeline_key, tmp_path):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    pipeline = _resolve_pipeline_or_skip(pipeline_key)
    config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=_load_default_deploy(pipeline))
    for topology in pipeline.stages:
        stage = ForkingPickler.loads(ForkingPickler.dumps(config.stage_by_id(topology.stage_id)))
        assert stage.diffusion_config.stage_role == topology.stage_role.value
        engine_args = build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))
        kwargs = omni_config_module.extract_diffusion_stage_config_kwargs(
            engine_args, stage_id=stage.stage_id, include_engine_adapter_metadata=True
        )
        runtime = OmniDiffusionConfig.from_kwargs(**kwargs)
        assert runtime.stage_role == topology.stage_role.value
        assert runtime.stage_input_optional_payload_keys == topology.stage_input_optional_payload_keys


@pytest.mark.parametrize("name", ["weight_sharing", "ray_worker_env"])
def test_diffusion_config_rejects_worker_only_fields(name):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    with pytest.raises(ValueError, match=f"Unknown diffusion config field.*{name}"):
        OmniDiffusionConfig.from_kwargs(**{name: {}})


def test_diffusion_config_field_classification_covers_current_fields():
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    classified_fields = (
        omni_config_module._DIFFUSION_SHARED_CONFIG_FIELDS
        | omni_config_module._DIFFUSION_RUNTIME_CONFIG_FIELDS
        | omni_config_module._DIFFUSION_ONLY_CONFIG_FIELDS
    )

    assert classified_fields == {f.name for f in fields(omni_config_module._DiffusionConfigProjection)}
    assert {f.name for f in fields(OmniDiffusionConfig)} <= (
        classified_fields
        | omni_config_module._DIFFUSION_MOVED_SHARED_FIELDS
        | omni_config_module._DIFFUSION_INTERNAL_FIELDS
    )
    assert {
        "enable_prompt_embed_cache",
        "enable_session_state_manager",
        "prompt_embed_cache_size",
        "diffusion_kv_cache_dtype",
        "diffusion_kv_mode",
        "diffusion_kv_max_rows_per_request",
        "stage_input_payload_keys",
        "stage_output_payload_keys",
    } <= omni_config_module._DIFFUSION_ONLY_CONFIG_FIELDS
    assert {
        "revision",
        "trust_remote_code",
        "distributed_executor_backend",
    } <= omni_config_module._DIFFUSION_SHARED_CONFIG_FIELDS
    assert "prompt_file_path" in omni_config_module._DIFFUSION_RUNTIME_CONFIG_FIELDS


def test_diffusion_config_projection_keeps_mapping_quantization_config_serializable():
    quantization_config = {
        "method": "example_quant",
        "weights": "weights.bin",
    }

    cfg = omni_config_module._DiffusionConfigProjection.from_kwargs(quantization_config=quantization_config)

    assert cfg.quantization_config == quantization_config


def test_diffusion_quantization_mapping_reaches_terminal_config(monkeypatch):
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    quantization_config = {"method": "int8", "activation_scheme": "dynamic"}
    cfg = omni_config_module._DiffusionConfigProjection.from_kwargs(
        quantization_config=quantization_config,
    )

    # Exercise the terminal construction performed by the future typed startup
    # path without probing ports or loading remote model metadata.
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda _self: 29500)
    monkeypatch.setattr(OmniDiffusionConfig, "enrich_config", lambda _self: None)
    cfg.enrich_config()

    assert cfg.quantization_config is not None
    assert cfg.quantization_config.get_name() == "int8"


def test_video_output_transport_mapping_is_normalized() -> None:
    from vllm_omni.diffusion.data import VideoOutputTransportConfig

    cfg = omni_config_module._DiffusionConfigProjection(
        video_output_transport={"enable_device_postprocess": True},
    )

    assert isinstance(cfg.video_output_transport, VideoOutputTransportConfig)
    assert cfg.video_output_transport.enable_device_postprocess is True


def test_omni_diffusion_config_normalizes_video_output_transport_mapping() -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig, VideoOutputTransportConfig

    cfg = OmniDiffusionConfig(
        model=None,
        video_output_transport={"enable_device_postprocess": True},
    )

    assert isinstance(cfg.video_output_transport, VideoOutputTransportConfig)
    assert cfg.video_output_transport.enable_device_postprocess is True


def test_video_output_transport_rejects_non_boolean_flag() -> None:
    from vllm_omni.diffusion.data import VideoOutputTransportConfig

    with pytest.raises(TypeError, match="enable_device_postprocess must be a bool"):
        VideoOutputTransportConfig(enable_device_postprocess="true")  # type: ignore[arg-type]


def test_video_output_transport_survives_stage_override_filtering() -> None:
    from vllm_omni.config.stage_config import build_stage_runtime_overrides, deploy_runtime_override_keys

    transport = {"enable_device_postprocess": True}
    overrides = build_stage_runtime_overrides(0, {"video_output_transport": transport})

    assert "video_output_transport" in deploy_runtime_override_keys()
    assert overrides["video_output_transport"] == transport


def test_video_output_transport_reaches_default_diffusion_stage() -> None:
    transport = {"enable_device_postprocess": True}
    stages = StageConfigFactory.create_default_diffusion(
        {
            "model": "unused",
            "model_class_name": "UnknownPipeline",
            "video_output_transport": transport,
        }
    )

    assert stages[0]["engine_args"]["video_output_transport"] == transport


def test_compact_offload_config_reaches_terminal_config(monkeypatch):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload_strategy

    compact_config = {
        "mode": "layer",
        "components": ["dit", "text_encoder"],
        "layer_options": {
            "dit": {"weight_transfer": "rank-local", "resident_layers": 12},
            "text_encoder": {"weight_transfer": "allgather"},
        },
    }
    cfg = omni_config_module._DiffusionConfigProjection.from_kwargs(
        diffusion_offload_config=compact_config,
    )

    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda _self: 29500)
    monkeypatch.setattr(OmniDiffusionConfig, "enrich_config", lambda _self: None)
    cfg.enrich_config()

    assert cfg.diffusion_offload_config == compact_config
    assert cfg.extras == {}
    assert resolve_offload_strategy(cfg) is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    restored = ForkingPickler.loads(ForkingPickler.dumps(cfg))
    assert resolve_offload_strategy(restored) is OffloadStrategy.DISTRIBUTED_LAYER_WISE


def test_global_diffusion_offload_config_targets_only_diffusion_stages():
    compact_config = {"mode": "layer", "components": ["dit"]}

    config = _from_pipeline_key(
        "minimax_h3_disaggregated",
        cli_overrides={"diffusion_offload_config": compact_config},
    )

    assert not hasattr(config.stage_by_id(0), "diffusion_config")
    assert config.stage_by_id(1).diffusion_config.diffusion_offload_config == compact_config


def test_explicit_llm_stage_diffusion_offload_override_is_rejected():
    with pytest.raises(ValueError, match="no structured config owner: diffusion_offload_config"):
        _from_pipeline_key(
            "minimax_h3_disaggregated",
            cli_overrides={
                "stage_0_diffusion_offload_config": {"mode": "layer", "components": ["dit"]},
            },
        )


def test_compact_offload_config_is_validated_during_projection():
    with pytest.raises(ValueError, match="Unknown diffusion offload mode"):
        omni_config_module._DiffusionConfigProjection.from_kwargs(
            diffusion_offload_config={
                "mode": "layerwise",
                "components": ["dit"],
            }
        )


def test_dlo_chunk_size_survives_cli_and_deploy_into_structured_config():
    cli_config = _from_pipeline_key("hunyuan_image3_dit", cli_overrides={"dlo_chunk_size_mb": 32})
    assert cli_config.stage_by_id(0).diffusion_config.dlo_chunk_size_mb == 32

    pipeline = _resolve_pipeline_or_skip("hunyuan_image3_dit")
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0, dlo_chunk_size_mb=128)])
    deploy_config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    assert deploy_config.stage_by_id(0).diffusion_config.dlo_chunk_size_mb == 128


@pytest.mark.parametrize("chunk_size_mb", [0, -1])
def test_dlo_chunk_size_rejects_non_positive_values(chunk_size_mb):
    with pytest.raises(ValidationError):
        omni_config_module._DiffusionConfigProjection(dlo_chunk_size_mb=chunk_size_mb)
    with pytest.raises(ValueError, match="dlo_chunk_size_mb must be a positive integer"):
        OmniDiffusionConfig(dlo_chunk_size_mb=chunk_size_mb)


def test_dlo_chunk_size_accepts_reference_kv_config():
    config = OmniDiffusionConfig(dlo_chunk_size_mb=32, kv_offload_config={"mode": "on"})

    assert config.dlo_chunk_size_mb == 32
    assert config.kv_offload_config == {"mode": "on"}


def test_mh_moe_prefetch_overlap_layers_survives_cli_and_deploy_into_structured_config():
    cli_config = _from_pipeline_key("hunyuan_image3_dit", cli_overrides={"mh_moe_prefetch_overlap_layers": 1})
    assert cli_config.stage_by_id(0).diffusion_config.mh_moe_prefetch_overlap_layers == 1

    pipeline = _resolve_pipeline_or_skip("hunyuan_image3_dit")
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0, mh_moe_prefetch_overlap_layers=1)])
    deploy_config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    assert deploy_config.stage_by_id(0).diffusion_config.mh_moe_prefetch_overlap_layers == 1


@pytest.mark.parametrize("overlap_layers", [True, "1", 1.0])
def test_mh_moe_prefetch_overlap_layers_projection_rejects_non_integers(overlap_layers):
    with pytest.raises(ValidationError):
        omni_config_module._DiffusionConfigProjection(mh_moe_prefetch_overlap_layers=overlap_layers)


@pytest.mark.parametrize("overlap_layers", [2, -1, True, "1"])
def test_mh_moe_prefetch_overlap_layers_rejects_values_other_than_0_or_1(overlap_layers):
    with pytest.raises(ValueError, match="mh_moe_prefetch_overlap_layers must be one of"):
        OmniDiffusionConfig(mh_moe_prefetch_overlap_layers=overlap_layers)


def test_mh_moe_prefetch_overlap_layers_defaults_to_zero():
    assert OmniDiffusionConfig().mh_moe_prefetch_overlap_layers == 0
    assert OmniDiffusionConfig(mh_moe_prefetch_overlap_layers=1).mh_moe_prefetch_overlap_layers == 1


@pytest.mark.parametrize(
    "chunk_size_mb,kv_config,error",
    [
        (0, {"mode": "on"}, "dlo_chunk_size_mb must be a positive integer"),
        (True, {"mode": "on"}, "dlo_chunk_size_mb must be a positive integer"),
        (32, {"mode": "off"}, "kv_offload_config.mode must be on"),
        (32, {"mode": "on", "kv_refresh_interval": -1}, "kv_refresh_interval must be an integer"),
        (32, {"mode": "on", "kv_host_quantization": "unknown"}, "kv_host_quantization must be"),
    ],
)
def test_dlo_and_reference_kv_config_reject_invalid_settings(chunk_size_mb, kv_config, error):
    with pytest.raises(ValueError, match=error):
        OmniDiffusionConfig(dlo_chunk_size_mb=chunk_size_mb, kv_offload_config=kv_config)


@pytest.mark.parametrize("pipeline_async", [True, False])
@pytest.mark.parametrize("stage_async", [None, False, True])
def test_stage_async_chunk_opt_out_matches_legacy_config(pipeline_async, stage_async):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    deploy = DeployConfig(
        async_chunk=pipeline_async,
        stages=[StageDeployConfig(stage_id=i, async_chunk=stage_async) for i in (0, 1)],
    )
    config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    legacy = merge_pipeline_deploy(pipeline, deploy)
    expected = pipeline_async and stage_async is not False
    assert config.stage_by_id(0).connector_config.async_chunk is expected
    assert config.stage_by_id(1).connector_config.async_chunk is expected
    assert legacy[1].yaml_engine_args["async_chunk"] is expected
    assert config.stage_by_id(1).custom_process_input_func == legacy[1].custom_process_input_func
    if not expected:
        assert config.stage_by_id(1).custom_process_input_func.endswith("talker2code2wav_token_only")


@pytest.mark.parametrize("disabled_stage", [0, 1])
@pytest.mark.parametrize("builder", [merge_pipeline_deploy, VllmOmniConfig.from_pipeline_config])
def test_async_chunk_rejects_mismatched_connector_edge(disabled_stage, builder):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    deploy = DeployConfig(
        async_chunk=True,
        stages=[StageDeployConfig(stage_id=disabled_stage, async_chunk=False)],
    )
    with pytest.raises(ValueError, match="incompatible async_chunk settings on connector edge 0 -> 1"):
        if builder is merge_pipeline_deploy:
            builder(pipeline, deploy)
        else:
            builder(pipeline, user_deploy_config=deploy)


@pytest.mark.parametrize("scope", ["pipeline", "stage"])
@pytest.mark.parametrize("from_yaml", [False, True])
@pytest.mark.parametrize("builder", [merge_pipeline_deploy, VllmOmniConfig.from_pipeline_config])
def test_async_chunk_rejects_quoted_false_before_selecting_processors(tmp_path, scope, from_yaml, builder):
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    if from_yaml:
        path = tmp_path / "quoted_false.yaml"
        path.write_text(
            'async_chunk: "false"\n' if scope == "pipeline" else 'stages:\n  - stage_id: 0\n    async_chunk: "false"\n'
        )
        deploy = load_deploy_config(path)
    elif scope == "pipeline":
        deploy = DeployConfig(async_chunk="false")
    else:
        deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0, async_chunk="false")])
    with pytest.raises(ValueError, match="async_chunk must be a boolean"):
        if builder is merge_pipeline_deploy:
            builder(pipeline, deploy)
        else:
            builder(pipeline, user_deploy_config=deploy)


@pytest.mark.parametrize("explicit", [False, True])
def test_diffusion_quantization_origin_survives_projection_and_transport(monkeypatch, explicit):
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.quantization import build_quant_config

    checkpoint = TransformerConfig.from_dict(
        {
            "quantization_config": {
                "quant_method": "mxfp4",
                "is_checkpoint_mxfp4_serialized": True,
                "w4a8_fallback_steps": [37],
            }
        }
    )
    requested = build_quant_config("mxfp4", w4a8_fallback_steps=[]) if explicit else None
    cfg = omni_config_module._DiffusionConfigProjection.from_kwargs(
        tf_model_config=checkpoint,
        quantization_config=requested,
    )
    assert cfg.quantization_config_is_auto_detected is not explicit
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda _self: 29500)
    monkeypatch.setattr(OmniDiffusionConfig, "enrich_config", lambda self: self.set_tf_model_config(checkpoint))
    cfg.enrich_config()
    restored = ForkingPickler.loads(ForkingPickler.dumps(cfg))
    assert restored.quantization_config_is_auto_detected is not explicit
    assert restored.quantization_config.w4a8_fallback_steps == ([] if explicit else [37])


@pytest.mark.parametrize(
    "factory",
    [
        omni_config_module._DiffusionConfigProjection.from_kwargs,
        pytest.param(
            lambda **kwargs: __import__(
                "vllm_omni.diffusion.data",
                fromlist=["OmniDiffusionConfig"],
            ).OmniDiffusionConfig.from_kwargs(**kwargs),
            id="runtime-config",
        ),
    ],
)
def test_diffusion_config_entrypoints_reject_unknown_none(factory):
    with pytest.raises((ValueError, ValidationError), match="enable_sleep_mod"):
        factory(enable_sleep_mod=None)


def test_direct_diffusion_aliases_promote_none_and_reject_real_conflicts(monkeypatch):
    from vllm_omni.diffusion import data as diffusion_data
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    monkeypatch.setattr(diffusion_data, "build_quant_config", lambda config: config)
    with pytest.warns(FutureWarning) as warnings:
        config = OmniDiffusionConfig.from_kwargs(
            quantization={"method": "example"},
            quantization_config=None,
            kv_cache_dtype="fp8",
            diffusion_kv_cache_dtype=None,
            enable_sleep_mode=False,
            request_batch_max_wait_ms=0.0,
        )

    warning_messages = [str(warning.message) for warning in warnings]
    assert any("quantization" in message for message in warning_messages)
    assert any("kv_cache_dtype" in message for message in warning_messages)
    assert config.quantization_config == {"method": "example"}
    assert config.diffusion_kv_cache_dtype == "fp8"
    assert config.enable_sleep_mode is False
    assert config.request_batch_max_wait_ms == 0.0
    with pytest.raises(ValueError, match=r"quantization.*quantization_config"):
        OmniDiffusionConfig.from_kwargs(quantization="fp8", quantization_config={"method": "example"})


def test_structured_diffusion_stage_rejects_unknown_engine_extra():
    with pytest.raises(ValueError, match=r"stage 0.*enable_sleep_mod"):
        _build_single_diffusion_config(engine_extras={"enable_sleep_mod": None})

    with pytest.raises(ValueError, match=r"stage 0.*enable_sleep_mod"):
        _build_single_diffusion_config(cli_overrides={"enable_sleep_mod": None})

    with pytest.raises(ValueError, match=r"stage 0.*enable_sleep_mod"):
        _build_single_diffusion_config(cli_overrides={"stage_0_enable_sleep_mod": None})

    with pytest.raises(ValueError, match=r"no structured config owner: parallel_config\.unknown_field"):
        _build_single_diffusion_config(engine_extras={"parallel_config": {"unknown_field": 1}})


def test_structured_diffusion_stage_keeps_shared_globals_outside_diffusion():
    with warnings.catch_warnings(record=True) as caught:
        stage = _build_single_diffusion_config(
            cli_overrides={"kv_cache_dtype": "fp8", "seed": 7},
        ).stage_by_id(0)

    assert stage.diffusion_config.diffusion_kv_cache_dtype is None
    assert not any(issubclass(warning.category, FutureWarning) for warning in caught)


@pytest.mark.parametrize(
    ("field_name", "config_kwargs"),
    [
        ("seed", {"cli_overrides": {"stage_0_seed": None}}),
        ("kv_cache_dtype", {"engine_extras": {"kv_cache_dtype": "fp8"}}),
    ],
)
def test_structured_diffusion_stage_rejects_explicit_shared_engine_field(field_name, config_kwargs):
    with pytest.raises(ValueError, match=rf"stage 0.*{field_name}"):
        _build_single_diffusion_config(**config_kwargs)


def test_mps_is_explicit_only_in_experimental_single_gpu_profile():
    assert not load_deploy_config(_DEPLOY_DIR / "qwen3_tts.yaml").cuda_mps
    deploy = load_deploy_config(_DEPLOY_DIR / "qwen3_tts_high_concurrency_single_gpu.yaml")
    assert deploy.cuda_mps
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert all(stage.yaml_runtime["cuda_mps"] is True for stage in stages)


def test_mps_config_rejects_string_boolean(tmp_path):
    path = tmp_path / "deploy.yaml"
    path.write_text('cuda_mps: "false"\n')
    with pytest.raises(ValueError, match="cuda_mps must be a boolean"):
        load_deploy_config(path)


def test_mps_stays_in_runtime_instead_of_engine_arguments():
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    config = _from_pipeline_key(
        "qwen3_tts", deploy_config_path=str(_DEPLOY_DIR / "qwen3_tts_high_concurrency_single_gpu.yaml")
    )
    for stage in config.stage_configs:
        assert stage.runtime_config.cuda_mps
        args = build_engine_args_dict_from_omni_stage_config(stage, model="test-model")
        assert "cuda_mps" not in args


def test_async_chunk_auto_disabled_without_processor():
    """Ensure a multi-stage model that doesn't support async chunk turns it off by default."""
    pipeline = PipelineConfig(
        model_type="test_no_async",
        model_arch="TestNoAsync",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="ar",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
            ),
            StagePipelineConfig(
                stage_id=1,
                model_stage="generation",
                execution_type=StageExecutionType.LLM_GENERATION,
                input_sources=(0,),
            ),
        ),
    )

    deploy = DeployConfig()
    # async chunk should not try to default to True in this case,
    # since doing so will just raise a ValueError in validation.
    merge_pipeline_deploy(pipeline, deploy)
    assert not deploy.async_chunk


def test_duplex_session_validation():
    from vllm_omni.config.stage_config import validate_native_mrv2_session

    ps = StagePipelineConfig(
        stage_id=1,
        model_stage="tts",
        input_sources=(0,),
        supports_native_mrv2_data_plane=True,
        supports_duplex_mrv2=True,
    )
    # Allowed when supports_duplex_mrv2 is True
    deploy_duplex = DeployConfig(session_mode="duplex")
    validate_native_mrv2_session(deploy_duplex, ps)

    # Rejected when supports_duplex_mrv2 is False
    ps_no_duplex = replace(ps, supports_duplex_mrv2=False)
    with pytest.raises(ValueError, match="supports session_mode 'turn' only"):
        validate_native_mrv2_session(deploy_duplex, ps_no_duplex)


@pytest.mark.parametrize("execution_type", list(StageExecutionType))
@pytest.mark.parametrize("mode", ["allow", "fail"])
def test_recompute_preemption_projection_is_ar_only(execution_type, mode):
    pipeline = PipelineConfig(
        model_type="test_preemption",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="test",
                execution_type=execution_type,
                recompute_preemption=mode,
                final_output=True,
            ),
        ),
    )
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0)])
    legacy = merge_pipeline_deploy(pipeline, deploy)[0]
    structured = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy).stage_by_id(0)
    expected = mode if execution_type is StageExecutionType.LLM_AR else "allow"
    assert legacy.yaml_engine_args.get("recompute_preemption", "allow") == expected
    assert structured.model_config.recompute_preemption == expected
    if execution_type is not StageExecutionType.LLM_AR:
        assert "recompute_preemption" not in legacy.yaml_engine_args


@pytest.mark.parametrize("stage_id", [0, 3])
@pytest.mark.parametrize("encode_json", [False, True], ids=["mapping", "json"])
def test_cli_sampling_defaults_merge_by_stage_id(stage_id: int, encode_json: bool) -> None:
    pipeline = PipelineConfig(
        model_type="test_sampling_defaults",
        stages=(
            StagePipelineConfig(
                stage_id=stage_id,
                model_stage="diffusion",
                execution_type=StageExecutionType.DIFFUSION,
                final_output=True,
                final_output_type="image",
            ),
        ),
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=stage_id,
                default_sampling_params={
                    "num_inference_steps": 50,
                    "guidance_scale": 3.0,
                    "extra_args": {"flow_shift": 5.0},
                },
            )
        ]
    )
    overrides = {str(stage_id): {"guidance_scale": 0.0, "extra_args": {"use_system_prompt": "dynamic"}}}
    config = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=deploy,
        cli_overrides={"default_sampling_params": json.dumps(overrides) if encode_json else overrides},
    )
    assert config.stage_by_id(stage_id).model_config.default_sampling_params == {
        "num_inference_steps": 50,
        "guidance_scale": 0.0,
        "extra_args": {"flow_shift": 5.0, "use_system_prompt": "dynamic"},
    }
    assert deploy.stages[0].default_sampling_params == {
        "num_inference_steps": 50,
        "guidance_scale": 3.0,
        "extra_args": {"flow_shift": 5.0},
    }


@pytest.fixture
def sampling_defaults_pipeline() -> PipelineConfig:
    return PipelineConfig(
        model_type="test_sampling_defaults",
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="diffusion",
                execution_type=StageExecutionType.DIFFUSION,
                final_output=True,
                final_output_type="image",
            ),
        ),
    )


def test_cli_sampling_defaults_reject_non_numeric_stage_key(sampling_defaults_pipeline: PipelineConfig) -> None:
    with pytest.raises(
        ValueError, match="Invalid default_sampling_params stage key 'text': expected an integer stage ID"
    ):
        VllmOmniConfig.from_pipeline_config(
            sampling_defaults_pipeline,
            cli_overrides={"default_sampling_params": '{"text": {"guidance_scale": 3.0}}'},
        )


def test_cli_sampling_defaults_warn_for_unknown_pipeline_stage(
    sampling_defaults_pipeline: PipelineConfig, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="vllm_omni.config.omni_config"):
        config = VllmOmniConfig.from_pipeline_config(
            sampling_defaults_pipeline,
            cli_overrides={"default_sampling_params": '{"2": {"guidance_scale": 3.0}}'},
        )
    assert "Ignoring default_sampling_params for unknown stage ID 2; pipeline stages are [0]" in caplog.text
    assert config.stage_by_id(0).model_config.default_sampling_params is None


def test_cli_sampling_defaults_apply_to_stage_missing_from_deploy(sampling_defaults_pipeline: PipelineConfig) -> None:
    deploy = DeployConfig(stages=[])
    config = VllmOmniConfig.from_pipeline_config(
        sampling_defaults_pipeline,
        user_deploy_config=deploy,
        cli_overrides={"default_sampling_params": '{"0": {"guidance_scale": 3.0}}'},
    )
    assert config.stage_by_id(0).model_config.default_sampling_params == {"guidance_scale": 3.0}
    assert deploy.stages == []


def test_kernel_config_mapping_has_a_typed_owner_and_projects_to_engine_args():
    from vllm.config import KernelConfig

    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={"kernel_config": {"ir_op_priority": {"rms_norm": ["vllm_c", "native"]}}},
            )
        ]
    )
    stage_config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy).stage_by_id(0)

    assert isinstance(stage_config.kernel_config, KernelConfig)
    assert stage_config.kernel_config.ir_op_priority.rms_norm == ["vllm_c", "native"]
    projected = _project_omni_stage_engine_args(stage_config)
    assert projected["kernel_config"] == stage_config.kernel_config
    assert projected["kernel_config"] is not stage_config.kernel_config


def test_kernel_config_mapping_rejects_unknown_upstream_fields():
    with pytest.raises(ValidationError):
        VllmOmniARStageConfig(
            stage_pipeline_config=_resolve_pipeline_or_skip("qwen3_tts").stages[0],
            kernel_config={"unknown_kernel_option": True},
        )


def test_native_034_defaults_and_explicit_v1_rejection():
    from vllm_omni.config.model import OmniModelConfig
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    assert OmniModelConfig.__dataclass_fields__["use_v2_model_runner"].default is True
    assert OmniEngineArgs.__dataclass_fields__["use_v2_model_runner"].default is True
    with pytest.raises(ValueError, match="Model Runner V1 is not supported"):
        OmniEngineArgs(model="unused", use_v2_model_runner=False)


def create_tts_config(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object] | None = None, path: str | None = None
) -> VllmOmniConfig:
    pipeline = _resolve_pipeline_or_skip("qwen3_tts")
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **kwargs: pipeline)
    config = StageConfigFactory.create_from_model(
        "test-model", trust_remote_code=True, cli_overrides=overrides or {}, deploy_config_path=path
    )
    assert config is not None
    return config


@pytest.mark.parametrize("platform", ["npu", "cuda", "rocm"])
def test_qwen3_tts_default_prefill_grid(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setattr(platforms.current_omni_platform, "device_name", platform)
    config = create_tts_config(monkeypatch)
    talker = config.stage_by_id(0)
    compilation = talker.compilation_config
    if platform == "npu":
        default = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
        assert compilation.prefill_cudagraph_capture_token_sizes == [*default, 96, 128, 160]
        assert compilation.decode_cudagraph_capture_request_sizes is None
        assert compilation.cudagraph_capture_sizes is None
        assert talker.scheduler_config.max_num_seqs == 64
        assert talker.scheduler_config.max_num_batched_tokens == 512
    else:
        assert compilation is None or compilation.prefill_cudagraph_capture_token_sizes is None
    decoder = config.stage_by_id(1).compilation_config
    assert decoder is None or decoder.prefill_cudagraph_capture_token_sizes is None


@pytest.mark.parametrize(
    "overrides,expected_prefill,expected_limit,expected_sizes",
    [
        ({"stage_0_compilation_config": {"max_prefill_cudagraph_capture_tokens": 32}}, None, 32, None),
        ({"stage_0_compilation_config": {"prefill_cudagraph_capture_token_sizes": [8, 16]}}, [8, 16], None, None),
        ({"stage_0_compilation_config": {"cudagraph_capture_sizes": [1, 8]}}, None, None, [1, 8]),
        ({"stage_0_max_num_seqs": 32}, None, None, None),
        ({"stage_0_max_num_batched_tokens": 256}, None, None, None),
        ({"stage_0_enforce_eager": True}, None, None, None),
    ],
)
def test_qwen3_tts_prefill_grid_respects_overrides(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    expected_prefill: list[int] | None,
    expected_limit: int | None,
    expected_sizes: list[int] | None,
) -> None:
    monkeypatch.setattr(platforms.current_omni_platform, "device_name", "npu")
    config = create_tts_config(monkeypatch, overrides)
    compilation = config.stage_by_id(0).compilation_config
    assert compilation.prefill_cudagraph_capture_token_sizes == expected_prefill
    assert compilation.max_prefill_cudagraph_capture_tokens == expected_limit
    assert compilation.cudagraph_capture_sizes == expected_sizes


def test_qwen3_tts_explicit_deploy_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(platforms.current_omni_platform, "device_name", "npu")
    default = _DEPLOY_DIR / "qwen3_tts.yaml"
    config = create_tts_config(monkeypatch, path=str(default))
    assert not config.stage_by_id(0).compilation_config_overridden
    assert config.stage_by_id(0).compilation_config.prefill_cudagraph_capture_token_sizes is None
    custom = tmp_path / default.name
    custom.write_bytes(default.read_bytes())
    config = create_tts_config(monkeypatch, path=str(custom))
    assert config.stage_by_id(0).compilation_config_overridden
    assert config.stage_by_id(0).compilation_config.prefill_cudagraph_capture_token_sizes is None


@pytest.mark.parametrize(
    "execution_type",
    [StageExecutionType.LLM_AR, StageExecutionType.LLM_GENERATION],
)
@pytest.mark.parametrize("override_key", ["stage_0_tensor_parallel_size", "tensor_parallel_size"])
def test_flat_cli_parallel_override_wins_over_deploy_yaml_parallel_config_on_llm_stage(
    execution_type: StageExecutionType,
    override_key: str,
) -> None:
    pipeline = PipelineConfig(
        model_type="repro_llm",
        stages=[
            StagePipelineConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=execution_type,
                final_output=True,
                final_output_type="text",
            )
        ],
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={
                    "parallel_config": {
                        "tensor_parallel_size": 2,
                        "pipeline_parallel_size": 2,
                    }
                },
            )
        ]
    )

    cfg = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=deploy,
        cli_overrides={"model": "dummy-model", override_key: 4},
    )

    stage = cfg.stage_by_id(0)
    assert stage.parallel_config.tensor_parallel_size == 4
    assert stage.parallel_config.pipeline_parallel_size == 2
    assert stage.runtime_config.num_gpus == 8


def test_flat_cli_parallel_alias_overrides_deploy_yaml_parallel_config_without_collision() -> None:
    pipeline = PipelineConfig(
        model_type="repro_llm_alias",
        stages=[
            StagePipelineConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
            )
        ],
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={"parallel_config": {"data_parallel_master_ip": "10.0.0.1"}},
            )
        ]
    )

    cfg = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=deploy,
        cli_overrides={"model": "dummy-model", "stage_0_data_parallel_address": "10.0.0.2"},
    )
    assert cfg.stage_by_id(0).parallel_config.data_parallel_master_ip == "10.0.0.2"


def test_nested_cli_parallel_config_takes_precedence_over_flat_and_deploy_yaml() -> None:
    pipeline = PipelineConfig(
        model_type="repro_llm_nested",
        stages=[
            StagePipelineConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
            )
        ],
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={
                    "parallel_config": {
                        "tensor_parallel_size": 2,
                        "data_parallel_address": "10.0.0.1",
                    }
                },
            )
        ]
    )

    cfg = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=deploy,
        cli_overrides={
            "model": "dummy-model",
            "stage_0_tensor_parallel_size": 4,
            "stage_0_parallel_config": {
                "tensor_parallel_size": 8,
                "data_parallel_master_ip": "10.0.0.3",
            },
        },
    )
    stage = cfg.stage_by_id(0)
    assert stage.parallel_config.tensor_parallel_size == 8
    assert stage.parallel_config.data_parallel_master_ip == "10.0.0.3"
    assert stage.runtime_config.num_gpus == 8


def test_flat_non_engine_arg_parallel_field_still_rejected_by_ownership_check() -> None:
    pipeline = PipelineConfig(
        model_type="repro_llm_non_engine_arg",
        stages=[
            StagePipelineConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
            )
        ],
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={"parallel_config": {"data_parallel_master_ip": "10.0.0.1"}},
            )
        ]
    )

    with pytest.raises(ValueError, match="data_parallel_master_ip"):
        VllmOmniConfig.from_pipeline_config(
            pipeline,
            user_deploy_config=deploy,
            cli_overrides={
                "model": "dummy-model",
                "stage_0_data_parallel_master_ip": "10.0.0.2",
            },
        )


def test_nested_cli_engine_alias_overrides_deploy_yaml_canonical_key() -> None:
    pipeline = PipelineConfig(
        model_type="repro_llm_nested_alias",
        stages=[
            StagePipelineConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
            )
        ],
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={"parallel_config": {"data_parallel_master_ip": "10.0.0.1"}},
            )
        ]
    )

    cfg = VllmOmniConfig.from_pipeline_config(
        pipeline,
        user_deploy_config=deploy,
        cli_overrides={
            "model": "dummy-model",
            "stage_0_parallel_config": {"data_parallel_address": "10.0.0.2"},
        },
    )
    assert cfg.stage_by_id(0).parallel_config.data_parallel_master_ip == "10.0.0.2"


def test_nested_cli_duplicate_parallel_aliases_raise_value_error() -> None:
    pipeline = PipelineConfig(
        model_type="repro_llm_nested_dup_alias",
        stages=[
            StagePipelineConfig(
                stage_id=0,
                model_stage="thinker",
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
            )
        ],
    )
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={"parallel_config": {"data_parallel_master_ip": "10.0.0.1"}},
            )
        ]
    )

    with pytest.raises(ValueError, match="data_parallel_master_ip"):
        VllmOmniConfig.from_pipeline_config(
            pipeline,
            user_deploy_config=deploy,
            cli_overrides={
                "model": "dummy-model",
                "stage_0_parallel_config": {
                    "data_parallel_address": "10.0.0.2",
                    "data_parallel_master_ip": "10.0.0.3",
                },
            },
        )
