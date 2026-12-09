# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve the MiniCPM-o default duplex deployment's CUDA and non-CUDA runners."""

import os
from copy import deepcopy
from pathlib import Path

import pytest
from vllm.config import CUDAGraphMode

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import (
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    resolve_deploy_yaml,
)
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
from vllm_omni.engine.stage_init_utils import (
    _project_omni_stage_engine_args,
    build_engine_args_dict_from_omni_stage_config,
    get_stage_connector_spec,
)
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    COLOCATED_NPU_DUPLEX_KEY,
    COLOCATED_NPU_DUPLEX_PLACEMENT_KEY,
    MiniCPMODuplexPlacement,
    has_colocated_npu_duplex_placement,
    npu_prefill_startup_environment,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import (
    MINICPMO_4_5_PIPELINE,
    MINICPMO_4_5_THINKER_ONLY_PIPELINE,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEPLOY = "minicpmo_4_5.yaml"


def _resolve_stages(monkeypatch, platform: str, deploy_name: str = _DEPLOY):
    # Resolve platform overrides even when this test runs on a different host.
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    config = _apply_platform_overrides(load_deploy_config(get_deploy_config_path(deploy_name)), platform=platform)
    return config, merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)


@pytest.mark.parametrize("deploy_name", [_DEPLOY, "minicpmo_4_5_duplex_h200.yaml"])
def test_duplex_cuda_profile(monkeypatch, deploy_name) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda", deploy_name)
    assert config.session_mode == "duplex"
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert stages[1].yaml_engine_args["attention_backend"] == "FLASH_ATTN"
    assert [s.yaml_engine_args["async_chunk"] for s in stages] == [True, True, True]
    assert stages[0].yaml_engine_args["async_scheduling"] is True
    # K-step books its span with the synchronous runner contract.
    assert stages[1].yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 15
    assert stages[1].yaml_engine_args["async_scheduling"] is False
    assert stages[2].yaml_engine_args.get("async_scheduling") is not False
    assert [s.yaml_engine_args["max_num_seqs"] for s in stages] == [64, 64, 64]
    assert config.duplex_session.max_sessions == 16
    assert stages[1].yaml_engine_args["kv_cache_memory_bytes"] == 4 * 1024**3
    options = stages[0].yaml_engine_args.get("hf_overrides", {})
    if deploy_name == "minicpmo_4_5_duplex_h200.yaml":
        for flag in (
            "duplex_incremental_fbank",
            "vision_fused_layers",
            "vision_cuda_graph",
            "duplex_audio_encoder_cuda_graph",
            "duplex_audio_encoder_pinned_h2d",
        ):
            assert options[flag] is True


def test_duplex_rocm_profile_preserves_shared_contract(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "rocm")
    assert config.session_mode == "duplex"
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert [s.yaml_engine_args["async_chunk"] for s in stages] == [True, True, True]
    assert [s.yaml_runtime["devices"] for s in stages] == ["0", "0", "0"]
    assert stages[2].yaml_engine_args["enforce_eager"] is True
    assert stages[2].input_sources == [1]

    structured = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config)
    assert [s.model_config.use_v2_model_runner for s in structured.stage_configs] == [True, True, True]
    assert structured.stage_by_id(2).model_config.enforce_eager is True


def test_two_card_deploy_inherits_common_npu_settings(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "npu", "minicpmo_4_5_2gpu.yaml")
    thinker, talker, vocoder = stages
    assert thinker.yaml_engine_args["max_model_len"] == 40960
    assert thinker.yaml_runtime["env"]["MINICPMO_NPU_DSPARK_NATIVE_GATHER"] == "1"
    assert thinker.yaml_engine_args["interleave_mm_strings"] is True
    assert thinker.yaml_engine_args["media_io_kwargs"]["video"] == {"fps": 1, "num_frames": 128}
    assert talker.yaml_runtime["num_replicas"] == 2
    assert talker.yaml_runtime["env"]["MINICPMO_NPU_KSTEP_SKIP_TERMINAL_TAIL"] == "1"
    options = talker.yaml_engine_args["additional_config"]
    assert options["minicpmo_talker_fused_decode"] is True
    assert options["minicpmo_talker_compact_decode"] is True
    assert options["minicpmo_talker_hybrid_context"] is True
    assert options["minicpmo_talker_replica_route"] == "half"
    assert options["minicpmo_talker_refill_coalesce"] is True
    assert vocoder.yaml_runtime["num_replicas"] == 2
    assert vocoder.yaml_runtime["env"] == {
        "MINICPMO_CODE2WAV_SECONDARY_TIGHT_MEMORY": "1",
    }
    assert [stage.yaml_engine_args["max_num_seqs"] for stage in stages] == [16, 16, 32]
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["token2wav_n_timesteps"] == 5
    assert (extra["micro_batch_size"], extra["secondary_vocoder_micro_batch_size"]) == (8, 4)
    assert (extra["token2wav_setup_cache_size"], extra["token2wav_setup_host_cache_size"]) == (64, 512)
    assert extra["cfm_graph_capture_frames"] == [16, 32, 48, 64, 80]
    assert extra["token2wav_runtime_prompt_cache_size"] == 512

    # Talker also reads shared connector extras when initializing its scheduler.
    coalescing = {
        "generation_max_regular_batch": 16,
        "generation_min_batch_size": 4,
        "generation_max_wait_ms": 25,
        "generation_first_chunk_express": True,
        "generation_first_chunk_express_min_slack_s": 0.30,
    }
    assert extra.keys().isdisjoint(coalescing)
    vocoder_options = vocoder.yaml_engine_args["additional_config"]
    assert {key: vocoder_options[key] for key in coalescing} == coalescing


def test_two_card_prefill_startup_uses_private_markers(monkeypatch) -> None:
    keys = ("MINICPMO_NPU_THINKER_PREFILL_STARTUP", "MINICPMO_NPU_TALKER_PREFILL_STARTUP")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    with npu_prefill_startup_environment(get_deploy_config_path(_DEPLOY)):
        assert all(key not in os.environ for key in keys)

    with npu_prefill_startup_environment(get_deploy_config_path("minicpmo_4_5_2gpu.yaml")):
        thinker, talker = (Path(os.environ[key]) for key in keys)
        assert thinker.parent == talker.parent and thinker != talker
        assert not thinker.exists() and not talker.exists()
        talker.touch()

    assert all(key not in os.environ for key in keys)
    assert not talker.parent.exists()


@pytest.mark.parametrize(("cards", "code2wav_device"), [(2, "1"), (3, "2")])
def test_multigpu_deploy_inherits_cuda_serving_defaults(monkeypatch, cards, code2wav_device) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda", f"minicpmo_4_5_{cards}gpu.yaml")
    thinker, talker, vocoder = stages
    assert config.duplex_session.max_sessions == 16
    assert [stage.yaml_engine_args["max_num_seqs"] for stage in stages] == [64, 64, 16]
    assert all(stage.yaml_engine_args["use_v2_model_runner"] for stage in stages)
    assert thinker.yaml_engine_args["limit_mm_per_prompt"] == {"image": 64, "audio": 64, "video": 1}
    assert thinker.yaml_engine_args["media_io_kwargs"]["video"] == {"fps": 1, "num_frames": 128}
    assert thinker.yaml_extras["default_sampling_params"]["repetition_penalty"] == 1.0
    assert thinker.yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 7
    assert (vocoder.yaml_runtime["devices"], vocoder.yaml_runtime["num_replicas"]) == (code2wav_device, 1)
    assert talker.yaml_engine_args["attention_backend"] == "FLASH_ATTN"
    assert talker.yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 15
    assert vocoder.yaml_engine_args["additional_config"]["generation_min_batch_size"] == "auto"
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["token2wav_float16"] is True
    assert extra["token2wav_n_timesteps"] == 5
    assert "code2wav_encoder_padded_flow_history" not in extra


def test_two_card_deploy_accepts_single_vocoder_stage_override(monkeypatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    config = VllmOmniConfig.from_pipeline_config(
        MINICPMO_4_5_PIPELINE,
        user_deploy_config=load_deploy_config(get_deploy_config_path("minicpmo_4_5_2gpu.yaml")),
        cli_overrides={"stage_2_devices": "0", "stage_2_num_replicas": 1},
    )
    assert [(s.runtime_config.devices, s.runtime_config.num_replicas) for s in config.stage_configs] == [
        ("1", 1),
        ("1,0", 2),
        ("0", 1),
    ]


@pytest.mark.parametrize("deploy_name", [_DEPLOY, "minicpmo_4_5_turn.yaml"])
@pytest.mark.parametrize("platform", ["cuda", "npu", "rocm", "xpu", "musa", "cpu"])
def test_reference_optimizations_are_cuda_only(monkeypatch, deploy_name, platform):
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    path = get_deploy_config_path(deploy_name)
    deploy = _apply_platform_overrides(load_deploy_config(path), platform=platform)
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    stage_extra = get_stage_connector_spec(transfer, stage_id=2, async_chunk=True)["extra"]
    resolved_extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    for extra in (stage_extra, resolved_extra):
        for flag in (
            "token2wav_float16",
            "token2wav_spk_cuda_graph",
            "token2wav_s3_cuda_graph",
        ):
            assert extra.get(flag, False) is (platform == "cuda")
        assert extra.get("cfm_drop_upstream_att_buffer", False) is (platform in ("cuda", "npu"))
        if platform == "npu":
            assert (extra["token2wav_setup_cache_size"], extra["token2wav_setup_host_cache_size"]) == (4, 64)
            assert extra["cfm_graph_capture_frames"] == [64, 80]
        assert extra["cfm_npu_cross_reference_batching"] is True
        # The Ascend profile uses 32-frame output chunks.
        assert extra["codec_chunk_frames"] == (32 if platform == "npu" else 25)


@pytest.mark.parametrize("deploy_name", [_DEPLOY, "minicpmo_4_5_turn.yaml"])
@pytest.mark.parametrize("platform", ["cuda", "npu"])
@pytest.mark.parametrize("depth", [1, 2])
def test_platform_connector_overlay_preserves_inherited_options(tmp_path, monkeypatch, deploy_name, platform, depth):
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    path = get_deploy_config_path(deploy_name)
    expected = _apply_platform_overrides(load_deploy_config(path), platform=platform).connectors
    options = ("token2wav_float16", "token2wav_spk_cuda_graph")
    for level, option in enumerate(options[:depth]):
        overlay = tmp_path / f"overlay-{level}.yaml"
        overlay.write_text(
            f"base_config: {path}\n"
            "platforms:\n"
            "  cuda:\n"
            "    connectors:\n"
            "      connector_of_shared_memory:\n"
            "        extra:\n"
            f"          {option}: false\n"
        )
        path = overlay
        if platform == "cuda":
            expected["connector_of_shared_memory"]["extra"][option] = False

    deploy = _apply_platform_overrides(load_deploy_config(path), platform=platform)
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    stage_extra = get_stage_connector_spec(transfer, stage_id=2, async_chunk=True)["extra"]
    assert deploy.connectors == expected
    # Worker resolution also adds transport-owned role/wakeup metadata.
    for key, value in expected["connector_of_shared_memory"]["extra"].items():
        assert stage_extra[key] == value


@pytest.mark.parametrize(
    ("platform", "deploy_name", "cli_overrides", "deployment", "prepared"),
    [
        ("npu", _DEPLOY, {}, "default", True),
        ("npu", _DEPLOY, {}, "filtered", False),
        ("npu", _DEPLOY, {}, "replicated", False),
        ("npu", _DEPLOY, {}, "mr1", False),
        ("npu", _DEPLOY, {"stage_0_additional_config": {COLOCATED_NPU_DUPLEX_KEY: False}}, "default", False),
        ("npu", _DEPLOY, {"stage_2_devices": "1"}, "default", False),
        ("npu", "minicpmo_4_5_2gpu.yaml", {}, "default", False),
        ("cuda", _DEPLOY, {}, "default", False),
    ],
)
def test_duplex_preparation_defaults_follow_resolved_placement(
    monkeypatch, platform, deploy_name, cli_overrides, deployment, prepared
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: platform == "npu")
    monkeypatch.setattr(AsyncOmniEngine, "_initialize_stages", lambda self, stage_init_timeout: None)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.supports_colocated_npu_duplex_preparation",
        lambda device: device == 0,
    )
    deploy = load_deploy_config(get_deploy_config_path(deploy_name))
    config = VllmOmniConfig.from_pipeline_config(
        MINICPMO_4_5_PIPELINE, user_deploy_config=deploy, cli_overrides=cli_overrides
    )
    engine = DuplexOmniEngine.__new__(DuplexOmniEngine)
    engine.pipeline_config = config.pipeline_config
    engine.plugin = MiniCPMO45DuplexPlugin(lambda *_: None)
    engine.plugin.configure_pipeline(config.pipeline_config)
    engine.stage_configs = list(reversed(config.stage_configs))
    engine.single_stage_mode = False
    engine._single_stage_id_filter = 0 if deployment == "filtered" else None
    thinker = next(stage for stage in engine.stage_configs if stage.model_stage == "llm")
    code2wav = next(stage for stage in engine.stage_configs if stage.model_stage == "code2wav")
    if deployment == "replicated":
        code2wav.runtime_config.num_replicas = 2
        thinker.runtime_config.additional_config = {COLOCATED_NPU_DUPLEX_KEY: True}
    if deployment == "mr1":
        code2wav.model_config.use_v2_model_runner = False
    original_modes = {stage.stage_id: stage.compilation_config for stage in engine.stage_configs}
    engine._initialize_stages(stage_init_timeout=1)

    engine_args = _project_omni_stage_engine_args(thinker)
    assert deploy.duplex_session.max_sessions == 16
    worker_config = deepcopy(engine_args.get("additional_config") or {})
    assert has_colocated_npu_duplex_placement(worker_config) is prepared
    if prepared:
        assert not engine_args.get("hf_overrides")
        assert engine_args["compilation_config"].cudagraph_mode is CUDAGraphMode.FULL
        assert engine_args["compilation_config"].prefill_cudagraph_capture_token_sizes == [80, 96, 160, 240, 320, 400]
    for stage in engine.stage_configs:
        if stage is not thinker or not prepared:
            assert stage.compilation_config == original_modes[stage.stage_id]


@pytest.mark.parametrize(
    ("soc_supported", "override"),
    [
        (False, {}),
        (True, {"enforce_eager": True}),
        (True, {"compilation_config": {"cudagraph_mode": "NONE"}}),
        (True, {"compilation_config": {"cudagraph_mode": "FULL", "prefill_cudagraph_capture_token_sizes": [96]}}),
        (True, {"compilation_config": {"prefill_cudagraph_capture_token_sizes": []}}),
    ],
)
def test_duplex_thinker_full_keeps_custom_and_unsupported_profiles(monkeypatch, soc_supported, override):
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.supports_colocated_npu_duplex_preparation",
        lambda device: soc_supported,
    )
    deploy = load_deploy_config(get_deploy_config_path(_DEPLOY))
    config = VllmOmniConfig.from_pipeline_config(
        MINICPMO_4_5_PIPELINE,
        user_deploy_config=deploy,
        cli_overrides={f"stage_0_{key}": value for key, value in override.items()},
    )
    thinker = config.stage_by_id(0)
    assert thinker.compilation_config is not None
    original = thinker.compilation_config
    plugin = MiniCPMO45DuplexPlugin(lambda *_: None)
    plugin.configure_pipeline(config.pipeline_config)
    plugin.configure_resolved_stages(config.stage_configs, local_full_pipeline=True)
    assert thinker.compilation_config is original


@pytest.mark.parametrize("headless", [False, True], ids=["thinker-only", "headless-stage-0"])
def test_explicit_duplex_flag_cannot_enable_single_stage_preparation(monkeypatch, headless):
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(current_omni_platform, "get_omni_ar_worker_cls", lambda: "npu.Worker")
    pipeline = MINICPMO_4_5_PIPELINE if headless else MINICPMO_4_5_THINKER_ONLY_PIPELINE
    config = VllmOmniConfig.from_pipeline_config(pipeline)
    thinker = config.stage_by_id(0)
    thinker.runtime_config.additional_config = {
        COLOCATED_NPU_DUPLEX_KEY: True,
        COLOCATED_NPU_DUPLEX_PLACEMENT_KEY: MiniCPMODuplexPlacement.COLOCATED_SINGLE_NPU.value,
    }
    if not headless:
        plugin = MiniCPMO45DuplexPlugin(lambda *_: None)
        plugin.configure_pipeline(config.pipeline_config)
        plugin.configure_resolved_stages(config.stage_configs, local_full_pipeline=True)
    engine_args = build_engine_args_dict_from_omni_stage_config(thinker, "minicpm")
    worker_config = engine_args["additional_config"]
    assert worker_config[COLOCATED_NPU_DUPLEX_KEY] is True
    assert not has_colocated_npu_duplex_placement(worker_config)
