# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve the MiniCPM-o default duplex deployment's CUDA and non-CUDA runners."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import (
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    normalize_pipeline_cli_overrides,
    resolve_deploy_yaml,
)
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config, get_stage_connector_spec
from vllm_omni.engine.startup_warmup import configure_startup_warmup
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    MINICPMO_NATIVE_ROPE_CONTEXT,
    MINICPMO_NPU_AR_WORKER,
    resolve_vision_resampler_max_frames,
)
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEPLOY = "minicpmo_4_5.yaml"


def _resolve_stages(monkeypatch, platform: str, deploy_name: str = _DEPLOY):
    # Resolve platform overrides even when this test runs on a different host.
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    config = _apply_platform_overrides(load_deploy_config(get_deploy_config_path(deploy_name)), platform=platform)
    return config, merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)


def test_duplex_mrv2_cuda_profile(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda")
    assert config.session_mode == "duplex"
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert stages[1].yaml_engine_args["attention_backend"] == "FLASH_ATTN"
    assert [s.yaml_engine_args["async_chunk"] for s in stages] == [True, True, True]
    assert stages[0].yaml_engine_args["async_scheduling"] is True
    # K-step books its span with the synchronous runner contract.
    assert stages[1].yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 15
    assert stages[1].yaml_engine_args["async_scheduling"] is False
    assert stages[2].yaml_engine_args.get("async_scheduling") is not False
    # Retain the base profile capacity and Talker KV budget.
    assert [s.yaml_engine_args["max_num_seqs"] for s in stages] == [16, 16, 8]
    assert stages[1].yaml_engine_args["kv_cache_memory_bytes"] == 4 * 1024**3


def test_duplex_mrv2_rocm_profile_preserves_shared_contract(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "rocm")
    assert config.model_runner == "v2"
    assert config.session_mode == "duplex"
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert [s.yaml_engine_args["async_chunk"] for s in stages] == [True, True, True]
    assert [s.yaml_runtime["devices"] for s in stages] == ["0", "0", "0"]
    assert stages[2].yaml_engine_args["enforce_eager"] is True
    assert stages[2].input_sources == [1]

    structured = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config)
    assert [s.model_config.use_v2_model_runner for s in structured.stage_configs] == [True, True, True]
    assert structured.stage_by_id(2).model_config.enforce_eager is True


@pytest.mark.parametrize("platform", ["musa"])
def test_duplex_mrv2_profile_keeps_deferred_platforms_on_v1(monkeypatch, platform) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    config = _apply_platform_overrides(load_deploy_config(get_deploy_config_path(_DEPLOY)), platform=platform)
    assert config.model_runner == "v1"
    with pytest.raises(ValueError, match="Model Runner V1 is not supported"):
        merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)


def test_duplex_mrv2_profile_npu_full_mrv2(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "npu")
    thinker, talker, vocoder = stages
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert [s.yaml_runtime["devices"] for s in stages] == ["0", "0", "0"]
    assert thinker.yaml_engine_args["additional_config"]["vision_resampler_max_frames"] == 16
    assert talker.yaml_engine_args["kv_cache_memory_bytes"] == 4 * 1024**3
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["code2wav_encoder_padded_flow_history"] == 416
    assert vocoder.yaml_engine_args["async_scheduling"] is False


def test_two_card_deploy_inherits_common_npu_settings(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "npu", "minicpmo_4_5_2gpu.yaml")
    thinker, talker, vocoder = stages
    assert thinker.yaml_engine_args["max_model_len"] == 40960
    assert thinker.yaml_engine_args["kv_cache_memory_bytes"] == 14 * 2**30
    thinker_options = thinker.yaml_engine_args["additional_config"]
    assert thinker_options["encoder_enable_npu_graph"] is True
    assert thinker_options["encoder_max_npu_graphs"] == 4
    assert thinker.yaml_engine_args["hf_overrides"]["rope_parameters"]["rope_type"] == "yarn"
    assert "per_request_rope" not in thinker_options
    assert thinker_options["vision_resampler_max_frames"] == 16
    assert thinker.yaml_engine_args["interleave_mm_strings"] is True
    assert thinker.yaml_engine_args["media_io_kwargs"]["video"] == {"fps": 1, "num_frames": 128}
    assert talker.yaml_runtime["num_replicas"] == 2
    assert talker.yaml_engine_args["additional_config"]["wide_decode_graph_max_context"] == 256
    assert vocoder.yaml_runtime["num_replicas"] == 2
    assert "async_scheduling" not in vocoder.yaml_engine_args
    assert [stage.yaml_engine_args["max_num_seqs"] for stage in stages] == [16, 16, 32]
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["token2wav_n_timesteps"] == 5
    assert (extra["micro_batch_size"], extra["secondary_vocoder_micro_batch_size"]) == (8, 4)
    assert extra["secondary_vocoder_tight_memory"] is True
    assert (extra["token2wav_setup_cache_size"], extra["token2wav_setup_host_cache_size"]) == (64, 512)
    assert extra["cfm_graph_capture_frames"] == [16, 32, 48, 64, 80]
    assert extra["token2wav_runtime_prompt_cache_size"] == 512
    assert extra["code2wav_encoder_padded_flow_history"] == 416
    assert extra["code2wav_primary_sync_scheduling"] is True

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
    assert vocoder_options["replica_routing_policy"] == "adaptive_secondary"
    assert {key: vocoder_options[key] for key in coalescing} == coalescing


@pytest.mark.parametrize(
    "rope, cache, worker, shared, options, expected",
    [
        ("yarn", False, MINICPMO_NPU_AR_WORKER, True, {}, True),
        ("default", False, MINICPMO_NPU_AR_WORKER, True, {}, False),
        ("yarn", True, MINICPMO_NPU_AR_WORKER, True, {}, False),
        ("yarn", False, "custom_worker", True, {}, False),
        ("yarn", False, MINICPMO_NPU_AR_WORKER, False, {}, False),
        ("yarn", False, MINICPMO_NPU_AR_WORKER, True, {"per_request_rope": False}, False),
    ],
)
def test_request_rope_automatic_selection(rope, cache, worker, shared, options, expected) -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
    )

    model = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    rotary = object()
    layers = [
        SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=rotary)),
        SimpleNamespace(self_attn=SimpleNamespace(rotary_emb=rotary if shared else object())),
    ]
    model.llm = SimpleNamespace(
        model=SimpleNamespace(layers=layers),
        config=SimpleNamespace(
            rope_parameters={"rope_type": rope, "original_max_position_embeddings": MINICPMO_NATIVE_ROPE_CONTEXT}
        ),
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=cache),
        parallel_config=SimpleNamespace(worker_cls=worker),
    )
    assert model._use_request_rope(config, options) is expected


@pytest.mark.parametrize(
    "is_npu, vision_batch_size, options, expected",
    [
        (True, 16, {}, 16),
        (True, 8, {}, 0),
        (False, 16, {}, 0),
        (True, 16, {"vision_resampler_max_frames": 0}, 0),
        (True, 8, {"minicpmo_resampler_max_frames": 8}, 8),
    ],
)
def test_vision_resampler_automatic_limit(is_npu, vision_batch_size, options, expected) -> None:
    assert resolve_vision_resampler_max_frames(options, vision_batch_size, is_npu=is_npu) == expected


def test_single_card_code2wav_allows_async_scheduling_override(monkeypatch) -> None:
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.config.resolver import resolve_omni_config

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **_: None)
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **_: None)
    path = get_deploy_config_path(_DEPLOY)
    resolved = resolve_omni_config(
        "openbmb/MiniCPM-o-4_5",
        trust_remote_code=False,
        deploy_config_path=str(path),
        cli_overrides=None,
        stage_overrides={"2": {"async_scheduling": True}},
        strategy_config_path=None,
    )
    vocoder = resolved.stage_by_id(2)
    assert vocoder.scheduler_config.async_scheduling is True
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    stage_extra = get_stage_connector_spec(transfer, stage_id=2, async_chunk=True)["extra"]
    assert "code2wav_primary_sync_scheduling" not in stage_extra


@pytest.mark.parametrize(
    "additional_config",
    ["{prefill_graph_warmup: false, minicpmo_prefill_precapture: true}", "{minicpmo_prefill_precapture: false}"],
    ids=["new-key-takes-precedence", "legacy-key"],
)
def test_two_card_deploy_can_disable_talker_prefill_in_yaml(monkeypatch, tmp_path, additional_config) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    deploy = tmp_path / "no-talker-precapture.yaml"
    base = Path(get_deploy_config_path("minicpmo_4_5_2gpu.yaml"))
    deploy.write_text(
        f"base_config: {base.as_posix()}\n"
        "stages:\n"
        "  - stage_id: 1\n"
        "    engine_extras:\n"
        f"      additional_config: {additional_config}\n",
        encoding="utf-8",
    )
    config = _apply_platform_overrides(load_deploy_config(deploy), platform="npu")
    stages = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config).stage_configs
    warmup = configure_startup_warmup(MINICPMO_4_5_PIPELINE, stages, lambda: str(tmp_path))
    assert warmup is not None
    assert warmup.paths.keys() == {0}
    for stage in stages:
        args = build_engine_args_dict_from_omni_stage_config(stage, "openbmb/MiniCPM-o-4_5")
        if stage.stage_id == 0:
            assert args["startup_warmup_path"] == str(warmup.paths[0])
        else:
            assert args.get("startup_warmup_path") is None
        if stage.stage_id in (0, 1):
            assert args["worker_cls"] == "vllm_omni.platforms.npu.models.minicpmo_worker.MiniCPMONPUARWorker"
    assert stages[1].runtime_config.num_replicas == 2


def test_legacy_options_override_inherited_new_names(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    base = Path(get_deploy_config_path("minicpmo_4_5_2gpu.yaml"))
    deploy = tmp_path / "legacy-options.yaml"
    deploy.write_text(
        f"base_config: {base.as_posix()}\n"
        "platforms:\n"
        "  npu:\n"
        "    stages:\n"
        "      - stage_id: 0\n"
        "        engine_extras:\n"
        "          additional_config:\n"
        "            minicpmo_request_rope: false\n"
        "      - stage_id: 2\n"
        "        additional_config:\n"
        "          minicpmo_talker_replica_route: half\n"
        "          minicpmo_vocoder_replica_route: default\n"
        "    connectors:\n"
        "      connector_of_shared_memory:\n"
        "        extra:\n"
        "          minicpmo_code2wav_sync_primary: false\n",
        encoding="utf-8",
    )
    config = _apply_platform_overrides(load_deploy_config(deploy), platform="npu")
    thinker, _, vocoder = merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)
    options = thinker.yaml_engine_args["additional_config"]
    assert options["per_request_rope"] is False
    assert options["encoder_enable_npu_graph"] is True
    assert vocoder.yaml_engine_args["additional_config"]["replica_routing_policy"] == "default"
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["code2wav_primary_sync_scheduling"] is False
    assert extra["secondary_vocoder_tight_memory"] is True


def test_legacy_global_routing_options_keep_stage_ownership() -> None:
    overrides = normalize_pipeline_cli_overrides(
        MINICPMO_4_5_PIPELINE,
        {
            "additional_config": {
                "minicpmo_talker_replica_route": "half",
                "minicpmo_vocoder_replica_route": "adaptive_secondary",
            },
            "stage_2_additional_config": {"replica_routing_policy": "default"},
        },
    )
    assert overrides["stage_1_additional_config"]["replica_routing_policy"] == "half"
    assert overrides["stage_2_additional_config"]["replica_routing_policy"] == "default"


@pytest.mark.parametrize(("cards", "code2wav_device"), [(2, "1"), (3, "2")])
def test_multigpu_deploy_inherits_cuda_serving_defaults(monkeypatch, cards, code2wav_device) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda", f"minicpmo_4_5_{cards}gpu.yaml")
    thinker, talker, vocoder = stages
    assert config.duplex_session.max_sessions == 16
    assert [stage.yaml_engine_args["max_num_seqs"] for stage in stages] == [16, 16, 16]
    assert all(stage.yaml_engine_args["use_v2_model_runner"] for stage in stages)
    assert thinker.yaml_engine_args["limit_mm_per_prompt"] == {"image": 64, "audio": 64, "video": 1}
    assert thinker.yaml_engine_args["media_io_kwargs"]["video"] == {"fps": 1, "num_frames": 128}
    assert thinker.yaml_extras["default_sampling_params"]["repetition_penalty"] == 1.0
    assert thinker.yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 7
    assert (vocoder.yaml_runtime["devices"], vocoder.yaml_runtime["num_replicas"]) == (code2wav_device, 1)
    assert talker.yaml_engine_args["attention_backend"] == "FLASH_ATTN"
    assert talker.yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 15
    assert not vocoder.yaml_engine_args.get("additional_config")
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


def test_duplex_mrv2_profile_xpu_full_mrv2(monkeypatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "xpu")
    config = _apply_platform_overrides(load_deploy_config(get_deploy_config_path(_DEPLOY)), platform="xpu")
    assert config.model_runner == "v2"
    stages = merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]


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
