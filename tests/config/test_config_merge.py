# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from copy import deepcopy

import pytest
import yaml

from vllm_omni.config.stage_config import (
    DeployConfig,
    StageDeployConfig,
    _apply_platform_overrides,
    _merge_config_fields,
    load_deploy_config,
    resolve_deploy_yaml,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("model", ["higgs", "moss"])
def test_legacy_talker_tuning_keys_round_trip_as_canonical_names(model):
    from vllm_omni.model_executor.models.moss_tts.configuration_moss_tts import MossTTSLocalConfig
    from vllm_omni.transformers_utils.configs.higgs_audio_v3 import HiggsAudioV3Config

    config_cls = HiggsAudioV3Config if model == "higgs" else MossTTSLocalConfig
    aliases = config_cls.attribute_map
    legacy = dict.fromkeys(aliases, False)
    canonical = dict.fromkeys(aliases.values(), True)
    config = config_cls.from_dict(legacy)
    assert all(getattr(config, name) is False for name in canonical)
    config.update(canonical)
    saved = config.to_dict()
    assert all(saved[name] is True for name in canonical)
    assert not legacy.keys() & saved.keys()
    mixed = config_cls(**(canonical | legacy))
    assert all(getattr(mixed, name) is True for name in canonical)
    config.update(legacy)
    assert all(getattr(config, name) is False for name in canonical)


@pytest.mark.parametrize("platform", ["cuda", "rocm", "musa"])
def test_stage_defaults_yield_to_explicit_device_and_engine_args(tmp_path, platform):
    root = tmp_path / "base.yaml"
    root.write_text(
        "stages:\n"
        "  - stage_id: 0\n"
        '    devices: {default: "1", cuda: "0"}\n'
        "    compilation_config: {default: null, cuda: {prefill_cudagraph_capture_token_sizes: [1, 2]}}\n"
    )
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        "base_config: base.yaml\n"
        "stages:\n"
        "  - stage_id: 0\n"
        '    devices: "2"\n'
        "    engine_args:\n"
        "      compilation_config: {cudagraph_mode: NONE}\n"
    )
    stage = _apply_platform_overrides(load_deploy_config(overlay), platform).stages[0]
    assert stage.devices == "2"
    assert stage.compilation_config == {"cudagraph_mode": "NONE"}


def test_selected_fields_merge_recursively_without_mutating_inputs():
    base = {"section": {"nested": {"a": 1, "b": 2}}, "replace": {"old": 1}}
    overlay = {"section": {"nested": {"b": 0}}, "replace": {"new": 2}}
    before = deepcopy((base, overlay))
    merged = _merge_config_fields(base, overlay, deep_merge_keys=frozenset({"section"}))
    assert merged == {"section": {"nested": {"a": 1, "b": 0}}, "replace": {"new": 2}}
    assert (base, overlay) == before


@pytest.mark.parametrize("value", [None, False, 0, [1, 2]])
def test_non_mapping_overlay_replaces_mapping(value):
    assert _merge_config_fields({"section": {"a": 1}}, {"section": value}, deep_merge_keys=frozenset({"section"})) == {
        "section": value
    }


def test_recursive_deploy_inheritance(tmp_path):
    # Test raw YAML merging independently of the current flat speech schema.
    (tmp_path / "base.yaml").write_text("speech_cache:\n  nested:\n    a: 1\n    b: 2\n")
    (tmp_path / "middle.yaml").write_text("base_config: base.yaml\nspeech_cache:\n  nested:\n    b: 0\n")
    leaf = tmp_path / "leaf.yaml"
    leaf.write_text("base_config: middle.yaml\nasync_chunk: false\n")
    merged = resolve_deploy_yaml(leaf)
    assert merged["speech_cache"] == {"nested": {"a": 1, "b": 0}}
    assert merged["async_chunk"] is False


@pytest.mark.parametrize(
    "parent_flat",
    [{}, {"generation_max_wait_ms": 8}, {"generation_min_batch_size": 2, "generation_max_wait_ms": 8}],
    ids=["cleared-parent", "mixed-parent", "mixed-parent-flat-wins"],
)
def test_inherited_platform_scheduling_after_flat_override(tmp_path, parent_flat):
    original = {"generation_min_batch_size": 4, "generation_max_wait_ms": 8}
    updated = {"generation_max_wait_ms": 0}
    middle: dict[str, object] = {"additional_config": parent_flat}
    if parent_flat:
        middle.update(
            additional_config_defaults={"generation_min_batch_size": 1},
            engine_extras={"additional_config": {"generation_min_batch_size": 4}},
        )
    profiles: list[tuple[str, dict[str, object], dict[str, object]]] = [
        ("base.yaml", {"stages": [{"stage_id": 0}]}, {"engine_extras": {"additional_config": original}}),
        ("middle.yaml", {"base_config": "base.yaml"}, middle),
        ("leaf.yaml", {"base_config": "middle.yaml"}, {"additional_config": updated}),
    ]
    for filename, profile, settings in profiles:
        stage = {"stage_id": 0, **settings}
        (tmp_path / filename).write_text(yaml.safe_dump({**profile, "platforms": {"cuda": {"stages": [stage]}}}))

    expected_middle = original | parent_flat if parent_flat else {}
    for filename, expected in [("middle.yaml", expected_middle), ("leaf.yaml", expected_middle | updated)]:
        config = _apply_platform_overrides(load_deploy_config(tmp_path / filename), platform="cuda")
        assert config.stages[0].engine_extras["additional_config"] == expected


def test_platform_stage_engine_extras_merge_recursively():
    deploy = DeployConfig(
        stages=[
            StageDeployConfig(
                stage_id=0,
                engine_extras={
                    "hf_overrides": {
                        "runtime": {
                            "preserved": 1,
                            "replaced": 1,
                        },
                    },
                },
            ),
        ],
        platforms={
            "rocm": {
                "stages": [
                    {
                        "stage_id": 0,
                        "engine_extras": {
                            "hf_overrides": {
                                "runtime": {
                                    "replaced": 2,
                                },
                            },
                        },
                    },
                ],
            },
        },
    )

    merged = _apply_platform_overrides(deploy, platform="rocm")

    assert merged.stages[0].engine_extras == {
        "hf_overrides": {
            "runtime": {
                "preserved": 1,
                "replaced": 2,
            },
        },
    }


def test_empty_nested_platform_configs_clear_shared_settings_without_defaults():
    fields = {
        "hf_overrides": {"vision_cuda_graph": True},
        "additional_config": {"generation_min_batch_size": 2},
    }
    cleared: dict[str, dict[str, object]] = {key: {} for key in fields}
    deploy = DeployConfig(
        stages=[StageDeployConfig(stage_id=0, engine_extras=fields)],
        platforms={"cuda": {"stages": [{"stage_id": 0, "engine_extras": cleared}]}},
    )

    resolved = _apply_platform_overrides(deploy, platform="cuda").stages[0]

    assert resolved.engine_extras == cleared


@pytest.mark.parametrize("nested_first", [True, False])
@pytest.mark.parametrize("with_defaults", [True, False])
@pytest.mark.parametrize("flat_hf", [{}, {"flat": True}])
def test_platform_uses_flat_settings_after_nested_extras(nested_first, with_defaults, flat_hf):
    nested: dict[str, object] = {
        "engine_extras": {"hf_overrides": {"nested": True}, "additional_config": {"keep": 1, "wait": 8}}
    }
    flat: dict[str, object] = {"hf_overrides": flat_hf, "additional_config": {"wait": 0}}
    stage = {
        "stage_id": 0,
        **(nested | flat if nested_first else flat | nested),
    }
    if with_defaults:
        stage.update(hf_overrides_defaults={"default": True}, additional_config_defaults={"target": 4})
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0)], platforms={"cuda": {"stages": [stage]}})
    resolved = _apply_platform_overrides(deploy, platform="cuda").stages[0].engine_extras
    assert resolved["hf_overrides"] == flat_hf
    expected = {"keep": 1, "wait": 0}
    if with_defaults:
        expected["target"] = 4
    assert resolved["additional_config"] == expected


def test_empty_flat_platform_config_clears_nested_scheduling_options():
    stage = {
        "stage_id": 0,
        "engine_extras": {"additional_config": {"generation_min_batch_size": 4}},
        "additional_config": {},
    }
    deploy = DeployConfig(stages=[StageDeployConfig(stage_id=0)], platforms={"npu": {"stages": [stage]}})

    resolved = _apply_platform_overrides(deploy, platform="npu").stages[0]

    assert resolved.engine_extras["additional_config"] == {}


def test_single_stage_streaming_capability_uses_central_async_resolver():
    from vllm_omni.config.stage_config import DeployConfig, _resolve_pipeline_async_chunk_enabled
    from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_FUSED_PIPELINE

    assert _resolve_pipeline_async_chunk_enabled(QWEN3_TTS_FUSED_PIPELINE, DeployConfig())
    with pytest.raises(ValueError, match="requires async_chunk=True"):
        _resolve_pipeline_async_chunk_enabled(QWEN3_TTS_FUSED_PIPELINE, DeployConfig(async_chunk=False))


@pytest.mark.parametrize(
    "pipeline_key,profile,stage_count",
    [
        ("qwen3_tts", "qwen3_tts_high_concurrency_single_gpu.yaml", 2),
        ("qwen3_tts_fused", "qwen3_tts_fused_single_gpu.yaml", 1),
    ],
)
def test_qwen3_tts_deployment_selection_preserves_output_and_transport_contract(pipeline_key, profile, stage_count):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy

    pipeline = resolve_pipeline_config(pipeline_key)
    assert pipeline is not None
    deploy = load_deploy_config(get_deploy_config_path(profile))
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert len(stages) == stage_count
    talker = stages[0]
    if stage_count == 1:
        assert talker.final_output and talker.final_output_type == "audio"
        assert talker.yaml_engine_args["engine_output_type"] == "audio"
        assert "custom_process_next_stage_input_func" not in talker.yaml_engine_args
        assert not talker.yaml_extras.get("output_connectors")
        assert talker.yaml_engine_args["supports_running_prefix_cache_reset"] is False
        assert talker.yaml_engine_args["additional_config"]["ref_code_context_frames"] == 72
    else:
        assert not talker.final_output
        assert talker.yaml_engine_args["engine_output_type"] == "latent"
        assert talker.yaml_engine_args["custom_process_next_stage_input_func"].endswith("talker2code2wav_async_chunk")
        assert talker.yaml_extras["output_connectors"]
        assert stages[1].input_sources == [0] and stages[1].final_output_type == "audio"
        assert talker.yaml_engine_args.get("supports_running_prefix_cache_reset", True)


def test_single_stage_running_reset_capability_cannot_be_overridden():
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.stage_config import DeployConfig, StageDeployConfig, merge_pipeline_deploy
    from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_FUSED_PIPELINE

    deploy = DeployConfig(
        stages=[StageDeployConfig(stage_id=0, engine_extras={"supports_running_prefix_cache_reset": True})]
    )
    legacy = merge_pipeline_deploy(QWEN3_TTS_FUSED_PIPELINE, deploy)[0]
    legacy.runtime_overrides["supports_running_prefix_cache_reset"] = True
    assert legacy.to_omegaconf().engine_args.supports_running_prefix_cache_reset is False
    with pytest.raises(ValueError, match="no structured config owner: supports_running_prefix_cache_reset"):
        VllmOmniConfig.from_pipeline_config(QWEN3_TTS_FUSED_PIPELINE, user_deploy_config=deploy)
    structured = VllmOmniConfig.from_pipeline_config(QWEN3_TTS_FUSED_PIPELINE)
    assert structured.stage_by_id(0).model_config.supports_running_prefix_cache_reset is False


@pytest.fixture
def single_stage_tts_config(mocker):
    from vllm.config import VllmConfig

    config = mocker.Mock(spec=VllmConfig)
    config.additional_config = {"talker_stream_decode": True}
    config.model_config = mocker.Mock(
        stage_connector_config={},
        engine_output_type="audio",
        final_output=True,
        supports_running_prefix_cache_reset=False,
        use_v2_model_runner=True,
        async_chunk=True,
    )
    config.parallel_config = mocker.Mock(
        tensor_parallel_size=1, pipeline_parallel_size=1, distributed_executor_backend="uni"
    )
    config.cache_config = mocker.Mock(enable_prefix_caching=False)
    config.device_config = mocker.Mock(device="cuda")
    mocker.patch(
        "vllm_omni.model_executor.models.qwen3_tts.stream_decode.current_omni_platform.is_cuda", return_value=True
    )
    return config


def test_single_stage_tts_rejects_unsupported_decoder_configuration(single_stage_tts_config):
    from vllm_omni.model_executor.models.qwen3_tts.stream_decode import talker_stream_decode_enabled

    config = single_stage_tts_config
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        talker_stream_decode_enabled(config)
    config.cache_config.enable_prefix_caching = False
    assert talker_stream_decode_enabled(config)


@pytest.mark.parametrize("option_location", ["additional_config", "connector"])
@pytest.mark.parametrize("output_type", ["latent", "audio"])
def test_two_stage_talker_rejects_single_stage_pcm_option(single_stage_tts_config, option_location, output_type):
    from vllm_omni.model_executor.models.qwen3_tts.stream_decode import talker_stream_decode_enabled

    config = single_stage_tts_config
    config.model_config.engine_output_type = output_type
    config.model_config.final_output = False
    if option_location == "connector":
        config.model_config.stage_connector_config = {"extra": config.additional_config}
        config.additional_config = {}
    with pytest.raises(ValueError, match="final audio-output Talker"):
        talker_stream_decode_enabled(config)


def test_two_stage_first_audio_remains_independent(single_stage_tts_config):
    from vllm_omni.model_executor.models.qwen3_tts.first_audio import talker_first_audio_enabled
    from vllm_omni.model_executor.models.qwen3_tts.stream_decode import talker_stream_decode_enabled

    config = single_stage_tts_config
    config.model_config.engine_output_type = "latent"
    config.additional_config = {}
    config.model_config.stage_connector_config = {"extra": {"talker_first_audio": True}}
    assert not talker_stream_decode_enabled(config)
    assert talker_first_audio_enabled(config)
    config.model_config.stage_connector_config["extra"]["talker_stream_first_audio"] = True
    with pytest.raises(ValueError, match="requires the single-stage"):
        talker_stream_decode_enabled(config)


def test_single_stage_pcm_requires_cuda_device_and_own_first_audio_option(single_stage_tts_config):
    from vllm_omni.model_executor.models.qwen3_tts.stream_decode import talker_stream_decode_enabled

    config = single_stage_tts_config
    config.device_config.device = "cpu"
    with pytest.raises(ValueError, match="requires CUDA"):
        talker_stream_decode_enabled(config)
    config.device_config.device = "cuda"
    config.additional_config["talker_first_audio"] = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        talker_stream_decode_enabled(config)
    config.additional_config.pop("talker_first_audio")
    config.additional_config["talker_stream_first_audio"] = True
    assert talker_stream_decode_enabled(config)


def test_single_stage_audio_talker_requires_pcm_option(single_stage_tts_config):
    from vllm_omni.model_executor.models.qwen3_tts.stream_decode import talker_stream_decode_enabled

    single_stage_tts_config.additional_config = {}
    with pytest.raises(ValueError, match="requires talker_stream_decode=True"):
        talker_stream_decode_enabled(single_stage_tts_config)


def test_single_stage_pcm_requires_reset_capability_declaration(single_stage_tts_config):
    from vllm_omni.model_executor.models.qwen3_tts.stream_decode import talker_stream_decode_enabled

    single_stage_tts_config.model_config.supports_running_prefix_cache_reset = True
    with pytest.raises(ValueError, match="must disable running prefix-cache reset"):
        talker_stream_decode_enabled(single_stage_tts_config)


def test_qwen3_tts_high_concurrency_npu_enables_graphs():
    """High-concurrency NPU override inherits the current base runner/graphs.

    After applying the NPU overlay, this profile must resolve to the same
    runner and cudagraph modes as qwen3_tts.yaml (model_runner v2, stage 0
    FULL_AND_PIECEWISE, stage 1 PIECEWISE) and must still disable stage 1's
    CUDA-tuned eager default. High-concurrency knobs such as max_num_seqs
    stay on this profile. The CUDA path takes none of the NPU overlay. #7993's
    v0.29.0rc1 measurements are not treated as results for this runner/graph
    combination.
    """
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

    def _load(name: str, platform: str):
        return _apply_platform_overrides(load_deploy_config(get_deploy_config_path(name)), platform=platform)

    base = _load("qwen3_tts.yaml", "npu")
    deploy = _load("qwen3_tts_high_concurrency.yaml", "npu")
    cuda = _load("qwen3_tts_high_concurrency.yaml", "cuda")

    assert deploy.model_runner == base.model_runner == "v2"

    base_by_id = {stage.stage_id: stage for stage in base.stages}
    by_id = {stage.stage_id: stage for stage in deploy.stages}
    cuda_by_id = {stage.stage_id: stage for stage in cuda.stages}
    expected_modes = {0: "FULL_AND_PIECEWISE", 1: "PIECEWISE"}
    for stage_id, expected_mode in expected_modes.items():
        stage = by_id[stage_id]
        base_stage = base_by_id[stage_id]
        assert stage.enforce_eager is False, f"stage {stage_id} must keep graphs enabled on NPU"
        assert (stage.compilation_config or {}).get("cudagraph_mode") == expected_mode
        assert (stage.compilation_config or {}).get("cudagraph_mode") == (
            (base_stage.compilation_config or {}).get("cudagraph_mode")
        )

    # Profile-specific concurrency knobs must survive the inherited overlay.
    assert by_id[0].max_num_seqs == 64
    assert by_id[1].max_num_seqs == 10
    assert by_id[0].devices == "0"
    assert by_id[1].devices == "1"
    extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    assert extra["code_predictor_prefix_graphs"] is True

    # CUDA path of this profile is unchanged: stage 1 stays eager, no NPU graph overlay.
    assert cuda_by_id[1].enforce_eager is True
    assert (cuda_by_id[0].compilation_config or {}).get("cudagraph_mode") != "FULL_AND_PIECEWISE"
    assert (cuda_by_id[1].compilation_config or {}).get("cudagraph_mode") is None
