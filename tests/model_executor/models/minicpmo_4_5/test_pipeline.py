# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the MiniCPM-o 4.5 pipeline registration.

Covers:
  - pipeline declared in the central registry
  - lazy loader returns the expected ``PipelineConfig``
  - split 3-stage topology with no fused compatibility registration
  - stage 1 routes through ``llm2tts`` and mode-specific Code2Wav producers
  - ``hf_architectures`` covers both the shared ``MiniCPMO`` alias and the
    explicit 4.5 arch
  - ``hf_config_predicate`` selects MiniCPM-o 4.5 only and rejects 2.6
    checkpoints (regression guard for the shared-arch routing collision).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.request import RequestStatus

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
)
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45DuplexPlugin,
    _apply_default_scheduler_policy,
)
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import (
    _CODEC_EOS_TOKEN_ID,
    MINICPMO_4_5_PIPELINE,
    MINICPMO_4_5_THINKER_ONLY_PIPELINE,
)
from vllm_omni.model_executor.models.registry import _OMNI_MODELS
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


_PIPELINE_KEY = "minicpmo_4_5"
_DEPLOY_DIR = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy"
_DEPLOY_LAYOUTS = {
    "minicpmo_4_5.yaml": ["0", "0", "0"],
    "minicpmo_4_5_2device.yaml": ["0", "1", "1"],
    "minicpmo_4_5_3gpu.yaml": ["0", "1", "2"],
    "minicpmo_4_5_8x4090.yaml": ["0,1,2,3", "4", "5"],
}


class TestRegistryDeclaration:
    def test_declared_in_omni_pipelines(self) -> None:
        assert _PIPELINE_KEY in OMNI_PIPELINES
        assert "minicpmo_4_5_fused" not in OMNI_PIPELINES

    def test_lazy_load_returns_pipeline_config(self) -> None:
        pipeline = OMNI_PIPELINES[_PIPELINE_KEY]
        assert isinstance(pipeline, PipelineConfig)
        assert pipeline.model_type == _PIPELINE_KEY
        assert pipeline.model_arch == "MiniCPMO45OmniForConditionalGeneration"

    def test_duplex_plugin_is_declared_without_a_fixed_session_cap(self) -> None:
        pipeline = OMNI_PIPELINES[_PIPELINE_KEY]
        assert pipeline.duplex_plugin == (
            "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.MiniCPMO45DuplexPlugin"
        )
        assert not hasattr(pipeline, "max_native_duplex_sessions")

    def test_ordinary_pipeline_declares_no_duplex_plugin(self) -> None:
        pipeline = PipelineConfig(
            model_type="ordinary", stages=(StagePipelineConfig(stage_id=0, model_stage="a", final_output=True),)
        )
        assert pipeline.duplex_plugin is None
        assert not hasattr(pipeline, "max_native_duplex_sessions")


class TestPipelineTopology:
    @pytest.fixture(scope="class")
    def pipeline(self) -> PipelineConfig:
        return OMNI_PIPELINES[_PIPELINE_KEY]

    def test_three_stages(self, pipeline: PipelineConfig) -> None:
        assert len(pipeline.stages) == 3
        assert [s.stage_id for s in pipeline.stages] == [0, 1, 2]

    def test_thinker_stage(self, pipeline: PipelineConfig) -> None:
        thinker = pipeline.get_stage(0)
        assert thinker is not None
        assert thinker.model_stage == "llm"
        assert thinker.execution_type == StageExecutionType.LLM_AR
        assert thinker.input_sources == ()
        assert thinker.final_output is True
        assert thinker.final_output_type == "text"
        assert thinker.owns_tokenizer is True
        assert thinker.requires_multimodal_data is True
        assert thinker.sampling_constraints == {
            "detokenize": True,
            "stop_token_ids": [151704, 151645],
        }
        assert SamplingParams(**thinker.sampling_constraints).ignore_eos is False

    def test_talker_stage(self, pipeline: PipelineConfig) -> None:
        talker = pipeline.get_stage(1)
        assert talker is not None
        assert talker.model_stage == "tts"
        assert talker.execution_type == StageExecutionType.LLM_AR
        # talker consumes thinker output
        assert talker.input_sources == (0,)
        assert talker.final_output is False
        assert talker.final_output_type is None
        assert talker.engine_output_type == "latent"
        # scope KV cache / mrope sizing to talker sub-config
        assert talker.hf_config_name == "tts_config"
        # The pipeline default is the codec EOS of the one-frame head. The
        # deploy config that arms the multi-frame row (stage 1's
        # speculative_config, under platforms.npu) adds that row's stop marker
        # (1) through its default_sampling_params; see
        # test_minicpmo_talker_multi_frame_is_platform_scoped for the merged list.
        assert talker.sampling_constraints == {
            "detokenize": False,
            "stop_token_ids": [_CODEC_EOS_TOKEN_ID],
        }
        assert talker.custom_process_next_stage_input_func == (
            "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_full_payload"
        )
        assert talker.async_chunk_process_next_stage_input_func == (
            "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_async_chunk"
        )

    def test_talker_routes_through_llm2tts(self, pipeline: PipelineConfig) -> None:
        talker = pipeline.get_stage(1)
        assert talker is not None
        # stage 1's custom_process_input_func is what bridges thinker
        # hidden_states + token ids into the talker; if this drifts the
        # talker silently goes through the dummy path.
        assert talker.custom_process_input_func == (
            "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.llm2tts"
        )

    def test_code2wav_stage(self, pipeline: PipelineConfig) -> None:
        code2wav = pipeline.get_stage(2)
        assert code2wav is not None
        assert code2wav.model_stage == "code2wav"
        assert code2wav.execution_type == StageExecutionType.LLM_GENERATION
        assert code2wav.input_sources == (1,)
        assert code2wav.final_output is True
        assert code2wav.final_output_type == "audio"
        assert code2wav.engine_output_type == "audio"
        assert code2wav.model_arch == "MiniCPMO45Code2Wav"
        assert code2wav.sync_process_input_func == (
            "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_token_only"
        )


class TestDeployTopology:
    @pytest.mark.parametrize("filename", sorted(path.name for path in _DEPLOY_DIR.glob("minicpmo_4_5*.yaml")))
    @pytest.mark.parametrize("platform", ["cuda", "npu"])
    def test_cuda_attention_backends_are_stage_scoped(self, filename: str, platform: str) -> None:
        deploy = _apply_platform_overrides(load_deploy_config(_DEPLOY_DIR / filename), platform=platform)
        stages = {stage.stage_id: stage for stage in deploy.stages}
        flash_thinker_profiles = {"minicpmo_4_5_turn.yaml", "minicpmo_4_5_turn_chunked.yaml"}
        cuda_thinker_backend = "FLASH_ATTN" if filename in flash_thinker_profiles else "TRITON_ATTN"
        assert stages[0].attention_backend == (cuda_thinker_backend if platform == "cuda" else None)
        cuda_flash_talker_profiles = {
            "minicpmo_4_5.yaml",
            "minicpmo_4_5_3gpu_stage1_replicas.yaml",
            "minicpmo_4_5_4gpu_stage1_replicas.yaml",
            "minicpmo_4_5_2device.yaml",
            "minicpmo_4_5_2device_turn.yaml",
            "minicpmo_4_5_3gpu.yaml",
            "minicpmo_4_5_turn.yaml",
            "minicpmo_4_5_turn_chunked.yaml",
            "minicpmo_4_5_duplex_h200.yaml",
            "minicpmo_4_5_live.yaml",
        }
        talker_backend = "FLASH_ATTN" if platform == "cuda" and filename in cuda_flash_talker_profiles else None
        if 1 in stages:
            assert stages[1].attention_backend == talker_backend
        if 2 in stages:
            assert stages[2].attention_backend is None

    @pytest.mark.parametrize(("filename", "devices"), _DEPLOY_LAYOUTS.items())
    @pytest.mark.parametrize("platform", ["cuda", "npu", "cpu"])
    def test_deploy_resolves_three_stage_pipeline(
        self, filename: str, devices: list[str], platform: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(current_omni_platform, "device_name", platform)
        deploy = load_deploy_config(_DEPLOY_DIR / filename)
        pipeline = OMNI_PIPELINES[deploy.pipeline]
        stages = merge_pipeline_deploy(pipeline, deploy)

        cuda_replicas = platform == "cuda" and filename == "minicpmo_4_5.yaml"
        npu_replicas = platform == "npu" and filename == "minicpmo_4_5_2device.yaml"
        expected_devices = ["0", "0", "0,0"] if cuda_replicas else devices
        if npu_replicas:
            expected_devices = ["1", "1,0", "0,1"]
        assert deploy.pipeline == _PIPELINE_KEY
        assert deploy.async_chunk is True
        assert [stage.stage_id for stage in stages] == [0, 1, 2]
        assert [stage.yaml_runtime["devices"] for stage in stages] == expected_devices
        if platform == "cuda" and filename != "minicpmo_4_5_8x4090.yaml":
            assert stages[1].yaml_engine_args["additional_config"] == {
                "ar_prefill_admission_min_batch": 4,
                "ar_prefill_admission_max_wait_ms": 100,
            }
        else:
            inherits_npu_talker = platform == "npu" and filename != "minicpmo_4_5_8x4090.yaml"
            assert ("additional_config" in stages[1].yaml_engine_args) is inherits_npu_talker
        assert "skip_mm_profiling" not in stages[0].yaml_engine_args
        assert stages[1].yaml_engine_args["skip_mm_profiling"] is True
        assert stages[2].yaml_engine_args["skip_mm_profiling"] is True
        assert stages[1].yaml_extras["output_connectors"]["to_stage_2"] == "connector_of_shared_memory"
        assert stages[2].yaml_extras["input_connectors"]["from_stage_1"] == "connector_of_shared_memory"
        connector = deploy.connectors["connector_of_shared_memory"]
        assert connector["name"] == "SharedMemoryConnector"
        inherits_npu_chunking = platform == "npu" and filename != "minicpmo_4_5_8x4090.yaml"
        assert connector["extra"]["codec_chunk_frames"] == (32 if inherits_npu_chunking else 25)
        assert "initial_codec_chunk_frames" not in connector["extra"]
        assert connector["extra"]["codec_left_context_frames"] == 3
        assert connector["extra"]["enable_hift_graph"] is True
        assert connector["extra"]["connector_get_max_wait_first_chunk"] == 3000
        assert connector["extra"]["connector_get_max_wait"] == 300
        expected_processor = "tts2code2wav_async_chunk" if deploy.async_chunk else "tts2code2wav_full_payload"
        assert stages[1].yaml_engine_args["custom_process_next_stage_input_func"].endswith(expected_processor)
        if platform == "cuda" and filename != "minicpmo_4_5_8x4090.yaml":
            assert stages[1].yaml_engine_args["hf_overrides"]["duplex_talker_backbone_graph"] is True
        else:
            assert "hf_overrides" not in stages[1].yaml_engine_args
        if filename == "minicpmo_4_5.yaml":
            expected_seqs = {"cuda": [64, 64, 64], "npu": [8, 8, 8], "cpu": [16, 16, 16]}[platform]
            assert [stage.yaml_engine_args["max_num_seqs"] for stage in stages] == expected_seqs
            assert stages[2].yaml_runtime["num_replicas"] == (2 if platform == "cuda" else 1)
            memory_utilizations = [stage.yaml_engine_args["gpu_memory_utilization"] for stage in stages]
            expected_utils = {
                "cuda": [0.55, 0.15, 0.15],
                "npu": [0.55, 0.10, 0.22],
                "cpu": [0.55, 0.15, 0.18],
            }[platform]
            assert memory_utilizations == expected_utils
            assert sum(memory_utilizations) <= 0.9 + 1e-6
            # Keep the default Daily-Omni budget; Video-MME overrides stage 0 explicitly.
            assert stages[0].yaml_engine_args["limit_mm_per_prompt"] == {
                "image": 64,
                "audio": 64,
                "video": 1,
            }
        elif platform == "cuda" and filename == "minicpmo_4_5_2device.yaml":
            assert [stage.yaml_engine_args["gpu_memory_utilization"] for stage in stages] == [
                0.9,
                0.55,
                0.35,
            ]

    @pytest.mark.parametrize(
        "filename",
        [
            "minicpmo_4_5.yaml",
            "minicpmo_4_5_2device.yaml",
            "minicpmo_4_5_3gpu.yaml",
        ],
    )
    def test_npu_graph_configuration_is_stage_scoped(self, filename: str, monkeypatch: pytest.MonkeyPatch) -> None:
        # Let the production merge select NPU once, independently of the host.
        # Applying NPU first would let merge_pipeline_deploy overlay CUDA again.
        monkeypatch.setattr(current_omni_platform, "device_name", "npu")
        monkeypatch.setattr(current_omni_platform, "device_type", "npu")
        deploy = load_deploy_config(_DEPLOY_DIR / filename)
        connector_extra = deploy.connectors["connector_of_shared_memory"]["extra"]
        assert "code2wav_enable_npu_graph" not in connector_extra
        assert "code2wav_max_npu_graphs" not in connector_extra

        stages = merge_pipeline_deploy(OMNI_PIPELINES[deploy.pipeline], deploy)
        assert all(
            stage.yaml_engine_args["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY" for stage in stages[:2]
        )
        assert stages[2].yaml_engine_args["enforce_eager"] is True
        # The co-located single-card profile caps capture memory at 32 entries.
        expected_graph_config: dict[str, object] = {
            "code2wav_enable_npu_graph": True,
            "cfm_graph_batch_buckets": [1, 2, 4, 8],
            "code2wav_max_npu_graphs": 96 if filename == "minicpmo_4_5_2device.yaml" else 32,
        }
        stage_config = stages[2].yaml_engine_args["additional_config"]
        assert {key: stage_config[key] for key in expected_graph_config} == expected_graph_config

    @pytest.mark.parametrize(
        ("filename", "devices"),
        [("minicpmo_4_5.yaml", ["0", "0", "0"]), ("minicpmo_4_5_2device.yaml", ["1", "1,0", "0,1"])],
    )
    def test_npu_default_uses_mrv2_with_thinker_ngram(self, filename, devices, monkeypatch):
        monkeypatch.setattr(current_omni_platform, "device_name", "npu")
        monkeypatch.setattr(current_omni_platform, "device_type", "npu")
        deploy = load_deploy_config(_DEPLOY_DIR / filename)
        stages = merge_pipeline_deploy(OMNI_PIPELINES[deploy.pipeline], deploy)

        assert [stage.yaml_runtime["devices"] for stage in stages] == devices
        assert all(stage.yaml_engine_args["use_v2_model_runner"] for stage in stages)
        thinker_args = stages[0].yaml_engine_args
        assert thinker_args["async_scheduling"] is False
        assert thinker_args["speculative_config"] == {
            "method": "ngram",
            "num_speculative_tokens": 7,
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 1,
        }
        assert stages[1].yaml_engine_args["speculative_config"]["method"] == "ngram"

    def test_no_async_chunk_selects_full_payload_processor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
        deploy = load_deploy_config(_DEPLOY_DIR / "minicpmo_4_5.yaml")
        deploy.async_chunk = False
        stages = merge_pipeline_deploy(OMNI_PIPELINES[_PIPELINE_KEY], deploy)

        assert stages[1].yaml_engine_args["async_chunk"] is False
        assert stages[1].yaml_engine_args["custom_process_next_stage_input_func"].endswith(".tts2code2wav_full_payload")


_THINKER_ONLY_KEY = "minicpmo_4_5_thinker_only"
_THINKER_ONLY_DEPLOY = "minicpmo_4_5_duplex_thinker_only.yaml"


class TestThinkerOnlyPipeline:
    def test_registers_a_single_text_stage(self) -> None:
        pipeline = OMNI_PIPELINES[_THINKER_ONLY_KEY]
        assert pipeline is MINICPMO_4_5_THINKER_ONLY_PIPELINE
        assert pipeline.model_type == _THINKER_ONLY_KEY
        assert len(pipeline.stages) == 1
        assert pipeline.model_arch == MINICPMO_4_5_PIPELINE.model_arch
        assert pipeline.duplex_plugin == MINICPMO_4_5_PIPELINE.duplex_plugin
        # A single final text stage is what makes the deployment text-only.
        assert pipeline.stages[0].final_output is True
        assert pipeline.stages[0].final_output_type == "text"

    def test_uses_the_same_scheduler_window_policy_as_the_voice_pipeline(self) -> None:
        thinker = OMNI_PIPELINES[_THINKER_ONLY_KEY].stages[0]
        assert thinker.scheduler_window_policy is not None
        assert thinker.scheduler_window_policy == MINICPMO_4_5_PIPELINE.stages[0].scheduler_window_policy

    def test_final_stage0_sampling_stops_only_on_unit_terminators(self) -> None:
        ids = {"<|tts_eos|>": 151704, "<|listen|>": 151705, "<|chunk_eos|>": 151718, "<|chunk_tts_eos|>": 151721}
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: ids.get(token), unk_token_id=0)
        runtime_config: dict[str, object] = {}
        _apply_default_scheduler_policy(runtime_config, config=DuplexSessionConfig(), tokenizer=tokenizer)
        default = SamplingParams(**MINICPMO_4_5_THINKER_ONLY_PIPELINE.stages[0].sampling_constraints)

        plugin = MiniCPMO45DuplexPlugin(lambda *_: None)
        (params,) = plugin.configure_sampling_params(runtime_config=runtime_config, defaults=(default,))

        terminators = {151705, 151718, 151721}
        assert set(params.stop_token_ids) == terminators
        assert params.all_stop_token_ids == terminators
        params.update_from_generation_config({"eos_token_id": [151645, 151643]}, eos_token_id=151645)
        assert params.ignore_eos is True
        assert params.eos_token_id is None
        assert set(params.stop_token_ids) == terminators

    @pytest.mark.parametrize(
        ("token_id", "stops"),
        [(151645, False), (151643, False), (151705, True), (151718, True), (151721, True)],
    )
    def test_checkpoint_eos_does_not_stop_a_unit(self, token_id: int, stops: bool) -> None:
        params = SamplingParams(**MINICPMO_4_5_THINKER_ONLY_PIPELINE.stages[0].sampling_constraints)
        params.update_from_generation_config({"eos_token_id": [151645, 151643]}, eos_token_id=151645)
        request = SimpleNamespace(
            pooling_params=None,
            sampling_params=params,
            output_token_ids=[token_id],
            num_tokens=2,
            num_output_tokens=1,
            max_tokens=32,
            status=RequestStatus.RUNNING,
            stop_reason=None,
        )
        assert check_stop(request, max_model_len=40960) is stops
        assert request.status == (RequestStatus.FINISHED_STOPPED if stops else RequestStatus.RUNNING)

    def test_deploy_resolves_only_stage_0(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Resolve the CUDA overlay independently of the host.
        monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
        deploy = load_deploy_config(_DEPLOY_DIR / _THINKER_ONLY_DEPLOY)
        stages = merge_pipeline_deploy(OMNI_PIPELINES[deploy.pipeline], deploy)

        assert deploy.pipeline == _THINKER_ONLY_KEY
        assert deploy.session_mode == "duplex"
        assert deploy.async_chunk is False
        assert deploy.connectors is None
        assert [stage.stage_id for stage in stages] == [0]
        thinker = stages[0]
        assert thinker.final_output_type == "text"
        assert thinker.yaml_runtime["devices"] == "0"
        assert "input_connectors" not in thinker.yaml_extras
        assert "output_connectors" not in thinker.yaml_extras
        assert not thinker.yaml_engine_args.get("custom_process_next_stage_input_func")
        assert thinker.yaml_engine_args["use_v2_model_runner"] is True
        assert thinker.yaml_engine_args["has_downstream_stages"] is False
        assert thinker.yaml_engine_args["kv_cache_memory_bytes"] == 8 * 1024**3

        full_deploy = load_deploy_config(_DEPLOY_DIR / "minicpmo_4_5.yaml")
        full_stages = merge_pipeline_deploy(OMNI_PIPELINES[full_deploy.pipeline], full_deploy)
        assert full_stages[0].yaml_engine_args["has_downstream_stages"] is True
        assert full_stages[1].yaml_engine_args["has_downstream_stages"] is True
        assert full_stages[2].yaml_engine_args["has_downstream_stages"] is False
        assert deploy.duplex_session.max_sessions == thinker.yaml_engine_args["max_num_seqs"]

        # Also assert through the structured VllmOmniConfig serving path.
        from vllm_omni.config.omni_config import VllmOmniConfig
        from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

        structured = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES[deploy.pipeline], user_deploy_config=deploy)
        thinker_args = build_engine_args_dict_from_omni_stage_config(structured.stage_by_id(0), model="unused")
        assert thinker_args["has_downstream_stages"] is False

        full_structured = VllmOmniConfig.from_pipeline_config(
            OMNI_PIPELINES[full_deploy.pipeline], user_deploy_config=full_deploy
        )
        assert [
            build_engine_args_dict_from_omni_stage_config(full_structured.stage_by_id(stage_id), model="unused")[
                "has_downstream_stages"
            ]
            for stage_id in (0, 1, 2)
        ] == [True, True, False]


def test_code2wav_model_is_lazily_registered() -> None:
    assert _OMNI_MODELS["MiniCPMO45Code2Wav"] == (
        "minicpmo_4_5",
        "minicpmo_4_5_code2wav",
        "MiniCPMO45Code2Wav",
    )


class TestArchAliases:
    """``hf_architectures`` must cover both the shared and explicit names."""

    @pytest.fixture(scope="class")
    def pipeline(self) -> PipelineConfig:
        return OMNI_PIPELINES[_PIPELINE_KEY]

    def test_shared_minicpmo_alias_present(self, pipeline: PipelineConfig) -> None:
        # MiniCPM-o 4.5 ships ``architectures=["MiniCPMO"]`` in its HF config.
        # Without this alias the arch-fallback path in StageConfigFactory
        # cannot resolve the pipeline.
        assert "MiniCPMO" in pipeline.hf_architectures

    def test_explicit_4_5_arch_present(self, pipeline: PipelineConfig) -> None:
        # Reserve the explicit arch name for future repos that opt into it.
        assert "MiniCPMO45OmniForConditionalGeneration" in pipeline.hf_architectures


class TestHfConfigPredicate:
    """Regression guard for the 2.6 / 4.5 shared-arch routing collision.

    Both MiniCPM-o 2.6 and 4.5 ship ``architectures=["MiniCPMO"]`` in HF
    config. The 4.5 pipeline uses ``hf_config_predicate`` to opt in only
    when ``config.version == "4.5"``; without it, a 2.6 checkpoint would
    intersect on the shared arch and get misrouted into the 4.5 pipeline.
    """

    @pytest.fixture(scope="class")
    def predicate(self):
        pipeline = OMNI_PIPELINES[_PIPELINE_KEY]
        assert pipeline.hf_config_predicate is not None, (
            "MiniCPM-o 4.5 pipeline must declare hf_config_predicate to "
            "avoid misrouting MiniCPM-o 2.6 checkpoints into the 4.5 path."
        )
        return pipeline.hf_config_predicate

    def test_accepts_4_5_string(self, predicate) -> None:
        assert predicate(SimpleNamespace(version="4.5")) is True

    def test_rejects_2_6_string(self, predicate) -> None:
        assert predicate(SimpleNamespace(version="2.6")) is False

    def test_rejects_missing_version(self, predicate) -> None:
        # 1.0 / older checkpoints do not carry ``version`` at all.
        assert predicate(SimpleNamespace()) is False

    def test_rejects_empty_version(self, predicate) -> None:
        assert predicate(SimpleNamespace(version="")) is False


class TestTurnChunkedProfile:
    """Opt-in turn profile whose Talker takes the reply a block of Thinker tokens at a time."""

    def test_variant_only_swaps_the_talker_bridge(self) -> None:
        default = OMNI_PIPELINES[_PIPELINE_KEY]
        variant = OMNI_PIPELINES["minicpmo_4_5_turn_chunked"]
        assert variant.model_type == "minicpmo_4_5_turn_chunked"
        assert variant.get_stage(1).custom_process_input_func.endswith(".llm2tts_chunked")
        assert default.get_stage(1).custom_process_input_func.endswith(".llm2tts")
        assert variant.get_stage(0) == default.get_stage(0)
        assert variant.get_stage(2) == default.get_stage(2)
        assert variant.capabilities == default.capabilities
        assert variant.hf_architectures == ()
        assert variant.duplex_plugin is None
        assert variant.default_deploy_config_name == "minicpmo_4_5_turn_chunked.yaml"

    @pytest.mark.parametrize("platform", ["cuda", "npu"])
    def test_deploy_profile_resolves_to_the_variant(self, platform: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(current_omni_platform, "device_name", platform)
        deploy = load_deploy_config(_DEPLOY_DIR / "minicpmo_4_5_turn_chunked.yaml")
        assert deploy.pipeline == "minicpmo_4_5_turn_chunked"
        assert deploy.session_mode == "turn"
        stages = merge_pipeline_deploy(OMNI_PIPELINES[deploy.pipeline], deploy)
        assert stages[1].custom_process_input_func.endswith(".llm2tts_chunked")
        assert stages[1].yaml_extras["default_sampling_params"]["min_tokens"] == 0
        assert stages[1].yaml_extras["default_sampling_params"]["temperature"] == 0.8
        assert stages[1].yaml_engine_args["recompute_preemption"] == "fail"
        if platform == "cuda":
            engine_args = stages[1].yaml_engine_args
            assert engine_args["kv_cache_memory_bytes"] == engine_args["max_num_seqs"] * 256 * 2**20

        turn = load_deploy_config(_DEPLOY_DIR / "minicpmo_4_5_turn.yaml")
        turn_stages = merge_pipeline_deploy(OMNI_PIPELINES[turn.pipeline], turn)
        assert turn_stages[1].custom_process_input_func.endswith(".llm2tts")
        assert turn_stages[1].yaml_extras["default_sampling_params"]["min_tokens"] == 50
        assert "recompute_preemption" not in turn_stages[1].yaml_engine_args
