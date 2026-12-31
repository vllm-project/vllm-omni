# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path, minicpmo_5_5_deploy, stage_config_path_for_run_level
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.canvas import Canvas, apply_canvas_positions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import OPTIONS_KEY, DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin, frame_grid, vision_slots
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tools import TOOLS, tool_definitions
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_REPO_ROOT = Path(__file__).resolve().parents[4]


def test_pipeline():
    cfg = SimpleNamespace(text_model_type="qwen3_5_moe_text")
    pipeline = resolve_pipeline_config("minicpmo_5_5", cfg)
    assert resolve_pipeline_config("minicpmo_5_5", SimpleNamespace(text_model_type="qwen3")) is None
    assert pipeline.hf_config_predicate(cfg)
    assert not pipeline.hf_config_predicate(SimpleNamespace(text_model_type="qwen3"))
    assert {"MiniCPMO", "MiniCPMO5_5"}.issubset(pipeline.hf_architectures)


@pytest.fixture
def checkpoint_factory(monkeypatch):
    from vllm_omni.config.config_factory import StageConfigFactory

    cfg = SimpleNamespace(text_model_type="qwen3_5_moe_text", architectures=["MiniCPMO"])
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **kw: cfg)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **kw: "minicpmo")
    return StageConfigFactory


def test_npu_turn_deployment(monkeypatch, checkpoint_factory):
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "turn")
    path = get_deploy_config_path("minicpmo_5_5.yaml")
    pipeline = checkpoint_factory.get_pipeline_config("checkpoint", True, path)
    assert pipeline.model_type == "minicpmo_5_5_turn"
    assert pipeline.duplex_plugin is None
    deploy = load_deploy_config(path)
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert all(stage.session_mode == "turn" for stage in stages)
    assert not deploy.cuda_mps
    thinker, talker, vocoder = (stage.yaml_engine_args for stage in stages)
    codec = deploy.connectors["connector_of_shared_memory"]["extra"]
    assert codec["codec_chunk_frames"] == 50
    assert codec["codec_left_context_frames"] == 3
    assert [stage.yaml_runtime["devices"] for stage in stages] == ["0,1", "0", "1"]
    assert thinker["tensor_parallel_size"] == 2
    assert thinker["attention_config"] == {}
    assert thinker["skip_mm_profiling"] is True
    assert thinker["max_num_batched_tokens"] == 2048
    assert thinker["kv_cache_memory_bytes"] == 4294967296
    assert talker["kv_cache_memory_bytes"] == 2147483648
    assert not talker.get("attention_backend")
    assert stages[1].yaml_extras["default_sampling_params"]["stop_token_ids"] == [6561]
    assert stages[2].yaml_runtime["num_replicas"] == 1
    assert not stages[2].yaml_runtime.get("env")
    assert codec["codec_first_chunk_frames"] == 50
    assert not codec.get("enable_hift_graph") and not codec.get("enable_cfm_graph")
    for args in (thinker, talker, vocoder):
        assert args["max_num_seqs"] == 16 and args["enforce_eager"]
        assert args["compilation_config"]["cudagraph_mode"] == "NONE"
        assert not args.get("speculative_config")
        assert not args.get("additional_config")


def test_npu_thinker_duplex_deployment(monkeypatch, checkpoint_factory):
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "thinker")
    path = get_deploy_config_path("minicpmo_5_5.yaml")
    pipeline = checkpoint_factory.get_pipeline_config("checkpoint", True, path)
    assert pipeline.model_type == "minicpmo_5_5_thinker_only"
    assert pipeline.duplex_plugin is not None
    deploy = load_deploy_config(path)
    (stage,) = merge_pipeline_deploy(pipeline, deploy)
    assert stage.session_mode == "duplex"
    assert stage.yaml_runtime["devices"] == "0,1"
    args = stage.yaml_engine_args
    assert args["tensor_parallel_size"] == 2
    assert args["enforce_eager"] is True
    assert args["attention_config"] == {}
    assert args["skip_mm_profiling"] is True
    assert args["max_num_seqs"] == deploy.duplex_session.max_sessions == 8
    assert args["max_model_len"] == 8192
    assert args["kv_cache_memory_bytes"] == 1610612736
    assert args["hf_overrides"]["duplex_audio_encoder_cuda_graph_batch_sizes"] == []
    assert args["compilation_config"]["cudagraph_mode"] == "NONE"


@pytest.mark.parametrize("platform", ["cuda", "npu"])
@pytest.mark.parametrize("level", ["core_model", "advanced_model"])
def test_ci_turn_deployment(monkeypatch, checkpoint_factory, platform, level):
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "duplex")
    path = minicpmo_5_5_deploy("turn")
    assert load_deploy_config(get_deploy_config_path("minicpmo_5_5.yaml")).session_mode == "duplex"
    config = stage_config_path_for_run_level(path, level)
    assert config is not None
    pipeline = checkpoint_factory.get_pipeline_config("checkpoint", True, config)
    assert pipeline.model_type == "minicpmo_5_5_turn"
    assert pipeline.duplex_plugin is None
    deploy = load_deploy_config(config)
    stages = merge_pipeline_deploy(pipeline, deploy)
    thinker, talker, vocoder = (stage.yaml_engine_args for stage in stages)
    codec = deploy.connectors["connector_of_shared_memory"]["extra"]
    assert codec["codec_chunk_frames"] == 50
    assert codec["codec_left_context_frames"] == 3
    assert deploy.cuda_mps == (platform == "cuda")
    if platform == "cuda":
        assert [stage.yaml_runtime["devices"] for stage in stages] == ["0", "1", "1,1"]
        assert thinker["tensor_parallel_size"] == 1
        assert thinker["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        assert talker["speculative_config"]["method"] == "ngram"
        assert stages[2].yaml_runtime["num_replicas"] == 2
        assert stages[2].yaml_runtime["env"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "50"
        assert codec["enable_hift_graph"] and codec["enable_cfm_graph"]
    else:
        assert [stage.yaml_runtime["devices"] for stage in stages] == ["0,1", "0", "1"]
        assert thinker["tensor_parallel_size"] == 2
        assert thinker["attention_config"] == {}
        assert thinker["skip_mm_profiling"] is True
        assert thinker["max_num_batched_tokens"] == 2048
        assert thinker["kv_cache_memory_bytes"] == 4294967296
        assert talker["kv_cache_memory_bytes"] == 2147483648
        assert not talker.get("attention_backend")
        assert stages[1].yaml_extras["default_sampling_params"]["stop_token_ids"] == [6561]
        assert stages[2].yaml_runtime["num_replicas"] == 1
        assert not stages[2].yaml_runtime.get("env")
        assert codec["codec_first_chunk_frames"] == 50
        assert not codec.get("enable_hift_graph") and not codec.get("enable_cfm_graph")
        for args in (thinker, talker, vocoder):
            assert args["max_num_seqs"] == 16 and args["enforce_eager"]
            assert args["compilation_config"]["cudagraph_mode"] == "NONE"
            assert not args.get("speculative_config")
            assert not args.get("additional_config")
    for stage in stages:
        assert stage.session_mode == "turn"
        assert (stage.yaml_engine_args.get("load_format") == "dummy") == (level == "core_model")


def test_npu_thinker_duplex_ci_deployment(monkeypatch, checkpoint_factory):
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    path = minicpmo_5_5_deploy(
        "thinker", updates={"duplex_session.max_sessions": 2, "stages": {0: {"max_num_seqs": 2}}}
    )
    pipeline = checkpoint_factory.get_pipeline_config("checkpoint", True, path)
    assert pipeline.model_type == "minicpmo_5_5_thinker_only"
    assert pipeline.duplex_plugin is not None
    deploy = load_deploy_config(path)
    (stage,) = merge_pipeline_deploy(pipeline, deploy)
    assert stage.session_mode == "duplex"
    assert stage.yaml_runtime["devices"] == "0,1"
    args = stage.yaml_engine_args
    assert args["tensor_parallel_size"] == 2
    assert args["enforce_eager"] is True
    assert args["attention_config"] == {}
    assert args["skip_mm_profiling"] is True
    assert args["max_num_seqs"] == deploy.duplex_session.max_sessions == 2
    assert args["kv_cache_memory_bytes"] == 1610612736
    assert args["hf_overrides"]["duplex_audio_encoder_cuda_graph_batch_sizes"] == []
    assert args["compilation_config"]["cudagraph_mode"] == "NONE"


def test_ascend_910b2_duplex_recipe_deployment(monkeypatch):
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    deploy = load_deploy_config(_REPO_ROOT / "recipes/OpenBMB/MiniCPM-o-5_5-910B2.yaml")
    stages = merge_pipeline_deploy(OMNI_PIPELINES[deploy.pipeline], deploy)
    assert [stage.yaml_runtime["devices"] for stage in stages] == ["0,1", "0", "1"]
    assert stages[0].yaml_engine_args["tensor_parallel_size"] == 2
    assert stages[0].yaml_engine_args["attention_config"] == {}
    assert stages[0].yaml_engine_args["skip_mm_profiling"] is True
    assert stages[1].yaml_engine_args["enforce_eager"] is True
    assert not stages[1].yaml_engine_args.get("speculative_config")
    assert stages[2].yaml_engine_args["additional_config"]["code2wav_enable_npu_graph"] is True


@pytest.mark.parametrize("mode", ["duplex", "turn", "thinker", "thinker_tp1"])
def test_default_pipeline(monkeypatch, checkpoint_factory, mode):
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", mode)
    path = get_deploy_config_path("minicpmo_5_5.yaml")
    pipeline = checkpoint_factory.get_pipeline_config("checkpoint", True)
    explicit = checkpoint_factory.get_pipeline_config("checkpoint", True, path)
    deploy = load_deploy_config(path)
    assert pipeline.default_deploy_config_name == "minicpmo_5_5.yaml"
    assert deploy.pipeline == pipeline.model_type == explicit.model_type
    assert pipeline.stages == explicit.stages
    assert (pipeline.duplex_plugin is not None) == (mode != "turn")
    assert deploy.cuda_mps == (mode == "turn")
    stages = merge_pipeline_deploy(pipeline, deploy)
    if mode in ("thinker", "thinker_tp1"):
        assert deploy.session_mode == "duplex"
        assert not deploy.async_chunk and not deploy.connectors
        (stage,) = stages
        args = stage.yaml_engine_args
        assert args["max_num_seqs"] == deploy.duplex_session.max_sessions == 8
        assert args["dtype"] == "bfloat16"
        if mode == "thinker":
            assert stage.yaml_runtime["devices"] == "0,1"
            assert args["tensor_parallel_size"] == 2
            assert args["enforce_eager"] is True
            assert args["max_model_len"] == 98304
        else:
            from vllm.config import CUDAGraphMode

            from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

            assert stage.yaml_runtime["devices"] == "0"
            structured = checkpoint_factory.create_from_model(
                "checkpoint", trust_remote_code=True, cli_overrides={}, deploy_config_path=None
            )
            actual = _project_omni_stage_engine_args(structured.stage_by_id(0))
            assert actual["tensor_parallel_size"] == 1
            assert actual["enforce_eager"] is False
            assert actual["max_model_len"] == 32768
            assert actual["hf_overrides"]["duplex_audio_encoder_cuda_graph"] is False
            graphs = actual["compilation_config"]
            assert graphs.mode == 0
            assert graphs.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
            assert graphs.decode_cudagraph_capture_request_sizes == [1]
        return

    assert deploy.session_mode == mode
    assert len(stages) == 3
    assert all(stage.session_mode == mode for stage in stages)
    assert all(stage.yaml_engine_args["max_num_seqs"] == (64 if mode == "turn" else 16) for stage in stages)
    assert deploy.stages[2].num_replicas == (2 if mode == "turn" else 1)
    assert stages[0].yaml_engine_args["dtype"] == "bfloat16"
    assert stages[0].yaml_engine_args["enable_flashinfer_autotune"] is True
    assert not stages[0].yaml_engine_args.get("quantization")
    assert "moe" not in (stages[0].yaml_engine_args.get("quantization_config") or {})
    talker = stages[1].yaml_engine_args
    assert deploy.stages[1].default_sampling_params["stop_token_ids"] == [1]
    assert talker["async_scheduling"] is False
    assert talker["speculative_config"]["method"] == "ngram"
    assert stages[2].yaml_engine_args["model_arch"] == "MiniCPMO55Code2Wav"
    graphs = stages[0].yaml_engine_args["compilation_config"]
    if mode == "turn":
        assert [stage.yaml_runtime["devices"] for stage in stages] == ["0", "1", "1,1"]
        assert stages[0].yaml_engine_args["gpu_memory_utilization"] == 0.93
        assert talker["gpu_memory_utilization"] + 2 * stages[2].yaml_engine_args["gpu_memory_utilization"] < 1
        assert stages[0].yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 15
        assert graphs["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        assert max(graphs["decode_cudagraph_capture_request_sizes"]) == 64
        assert max(graphs["prefill_cudagraph_capture_token_sizes"]) == 2048
        text_config = stages[0].yaml_engine_args["hf_overrides"]["text_config"]
        assert text_config["architectures"] == ["Qwen3_5MoeForCausalLM"]
        assert stages[0].sampling_constraints["stop_token_ids"] == [248101, 248046]
        extra = deploy.connectors["connector_of_shared_memory"]["extra"]
        assert stages[2].yaml_runtime["env"]["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "50"
        assert extra["enable_hift_graph"] and extra["enable_cfm_graph"]
        assert extra["codec_chunk_frames"] == 50
        assert extra["codec_left_context_frames"] == 3
        assert "codec_first_chunk_frames" not in extra
        assert stages[1].yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 24
        assert extra["token2wav_n_timesteps"] == 10
        assert extra["token2wav_cfg_rate"] == 0.25
    else:
        assert [stage.yaml_runtime["devices"] for stage in stages] == ["0", "1", "1"]
        assert stages[0].yaml_engine_args["tensor_parallel_size"] == 1
        assert stages[0].yaml_engine_args["max_model_len"] == 32768
        assert stages[0].yaml_engine_args["max_num_batched_tokens"] == 2048
        assert stages[0].yaml_engine_args["gpu_memory_utilization"] == 0.94
        assert stages[0].yaml_engine_args["skip_mm_profiling"] is True
        assert graphs["cudagraph_mode"] == "FULL_DECODE_ONLY"
        assert talker["hf_overrides"]["duplex_talker_backbone_graph"] is True
        assert talker["hf_overrides"]["duplex_talker_nonterminal_graph"] is True
        assert talker["hf_overrides"]["duplex_talker_unit_graph"] is False
        assert stages[2].yaml_engine_args["additional_config"]["tts_flow_steps"] == 10


@pytest.mark.parametrize("mode", ["duplex", "turn"])
def test_legacy_explicit_thinker_deploy(tmp_path, monkeypatch, mode):
    from transformers import PretrainedConfig

    from vllm_omni.config.config_factory import StageConfigFactory

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", mode)
    cfg = PretrainedConfig(model_type="minicpmo", text_model_type="qwen3_5_moe_text", architectures=["MiniCPMO"])
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **kw: cfg)
    monkeypatch.setattr(StageConfigFactory, "get_top_level_hf_config", lambda **kw: cfg)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **kw: "minicpmo")
    path = tmp_path / "legacy.yaml"
    path.write_text(
        "pipeline: minicpmo_5_5\nsession_mode: duplex\nasync_chunk: false\nstages:\n"
        '  - stage_id: 0\n    tensor_parallel_size: 2\n    devices: "0,1"\n'
    )
    pipeline = StageConfigFactory.get_pipeline_config("checkpoint", True, str(path))
    (stage,) = merge_pipeline_deploy(pipeline, load_deploy_config(path))
    assert stage.session_mode == "duplex" and pipeline.duplex_plugin
    assert stage.yaml_engine_args["tensor_parallel_size"] == 2
    assert stage.yaml_runtime["devices"] == "0,1"


def test_canvas_chunked_prefill_and_decode():
    assert vision_slots(frame_grid(448, 448)) == 66
    assert vision_slots(frame_grid(1280, 720)) == 68
    canvas = Canvas.build(10, 0, [1, 2, 0, 0, 0, 0, 3, 1], [(8, 8)], 2, 3)
    expected = torch.tensor(
        [[10, 11, 11, 11, 11, 11, 11, 14], [10, 10, 11, 11, 12, 12, 13, 14], [10, 10, 11, 12, 11, 12, 13, 14]]
    )
    assert torch.equal(torch.cat([canvas.slice(10, 3), canvas.slice(13, 5)], dim=1), expected)
    assert canvas.slice(18, 1).tolist() == [[15]] * 3
    assert Canvas.build(19, canvas.delta, [4], [], 2, 3).positions.tolist() == [[16]] * 3
    with pytest.raises(ValueError, match="grid"):
        Canvas.build(1, 0, [2, 0, 3], [(8, 8)], 2, 3)


def test_canvas_positions_follow_batch_order_and_expire_after_forward():
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer

    canvas = Canvas.build(0, 0, [2, 0, 0, 0, 0, 3], [(8, 8)], 2, 3)
    cache = OmniIntermediateBuffer(max_num_reqs=3)
    buffers = cache.gather(SimpleNamespace(idx_mapping_np=[2, 1, 0]))
    cache.update(0, {"canvas_positions": canvas.slice(2, 4)})
    cache.update(2, {"canvas_positions": canvas.slice(6, 1)})
    positions = torch.full((3, 8), -1)
    apply_canvas_positions(positions, buffers, [1, 2, 4])
    assert positions[:, 0].tolist() == [3, 3, 3]
    assert torch.equal(positions[:, 3:7], canvas.positions[:, 2:])
    assert (positions[:, [1, 2, 7]] == -1).all()
    assert all("canvas_positions" not in buf for buf in cache.buffers)

    buffers = cache.gather(SimpleNamespace(idx_mapping_np=[0, 2]))
    cache.update(2, {"canvas_positions": canvas.slice(7, 1)})
    positions.fill_(-1)
    apply_canvas_positions(positions, buffers, [1, 1])
    assert (positions[:, 0] == -1).all()
    assert positions[:, 1].tolist() == [4, 4, 4]


@pytest.mark.parametrize("shape", [(3, 2), (1, 1)])
def test_canvas_positions_reject_mismatched_slice_before_copy(shape):
    positions = torch.full((3, 2), -1)
    with pytest.raises(ValueError, match="scheduled request slice"):
        apply_canvas_positions(positions, [{"canvas_positions": torch.zeros(shape)}], [1])
    assert (positions == -1).all()


@pytest.mark.parametrize("slots", [True, False])
def test_append_is_repeatable_and_isolated(slots):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    runtime = {
        OPTIONS_KEY: DuplexOptions(slot_protocol=slots, force_listen_count=1).model_dump(),
        "duplex_first_append_context_tokens": 5,
    }

    def plan(seq, sid):
        return plugin.plan_append(
            request_id=sid,
            fence=DuplexFence(sid, turn_id=1),
            session_config={"extra_body": {"force_listen_count": 1}},
            runtime_config=runtime,
            seq=seq,
            turn_seq=1,
            payload={"audio": bytes(64000), "format": "pcm_f32le"},
            final=False,
            sampling_params=None,
        ).prompt

    for seq, sid in [(1, "A"), (1, "B"), (1, "A"), (2, "A"), (1, "A")]:
        prompt = plan(seq, sid)
        info = prompt["model_intermediate_buffer"]["duplex"]
        expected = 16 + 3 * slots if seq == 1 else 13 + 4 * slots
        assert len(prompt["prompt_token_ids"]) == info["scheduler_token_budget"] == expected
        assert bool(info["payload"].get("force_listen")) == (seq == 1)


@pytest.mark.parametrize("mode", ["basic", "context"])
async def test_reject_sliding_window_at_creation(mode):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    config = DuplexSessionConfig(modalities=("text",), extra_body={"sliding_window_mode": mode})
    with pytest.raises(DuplexRuntimeConfigError) as exc:
        await plugin.prepare_runtime_config(config)
    assert exc.value.code == "unsupported_sliding_window"


@pytest.mark.parametrize("slots", [True, False])
async def test_session_framing_is_fixed_at_creation(slots):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    config = DuplexSessionConfig(modalities=("text",), extra_body={"slot_protocol": slots})
    runtime = await plugin.prepare_runtime_config(config)
    assert runtime["duplex_window_config"]["sliding_window_mode"] == "off"
    assert plugin.runtime_config_for_update(config, runtime)[OPTIONS_KEY]["slot_protocol"] is slots

    update = DuplexSessionConfig(extra_body={"slot_protocol": not slots})
    with pytest.raises(DuplexRuntimeConfigError) as exc:
        plugin.runtime_config_for_update(update, runtime)
    assert exc.value.code == "slot_protocol_update_unsupported"
    assert runtime[OPTIONS_KEY]["slot_protocol"] is slots


async def test_bad_option_update_reports_a_client_error():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    runtime = await plugin.prepare_runtime_config(DuplexSessionConfig(modalities=("text",)))
    with pytest.raises(DuplexRuntimeConfigError, match="ls_speak_threshold"):
        plugin.runtime_config_for_update(DuplexSessionConfig(extra_body={"ls_speak_threshold": 1.1}), runtime)
    with pytest.raises(DuplexRuntimeConfigError, match="sampling_dtype"):
        plugin.runtime_config_for_update(DuplexSessionConfig(extra_body={"sampling_dtype": "int8"}), runtime)
    assert runtime[OPTIONS_KEY]["ls_speak_threshold"] == 0.3


def test_media_only_input_capabilities():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    capabilities = plugin.capabilities(max_sessions=2)
    assert capabilities.accepts_input_modality("audio")
    assert capabilities.accepts_input_modality("video")
    assert not capabilities.accepts_input_modality("text")
    assert not capabilities.supports_chat_completions


async def test_session_sampling_overrides_and_reset():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    config = DuplexSessionConfig(modalities=("text",), top_k=7, top_p=0.75)
    runtime = await plugin.prepare_runtime_config(config)

    def check(runtime, k, p):
        for values in (runtime[OPTIONS_KEY], runtime["duplex_stage_sampling_params"]["0"]):
            assert (values["top_k"], values["top_p"]) == (k, p)

    check(runtime, 7, 0.75)
    config.apply_realtime_update({"top_p": 0.6})
    runtime = plugin.runtime_config_for_update(config, runtime)
    check(runtime, 7, 0.6)
    config.apply_realtime_update({"top_k": None, "top_p": None})
    runtime = plugin.runtime_config_for_update(config, runtime)
    check(runtime, 100, 0.8)
    config.apply_realtime_update({"top_k": 4, "extra_body": {"top_k": 3, "top_p": 0.9}})
    check(plugin.runtime_config_for_update(config, runtime), 4, 0.9)


@pytest.mark.parametrize(
    "config",
    [
        DuplexSessionConfig(modalities=("text",), max_tokens=2),
        DuplexSessionConfig(modalities=("text",), extra_body={"max_new_speak_tokens_per_chunk": 2}),
    ],
)
async def test_reject_spoken_budget_without_room_for_turn_eos(config):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    with pytest.raises(DuplexRuntimeConfigError, match="max_new_speak_tokens_per_chunk"):
        await plugin.prepare_runtime_config(config)


@pytest.mark.parametrize("reset", [None, "inf"])
@pytest.mark.parametrize("with_tools,default,overhead", [(False, 20, 0), (True, 24, 50)])
async def test_session_token_budget_reset(reset, with_tools, default, overhead):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    config = DuplexSessionConfig(modalities=("text",), max_tokens=3)
    runtime = await plugin.prepare_runtime_config(config)
    if with_tools:
        tools = [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]
        config.extra_body["realtime_tools"] = tools
        runtime[TOOLS] = tool_definitions(tools)

    for update, expected in [
        ({"temperature": 0.5}, 3),
        ({"max_output_tokens": reset}, default),
        ({"max_output_tokens": 4, "extra_body": {"max_new_speak_tokens_per_chunk": 7}}, 7),
    ]:
        config.apply_realtime_update(update)
        runtime = plugin.runtime_config_for_update(config, runtime)
        assert runtime[OPTIONS_KEY]["max_new_speak_tokens_per_chunk"] == expected
        assert runtime["duplex_stage_max_tokens"]["0"] == expected + overhead


@pytest.mark.asyncio
async def test_proactive_speech_is_per_session():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    config = DuplexSessionConfig(modalities=("text",), extra_body={"allow_proactive_speech": True})
    proactive = await plugin.prepare_runtime_config(config)
    ordinary = await plugin.prepare_runtime_config(DuplexSessionConfig(modalities=("text",)))
    assert proactive[OPTIONS_KEY]["allow_proactive_speech"] is True
    assert ordinary[OPTIONS_KEY]["allow_proactive_speech"] is False
    config.apply_realtime_update({"extra_body": {"allow_proactive_speech": False}})
    updated = plugin.runtime_config_for_update(config, proactive)
    assert updated[OPTIONS_KEY]["allow_proactive_speech"] is False
    assert proactive[OPTIONS_KEY]["allow_proactive_speech"] is True


def test_session_update_preserves_other_parameters():
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    original = DuplexOptions(sampling_dtype="float32", ls_decision_mode="binary_sample", slot_protocol=False, top_k=5)
    runtime = {
        OPTIONS_KEY: original.model_dump(),
        "duplex_window_config": {},
        "duplex_listen_prob_scale": 1.0,
        "duplex_listen_top_k": 0,
    }
    new = plugin.runtime_config_for_update(DuplexSessionConfig(top_k=5, extra_body={"top_p": 0.6}), runtime)
    assert new[OPTIONS_KEY] == {**original.model_dump(), "top_p": 0.6}
    assert new["duplex_stage_sampling_params"]["0"]["top_k"] == 5
    assert runtime[OPTIONS_KEY] == original.model_dump()


@pytest.mark.parametrize("mode", ["binary", "binary_sample"])
def test_decision_masks_and_invalid_logits(mode):
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    opts = DuplexOptions(ls_decision_mode=mode, temperature=0)
    for a, b in [(float("nan"), 1), (1, torch.inf), (-torch.inf, -torch.inf)]:
        with pytest.raises(FloatingPointError):
            sampler.decision(torch.tensor([a, b]), opts, [], None)
    assert sampler.decision(torch.tensor([-torch.inf, 1]), opts, [], None) == 1
    assert sampler.decision(torch.tensor([1, -torch.inf]), opts, [], None) == 0
    assert sampler.text(torch.tensor([6.0, 5.0, 1.0, 2.0, 4.0, 3.0]), opts, [], (4,), None) == 5


def test_speak_threshold_preserves_python_precision():
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    logits = torch.zeros(2)
    assert sampler.decision(logits, DuplexOptions(ls_speak_threshold=0.5 - 1e-9), [], None) == sampler.speak
    assert sampler.decision(logits, DuplexOptions(ls_speak_threshold=0.5), [], None) == sampler.listen
    fp32 = DuplexOptions(sampling_dtype="float32", ls_speak_threshold=0.5 - 1e-9)
    assert sampler.decision(logits, fp32, [], None) == sampler.listen


@pytest.fixture
def sampling_draws(monkeypatch):
    draws = []

    def capture(probs, num_samples, *, generator):
        draws.append(probs)
        return torch.tensor([3])

    monkeypatch.setattr(torch, "multinomial", capture)
    return draws


@pytest.mark.parametrize("dtype,expected", [(torch.bfloat16, [3, 4, 5]), (torch.float32, [3, 4])])
def test_text_top_p_uses_lm_head_precision(sampling_draws, dtype, expected):
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    logits = torch.tensor([1, 1, -1, 0, -3 / 32, -17 / 32], dtype=dtype)
    sampler.text(logits, DuplexOptions(), [], (), None)
    boundary, text = sampling_draws
    assert boundary.dtype == text.dtype == dtype
    assert boundary[sampler.chunk_eos] > 0
    assert text.nonzero().flatten().tolist() == expected


def test_float32_sampling_upcasts_both_draws(sampling_draws):
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    logits = torch.tensor([1, 1, -1, 0, -3 / 32, -17 / 32], dtype=torch.bfloat16)
    sampler.text(logits, DuplexOptions(sampling_dtype="float32"), [], (), None)
    boundary, text = sampling_draws
    assert boundary.dtype == text.dtype == torch.float32
    assert text.nonzero().flatten().tolist() == [3, 4]


def test_text_top_k_includes_tied_tokens(sampling_draws):
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    logits = torch.tensor([0.0, 0.0, -1.0, 1.0, 1.0, 0.0])
    sampler.text(logits, DuplexOptions(top_k=1), [], (), None)
    assert sampling_draws[-1].tolist() == [0, 0, 0, 0.5, 0.5, 0]
    sampling_draws.clear()
    fp32 = DuplexOptions(top_k=1, sampling_dtype="float32")
    assert sampler.text(logits, fp32, [], (), None) == 3
    assert len(sampling_draws) == 1


@pytest.mark.parametrize("audio", [False, True])
def test_deployment_modalities(monkeypatch, audio):
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "thinker")
    path = get_deploy_config_path("minicpmo_5_5_audio.yaml" if audio else "minicpmo_5_5.yaml")
    deploy = load_deploy_config(path)
    pipeline = OMNI_PIPELINES[deploy.pipeline]
    stages = merge_pipeline_deploy(pipeline, deploy)
    expected_devices = ["0,1", "0", "1"] if audio else ["0,1"]
    assert [stage.yaml_runtime["devices"] for stage in stages] == expected_devices
    thinker = stages[0].yaml_engine_args
    assert thinker["tensor_parallel_size"] == 2
    assert thinker["enforce_eager"] is True
    for stage in stages[1:]:
        assert thinker["gpu_memory_utilization"] + stage.yaml_engine_args["gpu_memory_utilization"] < 1
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    plugin.configure_pipeline(pipeline)
    caps = plugin.deployment_capabilities(max_sessions=1)
    assert caps.emits_audio == audio
    assert not caps.supports_action_capture
    assert not caps.supports_chat_completions


@pytest.mark.parametrize("platform", ["cuda", "npu"])
def test_tp2_speech_deployment(monkeypatch, platform):
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_kstep_contract import talker_kstep_frames

    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    deploy = load_deploy_config(get_deploy_config_path("minicpmo_5_5_audio.yaml"))
    stages = merge_pipeline_deploy(OMNI_PIPELINES[deploy.pipeline], deploy)
    assert all(s.yaml_engine_args["max_num_seqs"] == deploy.duplex_session.max_sessions == 8 for s in stages)
    talker, vocoder = (s.yaml_engine_args for s in stages[1:])
    assert vocoder["additional_config"]["tts_cache_setup"]
    assert vocoder["additional_config"]["tts_first_flush_min"] == 8
    step = talker_kstep_frames(stages[1].model_stage, talker.get("speculative_config"))
    stop_ids = stages[1].yaml_extras["default_sampling_params"]["stop_token_ids"]
    if platform == "cuda":
        codec = deploy.connectors["connector_of_shared_memory"]["extra"]
        assert talker["kv_cache_memory_bytes"] == 4294967296
        assert step == codec["codec_first_chunk_frames"] == 13
        assert codec["codec_chunk_frames"] == 25
        assert talker["async_scheduling"] is False
        assert 1 in stop_ids
        assert not talker["enforce_eager"]
        assert talker["hf_overrides"]["duplex_talker_backbone_graph"] is True
        assert talker["hf_overrides"]["duplex_talker_nonterminal_graph"] is True
        assert talker["hf_overrides"]["duplex_talker_unit_graph"] is False
    else:
        assert step == 0 and talker["enforce_eager"]
        assert stop_ids == [6561]
        assert not talker.get("attention_backend")


@pytest.mark.parametrize(("stage_id", "expected_dims"), [(0, 3), (1, 0)], ids=["thinker", "talker"])
def test_audio_pipeline_mrope_dims(stage_id, expected_dims):
    from transformers import PretrainedConfig
    from vllm.config import ModelConfig
    from vllm.transformers_utils.config import mrope_num_dims

    name = "minicpmo_5_5_audio"
    deploy = load_deploy_config(get_deploy_config_path(name + ".yaml"))
    stage = merge_pipeline_deploy(OMNI_PIPELINES[name], deploy)[stage_id]

    config = PretrainedConfig()
    config.text_config = PretrainedConfig()
    for cfg in (config, config.text_config):
        cfg.rope_parameters = {"rope_type": "default", "mrope_section": [11, 11, 10]}
    ModelConfig._apply_dict_overrides(config, stage.yaml_engine_args.get("hf_overrides") or {})
    assert mrope_num_dims(config) == expected_dims


@pytest.mark.parametrize("prefix", [True, False])
def test_vocoder_settings_survive_pipeline_merge(prefix, tmp_path):
    name = "minicpmo_5_5_audio"
    config = get_deploy_config_path(name + ".yaml")
    with open(config) as f:
        yaml = f.read()
    local = tmp_path / "duplex.yaml"
    local.write_text(yaml.replace("tts_silence_prefix: true", f"tts_silence_prefix: {str(prefix).lower()}"))
    stages = merge_pipeline_deploy(OMNI_PIPELINES[name], load_deploy_config(str(local)))
    assert stages[2].yaml_engine_args["additional_config"]["tts_silence_prefix"] is prefix


@pytest.mark.parametrize(
    "width,height,mode", [(480, 640, "RGB"), (640, 480, "L"), (1280, 720, "RGB"), (639, 361, "RGBA")]
)
def test_video_matches_checkpoint_patch_order(width, height, mode):
    import numpy as np
    from PIL import Image

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import prepare_frame

    image = Image.fromarray(np.random.default_rng(0).integers(256, size=(height, width, 3), dtype=np.uint8))
    image = image.convert(mode)
    frame = prepare_frame(image)
    rows, cols = frame_grid(width, height)
    assert frame["tgt_sizes"][0].tolist() == [[rows, cols]]
    resampled = image.convert("RGB").resize((cols * 14, rows * 14), Image.Resampling.BICUBIC)
    pixels = torch.tensor(np.asarray(resampled), dtype=torch.float32).permute(2, 0, 1)
    patches = torch.nn.functional.unfold((pixels / 255 - 0.5) / 0.5, kernel_size=14, stride=14)
    expected = patches.reshape(3, 14, 14, -1).transpose(2, 3).reshape(3, 14, -1)
    assert frame["pixel_values"][0][0].is_contiguous()
    assert torch.equal(frame["pixel_values"][0][0], expected)


def test_turn_penalty_precedes_chunk_end_draw():
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    logits = torch.tensor([0.0, 0.0, 2.0, 3.0, 1.0])
    options = DuplexOptions(temperature=0, length_penalty=2)
    assert sampler.text(logits, options, [], (), None) == sampler.chunk_eos
    assert logits[sampler.turn_eos] == 3.0


def test_positions_follow_checkpoint_buckets_with_padded_grids():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import DuplexVisionEmbeddings

    grids = torch.tensor([[36, 28], [24, 44], [32, 32]])
    valid = torch.arange(1056) < grids.prod(1, keepdim=True)
    positions = DuplexVisionEmbeddings.get_position_ids(
        SimpleNamespace(num_patches_per_side=70), valid[:, None, :], grids
    )
    boundaries = torch.arange(1 / 70, 1.0, 1 / 70)
    for mask, (h, w), ids in zip(valid, grids, positions):
        y = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / h), boundaries, right=True)
        x = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / w), boundaries, right=True)
        assert torch.equal(ids[mask], (y[:, None] * 70 + x).flatten())
        assert not ids[~mask].any()


@pytest.mark.parametrize(
    "ids, expected",
    [
        ([90, 1, 3, 8, 4, 3, 9, 4, 7], [90, 1, 11, 3, 8, 4, 3, 9, 4, 12, 13, 7, 14, 15]),
        ([5, 2, 1, 7, 7], [5, 16, 2, 1, 13, 7, 7, 14, 15]),
        ([5, 2, 1, 3, 8, 4], [5, 16, 2, 1, 11, 3, 8, 4, 12, 15]),
    ],
)
def test_slot_boundaries_preserve_embeddings(ids, expected):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import (
        DuplexSlotTokenIds,
        MiniCPMO55Stage0DuplexRuntime,
    )

    runtime = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    runtime.unit_token_id, runtime.unit_end_token_id = 1, 2
    runtime.image_start_token_id, runtime.image_end_token_id = 3, 4
    runtime.slot_ids = DuplexSlotTokenIds(11, 12, 13, 14, 15, 16)
    runtime._embed_token = lambda token: torch.tensor([[token]])
    embeds = torch.tensor(ids).view(-1, 1)
    state = SimpleNamespace(prepared_inputs_embeds=embeds, prepared_result={})
    result = runtime._insert_slot_tokens({"input_token_ids": ids, "inputs_embeds": embeds}, state)
    assert result["input_token_ids"] == expected == state.prepared_input_token_ids
    assert result["inputs_embeds"].flatten().tolist() == expected
    assert state.prepared_inputs_embeds is result["inputs_embeds"]
    assert state.prepared_result["num_input_tokens"] == len(expected)


@pytest.mark.parametrize("legacy", [False, True])
async def test_reject_initial_user_text_with_tools(legacy):
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    extra: dict[str, object] = {"realtime_tools": [{"type": "function", "name": "ask"}]}
    if legacy:
        extra["duplex_initial_user_text"] = "hello"
    config = DuplexSessionConfig(modalities=("text",), initial_user_text=None if legacy else "hello", extra_body=extra)
    with pytest.raises(DuplexRuntimeConfigError, match="initial_user_text"):
        await plugin.prepare_runtime_config(config)


def _import_thinker():
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5", exc_type=ModuleNotFoundError)
    from vllm_omni.model_executor.models.minicpmo_5_5 import thinker

    return thinker


@pytest.mark.parametrize(("second_width", "grid_device"), [(224, "cpu"), (448, "meta")])
def test_vision_merger_grid_device_for_padded_batches(monkeypatch, second_width, grid_device):
    thinker_mod = _import_thinker()
    DuplexThinker, MiniCPMO5_5 = thinker_mod.DuplexThinker, thinker_mod.MiniCPMO5_5

    grids = torch.tensor([[4, 4], [4, second_width // 56]])
    frames = [torch.empty(3, 14, width, device="meta") for width in (224, second_width)]
    data = {"pixel_values": frames, "tgt_sizes": grids}

    def encode(self, batch, mode):
        assert mode == "16x"
        assert batch["tgt_sizes"].device.type == grid_device
        assert batch["pixel_values"] is frames
        return []

    monkeypatch.setattr(MiniCPMO5_5, "get_vision_hidden_states", encode)
    thinker = DuplexThinker.__new__(DuplexThinker)
    assert thinker.get_vision_hidden_states(data) == []
    assert data["tgt_sizes"] is grids


@pytest.mark.parametrize(
    ("width", "height", "target_width", "target_height"),
    [(640, 360, 616, 336), (960, 540, 616, 336), (31, 37, 47, 48), (111, 79, 56, 79), (77, 1, 63, 3)],
)
def test_integer_camera_resize_matches_pillow(width, height, target_width, target_height):
    import numpy as np
    from PIL import Image

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import resize_filters, resize_rgb

    data = np.random.default_rng(22).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    expected = Image.fromarray(data).resize((target_width, target_height), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(data)
    actual = resize_rgb(pixels, target_height, target_width, resize_filters(pixels, target_height, target_width))
    np.testing.assert_array_equal(actual.numpy(), np.asarray(expected))


@pytest.mark.parametrize(
    ("height", "width", "decoded", "device_resize"),
    [(359, 639, (639, 359), True), (719, 1279, (640, 360), True), (345, 615, (615, 345), False)],
)
def test_byte_camera_upload_matches_pillow(monkeypatch, height, width, decoded, device_resize):
    from io import BytesIO

    import numpy as np
    from PIL import Image

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    shape = (height, width, 3)
    data = np.random.default_rng(5).integers(0, 256, size=shape, dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, format="JPEG")
    image = Image.open(BytesIO(buffer.getvalue()))
    rows, cols = frame_grid(*image.size)
    size = (cols * 14, rows * 14)
    image.draft("RGB", size)
    assert image.size == decoded
    expected = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BICUBIC))

    allocate = torch.empty

    def host_buffer(*args, **kwargs):
        assert kwargs.pop("pin_memory")
        return allocate(*args, **kwargs)

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker._scaled_jpeg = worker._pinned_camera_bytes = True
    worker.device = "cpu"
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", host_buffer)
        frames = worker._preprocess_frames([Image.open(BytesIO(buffer.getvalue()))])
    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_encode_processed_vision_batch", lambda self, items: items)
    encoded = worker._encode_processed_vision_batch(frames)
    assert ("camera_grid" in frames[0]) == device_resize
    assert frames[0]["pixel_values"][0][0].dtype == torch.uint8
    assert encoded[0]["tgt_sizes"][0].tolist() == [[rows, cols]]
    pixels = encoded[0]["pixel_values"][0][0]
    unpacked = pixels.view(3, 14, rows, cols, 14).permute(2, 1, 3, 4, 0).reshape(*expected.shape)
    assert torch.equal(unpacked, torch.tensor(expected, dtype=torch.float32).div_(255).sub_(0.5).div_(0.5))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
async def test_scaled_camera_grid_matches_scheduled_slots(fmt):
    from io import BytesIO

    import pybase64
    from PIL import Image

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    buf = BytesIO()
    Image.new("RGB", (1919, 1079), "red").save(buf, format=fmt)
    frames = [pybase64.b64encode(buf.getvalue()).decode("ascii")]
    plugin = MiniCPMO55DuplexPlugin(lambda *args: None)
    config = DuplexSessionConfig(modalities=("text",))
    runtime = await plugin.prepare_runtime_config(config)
    prompt = plugin.plan_append(
        request_id="A",
        fence=DuplexFence("A", turn_id=1),
        session_config={},
        runtime_config=runtime,
        seq=1,
        turn_seq=1,
        payload={"audio": bytes(64000), "format": "pcm_f32le", "video_frames": frames},
        final=False,
        sampling_params=None,
    ).prompt
    payload = prompt["model_intermediate_buffer"]["duplex"]["payload"]
    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker._scaled_jpeg = True
    prepared = worker._prepare_vision_payload(tuple(frames))
    grid = frame_grid(1919, 1079)
    assert payload["frame_grids"] == [grid]
    assert prepared[0]["tgt_sizes"][0].tolist() == [list(grid)]
    assert prepared[0]["pixel_values"][0][0].shape == (3, 14, 14 * grid[0] * grid[1])
    assert vision_slots(grid) == 68
    red, green, blue = prepared[0]["pixel_values"][0][0]
    assert red.min() > 0.95 and green.max() < -0.95 and blue.max() < -0.95


def test_reference_cache_is_content_keyed_and_does_not_alias():
    import numpy as np

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    calls = []

    def encode(batch):
        calls.append(batch)
        return torch.ones((2, 3))

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker._cache_ref_audio = True
    worker.processor = SimpleNamespace(process_audio=lambda batch: batch)
    worker.stage_model = worker.thinker = SimpleNamespace(get_audio_embedding=encode)
    ref = np.zeros(16000, dtype=np.float32)
    worker._stage_ref_audio_embeddings(ref).zero_()
    assert worker._stage_ref_audio_embeddings(ref.copy()).sum() == 6
    assert len(calls) == 1
    worker._stage_ref_audio_embeddings(ref.reshape(2, -1))
    assert len(calls) == 2
    worker._stage_ref_audio_embeddings(ref.view(np.int32))
    assert len(calls) == 3
    ref[0] = 1.0
    worker._stage_ref_audio_embeddings(ref)
    assert len(calls) == 4


@pytest.mark.parametrize("checkpoint_format", [True, False])
@torch.no_grad()
def test_weight_reload_invalidates_duplex_caches(checkpoint_format):
    import numpy as np
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading
    from vllm.model_executor.models.utils import AutoWeightsLoader

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.silent_prefix import SilentPrefix
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    class Encoder(torch.nn.Linear):
        def get_audio_embedding(self, batch):
            return self.weight.clone()

        def load_weights(self, weights):
            return AutoWeightsLoader(self).load_weights(weights)

    cls = _import_thinker().MiniCPMO55OmniForConditionalGeneration
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.thinker = Encoder(3, 2, bias=False)
    model.thinker.weight.fill_(1)
    model.vllm_config = SimpleNamespace(
        lora_config=None,
        load_config=SimpleNamespace(device="cpu"),
        model_config=SimpleNamespace(quantization=None, session_mode="duplex"),
    )
    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    model._minicpmo45_duplex_data_plane_helper = worker
    worker.stage_model, worker.thinker = model, model.thinker
    worker.processor = SimpleNamespace(process_audio=lambda batch: batch)
    worker._cache_ref_audio = True
    worker._marker_embeddings = {3: torch.ones(3)}
    worker._silent_prefix = SilentPrefix()
    worker._silent_prefix.units.append(object())
    ref = np.zeros(16000, dtype=np.float32)
    assert worker._stage_ref_audio_embeddings(ref).sum() == 6

    record_metadata_for_reloading(model)
    name = "weight" if checkpoint_format else "thinker.weight"
    updated = torch.full_like(model.thinker.weight, 2)
    reload_weights(model.vllm_config, model, [(name, updated)], None, checkpoint_format)

    torch.testing.assert_close(model.thinker.weight, updated)
    torch.testing.assert_close(worker._stage_ref_audio_embeddings(ref.copy()), updated)
    assert not worker._marker_embeddings
    assert not worker._silent_prefix.units


def test_boundary_embeddings_only_cache_reserved_markers(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_embed_token", lambda self, token: torch.tensor([token]))
    runtime = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    runtime._marker_ids = frozenset({3})
    runtime._marker_embeddings = {}
    assert runtime._embed_token(3) is runtime._embed_token(3)
    assert runtime._embed_token(4) is not runtime._embed_token(4)
    assert list(runtime._marker_embeddings) == [3]


@pytest.mark.parametrize(
    ("mode", "device", "capture"), [("duplex", "cuda", True), ("turn", "cuda", False), ("duplex", "cpu", False)]
)
def test_audio_graph_capture_after_loading_duplex_weights(mode, device, capture):
    MiniCPMO55OmniForConditionalGeneration = _import_thinker().MiniCPMO55OmniForConditionalGeneration

    model = MiniCPMO55OmniForConditionalGeneration.__new__(MiniCPMO55OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    calls = []
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode=mode))

    def load_weights(weights):
        calls.append("weights")
        return {"apm.conv1.weight"}

    model.thinker = SimpleNamespace(
        load_weights=load_weights,
        parameters=lambda: iter([SimpleNamespace(device=torch.device(device))]),
    )
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(build_audio_cuda_graph=lambda: calls.append("capture"))
    assert model.load_weights([]) == {"thinker.apm.conv1.weight"}
    assert calls == (["weights", "capture"] if capture else ["weights"])


def test_camera_graph_uses_target_grid_and_exact_pixels():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker.device = "cpu"
    pixels = torch.arange(56 * 56 * 3).byte().view(56, 56, 3)
    keys = []

    def run(key, operation, device, rgb, *filters):
        keys.append((key, len(filters)))
        return operation(rgb, *filters)

    for grid in [(4, 4), (2, 4), (2, 2)]:
        frame = {"pixel_values": [[pixels]], "camera_grid": grid, "tgt_sizes": [torch.tensor([grid])]}
        worker._camera_graphs = None
        eager = worker._upload_camera_frame(frame)["pixel_values"][0][0]
        worker._camera_graphs = SimpleNamespace(run_with_upload=run)
        actual = worker._upload_camera_frame(frame)["pixel_values"][0][0]
        assert torch.equal(eager, actual)
    assert keys == [((4, 4), 0), ((2, 4), 2), ((2, 2), 4)]


def test_duplex_sampler_uses_session_policy_in_batch_order():
    MiniCPMO55OmniForConditionalGeneration = _import_thinker().MiniCPMO55OmniForConditionalGeneration

    policies = [DuplexOptions(temperature=0.4), DuplexOptions(top_k=1)]
    model = MiniCPMO55OmniForConditionalGeneration.__new__(MiniCPMO55OmniForConditionalGeneration)
    model._minicpmo45_duplex_state_for_row = lambda i: SimpleNamespace(options=policies[i])
    actual = model._minicpmo45_duplex_row_params(None, 2)
    assert actual == [(p.temperature, p.top_k, p.top_p) for p in policies]

    model._minicpmo45_duplex_state_for_row = lambda i: SimpleNamespace(options=policies[0]) if i == 0 else None
    fallback = model._minicpmo45_duplex_row_params(SimpleNamespace(temperature=0.6, top_k=50, top_p=0.9), 2)
    assert fallback == [(0.6, 50.0, 0.9), (0.6, 50.0, 0.9)]


@pytest.mark.parametrize(
    ("deploy_name", "expected_capacity", "expected_len", "expected_batched", "expected_util", "expected_skip_mm"),
    [
        ("minicpmo_5_5.yaml", 16, 32768, 2048, 0.94, True),
        ("minicpmo_5_5_h200.yaml", 32, 98304, 8192, 0.91, False),
    ],
)
def test_duplex_deployment_shares_graphs_and_speech_settings(
    monkeypatch,
    checkpoint_factory,
    deploy_name,
    expected_capacity,
    expected_len,
    expected_batched,
    expected_util,
    expected_skip_mm,
):
    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", raising=False)
    path = get_deploy_config_path(deploy_name)
    deploy = load_deploy_config(path)
    assert deploy.pipeline == checkpoint_factory.get_pipeline_config("checkpoint", True, path).model_type
    structured = checkpoint_factory.create_from_model(
        "checkpoint",
        trust_remote_code=True,
        cli_overrides={},
        deploy_config_path=None if deploy_name == "minicpmo_5_5.yaml" else path,
    )
    actual = [_project_omni_stage_engine_args(structured.stage_by_id(i)) for i in range(3)]
    assert deploy.session_mode == "duplex"
    assert [stage["supports_local_pd_rotation"] for stage in actual] == [True, False, False]
    capacity = deploy.duplex_session.max_sessions
    assert capacity == expected_capacity and deploy.duplex_session.collect_stats
    assert all(s["max_num_seqs"] == s["duplex_max_sessions"] == capacity for s in actual)
    assert actual[0]["tensor_parallel_size"] == 1
    assert actual[0]["max_model_len"] == expected_len
    assert actual[0]["max_num_batched_tokens"] == expected_batched
    assert actual[0]["gpu_memory_utilization"] == expected_util
    assert actual[0].get("skip_mm_profiling") is expected_skip_mm
    assert max(actual[0]["compilation_config"].cudagraph_capture_sizes) == capacity
    assert actual[1]["gpu_memory_utilization"] + actual[2]["gpu_memory_utilization"] < 1
    opts = actual[0]["additional_config"]
    assert all(opts[f"minicpmo_duplex_{kind}_graphs"] for kind in ("vision", "prefill", "sampling"))
    assert opts["minicpmo_duplex_split_prefill_decode"] and opts["minicpmo_duplex_max_prefill_admissions"] == 1
    overrides = actual[0]["hf_overrides"]
    assert opts["minicpmo_duplex_early_cpu_preprocessing"] and overrides["duplex_overlap_encoders"]
    assert overrides["duplex_scaled_jpeg"]
    assert overrides["duplex_cache_ref_audio"] and overrides["duplex_cache_silent_prefix"]
    vocoder = actual[2]["additional_config"]
    codec = deploy.connectors["connector_of_shared_memory"]["extra"]
    block = 1 + actual[1]["speculative_config"]["num_speculative_tokens"]
    assert codec["codec_first_chunk_frames"] == block == 13
    assert codec["codec_chunk_frames"] == 25
    assert vocoder["tts_first_flush_min"] == 8
    assert vocoder["tts_cache_setup"]
    assert vocoder["tts_causal_cuda_graphs"] is True
    assert vocoder["tts_warmup_variable_chunks"] is True
    assert vocoder["tts_flow_fp16"] is True
    assert vocoder["tts_hift_fp16"] is True


def test_sampling_graph_keeps_policy_history_and_draw_order():
    class Replay:
        def __init__(self):
            self.calls = {}

        def run(self, key, fn, logits):
            return self.calls.setdefault(key, fn)(logits)

    graphs = Replay()
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    eager = torch.Generator().manual_seed(17)
    replay = torch.Generator().manual_seed(17)
    logits = torch.tensor([1, 1, -torch.inf, 0, 0, 0.25, -0.5], dtype=torch.bfloat16)
    policies = (DuplexOptions(), DuplexOptions(top_p=0.95), DuplexOptions(temperature=0.3), DuplexOptions(top_k=2))
    for history in ([], [5, 4, 4]):
        for options in policies:
            expected = sampler.text(logits, options, history, (), eager)
            assert sampler.text(logits, options, history, (), replay, graphs) == expected
            assert torch.equal(eager.get_state(), replay.get_state())
    assert len(graphs.calls) == len(policies)

    logits[sampler.chunk_eos] = 100
    options = DuplexOptions(top_p=0.2)
    assert sampler.text(logits, options, [], (), eager) == sampler.chunk_eos
    assert sampler.text(logits, options, [], (), replay, graphs) == sampler.chunk_eos
    assert torch.equal(eager.get_state(), replay.get_state())
    assert len(graphs.calls) == len(policies)


def test_graph_sampler_keeps_tool_tokens_private_and_rejects_overflow(mocker):
    from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs

    sampler = UnitSampler(0, 1, 2, 3, (), frozenset(), private_tokens=(4,))
    graphs = UnitGraphs("test", 1)
    run = mocker.spy(graphs, "run")
    values = torch.tensor([0, 0, -torch.inf, 1, 20, 2], dtype=torch.bfloat16)
    assert sampler.text(values, DuplexOptions(temperature=0), [], (), None, graphs) == 5
    run.assert_not_called()
    values[5] = torch.finfo(values.dtype).max
    with pytest.raises(FloatingPointError, match="sampling"):
        sampler.text(values, DuplexOptions(temperature=0.5), [], (), None, graphs)
    run.assert_called_once()


def test_preprocess_frames_binds_cuda_device_for_pinned_bytes(monkeypatch):
    from contextlib import contextmanager

    from PIL import Image

    import vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 as stage0_mod
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    bound = []

    @contextmanager
    def fake_cuda_device(dev):
        bound.append(dev)
        yield

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker._scaled_jpeg = True
    worker._pinned_camera_bytes = True
    worker.device = "cuda:1"
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(stage0_mod, "prepare_frame", lambda frame, **kw: {"ok": True})
    assert worker._preprocess_frames([Image.new("RGB", (64, 64))]) == [{"ok": True}]
    assert bound == [torch.device("cuda:1")]


def test_sample_decision_batch_matches_single_row_and_flags_nonfinite():
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    logits = torch.tensor(
        [
            [2.0, 0.5, 0.0, 0.0],
            [0.1, 1.5, 0.0, 0.0],
            [float("nan"), 1.0, 0.0, 0.0],
            [-1.0, -0.5, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    opts = [
        DuplexOptions(ls_decision_mode="binary", ls_speak_threshold=0.5),
        DuplexOptions(ls_decision_mode="binary", ls_speak_threshold=0.5),
        DuplexOptions(ls_decision_mode="binary", ls_speak_threshold=0.5),
        DuplexOptions(ls_decision_mode="binary", ls_speak_threshold=0.7),
    ]
    batched = sampler.sample_decision_batch(logits, [0, 1, 2, 3], opts)
    assert batched[0] == sampler.decision(logits[0], opts[0], [], None) == sampler.listen
    assert batched[1] == sampler.decision(logits[1], opts[1], [], None) == sampler.speak
    assert batched[2] is None
    assert batched[3] == sampler.decision(logits[3], opts[3], [], None) == sampler.listen


def test_sample_text_batch_respects_chunk_eos_penalties_ties_and_generators():
    sampler = UnitSampler(
        listen=0, speak=1, chunk_eos=2, turn_eos=3, forbidden=(4,), controls=frozenset({0, 1, 2, 3, 4})
    )
    opts = DuplexOptions(temperature=0.7, top_k=3, top_p=0.9, repetition_penalty=1.2, repetition_window_size=4)

    # Row 0: dominant chunk_eos -> always selects chunk_eos.
    # Row 1: repetition penalty flips winner from token 7 (5.0 / 2.0 = 2.5) to token 6 (3.5),
    #        while forbidden token 4 (logit 100.0) is masked out.
    # Row 2: exact top-k boundary tie at k=3 -> returns None for safe single-row fallback.
    # Row 3: NaN logits -> returns None for safe single-row fallback.
    opts_pen = DuplexOptions(
        temperature=0.05, top_k=3, top_p=0.9, repetition_penalty=2.0, repetition_window_size=4, length_penalty=2.0
    )
    logits = torch.linspace(-20.0, -15.0, 10, dtype=torch.float32).repeat(4, 1)
    logits[0, sampler.chunk_eos] = 20.0
    logits[0, 5] = 1.0
    logits[1, 4] = 100.0  # forbidden
    logits[1, sampler.turn_eos] = 5.0  # length_penalty=2.0 -> 2.5 < token 6 (3.5)
    logits[1, 7] = 5.0  # in history -> 5.0 / 2.0 = 2.5 < token 6 (3.5)
    logits[1, 6] = 3.5
    logits[1, 8] = 0.0
    logits[2, 5:10] = 5.0  # 4-way tie across top-k=3 boundary after penalizing token 5
    logits[3, 5] = float("nan")

    gens = [torch.Generator().manual_seed(10 + i) for i in range(4)]
    out = sampler.sample_text_batch(logits, [0, 1, 2, 3], opts_pen, [[], [7, 8], [5], []], (), gens)
    assert out[0] == sampler.chunk_eos
    assert out[1] == 6
    assert out[2] is None
    assert out[3] is None

    # float32 + top_k=1 returns None to preserve greedy _draw without consuming generator state.
    g_greedy = torch.Generator().manual_seed(7)
    before_state = g_greedy.get_state().clone()
    assert sampler.sample_text_batch(
        logits[:1], [0], DuplexOptions(temperature=0.7, top_k=1, sampling_dtype="float32"), [[]], (), [g_greedy]
    ) == [None]
    assert torch.equal(g_greedy.get_state(), before_state)

    # model sampling_dtype preserves bfloat16 logits cleanly.
    bf_logits = torch.linspace(-20.0, -10.0, 10, dtype=torch.bfloat16).unsqueeze(0)
    bf_logits[0, 6] = 12.0
    bf_opts = DuplexOptions(temperature=0.5, top_k=3, top_p=0.5, sampling_dtype="model")
    assert sampler.sample_text_batch(bf_logits, [0], bf_opts, [[]], (), [torch.Generator().manual_seed(1)]) == [6]

    # Verify per-row generator isolation: identical rows + identical seeds produce identical draws.
    torch.manual_seed(0)
    row_logits = torch.randn(1, 16, dtype=torch.float32)
    row_logits[0, sampler.chunk_eos] = -10.0
    dup_logits = row_logits.repeat(2, 1)
    g1 = torch.Generator().manual_seed(99)
    g2 = torch.Generator().manual_seed(99)
    pair = sampler.sample_text_batch(dup_logits, [0, 1], opts, [[5, 6], [5, 6]], (), [g1, g2])
    assert pair[0] == pair[1] and pair[0] is not None
    assert torch.equal(g1.get_state(), g2.get_state())
