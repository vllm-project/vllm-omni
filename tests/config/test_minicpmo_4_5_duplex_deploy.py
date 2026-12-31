# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve the MiniCPM-o default duplex deployment's CUDA and non-CUDA runners."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from vllm.config import CUDAGraphMode, SchedulerConfig
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import (
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    normalize_pipeline_cli_overrides,
    resolve_deploy_yaml,
)
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.engine import duplex_omni_engine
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
    MINICPMO_NATIVE_ROPE_CONTEXT,
    MINICPMO_NPU_AR_WORKER,
    MiniCPMODuplexPlacement,
    has_colocated_npu_duplex_placement,
    resolve_vision_resampler_max_frames,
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


@pytest.mark.parametrize(
    "override",
    [
        None,
        {"additional_config": {"duplex_encoder_config": None}},
        {
            "additional_config": {
                "duplex_encoder_config": None,
                "minicpmo_duplex_early_cpu_preprocessing": False,
                "minicpmo_duplex_split_prefill_decode": False,
            },
        },
        {"additional_config": {"minicpmo_duplex_split_prefill_decode": True}},
        {"additional_config": {"minicpmo_duplex_early_cpu_preprocessing": True}},
        {
            "additional_config": {
                "duplex_encoder_config": {
                    "max_num_seqs": 1,
                    "max_num_batched_tokens": 16384,
                    "gpu_memory_utilization": 0.15,
                },
                "minicpmo_duplex_early_cpu_preprocessing": True,
                "minicpmo_duplex_split_prefill_decode": True,
            },
        },
        {"additional_config": {"duplex_encoder_endpoints": ["/tmp/encoder/e.sock"]}},
        {"additional_config": {"duplex_encoder_config": {}}},
        {"additional_config": {"duplex_encoder_config": {"max_num_seqs": 8, "gpu_memory_utilization": 0.15}}},
    ],
)
def test_default_duplex_encoder_stage_override(monkeypatch, override) -> None:
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.config.resolver import resolve_omni_config

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(StageConfigFactory, "try_infer_model_type", lambda **_: None)
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", lambda **_: None)
    model = "openbmb/MiniCPM-o-4_5"
    config = resolve_omni_config(
        model,
        trust_remote_code=False,
        deploy_config_path=str(get_deploy_config_path(_DEPLOY)),
        cli_overrides=None,
        stage_overrides={"0": override} if override is not None else None,
        strategy_config_path=None,
    )
    plugin = MiniCPMO45DuplexPlugin(lambda *_: None)
    plugin.configure_pipeline(config.pipeline_config)
    plugin.configure_resolved_stages(config.stage_configs, local_full_pipeline=True)
    thinker, talker, vocoder = (
        build_engine_args_dict_from_omni_stage_config(config.stage_by_id(i), model) for i in range(3)
    )
    assert thinker["enforce_eager"] is False
    assert thinker["hf_overrides"] == {
        "vision_cuda_graph": True,
        "duplex_overlap_encoders": True,
    }
    epd_keys = (
        "duplex_encoder_config",
        "duplex_encoder_endpoints",
        "minicpmo_duplex_early_cpu_preprocessing",
        "minicpmo_duplex_split_prefill_decode",
    )
    expected = dict(override["additional_config"]) if override is not None else {}
    for key in epd_keys:
        if key in expected:
            assert thinker["additional_config"][key] == expected[key]
        else:
            assert key not in thinker["additional_config"]
        for stage in (talker, vocoder):
            assert key not in (stage.get("additional_config") or {})


@pytest.mark.parametrize("case", ["single_gpu", "multi_gpu", "tp", "partial", "sage", "npu"])
def test_duplex_epd_options_disabled_by_default(monkeypatch, case):
    pipeline = "sage_interaction" if case == "sage" else "minicpmo_4_5"
    platform = "npu" if case == "npu" else "cuda"
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: platform == "npu")
    config = VllmOmniConfig.from_pipeline_config(
        OMNI_PIPELINES[pipeline], deploy_config_path=str(get_deploy_config_path(f"{pipeline}.yaml"))
    )
    if case == "multi_gpu":
        config.stage_by_id(2).runtime_config.devices = "0,1"
    if case == "tp":
        config.stage_by_id(0).parallel_config.tensor_parallel_size = 2
    plugin = MiniCPMO45DuplexPlugin(lambda *_: None)
    plugin.configure_pipeline(config.pipeline_config)
    plugin.configure_resolved_stages(config.stage_configs, local_full_pipeline=case != "partial")
    settings = config.stage_by_id(0).runtime_config.additional_config or {}
    assert "duplex_encoder_config" not in settings
    assert "duplex_encoder_endpoints" not in settings
    assert "minicpmo_duplex_early_cpu_preprocessing" not in settings
    assert "minicpmo_duplex_split_prefill_decode" not in settings


@pytest.mark.parametrize("deploy_name", [_DEPLOY, "minicpmo_4_5_duplex_h200.yaml"])
def test_duplex_cuda_profile(monkeypatch, deploy_name) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda", deploy_name)
    assert config.session_mode == "duplex"
    assert config.duplex_session.max_sessions == 16
    assert all(s.yaml_engine_args["duplex_max_sessions"] == 16 for s in stages)
    expected = ["dspark", None, None]
    assert [s.yaml_engine_args.get("duplex_verifier_method") for s in stages] == expected
    structured = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config)
    assert [s.model_config.duplex_verifier_method for s in structured.stage_configs] == expected
    thinker = stages[0].yaml_engine_args
    assert thinker["speculative_config"]["prompt_lookup_min"] == 1
    assert thinker["compilation_config"]["cudagraph_mode"] == "FULL"
    assert thinker["additional_config"] == {
        "ar_default_generation_min_batch_size": 4,
        "generation_max_wait_ms": 8,
        "generation_always_wait_target_batch": True,
    }
    assert stages[1].yaml_engine_args["hf_overrides"] == {
        "duplex_talker_nonterminal_graph": True,
        "duplex_talker_backbone_graph": True,
    }
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert stages[1].yaml_engine_args["attention_backend"] == "FLASH_ATTN"
    assert all("worker_cls" not in stage.yaml_engine_args for stage in stages)
    assert [s.yaml_engine_args["async_chunk"] for s in stages] == [True, True, True]
    assert stages[0].yaml_engine_args["async_scheduling"] is True
    # K-step books its span with the synchronous runner contract.
    assert stages[1].yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 24
    assert stages[1].yaml_engine_args["async_scheduling"] is False
    assert stages[2].yaml_engine_args.get("async_scheduling") is not False
    assert [s.yaml_engine_args["max_num_seqs"] for s in stages] == [64, 64, 64]
    assert stages[1].yaml_engine_args["kv_cache_memory_bytes"] == 4 * 1024**3
    options = stages[0].yaml_engine_args.get("hf_overrides", {})
    if deploy_name == "minicpmo_4_5_duplex_h200.yaml":
        assert options == {
            "duplex_incremental_fbank": True,
            "vision_fused_layers": True,
            "vision_cuda_graph": True,
            "duplex_audio_encoder_cuda_graph": True,
            "duplex_audio_encoder_pinned_h2d": True,
        }
    else:
        assert options == {
            "vision_cuda_graph": True,
            "duplex_overlap_encoders": True,
        }


@pytest.mark.parametrize(
    ("available", "allowed", "nodes", "devices", "expected"),
    [
        (True, {0, 1}, [1, 0], (0,), 1),
        (True, {0, 1}, [1, 0], (0, 1), None),
        (True, {0, 1}, [1, 1], (0, 1), 1),
        (True, {0, 1}, [1], (0, 1), None),
        (False, {0, 1}, [0], (0,), None),
        (True, {1}, [0], (0,), None),
        (True, {0, 1}, None, (0,), None),
    ],
)
def test_duplex_cpu_locality(monkeypatch, available, allowed, nodes, devices, expected):
    from vllm.platforms import current_platform

    monkeypatch.setattr(duplex_omni_engine.shutil, "which", lambda _: "/bin/numactl" if available else None)
    monkeypatch.setattr(duplex_omni_engine.os, "sched_getaffinity", lambda _: allowed, raising=False)
    monkeypatch.setattr(duplex_omni_engine.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(duplex_omni_engine, "Path", lambda _: SimpleNamespace(exists=lambda: True))
    monkeypatch.setattr(current_platform, "get_all_device_numa_nodes", lambda: nodes)
    assert duplex_omni_engine._duplex_numa_node(devices) == expected


@pytest.mark.parametrize(
    ("deploy_name", "free_gib", "override", "capacity"),
    [
        (_DEPLOY, 80, {}, 64),
        ("./" + _DEPLOY, 80, {}, 64),
        (_DEPLOY, 79, {}, 16),
        (_DEPLOY, 79, {"disable_chunked_mm_input": True}, 16),
        (_DEPLOY, 80, {"disable_chunked_mm_input": True}, 16),
        (_DEPLOY, 80, {"disable_chunked_mm_input": False}, 64),
        (_DEPLOY, 80, {"enable_chunked_prefill": False}, 16),
        (_DEPLOY, 80, {"stage_overrides": {"0": {"disable_chunked_mm_input": True}}}, 16),
        ("sage_interaction.yaml", 80, {}, 16),
        ("realtime_venus_omni.yaml", 80, {}, 16),
        (_DEPLOY, 80, {"stage_overrides": {"0": {"kv_cache_memory_bytes": 12 * 1024**3}}}, 16),
        (_DEPLOY, 80, {"stage_0_kv_cache_memory_bytes": 12 * 1024**3}, 16),
        (_DEPLOY, 80, {"stage_0_max_num_batched_tokens": 512}, 16),
        (_DEPLOY, 80, {"max_num_seqs": 32}, 16),
        (_DEPLOY, 80, {"gpu_memory_utilization": 0.5}, 16),
        ("minicpmo_4_5_duplex_h200.yaml", 140, {}, 16),
    ],
)
def test_duplex_cuda_capacity(monkeypatch, tmp_path, deploy_name, free_gib, override, capacity) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr("vllm_omni.engine.duplex_omni_engine._free_cuda_memory", lambda: free_gib * 1024**3)
    monkeypatch.setattr("vllm_omni.engine.duplex_omni_engine._duplex_numa_node", lambda *_args: 0)
    path = str(get_deploy_config_path(deploy_name))
    deploy = load_deploy_config(path)
    assert deploy.pipeline is not None
    pipeline = resolve_pipeline_config(deploy.pipeline)
    assert pipeline is not None
    (tmp_path / "config.json").write_text(f'{{"model_type":"{pipeline.model_type}"}}')
    if deploy_name.startswith("./"):
        monkeypatch.chdir(Path(path).parent)
        path = deploy_name
    engine = DuplexOmniEngine.__new__(DuplexOmniEngine)
    engine.model = str(tmp_path)
    engine.pipeline_config = pipeline
    engine.deploy_config = deploy
    engine._deploy_config_source = path
    engine._audio_encoder = lambda *_: None
    engine._collect_stats = True
    engine._client_config = None
    engine._single_stage_id_filter = None
    engine.single_stage_mode = False
    kwargs = {"deploy_config": path, **override}
    engine._apply_deployment_defaults(kwargs)
    engine._validate_deployment()
    assert engine.duplex_session_config.max_sessions == capacity
    config_path, stages = engine._resolve_stage_configs(str(tmp_path), kwargs, trust_remote_code=True)
    engine._set_pipeline_runtime_config(engine.pipeline_config, config_path)
    assert engine.duplex_session_config.collect_stats
    assert engine.duplex_session_config.max_sessions == capacity
    assert all(s.model_config.duplex_max_sessions == capacity for s in stages)
    assert all(_project_omni_stage_engine_args(s).get("quantization") is None for s in stages)
    thinker = _project_omni_stage_engine_args(stages[0])
    thinker_overrides = override.get("stage_overrides", {}).get("0", override)
    if "disable_chunked_mm_input" in thinker_overrides:
        assert thinker["disable_chunked_mm_input"] is thinker_overrides["disable_chunked_mm_input"]
        scheduler = SchedulerConfig(
            max_model_len=40960,
            is_encoder_decoder=False,
            max_num_seqs=thinker["max_num_seqs"],
            max_num_batched_tokens=thinker["max_num_batched_tokens"],
            disable_chunked_mm_input=thinker["disable_chunked_mm_input"],
        )
        compute_mm_encoder_budget(scheduler, {"image": 640, "video": 4096, "audio": 300})
    for key in ("max_num_seqs", "gpu_memory_utilization"):
        if key in override:
            assert thinker[key] == override[key]
    if capacity == 16:
        assert thinker["attention_backend"] == "TRITON_ATTN"
        if pipeline is not MINICPMO_4_5_PIPELINE:
            assert [_project_omni_stage_engine_args(s)["max_num_seqs"] for s in stages] == [16, 16, 8]
        assert "duplex_cache_default_reference" not in thinker.get("hf_overrides", {})
        assert thinker["speculative_config"]["num_speculative_tokens"] == 7
        custom_kv = "kv_cache_memory_bytes" in thinker_overrides or "stage_0_kv_cache_memory_bytes" in override
        assert thinker["kv_cache_memory_bytes"] == (12 if custom_kv else 8) * 1024**3
        if "stage_0_max_num_batched_tokens" in override:
            assert thinker["max_num_batched_tokens"] == 512
        return
    assert engine.duplex_session_config.model_custom_options == {"duplex_context_caching": False}
    for stage in stages:
        projected = _project_omni_stage_engine_args(stage)
        assert projected["numa_bind"] is True
        assert projected["numa_bind_nodes"] == [0]
    assert thinker["kv_cache_memory_bytes"] == 26 * 1024**3
    assert thinker["max_num_batched_tokens"] == 320
    assert thinker.get("speculative_config") is None
    assert thinker["compilation_config"].max_prefill_cudagraph_capture_tokens == thinker["max_num_batched_tokens"]
    assert thinker["attention_backend"] == "FLASH_ATTN"
    assert stages[1].speculative_config["num_speculative_tokens"] == 24
    assert thinker["additional_config"]["ar_max_prefill_rows_per_step"] == 2
    assert thinker["additional_config"]["ar_prioritize_streaming_turns"] is True
    assert thinker["additional_config"]["ar_decode_burst"] == 2
    assert thinker["additional_config"]["generation_min_batch_size"] == 1
    assert thinker["async_scheduling"] is False
    assert stages[1].cache_config.kv_cache_memory_bytes == 4 * 1024**3
    assert "_attn_implementation" not in thinker["hf_overrides"].get("vision_config", {})
    assert not thinker["hf_overrides"].get("vision_fused_layers", False)
    assert thinker["hf_overrides"]["duplex_bf16_vision_input"] is True
    assert thinker["hf_overrides"]["duplex_split_vision_grids"] is True
    assert thinker["hf_overrides"]["duplex_cache_silent_start"] is True
    assert thinker["hf_overrides"]["duplex_incremental_fbank"] is True
    assert thinker["hf_overrides"]["duplex_cache_default_reference"] is True
    assert thinker["hf_overrides"]["duplex_overlap_encoders"] is True
    assert thinker["hf_overrides"]["vision_cuda_graph"] is True
    assert thinker["hf_overrides"]["duplex_vision_cpu_prefetch_batches"] == 4096
    assert thinker["hf_overrides"]["duplex_audio_encoder_pinned_h2d"] is True
    assert thinker["hf_overrides"]["duplex_audio_encoder_cuda_graph_batch_sizes"] == [1, 2]
    assert max(thinker["hf_overrides"]["duplex_audio_encoder_cuda_graph_cache_buckets"]) == 1450


@pytest.mark.parametrize(
    ("split_devices", "nodes", "override", "expected_node"),
    [
        (False, [1, 0], {}, 1),
        (True, [0, 1], {}, None),
        (True, [1, 1], {}, 1),
        (False, [1, 0], {"numa_bind": False}, None),
        (False, [1, 0], {"numa_bind_nodes": [0]}, None),
    ],
)
def test_duplex_cuda_numa_binding_checks_stage_locality_and_overrides(
    monkeypatch, tmp_path, caplog, split_devices, nodes, override, expected_node
) -> None:
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(duplex_omni_engine, "_free_cuda_memory", lambda: 80 * 1024**3)
    monkeypatch.setattr(duplex_omni_engine.shutil, "which", lambda _: "/bin/numactl")
    monkeypatch.setattr(duplex_omni_engine.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    monkeypatch.setattr(duplex_omni_engine.os, "cpu_count", lambda: 2)
    orig_path = duplex_omni_engine.Path

    def _fake_path(*args):
        path = orig_path(*args)
        if path.as_posix() == "/sys/devices/system/node/node1":
            return SimpleNamespace(exists=lambda: True)
        return path

    monkeypatch.setattr(duplex_omni_engine, "Path", _fake_path)
    monkeypatch.setattr(current_platform, "get_all_device_numa_nodes", lambda: nodes)

    path = str(get_deploy_config_path(_DEPLOY))
    deploy = load_deploy_config(path)
    if split_devices:
        for stage in deploy.stages:
            stage.devices = "0" if stage.stage_id == 0 else "1"
        for stage in deploy.platforms["cuda"]["stages"]:
            if stage["stage_id"] == 2:
                stage["devices"] = "1,1"

    (tmp_path / "config.json").write_text(f'{{"model_type":"{MINICPMO_4_5_PIPELINE.model_type}"}}')
    engine = DuplexOmniEngine.__new__(DuplexOmniEngine)
    engine.model = str(tmp_path)
    engine.pipeline_config = MINICPMO_4_5_PIPELINE
    engine.deploy_config = deploy
    engine._deploy_config_source = path
    engine._audio_encoder = lambda *_: None
    engine._collect_stats = False
    engine._client_config = None
    engine._single_stage_id_filter = None
    engine.single_stage_mode = False
    kwargs = {"deploy_config": path, **override}
    with caplog.at_level("INFO", logger=duplex_omni_engine.__name__):
        engine._apply_deployment_defaults(kwargs)
    engine._validate_deployment()
    _, stages = engine._resolve_stage_configs(str(tmp_path), kwargs, trust_remote_code=True)
    assert engine.duplex_session_config.max_sessions == 64
    thinker = _project_omni_stage_engine_args(stages[0])
    assert thinker["attention_backend"] == "FLASH_ATTN"
    assert thinker["additional_config"]["ar_decode_burst"] == 2
    for stage in stages:
        projected = _project_omni_stage_engine_args(stage)
        if expected_node is not None:
            assert projected["numa_bind"] is True
            assert projected["numa_bind_nodes"] == [expected_node]
        else:
            assert "numa_bind" not in (kwargs.get("stage_overrides") or {}).get(str(stage.stage_id), {})
            assert "numa_bind_nodes" not in (kwargs.get("stage_overrides") or {}).get(str(stage.stage_id), {})
            if "numa_bind" in override:
                assert projected.get("numa_bind") is override["numa_bind"]
            if "numa_bind_nodes" in override:
                assert projected.get("numa_bind_nodes") == override["numa_bind_nodes"]
    if expected_node is not None:
        assert f"{MINICPMO_4_5_PIPELINE.model_type} selected CPU NUMA node {expected_node}" in caplog.text
        assert "MiniCPM-o selected CPU NUMA node" not in caplog.text


@pytest.mark.parametrize("source", ["cli", "yaml", "off"])
@pytest.mark.parametrize(
    ("distributed", "stage_id"),
    [(False, None), (False, 0), (True, None), (True, -1), (True, 0)],
)
def test_duplex_stats_require_local_deployment(source, distributed, stage_id):
    from dataclasses import replace

    deploy = load_deploy_config(get_deploy_config_path(_DEPLOY))
    deploy.duplex_session = replace(deploy.duplex_session, collect_stats=source == "yaml")
    engine = DuplexOmniEngine.__new__(DuplexOmniEngine)
    engine.pipeline_config = MINICPMO_4_5_PIPELINE
    engine.deploy_config = deploy
    engine._audio_encoder = lambda *_: None
    engine._collect_stats = source == "cli"
    engine.single_stage_mode = distributed
    engine._single_stage_id_filter = stage_id
    if distributed and source != "off":
        with pytest.raises(ValueError, match="distributed stage mode"):
            engine._validate_deployment()
    else:
        engine._validate_deployment()
        assert engine.duplex_capabilities.supports_session_stats is (source != "off")


@pytest.mark.parametrize("platform", ["cpu", "cuda", "npu", "rocm", "xpu", "musa"])
@pytest.mark.parametrize("path", sorted(Path(get_deploy_config_path(_DEPLOY)).parent.glob("minicpmo_4_5*.yaml")))
def test_platform_hf_overrides_replace_the_shared_map(path, platform):
    raw = resolve_deploy_yaml(path)
    shared = {stage["stage_id"]: stage for stage in raw["stages"]}
    platform_stages = raw.get("platforms", {}).get(platform, {}).get("stages", ())
    overlays = {stage["stage_id"]: stage for stage in platform_stages}
    resolved = _apply_platform_overrides(load_deploy_config(path), platform)
    for stage in resolved.stages:
        overlay = overlays.get(stage.stage_id, {})
        expected = shared[stage.stage_id].get("hf_overrides", overlay.get("hf_overrides_defaults"))
        expected = overlay.get("hf_overrides", expected)
        assert stage.engine_extras.get("hf_overrides") == expected


@pytest.mark.parametrize(
    ("shared", "platform", "expected"),
    [
        ({}, None, {}),
        ({"vision_cuda_graph": False}, None, {"vision_cuda_graph": False}),
        ({"vision_cuda_graph": True}, {}, {}),
        ({"vision_cuda_graph": True}, {"encoder_cuda_graph": False}, {"encoder_cuda_graph": False}),
    ],
)
def test_custom_duplex_cuda_encoder_settings(tmp_path, monkeypatch, shared, platform, expected):
    profile: dict[str, object] = {
        "base_config": str(get_deploy_config_path(_DEPLOY)),
        "stages": [{"stage_id": 0, "hf_overrides": shared}],
    }
    if platform is not None:
        profile["platforms"] = {"cuda": {"stages": [{"stage_id": 0, "hf_overrides": platform}]}}
    path = tmp_path / "derived.yaml"
    path.write_text(yaml.safe_dump(profile))
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    config = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, deploy_config_path=str(path))
    assert config.stage_by_id(0).model_config.hf_overrides == expected


@pytest.mark.parametrize("shared_hf", [None, {"shared_only": True}])
@pytest.mark.parametrize("clear", [False, True])
def test_nested_cuda_engine_extras_override_duplex_defaults(tmp_path, monkeypatch, clear, shared_hf):
    hf = {} if clear else {"vision_cuda_graph": False}
    scheduling = {} if clear else {"generation_max_wait_ms": 0, "generation_min_batch_size": 1}
    shared_stage: dict = {"stage_id": 0, "additional_config": {"shared_key": 2}}
    if shared_hf is not None:
        shared_stage["hf_overrides"] = shared_hf
    profile = {
        "base_config": str(get_deploy_config_path(_DEPLOY)),
        "stages": [shared_stage],
        "platforms": {
            "cuda": {
                "stages": [{"stage_id": 0, "engine_extras": {"hf_overrides": hf, "additional_config": scheduling}}]
            }
        },
    }
    path = tmp_path / "derived.yaml"
    path.write_text(yaml.safe_dump(profile))
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    thinker = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, deploy_config_path=str(path)).stage_by_id(0)
    assert thinker.model_config.hf_overrides == hf
    assert thinker.runtime_config.additional_config == (
        {}
        if clear
        else {
            "ar_default_generation_min_batch_size": 4,
            "generation_always_wait_target_batch": True,
            "shared_key": 2,
            **scheduling,
        }
    )


@pytest.mark.parametrize("parent_nested", [False, True], ids=["flat-parent", "nested-parent"])
@pytest.mark.parametrize("clear", [False, True], ids=["override", "clear"])
def test_inherited_cuda_engine_extras(tmp_path, monkeypatch, parent_nested, clear):
    parent_settings = {
        "hf_overrides": {"vision_cuda_graph": True},
        "additional_config": {"generation_min_batch_size": 4, "generation_max_wait_ms": 8},
    }
    parent_stage: dict = {"stage_id": 0, "engine_extras": {"max_model_len": 4096}}
    if parent_nested:
        parent_stage["engine_extras"].update(parent_settings)
    else:
        parent_stage.update(parent_settings)
    parent = tmp_path / "parent.yaml"
    parent.write_text(
        yaml.safe_dump(
            {
                "base_config": str(get_deploy_config_path(_DEPLOY)),
                "platforms": {"cuda": {"stages": [parent_stage]}},
            }
        )
    )
    hf = {} if clear else {"vision_cuda_graph": False}
    scheduling = {} if clear else {"generation_max_wait_ms": 0}
    child_stage = {"stage_id": 0, "engine_extras": {"hf_overrides": hf, "additional_config": scheduling}}
    child = tmp_path / "child.yaml"
    child.write_text(yaml.safe_dump({"base_config": parent.name, "platforms": {"cuda": {"stages": [child_stage]}}}))
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    child_config = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, deploy_config_path=str(child))
    thinker = child_config.stage_by_id(0)
    assert thinker.model_config.hf_overrides == hf
    assert thinker.runtime_config.additional_config == (
        {}
        if clear
        else {
            "ar_default_generation_min_batch_size": 4,
            "generation_always_wait_target_batch": True,
            "generation_min_batch_size": 4,
            "generation_max_wait_ms": 0,
        }
    )
    assert thinker.scheduler_config.max_model_len == 4096


@pytest.mark.parametrize("pipeline", ["minicpmo_4_5", "realtime_venus_omni", "sage_interaction"])
@pytest.mark.parametrize("custom", [False, True], ids=["stock", "custom"])
def test_turn_cuda_stage_settings(tmp_path, monkeypatch, pipeline, custom):
    path = Path(get_deploy_config_path(f"{pipeline}_turn.yaml"))
    thinker_hf = {"vision_cuda_graph": True} if custom else {}
    scheduling = {"generation_min_batch_size": 1, "generation_max_wait_ms": 0} if custom else {}
    talker_hf = {"duplex_talker_backbone_graph": False} if custom else {}
    if custom:
        stages = [
            {"stage_id": 0, "hf_overrides": thinker_hf, "additional_config": scheduling},
            {"stage_id": 1, "hf_overrides": talker_hf},
        ]
        profile = {"base_config": str(path), "stages": stages}
        path = tmp_path / "turn.yaml"
        path.write_text(yaml.safe_dump(profile))
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    config = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES[pipeline], deploy_config_path=str(path))
    thinker = config.stage_by_id(0)
    assert thinker.model_config.hf_overrides == thinker_hf
    if pipeline == "minicpmo_4_5":
        scheduling = {
            "ar_default_generation_min_batch_size": 4,
            "generation_max_wait_ms": 8,
            "generation_always_wait_target_batch": True,
            **scheduling,
        }
    else:
        assert "ar_prefill_admission_high_load" not in config.stage_by_id(1).runtime_config.additional_config
        assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in (config.stage_by_id(2).runtime_config.env or {})
    assert thinker.runtime_config.additional_config == scheduling
    assert config.stage_by_id(1).model_config.hf_overrides == talker_hf


@pytest.mark.parametrize("suffix", ["", "_turn"])
def test_sage_keeps_cuda_speech_defaults(monkeypatch, suffix):
    _, stages = _resolve_stages(monkeypatch, "cuda", f"sage_interaction{suffix}.yaml")
    assert stages[0].yaml_engine_args["enable_prefix_caching"] is False


def test_live_deploy_disables_thinker_speculation(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda", "minicpmo_4_5_live.yaml")
    assert config.live_session_config is not None
    assert stages[0].yaml_engine_args.get("speculative_config") is None
    # The inherited duplex profile's 8 GiB pool cannot hold 8 x 16,384-token
    # Live sessions (~18 GiB at 144 KiB/token).
    assert stages[0].yaml_engine_args["kv_cache_memory_bytes"] == 20 * 1024**3
    # Only the Thinker's speculation is disabled; Stage 1 keeps the inherited
    # duplex profile's Talker speculation, whatever upstream sets it to.
    _, duplex_stages = _resolve_stages(monkeypatch, "cuda", _DEPLOY)
    assert stages[1].yaml_engine_args["speculative_config"] == duplex_stages[1].yaml_engine_args["speculative_config"]
    # Live resumable requests cross MRv2 receivers, so every stage keeps the
    # pipeline's native streaming-session declaration.
    assert all(stage.yaml_engine_args["supports_duplex_mrv2"] for stage in stages)
    # Live unit audio reaches the Thinker through the resumable-request hook,
    # which MRv2 only runs for stages that declare the Live deployment.
    assert [stage.yaml_engine_args["supports_live_sessions"] for stage in stages] == [True, True, True]
    structured = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config)
    assert all(stage.model_config.supports_duplex_mrv2 for stage in structured.stage_configs)
    assert all(stage.model_config.supports_live_sessions for stage in structured.stage_configs)


def test_live_deploy_npu_clears_talker_kstep(monkeypatch) -> None:
    # The NPU Talker's K-step frame loop only runs in duplex sessions; Live
    # uses turn sessions and the model refuses to load that combination.
    config, stages = _resolve_stages(monkeypatch, "npu", "minicpmo_4_5_live.yaml")
    assert config.session_mode == "turn"
    assert stages[0].yaml_engine_args.get("speculative_config") is None
    assert stages[1].yaml_engine_args.get("speculative_config") is None
    # K-step's stop marker (1) is an ordinary codec id for the one-frame head;
    # only the pipeline's codec EOS may stop a Live unit.
    assert stages[1].yaml_extras["default_sampling_params"]["stop_token_ids"] == [6561]
    structured = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config)
    assert structured.stage_by_id(1).model_config.default_sampling_params["stop_token_ids"] == [6561]


def test_non_live_deploys_do_not_enable_live_sessions(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda")
    assert config.live_session_config is None
    assert [stage.yaml_engine_args["supports_live_sessions"] for stage in stages] == [False, False, False]
    structured = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=config)
    assert not any(stage.model_config.supports_live_sessions for stage in structured.stage_configs)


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


@pytest.mark.parametrize(
    "deploy_name",
    [_DEPLOY, "minicpmo_4_5_turn.yaml", "minicpmo_4_5_2device.yaml", "minicpmo_4_5_2device_turn.yaml"],
)
def test_npu_deploy_disables_fused_batch_decode_by_default(monkeypatch, deploy_name) -> None:
    _, stages = _resolve_stages(monkeypatch, "npu", deploy_name)
    assert stages[1].yaml_engine_args["additional_config"]["fused_batch_decode"] is False


def test_npu_deploy_can_enable_fused_batch_decode(monkeypatch, tmp_path) -> None:
    profile = {
        "base_config": get_deploy_config_path(_DEPLOY),
        "platforms": {"npu": {"stages": [{"stage_id": 1, "additional_config": {"fused_batch_decode": True}}]}},
    }
    path = tmp_path / "derived.yaml"
    path.write_text(yaml.safe_dump(profile))
    _, stages = _resolve_stages(monkeypatch, "npu", str(path))
    assert stages[1].yaml_engine_args["additional_config"]["fused_batch_decode"] is True


def test_duplex_mrv2_profile_npu_full_mrv2(monkeypatch) -> None:
    config, stages = _resolve_stages(monkeypatch, "npu")
    thinker, talker, vocoder = stages
    assert [s.yaml_engine_args["use_v2_model_runner"] for s in stages] == [True, True, True]
    assert [s.yaml_runtime["devices"] for s in stages] == ["0", "0", "0"]
    assert thinker.yaml_engine_args["worker_cls"] == talker.yaml_engine_args["worker_cls"] == MINICPMO_NPU_AR_WORKER
    assert thinker.yaml_engine_args["additional_config"]["vision_resampler_max_frames"] == 16
    assert thinker.yaml_engine_args["additional_config"]["ngram_single_token_graphs"] is True
    assert talker.yaml_engine_args["kv_cache_memory_bytes"] == 4 * 1024**3
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["code2wav_encoder_padded_flow_history"] == 416
    assert vocoder.yaml_engine_args["async_scheduling"] is False


def test_npu_deploy_can_disable_ngram_single_token_graphs(monkeypatch, tmp_path) -> None:
    stage = {"stage_id": 0, "engine_extras": {"additional_config": {"ngram_single_token_graphs": False}}}
    profile = {"base_config": get_deploy_config_path(_DEPLOY), "platforms": {"npu": {"stages": [stage]}}}
    path = tmp_path / "derived.yaml"
    path.write_text(yaml.safe_dump(profile))
    _, stages = _resolve_stages(monkeypatch, "npu", str(path))
    thinker = stages[0].yaml_engine_args
    assert thinker["additional_config"]["ngram_single_token_graphs"] is False
    assert thinker["speculative_config"]["method"] == "ngram"


@pytest.mark.parametrize(
    ("deploy_name", "mode"), [("minicpmo_4_5_2device.yaml", "duplex"), ("minicpmo_4_5_2device_turn.yaml", "turn")]
)
def test_two_card_deploy_inherits_common_npu_settings(monkeypatch, deploy_name, mode) -> None:
    config, stages = _resolve_stages(monkeypatch, "npu", deploy_name)
    assert config.session_mode == mode
    thinker, talker, vocoder = stages
    assert thinker.yaml_engine_args["enable_prefix_caching"] is (mode == "turn")
    assert thinker.yaml_engine_args["max_model_len"] == 40960
    assert thinker.yaml_engine_args["kv_cache_memory_bytes"] == 16 * 2**30
    thinker_options = thinker.yaml_engine_args["additional_config"]
    assert thinker_options["encoder_max_npu_graphs"] == 4
    assert thinker.yaml_engine_args["hf_overrides"]["rope_parameters"]["rope_type"] == "yarn"
    speculation = thinker.yaml_engine_args["speculative_config"]
    assert speculation["num_speculative_tokens"] == (15 if mode == "turn" else 7)
    assert speculation["prompt_lookup_max"] == (4 if mode == "turn" else 1)
    if mode == "turn":
        assert thinker_options["per_request_rope"] is False
        assert talker.yaml_engine_args["additional_config"]["replica_routing_policy"] == "alternate"
    else:
        assert "per_request_rope" not in thinker_options
    assert thinker_options["vision_resampler_max_frames"] == 16
    assert thinker.yaml_engine_args["interleave_mm_strings"] is True
    assert thinker.yaml_engine_args["media_io_kwargs"]["video"] == {"fps": 1, "num_frames": 128}
    assert talker.yaml_runtime["num_replicas"] == 2
    assert talker.yaml_engine_args["additional_config"]["wide_decode_graph_max_context"] == 256
    assert talker.yaml_engine_args["additional_config"]["coalesce_kstep_refill"] is True
    assert vocoder.yaml_runtime["num_replicas"] == 2
    assert "async_scheduling" not in vocoder.yaml_engine_args
    assert [stage.yaml_engine_args["max_num_seqs"] for stage in stages] == [16, 16, 32]
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["token2wav_n_timesteps"] == 5
    assert extra["cfm_npu_float16"] is (mode == "turn")
    assert extra.get("cfm_attention_copy_max_bytes", 0) == (64 * 2**20 if mode == "turn" else 0)
    assert extra.get("flow_reference_max_codec_frames", 0) == (50 if mode == "turn" else 0)
    assert extra.get("flow_cache_suffix_frames", 100) == (50 if mode == "turn" else 100)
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
    assert extra["codec_chunk_frames"] == 32
    if mode == "turn":
        assert vocoder_options == {"replica_routing_policy": "reference"}
    else:
        assert vocoder_options["replica_routing_policy"] == "adaptive_secondary"
        assert "code2wav_primary_weight" not in vocoder_options
        assert "code2wav_secondary_max_inflight" not in vocoder_options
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


def test_explicit_legacy_request_rope_rejects_the_generic_ascend_worker():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
    )

    model = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(worker_cls="vllm_omni.platforms.npu.worker.npu_ar_worker.NPUARWorker"),
    )

    with pytest.raises(ValueError, match="Per-request MiniCPM-o RoPE requires worker_cls="):
        model._use_request_rope(config, {"enable_per_request_rope": True})

    config.parallel_config.worker_cls = MINICPMO_NPU_AR_WORKER
    assert model._use_request_rope(config, {"enable_per_request_rope": True})


@pytest.mark.parametrize(
    "is_npu, vision_batch_size, options, expected",
    [
        (True, 16, {}, 16),
        (True, 8, {}, 0),
        (False, 16, {}, 0),
        (True, 16, {"vision_resampler_max_frames": 0}, 0),
        (True, 8, {"minicpmo_resampler_max_frames": 8}, 8),
        (True, 16, {"vision_resampler_max_frames": None}, 16),
        (True, 16, {"vision_resampler_max_frames": None, "minicpmo_resampler_max_frames": 8}, 8),
        (True, 8, {"minicpmo_resampler_max_frames": None}, 0),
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


def test_legacy_options_override_inherited_new_names(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    base = Path(get_deploy_config_path("minicpmo_4_5_2device.yaml"))
    deploy = tmp_path / "legacy-options.yaml"
    deploy.write_text(
        f"base_config: {base.as_posix()}\n"
        "platforms:\n"
        "  npu:\n"
        "    stages:\n"
        "      - stage_id: 0\n"
        "        engine_extras:\n"
        "          additional_config:\n"
        "            enable_per_request_rope: false\n"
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
    assert options["encoder_max_npu_graphs"] == 4
    assert vocoder.yaml_engine_args["additional_config"]["replica_routing_policy"] == "default"
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["code2wav_primary_sync_scheduling"] is False
    assert extra["secondary_vocoder_tight_memory"] is True


@pytest.mark.parametrize(
    ("stage_options", "expected_route"),
    [
        ({"generation_min_batch_size": 4}, "adaptive_secondary"),
        ({"replica_routing_policy": "default"}, "default"),
        ({"replica_routing_policy": None}, "adaptive_secondary"),
        ({"minicpmo_vocoder_replica_route": "default"}, "default"),
    ],
)
def test_legacy_global_routing_options_keep_stage_ownership(stage_options, expected_route) -> None:
    overrides = normalize_pipeline_cli_overrides(
        MINICPMO_4_5_PIPELINE,
        {
            "additional_config": {
                "minicpmo_talker_replica_route": "half",
                "minicpmo_vocoder_replica_route": "adaptive_secondary",
                "encoder_max_npu_graphs": 4,
            },
            "stage_2_additional_config": stage_options,
        },
    )
    assert overrides["additional_config"] == {"encoder_max_npu_graphs": 4}
    assert overrides["stage_1_additional_config"] == {"replica_routing_policy": "half", "encoder_max_npu_graphs": 4}
    expected = {key: value for key, value in stage_options.items() if key == "generation_min_batch_size"}
    assert overrides["stage_2_additional_config"] == {**expected, "replica_routing_policy": expected_route}


@pytest.mark.parametrize(("canonical", "expected"), [(None, "half"), ("alternate", "alternate")])
def test_global_legacy_route_falls_back_from_null_canonical(canonical, expected) -> None:
    overrides = normalize_pipeline_cli_overrides(
        MINICPMO_4_5_PIPELINE,
        {"additional_config": {"minicpmo_talker_replica_route": "half", "replica_routing_policy": canonical}},
    )
    assert overrides["stage_1_additional_config"] == {"replica_routing_policy": expected}


@pytest.mark.parametrize(
    ("deploy_name", "code2wav_device"), [("minicpmo_4_5_2device.yaml", "1"), ("minicpmo_4_5_3gpu.yaml", "2")]
)
def test_multigpu_deploy_inherits_cuda_serving_defaults(monkeypatch, deploy_name, code2wav_device) -> None:
    config, stages = _resolve_stages(monkeypatch, "cuda", deploy_name)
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
    assert talker.yaml_engine_args["speculative_config"]["num_speculative_tokens"] == 24
    assert vocoder.yaml_engine_args["additional_config"]["generation_min_batch_size"] == "auto"
    extra = config.connectors["connector_of_shared_memory"]["extra"]
    assert extra["token2wav_float16"] is True
    assert extra["token2wav_n_timesteps"] == 5
    assert "code2wav_encoder_padded_flow_history" not in extra


def test_two_card_deploy_accepts_single_vocoder_stage_override(monkeypatch) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    config = VllmOmniConfig.from_pipeline_config(
        MINICPMO_4_5_PIPELINE,
        user_deploy_config=load_deploy_config(get_deploy_config_path("minicpmo_4_5_2device.yaml")),
        cli_overrides={"stage_2_devices": "0", "stage_2_num_replicas": 1},
    )
    assert [(s.runtime_config.devices, s.runtime_config.num_replicas) for s in config.stage_configs] == [
        ("1", 1),
        ("1,0", 2),
        ("0", 1),
    ]


@pytest.mark.parametrize("replica_id", ["0", "1"])
def test_two_card_yaml_selects_segmented_kv_only_on_secondary(monkeypatch, replica_id):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", replica_id)
    key = "MINICPMO_CODE2WAV_SECONDARY_TIGHT_MEMORY"
    monkeypatch.delenv(key, raising=False)
    path = Path(get_deploy_config_path("minicpmo_4_5_2device.yaml"))
    if not path.is_file():
        path = Path(get_deploy_config_path("minicpmo_4_5_2gpu.yaml"))
    deploy = load_deploy_config(path)
    config = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=deploy)
    env = config.stage_by_id(2).runtime_config.env or {}
    if key in env:
        monkeypatch.setenv(key, str(env[key]))
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    connector = get_stage_connector_spec(transfer, stage_id=2, async_chunk=True)
    model = MiniCPMO45Code2Wav(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model="/fake/model", stage_connector_config=connector))
    )
    assert model._cfm_graph_config["segmented_att_copy_max_bytes"] == (64 * 2**20 if replica_id == "1" else 0)


@pytest.mark.parametrize("deploy_name", [_DEPLOY, "minicpmo_4_5_turn.yaml"])
@pytest.mark.parametrize("platform", ["cuda", "npu", "rocm", "xpu", "musa", "cpu"])
def test_reference_optimizations_are_cuda_only(monkeypatch, deploy_name, platform):
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    path = get_deploy_config_path(deploy_name)
    deploy = _apply_platform_overrides(load_deploy_config(path), platform=platform)
    if platform == "npu" and deploy_name == "minicpmo_4_5_turn.yaml":
        assert deploy.session_mode == "turn"
        config = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_PIPELINE, user_deploy_config=deploy)
        compilation = config.stage_by_id(0).compilation_config
        assert compilation.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
        assert compilation.prefill_cudagraph_capture_token_sizes is None
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    stage_extra = get_stage_connector_spec(transfer, stage_id=2, async_chunk=True)["extra"]
    resolved_extra = deploy.connectors["connector_of_shared_memory"]["extra"]
    for extra in (stage_extra, resolved_extra):
        assert extra["token2wav_n_timesteps"] == 5
        assert extra.get("flow_reference_max_codec_frames", 0) == (50 if platform == "cuda" else 0)
        assert extra.get("flow_cache_suffix_frames", 100) == (50 if platform == "cuda" else 100)
        assert extra.get("flow_cuda_relative_sdpa", False) is (platform == "cuda")
        for flag in (
            "token2wav_float16",
            "token2wav_spk_cuda_graph",
            "token2wav_s3_cuda_graph",
        ):
            assert extra.get(flag, False) is (platform == "cuda")
        assert extra.get("cfm_drop_upstream_att_buffer", False) is (platform in ("cuda", "npu"))
        if platform == "cuda" and deploy_name == _DEPLOY:
            assert extra["micro_batch_size"] == 8
            assert extra["token2wav_setup_cache_size"] == 16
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
        ("npu", _DEPLOY, {}, "unsupported", True),
        ("npu", _DEPLOY, {}, "yaml_cap", True),
        ("npu", _DEPLOY, {"stage_0_enforce_eager": True}, "explicit", True),
        *[
            ("npu", _DEPLOY, {"stage_0_compilation_config": profile}, "explicit", True)
            for profile in (
                {"cudagraph_mode": "FULL_DECODE_ONLY"},
                {"cudagraph_mode": "NONE"},
                {"cudagraph_mode": "FULL", "prefill_cudagraph_capture_token_sizes": [96]},
                {"prefill_cudagraph_capture_token_sizes": list[int]()},
            )
        ],
        ("npu", _DEPLOY, {}, "filtered", False),
        ("npu", _DEPLOY, {}, "replicated", False),
        ("npu", _DEPLOY, {}, "mr1", False),
        ("npu", _DEPLOY, {"stage_0_additional_config": {COLOCATED_NPU_DUPLEX_KEY: False}}, "default", False),
        ("npu", _DEPLOY, {"stage_2_devices": "1"}, "default", False),
        ("npu", "minicpmo_4_5_2device.yaml", {}, "default", False),
        ("cuda", _DEPLOY, {}, "default", False),
    ],
)
def test_duplex_preparation_defaults_follow_resolved_placement(
    monkeypatch, tmp_path, platform, deploy_name, cli_overrides, deployment, prepared
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", platform)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: platform == "npu")
    monkeypatch.setattr(AsyncOmniEngine, "_initialize_stages", lambda self, stage_init_timeout: None)
    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.supports_colocated_npu_duplex_preparation",
        lambda device: device == 0 and deployment != "unsupported",
    )
    path = Path(get_deploy_config_path(deploy_name))
    if deployment == "yaml_cap":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        stage = next(s for s in raw["platforms"]["npu"]["stages"] if s["stage_id"] == 0)
        stage["compilation_config"]["max_prefill_cudagraph_capture_tokens"] = 128
        path = tmp_path / deploy_name
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    deploy = load_deploy_config(path)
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
    if platform == "cuda":
        assert "duplex_encoder_config" not in worker_config
        assert "duplex_encoder_endpoints" not in worker_config
        assert "minicpmo_duplex_early_cpu_preprocessing" not in worker_config
        assert "minicpmo_duplex_split_prefill_decode" not in worker_config
    if prepared:
        assert not engine_args.get("hf_overrides")
    if deployment == "yaml_cap":
        compilation = engine_args["compilation_config"]
        assert compilation.max_prefill_cudagraph_capture_tokens == 128
        assert compilation.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
        assert compilation.prefill_cudagraph_capture_token_sizes is None
    use_full_profile = prepared and deployment == "default"
    if use_full_profile:
        assert engine_args["compilation_config"].cudagraph_mode is CUDAGraphMode.FULL
        assert engine_args["compilation_config"].prefill_cudagraph_capture_token_sizes == [80, 96, 160, 240, 320, 400]
    elif prepared:
        assert thinker.compilation_config is not None and thinker.compilation_config is original_modes[thinker.stage_id]
    for stage in engine.stage_configs:
        if stage is not thinker or not use_full_profile:
            assert stage.compilation_config == original_modes[stage.stage_id]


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


def test_two_card_npu_child_legacy_route_null_clears_inherited_policy(tmp_path, monkeypatch):
    """A child YAML that nulls the legacy route key must disable the parent policy."""
    child = tmp_path / "child_legacy_route_null.yaml"
    child.write_text(
        yaml.safe_dump(
            {
                "base_config": str(get_deploy_config_path("minicpmo_4_5_2device.yaml")),
                "platforms": {
                    "npu": {
                        "stages": [
                            {
                                "stage_id": 2,
                                "engine_extras": {"additional_config": {"minicpmo_vocoder_replica_route": None}},
                            }
                        ]
                    }
                },
            }
        )
    )

    config, stages = _resolve_stages(monkeypatch, "npu", str(child))
    assert config.session_mode == "duplex"
    options = stages[2].yaml_engine_args["additional_config"]
    assert "minicpmo_vocoder_replica_route" not in options
    assert options["replica_routing_policy"] is None


@pytest.mark.parametrize("container", ["engine_extras", "engine_args"])
def test_two_card_child_legacy_route_null_clears_npu_platform_default(tmp_path, container):
    parent = tmp_path / "parent.yaml"
    parent.write_text(
        f'stages:\n  - stage_id: 2\n    devices: "0,1"\nplatforms:\n  npu:\n    stages:\n      - stage_id: 2\n        {container}:\n          additional_config:\n            replica_routing_policy: adaptive_secondary\n',
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text(
        f"base_config: parent.yaml\nplatforms:\n  npu:\n    stages:\n      - stage_id: 2\n        {container}:\n          additional_config:\n            minicpmo_vocoder_replica_route: null\n",
        encoding="utf-8",
    )
    vocoder = _apply_platform_overrides(load_deploy_config(tmp_path / "child.yaml"), platform="npu").stages[0]
    options = vocoder.engine_extras["additional_config"]
    assert "minicpmo_vocoder_replica_route" not in options
    assert options["replica_routing_policy"] is None


def test_child_legacy_route_null_clears_npu_additional_config_defaults(tmp_path):
    (tmp_path / "parent.yaml").write_text(
        """stages:
  - stage_id: 2
    devices: "0,1"
platforms:
  npu:
    stages:
      - stage_id: 2
        additional_config_defaults:
          minicpmo_vocoder_replica_route: adaptive_secondary
          generation_max_regular_batch: 16
""",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        """base_config: parent.yaml
stages:
  - stage_id: 2
    additional_config:
      minicpmo_vocoder_replica_route: null
""",
        encoding="utf-8",
    )

    vocoder = _apply_platform_overrides(load_deploy_config(child), platform="npu").stages[0]
    assert vocoder.engine_extras["additional_config"] == {
        "replica_routing_policy": None,
        "generation_max_regular_batch": 16,
    }


def test_child_legacy_route_null_clears_nested_engine_args_defaults(tmp_path):
    (tmp_path / "parent.yaml").write_text(
        """stages:
  - stage_id: 2
    devices: "0,1"
platforms:
  npu:
    stages:
      - stage_id: 2
        engine_args:
          additional_config_defaults:
            replica_routing_policy: adaptive_secondary
            generation_max_regular_batch: 16
""",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        """base_config: parent.yaml
platforms:
  npu:
    stages:
      - stage_id: 2
        engine_args:
          additional_config_defaults:
            minicpmo_vocoder_replica_route: null
""",
        encoding="utf-8",
    )

    vocoder = _apply_platform_overrides(load_deploy_config(child), platform="npu").stages[0]
    options = vocoder.engine_extras["additional_config"]
    assert "minicpmo_vocoder_replica_route" not in options
    assert options == {"replica_routing_policy": None, "generation_max_regular_batch": 16}
