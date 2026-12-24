# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for DFX runner metadata field exclusion."""

import json
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class ServerEndpoint:
    """Stand-in for the launched Omni server used by ``test_performance_benchmark``."""

    host: str = "localhost"
    port: int = 8000
    model: str = "model"
    judge_base_url: str | None = None
    config_path: str | None = None
    server_revision: str | None = None


@dataclass(frozen=True)
class PytestOptions:
    """Typed option reader for direct benchmark-runner unit tests."""

    assert_baseline: bool = True
    require_baseline: bool = False
    require_duplex_eval_score_floors: bool = False

    def getoption(self, name: str) -> bool:
        return bool(getattr(self, name))


def test_request_failure_assertion_shows_the_underlying_error():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="server_vad_unavailable: missing Silero") as caught:
        assert_result({"completed": 0, "errors": ["", "server_vad_unavailable: missing Silero"]}, {}, 120)
    assert "0/120 completed" in str(caught.value)


@pytest.mark.parametrize("enabled", [False, True])
def test_server_vad_preflight_checks_only_enabled_vad_workloads(monkeypatch, enabled):
    from tests.dfx.perf.scripts import run_benchmark
    from vllm_omni.engine.duplex.vad import ServerVADUnavailableError, SileroVADBackendProvider

    monkeypatch.setattr(
        run_benchmark,
        "BENCHMARK_CONFIGS",
        [
            {
                "test_name": "offline-vad",
                "benchmark_params": [{"enabled": enabled, "duplex_eval_turn_detection": "server_vad"}],
            }
        ],
    )
    calls = []

    def unavailable(self):
        calls.append(self.model_path)
        raise ServerVADUnavailableError("server_vad needs a local Silero artifact")

    monkeypatch.setattr(SileroVADBackendProvider, "get", unavailable)
    if enabled:
        with pytest.raises(ServerVADUnavailableError, match="local Silero artifact"):
            run_benchmark._preflight_server_vad("offline-vad", [])
        assert calls == [None]
    else:
        run_benchmark._preflight_server_vad("offline-vad", [])
        assert calls == []


@pytest.mark.parametrize(
    "deploy_args",
    [
        ("--deploy-config", "offline.yaml"),
        ("--deploy-config=offline.yaml",),
        ("--deploy-config", "unused.yaml", "--deploy-config", "offline.yaml"),
        ("--deploy-config=unused.yaml", "--deploy-config=offline.yaml"),
        ("--deploy-config", "unused.yaml", "--deploy-config=offline.yaml"),
        ("--deploy-config=unused.yaml", "--deploy-config", "offline.yaml"),
    ],
)
def test_server_vad_preflight_fails_before_model_resolution_or_server_start(monkeypatch, deploy_args):
    from tests.dfx.perf.scripts import run_benchmark
    from vllm_omni.config import stage_config
    from vllm_omni.engine.duplex.vad import ServerVADUnavailableError, SileroVADBackendProvider

    monkeypatch.setattr(
        run_benchmark,
        "BENCHMARK_CONFIGS",
        [
            {
                "test_name": "offline-vad",
                "benchmark_params": [{"duplex_eval_turn_detection": "server_vad"}],
            }
        ],
    )
    deploy_paths = []

    def resolve_deploy(path):
        deploy_paths.append(path)
        return {"duplex_session": {"server_vad_model_path": f"/models/{Path(path).stem}/silero.onnx"}}

    monkeypatch.setattr(stage_config, "resolve_deploy_yaml", resolve_deploy)
    selected = []

    def unavailable(self):
        selected.append(self.model_path)
        raise ServerVADUnavailableError("Configured Silero VAD model does not exist")

    def must_not_start(*args, **kwargs):
        pytest.fail("model startup ran before VAD validation")

    monkeypatch.setattr(SileroVADBackendProvider, "get", unavailable)
    monkeypatch.setattr(run_benchmark, "_resolve_offline_model", must_not_start)
    monkeypatch.setattr(run_benchmark, "OmniServer", must_not_start)
    server = ("offline-vad", "model", None, None, deploy_args, True)
    with pytest.raises(ServerVADUnavailableError, match="does not exist"):
        with run_benchmark._start_omni_server(server):
            pytest.fail("unavailable VAD yielded a server")
    # Match the serving CLI: the final flag overrides any earlier default.
    assert deploy_paths == ["offline.yaml"]
    assert selected == ["/models/offline/silero.onnx"]


def test_task_excluded_from_cli_args():
    """'task' field must not become --task CLI arg."""
    params = {
        "task": "voice_clone",
        "dataset_name": "seed-tts",
        "backend": "openai-audio-speech",
        "endpoint": "/v1/audio/speech",
        "percentile-metrics": "audio_rtf,audio_ttfp",
        "baseline": {"H100": {"mean_audio_rtf": [0.5]}},
    }
    exclude_keys = {
        "request_rate",
        "baseline",
        "num_prompts",
        "max_concurrency",
        "task",
        "enabled",
        "eval_phase",
        "trust_remote_code",
    }
    args = []
    for key, value in params.items():
        if key in exclude_keys or value is None:
            continue
        arg_name = f"--{key.replace('_', '-')}"
        if isinstance(value, bool) and value:
            args.append(arg_name)
        elif isinstance(value, dict):
            args.extend([arg_name, json.dumps(value)])
        elif not isinstance(value, bool):
            args.extend([arg_name, str(value)])
    assert "--task" not in args
    assert "--enabled" not in args
    assert "--dataset-name" in args


def test_default_runner_discovery_excludes_sglang():
    from tests.dfx.perf.scripts import run_benchmark

    assert run_benchmark.SERVER_TYPE == "vllm-omni"
    assert all(cfg.get("server_type", "vllm-omni") == "vllm-omni" for cfg in run_benchmark.BENCHMARK_CONFIGS)


@pytest.mark.parametrize(
    ("config_name", "model_type"),
    [
        ("adapters/qwen3_tts_base_h100_c64.json", "tts"),
        ("adapters/qwen3_omni_seed_tts_h100.json", "omni"),
        ("adapters/qwen3_omni_seed_tts_replica2.json", "omni"),
    ],
)
def test_explicit_sglang_config_uses_shared_marks(monkeypatch, tmp_path, config_name: str, model_type: str):
    import runpy
    import sys
    from pathlib import Path

    config = Path(__file__).parents[1] / config_name
    if config.parent.name == "adapters":
        from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

        resolved = resolve_comparison_config(config)
        config = tmp_path / "resolved.json"
        config.write_text(json.dumps(resolved), encoding="utf-8")
    runner = Path(__file__).parents[1] / "scripts" / "run_benchmark.py"
    monkeypatch.setattr(sys, "argv", ["pytest", "--test-config-file", str(config)])
    module = runpy.run_path(str(runner))
    assert module["SERVER_TYPE"] == "sglang-omni"
    expected_pairs = 2 if config_name.endswith("qwen3_omni_seed_tts_h100.json") else 1
    assert len(module["paired_benchmark_params"]) == expected_pairs
    names = {mark.name for mark in module["paired_benchmark_params"][0].marks}
    assert {"gpu", "cuda", "H100", "cards_2", "full_model", model_type} <= names


@pytest.mark.parametrize("sweep_name,sweep_values", [("max_concurrency", [1, 2]), ("request_rate", [0.1, 0.2])])
def test_sglang_uses_common_client_metadata(monkeypatch, sweep_name, sweep_values):
    from pathlib import Path

    from tests.dfx.perf.scripts import run_benchmark

    monkeypatch.setattr(run_benchmark, "SERVER_TYPE", "sglang-omni")
    monkeypatch.setattr(
        run_benchmark,
        "CONFIG_FILE_PATH",
        str(Path(__file__).parents[1] / "adapters" / "qwen3_omni_seed_tts_h100.json"),
    )
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H200")
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        return {"completed": kwargs["num_prompt"]}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    run_benchmark.test_performance_benchmark(
        ServerEndpoint(model="test-model"),
        {
            "test_name": "sglang_smoke",
            "params": {
                "dataset_name": "seed-tts",
                "num_prompts": [1, 2],
                sweep_name: sweep_values,
                "num_warmups": [0, 3],
            },
        },
        pytestconfig=PytestOptions(assert_baseline=False),
    )
    assert len(calls) == 2
    for index, call in enumerate(calls):
        assert call["resource_label"] == "H200"
        assert call["num_warmups"] == [0, 3][index]
        assert call["args"].count("--model") == 1
        metadata = call["experiment_metadata"]
        assert metadata["server_type"] == "sglang-omni"
        assert metadata["server_revision"] is None
        assert metadata["workload"]["num_warmups"] == call["num_warmups"]
        assert metadata["workload"]["num_prompts"] == index + 1
        assert metadata["workload"]["max_concurrency"] == (
            sweep_values[index] if sweep_name == "max_concurrency" else None
        )
        assert metadata["workload"]["request_rate"] == (
            "inf" if sweep_name == "max_concurrency" else sweep_values[index]
        )


def test_enabled_false_entry_is_skipped():
    """benchmark_params entry with enabled=false should be skipped."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    from tests.dfx.conftest import create_test_parameter_mapping

    configs = [
        {
            "test_name": "test_model",
            "server_params": {"model": "some/model"},
            "benchmark_params": [
                {
                    "task": "voice_clone",
                    "enabled": True,
                    "dataset_name": "seed-tts",
                    "backend": "openai-audio-speech",
                    "endpoint": "/v1/audio/speech",
                    "num_prompts": [10],
                    "max_concurrency": [1],
                    "percentile-metrics": "audio_rtf",
                    "baseline": {},
                },
                {
                    "task": "voice_design",
                    "enabled": False,
                    "dataset_name": "seed-tts-design",
                    "backend": "openai-audio-speech",
                    "endpoint": "/v1/audio/speech",
                    "num_prompts": [5],
                    "max_concurrency": [1],
                    "percentile-metrics": "audio_rtf",
                    "baseline": {},
                },
            ],
        }
    ]
    mapping = create_test_parameter_mapping(configs)
    params = mapping["test_model"]["benchmark_params"]
    # Only the enabled=True entry should appear
    assert len(params) == 1
    assert params[0].get("task") == "voice_clone"


def test_resolve_pytest_marks_hardware_dict_with_extra():
    from tests.dfx.conftest import resolve_pytest_marks

    marks = resolve_pytest_marks(
        [
            {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 2}},
            "full_model",
            "diffusion",
            "local_model",
        ]
    )
    names = {m.name for m in marks}
    assert "H100" in names
    assert "cuda" in names
    assert "gpu" in names
    assert "cards_2" in names
    assert "full_model" in names
    assert "diffusion" in names
    assert "local_model" in names


def test_resolve_pytest_marks_rejects_legacy_object_format():
    from tests.dfx.conftest import resolve_pytest_marks

    with pytest.raises(ValueError, match="mark must be a list"):
        resolve_pytest_marks(
            {
                "hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 1},
                "marks": ["full_model"],
            }
        )


def test_resource_label_for_filename():
    from tests.dfx.conftest import resource_label_for_filename

    assert resource_label_for_filename("H100") == ""
    assert resource_label_for_filename("L4") == "L4"
    assert resource_label_for_filename("910B") == "910B"
    assert resource_label_for_filename("na") == "na"


def test_hardware_json_value():
    from tests.dfx.conftest import hardware_json_value

    assert hardware_json_value("H100") == "H100"
    assert hardware_json_value("na") == ""
    assert hardware_json_value(None) == ""


def test_get_runtime_resource_label(monkeypatch):
    from tests.dfx.conftest import get_runtime_resource_label

    monkeypatch.setattr(
        "tests.helpers.hardware._read_runtime_device_name",
        lambda *, device_id=0: "NVIDIA H100 80GB HBM3",
    )
    assert get_runtime_resource_label(refresh=True) == "H100"
    monkeypatch.setattr(
        "tests.helpers.hardware._read_runtime_device_name",
        lambda *, device_id=0: "Ascend910B2",
    )
    assert get_runtime_resource_label(refresh=True) == "910B"


def test_load_benchmark_configs_from_dir(tmp_path):
    from tests.dfx.conftest import load_benchmark_configs

    (tmp_path / "a.json").write_text(
        json.dumps([{"test_name": "test_a", "server_params": {"model": "m/a"}, "benchmark_params": []}]),
        encoding="utf-8",
    )
    (tmp_path / "b.json").write_text(
        json.dumps([{"test_name": "test_b", "server_params": {"model": "m/b"}, "benchmark_params": []}]),
        encoding="utf-8",
    )
    configs = load_benchmark_configs(config_dir=tmp_path)
    assert [c["test_name"] for c in configs] == ["test_a", "test_b"]


def test_load_benchmark_configs_rejects_explicit_retired_schema(tmp_path):
    """An explicit dataset-only perf JSON fails at load, before parametrization."""
    from tests.dfx.conftest import load_benchmark_configs

    case_name = "test_retired_diffusion_case"
    legacy_path = tmp_path / "legacy_diffusion_perf.json"
    legacy_path.write_text(
        json.dumps(
            [
                {
                    "test_name": case_name,
                    "server_params": {"model": "org/retired-model"},
                    "benchmark_params": [{"name": "row", "dataset": "random", "task": "t2v"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    def assert_rejected(caught) -> None:
        message = str(caught.value)
        assert str(legacy_path.resolve()) in message
        assert case_name in message
        assert "dataset_name" in message
        assert "run_benchmark.py" in message
        assert "run_diffusion_benchmark.py" in message

    with pytest.raises(ValueError) as explicit:
        load_benchmark_configs(str(legacy_path))
    assert_rejected(explicit)

    with pytest.raises(ValueError) as merged:
        load_benchmark_configs(config_dir=tmp_path)
    assert_rejected(merged)


def test_create_unique_server_pytest_params_applies_marks(tmp_path):
    from tests.dfx.conftest import create_unique_server_pytest_params

    configs = [
        {
            "test_name": "test_with_mark",
            "mark": [
                {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 1}},
                "full_model",
            ],
            "server_params": {"model": "some/model"},
            "benchmark_params": [{"name": "p0", "num_prompts": 1}],
        },
        {
            "test_name": "test_without_mark",
            "server_params": {"model": "other/model"},
            "benchmark_params": [{"name": "p0", "num_prompts": 1}],
        },
    ]
    params = create_unique_server_pytest_params(configs, tmp_path)
    by_id = {p.id: p for p in params}
    assert len(by_id["test_with_mark"].values) == 1
    assert isinstance(by_id["test_with_mark"].values[0], tuple)
    assert any(m.name == "H100" for m in by_id["test_with_mark"].marks)
    assert not any(m.name == "B200" for m in by_id["test_with_mark"].marks)
    assert not any(m.name == "H100" for m in by_id["test_without_mark"].marks)


def test_buildkite_perf_steps_use_matching_runner_schema():
    """Buildkite perf steps must point at ``run_benchmark.py`` and the current schema.

    Regression for #8074: the NPU nightly HunyuanVideo-1.5 step kept invoking
    ``run_diffusion_benchmark.py`` after the JSON was migrated to the omni-bench
    schema (#7737). The runner skipped every case, pytest selected 0 tests, and
    the step failed with exit 5. The retired runner is gone. A case is still
    rejected when any ``benchmark_params`` dict has ``dataset`` and does not
    have ``dataset_name``.
    """
    import json
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[4]
    step_re = re.compile(
        r"tests/dfx/perf/scripts/run_benchmark\.py"
        r".*?--test-config-file(?:=|\s+)(?P<file>\S+\.json)"
    )
    pipelines = sorted(repo_root.glob(".buildkite/**/*.yml")) + sorted(repo_root.glob(".buildkite/**/*.yaml"))
    assert pipelines, "no Buildkite pipelines found"

    invocations = 0
    for pipeline in pipelines:
        for match in step_re.finditer(pipeline.read_text(encoding="utf-8")):
            invocations += 1
            config_rel = match.group("file")
            config_path = repo_root / config_rel
            assert config_path.exists(), f"{pipeline}: perf config not found: {config_rel}"
            cases = json.loads(config_path.read_text(encoding="utf-8"))
            mismatched = [
                cfg["test_name"]
                for cfg in cases
                if any(
                    isinstance(params, dict) and "dataset" in params and "dataset_name" not in params
                    for params in cfg.get("benchmark_params") or []
                )
            ]
            assert not mismatched, (
                f"{pipeline}: run_benchmark.py runs {config_rel}, but case(s) {mismatched} "
                "use the retired diffusion-client schema (dataset without dataset_name)"
            )

    assert invocations, "no perf runner invocations found; the scan regex or pipeline layout changed"

    removed = (
        "tests/dfx/perf/tests/test_hunyuanvideo15_t2v_vllm_omni.json",
        "tests/dfx/perf/tests/test_hunyuanvideo15_i2v_vllm_omni.json",
        "tests/dfx/perf/tests/test_lingbot_video_vllm_omni.json",
        "tests/dfx/perf/tests/test_bagel_vllm_omni.json",
        "tests/dfx/perf/tests/test_boogu_image_vllm_omni.json",
        "tests/dfx/perf/tests/test_boogu_image_edit_vllm_omni.json",
        "tests/dfx/perf/tests/test_qwen_image_edit_2511_vllm_omni.json",
        "tests/dfx/perf/tests/test_qwen_image_layered_vllm_omni.json",
        "tests/dfx/perf/scripts/run_diffusion_benchmark.py",
    )
    pipeline_text = "\n".join(path.read_text(encoding="utf-8") for path in pipelines)
    assert "run_diffusion_benchmark.py" not in pipeline_text
    for config_rel in removed:
        assert not (repo_root / config_rel).exists()
        assert config_rel not in pipeline_text


def test_merge_omni_default_server_args_respects_json():
    from tests.dfx.perf.scripts.run_benchmark import _merge_omni_default_server_args

    extra = ("--stage-init-timeout", "1800", "--init-timeout", "1800", "--usp", "4")
    assert _merge_omni_default_server_args(extra, use_omni=True) == []
    assert _merge_omni_default_server_args((), use_omni=True) == [
        "--stage-init-timeout",
        "600",
        "--init-timeout",
        "900",
    ]
    assert _merge_omni_default_server_args((), use_omni=False) == []
    # Only fill the missing default; keep JSON's other timeouts.
    assert _merge_omni_default_server_args(("--stage-init-timeout=1800",), use_omni=True) == [
        "--init-timeout",
        "900",
    ]


def test_prefix_benchmark_uses_unified_runner(monkeypatch, pytestconfig):
    from pathlib import Path

    from tests.dfx.conftest import load_benchmark_configs
    from tests.dfx.perf.scripts import run_benchmark

    configs = load_benchmark_configs(str(Path(__file__).with_name("test_hunyuan_image3_prefix_caching.json")))
    assert len(configs) == 3
    assert all(config["benchmark_params"] == configs[0]["benchmark_params"] for config in configs)
    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", configs)
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        assert "--name" not in kwargs["args"]
        assert "--required-duplex-metrics" not in kwargs["args"]
        assert "--warmup-dataset-path" not in kwargs["args"]
        assert "tests/assets/hunyuan_image3/it2i.jsonl" in kwargs["args"]
        assert kwargs["num_warmups"] == 2
        return {"completed": 8}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    for config in configs:
        for params in config["benchmark_params"]:
            run_benchmark.test_performance_benchmark(
                SimpleNamespace(host="localhost", port=8000, model="test-model"),
                {"test_name": config["test_name"], "params": params},
                pytestconfig=pytestconfig,
            )
    assert len(calls) == 3


def test_benchmark_param_id_suffix_from_task_eval_phase():
    from tests.dfx.conftest import _unique_benchmark_param_id_suffixes

    params = [
        {"task": "default_voice", "eval_phase": "latency"},
        {"task": "default_voice", "eval_phase": "throughput"},
    ]
    assert _unique_benchmark_param_id_suffixes(params) == [
        "default_voice_latency",
        "default_voice_throughput",
    ]


def test_paired_omni_benchmark_reuses_server_and_preserves_case_metadata(tmp_path, monkeypatch):
    from tests.dfx.conftest import create_paired_omni_benchmark_pytest_params
    from tests.dfx.perf.scripts import run_benchmark

    configs = [
        {
            "test_name": "test_omni",
            "mark": [
                {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 1}},
                "omni",
            ],
            "server_params": {"model": "m/omni"},
            "benchmark_params": [{"name": "p0", "num_prompts": 1}, {"name": "p1", "num_prompts": 2}],
        },
        {
            "test_name": "test_tts",
            "mark": [
                {"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 1}},
                "tts",
            ],
            "server_params": {"model": "m/tts"},
            "benchmark_params": [{"name": "p0", "num_prompts": 1}],
        },
    ]
    params = create_paired_omni_benchmark_pytest_params(configs, tmp_path)
    by_id = {p.id: p for p in params}
    assert set(by_id) == {"test_omni-p0", "test_omni-p1", "test_tts-p0"}
    omni_row, bench_row = by_id["test_tts-p0"].values
    assert omni_row[0] == "test_tts"
    assert bench_row == ("test_tts", 0)
    assert any(m.name == "tts" for m in by_id["test_tts-p0"].marks)
    assert not any(m.name == "tts" for m in by_id["test_omni-p0"].marks)

    omni_p0_server = by_id["test_omni-p0"].values[0]
    omni_p1_server = by_id["test_omni-p1"].values[0]
    tts_server = by_id["test_tts-p0"].values[0]
    assert omni_p0_server == omni_p1_server
    assert omni_p0_server != tts_server

    events = []

    @contextmanager
    def fake_start(server_param):
        events.append(("start", server_param))
        yield object()
        events.append(("stop", server_param))

    monkeypatch.setattr(run_benchmark, "_start_omni_server", fake_start)
    active_context = run_benchmark._SingleActiveContext()
    try:
        first = run_benchmark.omni_server.__wrapped__(
            SimpleNamespace(param=omni_p0_server),
            active_context,
        )
        second = run_benchmark.omni_server.__wrapped__(
            SimpleNamespace(param=omni_p1_server),
            active_context,
        )
        assert first is second
        assert events == [("start", omni_p0_server)]

        third = run_benchmark.omni_server.__wrapped__(
            SimpleNamespace(param=tts_server),
            active_context,
        )
        assert third is not first
        assert events == [
            ("start", omni_p0_server),
            ("stop", omni_p0_server),
            ("start", tts_server),
        ]
    finally:
        active_context.close()


def test_run_benchmark_persists_distinct_benchmark_params_name(tmp_path, monkeypatch):
    """Two benchmark_params under one test_name must keep distinct saved identity."""
    import io
    from pathlib import Path

    from tests.dfx import conftest as dfx_conftest

    result_dir = tmp_path / "results"
    result_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(result_dir))

    class _FakePopen:
        def __init__(self, command, **kwargs):
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            result_dir_idx = command.index("--result-dir")
            filename_idx = command.index("--result-filename")
            out = Path(command[result_dir_idx + 1]) / command[filename_idx + 1]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"completed": 3, "request_throughput": 0.01}), encoding="utf-8")

        def wait(self):
            return 0

    monkeypatch.setattr(dfx_conftest.subprocess, "Popen", _FakePopen)

    shared_test = "test_wan22_i2v_usp2"
    name_a = "832x480_frames81_steps4"
    name_b = "1280x720_frames121_steps4"
    experiment_metadata = {"schema_version": 1, "workload": {"num_warmups": 2, "seed": None}}

    result_a = dfx_conftest.run_benchmark(
        args=["--host", "127.0.0.1", "--port", "8000"],
        test_name=shared_test,
        flow=1,
        dataset_name="random-mm",
        num_prompt=10,
        random_input_len=8,
        random_output_len=1,
        resource_label="H800",
        benchmark_params_name=name_a,
    )
    result_b = dfx_conftest.run_benchmark(
        args=["--host", "127.0.0.1", "--port", "8000"],
        test_name=shared_test,
        flow=1,
        dataset_name="random-mm",
        num_prompt=10,
        random_input_len=8,
        random_output_len=1,
        resource_label="H800",
        benchmark_params_name=name_b,
        experiment_metadata=experiment_metadata,
    )

    assert result_a["test_name"] == shared_test
    assert result_b["test_name"] == shared_test
    assert result_a["name"] == name_a
    assert result_b["name"] == name_b
    assert "benchmark_params" not in result_a
    assert "benchmark_params" not in result_b
    assert "experiment_metadata" not in result_a
    assert result_b["experiment_metadata"] == experiment_metadata

    files = sorted(p.name for p in result_dir.glob("result_*.json"))
    assert len(files) == 2
    assert any(name_a in name for name in files)
    assert any(name_b in name for name in files)
    assert files[0] != files[1]

    def omni_group_key(record: dict) -> tuple:
        return (
            record.get("model_id") or "",
            record.get("test_name") or "",
            record.get("name") or "",
            record.get("dataset_name") or "",
            record.get("max_concurrency") if record.get("max_concurrency") is not None else 0,
            record.get("num_prompts") if record.get("num_prompts") is not None else 0,
        )

    assert omni_group_key(result_a) != omni_group_key(result_b)


def test_is_hardware_nested_baseline():
    from tests.dfx.conftest import is_hardware_nested_baseline
    from tests.helpers.hardware import _RUNTIME_DEVICE_ALIASES
    from tests.helpers.mark import get_hardware_mark_list

    hardware_marks = get_hardware_mark_list()
    assert hardware_marks
    assert {"H100", "L4", "A3", "MI325", "B200"} <= hardware_marks
    assert "cuda" not in hardware_marks
    assert "full_model" not in hardware_marks

    # Runtime aliases are a full static list (independent of baseline allowlist).
    assert "H100" in _RUNTIME_DEVICE_ALIASES
    assert "A100" in _RUNTIME_DEVICE_ALIASES

    assert is_hardware_nested_baseline(
        {
            "H100": {"mean_ttft_ms": [1.0, 2.0], "mean_e2el_ms": [10.0, 20.0]},
            "A3": {"mean_ttft_ms": [0.9, 1.8], "mean_e2el_ms": [9.0, 18.0]},
        }
    )
    # Custom metric names under a known hardware label are allowed.
    assert is_hardware_nested_baseline({"H100": {"custom_stage_ms": 12.0, "foo_bar": [1.0, 2.0]}})
    assert is_hardware_nested_baseline({"A3": {"request_throughput": 0.5}})
    # Flat metric maps / concurrency-keyed maps are not hardware-nested.
    assert not is_hardware_nested_baseline({"mean_ttft_ms": [1.0, 2.0], "mean_e2el_ms": [10.0, 20.0]})
    assert not is_hardware_nested_baseline({"mean_ttft_ms": {"1": 1.0, "32": 2.0}})
    assert not is_hardware_nested_baseline({})
    # Alias-only labels (not [hardware-resource] markers) are rejected for baselines.
    assert not is_hardware_nested_baseline({"A100": {"throughput_qps": 1.0}})
    # Unknown top-level hardware label is rejected.
    assert not is_hardware_nested_baseline({"UnknownGPU": {"throughput_qps": 1.0}})
    # Empty per-hardware metric map is rejected.
    assert not is_hardware_nested_baseline({"H100": {}})


def test_resolve_baseline_for_sweep_keeps_all_hardware_for_one_concurrency():
    from tests.dfx.conftest import resolve_baseline_for_sweep

    baseline = {
        "H100": {
            "mean_ttft_ms": [96.4, 140.8, 271.9, 362.3, 507.8],
            "mean_e2el_ms": [18507.0, 28365.0, 31907.0, 48161.0, 72630.0],
        },
        "A3": {
            "mean_ttft_ms": [90.0, 130.0, 250.0, 340.0, 480.0],
            "mean_e2el_ms": [17000.0, 26000.0, 30000.0, 45000.0, 70000.0],
        },
    }
    # max_concurrency=[1,4,8,16,32] -> index 4 is concurrency 32
    got = resolve_baseline_for_sweep(baseline, sweep_index=4)
    assert got == {
        "H100": {"mean_ttft_ms": 507.8, "mean_e2el_ms": 72630.0},
        "A3": {"mean_ttft_ms": 480.0, "mean_e2el_ms": 70000.0},
    }
    # First sweep step keeps both hardware buckets too.
    got0 = resolve_baseline_for_sweep(baseline, sweep_index=0)
    assert set(got0) == {"H100", "A3"}
    assert got0["H100"]["mean_ttft_ms"] == 96.4
    assert got0["A3"]["mean_ttft_ms"] == 90.0


def test_resolve_baseline_for_sweep_rejects_flat_baseline():
    from tests.dfx.conftest import resolve_baseline_for_sweep

    with pytest.raises(ValueError, match=r"hardware-nested.*pyproject\.toml"):
        resolve_baseline_for_sweep(
            {"throughput_qps": [0.4, 0.6], "latency_mean": [1.0, 2.0]},
            sweep_index=1,
        )


def test_resolve_baseline_for_sweep_rejects_unknown_hardware_label():
    from tests.dfx.conftest import resolve_baseline_for_sweep

    with pytest.raises(ValueError, match=r"Unknown hardware label\(s\): \['A100'\].*pyproject\.toml"):
        resolve_baseline_for_sweep(
            {"A100": {"throughput_qps": 1.0}},
            sweep_index=0,
        )


def test_resolve_baseline_for_sweep_supports_list_and_scalar_under_hardware():
    from tests.dfx.conftest import resolve_baseline_for_sweep

    # Sweep-aligned lists under each hardware bucket (canonical form).
    listed = {
        "H100": {"throughput_qps": [0.4, 0.6, 0.8], "latency_mean": [1.0, 2.0, 3.0]},
        "A3": {"throughput_qps": [0.5, 0.7, 0.9], "latency_mean": [0.9, 1.8, 2.7]},
    }
    assert resolve_baseline_for_sweep(listed, sweep_index=1) == {
        "H100": {"throughput_qps": 0.6, "latency_mean": 2.0},
        "A3": {"throughput_qps": 0.7, "latency_mean": 1.8},
    }

    # Scalars under hardware stay as-is (single-concurrency cases).
    scalar = {"H100": {"throughput_qps": 0.5}}
    assert resolve_baseline_for_sweep(scalar, sweep_index=0) == {"H100": {"throughput_qps": 0.5}}
    # Custom metric names are preserved.
    custom = {"H100": {"custom_stage_ms": [10.0, 20.0]}}
    assert resolve_baseline_for_sweep(custom, sweep_index=1) == {"H100": {"custom_stage_ms": 20.0}}
    assert resolve_baseline_for_sweep(None) == {}
    assert resolve_baseline_for_sweep({}) == {}


def test_resolve_baseline_value_errors():
    from tests.dfx.conftest import resolve_baseline_value

    with pytest.raises(ValueError, match="sweep_index"):
        resolve_baseline_value([1.0, 2.0], sweep_index=None)
    with pytest.raises(IndexError):
        resolve_baseline_value([1.0], sweep_index=1)
    with pytest.raises(TypeError, match="not supported"):
        resolve_baseline_value({"1": 0.4}, sweep_index=0)


def test_omni_duplex_expected_audio_turns_accepts_complete_session():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    assert_result(
        {
            "completed": 1,
            "duplex_session_metrics": [{"audio_turn_count": 4}],
        },
        {"expected_duplex_audio_turns_per_session": 4},
        1,
    )


def test_omni_duplex_expected_audio_turns_rejects_incomplete_session():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="emitted 4 audio turns"):
        assert_result(
            {
                "completed": 1,
                "duplex_session_metrics": [{"audio_turn_count": 3}],
            },
            {"expected_duplex_audio_turns_per_session": 4},
            1,
        )


def test_qwen_image_warms_batched_shapes_once_before_concurrent_measurement(monkeypatch):
    from threading import Barrier

    from tests.dfx.perf.scripts import run_benchmark
    from tests.helpers.client import OnlineOmniClient

    cases = json.loads(Path(__file__).with_name("test_qwen_image_21_vllm_omni.json").read_text())
    case = next(c for c in cases if c["test_name"] == "test_qwen_image_21_single_device_step_execution")
    params = next(p for p in case["benchmark_params"] if p["name"] == "512x512_steps20_high_concurrency")
    original_body = params["extra_body"].copy()
    events = []
    barrier = Barrier(3, timeout=10)

    def send(self, request):
        body = request["json"]
        assert body["size"] == "512x512" and body["num_inference_steps"] == 20
        assert body["model"] == ServerEndpoint.model
        events.append(body["prompt"])
        barrier.wait()

    def benchmark(**kwargs):
        assert "--image-warmup-batches" not in kwargs["args"]
        events.append((kwargs["flow"], kwargs["num_prompt"], kwargs["num_warmups"]))
        return {"completed": kwargs["num_prompt"]}

    monkeypatch.setattr(OnlineOmniClient, "send_images_generations_http_request", send)
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")
    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    run_benchmark.test_performance_benchmark(
        ServerEndpoint(), {"test_name": case["test_name"], "params": params}, PytestOptions(assert_baseline=False)
    )
    assert events[0] == (1, 20, 8)
    assert len({len(prompt.split()) for prompt in events[1:4]}) == 3
    assert len(set(events[4:7])) == 1
    assert events[7:] == [(2, 40, 8), (4, 80, 8), (8, 160, 8)]
    assert params["extra_body"] == original_body


@pytest.mark.parametrize("key", ["extra_body", "extra-body"])
def test_image_warmup_matches_measured_payload(monkeypatch, key):
    from tests.dfx.perf.scripts.run_benchmark import _warmup_image_batches
    from tests.helpers.client import OnlineOmniClient

    body = {"width": 768, "height": 512, "num_inference_steps": 12, "num_outputs_per_prompt": 2}
    params = {"endpoint": "/v1/images/generations", "image_warmup_batches": [["a cat"]], key: body.copy()}
    sent = []
    monkeypatch.setattr(
        OnlineOmniClient, "send_images_generations_http_request", lambda self, req: sent.append(req["json"])
    )
    _warmup_image_batches(ServerEndpoint(), params)
    assert sent == [
        {
            "model": ServerEndpoint.model,
            "prompt": "a cat",
            "size": "768x512",
            "num_inference_steps": 12,
            "n": 2,
            "response_format": "b64_json",
        }
    ]
    assert params[key] == body


def test_image_warmup_rejects_other_endpoints():
    from tests.dfx.perf.scripts.run_benchmark import _warmup_image_batches

    with pytest.raises(ValueError, match="requires /v1/images/generations"):
        _warmup_image_batches(ServerEndpoint(), {"endpoint": "/v1/images/edits", "image_warmup_batches": [["a cat"]]})


@pytest.mark.parametrize("batches", ["a cat", [], [[]], ["a cat"], [[""]], [["a cat", 1]]])
def test_image_warmup_rejects_invalid_batches(batches):
    from tests.dfx.perf.scripts.run_benchmark import _warmup_image_batches

    with pytest.raises(ValueError, match="non-empty list of non-empty prompt lists"):
        _warmup_image_batches(ServerEndpoint(), {"endpoint": "/v1/images/generations", "image_warmup_batches": batches})


def test_image_warmup_failure_stops_the_sweep(monkeypatch):
    from tests.dfx.perf.scripts import run_benchmark
    from tests.helpers.client import OnlineOmniClient

    def fail(self, request):
        raise AssertionError("invalid warmup image")

    monkeypatch.setattr(OnlineOmniClient, "send_images_generations_http_request", fail)
    with pytest.raises(AssertionError, match="invalid warmup image"):
        run_benchmark._warmup_image_batches(
            ServerEndpoint(), {"endpoint": "/v1/images/generations", "image_warmup_batches": [["test"]]}
        )


def test_num_warmups_preserves_explicit_zero():
    from tests.dfx.perf.scripts.run_benchmark import _resolve_num_warmups

    assert _resolve_num_warmups({}, default=4) == 4
    assert _resolve_num_warmups({"num_warmups": 0}, default=4) == 0


def test_tts_sweeps_report_streaming_metrics() -> None:
    cases = json.loads(Path(__file__).with_name("test_tts.json").read_text(encoding="utf-8"))
    for case in cases:
        for sweep in case["benchmark_params"]:
            metrics = sweep["percentile-metrics"].split(",")
            assert metrics.count("audio_icl") == 1
            assert metrics.count("audio_underrun") == 1


def test_voxtral_and_chatterbox_perf_cases_are_removed():
    config_path = Path(__file__).with_name("test_tts.json")
    names = {case["test_name"] for case in json.loads(config_path.read_text(encoding="utf-8"))}
    assert names.isdisjoint(
        {
            "test_voxtral_tts",
            "test_chatterbox_turbo_graph",
            "test_chatterbox_turbo_eager",
            "test_chatterbox_original_graph",
            "test_chatterbox_original_eager",
        }
    )
    assert {"test_qwen3_tts_base", "test_qwen3_tts_customvoice", "test_qwen3_tts_voicedesign"} <= names


def _qwen3_c8_params(config):
    return next(p for p in config["benchmark_params"] if p["name"] == "c8_accuracy_response_stats")


@pytest.mark.parametrize("dataset", ["omniinteract", "omni_duplex_eval"])
def test_qwen3_duplex_c8_measures_and_judges_distinct_samples(monkeypatch, dataset, pytestconfig):
    from dataclasses import dataclass
    from pathlib import Path

    from tests.dfx.perf.scripts import run_benchmark
    from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    config_path = Path(__file__).with_name(f"test_qwen3_omni_duplex_{dataset}.json")
    config = json.loads(config_path.read_text())[0]
    params = _qwen3_c8_params(config)
    count = 60 if dataset == "omniinteract" else 120
    prefix = "omniinteract" if dataset == "omniinteract" else "duplex_eval"
    assert not params.get("duplex_performance_only")

    @dataclass
    class ServerEndpoint:
        host: str = "localhost"
        port: int = 8000
        model: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        judge_base_url: str = "http://localhost:8001"

    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        assert "--num-warmups" not in kwargs["args"]
        assert "--name" not in kwargs["args"]
        return {"completed": kwargs["num_prompt"]}

    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [config])
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")
    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    monkeypatch.setattr(
        run_benchmark, "assert_result", lambda *args, check_baseline=False, require_baseline=False: None
    )
    run_benchmark.test_performance_benchmark(
        ServerEndpoint(), {"test_name": config["test_name"], "params": params}, pytestconfig=pytestconfig
    )
    assert len(calls) == 1
    call = calls[0]
    assert (call["flow"], call["num_prompt"], call["num_warmups"]) == (8, count, 8)
    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(call["args"])
    assert args.num_prompts == count and args.max_concurrency == 8
    assert args.duplex_metric_aggregation == "response"
    assert args.duplex_sample_pool_size is None
    assert args.disable_shuffle and args.save_detailed
    assert args.ready_check_timeout_sec == 0
    assert getattr(args, f"{prefix}_evaluate")
    assert getattr(args, f"{prefix}_judge_base_url") == ServerEndpoint.judge_base_url
    assert getattr(args, f"{prefix}_judge_model") == params[f"{prefix}_judge_model"]
    if dataset == "omniinteract":
        assert args.omniinteract_subsets == params["omniinteract_subsets"].split()
        assert args.omniinteract_require_response
    else:
        assert len(set(args.duplex_eval_ids)) == count
        assert args.duplex_eval_split == params["duplex_eval_split"]
        assert args.duplex_eval_mix == params["duplex_eval_mix"]


def test_num_warmups_resolves_each_sweep_point():
    from tests.dfx.perf.scripts.run_benchmark import _resolve_num_warmups

    assert [
        _resolve_num_warmups({"num_warmups": [1, 8, 16]}, default=4, sweep_index=i, sweep_size=3) for i in range(3)
    ] == [1, 8, 16]


@pytest.mark.parametrize("invalid_metric", [False, True])
def test_perf_sweep_collects_all_baseline_regressions(monkeypatch, pytestconfig, invalid_metric):
    from tests.dfx.conftest import PerformanceBaselineRegressionError
    from tests.dfx.perf.scripts import run_benchmark

    config = {
        "test_name": "test_collect_baselines",
        "server_params": {"model": "test-model"},
        "benchmark_params": [],
    }
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs["flow"])
        return {"completed": kwargs["num_prompt"], "flow": kwargs["flow"]}

    def assert_regression(result, _params, _num_prompt, *, check_baseline=False, require_baseline=False):
        metrics = {"mean_audio_rtf"}
        raise PerformanceBaselineRegressionError(
            f"performance baseline regression:\nflow={result['flow']}",
            failed_metrics=metrics,
            threshold_metrics=set() if invalid_metric and result["flow"] == 4 else metrics,
        )

    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [config])
    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    monkeypatch.setattr(run_benchmark, "assert_result", assert_regression)
    case = {
        "test_name": config["test_name"],
        "params": {"num_prompts": [2, 4], "max_concurrency": [1, 4]},
    }

    with pytest.raises(PerformanceBaselineRegressionError) as exc_info:
        run_benchmark.test_performance_benchmark(
            ServerEndpoint(model="test-model"),
            case,
            pytestconfig=pytestconfig,
        )

    assert calls == [1, 4]
    assert exc_info.value.is_threshold_regression == (not invalid_metric)
    message = str(exc_info.value)
    assert "across 2 sweep(s)" in message
    assert "max_concurrency=1 num_prompts=2" in message
    assert "max_concurrency=4 num_prompts=4" in message


@pytest.mark.parametrize(
    "warmups,message",
    [
        ([], "one value per sweep point"),
        ([1, 8], "one value per sweep point"),
        ([1, -1], "one value per sweep point"),
        ([1, 8, False], "a non-negative integer or a list of them"),
        ([1, 8, -1], "a non-negative integer or a list of them"),
        ([1, 8, 1.5], "a non-negative integer or a list of them"),
    ],
)
def test_num_warmups_rejects_invalid_sweep(warmups, message):
    from tests.dfx.perf.scripts.run_benchmark import _resolve_num_warmups

    with pytest.raises(ValueError, match=message):
        _resolve_num_warmups({"num_warmups": warmups}, default=16, sweep_index=0, sweep_size=3)


def test_omniinteract_result_accepts_complete_artifacts():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    assert_result(
        {
            "completed": 4,
            "omniinteract": {"total": 4, "success": 4, "failed": 0, "artifacts_complete": True},
        },
        {"dataset_name": "omniinteract"},
        4,
    )


def _duplex_eval_result():
    return {
        "completed": 1,
        "duplex_session_metrics": [{"client_ttfp_ms": {"count": 1, "mean": 200.0}}],
        "omni_duplex_eval": {
            "published": 1,
            "published_with_unfinished_responses": 0,
            "artifact_errors": [],
            "accuracy": {"status": "completed", "total": 1, "evaluated": 1, "failed": 0, "skipped": 0},
        },
    }


@pytest.mark.parametrize("evaluate", [False, True])
def test_duplex_eval_result_accepts_complete_measurements(evaluate):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = _duplex_eval_result()
    if not evaluate:
        del result["omni_duplex_eval"]["accuracy"]
    assert_result(result, {"dataset_name": "omni-duplex-eval", "duplex_eval_evaluate": evaluate}, 1)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("published", 0, "artifacts are incomplete"),
        ("artifact_errors", ["disk full"], "publication failed"),
        ("published_with_unfinished_responses", 1, "responses are unfinished"),
        ("accuracy", None, "accuracy is missing"),
        ("accuracy", {"status": "partial"}, "accuracy did not complete"),
        ("accuracy", {"status": "completed", "total": 1, "evaluated": 0, "failed": 0, "skipped": 1}, "coverage"),
    ],
)
def test_duplex_eval_result_rejects_incomplete_artifacts_or_judging(field, value, match):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = _duplex_eval_result()
    result["omni_duplex_eval"][field] = value
    with pytest.raises(AssertionError, match=match):
        assert_result(result, {"dataset_name": "omni-duplex-eval", "duplex_eval_evaluate": True}, 1)


_CALIBRATED_DUPLEX_EVAL_FLOORS = {
    "min_rtd_mean_content_score": 1.8,
    "min_rtd_mean_temporal_score": 1.4,
    "min_pr_mean_all_success": 0.28,
}


@pytest.mark.parametrize(
    ("hardware", "enforce_score_floors"),
    [("H100", True), ("MI300", False)],
)
def test_duplex_eval_score_floors_follow_configured_baseline(monkeypatch, hardware, enforce_score_floors):
    from tests.dfx.perf.scripts import run_benchmark
    from tests.e2e.accuracy.omni_duplex_eval import validation

    observed = []
    monkeypatch.setattr(
        validation,
        "load_accuracy_config",
        lambda *args: {
            "baseline": {
                "H100": dict(_CALIBRATED_DUPLEX_EVAL_FLOORS),
                "B200": dict(_CALIBRATED_DUPLEX_EVAL_FLOORS),
                "A3": dict(_CALIBRATED_DUPLEX_EVAL_FLOORS),
            }
        },
    )
    monkeypatch.setattr(
        validation,
        "assert_accuracy_result",
        lambda *args, **kwargs: observed.append(kwargs["enforce_score_floors"]),
    )
    result = _duplex_eval_result()
    result["Hardware"] = hardware
    run_benchmark.assert_result(
        result,
        {
            "dataset_name": "omni-duplex-eval",
            "duplex_eval_accuracy_config": "config.json",
        },
        1,
    )
    assert observed == [enforce_score_floors]


def test_duplex_eval_nested_baseline_requires_hardware_label(monkeypatch):
    from tests.dfx.perf.scripts import run_benchmark
    from tests.e2e.accuracy.omni_duplex_eval import validation

    monkeypatch.setattr(
        validation,
        "load_accuracy_config",
        lambda *args: {"baseline": {"H100": dict(_CALIBRATED_DUPLEX_EVAL_FLOORS)}},
    )
    with pytest.raises(ValueError, match="requires a runtime hardware label"):
        run_benchmark.assert_result(
            _duplex_eval_result(),
            {
                "dataset_name": "omni-duplex-eval",
                "duplex_eval_accuracy_config": "config.json",
            },
            1,
        )


@pytest.mark.parametrize("field", ["client_ttfp_ms"])
@pytest.mark.parametrize("metric", [{}, {"count": 0, "mean": 0.0}, {"count": 1, "mean": float("nan")}])
def test_duplex_eval_result_rejects_missing_measurements(field, metric):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = _duplex_eval_result()
    result["duplex_session_metrics"][0][field] = metric
    with pytest.raises(AssertionError, match=f"no measured {field}"):
        assert_result(result, {"dataset_name": "omni-duplex-eval"}, 1)


def test_minicpmo_duplex_eval_skips_per_session_client_latency():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, _, count, _ = _qwen3_joint_result("omni_duplex_eval")
    params = json.loads((Path(__file__).parent / "test_minicpmo_4_5_omni_duplex_eval.json").read_text())[0][
        "benchmark_params"
    ][1]
    result["test_name"] = "test_minicpmo_4_5_omni_duplex_eval"
    for session in result["duplex_session_metrics"]:
        session["client_ttfp_ms"] = {"count": 0, "mean": 0.0}
    result["omni_duplex_eval"]["duplex_retry_count"] = 0
    result.update(
        unit_lag_s={"count": count, "p90": 0.1},
        units_expected=count,
        units_completed=count,
        units_missed=0,
        unit_miss_rate=0.0,
    )
    for metric in ("duplex_client_ttfp_ms", "duplex_client_rtf", "duplex_stall_ratio"):
        result[f"num_{metric}_samples"] = count
        for stat in ("mean", "median", "p99"):
            result[f"{stat}_{metric}"] = 0.1
    assert_result(result, params, count)


@pytest.mark.parametrize("prefix", ["omniinteract", "duplex_eval"])
@pytest.mark.parametrize("judge_url", [None, "http://127.0.0.1:8001"])
def test_dataset_judging_uses_launched_judge(monkeypatch, prefix, judge_url, pytestconfig):
    from tests.dfx.perf.scripts import run_benchmark

    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [])
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        return {"completed": 1}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    # The result contract is covered above; exercise actual CLI assembly here.
    monkeypatch.setattr(
        run_benchmark, "assert_result", lambda *args, check_baseline=False, require_baseline=False: None
    )
    server = ServerEndpoint(judge_base_url=judge_url)
    case = {
        "test_name": "test_duplex",
        "params": {f"{prefix}_evaluate": True, "num_prompts": [1], "max_concurrency": [1]},
    }
    if judge_url is None:
        with pytest.raises(ValueError, match="requires top-level judge_server_params"):
            run_benchmark.test_performance_benchmark(server, case, pytestconfig=pytestconfig)
        assert not calls
    else:
        run_benchmark.test_performance_benchmark(server, case, pytestconfig=pytestconfig)
        args = calls[0]["args"]
        assert args[args.index(f"--{prefix.replace('_', '-')}-judge-base-url") + 1] == judge_url


def test_minicpmo_duplex_eval_config_replays_pr_correction_ids_at_c8(monkeypatch, pytestconfig):
    from pathlib import Path

    from tests.dfx.perf.scripts import run_benchmark
    from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    config = json.loads((Path(__file__).parent / "test_minicpmo_4_5_omni_duplex_eval.json").read_text())[0]
    qwen3 = json.loads((Path(__file__).parent / "test_qwen3_omni_duplex_omni_duplex_eval.json").read_text())[0]
    params = next(p for p in config["benchmark_params"] if p["max_concurrency"] == [8])
    qwen3_c8 = _qwen3_c8_params(qwen3)
    qwen3_ids = qwen3_c8["duplex_eval_ids"]
    assert params["duplex_eval_ids"] == qwen3_ids
    assert len(set(params["duplex_eval_ids"])) == params["num_prompts"][0] == 120
    assert params["duplex_eval_split"] == "PR_correction"
    assert params["duplex_eval_mix"] == qwen3_c8["duplex_eval_mix"] == "question"
    assert "duplex_eval_accuracy_config" not in params
    assert config["judge_server_params"]["model"] == params["duplex_eval_judge_model"]
    assert params["duplex_eval_evaluate"]
    assert "duplex_eval_score_floor_hardware" not in params
    assert config["server_params"]["extra_cli_args"][1] == "vllm_omni/deploy/minicpmo_4_5.yaml"
    assert config["server_params"]["update"] == {
        "duplex_session.max_sessions": 8,
        "duplex_session.collect_stats": True,
        "platforms.npu.stages.2.num_replicas": 2,
        "platforms.npu.stages.2.devices": "0,0",
        "platforms.npu.stages.2.gpu_memory_utilization": 0.11,
    }
    assert params["percentile-metrics"] == "ttft,audio_ttfp,audio_rtf,e2el,audio_duration"
    assert params["metric-percentiles"] == "50,95"
    assert params["duplex_metric_aggregation"] == "response"
    assert params["required_duplex_metrics"] == [
        "duplex_client_rtf",
        "duplex_client_ttfp_ms",
        "duplex_busy_rtf",
        "duplex_stall_ratio",
    ]

    calls = []
    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [config])
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")

    def benchmark(**kwargs):
        calls.append(kwargs)
        return {"completed": 120}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    monkeypatch.setattr(
        run_benchmark, "assert_result", lambda *args, check_baseline=False, require_baseline=False: None
    )
    run_benchmark.test_performance_benchmark(
        ServerEndpoint(model="openbmb/MiniCPM-o-4_5", judge_base_url="http://localhost:8001"),
        {"test_name": config["test_name"], "params": params},
        pytestconfig=pytestconfig,
    )
    assert len(calls) == 1
    call = calls[0]
    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(call["args"])
    assert args.duplex_eval_ids == params["duplex_eval_ids"]
    assert args.num_prompts == 120
    assert args.max_concurrency == 8
    assert args.save_detailed
    assert args.duplex_eval_split == "PR_correction"
    assert args.duplex_eval_mix == "question"
    assert args.disable_shuffle
    assert call["num_warmups"] == 2
    assert args.ready_check_timeout_sec == 0
    assert args.trust_remote_code
    assert args.duplex_eval_evaluate
    assert args.duplex_eval_judge_base_url == "http://localhost:8001"
    assert "--duplex-eval-require-score-floors" not in call["args"]
    assert "--duplex-eval-accuracy-config" not in call["args"]
    assert "--duplex-eval-score-floor-hardware" not in call["args"]
    assert "--required-duplex-metrics" not in call["args"]
    assert args.duplex_metric_aggregation == "response"
    assert call["accuracy_baseline"] is None


def test_minicpmo_duplex_eval_c1_shares_server_and_skips_judging(monkeypatch, pytestconfig, tmp_path):
    from tests.dfx.conftest import create_paired_omni_benchmark_pytest_params
    from tests.dfx.perf.scripts import run_benchmark
    from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    config = json.loads((Path(__file__).parent / "test_minicpmo_4_5_omni_duplex_eval.json").read_text())[0]
    params, c8_params = config["benchmark_params"]
    c1, c8 = create_paired_omni_benchmark_pytest_params([config], tmp_path)
    assert c1.id.endswith("-c1_perf")
    assert c8.id.endswith("-omni-duplex-eval")
    assert c1.values[0] == c8.values[0]
    assert (c1.values[1][1], c8.values[1][1]) == (0, 1)
    # Duration-quantile PR_correction cohort from Omni-DuplexEval snapshot
    # de63329f76daa5e0c604363ef6a2c383dfba45f6, in C8 replay order.
    expected_ids = ["3", "25", "42", "55", "72", "78", "81", "82", "96", "97", "100", "104", "119", "121", "128"]
    assert params["duplex_eval_ids"] == expected_ids
    sample_ids = set(expected_ids)
    assert params["duplex_eval_ids"] == [sample for sample in c8_params["duplex_eval_ids"] if sample in sample_ids]
    assert params["duplex_eval_response_root"] != c8_params["duplex_eval_response_root"]
    assert params["required_duplex_metrics"] == c8_params["required_duplex_metrics"]
    assert not params.get("duplex_performance_only", False)

    calls = []
    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [config])
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")

    def benchmark(**kwargs):
        calls.append(kwargs)
        return {"completed": 15}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    monkeypatch.setattr(run_benchmark, "assert_result", lambda *args, **kwargs: None)
    run_benchmark.test_performance_benchmark(
        ServerEndpoint(model=config["server_params"]["model"], judge_base_url="http://localhost:8001"),
        {"test_name": config["test_name"], "params": params},
        pytestconfig=pytestconfig,
    )
    (call,) = calls
    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(call["args"])
    assert args.duplex_eval_ids == params["duplex_eval_ids"]
    assert args.num_prompts == 15
    assert args.max_concurrency == 1
    assert args.duplex_eval_split == "PR_correction"
    assert args.duplex_eval_mix == "question"
    assert args.disable_shuffle
    assert args.save_detailed
    assert call["num_warmups"] == 2
    assert not args.duplex_eval_evaluate
    assert "--duplex-eval-judge-base-url" not in call["args"]
    assert args.duplex_metric_aggregation == "response"
    assert call["accuracy_baseline"] is None


def test_minicpmo_pr_correction_accepts_zero_success_without_floor():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, _, count, accuracy = _qwen3_joint_result("omni_duplex_eval")
    params = json.loads((Path(__file__).parent / "test_minicpmo_4_5_omni_duplex_eval.json").read_text())[0][
        "benchmark_params"
    ][1]
    accuracy["pr"]["mean_all_success"] = 0.0
    result["omni_duplex_eval"]["duplex_retry_count"] = 0
    result.update(
        unit_lag_s={"count": count, "p90": 0.1},
        units_expected=count,
        units_completed=count,
        units_missed=0,
        unit_miss_rate=0.0,
    )
    for metric in ("duplex_client_ttfp_ms", "duplex_client_rtf", "duplex_stall_ratio"):
        result[f"num_{metric}_samples"] = count
        for stat in ("mean", "median", "p99"):
            result[f"{stat}_{metric}"] = 0.1
    assert_result(result, params, count)


@pytest.mark.parametrize("device_env", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"])
@pytest.mark.parametrize(("devices", "judge_index", "expected"), [("4,7", "1", "7"), ("4,7,3", "2", "3")])
def test_judge_uses_allocated_device(monkeypatch, device_env, devices, judge_index, expected):
    from tests.dfx.perf.scripts import run_benchmark as runner
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setenv(device_env, devices)
    monkeypatch.setattr(current_omni_platform, "device_control_env_var", device_env)
    seen = []

    @contextmanager
    def server(model, args, **kwargs):
        assert kwargs["wait_for_device_memory"] is False
        assert kwargs["defer_stderr"] is True
        seen.append(kwargs["env_dict"])

        class Endpoint:
            host = "localhost"
            port = 8001

        yield Endpoint()

    monkeypatch.setattr(runner, "OmniServer", server)
    with runner._start_judge_server({"model": "judge", "device_index": judge_index}):
        pass
    assert seen == [{device_env: expected}]
    assert runner._resolve_judge_visible_devices("0", device_env) == "4"
    assert __import__("os").environ[device_env] == devices
    with pytest.raises(ValueError, match="outside"):
        runner._resolve_judge_visible_devices(str(len(devices.split(","))), device_env)


@pytest.mark.parametrize("evaluate", [True, False])
def test_sglang_server_manages_source_judge(monkeypatch, evaluate):
    from tests.dfx.perf.scripts import run_benchmark as runner

    events = []
    judge_params = {"model": "judge"} if evaluate else None
    case = {"test_name": "comparison", "judge_server_params": judge_params}
    monkeypatch.setattr(runner, "BENCHMARK_CONFIGS", [case])

    @contextmanager
    def inference(config):
        assert config["test_name"] == "comparison"
        events.append("inference started")
        yield ServerEndpoint(model="inference")
        events.append("inference stopped")

    @contextmanager
    def judge(params):
        assert params is judge_params
        events.append("judge started")
        yield ServerEndpoint(model="judge", host="127.0.0.1", port=8001)
        events.append("judge stopped")

    monkeypatch.setattr(runner, "SglangOmniServer", inference)
    monkeypatch.setattr(runner, "_start_judge_server", judge)
    with runner._start_sglang_server({"test_name": "comparison"}) as server:
        assert getattr(server, "judge_base_url", None) == ("http://127.0.0.1:8001" if evaluate else None)

    expected = ["judge started", "judge stopped"] if evaluate else []
    assert events == ["inference started", *expected, "inference stopped"]


def test_performance_server_defers_stderr_replay(monkeypatch):
    from tests.dfx.perf.scripts import run_benchmark as runner

    seen = []

    @contextmanager
    def server(model, args, **kwargs):
        seen.append(kwargs)
        yield ServerEndpoint(model=model)

    monkeypatch.setattr(runner, "OmniServer", server)
    monkeypatch.setattr(runner, "_resolve_offline_model", lambda model, revision=None: model)
    monkeypatch.setattr(runner, "_judge_server_params_for_test", lambda test_name: None)
    monkeypatch.setattr(runner, "_omni_server_env", lambda: {})
    with runner._start_omni_server(("perf-case", "model", None, None, (), False)):
        pass
    assert len(seen) == 1
    assert seen[0]["defer_stderr"] is True


def test_omniinteract_result_rejects_incomplete_artifacts():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="artifacts are incomplete"):
        assert_result(
            {
                "completed": 4,
                "omniinteract": {"total": 4, "success": 4, "failed": 0, "artifacts_complete": False},
            },
            {"dataset_name": "omniinteract"},
            4,
        )


def test_omniinteract_result_accepts_accuracy_at_floor():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    assert_result(
        {
            "completed": 4,
            "omniinteract": {
                "total": 4,
                "success": 4,
                "failed": 0,
                "artifacts_complete": True,
                "accuracy": {
                    "status": "ok",
                    "failed": 0,
                    "evaluated": 4,
                    "summary": {"IA_QTF1": 0.25},
                },
            },
        },
        {"dataset_name": "omniinteract", "omniinteract_evaluate": True, "omniinteract_min_ia_qtf1": 0.2},
        4,
    )


def test_omniinteract_result_rejects_missing_accuracy():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="accuracy is missing"):
        assert_result(
            {
                "completed": 4,
                "omniinteract": {"total": 4, "success": 4, "failed": 0, "artifacts_complete": True},
            },
            {"dataset_name": "omniinteract", "omniinteract_evaluate": True},
            4,
        )


def test_omniinteract_result_rejects_failed_accuracy():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="accuracy did not complete"):
        assert_result(
            {
                "completed": 4,
                "omniinteract": {
                    "total": 4,
                    "success": 4,
                    "failed": 0,
                    "artifacts_complete": True,
                    "accuracy": {"status": "failed", "failed": 1, "summary": {"IA_QTF1": 0.9}},
                },
            },
            {"dataset_name": "omniinteract", "omniinteract_evaluate": True, "omniinteract_min_ia_qtf1": 0.0},
            4,
        )


def test_omniinteract_result_rejects_ia_qtf1_below_floor():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="IA-QTF1"):
        assert_result(
            {
                "completed": 4,
                "omniinteract": {
                    "total": 4,
                    "success": 4,
                    "failed": 0,
                    "artifacts_complete": True,
                    "accuracy": {
                        "status": "ok",
                        "failed": 0,
                        "evaluated": 4,
                        "summary": {"IA_QTF1": 0.1},
                    },
                },
            },
            {"dataset_name": "omniinteract", "omniinteract_evaluate": True, "omniinteract_min_ia_qtf1": 0.2},
            4,
        )


def _omniinteract_accuracy_result(
    *,
    tp: float,
    fp: float,
    fn: float,
    ia_qtf1: float = 0.5,
    evaluated: int = 4,
    skipped: int = 0,
) -> dict[str, object]:
    return {
        "completed": 4,
        "omniinteract": {
            "total": 4,
            "success": 4,
            "failed": 0,
            "artifacts_complete": True,
            "accuracy": {
                "status": "ok",
                "failed": 0,
                "evaluated": evaluated,
                "skipped": skipped,
                "total": 4,
                "summary": {"IA_QTF1": ia_qtf1, "Global_TP": tp, "Global_FP": fp, "Global_FN": fn},
            },
        },
    }


def _omniinteract_aggregate_params(subset: str, *, group: str) -> dict[str, object]:
    return {
        "dataset_name": "omniinteract",
        "omniinteract_evaluate": True,
        "omniinteract_subsets": subset,
        "omniinteract_aggregate_min_ia_qtf1": 0.2,
        "omniinteract_aggregate_subsets": ["1q1a", "1q1a_math", "1qna"],
        "omniinteract_aggregate_group": group,
    }


def test_omniinteract_aggregate_waits_until_all_subsets():
    from tests.dfx.perf.scripts.run_benchmark import _reset_omniinteract_aggregate_counts, assert_result

    _reset_omniinteract_aggregate_counts()
    assert_result(
        _omniinteract_accuracy_result(tp=6.157502, fp=9, fn=8),
        _omniinteract_aggregate_params("1q1a", group="wait"),
        4,
    )
    assert_result(
        _omniinteract_accuracy_result(tp=1.133541, fp=2, fn=2),
        _omniinteract_aggregate_params("1q1a_math", group="wait"),
        4,
    )


def test_omniinteract_aggregate_accepts_pooled_ia_qtf1_at_floor():
    from tests.dfx.perf.scripts.run_benchmark import _reset_omniinteract_aggregate_counts, assert_result

    _reset_omniinteract_aggregate_counts()
    assert_result(
        _omniinteract_accuracy_result(tp=6.157502, fp=9, fn=8),
        _omniinteract_aggregate_params("1q1a", group="pass"),
        4,
    )
    assert_result(
        _omniinteract_accuracy_result(tp=1.133541, fp=2, fn=2),
        _omniinteract_aggregate_params("1q1a_math", group="pass"),
        4,
    )
    assert_result(
        _omniinteract_accuracy_result(tp=0.0, fp=11, fn=18, ia_qtf1=0.0),
        _omniinteract_aggregate_params("1qna", group="pass"),
        4,
    )


def test_omniinteract_aggregate_rejects_pooled_ia_qtf1_below_floor():
    from tests.dfx.perf.scripts.run_benchmark import _reset_omniinteract_aggregate_counts, assert_result

    _reset_omniinteract_aggregate_counts()
    assert_result(
        _omniinteract_accuracy_result(tp=0.0, fp=1, fn=1, ia_qtf1=0.0),
        _omniinteract_aggregate_params("1q1a", group="fail"),
        4,
    )
    assert_result(
        _omniinteract_accuracy_result(tp=0.0, fp=1, fn=1, ia_qtf1=0.0),
        _omniinteract_aggregate_params("1q1a_math", group="fail"),
        4,
    )
    with pytest.raises(AssertionError, match="aggregate All Global IA-QTF1"):
        assert_result(
            _omniinteract_accuracy_result(tp=0.0, fp=1, fn=1, ia_qtf1=0.0),
            _omniinteract_aggregate_params("1qna", group="fail"),
            4,
        )


def test_omniinteract_run_benchmark_writes_result_acc(tmp_path, monkeypatch):
    import io

    from tests.dfx import conftest as dfx

    perf_dir = tmp_path / "perf"
    perf_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    monkeypatch.setenv("BUILDKITE_BRANCH", "acc-branch")
    payload = {
        "date": "20261027-120000",
        "model_id": "openbmb/MiniCPM-o-4_5",
        "completed": 4,
        "failed": 0,
        "num_prompts": 4,
        "max_concurrency": 8,
        "omniinteract": {
            "total": 4,
            "success": 4,
            "failed": 0,
            "artifacts_complete": True,
            "accuracy": {
                "status": "ok",
                "failed": 0,
                "evaluated": 4,
                "summary": {
                    "IA_QTF1": 0.25,
                    "Precision": 0.5,
                    "Recall": 0.2,
                    "Global_TP": 1.0,
                    "Global_FP": 1,
                    "Global_FN": 4,
                },
            },
        },
    }

    class BenchmarkProcess:
        def __class_getitem__(cls, item):
            return cls

        def __init__(self, command, **kwargs):
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            path = Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))

        def wait(self):
            return 0

    monkeypatch.setattr(dfx.subprocess, "Popen", BenchmarkProcess)
    result = dfx.run_benchmark(
        [
            "--model",
            "openbmb/MiniCPM-o-4_5",
            "--dataset-path",
            "lucky-lance/OmniInteract",
            "--omniinteract-evaluate",
            "--omniinteract-subsets",
            "1q1a",
            "--max-concurrency",
            "8",
        ],
        test_name="test_minicpmo_4_5_omniinteract",
        flow=8,
        dataset_name="omniinteract",
        num_prompt=4,
        resource_label="H100",
        accuracy_baseline={"omniinteract_aggregate_min_ia_qtf1": 0.2},
    )
    acc_paths = list(perf_dir.glob("result_acc_*.json"))
    assert len(acc_paths) == 1
    assert "omniinteract_1q1a" in acc_paths[0].name
    saved = json.loads(acc_paths[0].read_text())
    assert saved["dataset"] == "omniinteract"
    assert saved["name"] == "1q1a"
    assert saved["test_name"] == "test_minicpmo_4_5_omniinteract"
    assert saved["Hardware"] == result["Hardware"]
    assert saved["accuracy"]["IA_QTF1"] == 0.25
    assert saved["accuracy"]["status"] == "ok"
    assert saved["max_concurrency"] == 8
    assert saved["baseline"] == {"omniinteract_aggregate_min_ia_qtf1": 0.2}
    assert saved["branch"] == "acc-branch"

    # Accuracy lives only in ``result_acc_*.json``; the perf JSON keeps the rest.
    perf_jsons = [path for path in perf_dir.glob("result_*.json") if not path.name.startswith("result_acc_")]
    assert len(perf_jsons) == 1
    perf_saved = json.loads(perf_jsons[0].read_text())
    assert "accuracy" not in perf_saved["omniinteract"]
    assert perf_saved["omniinteract"]["total"] == 4
    # The in-memory copy stays nested so floor assertions still see it.
    assert result["omniinteract"]["accuracy"]["summary"]["IA_QTF1"] == 0.25


def _stub_run_benchmark_payload(monkeypatch, payload: dict[str, object]) -> None:
    import io

    from tests.dfx import conftest as dfx

    class BenchmarkProcess:
        def __class_getitem__(cls, item):
            return cls

        def __init__(self, command, **_kwargs):
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            path = Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))

        def wait(self):
            return 0

    monkeypatch.setattr(dfx.subprocess, "Popen", BenchmarkProcess)


def test_daily_omni_run_benchmark_writes_result_acc_when_acc_dir_set(tmp_path, monkeypatch):
    from tests.dfx import conftest as dfx

    perf_dir = tmp_path / "perf"
    acc_dir = tmp_path / "acc"
    perf_dir.mkdir()
    acc_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(acc_dir))
    monkeypatch.setenv("BUILDKITE_BRANCH", "acc-branch")
    _stub_run_benchmark_payload(
        monkeypatch,
        {
            "date": "20261027-120000",
            "model_id": "openbmb/MiniCPM-o-4_5",
            "completed": 8,
            "failed": 0,
            "daily_omni_accuracy": 0.8,
            "daily_omni_evaluated_ok": 8,
        },
    )
    result = dfx.run_benchmark(
        ["--model", "openbmb/MiniCPM-o-4_5", "--dataset-path", "liarliar/Daily-Omni", "--max-concurrency", "8"],
        test_name="test_minicpmo_4_5_async_prefix_daily_omni",
        flow=8,
        dataset_name="daily-omni",
        num_prompt=8,
        resource_label="H100",
        accuracy_baseline={"min_daily_omni_accuracy": 0.77},
    )
    acc_paths = list(acc_dir.glob("result_acc_*.json"))
    assert len(acc_paths) == 1
    assert "daily_omni" in acc_paths[0].name
    saved = json.loads(acc_paths[0].read_text())
    assert saved["dataset"] == "daily_omni"
    assert saved["test_name"] == "test_minicpmo_4_5_async_prefix_daily_omni"
    assert saved["accuracy"]["daily_omni_accuracy"] == 0.8
    assert saved["baseline"] == {"min_daily_omni_accuracy": 0.77}
    assert saved["branch"] == "acc-branch"
    assert not list(perf_dir.glob("result_acc_*.json"))
    perf_saved = json.loads(next(perf_dir.glob("result_*.json")).read_text())
    assert "daily_omni_accuracy" not in perf_saved
    assert "daily_omni_evaluated_ok" not in perf_saved
    assert perf_saved["completed"] == 8
    assert result["daily_omni_accuracy"] == 0.8


def test_daily_omni_run_benchmark_skips_result_acc_without_acc_dir(tmp_path, monkeypatch):
    from tests.dfx import conftest as dfx

    perf_dir = tmp_path / "perf"
    perf_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    _stub_run_benchmark_payload(
        monkeypatch,
        {
            "date": "20261027-120000",
            "model_id": "openbmb/MiniCPM-o-4_5",
            "completed": 8,
            "failed": 0,
            "daily_omni_accuracy": 0.8,
        },
    )
    dfx.run_benchmark(
        ["--model", "openbmb/MiniCPM-o-4_5", "--dataset-path", "liarliar/Daily-Omni"],
        test_name="test_minicpmo_4_5_async_prefix_daily_omni",
        flow=8,
        dataset_name="daily-omni",
        num_prompt=8,
        resource_label="H100",
    )
    assert not list(perf_dir.glob("result_acc_*.json"))
    assert json.loads(next(perf_dir.glob("result_*.json")).read_text())["daily_omni_accuracy"] == 0.8


def test_seed_tts_run_benchmark_writes_result_acc_when_eval_and_acc_dir_set(tmp_path, monkeypatch):
    from tests.dfx import conftest as dfx

    perf_dir = tmp_path / "perf"
    acc_dir = tmp_path / "acc"
    perf_dir.mkdir()
    acc_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(acc_dir))
    _stub_run_benchmark_payload(
        monkeypatch,
        {
            "date": "20261027-120000",
            "model_id": "openbmb/MiniCPM-o-4_5",
            "completed": 32,
            "failed": 0,
            "seed_tts_content_error_mean": 0.02,
            "seed_tts_sim_mean": 0.85,
        },
    )
    result = dfx.run_benchmark(
        [
            "--model",
            "openbmb/MiniCPM-o-4_5",
            "--dataset-path",
            "zhaochenyang20/seed-tts-eval",
            "--seed-tts-wer-eval",
            "--max-concurrency",
            "64",
        ],
        test_name="test_minicpmo_4_5_default",
        flow=64,
        dataset_name="seed-tts",
        num_prompt=32,
        resource_label="H100",
        accuracy_baseline={"max_seed_tts_mean_wer": 0.05, "min_seed_tts_mean_sim": 0.8},
    )
    acc_paths = list(acc_dir.glob("result_acc_*.json"))
    assert len(acc_paths) == 1
    assert "seed_tts" in acc_paths[0].name
    saved = json.loads(acc_paths[0].read_text())
    assert saved["dataset"] == "seed_tts"
    assert saved["accuracy"]["seed_tts_content_error_mean"] == 0.02
    assert saved["accuracy"]["seed_tts_sim_mean"] == 0.85
    assert saved["baseline"] == {"max_seed_tts_mean_wer": 0.05, "min_seed_tts_mean_sim": 0.8}
    assert not list(perf_dir.glob("result_acc_*.json"))
    perf_saved = json.loads(next(perf_dir.glob("result_*.json")).read_text())
    assert "seed_tts_content_error_mean" not in perf_saved
    assert "seed_tts_sim_mean" not in perf_saved
    assert perf_saved["completed"] == 32
    assert result["seed_tts_content_error_mean"] == 0.02


def test_seed_tts_run_benchmark_skips_result_acc_without_wer_eval(tmp_path, monkeypatch):
    from tests.dfx import conftest as dfx

    perf_dir = tmp_path / "perf"
    acc_dir = tmp_path / "acc"
    perf_dir.mkdir()
    acc_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(acc_dir))
    _stub_run_benchmark_payload(
        monkeypatch,
        {
            "date": "20261027-120000",
            "model_id": "openbmb/MiniCPM-o-4_5",
            "completed": 32,
            "failed": 0,
        },
    )
    dfx.run_benchmark(
        ["--model", "openbmb/MiniCPM-o-4_5", "--dataset-path", "zhaochenyang20/seed-tts-eval"],
        test_name="test_minicpmo_4_5_async_prefix",
        flow=1,
        dataset_name="seed-tts",
        num_prompt=32,
        resource_label="H100",
    )
    assert list(acc_dir.glob("result_acc_*.json")) == []
    assert not list(perf_dir.glob("result_acc_*.json"))


def test_omniinteract_ephemeral_artifacts_override_output_dir(tmp_path, monkeypatch, pytestconfig):
    from tests.dfx.perf.scripts import run_benchmark

    persistent = tmp_path / "should-not-use"
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        return {"completed": 4}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    monkeypatch.setattr(
        run_benchmark, "assert_result", lambda *args, check_baseline=False, require_baseline=False: None
    )
    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [])
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")
    server = ServerEndpoint(judge_base_url="http://127.0.0.1:8001")
    run_benchmark.test_performance_benchmark(
        server,
        {
            "test_name": "test_minicpmo_4_5_omniinteract",
            "params": {
                "dataset_name": "omniinteract",
                "omniinteract_evaluate": True,
                "omniinteract_persist_artifacts": False,
                "omniinteract_output_dir": str(persistent),
                "num_prompts": [4],
                "max_concurrency": [8],
            },
        },
        pytestconfig=pytestconfig,
    )
    args = calls[0]["args"]
    assert "--omniinteract-persist-artifacts" not in args
    output_dir = Path(args[args.index("--omniinteract-output-dir") + 1])
    assert output_dir != persistent
    assert not output_dir.exists()
    assert not persistent.exists()


def test_omniinteract_persisted_artifacts_keep_configured_output_dir(tmp_path, monkeypatch, pytestconfig):
    from tests.dfx.perf.scripts import run_benchmark

    persistent = tmp_path / "keep"
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        return {"completed": 4}

    monkeypatch.setattr(run_benchmark, "run_benchmark", benchmark)
    monkeypatch.setattr(
        run_benchmark, "assert_result", lambda *args, check_baseline=False, require_baseline=False: None
    )
    monkeypatch.setattr(run_benchmark, "BENCHMARK_CONFIGS", [])
    monkeypatch.setattr(run_benchmark, "get_runtime_resource_label", lambda: "H100")
    server = ServerEndpoint(judge_base_url="http://127.0.0.1:8001")
    run_benchmark.test_performance_benchmark(
        server,
        {
            "test_name": "test_minicpmo_4_5_omniinteract",
            "params": {
                "dataset_name": "omniinteract",
                "omniinteract_evaluate": True,
                "omniinteract_persist_artifacts": True,
                "omniinteract_output_dir": str(persistent),
                "num_prompts": [4],
                "max_concurrency": [8],
            },
        },
        pytestconfig=pytestconfig,
    )
    args = calls[0]["args"]
    assert args[args.index("--omniinteract-output-dir") + 1] == str(persistent)


def test_omniinteract_aggregate_writes_result_acc(tmp_path, monkeypatch):
    from tests.dfx.perf.scripts import run_benchmark as runner

    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path))
    monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    runner._reset_omniinteract_aggregate_counts()
    result = _omniinteract_accuracy_result(tp=6.157502, fp=9, fn=8)
    result["model_id"] = "openbmb/MiniCPM-o-4_5"
    result["test_name"] = "test_minicpmo_4_5_omniinteract"
    result["Hardware"] = "H100"
    result["date"] = "20261027-120000"
    result["num_prompts"] = 4
    result["max_concurrency"] = 8
    runner.assert_result(result, _omniinteract_aggregate_params("1q1a", group="write-acc"), 4)
    assert list(tmp_path.glob("result_acc_*omniinteract_aggregate_*.json")) == []
    runner.assert_result(
        _omniinteract_accuracy_result(tp=1.133541, fp=2, fn=2),
        _omniinteract_aggregate_params("1q1a_math", group="write-acc"),
        4,
    )
    last = _omniinteract_accuracy_result(tp=0.0, fp=11, fn=18, ia_qtf1=0.0)
    for key in ("model_id", "test_name", "Hardware", "date", "num_prompts", "max_concurrency"):
        last[key] = result[key]
    runner.assert_result(last, _omniinteract_aggregate_params("1qna", group="write-acc"), 4)
    written = runner._maybe_write_omniinteract_aggregate_accuracy_result(
        last,
        _omniinteract_aggregate_params("1qna", group="write-acc"),
    )
    assert written is not None
    saved = json.loads(written.read_text())
    assert saved["name"] == "aggregate"
    assert saved["dataset"] == "omniinteract"
    assert saved["num_prompts"] == 12
    assert saved["generation"]["completed"] == 12
    assert saved["generation"]["failed"] == 0
    assert saved["generation"]["subsets"] == ["1q1a", "1q1a_math", "1qna"]
    assert saved["accuracy"]["status"] == "ok"
    assert saved["benchmark_exit_code"] == 0
    assert saved["accuracy"]["IA_QTF1"] == runner._ia_qtf1_from_counts(7.291043, 22, 28)
    assert saved["accuracy"]["Global_TP"] == 7.291043
    assert saved["max_concurrency"] == 8


def test_omniinteract_aggregate_writes_failed_result_acc_when_floor_missed(tmp_path, monkeypatch):
    from tests.dfx.perf.scripts import run_benchmark as runner

    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path))
    monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    runner._reset_omniinteract_aggregate_counts()
    first = _omniinteract_accuracy_result(tp=0.0, fp=1, fn=1, ia_qtf1=0.0)
    first["model_id"] = "openbmb/MiniCPM-o-4_5"
    first["test_name"] = "test_minicpmo_4_5_omniinteract"
    first["Hardware"] = "H100"
    first["date"] = "20261027-120000"
    first["max_concurrency"] = 8
    runner.assert_result(first, _omniinteract_aggregate_params("1q1a", group="write-fail"), 4)
    runner.assert_result(
        _omniinteract_accuracy_result(tp=0.0, fp=1, fn=1, ia_qtf1=0.0),
        _omniinteract_aggregate_params("1q1a_math", group="write-fail"),
        4,
    )
    last = _omniinteract_accuracy_result(tp=0.0, fp=1, fn=1, ia_qtf1=0.0)
    for key in ("model_id", "test_name", "Hardware", "date", "max_concurrency"):
        last[key] = first[key]
    with pytest.raises(AssertionError, match="aggregate All Global IA-QTF1"):
        runner.assert_result(last, _omniinteract_aggregate_params("1qna", group="write-fail"), 4)
    written = runner._maybe_write_omniinteract_aggregate_accuracy_result(
        last,
        _omniinteract_aggregate_params("1qna", group="write-fail"),
    )
    assert written is not None
    saved = json.loads(written.read_text())
    assert saved["name"] == "aggregate"
    assert saved["num_prompts"] == 12
    assert saved["generation"]["completed"] == 12
    assert saved["generation"]["failed"] == 0
    assert saved["accuracy"]["status"] == "failed"
    assert saved["benchmark_exit_code"] == 1


def test_omniinteract_aggregate_rejects_entirely_skipped_subset():
    from tests.dfx.perf.scripts.run_benchmark import _reset_omniinteract_aggregate_counts, assert_result

    _reset_omniinteract_aggregate_counts()
    assert_result(
        _omniinteract_accuracy_result(tp=4.0, fp=0.0, fn=0.0, ia_qtf1=1.0),
        _omniinteract_aggregate_params("1q1a", group="skipped-subset"),
        4,
    )
    with pytest.raises(AssertionError, match="evaluated 0 cases"):
        assert_result(
            _omniinteract_accuracy_result(tp=0.0, fp=0.0, fn=0.0, ia_qtf1=1.0, evaluated=0, skipped=4),
            _omniinteract_aggregate_params("1q1a_math", group="skipped-subset"),
            4,
        )


def test_omni_tpot_baseline_accepts_measured_finite_sample():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    assert_result(
        {
            "completed": 1,
            "Hardware": "H100",
            "num_tpot_samples": 1,
            "mean_tpot_ms": 10.0,
        },
        {"baseline": {"H100": {"mean_tpot_ms": 20.0}}},
        1,
    )


@pytest.mark.parametrize(
    ("num_tpot_samples", "mean_tpot_ms", "match"),
    [
        (None, 10.0, "no measurable TPOT samples"),
        (0, float("nan"), "no measurable TPOT samples"),
        (1, float("nan"), "mean_tpot_ms is not finite"),
    ],
)
def test_omni_tpot_baseline_rejects_missing_or_nonfinite_sample(num_tpot_samples, mean_tpot_ms, match):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = {
        "completed": 1,
        "Hardware": "H100",
        "mean_tpot_ms": mean_tpot_ms,
    }
    if num_tpot_samples is not None:
        result["num_tpot_samples"] = num_tpot_samples

    with pytest.raises(AssertionError, match=match):
        assert_result(
            result,
            {"baseline": {"H100": {"mean_tpot_ms": 20.0}}},
            1,
        )


# Mirrors the Thinker/Talker lengths in test_qwen3_omni_no_async_chunk.json.
_FIXED_SAMPLING = {
    "sampling_params_list": [{"min_tokens": 900, "max_tokens": 900}, {"min_tokens": 1536, "max_tokens": 1536}]
}
_FIXED_OK = {"0": {"num_tokens_out": 900}, "1": {"num_tokens_out": 1536}}


@pytest.mark.parametrize("extra_body_key", ["extra_body", "extra-body"])
def test_fixed_stage_workload_accepts_exact_lengths(extra_body_key, capsys):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    assert_result(
        {"completed": 2, "failed": 0, "request_stage_metrics": [_FIXED_OK, _FIXED_OK]},
        {extra_body_key: _FIXED_SAMPLING},
        2,
    )
    assert "Fixed stage workload OK: 2 requests, num_tokens_out stage 0=900, stage 1=1536" in capsys.readouterr().out


@pytest.mark.parametrize(
    "snapshots",
    [
        None,
        [],
        [_FIXED_OK],
        [_FIXED_OK, None],
        [_FIXED_OK, {}],
        [_FIXED_OK, {"0": {"num_tokens_out": 900}, "1": {}}],
        [_FIXED_OK, {"0": {"num_tokens_out": 900}, "1": {"num_tokens_out": 486}}],
        [_FIXED_OK, {"0": {"num_tokens_out": 900}, "1": {"num_tokens_out": 1537}}],
        [_FIXED_OK, {"1": {"num_tokens_out": 1536}}],
        [_FIXED_OK, {"0": {"num_tokens_out": 512}, "1": {"num_tokens_out": 1536}}],
    ],
)
def test_fixed_stage_workload_rejects_missing_or_wrong_lengths(snapshots):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="Fixed stage workload"):
        assert_result({"completed": 2, "request_stage_metrics": snapshots}, {"extra_body": _FIXED_SAMPLING}, 2)


def test_fixed_stage_workload_rejects_request_failures():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(AssertionError, match="Request failures"):
        assert_result({"completed": 1, "failed": 1}, {}, 2)


@pytest.mark.parametrize("extra_body", [{}, {"sampling_params_list": [{"max_tokens": 900}]}])
def test_variable_stage_workload_does_not_require_stage_metrics(extra_body):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    assert_result({"completed": 2}, {"extra_body": extra_body}, 2)


def _realtime_video_perf_record():
    return {
        "completed": 3,
        "mean_e2el_ms": 1000.0,
        "request_throughput": 1.0,
        "mean_video_ttfc_ms": 100.0,
        "min_video_fps": 20.0,
        "mean_video_steady_interval_ms": 500.0,
        "p95_video_steady_interval_ms": 600.0,
        "mean_video_rtf": 0.5,
        "realtime_video": {
            "passed": True,
            "finalization_errors": [],
            "sessions": [{"success": True, "error": ""} for _ in range(3)],
            "warmups": [{"success": True, "error": ""}],
        },
    }


def test_realtime_video_json_uses_standard_candidate_runner_with_hardware_baselines(monkeypatch, pytestconfig):
    from pathlib import Path

    from tests.dfx.conftest import load_benchmark_configs
    from tests.dfx.perf.scripts import run_benchmark as runner
    from vllm_omni.benchmarks.realtime_video.serving import build_serve_args

    expected = [
        ("cuda", "H100", 2, "bf16_sp2"),
        ("npu", "A2", 4, "a2_sp4"),
        ("rocm", "MI325", 2, "bf16_sp2"),
        ("cuda", "H100", 4, "sm90_sp4"),
        ("npu", "A2", 8, "a2_sp8"),
        ("cuda", "H100", 2, "sm90_sp2"),
    ]
    configs = load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json")))
    assert len(configs) == len(expected)
    monkeypatch.setattr(runner, "BENCHMARK_CONFIGS", configs)
    calls = []

    def benchmark(**kwargs):
        calls.append(kwargs)
        args = build_serve_args([*kwargs["args"], "--num-warmups", str(kwargs["num_warmups"])])
        assert (args.num_prompts, args.max_concurrency, args.num_warmups) == (3, 1, 1)
        assert args.realtime_video_num_chunks == 40 and args.realtime_video_warmup_num_chunks == 8
        assert args.realtime_video_warmup_chunks == 6 and args.ready_check_timeout_sec == 0
        assert (args.realtime_video_width, args.realtime_video_height, args.realtime_video_seed) == (832, 480, 42)
        assert args.realtime_video_image == (
            "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/"
            "2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        )
        assert f"workload_image={args.realtime_video_image}" in args.metadata
        assert "model_revision=59cccf49f2d2dd27418ae7a04b82b10868d455c2" in args.metadata
        assert kwargs["baseline_config"] == configs[len(calls) - 1]["benchmark_params"][0].get("baseline")
        assert args.backend == args.dataset_name == "realtime-video"
        assert not any("result" in arg and "record" in arg for arg in kwargs["args"])
        return _realtime_video_perf_record()

    monkeypatch.setattr(runner, "run_benchmark", benchmark)
    for config, (platform, resource, cards, profile) in zip(configs, expected, strict=True):
        assert config["mark"][0]["hardware_marks"] == {"res": {platform: resource}, "num_cards": cards}
        assert (
            config["server_params"]["serve_args"]["deploy-config"] == "vllm_omni/deploy/lingbot_world_v2_stepwise.yaml"
        )
        deploy = config["server_params"]["serve_args"]["deploy-config"]
        usp, eager = cards, platform == "npu"
        params = config["benchmark_params"][0]
        assert f"deploy_config={deploy}" in params["metadata"]
        assert f"sequence_parallel_size={usp}" in params["metadata"]
        clean_kv = config["test_name"].endswith("_clean_kv")
        if clean_kv:
            assert config["test_name"] == f"test_lingbot_world_realtime_cuda_usp{cards}_fast_clean_kv"
            assert params["name"] == f"boardwalk42_832x480_chunks40_usp{cards}_fast_clean_kv"
            assert f"recipe={params['name']}" in params["metadata"]
        assert set(params.get("baseline", {})) == (set() if platform == "rocm" else {resource})
        monkeypatch.setattr(runner, "get_runtime_resource_label", lambda resource=resource: resource)
        runner.test_performance_benchmark(
            SimpleNamespace(host="localhost", port=8000, model="fixture-model"),
            {"test_name": config["test_name"], "params": params},
            pytestconfig=pytestconfig,
        )
        overrides = config["server_params"].get("stage_overrides")
        assert overrides == {"0": {"lingbot_profile": profile}}
        if platform == "rocm":
            assert calls[-1]["record_fields"] == {}
            continue
        assert calls[-1]["record_fields"] == {
            "dataset_name": "test_lingbot_world_realtime.json",
            "physical_model_cards": cards,
            "platform": platform,
            "num_inference_steps": 4,
            "deploy_config": deploy,
            "stage_overrides": overrides,
            "stage_count": 1,
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "sequence_parallel_size": usp,
            "ulysses_degree": usp,
            "ring_degree": 1,
            "usp": usp,
            "enforce_eager": eager,
            "lingbot_vae_spatial_sharding": True,
            **({"lingbot_sp_fast_path": True, "lingbot_reuse_last_step_kv": False} if clean_kv else {}),
        }
    assert len(calls) == len(expected)


def test_lingbot_clean_kv_cases_match_outside_topology():
    from tests.dfx.conftest import load_benchmark_configs

    configs = load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json")))
    clean_kv = {case["test_name"]: case for case in configs if case["test_name"].endswith("_clean_kv")}
    assert set(clean_kv) == {f"test_lingbot_world_realtime_cuda_usp{cards}_fast_clean_kv" for cards in (2, 4)}
    baselines = []
    for case in clean_kv.values():
        cards = case["mark"][0]["hardware_marks"].pop("num_cards")
        overrides = case["server_params"].pop("stage_overrides", None)
        assert overrides == {"0": {"lingbot_profile": f"sm90_sp{cards}"}}
        (params,) = case["benchmark_params"]
        baselines.append(params.pop("baseline"))
        params["metadata"].remove(f"recipe={params.pop('name')}")
        params["metadata"].remove(f"sequence_parallel_size={cards}")
        del case["description"], case["test_name"]
    assert baselines[0]["H100"] != baselines[1]["H100"]
    first, second = clean_kv.values()
    assert first == second


@pytest.mark.parametrize(
    "test_name",
    [
        "test_lingbot_world_realtime_cuda",
        "test_lingbot_world_realtime_npu",
        "test_lingbot_world_realtime_cuda_usp4_fast_clean_kv",
        "test_lingbot_world_realtime_cuda_usp2_fast_clean_kv",
        "test_lingbot_world_realtime_npu_a2_usp8",
    ],
)
def test_lingbot_cases_launch_the_recorded_topology(monkeypatch, test_name):
    """Compare the resolved launch topology and declared model fields with the result record."""
    from pathlib import Path

    from tests.dfx.conftest import build_result_record_fields, load_benchmark_configs
    from vllm_omni.config.resolver import resolve_omni_config
    from vllm_omni.entrypoints.utils import parse_stage_overrides
    from vllm_omni.platforms import current_omni_platform

    case = next(
        row
        for row in load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json")))
        if row["test_name"] == test_name
    )
    server_params = case["server_params"]
    (params,) = case["benchmark_params"]
    record = build_result_record_fields(case, params)
    monkeypatch.setattr(current_omni_platform, "device_name", record["platform"])
    stage_overrides = server_params.get("stage_overrides")
    resolution = resolve_omni_config(
        server_params["model"],
        trust_remote_code=None,
        deploy_config_path=str(Path(__file__).resolve().parents[4] / server_params["serve_args"]["deploy-config"]),
        cli_overrides={},
        stage_overrides=parse_stage_overrides(json.dumps(stage_overrides)) if stage_overrides else None,
        strategy_config_path=None,
    )
    assert len(resolution.stage_configs) == record["stage_count"]
    (stage,) = resolution.stage_configs
    cards = record["physical_model_cards"]
    assert stage.runtime_config.devices == ",".join(map(str, range(cards)))
    parallel = stage.parallel_config
    assert parallel.sequence_parallel_size == record["sequence_parallel_size"] == cards
    assert parallel.ulysses_degree == record["ulysses_degree"] == record["usp"] == cards
    assert parallel.tensor_parallel_size == record["tensor_parallel_size"] == 1
    assert parallel.ring_degree == record["ring_degree"] == 1
    assert stage.model_config.enforce_eager is record["enforce_eager"]
    model_config = stage.diffusion_config.model_config
    # Each case lists the model_config fields it records, with the pipeline default to
    # use when the resolved stage omits the key.
    recorded_fields = params["result_record"]["model_config_fields"]
    assert recorded_fields, f"{test_name} records no model_config fields"
    for field, default in recorded_fields.items():
        assert field in record, f"{test_name}: {field} is missing from the result record"
        assert model_config.get(field, default) == record[field], f"{test_name}: {field} does not match the record"
    assert (model_config["ar_diffusion_height"], model_config["ar_diffusion_width"]) == (
        params["realtime_video_height"],
        params["realtime_video_width"],
    )


def test_result_record_applies_platform_before_stage_overrides(tmp_path):
    from tests.dfx.conftest import build_result_record_fields

    deploy = tmp_path / "platform.yaml"
    deploy.write_text(
        """dtype: bfloat16
stages:
  - stage_id: 0
    enforce_eager: false
    parallel_config: {sequence_parallel_size: 2}
    model_config: {fast_path: true}
platforms:
  npu:
    stages:
      - stage_id: 0
        enforce_eager: true
        parallel_config: {sequence_parallel_size: 4}
        model_config: {fast_path: false}
"""
    )
    server: dict[str, Any] = {"serve_args": {"deploy-config": str(deploy)}}
    case = {"mark": [{"hardware_marks": {"res": {"npu": "A2"}, "num_cards": 4}}], "server_params": server}
    params = {"result_record": {"model_config_fields": {"fast_path": True}}}
    fields = build_result_record_fields(case, params)
    assert fields["usp"] == 4 and fields["enforce_eager"] is True and fields["fast_path"] is False
    server["stage_overrides"] = {"0": {"parallel_config": {"sequence_parallel_size": 8}}}
    assert build_result_record_fields(case, params)["usp"] == 8


def test_result_record_applies_stage_overrides_to_the_base_topology(tmp_path):
    from tests.dfx.conftest import build_result_record_fields

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(
        "dtype: bfloat16\n"
        "stages:\n"
        "  - stage_id: 0\n"
        "    devices: '0'\n"
        "    default_sampling_params: {num_inference_steps: 4}\n"
        "    model_config: {flag: true, nested: {keep: 1, change: 2}}\n",
        encoding="utf-8",
    )
    overrides = {
        "0": {
            "devices": "0,1,2,3",
            "enforce_eager": False,
            "parallel_config": {"sequence_parallel_size": 4, "ulysses_degree": 4},
            "model_config": {"flag": False, "nested": {"change": 3}},
        }
    }
    case: dict[str, Any] = {
        "mark": [{"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 4}}],
        "server_params": {"serve_args": {"deploy-config": str(deploy)}, "stage_overrides": overrides},
    }
    fields = build_result_record_fields(case, {"result_record": {"model_config_fields": {"flag": True, "nested": {}}}})
    assert fields == {
        "physical_model_cards": 4,
        "platform": "cuda",
        "deploy_config": str(deploy),
        "stage_overrides": overrides,
        "stage_count": 1,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "sequence_parallel_size": 4,
        "ulysses_degree": 4,
        "ring_degree": 1,
        "usp": 4,
        "enforce_eager": False,
        "num_inference_steps": 4,
        "flag": False,
        "nested": {"keep": 1, "change": 3},
    }
    case["server_params"]["stage_overrides"] = {"1": {"devices": "1"}}
    with pytest.raises(ValueError, match="unknown stage"):
        build_result_record_fields(case, {"result_record": {}})


@pytest.mark.parametrize("cards", [2, 4])
@pytest.mark.parametrize("outcome", ["valid", "regression", "missing_baseline", "missing_hardware", "wrong_hardware"])
def test_lingbot_clean_kv_requires_matching_h100_baseline(monkeypatch, cards, outcome):
    """``--require-baseline`` compares the configured H100 limits and fails without a match.

    The nightly jobs run these cases with ``--assert-baseline``, where the same
    tolerance applies (covered by ``test_other_lingbot_cases_keep_the_default_10_percent_tolerance``)
    but a missing or unmatched hardware baseline only warns. This covers the stricter
    opt-in mode used for local qualification runs.
    """
    from tests.dfx.conftest import (
        PerformanceBaselineRegressionError,
        load_benchmark_configs,
        resolve_baseline_for_sweep,
    )
    from tests.dfx.perf.scripts import run_benchmark as runner

    configs = load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json")))
    monkeypatch.setattr(runner, "BENCHMARK_CONFIGS", configs)
    by_name = {case["test_name"]: case for case in configs}
    test_name = f"test_lingbot_world_realtime_cuda_usp{cards}_fast_clean_kv"
    (configured_params,) = by_name[test_name]["benchmark_params"]
    params = dict(configured_params)
    baseline = params["baseline"]
    (bf16_params,) = by_name["test_lingbot_world_realtime_cuda"]["benchmark_params"]
    assert set(baseline) == {"H100"}
    assert len(baseline["H100"]) == 7
    assert baseline["H100"].keys() == bf16_params["baseline"]["H100"].keys()
    assert baseline["H100"] != bf16_params["baseline"]["H100"]

    hardware = {"missing_hardware": None, "wrong_hardware": "H200"}.get(outcome, "H100")
    if outcome == "missing_baseline":
        del params["baseline"]

    def benchmark(**kwargs):
        assert kwargs["test_name"] == test_name
        assert kwargs["baseline_config"] == params.get("baseline")
        result = {**_realtime_video_perf_record(), **baseline["H100"], "Hardware": hardware}
        result["baseline"] = resolve_baseline_for_sweep(kwargs["baseline_config"], sweep_index=kwargs["sweep_index"])
        if outcome == "regression":
            result["mean_video_rtf"] *= 2
        return result

    monkeypatch.setattr(runner, "run_benchmark", benchmark)
    monkeypatch.setattr(runner, "get_runtime_resource_label", lambda: hardware or "H100")
    expected = {
        "valid": nullcontext(),
        "regression": pytest.raises(PerformanceBaselineRegressionError, match="mean_video_rtf"),
        "missing_baseline": pytest.raises(AssertionError, match="No matching baseline for hardware 'H100'"),
        "missing_hardware": pytest.raises(AssertionError, match="No matching baseline for hardware None"),
        "wrong_hardware": pytest.raises(AssertionError, match="No matching baseline for hardware 'H200'"),
    }
    with expected[outcome]:
        runner.test_performance_benchmark(
            SimpleNamespace(host="localhost", port=8000, model="fixture-model"),
            {"test_name": test_name, "params": params},
            pytestconfig=PytestOptions(assert_baseline=False, require_baseline=True),
        )


_LINGBOT_USP8 = "test_lingbot_world_realtime_npu_a2_usp8"
_LINGBOT_DEVICES = {
    _LINGBOT_USP8: ("Ascend910B3", "910B", "A2"),
    "test_lingbot_world_realtime_npu": ("Ascend910B4", "910B4", "A2"),
    "test_lingbot_world_realtime_cuda": ("NVIDIA H100 80GB HBM3", "H100", "H100"),
    "test_lingbot_world_realtime_cuda_usp4_fast_clean_kv": ("NVIDIA H100 80GB HBM3", "H100", "H100"),
}


def _lingbot_limits(test_name: str) -> dict[str, float]:
    from tests.dfx.conftest import load_benchmark_configs

    configs = load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json")))
    (params,) = next(row for row in configs if row["test_name"] == test_name)["benchmark_params"]
    (bucket,) = params["baseline"].values()
    return dict(bucket)


def _run_lingbot_perf_case(monkeypatch, test_name, measured, options=PytestOptions(), record=None):
    """Run the real runner and gate for a recorded case, labelling hardware from its device name."""
    from tests.dfx.conftest import hardware_json_value, load_benchmark_configs, resolve_baseline_for_sweep
    from tests.dfx.perf.scripts import run_benchmark as runner

    device_name, label, bucket = _LINGBOT_DEVICES[test_name]
    configs = load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json")))
    monkeypatch.setattr(runner, "BENCHMARK_CONFIGS", configs)
    (params,) = next(row for row in configs if row["test_name"] == test_name)["benchmark_params"]
    assert set(params["baseline"]) == {bucket}

    def benchmark(**kwargs):
        assert kwargs["resource_label"] == label
        assert kwargs["baseline_config"] == params["baseline"]
        assert not any("tolerance" in str(arg) for arg in kwargs["args"])
        result = {**_realtime_video_perf_record(), **measured, **(record or {})}
        result["Hardware"] = hardware_json_value(kwargs["resource_label"])
        result["baseline"] = resolve_baseline_for_sweep(kwargs["baseline_config"], sweep_index=kwargs["sweep_index"])
        return result

    monkeypatch.setattr(runner, "run_benchmark", benchmark)
    monkeypatch.setattr("tests.helpers.hardware._read_runtime_device_name", lambda *, device_id=0: device_name)
    monkeypatch.setattr("tests.helpers.hardware._RUNTIME_RESOURCE_LABEL", None)
    runner.test_performance_benchmark(
        SimpleNamespace(host="localhost", port=8000, model="fixture-model"),
        {"test_name": test_name, "params": params},
        pytestconfig=options,
    )


def test_lingbot_npu_usp8_accepts_the_recorded_a2_limits_on_910b3(monkeypatch, capsys):
    limits = _lingbot_limits(_LINGBOT_USP8)
    assert len(limits) == 7
    _run_lingbot_perf_case(monkeypatch, _LINGBOT_USP8, limits)
    output = capsys.readouterr().out
    assert "[baseline-check] START hardware=910B baseline_hardware=A2 tolerance=0% metrics=7" in output
    assert "[baseline-check] PASS hardware=910B: all 7 metrics passed" in output


@pytest.mark.parametrize(
    "metric",
    [
        "request_throughput",
        "mean_e2el_ms",
        "mean_video_ttfc_ms",
        "min_video_fps",
        "mean_video_rtf",
        "mean_video_steady_interval_ms",
        "p95_video_steady_interval_ms",
    ],
)
def test_lingbot_npu_usp8_rejects_a_value_just_beyond_its_limit(monkeypatch, metric):
    from tests.dfx.conftest import PerformanceBaselineRegressionError, metric_lower_is_better

    limits = _lingbot_limits(_LINGBOT_USP8)
    step = 0.0001
    worse = limits[metric] + step if metric_lower_is_better(metric) else limits[metric] - step
    with pytest.raises(PerformanceBaselineRegressionError) as caught:
        _run_lingbot_perf_case(monkeypatch, _LINGBOT_USP8, {**limits, metric: worse})
    assert caught.value.failed_metrics == {metric} and caught.value.is_threshold_regression


def test_lingbot_npu_usp8_rejects_ttfc_inside_the_former_second_margin(monkeypatch):
    from tests.dfx.conftest import PerformanceBaselineRegressionError

    limits = _lingbot_limits(_LINGBOT_USP8)
    assert limits["mean_video_ttfc_ms"] < 6200.0 < limits["mean_video_ttfc_ms"] * 1.10
    with pytest.raises(PerformanceBaselineRegressionError, match="mean_video_ttfc_ms: measured 6200.0") as caught:
        _run_lingbot_perf_case(monkeypatch, _LINGBOT_USP8, {**limits, "mean_video_ttfc_ms": 6200.0})
    assert caught.value.failed_metrics == {"mean_video_ttfc_ms"}


@pytest.mark.parametrize(
    ("record", "error"),
    [
        ({"mean_video_ttfc_ms": 6200.0}, None),
        ({"completed": 2}, "Request failures exist"),
        ({"realtime_video": {"passed": False}}, "Realtime video measurement is incomplete"),
        ({"mean_video_ttfc_ms": None}, "no valid mean_video_ttfc_ms measurement"),
    ],
)
def test_lingbot_npu_usp8_measurement_only_run_still_fails_on_execution_errors(monkeypatch, record, error):
    """Without --assert-baseline the limits are not compared; every other check stays blocking."""
    limits = _lingbot_limits(_LINGBOT_USP8)
    with nullcontext() if error is None else pytest.raises(AssertionError, match=error):
        _run_lingbot_perf_case(
            monkeypatch,
            _LINGBOT_USP8,
            limits,
            options=PytestOptions(assert_baseline=False),
            record=record,
        )


@pytest.mark.parametrize("test_name", [name for name in _LINGBOT_DEVICES if name != _LINGBOT_USP8])
@pytest.mark.parametrize("metric", ["mean_video_ttfc_ms", "min_video_fps"])
def test_other_lingbot_cases_keep_the_default_10_percent_tolerance(monkeypatch, capsys, test_name, metric):
    from tests.dfx.conftest import PerformanceBaselineRegressionError, metric_lower_is_better

    baseline = _lingbot_limits(test_name)
    boundary = {name: value * (1.10 if metric_lower_is_better(name) else 0.90) for name, value in baseline.items()}
    _run_lingbot_perf_case(monkeypatch, test_name, boundary)
    assert "tolerance=10% metrics=7" in capsys.readouterr().out
    beyond = baseline[metric] * (1.1001 if metric_lower_is_better(metric) else 0.8999)
    with pytest.raises(PerformanceBaselineRegressionError) as caught:
        _run_lingbot_perf_case(monkeypatch, test_name, {**boundary, metric: beyond})
    assert caught.value.failed_metrics == {metric}


@pytest.mark.parametrize("tolerance", [-0.1, 1, True, "0", None, float("nan")])
def test_invalid_baseline_tolerance_is_rejected(tolerance):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    with pytest.raises(ValueError, match="baseline_tolerance"):
        assert_result({"completed": 1}, {"baseline_tolerance": tolerance}, 1)


def test_result_record_is_opt_in_and_derives_typed_fields(tmp_path):
    from tests.dfx.conftest import build_result_record_fields

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(
        "dtype: bfloat16\n"
        "stages:\n"
        "  - stage_id: 0\n"
        "    parallel_config: {sequence_parallel_size: 8, ulysses_degree: 8}\n"
        "    default_sampling_params: {num_inference_steps: 4}\n"
        "    model_config: {explicit_flag: false}\n",
        encoding="utf-8",
    )
    case = {
        "mark": [{"hardware_marks": {"res": {"npu": "A2"}, "num_cards": 8}}, "full_model"],
        "server_params": {"serve_args": {"deploy-config": str(deploy)}},
    }
    assert build_result_record_fields(case, {"dataset_name": "random"}) == {}
    fields = build_result_record_fields(
        case,
        {
            "dataset_name": "realtime-video",
            "result_record": {
                "dataset_name": "suite.json",
                "model_config_fields": {"explicit_flag": True, "omitted_flag": True},
            },
        },
    )
    assert fields == {
        "dataset_name": "suite.json",
        "physical_model_cards": 8,
        "platform": "npu",
        "num_inference_steps": 4,
        "deploy_config": str(deploy),
        "stage_count": 1,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "sequence_parallel_size": 8,
        "ulysses_degree": 8,
        "ring_degree": 1,
        "usp": 8,
        "enforce_eager": None,
        "explicit_flag": False,
        "omitted_flag": True,
    }
    with pytest.raises(ValueError, match="unknown keys"):
        build_result_record_fields(case, {"result_record": {"dataset": "x"}})
    with pytest.raises(ValueError, match="non-empty string"):
        build_result_record_fields(case, {"result_record": {"dataset_name": ""}})


@pytest.mark.parametrize(
    ("override", "rejected"),
    [
        ({"serve_args": {"enforce-eager": True}}, "serve_args.enforce-eager"),
        ({"serve_args": {"enforce_eager": True}}, "serve_args.enforce_eager"),
        ({"extra_cli_args": ["--enforce-eager"]}, "extra_cli_args"),
        ({"update": {"stages": {"0": {"enforce_eager": True}}}}, "update"),
        ({"delete": {"stages": {"0": ["enforce_eager"]}}}, "delete"),
        ({"stage_config_name": "other.yaml"}, "stage_config_name"),
    ],
)
def test_result_record_rejects_launch_overrides_it_cannot_reflect(tmp_path, override, rejected):
    from tests.dfx.conftest import build_result_record_fields

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("dtype: bfloat16\nstages:\n  - stage_id: 0\n    enforce_eager: false\n", encoding="utf-8")
    supported = {"deploy-config": str(deploy), "revision": "abc", "init-timeout": 1800, "stage-init-timeout": 1200}
    server = {"serve_args": dict(supported)}
    case = {"server_params": server}
    assert build_result_record_fields(case, {"result_record": {}})["enforce_eager"] is False
    server.update({**override, "serve_args": {**supported, **override.get("serve_args", {})}})
    assert build_result_record_fields(case, {}) == {}
    with pytest.raises(ValueError, match="does not support launch overrides") as caught:
        build_result_record_fields(case, {"result_record": {}})
    assert f"['{rejected}']" in str(caught.value)
    del server["serve_args"]["deploy-config"]
    assert build_result_record_fields(case, {"result_record": {"dataset_name": "suite.json"}}) == {
        "dataset_name": "suite.json"
    }


def test_result_record_keeps_the_deploy_config_alias_unless_both_spellings_are_set(tmp_path):
    from tests.dfx.conftest import build_result_record_fields

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("stages:\n  - stage_id: 0\n", encoding="utf-8")
    case = {"server_params": {"serve_args": {"deploy_config": str(deploy)}}}
    assert build_result_record_fields(case, {"result_record": {}})["deploy_config"] == str(deploy)
    case["server_params"]["serve_args"]["deploy-config"] = str(deploy)
    with pytest.raises(ValueError, match="single deploy-config"):
        build_result_record_fields(case, {"result_record": {}})


def test_result_record_multi_stage_records_count_without_per_stage_parallelism(tmp_path):
    from tests.dfx.conftest import build_result_record_fields

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("stages:\n  - {stage_id: 0, dtype: float16}\n  - {stage_id: 1, dtype: float16}\n")
    case = {
        "mark": [{"hardware_marks": {"res": {"cuda": "H100"}, "num_cards": 2}}],
        "server_params": {"serve_args": {"deploy_config": str(deploy)}},
    }
    fields = build_result_record_fields(case, {"result_record": {}})
    assert fields == {
        "physical_model_cards": 2,
        "platform": "cuda",
        "deploy_config": str(deploy),
        "stage_count": 2,
        "dtype": "float16",
    }
    with pytest.raises(ValueError, match="single-stage"):
        build_result_record_fields(case, {"result_record": {"model_config_fields": {"flag": True}}})


def test_lingbot_record_default_matches_pipeline_default():
    import re
    from pathlib import Path

    from tests.dfx.conftest import load_benchmark_configs

    source = (Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/lingbot_world/pipeline.py").read_text(
        encoding="utf-8"
    )
    match = re.search(r'model_config\.get\("lingbot_vae_spatial_sharding", (True|False)\)', source)
    assert match, "pipeline default for lingbot_vae_spatial_sharding not found"
    for row in load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json"))):
        if row["test_name"] == "test_lingbot_world_realtime_mi325":
            assert "result_record" not in row["benchmark_params"][0]
            continue
        declared = row["benchmark_params"][0]["result_record"]["model_config_fields"]
        expected = {"lingbot_vae_spatial_sharding": match.group(1) == "True"}
        if row["test_name"].endswith("_fast_clean_kv"):
            expected.update(lingbot_sp_fast_path=False, lingbot_reuse_last_step_kv=False)
        assert declared == expected


def test_run_benchmark_persists_record_dataset_label_and_keeps_backend(tmp_path, monkeypatch):
    import io

    from tests.dfx import conftest as dfx_conftest

    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path))

    class _FakePopen:
        def __init__(self, command, **kwargs):
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            out = Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
            out.write_text(json.dumps({"completed": 3, "dataset_name": "realtime-video"}), encoding="utf-8")

        def wait(self):
            return 0

    monkeypatch.setattr(dfx_conftest.subprocess, "Popen", _FakePopen)
    record_fields = {"dataset_name": "test_lingbot_world_realtime.json", "physical_model_cards": 4, "usp": 4}
    result = dfx_conftest.run_benchmark(
        args=["--dataset-name", "realtime-video"],
        test_name="test_lingbot_world_realtime_cuda_usp4_fast_clean_kv",
        flow=1,
        dataset_name="realtime-video",
        num_prompt=3,
        resource_label="H100",
        record_fields=record_fields,
    )
    (result_path,) = tmp_path.rglob("*.json")
    persisted = json.loads(result_path.read_text(encoding="utf-8"))
    for record in (result, persisted):
        assert record["dataset_name"] == "test_lingbot_world_realtime.json"
        assert record["dataset_backend"] == "realtime-video"
        assert record["physical_model_cards"] == 4 and record["usp"] == 4
    assert "_realtime-video_" in result_path.name


def test_apply_result_record_fields_rejects_overwriting_measured_fields():
    from tests.dfx.conftest import apply_result_record_fields

    measured = {"dataset_name": "realtime-video", "completed": 3, "usp": 4, "sequence_parallel_size": "4"}
    merged = apply_result_record_fields(
        dict(measured), {"dataset_name": "suite.json", "usp": 4, "sequence_parallel_size": 4, "platform": "cuda"}
    )
    assert merged == {
        **measured,
        "dataset_name": "suite.json",
        "dataset_backend": "realtime-video",
        "sequence_parallel_size": 4,
        "platform": "cuda",
    }
    result = dict(measured)
    with pytest.raises(ValueError, match=r"cannot overwrite measured result fields \['completed', 'usp'\]"):
        apply_result_record_fields(result, {"dataset_name": "suite.json", "completed": 0, "usp": 8})
    assert result == measured


def test_lingbot_record_fields_merge_with_each_case_metadata():
    """Every LingBot case's --metadata strings agree with its typed record fields."""
    from pathlib import Path

    from tests.dfx.conftest import apply_result_record_fields, build_result_record_fields, load_benchmark_configs

    for case in load_benchmark_configs(str(Path(__file__).with_name("test_lingbot_world_realtime.json"))):
        params = case["benchmark_params"][0]
        metadata = params["metadata"]
        entries = metadata if isinstance(metadata, list) else str(metadata).split()
        measured = {"dataset_name": "realtime-video", **dict(entry.split("=", 1) for entry in entries)}
        fields = build_result_record_fields(case, params)
        if "result_record" not in params:
            assert not fields
            continue
        assert {"sequence_parallel_size", "deploy_config"} <= measured.keys() & fields.keys()
        merged = apply_result_record_fields(measured, fields)
        assert merged["sequence_parallel_size"] == fields["usp"]
        assert merged.get("stage_overrides") == case["server_params"].get("stage_overrides")


@pytest.mark.parametrize("failure", ["warmup", "session", "finalization", "missing_scalar", "nonfinite"])
def test_realtime_video_perf_cannot_pass_an_invalid_record(failure):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = _realtime_video_perf_record()
    video = result["realtime_video"]
    if failure in {"warmup", "session"}:
        key = "warmups" if failure == "warmup" else "sessions"
        video[key][0]["success"] = False
    elif failure == "finalization":
        video["finalization_errors"] = ["media save failed"]
    elif failure == "missing_scalar":
        del result["min_video_fps"]
    else:
        result["mean_video_steady_interval_ms"] = float("nan")
    with pytest.raises(AssertionError, match="Realtime video"):
        assert_result(result, {"dataset_name": "realtime-video", "num_warmups": 1}, 3)


def test_recorded_video_json_keeps_raw_metrics_hardware_and_recipe(tmp_path, monkeypatch):
    """Only the CLI subprocess is stubbed; exercise the shared JSON postprocessor."""
    import io
    from pathlib import Path

    from tests.dfx import conftest as dfx

    record = _realtime_video_perf_record()
    record.update(dataset_name="realtime-video", model_revision="fixture-model-revision", recipe="fixture-recipe")
    record["realtime_video"]["raw_marker"] = ["synthetic subprocess payload"]

    class BenchmarkProcess:
        def __init__(self, command, **kwargs):
            self.stdout, self.stderr = io.StringIO(""), io.StringIO("")
            assert command[:4] == ["vllm", "bench", "serve", "--omni"]
            out = Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record))

        def wait(self):
            return 0

    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path))
    monkeypatch.setattr(dfx.subprocess, "Popen", BenchmarkProcess)
    actual = dfx.run_benchmark(
        args=["--backend", "realtime-video", "--dataset-name", "realtime-video"],
        test_name="test_lingbot_world_realtime_cuda",
        flow=1,
        dataset_name="realtime-video",
        num_prompt=3,
        num_warmups=1,
        resource_label="H100",
        benchmark_params_name="fixture-recipe",
    )
    [saved_path] = tmp_path.glob("result_*.json")
    saved = json.loads(saved_path.read_text())
    assert saved == actual
    assert saved["realtime_video"] == record["realtime_video"]
    assert saved["Hardware"] == "H100" and saved["baseline"] == {}
    assert saved["model_revision"] == "fixture-model-revision" and saved["recipe"] == "fixture-recipe"
    for key in (
        "mean_e2el_ms",
        "request_throughput",
        "mean_video_ttfc_ms",
        "min_video_fps",
        "mean_video_steady_interval_ms",
        "p95_video_steady_interval_ms",
        "mean_video_rtf",
    ):
        assert saved[key] == record[key]


@pytest.mark.parametrize("exit_code,write_result", [(0, True), (1, True), (1, False)])
def test_result_transform_persists_failure_diagnostics(tmp_path, monkeypatch, exit_code, write_result):
    """A failed CLI must still publish the callback's annotations for review."""
    import io

    from tests.dfx import conftest as dfx

    class BenchmarkProcess:
        def __init__(self, command, **kwargs):
            self.stdout, self.stderr = io.StringIO(""), io.StringIO("")
            if write_result:
                path = (
                    Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
                )
                path.write_text(json.dumps({"completed": 1, "raw_marker": "retained"}))

        def wait(self):
            return exit_code

    def annotate(result, returncode):
        assert result["Hardware"] == "H200"
        assert returncode == exit_code
        return {
            **result,
            "benchmark_exit_code": returncode,
            "validation_errors": ["incomplete workload"],
            "qualification_scope": "smoke",
        }

    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path))
    monkeypatch.setattr(dfx.subprocess, "Popen", BenchmarkProcess)
    result = dfx.run_benchmark(
        [], "test_dataset_callback", 1, "seed-tts", 4, resource_label="H200", result_transform=annotate
    )
    [saved_path] = tmp_path.glob("result_*.json")
    saved = json.loads(saved_path.read_text())
    assert saved == result
    assert saved["validation_errors"] == ["incomplete workload"]
    assert saved["benchmark_exit_code"] == exit_code
    if write_result:
        assert saved["raw_marker"] == "retained"


def _response_performance_result(dataset_name):
    result = {"completed": 16, "duplex_metric_aggregation": "response"}
    if dataset_name == "omni-duplex-eval":
        result["omni_duplex_eval"] = {"published": 16, "artifact_errors": []}
    else:
        result["omniinteract"] = {"total": 16, "success": 16, "failed": 0, "artifacts_complete": True}
    for metric in ("ttft", "audio_ttfp", "audio_rtf"):
        result[f"num_{metric}_samples"] = 16
        suffix = "" if metric == "audio_rtf" else "_ms"
        for percentile in (50, 95):
            result[f"p{percentile}_{metric}{suffix}"] = 1.0
    return result


@pytest.mark.parametrize("dataset_name", ["omni-duplex-eval", "omniinteract"])
def test_response_performance_requires_measurements_not_accuracy(dataset_name):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    params = {"dataset_name": dataset_name, "duplex_performance_only": True}
    result = _response_performance_result(dataset_name)
    assert_result(result, params, 16)
    result["num_audio_ttfp_samples"] = 0
    with pytest.raises(AssertionError, match="No measured audio_ttfp"):
        assert_result(result, params, 16)


@pytest.mark.parametrize(
    ("factor", "error"),
    [
        (None, "Missing real_time_factor"),
        ({"count": 0, "p90": None}, "not comparable"),
        ({"count": 1, "p90": None}, "invalid real_time_factor.p90"),
        ({"count": 1, "p90": float("nan")}, "invalid real_time_factor.p90"),
        ({"count": 1, "p90": -0.1}, "invalid real_time_factor.p90"),
    ],
)
def test_required_real_time_factor_rejects_unmeasured_results(factor, error):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = _response_performance_result("omni-duplex-eval")
    if factor is not None:
        result["real_time_factor"] = factor
    params = {
        "dataset_name": "omni-duplex-eval",
        "duplex_performance_only": True,
        "required_duplex_metrics": ["real_time_factor"],
    }
    with pytest.raises(AssertionError, match=error):
        assert_result(result, params, 16)


def _qwen3_joint_result(dataset):
    from pathlib import Path

    config = json.loads(Path(__file__).with_name(f"test_qwen3_omni_duplex_{dataset}.json").read_text())[0]
    params = _qwen3_c8_params(config)
    count = params["num_prompts"][0]
    result = _response_performance_result(params["dataset_name"])
    result["completed"] = count
    for metric in params.get("required_duplex_metrics", []):
        if metric == "real_time_factor":
            result[metric] = {"count": count, "p90": 0.1}
            continue
        result[f"num_{metric}_samples"] = count
        for stat in ("mean", "median", "p99"):
            result[f"{stat}_{metric}"] = 0.1
    if dataset == "omniinteract":
        summary = result["omniinteract"]
        summary.update(total=count, success=count)
        summary["accuracy"] = {
            "status": "ok",
            "total": count,
            "evaluated": count - 1,
            "skipped": 1,
            "failed": 0,
            "summary": {"IA_QTF1": 0.5},
        }
    else:
        summary = result["omni_duplex_eval"]
        summary.update(published=count, published_with_unfinished_responses=0)
        summary["accuracy"] = {
            "status": "completed",
            "total": count,
            "evaluated": count,
            "skipped": 0,
            "failed": 0,
            "pr": {"samples": count, "mean_all_success": 0.5},
        }
        result["duplex_session_metrics"] = [{"client_ttfp_ms": {"count": 1, "mean": 200.0}} for _ in range(count)]
    return result, params, count, summary["accuracy"]


@pytest.mark.parametrize("dataset", ["omniinteract", "omni_duplex_eval"])
def test_qwen3_joint_run_requires_both_metrics_and_judging(dataset):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, params, count, accuracy = _qwen3_joint_result(dataset)
    assert_result(result, params, count)
    result["p95_audio_ttfp_ms"] = float("nan")
    with pytest.raises(AssertionError, match="Missing or invalid P95 audio_ttfp"):
        assert_result(result, params, count)
    result["p95_audio_ttfp_ms"] = 1.0
    accuracy["status"] = "failed"
    with pytest.raises(AssertionError, match="accuracy did not complete"):
        assert_result(result, params, count)


@pytest.mark.parametrize("dataset", ["omniinteract", "omni_duplex_eval"])
def test_qwen3_joint_run_rejects_incomplete_accuracy_coverage(dataset):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, params, count, accuracy = _qwen3_joint_result(dataset)
    accuracy["evaluated"] -= 1
    with pytest.raises(AssertionError, match="accuracy coverage is incomplete"):
        assert_result(result, params, count)


@pytest.mark.parametrize(
    "field,message",
    [("evaluated", "evaluated count is missing"), ("skipped", "accuracy coverage is incomplete")],
)
@pytest.mark.parametrize("value", [False, True])
def test_qwen3_math_run_rejects_boolean_coverage_count(field, message, value):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, params, count, accuracy = _qwen3_joint_result("omniinteract")
    other_field = "skipped" if field == "evaluated" else "evaluated"
    # Keep the total consistent so rejection must come from the type check.
    accuracy.update({field: value, other_field: count - int(value)})
    with pytest.raises(AssertionError, match=message):
        assert_result(result, params, count)


@pytest.mark.parametrize("field", ["failed", "skipped"])
def test_qwen3_correction_run_rejects_boolean_coverage_count(field):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, params, count, accuracy = _qwen3_joint_result("omni_duplex_eval")
    accuracy[field] = False
    with pytest.raises(AssertionError, match="accuracy coverage is incomplete"):
        assert_result(result, params, count)


@pytest.mark.parametrize(("case_index", "hardware"), [(0, "H100"), (1, "910"), (0, "B200")])
def test_qwen3_correction_score_floor(case_index, hardware, monkeypatch, pytestconfig):
    from tests.dfx.perf.scripts import run_benchmark as runner

    configs = json.loads(Path(__file__).with_name("test_qwen3_omni_duplex_omni_duplex_eval.json").read_text())
    config = configs[case_index]
    result, _, count, accuracy = _qwen3_joint_result("omni_duplex_eval")
    expected_label = "A3" if hardware == "910" else hardware

    def benchmark(**kwargs):
        assert kwargs["resource_label"] == expected_label
        assert "--runtime-resource-aliases" not in kwargs["args"]
        result["Hardware"] = kwargs["resource_label"]
        return result

    monkeypatch.setattr(runner, "get_runtime_resource_label", lambda: hardware)
    monkeypatch.setattr(runner, "run_benchmark", benchmark)
    server = ServerEndpoint(judge_base_url="http://localhost:8001")
    c8 = _qwen3_c8_params(config)
    case = {"test_name": config["test_name"], "params": c8}
    accuracy["pr"]["mean_all_success"] = 84 / count
    runner.test_performance_benchmark(server, case, pytestconfig)
    accuracy["pr"]["mean_all_success"] = 83 / count
    if hardware == "B200":
        runner.test_performance_benchmark(server, case, pytestconfig)
    else:
        with pytest.raises(AssertionError, match="PR correction mean_all_success"):
            runner.test_performance_benchmark(server, case, pytestconfig)


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), True, -0.1, 1.1])
def test_qwen3_correction_run_requires_valid_accuracy_score(value):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, params, count, accuracy = _qwen3_joint_result("omni_duplex_eval")
    accuracy["pr"]["mean_all_success"] = value
    with pytest.raises(AssertionError, match="correction score is invalid"):
        assert_result(result, params, count)


@pytest.mark.parametrize(
    "dataset_name, field, value, message",
    [
        ("omni-duplex-eval", None, None, "summary is missing"),
        ("omniinteract", None, None, "summary is missing"),
        ("omniinteract", "success", 15, "requests did not all succeed"),
    ],
)
def test_response_performance_rejects_missing_artifacts(dataset_name, field, value, message):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = _response_performance_result(dataset_name)
    summary_key = dataset_name.replace("-", "_")
    if field is None:
        del result[summary_key]
    else:
        result[summary_key][field] = value
    with pytest.raises(AssertionError, match=message):
        assert_result(result, {"dataset_name": dataset_name, "duplex_performance_only": True}, 16)


def test_minicpmo_omniinteract_local_config_uses_c8_and_ephemeral_artifacts():
    config = json.loads((Path(__file__).parent / "test_minicpmo_4_5_omniinteract.json").read_text())[0]
    assert "omniinteract_aggregate_min_ia_qtf1" not in config
    assert config["server_params"]["extra_cli_args"][1] == "vllm_omni/deploy/minicpmo_4_5.yaml"
    update = config["server_params"]["update"]
    assert update == {
        "duplex_session.max_sessions": 8,
        "duplex_session.collect_stats": True,
    }
    assert len(config["benchmark_params"]) == 1
    params = config["benchmark_params"][0]
    assert params["omniinteract_subsets"] == "1q1a_math"
    assert params["num_prompts"] == [60]
    assert params["omniinteract_evaluate"] is True
    assert params["benchmark_env"]["ACC_BENCH_RESULT_DIR"] == "tests/e2e/accuracy/omniinteract/results"
    assert "omniinteract_min_ia_qtf1" not in params
    assert all(update["duplex_session.max_sessions"] >= concurrency for concurrency in params["max_concurrency"])
    assert params["omniinteract_persist_artifacts"] is False
    assert "omniinteract_output_dir" not in params
    assert params["percentile-metrics"] == "ttft,audio_ttfp,audio_rtf,e2el,audio_duration"
    assert "tpot" not in params["percentile-metrics"]
    assert "itl" not in params["percentile-metrics"]
    assert params["required_duplex_metrics"] == [
        "duplex_client_rtf",
        "duplex_client_ttfp_ms",
        "duplex_busy_rtf",
        "duplex_stall_ratio",
    ]


def test_minicpmo_omniinteract_records_ia_qtf1_without_floor():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, _, count, _ = _qwen3_joint_result("omniinteract")
    params = json.loads((Path(__file__).parent / "test_minicpmo_4_5_omniinteract.json").read_text())[0][
        "benchmark_params"
    ][0]
    assert_result(result, params, count)


@pytest.mark.parametrize("dataset", ["omniinteract", "omni_duplex_eval"])
@pytest.mark.parametrize("equals_syntax", [False, True])
@pytest.mark.parametrize(
    "config_prefix, pipeline_name",
    [
        ("test_qwen3_omni_duplex", "qwen3"),
        ("test_minicpmo_4_5", "minicpm"),
    ],
)
def test_duplex_inline_deploy_updates_reach_runtime(monkeypatch, dataset, equals_syntax, config_prefix, pipeline_name):
    from tests.dfx.conftest import _create_unique_server_params
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.platforms import current_omni_platform

    if pipeline_name == "qwen3":
        from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE as PIPELINE
    else:
        from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE as PIPELINE

    config = json.loads(Path(__file__).with_name(f"{config_prefix}_{dataset}.json").read_text())[0]
    source = Path(config["server_params"]["extra_cli_args"][1])
    original = source.read_bytes()
    # extra_cli_args overrides an earlier serve_args default, as in the CLI.
    config["server_params"]["serve_args"] = {"deploy-config": "unused.yaml"}
    if equals_syntax:
        config["server_params"]["extra_cli_args"] = [f"--deploy-config={source}"]
    row = _create_unique_server_params([config], Path("unused"))[0]
    args = list(row[4])
    deploy_path = None
    for index in range(len(args) - 1, -1, -1):
        arg = args[index]
        if arg == "--deploy-config" and index + 1 < len(args):
            deploy_path = Path(args[index + 1])
            break
        if arg.startswith("--deploy-config="):
            deploy_path = Path(arg.split("=", 1)[1])
            break
    assert deploy_path is not None
    try:
        assert deploy_path != source.resolve()
        assert source.read_bytes() == original
        monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
        deploy = _apply_platform_overrides(load_deploy_config(deploy_path), platform="cuda")
        stages = merge_pipeline_deploy(PIPELINE, deploy)
        assert [stage.stage_id for stage in deploy.stages] == [0, 1, 2]
        assert all(stage.yaml_engine_args["duplex_max_sessions"] == 8 for stage in stages)
        assert deploy.duplex_session.collect_stats is True
        assert deploy.duplex_session.max_sessions == 8
        if pipeline_name == "qwen3":
            assert [stage.yaml_engine_args["enable_prefix_caching"] for stage in stages] == [True, False, False]
            assert all(stage.yaml_engine_args["use_v2_model_runner"] for stage in stages)
            assert all(stage.yaml_engine_args["async_chunk"] for stage in stages)
            assert all(stage.yaml_engine_args["session_mode"] == "duplex" for stage in stages)
    finally:
        deploy_path.unlink(missing_ok=True)


@pytest.mark.parametrize("dataset", ["omniinteract", "omni_duplex_eval"])
@pytest.mark.parametrize("metric", ["duplex_busy_rtf", "duplex_stall_ratio"])
def test_joint_run_requires_measured_server_stats(dataset, metric):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result, params, count, _ = _qwen3_joint_result(dataset)
    assert_result(result, params, count)
    result[f"num_{metric}_samples"] = 0
    with pytest.raises(AssertionError, match=f"No measured {metric}"):
        assert_result(result, params, count)
    result[f"num_{metric}_samples"] = count
    result[f"mean_{metric}"] = float("nan")
    with pytest.raises(AssertionError, match=f"Missing or invalid mean {metric}"):
        assert_result(result, params, count)


@pytest.mark.parametrize("field", ["update", "delete"])
def test_inline_deploy_modifications_require_a_deploy_path(tmp_path, field):
    from tests.dfx.conftest import _create_unique_server_params

    config = {"test_name": "missing-deploy", "server_params": {"model": "mock", field: {"async_chunk": True}}}
    with pytest.raises(ValueError, match="requires stage_config_name or --deploy-config"):
        _create_unique_server_params([config], tmp_path)


def test_qwen3_omni_async_perf_uses_default_deploy_and_preserves_cold_start_timeout():
    from tests.dfx.conftest import _create_unique_server_params
    from tests.dfx.perf.scripts.run_benchmark import (
        DEPLOY_CONFIGS_DIR,
        _cli_flag_value,
        _merge_omni_default_server_args,
    )

    config_path = Path(__file__).with_name("test_qwen3_omni_async_chunk.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))[0]
    deploy_dir = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy"
    assert DEPLOY_CONFIGS_DIR == deploy_dir

    row = _create_unique_server_params([config], DEPLOY_CONFIGS_DIR)[0]
    assert row[2] is None

    extra_cli_args = list(row[4])
    effective_args = extra_cli_args + _merge_omni_default_server_args(
        extra_cli_args,
        use_omni=row[5],
    )
    assert effective_args.count("--stage-init-timeout") == 1
    assert _cli_flag_value(effective_args, "--stage-init-timeout") == "900"
    assert _cli_flag_value(effective_args, "--init-timeout") == "900"


@pytest.mark.parametrize("extra", [("--revision", "a" * 40), (f"--revision={'a' * 40}",), ()])
def test_offline_model_resolution_uses_the_pinned_revision(monkeypatch, extra):
    import huggingface_hub
    from vllm import envs

    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "false")

    from tests.dfx.perf.scripts import run_benchmark as runner
    from vllm_omni.transformers_utils import repo_utils

    calls = []

    class Api:
        def snapshot_download(self, repo_id, **kwargs):
            calls.append((repo_id, kwargs))
            return "/cache/snapshot"

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(repo_utils, "hf_api", Api)
    revision = runner._cli_flag_value(extra, "--revision")
    assert runner._resolve_offline_model("org/model", revision=revision) == "/cache/snapshot"
    assert calls == [("org/model", {"revision": "a" * 40 if extra else None, "local_files_only": True})]


@pytest.fixture
def modelscope_snapshot(monkeypatch, mocker, tmp_path):
    import sys
    from types import ModuleType

    from vllm import envs

    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_USE_MODELSCOPE", "true")
    cached_model = tmp_path / "modelscope-cache" / "snapshot"
    cached_model.mkdir(parents=True)
    download = mocker.Mock(return_value=str(cached_model))
    snapshot_module = ModuleType("modelscope.hub.snapshot_download")
    setattr(snapshot_module, "snapshot_download", download)
    hub_module = ModuleType("modelscope.hub")
    setattr(hub_module, "snapshot_download", snapshot_module)
    root_module = ModuleType("modelscope")
    setattr(root_module, "hub", hub_module)
    for name, module in (
        ("modelscope", root_module),
        ("modelscope.hub", hub_module),
        ("modelscope.hub.snapshot_download", snapshot_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return download


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("revision", [None, "a" * 40])
@pytest.mark.parametrize("subfolder", [None, "FL2VA"])
def test_offline_model_resolution_uses_modelscope_cache(
    monkeypatch, mocker, modelscope_snapshot, offline, revision, subfolder
):
    import huggingface_hub

    from tests.dfx.perf.scripts import run_benchmark as runner
    from vllm_omni.transformers_utils import repo_utils

    hf_download = mocker.Mock(side_effect=AssertionError("ModelScope resolution must not query the HF cache"))
    monkeypatch.setattr(repo_utils, "hf_api", hf_download)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", offline)
    model = "Eco-Tech/Wan2.2-T2V-A14B-Diffusers-w8a8"
    model_path = f"{model}/{subfolder}" if subfolder else model
    resolved = runner._resolve_offline_model(model_path, revision=revision)
    expected = Path(modelscope_snapshot.return_value)
    if subfolder:
        expected /= subfolder
    assert resolved == str(expected)
    modelscope_snapshot.assert_called_once_with(
        model,
        revision=revision,
        local_files_only=offline,
        allow_file_pattern=[f"{subfolder}/**"] if subfolder else None,
    )
    hf_download.assert_not_called()


@pytest.mark.parametrize("value", [None, "0", "false", "off"])
def test_offline_model_resolution_modelscope_opt_out(monkeypatch, modelscope_snapshot, value):
    import huggingface_hub

    from tests.dfx.perf.scripts import run_benchmark as runner

    if value is None:
        monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_MODELSCOPE", value)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    assert runner._resolve_offline_model("org/model") == "org/model"
    modelscope_snapshot.assert_not_called()


def test_offline_model_resolution_modelscope_cache_error_propagates(monkeypatch, modelscope_snapshot):
    import huggingface_hub

    from tests.dfx.perf.scripts import run_benchmark as runner

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    modelscope_snapshot.side_effect = ValueError("ModelScope cache is missing")
    with pytest.raises(ValueError, match="ModelScope cache is missing"):
        runner._resolve_offline_model("org/model")


@pytest.mark.parametrize("local", [False, True])
def test_offline_model_resolution_keeps_local_paths(monkeypatch, modelscope_snapshot, tmp_path, local):
    from tests.dfx.perf.scripts import run_benchmark as runner

    model = str(tmp_path) if local else ""
    assert runner._resolve_offline_model(model) == model
    modelscope_snapshot.assert_not_called()


def test_offline_model_resolution_keeps_explicit_model_override(monkeypatch, modelscope_snapshot, tmp_path):
    from tests.dfx.perf.scripts import run_benchmark as runner

    monkeypatch.setenv("VLLM_TEST_MINIMAX_H3_FL2VA_MODEL", str(tmp_path))
    assert runner._resolve_offline_model("MiniMaxAI/MiniMax-H3/FL2VA") == str(tmp_path)
    modelscope_snapshot.assert_not_called()


def test_minicpmo_cuda_nightly_seed_tts_shares_async_service():
    from tests.dfx.conftest import create_paired_omni_benchmark_pytest_params
    from tests.dfx.perf.scripts.run_benchmark import DEPLOY_CONFIGS_DIR, _cli_flag_value

    configs = json.loads((Path(__file__).parent / "test_minicpmo_4_5.json").read_text())
    (config,) = (
        case
        for case in configs
        if case["test_name"] == "test_minicpmo_4_5_cuda_turn_seed_tts"
        and any(params["dataset_name"] == "seed-tts" for params in case["benchmark_params"])
    )
    assert "cuda" in config["mark"][0]["hardware_marks"]["res"]

    c1, mid, c64 = config["benchmark_params"]
    assert (c1["max_concurrency"], c1["num_prompts"], c1["num_warmups"]) == ([1], [32], 4)
    assert (c64["max_concurrency"], c64["num_prompts"], c64["num_warmups"]) == ([64], [1088], 0)
    assert (mid["max_concurrency"], mid["num_prompts"]) == ([16, 32], [256, 512])
    assert "seed_tts_wer_eval" not in c1 and "seed_tts_wer_eval" not in mid
    assert c64["seed_tts_wer_eval"] is True
    assert c64["max_seed_tts_mean_wer"] == 0.05
    assert c64["min_seed_tts_mean_sim"] == 0.80
    assert all(not point.get("baseline") for point in (c1, c64, mid))

    pairs = create_paired_omni_benchmark_pytest_params([config], DEPLOY_CONFIGS_DIR)
    assert [pair.values[1][1] for pair in pairs] == [0, 1, 2]
    assert pairs[0].values[0] == pairs[1].values[0] == pairs[2].values[0]
    _, _, stage_path, overrides, cli_args, _ = pairs[0].values[0]
    assert stage_path is None and overrides is None
    assert "--no-async-chunk" not in cli_args
    assert _cli_flag_value(cli_args, "--deploy-config") == "vllm_omni/deploy/minicpmo_4_5_turn.yaml"


def test_hunyuan_image3_a3_perf_requests_full_ar_graph():
    from tests.dfx.conftest import create_paired_omni_benchmark_pytest_params, load_benchmark_configs
    from tests.dfx.perf.scripts.run_benchmark import DEPLOY_CONFIGS_DIR

    path = Path(__file__).with_name("test_hunyuan_image3_ar_tp2_dit_sp2.json")
    cases = load_benchmark_configs(str(path))
    case = next(row for row in cases if row["test_name"] == "test_hunyuan_image3_distil_int8_ar_tp2_dit_sp2_a3")
    pairs = create_paired_omni_benchmark_pytest_params([case], DEPLOY_CONFIGS_DIR)
    assert pairs
    for pair in pairs:
        server, (_, index) = pair.values
        stages = json.loads(server[3])
        ar = stages["0"]
        assert ar["enforce_eager"] is False
        compilation = ar["compilation_config"]
        assert compilation["mode"] == "VLLM_COMPILE"
        assert compilation["cudagraph_mode"] == "FULL"
        concurrency = case["benchmark_params"][index]["max_concurrency"]
        assert set(concurrency) <= set(compilation["cudagraph_capture_sizes"])
        assert ar.get("limit_mm_per_prompt", {}).get("image") != 0
        assert ar.get("limit_mm_per_prompt", {}).get("img2img") != 0


def test_minicpmo_cuda_nightly_daily_omni_keeps_async_prefix():
    configs = json.loads((Path(__file__).parent / "test_minicpmo_4_5.json").read_text())
    daily = next(case for case in configs if case["test_name"] == "test_minicpmo_4_5_async_prefix_daily_omni")
    daily_params = daily["benchmark_params"][0]
    assert daily["mark"][0]["hardware_marks"]["num_cards"] == 2
    assert daily_params["max_concurrency"] == [8]
    assert daily_params["num_prompts"] == [1197]
    assert daily_params["daily_omni_pack_mode"] == "minicpm-interleave"
    assert daily_params["temperature"] == 0
    assert daily_params["output_len"] == 512
    assert daily_params["min_daily_omni_accuracy"] == 0.77
    assert "tpot" in daily_params["percentile-metrics"]
    assert daily["server_params"]["update"]["session_mode"] == "turn"
    assert daily["server_params"]["update"]["stages"]["0"]["enable_prefix_caching"] is True


def test_minicpmo_npu_nightly_seed_tts_matrix():
    configs = json.loads((Path(__file__).parent / "test_minicpmo_4_5.json").read_text())
    by_name = {config["test_name"]: config for config in configs}
    prefix = by_name["test_minicpmo_4_5_npu_async_prefix"]
    prefix_by_name = {item["name"]: item for item in prefix["benchmark_params"]}
    npu_stage2 = {
        "platforms.npu.stages.2.num_replicas": 2,
        "platforms.npu.stages.2.devices": "0,0",
        "platforms.npu.stages.2.gpu_memory_utilization": 0.11,
    }
    topology_1card = "1 card · 3-stage · stage2: 2 replicas"
    assert prefix["description"].startswith(topology_1card)
    assert "test_minicpmo_4_5_npu_nightly_async_prefix_c32" not in by_name
    assert "test_minicpmo_4_5_npu_nightly_async_prefix_c64" not in by_name
    assert prefix["server_params"]["extra_cli_args"][1] == "vllm_omni/deploy/minicpmo_4_5_turn.yaml"
    assert prefix["server_params"]["update"]["stages"]["0"]["enable_prefix_caching"] is True
    assert prefix["server_params"]["update"]["platforms.npu.stages.0.enable_prefix_caching"] is True
    assert prefix["server_params"]["update"]["platforms.npu.stages.0.max_num_seqs"] == 16
    assert {key: prefix["server_params"]["update"][key] for key in npu_stage2} == npu_stage2
    assert list(prefix_by_name) == [
        "async-prefix-seed-tts-c1",
        "async-prefix-seed-tts-c16",
    ]
    assert prefix_by_name["async-prefix-seed-tts-c1"]["max_concurrency"] == [1]
    assert prefix_by_name["async-prefix-seed-tts-c1"]["num_prompts"] == [32]
    assert "seed_tts_wer_eval" not in prefix_by_name["async-prefix-seed-tts-c1"]
    assert prefix_by_name["async-prefix-seed-tts-c16"]["max_concurrency"] == [16]
    assert prefix_by_name["async-prefix-seed-tts-c16"]["num_prompts"] == [1088]
    assert prefix_by_name["async-prefix-seed-tts-c16"]["seed_tts_wer_eval"] is True
    assert prefix_by_name["async-prefix-seed-tts-c16"]["max_seed_tts_mean_wer"] == 0.05
    assert prefix_by_name["async-prefix-seed-tts-c16"]["min_seed_tts_mean_sim"] == 0.80


def test_minicpmo_daily_omni_nightly_config_uses_c8_and_minicpm_recipe():
    configs = json.loads((Path(__file__).parent / "test_minicpmo_4_5.json").read_text())
    config = next(item for item in configs if item["test_name"] == "test_minicpmo_4_5_async_prefix_daily_omni")
    params = config["benchmark_params"][0]
    assert params["max_concurrency"] == [8]
    assert params["num_prompts"] == [1197]
    assert params["daily_omni_pack_mode"] == "minicpm-interleave"
    assert params["temperature"] == 0
    assert params["output_len"] == 512
    assert params["min_daily_omni_accuracy"] == 0.77
    assert "tpot" in params["percentile-metrics"]
    assert config["server_params"]["update"]["session_mode"] == "turn"
    assert config["server_params"]["update"]["stages"]["0"]["enable_prefix_caching"] is True


def test_chat_accuracy_gates_daily_omni_and_seed_tts():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    daily = {
        "completed": 1,
        "daily_omni_accuracy": 0.5,
        "daily_omni_evaluated_ok": 1,
    }
    with pytest.raises(AssertionError, match="daily_omni_accuracy"):
        assert_result(daily, {"dataset_name": "daily-omni", "min_daily_omni_accuracy": 0.77}, 1)
    daily["daily_omni_accuracy"] = 0.8
    assert_result(daily, {"dataset_name": "daily-omni", "min_daily_omni_accuracy": 0.77}, 1)

    seed = {
        "seed_tts_session_count": 1,
        "completed": 1,
        "failed": 0,
        "seed_tts_request_failed": 0,
        "seed_tts_content_evaluated": 1,
        "seed_tts_content_error_mean": 0.2,
        "seed_tts_sim_evaluated": 1,
        "seed_tts_sim_mean": 0.9,
        "timed_out_requests": 0,
        "cancelled_after_timeout_requests": 0,
    }
    with pytest.raises(AssertionError, match="WER"):
        assert_result(
            seed,
            {
                "dataset_name": "seed-tts",
                "seed_tts_wer_eval": True,
                "max_seed_tts_mean_wer": 0.05,
                "min_seed_tts_mean_sim": 0.80,
            },
            1,
        )
    seed["seed_tts_content_error_mean"] = 0.02
    assert_result(
        seed,
        {
            "dataset_name": "seed-tts",
            "seed_tts_wer_eval": True,
            "max_seed_tts_mean_wer": 0.05,
            "min_seed_tts_mean_sim": 0.80,
        },
        1,
    )


@pytest.mark.parametrize(
    "mean, scored, failed, content_scored, error",
    [
        (None, 0, 2, 3, "seed_tts_sim_mean"),
        (float("nan"), 2, 0, 3, "seed_tts_sim_mean"),
        (0.1, 1, 0, 3, "coverage is incomplete"),
        (0.1, 1, 0, 2, "did not reach scoring"),
        (0.1, 2, 0, 3, None),
    ],
)
def test_a3_c64_seed_tts_sim_coverage_without_floor(mean, scored, failed, content_scored, error):
    from tests.dfx.perf.scripts.run_benchmark import _assert_chat_accuracy

    config = json.loads(Path(__file__).with_name("test_minicpmo_4_5_a3_2card.json").read_text())
    params = next(p for p in config[0]["benchmark_params"] if p["max_concurrency"] == [64])
    assert "min_seed_tts_mean_sim" not in params
    result = {
        "completed": 3,
        "seed_tts_session_count": 3,
        "seed_tts_turn_count": 3,
        "seed_tts_content_evaluated": content_scored,
        "seed_tts_sim_skipped_no_ref": 1,
        "seed_tts_sim_evaluated": scored,
        "seed_tts_sim_failed": failed,
        "seed_tts_sim_mean": mean,
    }
    if error:
        with pytest.raises(AssertionError, match=error):
            _assert_chat_accuracy(result, params)
    else:
        _assert_chat_accuracy(result, params)


def test_tpot_in_percentile_metrics_requires_samples():
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = {"completed": 1, "num_tpot_samples": 0, "mean_tpot_ms": 1.0}
    with pytest.raises(AssertionError, match="No measured tpot samples"):
        assert_result(result, {"percentile-metrics": "ttft,tpot,e2el"}, 1)
    result["num_tpot_samples"] = 1
    assert_result(result, {"percentile-metrics": "ttft,tpot,e2el"}, 1)


@pytest.mark.parametrize(
    "count,expected,missed,p90,retries,passes",
    [
        (2, 2, 0, 0.2, 0, True),
        (0, 2, 2, None, 0, False),
        (2, 1, 0, 0.2, 0, False),
        (1, 2, 0, 0.2, 0, False),
        (2, 2, 0, 0.2, 1, False),
        (2, 2, 0, 0.2, None, False),
    ],
)
def test_native_unit_metric_requires_consistent_coverage(count, expected, missed, p90, retries, passes):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = {
        "completed": 1,
        "omni_duplex_eval": {"duplex_retry_count": retries},
        "unit_lag_s": {"count": count, "p90": p90},
        "units_expected": expected,
        "units_completed": count,
        "units_missed": missed,
        "unit_miss_rate": missed / expected,
    }
    params = {"required_duplex_metrics": ["unit_lag_s"]}
    if passes:
        assert_result(result, params, 1)
    else:
        with pytest.raises(AssertionError):
            assert_result(result, params, 1)
