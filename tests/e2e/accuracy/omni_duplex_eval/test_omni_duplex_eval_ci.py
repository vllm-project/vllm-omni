# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regressions for the accuracy checks invoked by the DFX nightly."""

import io
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.e2e.accuracy.omni_duplex_eval.validation import (
    assert_accuracy_result,
    load_accuracy_config,
    select_duplex_eval_baseline,
)
from vllm_omni.benchmarks.duplex.omni_duplex_eval_eval import summarize_scores
from vllm_omni.benchmarks.duplex.omni_duplex_eval_metrics import PROTOCOL_PIN

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _no_gpu_telemetry(monkeypatch):
    """These tests fake the benchmark process; do not query a real nvidia-smi around it."""
    monkeypatch.setenv("DFX_PERF_GPU_TELEMETRY_INTERVAL", "0")


_CONFIG_PATH = Path(__file__).with_name("omni_duplex_eval_ci_config.json")
_TEST_ROOT = Path(__file__).resolve().parents[3]
_MINICPMO_DFX = _TEST_ROOT / "dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json"
_QWEN3_DFX = _TEST_ROOT / "dfx/perf/tests/test_qwen3_omni_duplex_omni_duplex_eval.json"


def _soundtrack_accuracy_guard_params() -> dict:
    accuracy = json.loads(_CONFIG_PATH.read_text())
    ids = [str(sample_id) for values in accuracy["sample_ids_per_split"].values() for sample_id in values]
    return {
        "dataset_name": "omni-duplex-eval",
        "dataset_path": accuracy["dataset"],
        "duplex_eval_evaluate": True,
        "duplex_eval_ids": ids,
        "num_prompts": [len(ids)],
        "duplex_eval_mix": accuracy["mix"],
        "duplex_eval_split": "all",
        "duplex_eval_accuracy_config": str(_CONFIG_PATH),
        "max_concurrency": [8],
    }


def _minicpmo_accuracy_guard_dfx_config() -> dict:
    dfx = json.loads(_MINICPMO_DFX.read_text())[0]
    _, workload = dfx["benchmark_params"]
    workload.update(_soundtrack_accuracy_guard_params())
    dfx["benchmark_params"] = [workload]
    return dfx


@pytest.fixture
def config():
    raw = json.loads(_CONFIG_PATH.read_text())
    selected = select_duplex_eval_baseline(raw, "H100")
    return {**raw, "baseline": selected} if selected else raw


@pytest.fixture
def result(tmp_path, config):
    """Build real score files and summarize them through the production scorer."""
    score_root = tmp_path / "evaluation"
    for split, ids in config["sample_ids_per_split"].items():
        for sid in ids:
            row = {"id": sid, "protocol_pin": PROTOCOL_PIN, "response_meta": {"mix": config["mix"]}}
            if split.startswith("RTD_"):
                row.update(
                    family="rtd",
                    task_type=split.removeprefix("RTD_").lower(),
                    content={"content_score": 2.8},
                    temporal={"summary": {"avg_temporal_score": 3.0}},
                )
            else:
                task = {
                    "PR_correction": "correction",
                    "PR_event_reminder": "proactive_reminder",
                    "PR_post_event_reminder": "post_event_reminder",
                }[split]
                row.update(family="pr", task_type=task, pr={"all_success": True, "total_score": 1})
            path = score_root / split / f"{sid}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(row))
    summary = summarize_scores(score_root)
    expected = sum(map(len, config["sample_ids_per_split"].values()))
    summary.update(
        status="completed",
        total=expected,
        evaluated=expected,
        failed=0,
        skipped=0,
        errors=[],
        score_root=str(score_root),
    )
    payload = {
        "date": "20261020-065052",
        "completed": expected,
        "failed": 0,
        "duplex_metric_aggregation": "response",
        "duplex_session_metrics": [
            {
                "client_ttfp_ms": {"count": 1, "mean": 4.0},
            }
            for _ in range(expected)
        ],
        "omni_duplex_eval": {
            "published": expected,
            "artifact_errors": [],
            "published_with_unfinished_responses": 0,
            "accuracy": summary,
        },
    }
    for metric in ("ttft", "audio_ttfp", "audio_rtf"):
        payload[f"num_{metric}_samples"] = expected
        suffix = "" if metric == "audio_rtf" else "_ms"
        for percentile in (50, 95):
            payload[f"p{percentile}_{metric}{suffix}"] = 1.0
    for metric in (
        "duplex_client_rtf",
        "duplex_client_ttfp_ms",
        "duplex_busy_rtf",
        "duplex_stall_ratio",
    ):
        payload[f"num_{metric}_samples"] = expected
        for stat in ("mean", "median", "p99"):
            payload[f"{stat}_{metric}"] = 0.1
    return payload


def test_complete_scores_pass(result, config):
    assert_accuracy_result(result, config)


@pytest.mark.parametrize(
    "section,field,value,passes",
    [
        ("rtd", "mean_content_score", 1.8, True),
        ("rtd", "mean_content_score", 1.7999, False),
        ("rtd", "mean_avg_temporal_score", 1.4, True),
        ("rtd", "mean_avg_temporal_score", 1.3999, False),
        ("pr", "mean_all_success", 0.28, True),
        ("pr", "mean_all_success", 0.2799, False),
        ("pr", "mean_all_success", 11 / 36, True),
        ("pr", "mean_all_success", 10 / 36, False),
    ],
)
def test_fixed_quality_thresholds(result, config, section, field, value, passes):
    result["omni_duplex_eval"]["accuracy"][section][field] = value
    if passes:
        assert_accuracy_result(result, config)
    else:
        with pytest.raises(AssertionError, match="outside"):
            assert_accuracy_result(result, config)


@pytest.mark.parametrize(
    "section,field",
    [("rtd", "mean_content_score"), ("rtd", "mean_avg_temporal_score"), ("pr", "mean_all_success")],
)
def test_record_only_hardware_keeps_full_validation_without_cuda_score_floors(result, config, section, field):
    result["omni_duplex_eval"]["accuracy"][section][field] = 0.0
    assert_accuracy_result(result, config, enforce_score_floors=False)


@pytest.mark.parametrize(
    "section,field,maximum",
    [
        ("rtd", "mean_content_score", 3.0),
        ("rtd", "mean_avg_temporal_score", 3.0),
        ("pr", "mean_all_success", 1.0),
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [None, True, float("nan"), float("inf"), -0.0001, pytest.param("above_maximum", id="above-domain")],
)
def test_record_only_hardware_rejects_invalid_scores(result, config, section, field, maximum, invalid_value):
    value = maximum + 0.0001 if invalid_value == "above_maximum" else invalid_value
    result["omni_duplex_eval"]["accuracy"][section][field] = value
    with pytest.raises(AssertionError, match="outside"):
        assert_accuracy_result(result, config, enforce_score_floors=False)


@pytest.mark.parametrize(
    "section,field,value,message",
    [
        ("benchmark", "completed", 65, "completed requests"),
        ("benchmark", "failed", 1, "failed benchmark requests"),
        ("duplex", "published", 65, "published samples"),
        ("duplex", "artifact_errors", ["disk full"], "artifact errors"),
        ("accuracy", "status", "partial", "evaluation did not complete"),
        ("accuracy", "total", 3, "total samples"),
        ("accuracy", "evaluated", 65, "evaluated samples"),
        ("accuracy", "failed", 1, "failed evaluations"),
        ("accuracy", "skipped", 1, "skipped evaluations"),
        ("accuracy", "errors", ["judge failed"], "evaluation errors"),
        ("accuracy", "samples", 65, "samples"),
        ("accuracy", "protocol_pin", "old", "summary protocol_pin"),
        ("accuracy", "rtd", {}, "RTD by_task"),
        ("accuracy", "pr", {}, "PR by_task"),
    ],
)
def test_incomplete_result_fails(result, config, section, field, value, message):
    duplex = result["omni_duplex_eval"]
    {"benchmark": result, "duplex": duplex, "accuracy": duplex["accuracy"]}[section][field] = value
    with pytest.raises(AssertionError, match=message):
        assert_accuracy_result(result, config)


@pytest.mark.parametrize(
    "section,field",
    [("rtd", "mean_content_score"), ("rtd", "mean_avg_temporal_score"), ("pr", "mean_all_success")],
)
@pytest.mark.parametrize("value", [0.0, None, True, float("nan"), float("inf"), 4.0])
def test_invalid_quality_fails(result, config, section, field, value):
    result["omni_duplex_eval"]["accuracy"][section][field] = value
    with pytest.raises(AssertionError, match="outside"):
        assert_accuracy_result(result, config)


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("missing", "score files"),
        ("id", "sample IDs"),
        ("pin", "protocol_pin"),
        ("mix", "mix 'question'"),
        ("no_mix", "mix 'question'"),
    ],
)
def test_score_file_integrity(result, config, mutation, message):
    path = Path(result["omni_duplex_eval"]["accuracy"]["score_root"]) / "RTD_world_knowledge/360.json"
    if mutation == "missing":
        path.unlink()
    elif mutation == "id":
        path.rename(path.with_name("wrong.json"))
    else:
        row = json.loads(path.read_text())
        if mutation == "pin":
            row["protocol_pin"] = "old"
        elif mutation == "mix":
            row["response_meta"]["mix"] = "question"
        else:
            # Metadata written before mix was recorded counts as question.
            del row["response_meta"]["mix"]
        path.write_text(json.dumps(row))
    with pytest.raises(AssertionError, match=message):
        assert_accuracy_result(result, config)


def test_config_pin_must_match_runtime(result, config):
    config["protocol_pin"] = "old"
    with pytest.raises(AssertionError, match="source of truth"):
        assert_accuracy_result(result, config)


def test_zero_threshold_is_rejected(result, config):
    config["baseline"]["min_pr_mean_all_success"] = 0
    with pytest.raises(AssertionError, match="invalid PR success rate threshold"):
        assert_accuracy_result(result, config)


_CALIBRATED_FLOORS = {
    "min_rtd_mean_content_score": 1.8,
    "min_rtd_mean_temporal_score": 1.4,
    "min_pr_mean_all_success": 0.28,
}


def test_select_duplex_eval_baseline_nested_contract():
    nested = {
        "baseline": {
            "H100": dict(_CALIBRATED_FLOORS),
            "B200": dict(_CALIBRATED_FLOORS),
            "A3": dict(_CALIBRATED_FLOORS),
            "MI325": {},
        }
    }
    assert select_duplex_eval_baseline(nested, "H100") == _CALIBRATED_FLOORS
    assert select_duplex_eval_baseline(nested, "MI325") == {}
    assert select_duplex_eval_baseline(nested, "MI300") == {}
    with pytest.raises(ValueError, match="requires a runtime hardware label"):
        select_duplex_eval_baseline(nested, "")
    with pytest.raises(ValueError, match="requires a runtime hardware label"):
        select_duplex_eval_baseline(nested, None)
    mixed = {"baseline": {"H100": dict(_CALIBRATED_FLOORS), "min_rtd_mean_content_score": 1.8}}
    with pytest.raises(ValueError, match="mixes hardware maps and flat metrics"):
        select_duplex_eval_baseline(mixed, "H100")
    assert select_duplex_eval_baseline({"baseline": dict(_CALIBRATED_FLOORS)}, "MI325") == _CALIBRATED_FLOORS


def test_dfx_invokes_full_accuracy_contract(result):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    params = _soundtrack_accuracy_guard_params()
    result["Hardware"] = "H100"
    assert_result(result, params, 66)
    result["omni_duplex_eval"]["accuracy"]["pr"]["mean_all_success"] = 0
    with pytest.raises(AssertionError, match="PR success rate"):
        assert_result(result, params, 66)


@pytest.mark.parametrize("audio_sessions", [0, 1, 65, 66])
def test_dfx_accuracy_requires_batch_audio(result, audio_sessions):
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    params = _soundtrack_accuracy_guard_params()
    result["Hardware"] = "H100"
    for session in result["duplex_session_metrics"][audio_sessions:]:
        session["client_ttfp_ms"] = {"count": 0, "mean": None}
    if audio_sessions:
        assert_result(result, params, 66)
    else:
        with pytest.raises(AssertionError, match="no measured client audio"):
            assert_result(result, params, 66)


def test_soundtrack_accuracy_config_accepts_matching_guard_params():
    params = _soundtrack_accuracy_guard_params()
    assert load_accuracy_config(str(_CONFIG_PATH), params)["mix"] == "soundtrack"


def test_minicpmo_nightly_records_pr_correction_without_accuracy_config():
    minicpm_cases = json.loads(_MINICPMO_DFX.read_text())[0]["benchmark_params"]
    minicpm = next(p for p in minicpm_cases if p["max_concurrency"] == [8])
    qwen3_cases = json.loads(_QWEN3_DFX.read_text())[0]["benchmark_params"]
    qwen3 = next(p for p in qwen3_cases if p["name"] == "c8_accuracy_response_stats")
    assert "duplex_eval_accuracy_config" not in minicpm
    assert minicpm["duplex_eval_split"] == "PR_correction"
    assert minicpm["duplex_eval_mix"] == qwen3["duplex_eval_mix"] == "question"
    assert minicpm["duplex_eval_ids"] == qwen3["duplex_eval_ids"]
    assert minicpm["num_prompts"] == [120]


@pytest.mark.parametrize(
    "field,value",
    [
        ("duplex_eval_ids", ["0"]),
        ("num_prompts", [3]),
        ("duplex_eval_evaluate", False),
        ("duplex_eval_mix", "question"),
        ("duplex_eval_mix", None),
    ],
)
def test_wrong_workload_is_rejected(field, value):
    params = _soundtrack_accuracy_guard_params()
    if value is None:
        del params[field]
    else:
        params[field] = value
    with pytest.raises(AssertionError):
        load_accuracy_config(str(_CONFIG_PATH), params)


def test_unsupported_dataset_revision_is_rejected(tmp_path, config):
    config["dataset_revision"] = "unavailable"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(NotImplementedError, match="dataset_revision"):
        load_accuracy_config(str(path), {})


def test_empty_score_directory(tmp_path):
    assert summarize_scores(tmp_path) == {"protocol_pin": PROTOCOL_PIN, "samples": 0}


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "quality",
        "judge",
        "publication",
        "cli",
        "cli_after_result",
        "cuda_abort",
        "npu_exit",
        "silence",
        "audio_outage",
        "boundary",
    ],
)
@pytest.mark.parametrize("accuracy_dir_override", [False, True])
@pytest.mark.parametrize("resource_label", ["H100", "H800", "A3", "MI300"])
@pytest.mark.parametrize("benchmark_params_name", [None, "rtd-pr-c8"])
def test_dfx_writes_both_artifacts_before_quality_gate(
    tmp_path,
    monkeypatch,
    result,
    config,
    failure,
    accuracy_dir_override,
    resource_label,
    benchmark_params_name,
    pytestconfig,
):
    from tests.dfx import conftest as dfx
    from tests.dfx.perf.scripts import run_benchmark as runner
    from vllm_omni.platforms import current_omni_platform

    for option in ("assert_baseline", "require_baseline", "require_duplex_eval_score_floors"):
        if not hasattr(pytestconfig.option, option):
            monkeypatch.setattr(pytestconfig.option, option, False, raising=False)

    dfx_config = _minicpmo_accuracy_guard_dfx_config()
    selected_baseline = select_duplex_eval_baseline(json.loads(_CONFIG_PATH.read_text()), resource_label)
    enforce_score_floors = bool(selected_baseline)
    if benchmark_params_name is not None:
        dfx_config["benchmark_params"][0]["name"] = benchmark_params_name
    result["model_id"] = "/models/MiniCPM-o-4_5"
    monkeypatch.setattr(runner, "BENCHMARK_CONFIGS", [dfx_config])
    monkeypatch.setattr(runner, "get_runtime_resource_label", lambda: resource_label)
    monkeypatch.chdir(tmp_path)
    perf_dir = tmp_path / "perf-results"
    perf_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    if accuracy_dir_override:
        accuracy_dir = tmp_path / "accuracy-results"
        monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(accuracy_dir))
    else:
        accuracy_dir = tmp_path / "tests/e2e/accuracy/omni_duplex_eval/results"
        monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    monkeypatch.setenv("BUILDKITE_BRANCH", "test-branch")
    if failure == "quality":
        result["omni_duplex_eval"]["accuracy"]["pr"]["mean_all_success"] = 0.0
    elif failure == "judge":
        result["omni_duplex_eval"]["accuracy"].update(status="partial", failed=1, errors=["judge failed"])
    elif failure == "publication":
        result["omni_duplex_eval"]["artifact_errors"] = ["Cannot publish duplex metrics: disk full"]
    elif failure == "silence":
        result["duplex_session_metrics"][0] = {
            "client_ttfp_ms": {"count": 0, "mean": None},
        }
    elif failure == "audio_outage":
        for session in result["duplex_session_metrics"]:
            session["client_ttfp_ms"] = {"count": 0, "mean": None}
    elif failure == "boundary":
        result["omni_duplex_eval"]["published_with_unfinished_responses"] = 1
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: failure == "npu_exit")
    returncode = -6 if failure in ("cuda_abort", "npu_exit") else 1 if failure in ("cli", "cli_after_result") else 0

    commands = []

    class BenchmarkProcess:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            if failure != "cli":
                path = (
                    Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
                )
                path.write_text(json.dumps(result))

        def wait(self):
            return returncode

    @dataclass
    class ServerEndpoint:
        host: str = "localhost"
        port: int = 8000
        model: str = "openbmb/MiniCPM-o-4_5"
        judge_base_url: str = "http://localhost:8001"

    monkeypatch.setattr(dfx, "subprocess", SimpleNamespace(Popen=BenchmarkProcess, PIPE=dfx.subprocess.PIPE))
    case = {"test_name": dfx_config["test_name"], "params": dfx_config["benchmark_params"][0]}
    expect_failure = failure and failure not in ("npu_exit", "silence", "boundary")
    if failure == "quality" and not enforce_score_floors:
        expect_failure = False
    if expect_failure:
        message = "benchmark exited with unexpected code" if returncode else ""
        with pytest.raises(AssertionError, match=message):
            runner.test_performance_benchmark(ServerEndpoint(), case, pytestconfig=pytestconfig)
    else:
        runner.test_performance_benchmark(ServerEndpoint(), case, pytestconfig=pytestconfig)

    assert len(commands) == 1
    accuracy_paths = list(accuracy_dir.glob("result_acc_*.json"))
    perf_paths = list(perf_dir.glob("result_*.json"))
    assert len(accuracy_paths) == len(perf_paths) == 1
    assert not list(perf_dir.glob("result_acc_*.json"))
    timestamp = perf_paths[0].stem.rsplit("_", 1)[-1]
    assert accuracy_paths[0].name == f"result_acc_MiniCPM-o-4_5_omni_duplex_eval_{timestamp.replace('-', '_')}.json"
    saved_perf = json.loads(perf_paths[0].read_text())
    saved = json.loads(accuracy_paths[0].read_text())
    assert saved["Hardware"] == saved_perf["Hardware"] == resource_label
    assert saved["model_id"] == (saved_perf.get("model_id") or ServerEndpoint.model)
    assert "model" not in saved
    assert saved["dataset"] == "omni_duplex_eval"
    assert saved["dataset_path"] == config["dataset"]
    assert saved["date"] == (saved_perf.get("date") or timestamp)
    assert saved["test_name"] == dfx_config["test_name"]
    assert saved["name"] == saved_perf.get("name") == benchmark_params_name
    assert saved["num_prompts"] == dfx_config["benchmark_params"][0]["num_prompts"][0] == 66
    assert saved["branch"] == "test-branch"
    assert saved["max_concurrency"] == 8
    assert saved["baseline"] == selected_baseline
    assert saved["benchmark_exit_code"] == returncode
    if failure == "cli":
        assert saved["accuracy"]["status"] == "failed"
    else:
        assert saved["accuracy"] == result["omni_duplex_eval"]["accuracy"]
        assert saved["generation"] == {
            "completed": result["completed"],
            "failed": result["failed"],
            **{k: v for k, v in result["omni_duplex_eval"].items() if k != "accuracy"},
        }


@pytest.mark.parametrize("evaluate", [False, True])
def test_qwen3_record_only_accuracy_publication(tmp_path, monkeypatch, evaluate):
    from tests.dfx import conftest as dfx

    config = json.loads(_QWEN3_DFX.read_text())[0]
    params = next(p for p in config["benchmark_params"] if p["name"] == "c8_accuracy_response_stats")
    assert params["duplex_eval_evaluate"] is True
    assert "duplex_eval_accuracy_config" not in params
    monkeypatch.chdir(tmp_path)
    perf_dir = tmp_path / "perf-results"
    perf_dir.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(perf_dir))
    accuracy_dir = tmp_path / "accuracy"
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(accuracy_dir))
    monkeypatch.setenv("BUILDKITE_BRANCH", "test-branch")
    accuracy = {
        "status": "completed",
        "total": params["num_prompts"][0],
        "evaluated": params["num_prompts"][0],
        "failed": 0,
        "skipped": 0,
        "pr": {"samples": params["num_prompts"][0], "mean_all_success": 0.75},
    }
    summary = {"published": params["num_prompts"][0], "artifact_errors": []}
    if evaluate:
        summary["accuracy"] = accuracy
    payload = {
        "model_id": config["server_params"]["model"],
        "date": "20261119-104553",
        "completed": params["num_prompts"][0],
        "failed": 0,
        "duration": 732.204,
        "mean_ttft_ms": 130.5,
        "mean_audio_rtf": 0.8,
        "duplex_session_metrics": [{"client_ttfp_ms": {"count": 1, "mean": 130.5}}],
        "omni_duplex_eval": summary,
    }
    commands = []

    class BenchmarkProcess:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            path = Path(command[command.index("--result-dir") + 1]) / command[command.index("--result-filename") + 1]
            path.write_text(json.dumps(payload))

        def wait(self):
            return 0

    monkeypatch.setattr(dfx, "subprocess", SimpleNamespace(Popen=BenchmarkProcess, PIPE=dfx.subprocess.PIPE))
    args = [
        "--model",
        config["server_params"]["model"],
        "--dataset-path",
        params["dataset_path"],
        "--max-concurrency",
        str(params["max_concurrency"][0]),
    ]
    if evaluate:
        args.append("--duplex-eval-evaluate")
    saved = dfx.run_benchmark(
        args,
        test_name=config["test_name"],
        flow=params["max_concurrency"][0],
        dataset_name=params["dataset_name"],
        num_prompt=params["num_prompts"][0],
        resource_label="H100",
        num_warmups=params["num_warmups"],
        benchmark_params_name=params["name"],
    )
    expected = {
        **payload,
        "baseline": {},
        "Hardware": "H100",
        "branch": "test-branch",
        "test_name": config["test_name"],
        "name": params["name"],
        "gpu_telemetry": saved["gpu_telemetry"],
    }
    perf_paths = list(perf_dir.glob("result_*.json"))
    assert len(commands) == len(perf_paths) == 1
    assert saved == json.loads(perf_paths[0].read_text()) == expected
    assert not list(perf_dir.glob("result_acc_*.json"))
    if not evaluate:
        assert not accuracy_dir.exists()
        return
    accuracy_paths = list(accuracy_dir.glob("result_acc_*.json"))
    assert len(accuracy_paths) == 1
    published = json.loads(accuracy_paths[0].read_text())
    assert published["accuracy"] == accuracy
    assert published["baseline"] == {}
