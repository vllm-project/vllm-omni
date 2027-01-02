# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Regression direction and 10% baseline tolerance for perf runners."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.dfx.conftest import (
    PerformanceBaselineRegressionError,
    assert_baseline_within_tolerance,
    metric_lower_is_better,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_all_configured_baseline_metrics_have_a_direction() -> None:
    metric_names: set[str] = set()
    for config_path in sorted(Path(__file__).parent.glob("*.json")):
        configs = json.loads(config_path.read_text(encoding="utf-8"))
        for config in configs:
            for params in config.get("benchmark_params", []):
                for bucket in params.get("baseline", {}).values():
                    metric_names.update(bucket)
    assert metric_names, "No configured baseline metrics found"
    for name in sorted(metric_names):
        assert isinstance(metric_lower_is_better(name), bool), name


def test_unknown_metric_direction_is_rejected() -> None:
    with pytest.raises(ValueError, match="no regression direction"):
        metric_lower_is_better("custom_score")


def test_conflicting_metric_direction_is_rejected() -> None:
    with pytest.raises(ValueError, match="both"):
        metric_lower_is_better("latency_throughput")


@pytest.mark.parametrize("hardware", ["H100", "910B", "910B4"])
def test_exact_10_percent_boundary_passes(hardware: str) -> None:
    measured = {
        "request_throughput": 0.9,
        "mean_e2el_ms": 110.0,
        "mean_video_ttfc_ms": 110.0,
        "mean_video_steady_interval_ms": 110.0,
        "p95_video_steady_interval_ms": 110.0,
        "min_video_fps": 0.9,
    }
    baseline = {
        hardware: {
            "request_throughput": 1.0,
            "mean_e2el_ms": 100.0,
            "mean_video_ttfc_ms": 100.0,
            "mean_video_steady_interval_ms": 100.0,
            "p95_video_steady_interval_ms": 100.0,
            "min_video_fps": 1.0,
        },
        "A2": {"request_throughput": 2.0},
    }
    assert_baseline_within_tolerance(measured, baseline, hardware)


@pytest.mark.parametrize("metric", ["request_throughput", "min_video_fps"])
@pytest.mark.parametrize("hardware,bucket", [("H100", "H100"), ("910B", "A2"), ("910B4", "A2")])
def test_throughput_drop_beyond_10_percent_fails(metric: str, hardware: str, bucket: str) -> None:
    measured = {"Hardware": hardware, metric: 0.89}
    baseline = {bucket: {metric: 1.0}}
    assert_baseline_within_tolerance({metric: 1.1}, baseline, hardware)
    assert_baseline_within_tolerance({metric: 0.91}, baseline, hardware)
    with pytest.raises(AssertionError, match="below baseline 1.0"):
        assert_baseline_within_tolerance(measured, baseline, hardware)
    assert measured == {"Hardware": hardware, metric: 0.89}


@pytest.mark.parametrize(
    "metric", ["latency_mean", "mean_video_ttfc_ms", "mean_video_steady_interval_ms", "p95_video_steady_interval_ms"]
)
def test_latency_increase_beyond_10_percent_fails_and_improvement_passes(metric: str) -> None:
    baseline = {"A3": {metric: 10.0, "peak_memory_mb_mean": 1000.0}}
    assert_baseline_within_tolerance(
        {metric: 8.0, "peak_memory_mb_mean": 900.0},
        baseline,
        "A3",
    )
    with pytest.raises(AssertionError, match=metric):
        assert_baseline_within_tolerance(
            {metric: 11.01, "peak_memory_mb_mean": 1000.0},
            baseline,
            "A3",
        )


@pytest.mark.parametrize(
    "hardware,bucket", [("B200", "H100"), (None, "H100"), ("", "H100"), ("910B", "H100"), ("910B4", "A3")]
)
def test_unmatched_hardware_warns_and_skips(
    hardware: str | None, bucket: str, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = {bucket: {"throughput_qps": 1.0}}
    assert_baseline_within_tolerance({"throughput_qps": 0.01}, baseline, hardware)
    output = capsys.readouterr().out
    assert "[baseline-check] WARNING SKIP: No matching baseline" in output
    assert repr(hardware) in output
    assert f"available hardware: ['{bucket}']" in output
    assert any(
        record.levelname == "WARNING" and "[baseline-check] SKIP: No matching baseline" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("baseline", [None, {}])
def test_empty_baseline_warns_and_skips(
    baseline: dict[str, object] | None, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    assert_baseline_within_tolerance({}, baseline, "H100")
    assert "[baseline-check] WARNING SKIP: No matching baseline" in capsys.readouterr().out
    assert any(
        record.levelname == "WARNING" and "available hardware: []" in record.message for record in caplog.records
    )


def test_missing_nonfinite_negative_and_unresolved_baselines_fail() -> None:
    with pytest.raises(AssertionError, match="not a finite number"):
        assert_baseline_within_tolerance({"mean_ttft_ms": math.nan}, {"H100": {"mean_ttft_ms": 10.0}}, "H100")
    with pytest.raises(AssertionError, match="not a finite number"):
        assert_baseline_within_tolerance({}, {"H100": {"mean_ttft_ms": 10.0}}, "H100")
    with pytest.raises(AssertionError, match="negative baseline"):
        assert_baseline_within_tolerance({"mean_ttft_ms": 1.0}, {"H100": {"mean_ttft_ms": -1.0}}, "H100")
    with pytest.raises(AssertionError, match="sweep list"):
        assert_baseline_within_tolerance({"mean_ttft_ms": 1.0}, {"H100": {"mean_ttft_ms": [1.0, 2.0]}}, "H100")


@pytest.mark.parametrize("metric", ["mean_e2el_ms", "request_throughput"])
def test_negative_measurement_is_rejected(metric: str) -> None:
    with pytest.raises(AssertionError, match="negative measured value"):
        assert_baseline_within_tolerance({metric: -5.0}, {"H100": {metric: 100.0}}, "H100")


def test_zero_baseline_rejects_only_the_bad_direction() -> None:
    assert_baseline_within_tolerance({"mean_e2el_ms": 0.0}, {"H100": {"mean_e2el_ms": 0.0}}, "H100")
    with pytest.raises(AssertionError, match="mean_e2el_ms"):
        assert_baseline_within_tolerance({"mean_e2el_ms": 0.1}, {"H100": {"mean_e2el_ms": 0.0}}, "H100")
    assert_baseline_within_tolerance({"request_throughput": 0.0}, {"H100": {"request_throughput": 0.0}}, "H100")
    with pytest.raises(AssertionError, match="request_throughput"):
        assert_baseline_within_tolerance(
            {"request_throughput": -0.1},
            {"H100": {"request_throughput": 0.0}},
            "H100",
        )


@pytest.mark.parametrize(
    "label,hardware,ttfp,throughput,failed",
    [
        ("H100", "H100", 120.0, 9.0, set()),
        ("H100", "H100", 120.01, 9.0, {"median_audio_ttfp_ms"}),
        ("H100", "H100", 120.0, 8.99, {"request_throughput"}),
        ("H100", "A3", 110.0, 9.0, set()),
        ("H100", "A3", 110.01, 9.0, {"median_audio_ttfp_ms"}),
        ("A3", "910", 120.0, 9.0, set()),
    ],
)
def test_metric_tolerance_covers_only_its_metric_and_hardware(
    label: str, hardware: str, ttfp: float, throughput: float, failed: set[str]
) -> None:
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    metrics = {"median_audio_ttfp_ms": 100.0, "request_throughput": 10.0}
    result = {
        "completed": 1,
        "Hardware": hardware,
        "median_audio_ttfp_ms": ttfp,
        "request_throughput": throughput,
        "baseline": {"H100": metrics, "A3": metrics},
    }
    params = {"baseline_metric_tolerance": {label: {"median_audio_ttfp_ms": 0.2}}}
    if not failed:
        assert_result(result, params, 1, check_baseline=True)
        return
    with pytest.raises(PerformanceBaselineRegressionError) as caught:
        assert_result(result, params, 1, check_baseline=True)
    assert caught.value.failed_metrics == failed and caught.value.is_threshold_regression


@pytest.mark.parametrize(
    "override,match",
    [
        ({"mean_ttfp_ms": 0.2}, "no H100 baseline"),
        *(({"mean_ttft_ms": value}, "finite number in") for value in (-0.1, 1, True, "0.2", None, math.nan)),
    ],
)
def test_invalid_metric_tolerance_is_rejected(override: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        assert_baseline_within_tolerance(
            {"mean_ttft_ms": 1.0}, {"H100": {"mean_ttft_ms": 1.0}}, "H100", metric_tolerance={"H100": override}
        )


def test_configured_metric_tolerances_match_a_baseline() -> None:
    for config_path in sorted(Path(__file__).parent.glob("*.json")):
        for config in json.loads(config_path.read_text(encoding="utf-8")):
            for params in config.get("benchmark_params", []):
                for hardware, override in params.get("baseline_metric_tolerance", {}).items():
                    assert override.keys() <= params["baseline"][hardware].keys(), (config["test_name"], hardware)


def test_omni_assert_result_uses_resolved_baseline_only_when_enabled() -> None:
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = {
        "completed": 1,
        "Hardware": "H100",
        "request_throughput": 0.7,
        "baseline": {"H100": {"request_throughput": 1.0}},
    }
    # The config still holds the whole sweep. The gate must use the resolved scalar.
    params = {"baseline": {"H100": {"request_throughput": [1.0, 9.0]}}}
    assert_result(result, params, 1)
    with pytest.raises(AssertionError, match="request_throughput"):
        assert_result(result, params, 1, check_baseline=True)
    result.pop("baseline")
    assert_result(result, params, 1, check_baseline=True)


def test_omni_assert_result_finishes_nonbaseline_validation_before_reporting_regression() -> None:
    from tests.dfx.conftest import PerformanceBaselineRegressionError
    from tests.dfx.perf.scripts.run_benchmark import assert_result

    result = {
        "completed": 1,
        "Hardware": "H100",
        "request_throughput": 0.7,
        "baseline": {"H100": {"request_throughput": 1.0}},
    }
    params = {"expected_duplex_audio_turns_per_session": 2}
    with pytest.raises(AssertionError, match="Duplex session metrics are missing"):
        assert_result(result, params, 1, check_baseline=True)

    result["duplex_session_metrics"] = [{"audio_turn_count": 2}]
    with pytest.raises(PerformanceBaselineRegressionError, match="request_throughput"):
        assert_result(result, params, 1, check_baseline=True)


def test_customvoice_throughput_keeps_the_default_ttfp_tolerance() -> None:
    configs = json.loads((Path(__file__).parent / "test_tts.json").read_text(encoding="utf-8"))
    customvoice = next(config for config in configs if config["test_name"] == "test_qwen3_tts_customvoice")
    throughput = next(entry for entry in customvoice["benchmark_params"] if entry["eval_phase"] == "throughput")
    assert 64 in throughput["max_concurrency"] and "baseline_metric_tolerance" not in throughput
