# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from huggingface_hub import scan_cache_dir

from tests.helpers.mark import hardware_test
from vllm_omni.entrypoints.cli.benchmark.startup import (
    _invocation_timing_root,
    _iteration_timing_dir,
    _print_startup_timing,
    _summarize_startup_timing,
)

MODEL = "akshan-main/tiny-ernie-image-modular-pipe"


def build_bench_command(num_iters_cold, num_iters_warmup, num_iters_warm, output):
    return [
        "vllm",
        "bench",
        "startup",
        "--omni",
        "--model",
        MODEL,
        "--enforce-eager",
        "--num-iters-cold",
        str(num_iters_cold),
        "--num-iters-warmup",
        str(num_iters_warmup),
        "--num-iters-warm",
        str(num_iters_warm),
        "--output-json",
        str(output),
    ]


@pytest.mark.benchmark
@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "L4", "rocm": "MI325"})
def test_bench_startup_omni(tmp_path):
    """Ensure `vllm bench startup --omni` predownloads, runs end to end, and reports startup time."""
    output = tmp_path / "startup.json"
    hf_cache = tmp_path / "hf_cache"

    env_for_download = {**os.environ, "HF_HUB_CACHE": str(hf_cache), "HF_HUB_OFFLINE": "0"}
    no_iter_cmd = build_bench_command(0, 0, 0, output)
    subprocess.run(no_iter_cmd, check=True, timeout=900, env=env_for_download)
    # Ensure that we have the model in our HF cache even though we ran no iterations
    cached_repos = {repo.repo_id for repo in scan_cache_dir(hf_cache).repos}
    assert MODEL in cached_repos

    # Since we already prefetched the model, we should now be able to run a real iteration offline
    env_for_bench = {**env_for_download, "HF_HUB_OFFLINE": "1"}
    offline_iter_cmd = build_bench_command(1, 0, 0, output)
    subprocess.run(offline_iter_cmd, check=True, timeout=900, env=env_for_bench)

    results = json.loads(output.read_text())
    (startup_time,) = results["cold_startup_times"]
    assert startup_time > 0
    # Since we only run once with cold to keep the test lighter, we only have cold metrics here
    actual_keys = list(results.keys())
    expected_keys = [
        "avg_cold_startup_time",
        "cold_startup_times",
        "cold_startup_percentiles",
        "cold_startup_timing",
    ]
    assert actual_keys == expected_keys


@pytest.mark.core_model
@pytest.mark.cpu
def test_iteration_timing_dir_isolated_by_phase_and_run(tmp_path):
    root = str(tmp_path / "timing")

    assert _iteration_timing_dir(root, "cold", 0) == f"{root}/cold/iteration-0"
    assert _iteration_timing_dir(root, "cold", 1) != _iteration_timing_dir(root, "warm", 1)


@pytest.mark.core_model
@pytest.mark.cpu
def test_configured_timing_root_gets_a_unique_invocation_directory(tmp_path):
    first, first_owned = _invocation_timing_root(str(tmp_path / "timing"))
    second, second_owned = _invocation_timing_root(str(tmp_path / "timing"))

    assert first != second
    assert first.startswith(str(tmp_path / "timing" / "invocation-"))
    assert second.startswith(str(tmp_path / "timing" / "invocation-"))
    assert not first_owned
    assert not second_owned


@pytest.mark.core_model
@pytest.mark.cpu
def test_worker_timing_summary_is_diagnostic_only(capsys):
    rows = [
        {
            "total_startup_time": 3.0,
            "startup_timing": {"stage-0/replica-0/Load model": 2.0},
        },
        {
            "total_startup_time": 4.0,
            "startup_timing": {"stage-1/replica-0/Load model": 3.0},
        },
    ]

    result = _print_startup_timing("COLD", rows)

    assert result == {
        "stage-0/replica-0/Load model": {"avg": 2.0, "max": 2.0, "samples": 1.0, "runs": 1.0, "total_runs": 2.0},
        "stage-1/replica-0/Load model": {"avg": 3.0, "max": 3.0, "samples": 1.0, "runs": 1.0, "total_runs": 2.0},
    }
    assert "diagnostic" in capsys.readouterr().out


@pytest.mark.core_model
@pytest.mark.cpu
def test_worker_timing_summary_discovers_attributed_launches(tmp_path):
    root = tmp_path / "timing"
    for launch_id in ("a", "b"):
        launch = root / "stage-0" / "replica-0" / f"launch-{launch_id}"
        launch.mkdir(parents=True)
        report = {
            "host": "test-host",
            "pid": 1,
            "rank": 0,
            "process_start": 9.0,
            "written_at": 12.0,
            "flashinfer_log": None,
            "phases": [{"name": "Load model", "start": 10.0, "seconds": 10.0}],
            "events": [],
        }
        (launch / "test-host-1-rank0.json").write_text(json.dumps(report))

    startup_timing = SimpleNamespace(summarize=lambda _launch_dir: {"Load model": 10.0, "before first phase": 1.0})

    summary = _summarize_startup_timing(str(root), startup_timing)

    assert summary["stage-0/replica-0/rank0/Load model"] == 10.0
    assert summary["stage-0/replica-0/rank0/before first phase"] == 1.0


@pytest.mark.core_model
@pytest.mark.cpu
def test_worker_timing_summary_averages_repeated_stable_identity(tmp_path):
    root = tmp_path / "timing"
    values = {"a": 10.0, "b": 20.0}
    for launch_id, value in values.items():
        launch = root / "stage-0" / "replica-0" / f"launch-{launch_id}"
        launch.mkdir(parents=True)
        (launch / "test-host-1-rank0.json").write_text(json.dumps({"rank": 0}))

    startup_timing = SimpleNamespace(summarize=lambda launch_dir: {"Load model": values[launch_dir.name[-1]]})

    summary = _summarize_startup_timing(str(root), startup_timing)

    assert summary["stage-0/replica-0/rank0/Load model"] == 15.0


@pytest.mark.core_model
@pytest.mark.cpu
def test_worker_timing_summary_aggregates_launches_without_zero_fill(capsys):
    rows = [
        {"startup_timing": {"stage-0/replica-0/rank0/Load model": 10.0}},
        {"startup_timing": {}},
    ]

    result = _print_startup_timing("COLD", rows)

    assert result["stage-0/replica-0/rank0/Load model"] == {
        "avg": 10.0,
        "max": 10.0,
        "samples": 1.0,
        "runs": 1.0,
        "total_runs": 2.0,
    }
    assert "samples=1/2" in capsys.readouterr().out
