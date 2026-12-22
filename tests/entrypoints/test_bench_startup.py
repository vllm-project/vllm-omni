# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import multiprocessing
import os
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest
from huggingface_hub import scan_cache_dir

from tests.helpers.mark import hardware_test
from vllm_omni.entrypoints.cli.benchmark import startup
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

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
    """Ensure `vllm bench startup --omni` predownloads, runs end to end, and reports startup and shutdown time."""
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
    offline_iter_cmd = [*build_bench_command(1, 0, 0, output), "--measure-shutdown"]
    subprocess.run(offline_iter_cmd, check=True, timeout=900, env=env_for_bench)

    results = json.loads(output.read_text())
    (startup_time,) = results["cold_startup_times"]
    assert startup_time > 0
    (shutdown,) = results["cold_shutdowns"]
    assert shutdown["outcome"] == "clean"
    assert results["cold_shutdown_times"] == [shutdown["close_time"]]
    # Since we only run once with cold to keep the test lighter, we only have cold metrics here
    actual_keys = list(results.keys())
    expected_keys = [
        "avg_cold_startup_time",
        "cold_startup_times",
        "cold_startup_percentiles",
        "avg_cold_shutdown_time",
        "cold_shutdown_times",
        "cold_shutdown_percentiles",
        "cold_shutdowns",
    ]
    assert actual_keys == expected_keys


STARTUP_KEYS = {
    "avg_cold_startup_time",
    "cold_startup_times",
    "cold_startup_percentiles",
    "avg_warm_startup_time",
    "warm_startup_times",
    "warm_startup_percentiles",
}


def exit_cleanly(args, result_queue):
    result_queue.put({"total_startup_time": 2.0})
    result_queue.put({"outcome": "clean", "close_time": 0.5})


def crash_during_startup(args, result_queue):
    raise SystemExit(3)


def crash_during_close(args, result_queue):
    result_queue.put({"total_startup_time": 2.0})
    raise SystemExit(3)


def hang_during_close(args, result_queue):
    result_queue.put({"total_startup_time": 2.0})
    time.sleep(600)


def hang_at_exit(args, result_queue):
    exit_cleanly(args, result_queue)
    time.sleep(600)


def defer_and_hang_at_exit(args, result_queue):
    result_queue.put({"total_startup_time": 2.0})
    result_queue.put({"outcome": "deferred", "close_time": 30.0})
    time.sleep(600)


@pytest.mark.benchmark
@pytest.mark.core_model
@pytest.mark.cpu
class TestMeasureShutdown:
    @pytest.mark.parametrize(
        ("engine_outcome", "alive", "exitcode", "expected"),
        [
            ("clean", False, -signal.SIGTERM, "clean"),
            ("clean", True, None, "failed"),
            ("clean", False, -signal.SIGKILL, "killed"),
            ("deferred", True, None, "deferred"),
            ("failed", False, 0, "failed"),
        ],
    )
    def test_close_outcome(self, monkeypatch, engine_outcome, alive, exitcode, expected):
        """A shutdown is clean only if the engine says so and every child process is really gone."""
        child = SimpleNamespace(is_alive=lambda: alive, exitcode=exitcode)
        monkeypatch.setattr(startup.multiprocessing, "active_children", lambda: [child])
        engine = SimpleNamespace(shutdown_outcome=None)
        omni = SimpleNamespace(engine=engine, close=lambda: setattr(engine, "shutdown_outcome", engine_outcome))

        result = startup.close_and_time(omni)

        assert result["outcome"] == expected
        assert result["close_time"] >= 0

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            (exit_cleanly, {"outcome": "clean", "close_time": 0.5}),
            (crash_during_close, {"outcome": "failed", "close_time": None}),
            (hang_during_close, {"outcome": "timeout", "close_time": None}),
            (hang_at_exit, {"outcome": "timeout", "close_time": 0.5}),
            (defer_and_hang_at_exit, {"outcome": "deferred", "close_time": 30.0}),
        ],
    )
    def test_subprocess_wait_is_bounded(self, monkeypatch, target, expected):
        # fork keeps the fake targets cheap; the benchmark itself uses spawn.
        monkeypatch.setattr(startup, "multiprocessing", multiprocessing.get_context("fork"))
        monkeypatch.setattr(startup, "run_startup_and_shutdown", target)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_and_shutdown_in_subprocess(None)

        assert result == {"total_startup_time": 2.0, "shutdown": expected}
        assert not multiprocessing.active_children()

    def test_startup_failure_raises(self, monkeypatch):
        monkeypatch.setattr(startup, "multiprocessing", multiprocessing.get_context("fork"))
        monkeypatch.setattr(startup, "run_startup_and_shutdown", crash_during_startup)
        with pytest.raises(RuntimeError, match="exit code 3"):
            startup.run_startup_and_shutdown_in_subprocess(None)

    @pytest.fixture
    def run_bench(self, monkeypatch, tmp_path):
        """Run the subcommand with canned iterations: 1 cold, 1 warmup, then 2 warm."""

        def run(iterations, *extra_args):
            iterations = iter(iterations)
            monkeypatch.setattr(startup.multiprocessing, "set_start_method", lambda *args, **kwargs: None)
            monkeypatch.setattr(startup, "run_startup_in_subprocess", lambda args: next(iterations))
            monkeypatch.setattr(startup, "run_startup_and_shutdown_in_subprocess", lambda args: next(iterations))
            parser = TrackingArgumentParser()
            startup.OmniBenchmarkStartupSubcommand.add_cli_args(parser)
            output = tmp_path / "startup.json"
            argv = [
                "--model",
                str(tmp_path),
                "--num-iters-cold",
                "1",
                "--num-iters-warmup",
                "1",
                "--num-iters-warm",
                "2",
            ]
            args = parser.parse_args([*argv, "--output-json", str(output), *extra_args])
            startup.OmniBenchmarkStartupSubcommand.cmd(args)
            assert next(iterations, None) is None
            return json.loads(output.read_text())

        return run

    def test_only_clean_measured_iterations_count(self, run_bench):
        shutdowns = [
            {"outcome": "deferred", "close_time": 30.0},  # cold
            {"outcome": "clean", "close_time": 99.0},  # warmup
            {"outcome": "clean", "close_time": 0.5},  # warm
            {"outcome": "killed", "close_time": 7.0},  # warm
        ]
        iterations = [{"total_startup_time": 2.0, "shutdown": shutdown} for shutdown in shutdowns]

        results = run_bench(iterations, "--measure-shutdown")

        assert results["cold_shutdowns"] == shutdowns[:1]
        assert results["warm_shutdowns"] == shutdowns[2:]
        assert results["warm_shutdown_times"] == [0.5]
        assert results["avg_warm_shutdown_time"] == 0.5
        # No clean cold shutdown, so there is no cold latency to report.
        assert "cold_shutdown_times" not in results
        assert results["warm_startup_times"] == [2.0, 2.0]

    def test_default_output_is_unchanged(self, run_bench):
        results = run_bench([{"total_startup_time": 2.0}] * 4)
        assert set(results) == STARTUP_KEYS
