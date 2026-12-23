# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import faulthandler
import json
import multiprocessing
import os
import signal
import subprocess
import time
from types import SimpleNamespace
from typing import Any

import psutil
import pytest
from huggingface_hub import scan_cache_dir
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.utils import shutdown as shutdown_processes

from tests.helpers.mark import hardware_test
from vllm_omni.config.omni_config import normalize_and_validate_diffusion_engine_ingress_kwargs
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.entrypoints.cli.benchmark import startup
from vllm_omni.entrypoints.omni_base import OmniBase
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


def run_fake_stage(ready, on_sigterm):
    signal.signal(signal.SIGTERM, on_sigterm)
    ready.set()
    while True:
        signal.pause()


def exit_like_a_stage(signum, frame):
    raise SystemExit(128 + signum)


def crash(signum, frame):
    faulthandler.disable()
    os.abort()


def raise_error(signum, frame):
    raise RuntimeError("teardown failed")


def exit_with_zero(signum, frame):
    raise SystemExit(0)


class FakeClient:
    def __init__(self, dead=False):
        self.dead = dead

    def check_health(self):
        if self.dead:
            raise EngineDeadError()


class FakeEngine:
    def __init__(self, clients, alive):
        self.stage_pools = [StagePool(0, clients)]
        self.alive = alive
        self.shutdown_outcome = None

    def is_alive(self):
        return self.alive


class FakeOmni(OmniBase):
    """An ``Omni`` whose engine reports ``engine_outcome`` whatever happens to its stage process."""

    def __init__(self, stage=None, engine_outcome="clean", clients=None, engine_alive=True, on_close=None):
        self.engine = FakeEngine(clients or [FakeClient()], engine_alive)
        self.stage = stage
        self.engine_outcome = engine_outcome
        self.on_close = on_close

    def close(self):
        if self.on_close is not None:
            self.on_close()
        if self.stage is not None:
            shutdown_processes([self.stage], timeout=1.0)
        self.engine.shutdown_outcome = self.engine_outcome


def exit_cleanly(args, result_queue):
    result_queue.put({"total_startup_time": 2.0})
    result_queue.put({"outcome": "clean", "close_time": 0.5})


def crash_during_startup(args, result_queue):
    raise SystemExit(3)


def crash_during_close(args, result_queue):
    result_queue.put({"total_startup_time": 2.0})
    raise SystemExit(3)


def crash_at_exit(args, result_queue):
    exit_cleanly(args, result_queue)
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


def hang_with_a_stage(args, result_queue):
    stage = subprocess.Popen(["sleep", "600"])
    result_queue.put({"total_startup_time": 2.0, "stage_pid": stage.pid})
    time.sleep(600)


def wait_until_gone(pid, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.benchmark
@pytest.mark.core_model
@pytest.mark.cpu
class TestMeasureShutdown:
    @pytest.fixture
    def fork(self, monkeypatch):
        """Use fork so that the fake processes start fast; the benchmark itself uses spawn."""
        context = multiprocessing.get_context("fork")
        monkeypatch.setattr(startup, "multiprocessing", context)
        return context

    @pytest.fixture
    def start_stage(self, fork):
        stages = []

        def start(on_sigterm):
            ready = fork.Event()
            stage = fork.Process(target=run_fake_stage, args=(ready, on_sigterm))
            stage.start()
            stages.append(stage)
            assert ready.wait(timeout=30)
            return stage

        yield start
        for stage in stages:
            stage.kill()
            stage.join()

    @pytest.mark.parametrize(
        ("on_sigterm", "omni_kwargs", "expected"),
        [
            pytest.param(exit_like_a_stage, {}, "clean", id="stage-exit-code"),
            pytest.param(exit_with_zero, {}, "clean", id="exit-zero"),
            pytest.param(signal.SIG_DFL, {}, "clean", id="terminated"),
            pytest.param(crash, {}, "failed", id="stage-aborts"),
            pytest.param(raise_error, {}, "failed", id="stage-raises"),
            pytest.param(signal.SIG_IGN, {}, "killed", id="stage-ignores-sigterm"),
            pytest.param(exit_like_a_stage, {"engine_alive": False}, "failed", id="orchestrator-dead-before-close"),
            pytest.param(exit_like_a_stage, {"clients": [FakeClient(), None]}, "failed", id="replica-evicted"),
            pytest.param(
                exit_like_a_stage, {"clients": [FakeClient(), FakeClient(dead=True)]}, "failed", id="replica-dead"
            ),
            pytest.param(exit_like_a_stage, {"engine_outcome": "deferred"}, "deferred", id="engine-deferred"),
            pytest.param(exit_like_a_stage, {"engine_outcome": "failed"}, "failed", id="engine-failed"),
        ],
    )
    def test_close_outcome(self, start_stage, on_sigterm, omni_kwargs, expected):
        """A shutdown is clean only if the engine says so and every stage process exited normally."""
        result = startup.close_and_time(FakeOmni(start_stage(on_sigterm), **omni_kwargs))

        assert result["outcome"] == expected

    def test_stage_left_running_is_not_clean(self, start_stage):
        start_stage(exit_like_a_stage)
        assert startup.close_and_time(FakeOmni())["outcome"] == "failed"

    def test_startup_and_close_are_timed_separately(self, fork, monkeypatch):
        """The startup time must be sent before ``close()``, because it starts the parent's deadline."""
        events: list[Any] = []

        def close_slowly():
            events.append("close")
            time.sleep(0.4)

        def start(args):
            time.sleep(0.2)
            return FakeOmni(on_close=close_slowly)

        monkeypatch.setattr(startup.Omni, "from_cli_args", start)
        startup.run_startup_and_shutdown(None, SimpleNamespace(put=events.append))

        started, closing, closed = events
        assert started["total_startup_time"] >= 0.2
        assert closing == "close"
        assert closed["outcome"] == "clean"
        assert closed["close_time"] >= 0.4

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            (exit_cleanly, {"outcome": "clean", "close_time": 0.5}),
            (crash_during_close, {"outcome": "failed", "close_time": None}),
            (crash_at_exit, {"outcome": "failed", "close_time": 0.5}),
            (hang_during_close, {"outcome": "timeout", "close_time": None}),
            (hang_at_exit, {"outcome": "timeout", "close_time": 0.5}),
            (defer_and_hang_at_exit, {"outcome": "deferred", "close_time": 30.0}),
        ],
    )
    def test_subprocess_wait_is_bounded(self, fork, monkeypatch, target, expected):
        monkeypatch.setattr(startup, "run_startup_and_shutdown", target)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_and_shutdown_in_subprocess(None)

        assert result == {"total_startup_time": 2.0, "shutdown": expected}
        assert not multiprocessing.active_children()

    def test_timeout_also_kills_stage_processes(self, fork, monkeypatch):
        monkeypatch.setattr(startup, "run_startup_and_shutdown", hang_with_a_stage)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_and_shutdown_in_subprocess(None)

        assert result["shutdown"]["outcome"] == "timeout"
        assert wait_until_gone(result["stage_pid"])

    def test_startup_failure_raises(self, fork, monkeypatch):
        monkeypatch.setattr(startup, "run_startup_and_shutdown", crash_during_startup)
        with pytest.raises(RuntimeError, match="exit code 3"):
            startup.run_startup_and_shutdown_in_subprocess(None)

    @pytest.fixture
    def parse_args(self, tmp_path):
        """Parse a run with 1 cold, 1 warmup and 2 warm iterations."""

        def parse(*extra_args):
            parser = TrackingArgumentParser()
            startup.OmniBenchmarkStartupSubcommand.add_cli_args(parser)
            iters = ["--num-iters-cold", "1", "--num-iters-warmup", "1", "--num-iters-warm", "2"]
            output = str(tmp_path / "startup.json")
            return parser.parse_args(["--model", str(tmp_path), *iters, "--output-json", output, *extra_args])

        return parse

    @pytest.fixture
    def run_bench(self, monkeypatch, parse_args):
        """Run the subcommand with canned iterations for the runner that it should use."""

        def run(runner, iterations, *extra_args):
            iterations = iter(iterations)
            monkeypatch.setattr(startup.multiprocessing, "set_start_method", lambda *args, **kwargs: None)
            for name in ("run_startup_in_subprocess", "run_startup_and_shutdown_in_subprocess"):
                monkeypatch.setattr(startup, name, lambda args, name=name: pytest.fail(f"unexpected {name}"))
            monkeypatch.setattr(startup, runner, lambda args: next(iterations))
            args = parse_args(*extra_args)
            startup.OmniBenchmarkStartupSubcommand.cmd(args)
            assert next(iterations, None) is None
            with open(args.output_json) as f:
                return json.load(f)

        return run

    def test_only_clean_measured_iterations_count(self, run_bench):
        cold = {"outcome": "deferred", "close_time": 30.0}
        warmup = {"outcome": "clean", "close_time": 99.0}
        warm = [{"outcome": "clean", "close_time": 0.5}, {"outcome": "killed", "close_time": 7.0}]
        iterations = [{"total_startup_time": 2.0, "shutdown": shutdown} for shutdown in (cold, warmup, *warm)]

        results = run_bench("run_startup_and_shutdown_in_subprocess", iterations, "--measure-shutdown")

        assert results["cold_shutdowns"] == [cold]
        assert results["warm_shutdowns"] == warm
        assert results["warm_shutdown_times"] == [0.5]
        assert results["avg_warm_shutdown_time"] == 0.5
        assert "cold_shutdown_times" not in results
        assert results["warm_startup_times"] == [2.0, 2.0]

    def test_default_output_is_unchanged(self, run_bench):
        results = run_bench("run_startup_in_subprocess", [{"total_startup_time": 2.0}] * 4)
        assert set(results) == STARTUP_KEYS

    def test_benchmark_flags_do_not_reach_the_stages(self, parse_args):
        overrides = parse_args("--measure-shutdown").get_explicit_kwargs_dict()
        assert overrides["measure_shutdown"] is True

        assert "measure_shutdown" not in normalize_and_validate_diffusion_engine_ingress_kwargs(overrides, stage_id=0)
