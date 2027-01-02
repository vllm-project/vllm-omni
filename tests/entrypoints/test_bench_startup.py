# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import faulthandler
import json
import multiprocessing
import os
import queue
import resource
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
    offline_iter_cmd = build_bench_command(1, 0, 0, output)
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


def exit_slowly(signum, frame):
    time.sleep(0.3)
    raise SystemExit(128 + signum)


def crash(signum, frame):
    faulthandler.disable()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.abort()


def raise_error(signum, frame):
    raise RuntimeError("teardown failed")


def exit_with_zero(signum, frame):
    raise SystemExit(0)


class FakeClient:
    def __init__(self, health_error=None):
        self.health_error = health_error

    def check_health(self):
        if self.health_error is not None:
            raise self.health_error


class FakeEngine:
    def __init__(self, stages, alive):
        self.stage_pools = [StagePool(stage_id, clients) for stage_id, clients in enumerate(stages)]
        self.alive = alive
        self.shutdown_outcome = None

    def is_alive(self):
        return self.alive


class FakeOmni(OmniBase):
    def __init__(self, stage=None, engine_outcome="clean", stages=None, engine_alive=True, on_close=None):
        self.engine = FakeEngine(stages or [[FakeClient()]], engine_alive)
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


def start_slowly(args, result_queue):
    time.sleep(2.5)
    exit_cleanly(args, result_queue)


def exit_cleanly_with_a_worker(args, result_queue):
    worker = subprocess.Popen(["sleep", str(args.worker_lifetime)])
    result_queue.put({"total_startup_time": 2.0, "worker_pid": worker.pid})
    time.sleep(1.0)
    result_queue.put({"outcome": "clean", "close_time": 0.5})


def crash_with_a_stage(args, result_queue):
    stage = subprocess.Popen(["sh", "-c", "sleep 600 & wait"])
    while not (workers := psutil.Process(stage.pid).children()):
        time.sleep(0.05)
    result_queue.put({"total_startup_time": 2.0, "stage_pid": stage.pid, "worker_pid": workers[0].pid})
    time.sleep(1.0)
    os._exit(3)


def raise_during_close():
    raise RuntimeError("close failed")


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
class TestShutdownTiming:
    @pytest.fixture
    def fork(self, monkeypatch):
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
            pytest.param(exit_like_a_stage, {"stages": [[FakeClient(), None]]}, "failed", id="replica-evicted"),
            pytest.param(
                exit_like_a_stage,
                {"stages": [[FakeClient()], [FakeClient(), FakeClient(EngineDeadError())]]},
                "failed",
                id="replica-dead-in-second-stage",
            ),
            pytest.param(
                exit_like_a_stage,
                {"stages": [[FakeClient(RuntimeError("DiffusionExecutor is closed."))]]},
                "failed",
                id="executor-closed",
            ),
            pytest.param(exit_like_a_stage, {"engine_outcome": "deferred"}, "deferred", id="engine-deferred"),
            pytest.param(exit_like_a_stage, {"engine_outcome": "failed"}, "failed", id="engine-failed"),
            pytest.param(signal.SIG_IGN, {"engine_outcome": "deferred"}, "deferred", id="engine-deferred-and-killed"),
        ],
    )
    def test_close_outcome(self, start_stage, on_sigterm, omni_kwargs, expected):
        result = startup.close_and_time(FakeOmni(start_stage(on_sigterm), **omni_kwargs))

        assert result["outcome"] == expected

    def test_stage_left_running_is_not_clean(self, start_stage):
        start_stage(exit_like_a_stage)
        assert startup.close_and_time(FakeOmni())["outcome"] == "failed"

    def test_stage_that_exits_after_close_is_not_clean(self, start_stage):
        stage = start_stage(exit_slowly)
        assert startup.close_and_time(FakeOmni(on_close=stage.terminate))["outcome"] == "failed"
        assert stage.exitcode == 128 + signal.SIGTERM

    def test_startup_and_close_are_timed_separately(self, fork, monkeypatch):
        events: list[Any] = []

        def close_slowly():
            events.append("close")
            time.sleep(0.4)

        def start(args):
            time.sleep(0.2)
            return FakeOmni(on_close=close_slowly)

        monkeypatch.setattr(startup.Omni, "from_cli_args", start)
        startup.run_startup(None, SimpleNamespace(put=events.append))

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
        monkeypatch.setattr(startup, "run_startup", target)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_in_subprocess(None)

        assert result == {"total_startup_time": 2.0, "shutdown": expected}
        assert not multiprocessing.active_children()

    def test_timeout_also_kills_stage_processes(self, fork, monkeypatch):
        monkeypatch.setattr(startup, "run_startup", hang_with_a_stage)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_in_subprocess(None)

        assert result["shutdown"]["outcome"] == "timeout"
        assert wait_until_gone(result["stage_pid"])

    def test_close_error_with_live_stage_is_a_failure(self, fork, monkeypatch):
        def start(args):
            fork.Process(target=time.sleep, args=(600,)).start()
            return FakeOmni(on_close=raise_during_close)

        monkeypatch.setattr(startup.Omni, "from_cli_args", start)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_in_subprocess(None)

        assert result["shutdown"] == {"outcome": "failed", "close_time": None}

    @pytest.mark.parametrize(("worker_lifetime", "expected"), [(600, "failed"), (1.5, "clean")])
    def test_worker_that_outlives_the_benchmark_is_not_clean(self, fork, monkeypatch, worker_lifetime, expected):
        monkeypatch.setattr(startup, "run_startup", exit_cleanly_with_a_worker)
        monkeypatch.setattr(startup, "LEFTOVER_EXIT_TIMEOUT_S", 3.0)

        result = startup.run_startup_in_subprocess(SimpleNamespace(worker_lifetime=worker_lifetime))

        assert result["shutdown"] == {"outcome": expected, "close_time": 0.5}
        assert wait_until_gone(result["worker_pid"])

    def test_startup_may_take_longer_than_the_shutdown_timeout(self, fork, monkeypatch):
        monkeypatch.setattr(startup, "run_startup", start_slowly)
        monkeypatch.setattr(startup, "SHUTDOWN_TIMEOUT_S", 1.0)

        result = startup.run_startup_in_subprocess(None)

        assert result == {"total_startup_time": 2.0, "shutdown": {"outcome": "clean", "close_time": 0.5}}

    def test_stage_that_outlives_a_crashed_benchmark_is_killed(self, fork, monkeypatch):
        monkeypatch.setattr(startup, "run_startup", crash_with_a_stage)

        result = startup.run_startup_in_subprocess(None)

        assert result["shutdown"] == {"outcome": "failed", "close_time": None}
        assert wait_until_gone(result["stage_pid"])
        assert wait_until_gone(result["worker_pid"])

    def test_result_flushed_just_before_exit_is_not_lost(self, mocker):
        process = mocker.Mock()
        process.is_alive.return_value = True
        result_queue = mocker.Mock()

        def get(timeout):
            if process.is_alive.return_value:
                process.is_alive.return_value = False
                raise queue.Empty
            return {"total_startup_time": 2.0}

        result_queue.get.side_effect = get
        assert startup.wait_for_result(process, result_queue) == {"total_startup_time": 2.0}

    def test_startup_failure_raises(self, fork, monkeypatch):
        monkeypatch.setattr(startup, "run_startup", crash_during_startup)
        with pytest.raises(RuntimeError, match="exit code 3"):
            startup.run_startup_in_subprocess(None)

    @pytest.fixture
    def run_bench(self, monkeypatch, tmp_path):
        def run(iterations):
            iterations = iter(iterations)
            monkeypatch.setattr(startup.multiprocessing, "set_start_method", lambda *args, **kwargs: None)
            monkeypatch.setattr(startup, "run_startup_in_subprocess", lambda args: next(iterations))
            parser = TrackingArgumentParser()
            startup.OmniBenchmarkStartupSubcommand.add_cli_args(parser)
            output = tmp_path / "startup.json"
            iters = ["--num-iters-cold", "1", "--num-iters-warmup", "1", "--num-iters-warm", "2"]
            args = parser.parse_args(["--model", str(tmp_path), *iters, "--output-json", str(output)])
            startup.OmniBenchmarkStartupSubcommand.cmd(args)
            assert next(iterations, None) is None
            return json.loads(output.read_text())

        return run

    def test_only_clean_measured_iterations_count(self, run_bench, capsys):
        cold = {"outcome": "deferred", "close_time": 30.0}
        warmup = {"outcome": "clean", "close_time": 99.0}
        warm = [{"outcome": "clean", "close_time": 0.5}, {"outcome": "killed", "close_time": 7.0}]
        iterations = [{"total_startup_time": 2.0, "shutdown": shutdown} for shutdown in (cold, warmup, *warm)]

        results = run_bench(iterations)

        assert results["cold_shutdowns"] == [cold]
        assert results["warm_shutdowns"] == warm
        assert results["warm_shutdown_times"] == [0.5]
        assert results["avg_warm_shutdown_time"] == 0.5
        assert [key for key in results if "cold_shutdown" in key] == ["cold_shutdowns"]
        output = capsys.readouterr().out
        assert "Clean shutdowns: 0/1\n  iteration 0: deferred, close() time: 30.0" in output
        assert "Clean shutdowns: 1/2\n  iteration 1: killed, close() time: 7.0" in output

    def test_startup_results_do_not_depend_on_the_shutdown(self, run_bench):
        outcomes = ("failed", "clean", "clean", "timeout")
        iterations: list[dict[str, Any]] = [
            {"total_startup_time": float(index), "shutdown": {"outcome": outcome, "close_time": None}}
            for index, outcome in enumerate(outcomes, start=1)
        ]
        iterations[2]["shutdown"]["close_time"] = 0.5

        results = run_bench(iterations)

        assert STARTUP_KEYS <= set(results)
        assert results["cold_startup_times"] == [1.0]
        assert results["warm_startup_times"] == [3.0, 4.0]
        assert results["avg_warm_startup_time"] == 3.5
