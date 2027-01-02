# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Omni compatible implementation of vLLM's startup benchmarking.

Usage: `vllm bench startup <opts> --omni`
"""

import argparse
import contextlib
import json
import multiprocessing
import os
import queue
import signal
import time
from typing import Any, TypedDict

import huggingface_hub
import psutil
from tqdm import tqdm
from vllm.benchmarks.startup import (
    MetricDesc,
    MetricStats,
    _compute_metric,
    _metric_to_json,
    _print_phase,
    add_cli_args,
    cold_startup,
)
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.engine.omni_engine_base import OmniEngineBase
from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.entrypoints.omni_base import OmniBase
from vllm_omni.utils.tracking_parser import TrackingNamespace

SHUTDOWN_TIMEOUT_S = 180.0
LEFTOVER_EXIT_TIMEOUT_S = 5.0
CLEAN_EXIT_CODES = frozenset({0, -signal.SIGTERM, 128 + signal.SIGTERM})


class ShutdownResult(TypedDict):
    """How one iteration's shutdown ended; ``close_time`` is None if ``close()`` did not return normally."""

    outcome: str | None
    close_time: float | None


def run_prestage(args: TrackingNamespace) -> None:
    eager_args = TrackingNamespace(args.unfiltered_ns, args.explicit_keys | {"enforce_eager"})
    eager_args.enforce_eager = True
    Omni.from_cli_args(eager_args).close()


def prestage_in_subprocess(args: TrackingNamespace) -> None:
    """Run an untimed eager Omni init so every remote artifact is fetched before timing.

    NOTE: omni_snapshot_download skips modular checkpoints (e.g. modular diffusers), whose
    components are only fetched during construction, but it would be better to ensure it
    handles all cases and just use that here instead.
    """
    process = multiprocessing.Process(target=run_prestage, args=(args,))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"Pre-download subprocess failed (exit code {process.exitcode})")


def all_replicas_alive(engine: OmniEngineBase) -> bool:
    """Whether the engine and every stage replica are alive, not just one replica per stage."""
    if not engine.is_alive():
        return False
    for pool in engine.stage_pools:
        for client in pool.clients:
            if client is None:
                return False
            try:
                client.check_health()
            except (EngineDeadError, RuntimeError):
                return False
    return True


def close_and_time(omni: OmniBase) -> ShutdownResult:
    """Time ``omni.close()`` and check that the teardown really finished.

    The engine's outcome is not enough, because a stage process can crash or be
    killed without the engine noticing. The child processes are listed before
    closing, since reaped children disappear from ``active_children()``.
    """
    healthy = all_replicas_alive(omni.engine)
    children = multiprocessing.active_children()

    start_time = time.perf_counter()
    omni.close()
    close_time = time.perf_counter() - start_time

    outcome: str | None = omni.engine.shutdown_outcome
    if outcome == "clean":
        leftover = [child for child in children if child.is_alive()]
        for child in leftover:
            child.join(timeout=1.0)
        exit_codes = {child.exitcode for child in children}
        if -signal.SIGKILL in exit_codes:
            outcome = "killed"
        elif leftover or not healthy or not exit_codes <= CLEAN_EXIT_CODES:
            outcome = "failed"
    return {"outcome": outcome, "close_time": close_time}


def run_startup(args: TrackingNamespace, result_queue: multiprocessing.Queue) -> None:
    """Initialize an Omni instance from the passed args, close it, and put the end to end
    time of both in the result queue. This should be run in a subprocess for now.

    The startup time is sent before closing, so that the parent only starts its shutdown
    deadline once startup is done. A ``close()`` that raises is reported before the error
    propagates, because this process may then block at exit on a stage that is still alive.
    """
    # Measure total startup time
    start_time = time.perf_counter()

    omni = Omni.from_cli_args(args)

    total_startup_time = time.perf_counter() - start_time

    # TODO: it would be nice to report compile time metrics here, but this is nontrivial
    # since stages run in separate processes; currently upstream vLLM gets around this with
    # VLLM_ENABLE_V1_MULTIPROCESSING=0 and setting it on the config, but we can't do that very
    # easily here.
    result_queue.put({"total_startup_time": total_startup_time})
    try:
        result_queue.put(close_and_time(omni))
    except Exception:
        result_queue.put({"outcome": "failed", "close_time": None})
        raise


def wait_for_result(
    process: multiprocessing.Process, result_queue: multiprocessing.Queue, timeout: float | None = None
) -> dict[str, Any] | None:
    """Return the next result, or None if the process exits or the timeout expires first.

    Liveness is read before the queue, because a process flushes its queue before it exits.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        alive = process.is_alive()
        try:
            return result_queue.get(timeout=1.0)
        except queue.Empty:
            if not alive or (deadline is not None and time.monotonic() >= deadline):
                return None


def find_descendants(process: multiprocessing.Process) -> list[psutil.Process]:
    """List the processes started by ``process``, directly or not."""
    try:
        return psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def wait_for_exit(processes: list[psutil.Process], timeout: float) -> list[psutil.Process]:
    """Wait for processes to exit, and return those still running when the timeout expires."""
    deadline = time.monotonic() + timeout
    while True:
        running = []
        for process in processes:
            with contextlib.suppress(psutil.NoSuchProcess):
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    running.append(process)
        if not running or time.monotonic() >= deadline:
            return running
        time.sleep(0.05)


def run_startup_in_subprocess(args: TrackingNamespace) -> dict[str, Any]:
    """Create and close an Omni instance in a subprocess and measure both times.

    After startup, the parent waits up to ``SHUTDOWN_TIMEOUT_S`` for ``close()`` and as long again
    for the subprocess to exit. A process that outlives the subprocess makes the shutdown ``failed``.
    Unless the shutdown was clean, the parent then kills whatever is left of the process tree, so that
    the next iteration does not share the device with it.
    """
    result_queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(target=run_startup, args=(args, result_queue))
    process.start()
    result = wait_for_result(process, result_queue)
    if result is None:
        process.join()
        raise RuntimeError(f"Startup subprocess failed (exit code {process.exitcode}); see its traceback above")

    descendants = find_descendants(process)
    shutdown = wait_for_result(process, result_queue, timeout=SHUTDOWN_TIMEOUT_S)
    if shutdown is None:
        shutdown = {"outcome": "timeout" if process.is_alive() else "failed", "close_time": None}
    else:
        process.join(SHUTDOWN_TIMEOUT_S)
        if shutdown["outcome"] == "clean" and process.exitcode != 0:
            shutdown["outcome"] = "timeout" if process.is_alive() else "failed"
    if process.is_alive():
        print(f"Benchmark subprocess {process.pid} did not exit within {SHUTDOWN_TIMEOUT_S:.0f}s; killing it.")
        process.kill()
        process.join()
    if shutdown["outcome"] == "clean" and wait_for_exit(descendants, LEFTOVER_EXIT_TIMEOUT_S):
        shutdown["outcome"] = "failed"
    if shutdown["outcome"] != "clean":
        for descendant in descendants:
            with contextlib.suppress(psutil.NoSuchProcess):
                descendant.kill()
        wait_for_exit(descendants, LEFTOVER_EXIT_TIMEOUT_S)
    return {**result, "shutdown": shutdown}


def summarize_shutdowns(phase: str, iterations: list[dict[str, Any]]) -> tuple[list[MetricStats], dict[str, Any]]:
    """Print a phase's shutdown results; only clean shutdowns count toward the latency."""
    shutdowns = [iteration["shutdown"] for iteration in iterations]
    if not shutdowns:
        return [], {}
    clean = [shutdown for shutdown in shutdowns if shutdown["outcome"] == "clean"]
    metrics = [_compute_metric(phase, MetricDesc("close_time", "shutdown", "Shutdown time"), clean)] if clean else []
    _print_phase(f"{phase.upper()} SHUTDOWN", metrics)
    print(f"Clean shutdowns: {len(clean)}/{len(shutdowns)}")
    for index, shutdown in enumerate(shutdowns):
        if shutdown["outcome"] != "clean":
            print(f"  iteration {index}: {shutdown['outcome']}, close() time: {shutdown['close_time']}")
    return metrics, {f"{phase}_shutdowns": shutdowns}


class OmniBenchmarkStartupSubcommand(OmniBenchmarkSubcommandBase):
    """The `startup` subcommand for vllm bench."""

    name = "startup"
    help = "Benchmark the cold and warm startup time of vLLM-Omni pipelines, and their shutdown time."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        add_cli_args(parser)
        parser.add_argument("--deploy-config", type=str, default=None, help="Model specific deploy config override.")

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        # Omni.from_cli_args needs the explicit-arg tracking; fail here rather than in every subprocess.
        if not isinstance(args, TrackingNamespace):
            raise TypeError(f"expected a TrackingNamespace, got {type(args)}")

        # Set multiprocessing start method to 'spawn' for clean process isolation
        # This ensures each subprocess starts fresh without inheriting state
        multiprocessing.set_start_method("spawn", force=True)

        # Ensure that if it's a remote model, we download it ahead of time;
        # offline means everything must already be local, so there is nothing to download
        if not os.path.exists(args.model) and not huggingface_hub.constants.HF_HUB_OFFLINE:
            print("Model doesn't exist locally; running untimed eager initialization to download.")
            prestage_in_subprocess(args)

        # Collect cold startup iterations
        print("Measuring cold startup time...\n")
        cold_iterations = []
        for _ in tqdm(range(args.num_iters_cold), desc="Cold startup iterations"):
            with cold_startup():
                cold_iterations.append(run_startup_in_subprocess(args))

        # Warmup for warm startup
        print("\nWarming up for warm startup measurement...\n")
        for _ in tqdm(range(args.num_iters_warmup), desc="Warmup iterations"):
            run_startup_in_subprocess(args)

        # Collect warm startup iterations
        print("\nMeasuring warm startup time...\n")
        warm_iterations = []
        for _ in tqdm(range(args.num_iters_warm), desc="Warm startup iterations"):
            warm_iterations.append(run_startup_in_subprocess(args))

        # Skip phases with no iterations (e.g. --num-iters-warm 0); vLLM's metric helpers need >= 1.
        startup = MetricDesc("total_startup_time", "startup", "Startup time")
        cold_metrics = [_compute_metric("cold", startup, cold_iterations)] if cold_iterations else []
        warm_metrics = [_compute_metric("warm", startup, warm_iterations)] if warm_iterations else []
        all_metrics = cold_metrics + warm_metrics

        # Print results
        print("\n" + "=" * 60)
        print("STARTUP TIME BENCHMARK RESULTS")
        print("=" * 60)
        if cold_metrics:
            _print_phase("COLD STARTUP", cold_metrics)
        if warm_metrics:
            _print_phase("WARM STARTUP", warm_metrics)
        shutdown_results: dict[str, Any] = {}
        for phase, iterations in (("cold", cold_iterations), ("warm", warm_iterations)):
            shutdown_metrics, per_iteration = summarize_shutdowns(phase, iterations)
            all_metrics.extend(shutdown_metrics)
            shutdown_results.update(per_iteration)
        print("=" * 60)

        # Output JSON results if specified
        if args.output_json:
            results: dict[str, Any] = {}
            for m in all_metrics:
                results.update(_metric_to_json(m))
            results.update(shutdown_results)
            with open(args.output_json, "w") as f:
                json.dump(results, f, indent=4)
