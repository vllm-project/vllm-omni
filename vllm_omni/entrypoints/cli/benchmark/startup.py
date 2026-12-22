# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Omni compatible implementation of vLLM's startup benchmarking.

Usage: `vllm bench startup <opts> --omni`
"""

import argparse
import json
import multiprocessing
import os
import queue
import signal
import time
from typing import Any

import huggingface_hub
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
from vllm.utils.system_utils import kill_process_tree

from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.entrypoints.omni_base import OmniBase
from vllm_omni.utils.tracking_parser import TrackingNamespace

# With --measure-shutdown, how long the parent waits after startup for close() to return,
# and then for the subprocess to exit, before killing its process tree.
SHUTDOWN_TIMEOUT_S = 180.0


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


def run_startup(args: TrackingNamespace, result_queue: multiprocessing.Queue) -> None:
    """Initialize an Omni instance from the passed args and put the end to end
    time in the result queue. This should be run in a subprocess for now.
    """
    # Measure total startup time
    start_time = time.perf_counter()

    omni = Omni.from_cli_args(args)

    total_startup_time = time.perf_counter() - start_time
    omni.close()

    # TODO: it would be nice to report compile time metrics here, but this is nontrivial
    # since stages run in separate processes; currently upstream vLLM gets around this with
    # VLLM_ENABLE_V1_MULTIPROCESSING=0 and setting it on the config, but we can't do that very
    # easily here.
    result_queue.put({"total_startup_time": total_startup_time})


def run_startup_in_subprocess(args: TrackingNamespace) -> dict[str, float]:
    """Create an Omni instance in a subprocess and measure startup time."""
    result_queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(target=run_startup, args=(args, result_queue))
    process.start()
    process.join()
    if result_queue.empty():
        raise RuntimeError(f"Startup subprocess failed (exit code {process.exitcode}); see its traceback above")
    return result_queue.get()


def close_and_time(omni: OmniBase) -> dict[str, Any]:
    """Time ``omni.close()`` and report whether the teardown really finished."""
    # Hold the Process objects so their exit codes stay readable once they are reaped.
    children = multiprocessing.active_children()

    start_time = time.perf_counter()
    omni.close()
    close_time = time.perf_counter() - start_time

    outcome: str | None = omni.engine.shutdown_outcome
    if outcome == "clean":
        if any(child.is_alive() for child in children):
            outcome = "failed"
        elif any(child.exitcode == -signal.SIGKILL for child in children):
            outcome = "killed"
    return {"outcome": outcome, "close_time": close_time}


def run_startup_and_shutdown(args: TrackingNamespace, result_queue: multiprocessing.Queue) -> None:
    """Like ``run_startup``, but also time the shutdown.

    The startup time is sent before closing, so that the parent only starts its shutdown
    deadline once startup is done.
    """
    start_time = time.perf_counter()
    omni = Omni.from_cli_args(args)
    result_queue.put({"total_startup_time": time.perf_counter() - start_time})
    result_queue.put(close_and_time(omni))


def wait_for_result(
    process: multiprocessing.Process, result_queue: multiprocessing.Queue, timeout: float | None = None
) -> dict[str, Any] | None:
    """Return the next result, or None if the process exits or the timeout expires first."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        # Read liveness first: a process flushes its queue before it exits.
        alive = process.is_alive()
        try:
            return result_queue.get(timeout=1.0)
        except queue.Empty:
            if not alive or (deadline is not None and time.monotonic() >= deadline):
                return None


def run_startup_and_shutdown_in_subprocess(args: TrackingNamespace) -> dict[str, Any]:
    """Create and close an Omni instance in a subprocess, with a bounded wait for the shutdown."""
    result_queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(target=run_startup_and_shutdown, args=(args, result_queue))
    process.start()
    result = wait_for_result(process, result_queue)
    if result is None:
        process.join()
        raise RuntimeError(f"Startup subprocess failed (exit code {process.exitcode}); see its traceback above")

    shutdown = wait_for_result(process, result_queue, timeout=SHUTDOWN_TIMEOUT_S)
    if shutdown is None:
        # close() raised or never returned, so there is no close time to report.
        shutdown = {"outcome": "timeout" if process.is_alive() else "failed", "close_time": None}
    else:
        process.join(SHUTDOWN_TIMEOUT_S)
        if process.is_alive() and shutdown["outcome"] == "clean":
            shutdown["outcome"] = "timeout"
    if process.is_alive():
        print(f"Benchmark subprocess {process.pid} did not exit within {SHUTDOWN_TIMEOUT_S:.0f}s; killing it.")
        kill_process_tree(process.pid)
        process.join()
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
    help = "Benchmark the cold and warm startup time of vLLM-Omni pipelines."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        add_cli_args(parser)
        parser.add_argument("--deploy-config", type=str, default=None, help="Model specific deploy config override.")
        parser.add_argument(
            "--measure-shutdown",
            action="store_true",
            help="Also time Omni.close() in every measured iteration. Only shutdowns that finish cleanly count "
            "toward the shutdown latency; the others are reported with their outcome.",
        )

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

        run_iteration = run_startup_and_shutdown_in_subprocess if args.measure_shutdown else run_startup_in_subprocess

        # Collect cold startup iterations
        print("Measuring cold startup time...\n")
        cold_iterations = []
        for _ in tqdm(range(args.num_iters_cold), desc="Cold startup iterations"):
            with cold_startup():
                cold_iterations.append(run_iteration(args))

        # Warmup for warm startup
        print("\nWarming up for warm startup measurement...\n")
        for _ in tqdm(range(args.num_iters_warmup), desc="Warmup iterations"):
            run_iteration(args)

        # Collect warm startup iterations
        print("\nMeasuring warm startup time...\n")
        warm_iterations = []
        for _ in tqdm(range(args.num_iters_warm), desc="Warm startup iterations"):
            warm_iterations.append(run_iteration(args))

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
        if args.measure_shutdown:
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
