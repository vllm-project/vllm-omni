# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Omni compatible implementation of vLLM's startup benchmarking.

Usage: `vllm bench startup <opts> --omni`
"""

import argparse
import json
import multiprocessing
import os
import shutil
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import huggingface_hub
from tqdm import tqdm
from vllm.benchmarks.startup import (
    MetricDesc,
    _compute_metric,
    _metric_to_json,
    _print_phase,
    add_cli_args,
    cold_startup,
)

from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.utils.tracking_parser import TrackingNamespace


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


def run_startup(
    args: TrackingNamespace,
    result_queue: multiprocessing.Queue,
    startup_timing_dir: str | None,
) -> None:
    """Initialize an Omni instance from the passed args and put the end to end
    time in the result queue. This should be run in a subprocess for now.

    The environment variable is scoped to this already-isolated benchmark
    subprocess. Stage-specific directories are passed explicitly by the Omni
    launch path to each worker process; the benchmark frontend never mutates
    the variable while stages are being launched.
    """
    previous_timing_dir = os.environ.get("VLLM_STARTUP_TIMING_DIR")
    if startup_timing_dir is not None:
        os.environ["VLLM_STARTUP_TIMING_DIR"] = startup_timing_dir
    try:
        # Measure total startup time independently from worker-local reports.
        start_time = time.perf_counter()

        omni = Omni.from_cli_args(args)

        total_startup_time = time.perf_counter() - start_time
        omni.close()
        result_queue.put({"total_startup_time": total_startup_time})
    finally:
        if previous_timing_dir is None:
            os.environ.pop("VLLM_STARTUP_TIMING_DIR", None)
        else:
            os.environ["VLLM_STARTUP_TIMING_DIR"] = previous_timing_dir


def run_startup_in_subprocess(args: TrackingNamespace, startup_timing_dir: str | None) -> dict[str, Any]:
    """Create an Omni instance in a subprocess and collect its worker reports."""
    result_queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(target=run_startup, args=(args, result_queue, startup_timing_dir))
    process.start()
    process.join()
    if result_queue.empty():
        raise RuntimeError(f"Startup subprocess failed (exit code {process.exitcode}); see its traceback above")
    result = result_queue.get()
    if startup_timing_dir is not None:
        try:
            from vllm.tracing import startup_timing
        except ImportError as exc:
            raise RuntimeError(
                "Omni startup timing requires a vLLM build containing startup_timing from vLLM #74339"
            ) from exc
        result["startup_timing"] = _summarize_startup_timing(startup_timing_dir, startup_timing)
    return result


def _iteration_timing_dir(root: str | None, phase: str, iteration: int) -> str | None:
    """Return a unique timing root for one benchmark iteration."""
    if root is None:
        return None
    return str(Path(root) / phase / f"iteration-{iteration}")


def _invocation_timing_root(configured_root: str | None) -> tuple[str, bool]:
    """Return a fresh raw-report root and whether the caller owns cleanup."""
    if configured_root is not None:
        return str(Path(configured_root) / f"invocation-{uuid.uuid4().hex}"), False
    return tempfile.mkdtemp(prefix="omni_startup_timing_"), True


def _summarize_startup_timing(startup_timing_dir: str, startup_timing: Any) -> dict[str, float]:
    """Summarize each attributed launch with the upstream collector.

    vLLM's summarizer intentionally scans one report directory. Omni puts that
    directory below ``stage/replica/launch`` so concurrent launches cannot
    collide. Summarize each launch directory separately and retain its
    attribution in the diagnostic metric name. If a launch has multiple ranks,
    the upstream slowest-rank semantics are preserved and the rank set is
    included in the key.
    """
    root = Path(startup_timing_dir)
    launch_dirs: dict[Path, list[Path]] = {}
    for report in root.rglob("*-rank*.json"):
        launch_dirs.setdefault(report.parent, []).append(report)

    samples: defaultdict[str, list[float]] = defaultdict(list)
    for launch_dir, reports in sorted(launch_dirs.items()):
        relative_launch = launch_dir.relative_to(root).as_posix()
        identity = "/".join(part for part in relative_launch.split("/") if not part.startswith("launch-"))
        ranks = sorted({report.stem.rsplit("-rank", 1)[-1] for report in reports})
        rank_label = "+".join(f"rank{rank}" for rank in ranks)
        prefix = f"{identity}/{rank_label}"
        for name, seconds in startup_timing.summarize(launch_dir).items():
            samples[f"{prefix}/{name}"].append(seconds)
    return {name: sum(values) / len(values) for name, values in samples.items()}


def _print_startup_timing(phase: str, rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Print worker-local diagnostics without treating them as E2E latency."""
    names = list(dict.fromkeys(name for row in rows for name in row.get("startup_timing", {})))
    if not names:
        return {}

    values_by_name: defaultdict[str, list[float]] = defaultdict(list)
    runs_by_name: defaultdict[str, set[int]] = defaultdict(set)
    for run_index, row in enumerate(rows):
        for name, value in row.get("startup_timing", {}).items():
            values_by_name[name].append(value)
            runs_by_name[name].add(run_index)

    stats: dict[str, dict[str, float]] = {}
    print(f"\n{phase} STARTUP WORKER TIMING (diagnostic; slowest metric per run):")
    for name in names:
        values = values_by_name[name]
        stats[name] = {
            "avg": sum(values) / len(values),
            "max": max(values),
            "samples": float(len(values)),
            "runs": float(len(runs_by_name[name])),
            "total_runs": float(len(rows)),
        }
        print(f"  {name:<70} {stats[name]['avg']:9.2f} {stats[name]['max']:9.2f} samples={len(values)}/{len(rows)}")
    return stats


class OmniBenchmarkStartupSubcommand(OmniBenchmarkSubcommandBase):
    """The `startup` subcommand for vllm bench."""

    name = "startup"
    help = "Benchmark the cold and warm startup time of vLLM-Omni pipelines."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        add_cli_args(parser)
        parser.add_argument("--deploy-config", type=str, default=None, help="Model specific deploy config override.")
        parser.add_argument(
            "--enable-startup-timing",
            action="store_true",
            help="Collect upstream vLLM #74339 worker-local startup timing diagnostics.",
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

        configured_timing_root = os.environ.get("VLLM_STARTUP_TIMING_DIR")
        timing_enabled = bool(getattr(args, "enable_startup_timing", False) or configured_timing_root)
        timing_root, remove_timing_root = (
            _invocation_timing_root(configured_timing_root) if timing_enabled else (None, False)
        )

        try:
            # Collect cold startup iterations
            print("Measuring cold startup time...\n")
            cold_iterations = []
            for iteration in tqdm(range(args.num_iters_cold), desc="Cold startup iterations"):
                with cold_startup():
                    cold_iterations.append(
                        run_startup_in_subprocess(args, _iteration_timing_dir(timing_root, "cold", iteration))
                    )

            # Warmup for warm startup
            print("\nWarming up for warm startup measurement...\n")
            for iteration in tqdm(range(args.num_iters_warmup), desc="Warmup iterations"):
                run_startup_in_subprocess(args, _iteration_timing_dir(timing_root, "warmup", iteration))

            # Collect warm startup iterations
            print("\nMeasuring warm startup time...\n")
            warm_iterations = []
            for iteration in tqdm(range(args.num_iters_warm), desc="Warm startup iterations"):
                warm_iterations.append(
                    run_startup_in_subprocess(args, _iteration_timing_dir(timing_root, "warm", iteration))
                )

            # Skip phases with no iterations (e.g. --num-iters-warm 0); vLLM's metric helpers need >= 1.
            startup = MetricDesc("total_startup_time", "startup", "Startup time")
            cold_metrics = [_compute_metric("cold", startup, cold_iterations)] if cold_iterations else []
            warm_metrics = [_compute_metric("warm", startup, warm_iterations)] if warm_iterations else []
            all_metrics = cold_metrics + warm_metrics

            # Print E2E metrics and worker-local diagnostics separately.
            print("\n" + "=" * 60)
            print("STARTUP TIME BENCHMARK RESULTS")
            print("=" * 60)
            cold_timing: dict[str, dict[str, float]] = {}
            warm_timing: dict[str, dict[str, float]] = {}
            if cold_metrics:
                _print_phase("COLD STARTUP", cold_metrics)
                if timing_enabled:
                    cold_timing = _print_startup_timing("COLD", cold_iterations)
            if warm_metrics:
                _print_phase("WARM STARTUP", warm_metrics)
                if timing_enabled:
                    warm_timing = _print_startup_timing("WARM", warm_iterations)
            print("=" * 60)

            # Output E2E results and worker-local summaries separately.
            if args.output_json:
                results: dict[str, Any] = {}
                for m in all_metrics:
                    results.update(_metric_to_json(m))
                if timing_enabled and cold_iterations:
                    results["cold_startup_timing"] = cold_timing
                if timing_enabled and warm_iterations:
                    results["warm_startup_timing"] = warm_timing
                with open(args.output_json, "w") as f:
                    json.dump(results, f, indent=4)
        finally:
            if remove_timing_root:
                assert timing_root is not None
                shutil.rmtree(timing_root, ignore_errors=True)
