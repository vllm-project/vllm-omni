# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure the native coordinator's list-backed chunk queue processing on CPU.

To compare revisions, run this script with PYTHONPATH pointing to each checkout.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from collections import deque
from dataclasses import dataclass

from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator


@dataclass(eq=False, slots=True)
class BenchmarkRequest:
    # Like vLLM requests, these compare by identity during list.remove().
    request_id: str
    external_req_id: str
    status: RequestStatus = RequestStatus.RUNNING


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-sizes", type=int, nargs="+", default=[4, 128, 512, 2048, 8192])
    parser.add_argument(
        "--ready-fraction", type=float, default=0.5, help="Fraction of requests with ready chunks (default: 0.5)"
    )
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.ready_fraction <= 1:
        parser.error("--ready-fraction must be between 0 and 1")
    if min(args.queue_sizes) < 1 or min(args.samples, args.iterations) < 1 or args.warmups < 0:
        parser.error("queue sizes, samples, and iterations must be positive, and warmups must be nonnegative")
    return args


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def prepare_run(size: int, ready_fraction: float) -> tuple[OmniSchedulingCoordinator, list[BenchmarkRequest], set[str]]:
    requests = [
        BenchmarkRequest(
            request_id=f"request-{index}",
            external_req_id=f"request-{index}",
        )
        for index in range(size)
    ]
    ready_count = round(size * ready_fraction)
    # Space the selected ready requests evenly across the queue.
    ready_ids = {
        request.request_id
        for index, request in enumerate(requests)
        if index * ready_count // size != (index + 1) * ready_count // size
    }
    coordinator = OmniSchedulingCoordinator(scheduler_max_num_seqs=size, stage_id=1, async_chunk=True)
    return coordinator, requests, ready_ids


def run(
    coordinator: OmniSchedulingCoordinator,
    running: list[BenchmarkRequest],
    ready_ids: set[str],
) -> None:
    coordinator.process_pending_chunks(deque(), running, ready_ids, set())


def main() -> None:
    args = parse_args()
    print(f"python={platform.python_version()}")
    print(f"platform={platform.platform()}")
    print(f"cpu={cpu_model()}")
    print(f"cpus={os.cpu_count()}")
    print(f"ready_fraction={args.ready_fraction:g}")
    print(f"warmups={args.warmups} samples={args.samples} iterations={args.iterations}")
    print("size,mean_ms,median_ms,stdev_ms,min_ms,max_ms")

    for size in args.queue_sizes:
        for _ in range(args.warmups):
            run(*prepare_run(size, args.ready_fraction))

        samples_ns: list[float] = []
        for _ in range(args.samples):
            prepared_runs = [prepare_run(size, args.ready_fraction) for _ in range(args.iterations)]
            started = time.perf_counter_ns()
            for prepared_run in prepared_runs:
                run(*prepared_run)
            samples_ns.append((time.perf_counter_ns() - started) / args.iterations)

        samples_ms = [sample / 1_000_000 for sample in samples_ns]
        stdev_ms = statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0
        print(
            f"{size},{statistics.mean(samples_ms):.4f},{statistics.median(samples_ms):.4f},"
            f"{stdev_ms:.4f},{min(samples_ms):.4f},{max(samples_ms):.4f}"
        )


if __name__ == "__main__":
    main()
