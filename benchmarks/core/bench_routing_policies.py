# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic scheduling benchmark for replica routing policies."""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from vllm_omni.distributed.omni_coordinator.load_balancer import (
    LeastQueueLengthBalancer,
    LeastWorkBalancer,
    Task,
    estimate_task_cost,
)
from vllm_omni.distributed.omni_coordinator.messages import ReplicaInfo, ReplicaStatus


@dataclass(frozen=True)
class SyntheticSamplingParams:
    num_inference_steps: int
    height: int
    width: int
    num_outputs_per_prompt: int = 1
    num_frames: int = 1


@dataclass(frozen=True)
class SyntheticRequest:
    request_id: str
    arrival_seconds: float
    sampling_params: SyntheticSamplingParams


@dataclass(frozen=True)
class PolicyMetrics:
    policy: str
    makespan_seconds: float
    throughput_rps: float
    p50_latency_seconds: float
    p95_latency_seconds: float


@dataclass(frozen=True)
class ScenarioMetrics:
    seed: int
    replicas: int
    arrival: str
    arrival_rate: float
    heavy_fraction: float
    policies: tuple[PolicyMetrics, ...]


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _build_workload(
    *,
    count: int,
    seed: int,
    arrival: str,
    arrival_rate: float,
    heavy_fraction: float,
    light_size: int,
    heavy_size: int,
    light_steps: int,
    heavy_steps: int,
) -> tuple[SyntheticRequest, ...]:
    rng = random.Random(seed)
    arrivals = [0.0] * count
    if arrival == "poisson":
        current = 0.0
        for index in range(count):
            arrivals[index] = current
            current += rng.expovariate(arrival_rate)
    requests: list[SyntheticRequest] = []
    for index in range(count):
        heavy = rng.random() < heavy_fraction
        size = heavy_size if heavy else light_size
        steps = heavy_steps if heavy else light_steps
        requests.append(
            SyntheticRequest(
                request_id=f"request-{index:04d}",
                arrival_seconds=arrivals[index],
                sampling_params=SyntheticSamplingParams(
                    num_inference_steps=steps,
                    height=size,
                    width=size,
                ),
            )
        )
    return tuple(requests)


def _simulate(
    requests: tuple[SyntheticRequest, ...],
    *,
    replicas: int,
    policy: str,
    seed: int,
) -> PolicyMetrics:
    random.seed(seed)
    balancer = LeastWorkBalancer() if policy == "least-work" else LeastQueueLengthBalancer()
    available = [0.0] * replicas
    active: list[list[tuple[str, float]]] = [[] for _ in range(replicas)]
    latencies: list[float] = []

    for request in requests:
        for replica_id in range(replicas):
            remaining: list[tuple[str, float]] = []
            for request_id, finish in active[replica_id]:
                if finish <= request.arrival_seconds:
                    balancer.release(request_id)
                else:
                    remaining.append((request_id, finish))
            active[replica_id] = remaining

        infos = [
            ReplicaInfo(
                input_addr=f"replica-{replica_id}",
                output_addr=f"replica-{replica_id}",
                stage_id=0,
                status=ReplicaStatus.UP,
                queue_length=len(active[replica_id]),
                last_heartbeat=0.0,
                registered_at=0.0,
            )
            for replica_id in range(replicas)
        ]
        task = Task(request_id=request.request_id, sampling_params=request.sampling_params)
        selected = balancer.select(task, infos)
        cost = estimate_task_cost(task)
        start = max(request.arrival_seconds, available[selected])
        finish = start + cost
        available[selected] = finish
        active[selected].append((request.request_id, finish))
        latencies.append(finish - request.arrival_seconds)

    makespan = max(available)
    return PolicyMetrics(
        policy=policy,
        makespan_seconds=makespan,
        throughput_rps=len(requests) / makespan,
        p50_latency_seconds=_percentile(latencies, 0.50),
        p95_latency_seconds=_percentile(latencies, 0.95),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-requests", type=int, default=192)
    parser.add_argument("--replicas", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--arrivals", choices=["burst", "poisson"], nargs="+", default=["burst", "poisson"])
    parser.add_argument("--arrival-rate", type=float, default=2.0)
    parser.add_argument("--heavy-fraction", type=float, default=0.25)
    parser.add_argument("--light-size", type=int, default=512)
    parser.add_argument("--heavy-size", type=int, default=768)
    parser.add_argument("--light-steps", type=int, default=10)
    parser.add_argument("--heavy-steps", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.num_requests <= 0 or min(args.replicas) <= 0:
        parser.error("num-requests and replica counts must be positive")
    if not 0 <= args.heavy_fraction <= 1:
        parser.error("heavy-fraction must be between 0 and 1")
    if min(args.light_size, args.heavy_size, args.light_steps, args.heavy_steps) <= 0:
        parser.error("sizes and steps must be positive")
    if args.arrival_rate <= 0:
        parser.error("arrival-rate must be positive")
    if min(args.seeds) < 0:
        parser.error("seeds must be nonnegative")
    return args


def main() -> None:
    args = _parse_args()
    scenarios: list[ScenarioMetrics] = []
    for seed in args.seeds:
        for arrival in args.arrivals:
            requests = _build_workload(
                count=args.num_requests,
                seed=seed,
                arrival=arrival,
                arrival_rate=args.arrival_rate,
                heavy_fraction=args.heavy_fraction,
                light_size=args.light_size,
                heavy_size=args.heavy_size,
                light_steps=args.light_steps,
                heavy_steps=args.heavy_steps,
            )
            for replicas in args.replicas:
                scenarios.append(
                    ScenarioMetrics(
                        seed=seed,
                        replicas=replicas,
                        arrival=arrival,
                        arrival_rate=args.arrival_rate,
                        heavy_fraction=args.heavy_fraction,
                        policies=tuple(
                            _simulate(requests, replicas=replicas, policy=policy, seed=seed)
                            for policy in ("least-queue-length", "least-work")
                        ),
                    )
                )

    payload = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "config": {
            "num_requests": args.num_requests,
            "replicas": args.replicas,
            "arrivals": args.arrivals,
            "arrival_rate": args.arrival_rate,
            "heavy_fraction": args.heavy_fraction,
            "light_size": args.light_size,
            "heavy_size": args.heavy_size,
            "light_steps": args.light_steps,
            "heavy_steps": args.heavy_steps,
            "seeds": args.seeds,
        },
        "scenarios": [asdict(scenario) for scenario in scenarios],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
