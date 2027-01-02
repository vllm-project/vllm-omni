# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-request records and robot-side summary metrics (pure, no I/O)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PERCENTILES = (50, 90, 99)


@dataclass
class RequestRecord:
    """One timed request of one robot.

    ``step`` is the request's index within its episode (session), ``kind`` is
    ``"infer"`` or ``"reset"``, and ``t_send`` is in seconds since the timed
    phase started.
    """

    robot: int
    episode: int
    step: int
    kind: str
    t_send: float
    latency_s: float
    stall_s: float = 0.0
    error: str | None = None
    action_shape: list[Any] | None = None


def _latency_stats(values_s: Sequence[float]) -> dict[str, float | None]:
    """Count, mean, max and percentiles in milliseconds; ``None`` when empty."""
    if not values_s:
        return {"count": 0, "mean_ms": None, "max_ms": None, **{f"p{p}_ms": None for p in PERCENTILES}}
    arr = np.asarray(values_s, dtype=np.float64) * 1000.0
    stats: dict[str, float | None] = {"count": int(arr.size), "mean_ms": float(arr.mean()), "max_ms": float(arr.max())}
    for p in PERCENTILES:
        stats[f"p{p}_ms"] = float(np.percentile(arr, p))
    return stats


def summarize(
    records: Iterable[RequestRecord],
    *,
    num_robots: int,
    slo_s: float | None = None,
    spike_factor: float = 3.0,
) -> dict[str, Any]:
    """Aggregate one run (one robot count).

    - ``latency``: all successful inferences; ``first_step`` and
      ``steady_state`` split off the first request of each session, which may
      pay for session setup (prefill, cache allocation).
    - ``slo``: share of inferences slower than ``slo_s``.
    - ``stall``: per robot, time with no action to execute divided by the
      robot's timed span (first send to last reply), over every inference
      attempt, failed ones included. Latency statistics use successful ones.
    - ``latency_by_step``: mean latency per request index within an episode,
      to show whether a growing session makes later steps slower.
    - ``latency_spikes``: steady-state inferences slower than ``spike_factor``
      times the steady-state median. With a stateful policy, a spike can mean
      the server evicted the session and rebuilt it.
    """
    records = list(records)
    infers = [r for r in records if r.kind == "infer" and r.error is None]
    resets = [r for r in records if r.kind == "reset" and r.error is None]
    errors = [r for r in records if r.error is not None]

    summary: dict[str, Any] = {
        "num_robots": num_robots,
        "num_requests": len(infers),
        "num_errors": len(errors),
        "num_resets": len(resets),
    }
    if errors:
        counts: dict[str, int] = defaultdict(int)
        for r in errors:
            counts[str(r.error)] += 1
        summary["errors"] = dict(counts)
    attempts = [r for r in records if r.kind == "infer"]
    if attempts:
        per_robot: dict[int, list[RequestRecord]] = defaultdict(list)
        for r in attempts:
            per_robot[r.robot].append(r)
        robot_rows = []
        for robot, rows in sorted(per_robot.items()):
            span = max(r.t_send + r.latency_s for r in rows) - min(r.t_send for r in rows)
            stall = sum(r.stall_s for r in rows)
            ok = _latency_stats([r.latency_s for r in rows if r.error is None])
            robot_rows.append(
                {
                    "robot": robot,
                    "requests": ok["count"],
                    "p50_ms": ok["p50_ms"],
                    "p99_ms": ok["p99_ms"],
                    "stall_s": stall,
                    "stall_fraction": stall / span if span > 0 else 0.0,
                }
            )
        summary["per_robot"] = robot_rows
        fractions = [row["stall_fraction"] for row in robot_rows]
        summary["stall"] = {
            "total_s": float(sum(r.stall_s for r in attempts)),
            "mean_fraction": float(np.mean(fractions)),
            "max_fraction": float(np.max(fractions)),
        }

    if not infers:
        summary["latency"] = _latency_stats([])
        return summary

    start = min(r.t_send for r in infers)
    end = max(r.t_send + r.latency_s for r in infers)
    duration = max(end - start, 1e-9)
    summary["duration_s"] = duration
    summary["throughput_rps"] = len(infers) / duration

    latencies = [r.latency_s for r in infers]
    summary["latency"] = _latency_stats(latencies)
    first = [r.latency_s for r in infers if r.step == 0]
    steady = [r.latency_s for r in infers if r.step > 0]
    summary["first_step"] = _latency_stats(first)
    summary["steady_state"] = _latency_stats(steady)
    summary["reset"] = _latency_stats([r.latency_s for r in resets])

    if slo_s is not None:
        misses = sum(1 for r in infers if r.latency_s > slo_s)
        summary["slo"] = {"slo_ms": slo_s * 1000.0, "misses": misses, "miss_rate": misses / len(infers)}

    by_step: dict[int, list[float]] = defaultdict(list)
    for r in infers:
        by_step[r.step].append(r.latency_s)
    summary["latency_by_step"] = [
        {"step": step, "count": len(values), "mean_ms": float(np.mean(values)) * 1000.0}
        for step, values in sorted(by_step.items())
    ]

    if steady:
        threshold = spike_factor * float(np.median(steady))
        spikes = [r for r in infers if r.step > 0 and r.latency_s > threshold]
        summary["latency_spikes"] = {
            "threshold_ms": threshold * 1000.0,
            "count": len(spikes),
            "robots": sorted({r.robot for r in spikes}),
        }
    return summary


def meets_slo(summary: dict[str, Any], max_miss_rate: float) -> bool:
    """A run meets the SLO when it had no errors and few enough misses."""
    slo = summary.get("slo")
    if slo is None or summary.get("num_errors", 0) > 0 or summary.get("num_requests", 0) == 0:
        return False
    return slo["miss_rate"] <= max_miss_rate


def capacity(summaries: Sequence[dict[str, Any]], max_miss_rate: float) -> int | None:
    """Largest robot count that meets the SLO, counting up from the smallest
    and stopping at the first count that fails. ``None`` if the smallest fails
    or no SLO was set."""
    best = None
    for summary in sorted(summaries, key=lambda s: s["num_robots"]):
        if not meets_slo(summary, max_miss_rate):
            break
        best = summary["num_robots"]
    return best


def format_table(summaries: Sequence[dict[str, Any]]) -> str:
    """One line per robot count, for the terminal."""
    header = (
        f"{'robots':>6} {'req/s':>8} {'p50 ms':>9} {'p99 ms':>9} {'first p50':>10} "
        f"{'stall %':>8} {'slo miss %':>10} {'errors':>6}"
    )
    lines = [header, "-" * len(header)]

    def fmt(value: float | None, scale: float = 1.0) -> str:
        return "-" if value is None else f"{value * scale:.1f}"

    for s in sorted(summaries, key=lambda s: s["num_robots"]):
        latency = s.get("latency", {})
        slo = s.get("slo")
        lines.append(
            f"{s['num_robots']:>6} {fmt(s.get('throughput_rps')):>8} {fmt(latency.get('p50_ms')):>9} "
            f"{fmt(latency.get('p99_ms')):>9} {fmt(s.get('first_step', {}).get('p50_ms')):>10} "
            f"{fmt(s.get('stall', {}).get('mean_fraction'), 100):>8} "
            f"{fmt(slo['miss_rate'] if slo else None, 100):>10} {s.get('num_errors', 0):>6}"
        )
    return "\n".join(lines)
