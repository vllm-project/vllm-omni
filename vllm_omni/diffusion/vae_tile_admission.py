# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream VAE batch selection. All sizes are in bytes."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

BatchSize = int | Literal["auto"]


def parse_batch_size(value: object) -> BatchSize:
    if value == "auto":
        return "auto"
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer or 'auto' for VAE tile batch size")
    return value


@dataclass(frozen=True)
class VaeTileBudget:
    limit_bytes: int
    peak_headroom_bytes: int = 0

    def __post_init__(self):
        if min(self.limit_bytes, self.peak_headroom_bytes) < 0:
            raise ValueError("VAE memory budget cannot be negative")


@dataclass(frozen=True)
class SignatureCost:
    peak_bytes: int
    output_bytes: int
    staging_bytes: int = 0

    def __post_init__(self):
        if min(self.peak_bytes, self.output_bytes, self.staging_bytes) < 0:
            raise ValueError("VAE costs cannot be negative")


@dataclass(frozen=True)
class AdmissionReport:
    batch_sizes: Mapping[Hashable, int]
    limit_bytes: int
    peak_headroom_bytes: int
    predicted_peak_bytes: int
    capture_headroom_bytes: int = 0
    measured_peak_bytes: int = 0
    limited_by: str = "work"

    @property
    def budget_charge_bytes(self) -> int:
        return max(self.predicted_peak_bytes, self.measured_peak_bytes)

    def as_dict(self) -> dict[str, Any]:
        return {**vars(self), "batch_sizes": {str(k): v for k, v in self.batch_sizes.items()}}


class VaeTileAdmissionError(RuntimeError):
    def __init__(self, message: str, report: AdmissionReport | None = None):
        super().__init__(message)
        self.report = report


def check_probe_budget(budget: VaeTileBudget, margin: int) -> None:
    required = budget.peak_headroom_bytes + margin
    if budget.limit_bytes <= required:
        raise VaeTileAdmissionError(
            "Insufficient headroom for a VAE tile probe",
            AdmissionReport({}, budget.limit_bytes, budget.peak_headroom_bytes, required, limited_by="memory"),
        )


def select_k(count: int, *, budget: int, estimate: Callable[[int], int], requested: BatchSize) -> int:
    """Search only feasible candidates. Include non-power-of-two groups and actual tails."""
    upper = count if requested == "auto" else min(requested, count)
    for k in range(upper, 0, -1):
        if estimate(k) <= budget:
            return k
        if requested != "auto":
            break
    return 0


def batch_extents(lengths: set[int], k: int) -> set[int]:
    """All real packed batch sizes, including tails across the prepared examples."""
    return {k} | {length % k for length in lengths if length % k}


def plan_batches(
    counts: Mapping[Hashable, set[int]],
    measure: Callable[[Hashable, int], SignatureCost],
    requested: BatchSize,
    budget: VaeTileBudget,
    graph: bool,
    ratio: float,
    margin: int,
) -> AdmissionReport:
    """Reserve remaining groups at K=1. Validate proposals using measured costs.

    A singleton estimate screens large allocations before any larger probe.
    A nonlinear measured peak can reduce auto K further. No OOM-driven search.
    """
    check_probe_budget(budget, margin)
    costs = {(key, 1): measure(key, 1) for key in counts}
    sizes = dict.fromkeys(counts, 1)
    fixed = budget.peak_headroom_bytes + sum(max(ns) * costs[key, 1].output_bytes for key, ns in counts.items())

    def bound() -> tuple[int, int]:
        peaks = []
        staging = 0
        for key, lengths in counts.items():
            for n in batch_extents(lengths, sizes[key]):
                cost = costs.get((key, n))
                scale = 1 if cost is not None else n
                cost = cost or costs[key, 1]
                peaks.append(int(cost.peak_bytes * scale * (1 + ratio)) + margin)
                staging = max(staging, cost.staging_bytes * scale)
        return fixed + (sum(peaks) + staging if graph else max(peaks)), fixed + staging

    limited = False
    for key, lengths in counts.items():

        def candidate(k: int, key=key, lengths=lengths) -> int:
            sizes[key] = k
            peak, _ = bound()
            if peak <= budget.limit_bytes:
                for n in batch_extents(lengths, k):
                    if (key, n) not in costs:
                        costs[key, n] = measure(key, n)
                peak, _ = bound()
            return peak

        selected = select_k(max(lengths), budget=budget.limit_bytes, estimate=candidate, requested=requested)
        if selected == 0:
            peak, _ = bound()
            raise VaeTileAdmissionError(
                f"Tile peak {peak} exceeds budget {budget.limit_bytes}",
                AdmissionReport({}, budget.limit_bytes, budget.peak_headroom_bytes, peak, limited_by="memory"),
            )
        limited |= requested == "auto" and selected < max(lengths)
    peak, headroom = bound()
    return AdmissionReport(
        sizes,
        budget.limit_bytes,
        budget.peak_headroom_bytes,
        peak,
        headroom,
        limited_by="memory" if limited else "work",
    )
