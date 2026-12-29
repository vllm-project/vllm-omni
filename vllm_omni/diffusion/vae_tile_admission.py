# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream VAE batch selection. All sizes are in bytes."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

BatchSize = int | Literal["auto"]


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


def check_probe_budget(budget: VaeTileBudget, ratio: float, margin: int) -> None:
    if not math.isfinite(ratio) or ratio < 0 or not math.isfinite(margin) or margin < 0:
        raise ValueError("VAE tile margins must be finite and non-negative")
    required = budget.peak_headroom_bytes + margin
    if budget.limit_bytes <= required:
        raise VaeTileAdmissionError(
            "Insufficient headroom for a VAE tile probe",
            AdmissionReport({}, budget.limit_bytes, budget.peak_headroom_bytes, required, limited_by="memory"),
        )


def select_vae_tile_batch_size(
    count: int, requested: BatchSize, *, estimate: Callable[[int], bool], probe: Callable[[int], bool | None]
) -> int:
    """Only a full-batch OOM (None) bounds larger probes. Tail costs can be non-monotonic."""
    if requested != "auto":
        size = min(requested, count)
        return size if estimate(size) and probe(size) else 0

    best = 0
    start = upper = count
    while best < upper:
        for size in range(start, upper + 1):
            fits = estimate(size) and probe(size)
            if fits is None:
                upper = start - 1
                break
            if fits:
                best = size
                break
        else:
            upper = start - 1
            start = upper
            continue
        start = (best + upper + 1) // 2
    return best


def batch_extents(lengths: set[int], k: int) -> set[int]:
    """All real packed batch sizes, including tails across the prepared examples."""
    return {k} | {length % k for length in lengths if length % k}


def select_batch_sizes(
    counts: Mapping[Hashable, set[int]],
    measure: Callable[[Hashable, int], SignatureCost | None],
    requested: BatchSize,
    budget: VaeTileBudget,
    signature: Callable[[Hashable, int], Hashable] | None,
    ratio: float,
    margin: int,
) -> AdmissionReport:
    """Reserve later groups at one tile. A recovered probe OOM returns None."""
    costs: dict[tuple[Hashable, int], SignatureCost] = {}
    for key in counts:
        cost = measure(key, 1)
        if cost is None:
            raise VaeTileAdmissionError("Out of memory profiling a single VAE tile")
        costs[key, 1] = cost
    sizes = dict.fromkeys(counts, 1)
    fixed = budget.peak_headroom_bytes + sum(max(ns) * costs[key, 1].output_bytes for key, ns in counts.items())

    def bound() -> tuple[int, int]:
        graphs: dict[Hashable, int] = {}
        staging = eager = 0
        full = {signature(key, k) for key, k in sizes.items()} if signature else set()
        for key, lengths in counts.items():
            for n in batch_extents(lengths, sizes[key]):
                cost = costs.get((key, n))
                scale = 1 if cost is not None else n
                cost = cost or costs[key, 1]
                peak = int(cost.peak_bytes * scale * (1 + ratio)) + margin
                if signature and (sig := signature(key, n)) in full:
                    graphs[sig] = max(graphs.get(sig, 0), peak)
                    staging = max(staging, cost.staging_bytes * scale)
                else:
                    eager = max(eager, peak)
        headroom = fixed + max(staging, eager)
        return sum(graphs.values()) + headroom, headroom

    limited = False
    for key, lengths in counts.items():

        def estimate(k: int, key=key) -> bool:
            sizes[key] = k
            return bound()[0] <= budget.limit_bytes

        def probe(k: int, key=key, lengths=lengths) -> bool | None:
            for n in sorted(batch_extents(lengths, k), reverse=True):
                if (key, n) in costs:
                    continue
                measured = measure(key, n)
                if measured is None:
                    return None if n == k else False
                costs[key, n] = measured
                if bound()[0] > budget.limit_bytes:
                    return False
            return True

        selected = select_vae_tile_batch_size(max(lengths), requested, estimate=estimate, probe=probe)
        if selected == 0:
            peak, _ = bound()
            raise VaeTileAdmissionError(
                f"No admissible tile batch within budget {budget.limit_bytes}",
                AdmissionReport({}, budget.limit_bytes, budget.peak_headroom_bytes, peak, limited_by="memory"),
            )
        sizes[key] = selected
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
