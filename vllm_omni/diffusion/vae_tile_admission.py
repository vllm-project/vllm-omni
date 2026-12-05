# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Budget-based stream-count (N) admission for ``VaeTileRunner`` (RFC #10537).

N is never a user option. It is derived once, during Worker-authorized
preparation, from the fixed tile batch size K, the local work shape, the
qualified model/backend cap and the runtime-assigned memory budget::

    N = largest n <= min(qualified_cap, local_work_cap) with M_bound(n) <= budget
    M_bound(n) = shared + sum_s(replica_cost_s(n)) + peak_headroom

This module is device independent: it only does arithmetic on cost records
that a backend measured inside an authorized window. Nothing here allocates,
captures or profiles.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field

# Shared first-iteration cap from the RFC; a backend/model may qualify less.
DEFAULT_QUALIFIED_STREAM_CAP = 4


class VaeTileAdmissionError(RuntimeError):
    """Even N=1 cannot be admitted within the runtime-assigned budget."""

    def __init__(self, message: str, report: AdmissionReport | None = None) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class SignatureCost:
    """Measured resident cost of one execution signature, in bytes.

    ``first_replica_bytes`` is the cost of the first replica; further replicas
    of the same signature cost ``additional_replica_bytes`` each. Allocator
    reserved and allocated bytes are not summed by the caller: the backend
    reports one conservative number per replica, including non-allocator
    allocations.
    """

    first_replica_bytes: int
    additional_replica_bytes: int

    def __post_init__(self) -> None:
        if self.first_replica_bytes < 0 or self.additional_replica_bytes < 0:
            raise ValueError("replica costs must be non-negative")

    def bound(self, replicas: int, *, margin_ratio: float, margin_bytes: int) -> int:
        """Conservative cost of ``replicas`` replicas, margin applied per replica."""
        if replicas <= 0:
            return 0
        raw = self.first_replica_bytes + (replicas - 1) * self.additional_replica_bytes
        return int(raw * (1.0 + margin_ratio)) + replicas * margin_bytes


@dataclass(frozen=True)
class VaeTileBudget:
    """Per-device runner budget assigned by the Worker/runtime.

    ``limit_bytes`` is what the runner may add on top of everything the runtime
    already reserved. ``peak_headroom_bytes`` is held back for downstream
    work (packing, gather receive buffers, merge) and calibration; it is part of
    ``M_bound`` rather than being subtracted from the limit so that reports show
    the full predicted peak.
    """

    limit_bytes: int
    peak_headroom_bytes: int = 0

    def __post_init__(self) -> None:
        if self.limit_bytes < 0 or self.peak_headroom_bytes < 0:
            raise ValueError("budget values must be non-negative")


@dataclass(frozen=True)
class VaeTileCostProfile:
    """Backend-measured costs for one preparation profile (one weight generation)."""

    shared_bytes: int
    signatures: Mapping[Hashable, SignatureCost]
    # Largest stream count the backend qualified for this operation.
    max_streams: int = DEFAULT_QUALIFIED_STREAM_CAP

    def __post_init__(self) -> None:
        if self.shared_bytes < 0:
            raise ValueError("shared_bytes must be non-negative")
        if self.max_streams < 1:
            raise ValueError("max_streams must be >= 1")


@dataclass(frozen=True)
class WorkShape:
    """Local work derived from bounded deployment examples.

    ``units`` maps each packed signature (actual full / tail shape) to the
    largest number of independent execution units one example produced.
    """

    units: Mapping[Hashable, int]

    @property
    def local_work_cap(self) -> int:
        return sum(self.units.values())


@dataclass(frozen=True)
class AdmissionReport:
    """What was selected and why; surfaced through Worker diagnostics."""

    selected_n: int
    qualified_cap: int
    local_work_cap: int
    limit_bytes: int
    peak_headroom_bytes: int
    predicted_peak_bytes: int
    # Predicted peak for every n that was evaluated, so a rejection is explainable.
    predicted_by_n: Mapping[int, int] = field(default_factory=dict)
    # Admitted replicas per signature at selected_n.
    replicas: Mapping[Hashable, int] = field(default_factory=dict)
    limited_by: str = ""
    fallback_reason: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "selected_n": self.selected_n,
            "qualified_cap": self.qualified_cap,
            "local_work_cap": self.local_work_cap,
            "limit_bytes": self.limit_bytes,
            "peak_headroom_bytes": self.peak_headroom_bytes,
            "predicted_peak_bytes": self.predicted_peak_bytes,
            "predicted_by_n": dict(self.predicted_by_n),
            "replicas": {str(k): v for k, v in self.replicas.items()},
            "limited_by": self.limited_by,
            "fallback_reason": self.fallback_reason,
        }


def replica_counts(work: WorkShape, n: int) -> dict[Hashable, int]:
    """Replicas each signature needs at stream count ``n``.

    Full batches need ``min(n, full_batch_count)`` replicas and a separately
    dispatched tail needs one. Because a tail has its own packed shape, this is
    ``min(n, units_s)`` for every signature ``s``. Every resident signature is
    counted, including ones that are idle in a given run.
    """
    return {sig: min(n, units) for sig, units in work.units.items() if units > 0}


def m_bound(
    n: int,
    work: WorkShape,
    profile: VaeTileCostProfile,
    budget: VaeTileBudget,
    *,
    margin_ratio: float,
    margin_bytes: int,
) -> int:
    """Predicted peak ``shared + sum_s(replicas_s(n) * cost_s) + peak_headroom``."""
    total = profile.shared_bytes + budget.peak_headroom_bytes
    for sig, replicas in replica_counts(work, n).items():
        cost = profile.signatures[sig]
        total += cost.bound(replicas, margin_ratio=margin_ratio, margin_bytes=margin_bytes)
    return total


def select_streams(
    work: WorkShape,
    profile: VaeTileCostProfile,
    budget: VaeTileBudget,
    *,
    concurrent_safe: bool,
    qualified_cap: int | None = None,
    margin_ratio: float = 0.10,
    margin_bytes: int = 64 * 1024 * 1024,
) -> AdmissionReport:
    """Derive N for one preparation profile, or raise if N=1 is not admissible.

    * ``concurrent_safe=False`` (or a missing/unqualified cost record for any
      signature) pins the qualified cap to 1: no automatic multi-stream.
    * A signature without a cost record never enables N>1 and is reported as a
      fallback reason; N=1 then needs no replica accounting beyond ``shared``.
    * If N=1 does not fit, admission fails. N is never clamped to 1 silently.
    """
    cap = profile.max_streams if qualified_cap is None else min(profile.max_streams, qualified_cap)
    cap = max(1, cap)
    reasons: list[str] = []
    if not concurrent_safe:
        cap = 1
        reasons.append("concurrent_safe not declared")
    missing = [sig for sig in work.units if sig not in profile.signatures]
    if missing:
        cap = 1
        reasons.append(f"missing cost for {len(missing)} signature(s)")

    local_cap = max(1, work.local_work_cap)
    upper = min(cap, local_cap)
    limited_by = "qualified_cap" if cap <= local_cap else "local_work"

    if missing:
        # Costs are unknown, so a replica budget cannot be evaluated. N=1 is
        # the pre-existing sequential baseline; report why nothing more runs.
        predicted = profile.shared_bytes + budget.peak_headroom_bytes
        if predicted > budget.limit_bytes:
            raise VaeTileAdmissionError(
                f"N=1 does not fit: shared {profile.shared_bytes} + headroom "
                f"{budget.peak_headroom_bytes} exceeds budget {budget.limit_bytes}"
            )
        return AdmissionReport(
            selected_n=1,
            qualified_cap=cap,
            local_work_cap=local_cap,
            limit_bytes=budget.limit_bytes,
            peak_headroom_bytes=budget.peak_headroom_bytes,
            predicted_peak_bytes=predicted,
            predicted_by_n={1: predicted},
            replicas={},
            limited_by="missing_cost",
            fallback_reason="; ".join(reasons),
        )

    predicted_by_n: dict[int, int] = {}
    selected = 0
    for n in range(upper, 0, -1):
        peak = m_bound(n, work, profile, budget, margin_ratio=margin_ratio, margin_bytes=margin_bytes)
        predicted_by_n[n] = peak
        if peak <= budget.limit_bytes:
            selected = n
            break

    if selected == 0:
        report = AdmissionReport(
            selected_n=0,
            qualified_cap=cap,
            local_work_cap=local_cap,
            limit_bytes=budget.limit_bytes,
            peak_headroom_bytes=budget.peak_headroom_bytes,
            predicted_peak_bytes=predicted_by_n[1],
            predicted_by_n=predicted_by_n,
            limited_by="memory",
            fallback_reason="N=1 exceeds budget",
        )
        raise VaeTileAdmissionError(
            f"N=1 cannot be admitted: predicted peak {predicted_by_n[1]} bytes "
            f"exceeds budget {budget.limit_bytes} bytes",
            report,
        )

    if selected < upper:
        limited_by = "memory"
    return AdmissionReport(
        selected_n=selected,
        qualified_cap=cap,
        local_work_cap=local_cap,
        limit_bytes=budget.limit_bytes,
        peak_headroom_bytes=budget.peak_headroom_bytes,
        predicted_peak_bytes=predicted_by_n[selected],
        predicted_by_n=predicted_by_n,
        replicas=replica_counts(work, selected),
        limited_by=limited_by,
        fallback_reason="; ".join(reasons) or None,
    )
