# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Explicit FA3 calibration profiles and CPU-only fitting/validation.

No universal FA3 tile table: tile/occupancy/split dispatch must be observed for
the installed kernel. A profile is scoped to a device/topology/kernel revision
and execution mode. Device measurements are supplied by startup calibration,
never collected by this module. Unvalidated models cannot enable splitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from .head_select import LayoutFacts, UnsupportedCostError, estimate_makespan, valid_widths


def _nonnegative(*values: float) -> None:
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("costs must be finite and nonnegative")


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class AffineCost:
    intercept_us: float
    us_per_unit: float

    def __post_init__(self) -> None:
        _nonnegative(self.intercept_us, self.us_per_unit)

    def time(self, units: int) -> float:
        if type(units) is not int or units < 0:
            raise ValueError("units must be a nonnegative integer")
        return self.intercept_us + self.us_per_unit * units


@dataclass(frozen=True)
class TransportCost:
    incoming: AffineCost
    outgoing: AffineCost
    local_copy: AffineCost
    extra_group_us: float = 0.0

    def __post_init__(self) -> None:
        _nonnegative(self.extra_group_us)


@dataclass(frozen=True)
class KernelRegime:
    """One measured FA3 dispatch regime with inclusive shape/width bounds.

    Include width: split-K dispatch can change when head groups get smaller.
    Splits reduce rows scanned by each CTA and add a separate reduction cost.
    launch_us is paid once per call; wave intercept is paid once per wave.
    """

    nq_range: tuple[int, int]
    nkv_range: tuple[int, int]
    width_range: tuple[int, int]
    tile_m: int
    tile_n: int
    ctas_per_sm: int
    wave: AffineCost
    split_k: int = 1
    launch_us: float = 0.0
    reduce_us_per_element: float = 0.0

    def __post_init__(self) -> None:
        for bounds in (self.nq_range, self.nkv_range, self.width_range):
            if len(bounds) != 2 or any(type(x) is not int for x in bounds) or not 1 <= bounds[0] <= bounds[1]:
                raise ValueError("regime bounds must be positive ordered integer pairs")
        if any(type(x) is not int or x <= 0 for x in (self.tile_m, self.tile_n, self.ctas_per_sm, self.split_k)):
            raise ValueError("tile, occupancy and split values must be positive integers")
        _nonnegative(self.launch_us, self.reduce_us_per_element)
        if self.split_k > 1 and self.reduce_us_per_element <= 0:
            raise ValueError("split-K requires a calibrated reduction cost")

    def contains(self, nq: int, nkv: int, width: int) -> bool:
        return all(
            lo <= value <= hi
            for value, (lo, hi) in zip((nq, nkv, width), (self.nq_range, self.nkv_range, self.width_range))
        )

    def waves(self, nq: int, width: int, sms: int) -> int:
        return _ceildiv(_ceildiv(nq, self.tile_m) * width * self.split_k, sms * self.ctas_per_sm)

    def scanned_rows(self, nkv: int) -> int:
        return _ceildiv(_ceildiv(nkv, self.split_k), self.tile_n) * self.tile_n

    def reduction_us(self, nq: int, width: int, d: int) -> float:
        return nq * width * d * (self.split_k - 1) * self.reduce_us_per_element


@dataclass(frozen=True)
class ValidationReport:
    passed: bool
    max_relative_error: float
    samples: int
    reason: str
    profile_signature: tuple[object, ...] = ()


@dataclass(frozen=True)
class Fa3CostModel:
    profile_id: str
    n: int
    d: int
    dtype: str
    variant: str
    sms: int
    regimes: tuple[KernelRegime, ...]
    transport: TransportCost
    validation: ValidationReport | None = None

    def __post_init__(self) -> None:
        if not self.profile_id or any(type(x) is not int or x <= 0 for x in (self.n, self.d, self.sms)):
            raise ValueError("profile identity, world size, head dimension and SM count are required")
        if self.dtype not in ("float16", "bfloat16") or self.variant not in ("dense", "prefix_kv", "packed_dense"):
            raise ValueError("unsupported profile dtype or variant")
        if not self.regimes:
            raise ValueError("at least one explicit kernel regime is required")
        for index, a in enumerate(self.regimes):
            for b in self.regimes[index + 1 :]:
                if all(
                    max(x[0], y[0]) <= min(x[1], y[1])
                    for x, y in zip((a.nq_range, a.nkv_range, a.width_range), (b.nq_range, b.nkv_range, b.width_range))
                ):
                    raise ValueError("ambiguous overlapping kernel regimes")

    @property
    def trusted(self) -> bool:
        report = self.validation
        return bool(
            report
            and report.passed
            and report.samples >= 2
            and math.isfinite(report.max_relative_error)
            and 0 <= report.max_relative_error < 1
            and report.profile_signature == self._signature()
        )

    def _signature(self) -> tuple[object, ...]:
        return (self.profile_id, self.n, self.d, self.dtype, self.variant, self.sms, self.regimes, self.transport)

    @property
    def relative_error(self) -> float:
        return self.validation.max_relative_error if self.validation is not None else math.inf

    def unsupported_reason(self, facts: LayoutFacts) -> str | None:
        if (facts.n, facts.d, facts.dtype, facts.variant) != (self.n, self.d, self.dtype, self.variant):
            return "layout does not match calibrated world/d/dtype/variant"
        return None

    def _regime(self, facts: LayoutFacts, width: int) -> KernelRegime:
        for regime in self.regimes:
            if regime.contains(facts.nq, facts.nkv, width):
                return regime
        raise UnsupportedCostError("shape or width outside calibrated kernel regimes")

    def tile(self, facts: LayoutFacts, width: int) -> tuple[int, int, int]:
        regime = self._regime(facts, width)
        return regime.tile_m, regime.tile_n, regime.ctas_per_sm

    def waves(self, facts: LayoutFacts, width: int) -> int:
        return self._regime(facts, width).waves(facts.nq, width, self.sms)

    def split_kv(self, facts: LayoutFacts, width: int) -> int:
        return self._regime(facts, width).split_k

    def wave_time(self, facts: LayoutFacts, width: int) -> float:
        regime = self._regime(facts, width)
        return regime.wave.time(regime.scanned_rows(facts.nkv))

    def attention_time(self, facts: LayoutFacts, width: int) -> float:
        regime = self._regime(facts, width)
        return (
            regime.launch_us
            + self.waves(facts, width) * self.wave_time(facts, width)
            + regime.reduction_us(facts.nq, width, facts.d)
        )

    def comm_time(self, nbytes: int, direction: Literal["in", "out"]) -> float:
        if direction not in ("in", "out"):
            raise ValueError("unknown transfer direction")
        curve = self.transport.incoming if direction == "in" else self.transport.outgoing
        return curve.time(nbytes) if nbytes else 0.0

    def local_copy_time(self, nbytes: int) -> float:
        return self.transport.local_copy.time(nbytes) if nbytes else 0.0

    def fixed(self) -> float:
        return self.transport.extra_group_us


@dataclass(frozen=True)
class Observation:
    units: int
    elapsed_us: float


def fit_affine_cost(samples: tuple[Observation, ...]) -> AffineCost:
    """Least-squares intercept/slope; reject unphysical fits, never clip them.

    For transfers, units are aggregate logical bytes. Fit input/output/local
    paths separately, with the same strides and execution mode as serving.
    """
    if len(samples) < 2:
        raise ValueError("at least two observations are required")
    if any(
        type(s.units) is not int or s.units < 0 or not math.isfinite(s.elapsed_us) or s.elapsed_us <= 0 for s in samples
    ):
        raise ValueError("invalid calibration observation")
    x_mean = sum(s.units for s in samples) / len(samples)
    y_mean = sum(s.elapsed_us for s in samples) / len(samples)
    variance = sum((s.units - x_mean) ** 2 for s in samples)
    if variance <= 0:
        raise ValueError("calibration requires distinct input sizes")
    slope = sum((s.units - x_mean) * (s.elapsed_us - y_mean) for s in samples) / variance
    return AffineCost(y_mean - slope * x_mean, slope)


@dataclass(frozen=True)
class KernelObservation:
    nq: int
    nkv: int
    width: int
    elapsed_us: float


def fit_wave_cost(regime: KernelRegime, sms: int, d: int, samples: tuple[KernelObservation, ...]) -> KernelRegime:
    """Normalize measured attention by waves, launch and split reduction costs.

    All observations must come from this dispatch regime. Tile and occupancy
    are supplied facts; timings alone cannot identify them uniquely.
    """
    if type(sms) is not int or sms <= 0 or type(d) is not int or d <= 0:
        raise ValueError("positive SM count and head dimension required")
    normalized = []
    for sample in samples:
        if any(type(x) is not int or x <= 0 for x in (sample.nq, sample.nkv, sample.width)):
            raise ValueError("invalid kernel observation dimensions")
        if not regime.contains(sample.nq, sample.nkv, sample.width):
            raise ValueError("kernel observation crosses dispatch regimes")
        net = sample.elapsed_us - regime.launch_us - regime.reduction_us(sample.nq, sample.width, d)
        normalized.append(
            Observation(regime.scanned_rows(sample.nkv), net / regime.waves(sample.nq, sample.width, sms))
        )
    return replace(regime, wave=fit_affine_cost(tuple(normalized)))


@dataclass(frozen=True)
class GroupOverheadObservation:
    extra_groups: int
    measured_delta_us: float
    predicted_variable_delta_us: float


def fit_group_overhead(samples: tuple[GroupOverheadObservation, ...]) -> float:
    """Fit only residual overhead, not raw k=2 minus k=1 latency."""
    if not samples:
        raise ValueError("group overhead observations are required")
    numerator, denominator = 0.0, 0
    for sample in samples:
        if type(sample.extra_groups) is not int or sample.extra_groups <= 0:
            raise ValueError("extra_groups must be positive")
        if not all(math.isfinite(x) for x in (sample.measured_delta_us, sample.predicted_variable_delta_us)):
            raise ValueError("invalid overhead observation")
        numerator += sample.extra_groups * (sample.measured_delta_us - sample.predicted_variable_delta_us)
        denominator += sample.extra_groups**2
    fitted = numerator / denominator
    _nonnegative(fitted)
    return fitted


@dataclass(frozen=True)
class PlanObservation:
    widths: tuple[int, ...] | None
    elapsed_us: float


def validate_model(
    model: Fa3CostModel, facts: LayoutFacts, samples: tuple[PlanObservation, ...], *, tolerance: float = 0.15
) -> Fa3CostModel:
    """Check held-out full-plan observations, requiring reference AND a split.

    Returns a new model. Every check starts from untrusted state; failure cannot
    retain previous trust. No logging/device work here: the warmup caller prints
    the returned report and shares the same finalized profile with every rank.
    """
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("validation tolerance must be in [0, 1)")

    def fail(reason: str, error: float = math.inf) -> Fa3CostModel:
        return replace(model, validation=ValidationReport(False, error, len(samples), reason))

    if not samples or sum(s.widths is None for s in samples) != 1:
        return fail("validation requires exactly one reference observation")
    if not any(s.widths is not None for s in samples):
        return fail("validation requires a split observation")
    if any(not math.isfinite(s.elapsed_us) or s.elapsed_us <= 0 for s in samples):
        return fail("invalid measured time")
    heads = facts.heads // facts.n if facts.n > 0 else 0
    predictions = []
    for sample in samples:
        parts = sample.widths if sample.widths is not None else (heads,)
        if sample.widths is not None and (not 2 <= len(parts) <= 4 or not valid_widths(parts, heads)):
            return fail("invalid validation partition")
        try:
            predictions.append(estimate_makespan(facts, model, parts))
        except (UnsupportedCostError, ValueError, OverflowError) as exc:
            return fail(f"cannot predict validation layout: {exc}")
    residual = max(
        abs(predicted - sample.elapsed_us) / sample.elapsed_us for predicted, sample in zip(predictions, samples)
    )
    if residual > tolerance:
        return fail("held-out residual exceeds tolerance", residual)
    baseline = next(i for i, sample in enumerate(samples) if sample.widths is None)
    for i, sample in enumerate(samples):
        if (
            i != baseline
            and predictions[i] < predictions[baseline]
            and sample.elapsed_us >= samples[baseline].elapsed_us
        ):
            return fail("predicted gain reverses in held-out measurements", residual)
    report = ValidationReport(
        True, residual, len(samples), "held-out reference and split checks passed", model._signature()
    )
    return replace(model, validation=report)
