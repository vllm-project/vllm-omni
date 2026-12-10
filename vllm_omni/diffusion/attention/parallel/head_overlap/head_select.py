# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Metadata-only head selection. No device access, observations, or plan cache.

Times are microseconds. ``None`` means the unsplit reference, whose transport
and kernel must match the calibrated reference in the serving adapter.
Identical metadata AND identical cost/policy profiles are required on all ranks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class LayoutFacts:
    n: int
    rank: int
    heads: int
    d: int
    dtype: str
    nq: int
    nkv: int
    prefix_rows: int = 0
    variant: str = "dense"
    local_rows: int | None = None
    query_prefix_rows: int = 0
    tail_rows: int = 0
    direct_output: bool = False
    documents: int = 1
    batch_size: int = 1
    dense_heads: bool = True

    @property
    def rows_per_rank(self) -> int:
        return self.local_rows if self.local_rows is not None else (self.nq + self.n - 1) // self.n


@dataclass(frozen=True)
class PolicyFacts:
    min_width: int = 1
    max_rank_heads: int = 32
    min_gain_us: float = 0.0
    min_gain_fraction: float = 0.05
    max_model_error: float = 0.15
    max_prefix_rows: int = 1024
    prefix_buckets: tuple[int, ...] = (0, 64, 256, 1024)
    max_workspace_bytes: int | None = None
    preserve_split_k: bool = True
    candidate_widths: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.min_width, self.max_rank_heads, self.max_prefix_rows)):
            raise ValueError("widths and prefix limits must be integers")
        if not 1 <= self.min_width <= self.max_rank_heads <= 32:
            raise ValueError("require 1 <= min_width <= max_rank_heads <= 32")
        if not math.isfinite(self.min_gain_us) or self.min_gain_us < 0:
            raise ValueError("min_gain_us must be finite and nonnegative")
        if not 0 <= self.min_gain_fraction < 1 or not 0 <= self.max_model_error < 1:
            raise ValueError("gain and error fractions must be in [0, 1)")
        if self.max_prefix_rows < 0 or not self.prefix_buckets or self.prefix_buckets[0] != 0:
            raise ValueError("prefix buckets must start at zero")
        if any(type(x) is not int or x < 0 for x in self.prefix_buckets):
            raise ValueError("prefix buckets must be nonnegative integers")
        if tuple(sorted(set(self.prefix_buckets))) != self.prefix_buckets:
            raise ValueError("prefix buckets must be strictly increasing")
        if self.prefix_buckets[-1] < self.max_prefix_rows:
            raise ValueError("prefix buckets must cover max_prefix_rows")
        if self.max_workspace_bytes is not None and (
            type(self.max_workspace_bytes) is not int or self.max_workspace_bytes < 0
        ):
            raise ValueError("workspace budget must be nonnegative")
        if self.candidate_widths is not None:
            if len(self.candidate_widths) > 8 or any(type(parts) is not tuple for parts in self.candidate_widths):
                raise ValueError("at most eight tuple candidates are supported")


@dataclass(frozen=True)
class HeadPlan:
    widths: tuple[int, ...] | None
    reason: str
    predicted_us: float | None = None
    native_us: float | None = None
    prefix_capacity: int = 0
    workspace_bytes: int = 0


class UnsupportedCostError(ValueError):
    """This layout/width is outside the calibrated kernel or transport regime."""


class KernelCostModel(Protocol):
    """A shared, immutable profile; implementations must be metadata-only.

    Kernel details belong behind attention_time/waves/split_kv. Transport uses
    total logical bytes across peers, not an ambiguous link bandwidth.
    """

    @property
    def trusted(self) -> bool: ...

    @property
    def relative_error(self) -> float: ...

    def unsupported_reason(self, facts: LayoutFacts) -> str | None: ...

    def waves(self, facts: LayoutFacts, width: int) -> int: ...

    def split_kv(self, facts: LayoutFacts, width: int) -> int: ...

    def attention_time(self, facts: LayoutFacts, width: int) -> float: ...

    def comm_time(self, nbytes: int, direction: Literal["in", "out"]) -> float: ...

    def local_copy_time(self, nbytes: int) -> float: ...

    def fixed(self) -> float: ...


def layout_error(facts: LayoutFacts) -> str | None:
    positive = (
        facts.n,
        facts.heads,
        facts.d,
        facts.nq,
        facts.nkv,
        facts.batch_size,
        facts.documents,
    )
    if any(type(x) is not int or x <= 0 for x in positive):
        return "invalid dimensions"
    if type(facts.rank) is not int or not 0 <= facts.rank < facts.n or facts.heads % facts.n:
        return "invalid rank or heads not divisible by world size"
    if any(type(x) is not int or x < 0 for x in (facts.prefix_rows, facts.query_prefix_rows, facts.tail_rows)):
        return "invalid prefix/query-tail rows"
    if facts.prefix_rows and facts.tail_rows:
        return "prefix and query tail are mutually exclusive"
    if facts.direct_output and (facts.n != 2 or facts.prefix_rows or facts.query_prefix_rows or facts.tail_rows):
        return "direct output requires two ranks without prefix or tail"
    if facts.query_prefix_rows or facts.tail_rows:
        return "replicated queries and tail attention need separate calibrated schedules"
    if facts.batch_size != 1 or facts.documents != 1 or not facts.dense_heads:
        return "only batch-one, single-document, dense-head layouts are modeled"
    if facts.variant not in ("dense", "prefix_kv", "packed_dense"):
        return "unsupported attention variant"
    if facts.variant == "prefix_kv":
        if facts.prefix_rows <= 0 or facts.nkv != facts.nq + facts.prefix_rows:
            return "prefix_kv requires nkv = nq + prefix_rows"
    elif facts.prefix_rows or facts.nq != facts.nkv:
        return "dense variants require equal Q/KV lengths and no replicated prefix"
    if facts.dtype not in ("float16", "bfloat16"):
        return "unsupported dtype"
    if facts.local_rows is not None and (type(facts.local_rows) is not int or facts.local_rows <= 0):
        return "invalid physical rows"
    if facts.rows_per_rank * facts.n < facts.nq:
        return "physical rows do not cover logical query"
    if facts.variant != "packed_dense" and facts.rows_per_rank * facts.n != facts.nq:
        return "padding requires an explicit packed layout"
    return None


def valid_widths(widths: tuple[int, ...], heads: int, minimum: int = 1) -> bool:
    return bool(widths) and all(type(w) is int and w >= minimum for w in widths) and sum(widths) == heads


def pipeline_makespan(
    inputs: tuple[float, ...],
    compute: tuple[float, ...],
    outputs: tuple[float, ...],
    fixed: float = 0.0,
) -> float:
    """Slotted overlap approximation with explicit fill and drain.

    Slot c overlaps compute[c], input[c+1], output[c-1]. This assumes independent
    input/output transport capacity. It is not an exact simulator of CE streams;
    contention, all-at-once staging and graph scheduling require held-out checks.
    """
    if not inputs or not len(inputs) == len(compute) == len(outputs):
        raise ValueError("pipeline stages must have equal nonzero lengths")
    if any(not math.isfinite(x) or x < 0 for x in (*inputs, *compute, *outputs, fixed)):
        raise ValueError("stage costs must be finite and nonnegative")
    count = len(inputs)
    elapsed = inputs[0] + outputs[-1] + (count - 1) * fixed
    for c in range(count):
        elapsed += max(
            compute[c],
            inputs[c + 1] if c + 1 < count else 0.0,
            outputs[c - 1] if c else 0.0,
        )
    if not math.isfinite(elapsed):
        raise ValueError("nonfinite makespan")
    return elapsed


def estimate_makespan(facts: LayoutFacts, cost: KernelCostModel, widths: tuple[int, ...]) -> float:
    """Estimate a legal single-group reference or split; no trust gate for fitting."""
    error = layout_error(facts) or cost.unsupported_reason(facts)
    if error:
        raise UnsupportedCostError(error)
    if not valid_widths(widths, facts.heads // facts.n):
        raise ValueError("widths must cover rank-local heads")
    stages = tuple(_group_times(facts, cost, width) for width in widths)
    return pipeline_makespan(
        tuple(stage[0] for stage in stages),
        tuple(stage[1] for stage in stages),
        tuple(stage[2] for stage in stages),
        cost.fixed(),
    )


def _group_times(facts: LayoutFacts, cost: KernelCostModel, width: int) -> tuple[float, float, float]:
    row_bytes = width * facts.d * 2
    shard_bytes = facts.rows_per_rank * row_bytes
    remote_bytes = shard_bytes * (facts.n - 1)
    incoming = cost.comm_time(3 * remote_bytes, "in") if remote_bytes else 0.0
    outgoing = cost.comm_time(remote_bytes, "out") if remote_bytes else 0.0
    local_bytes = 3 * shard_bytes + 2 * facts.prefix_rows * row_bytes
    if not facts.direct_output:
        local_bytes += shard_bytes
    attention, local = cost.attention_time(facts, width), cost.local_copy_time(local_bytes)
    if any(not math.isfinite(value) or value < 0 for value in (incoming, outgoing, attention, local)):
        raise ValueError("attention, transfer and local copy costs must be finite and nonnegative")
    return incoming, attention + local, outgoing


def candidates(facts: LayoutFacts, cost: KernelCostModel, policy: PolicyFacts) -> tuple[tuple[int, ...], ...]:
    """Retain uniform 2/4 and the best modeled ordered pairs/triples, at most eight."""
    heads, minimum = facts.heads // facts.n, policy.min_width
    if not 2 * minimum <= heads <= policy.max_rank_heads:
        return ()
    if policy.candidate_widths is not None:
        return tuple(dict.fromkeys(policy.candidate_widths))
    result: list[tuple[int, ...]] = []

    def add(parts: tuple[int, ...]) -> None:
        if valid_widths(parts, heads, minimum) and parts not in result:
            result.append(parts)

    for groups in (2, 4):
        if heads % groups == 0:
            add((heads // groups,) * groups)
    stages: dict[int, tuple[float, float, float]] = {}
    native_split = cost.split_kv(facts, heads)
    for width in range(minimum, heads):
        try:
            waves = cost.waves(facts, width)
            if type(waves) is not int or waves <= 0:
                raise ValueError("wave counts must be positive integers")
            if policy.preserve_split_k and cost.split_kv(facts, width) != native_split:
                continue
            stages[width] = _group_times(facts, cost, width)
        except UnsupportedCostError:
            continue
    fixed = cost.fixed()
    if not math.isfinite(fixed) or fixed < 0:
        raise ValueError("group overhead must be finite and nonnegative")
    ranked: list[tuple[float, tuple[int, ...]]] = []
    for first, (incoming, compute, outgoing) in stages.items():
        last = heads - first
        if last in stages:
            next_in, next_compute, next_out = stages[last]
            total = incoming + max(compute, next_in) + max(next_compute, outgoing) + next_out + fixed
            ranked.append((total, (first, last)))
        for middle, (next_in, next_compute, next_out) in stages.items():
            last = heads - first - middle
            if last not in stages:
                continue
            last_in, last_compute, last_out = stages[last]
            total = (
                incoming
                + max(compute, next_in)
                + max(next_compute, last_in, outgoing)
                + max(last_compute, next_out)
                + last_out
                + 2 * fixed
            )
            ranked.append((total, (first, middle, last)))
    ranked.sort(key=lambda item: (item[0], len(item[1]), item[1]))
    for _, parts in ranked:
        add(parts)
        if len(result) == 8:
            break
    return tuple(result)


def workspace_bytes(facts: LayoutFacts, groups: int, prefix_capacity: int) -> int:
    """CE symmetric workspace only, matching _configure's byte accounting.

    Excludes backend scratch, graph-private pools and packed output scratch.
    Capacity bucketing is NOT a claim that graphs can replay dynamic lengths.
    """
    if groups <= 0 or prefix_capacity < facts.prefix_rows:
        raise ValueError("invalid group count or prefix capacity")
    local_heads = facts.heads // facts.n
    rows = facts.n * facts.rows_per_rank
    flags = 2 * ((4 * facts.n * (groups + 2) + 4095) // 4096) * 4096
    inputs = (3 * rows + 2 * prefix_capacity) * local_heads * facts.d * 2
    output_rows = rows if facts.direct_output else facts.rows_per_rank
    return flags + inputs + output_rows * facts.heads * facts.d * 2


def select(plan_in: LayoutFacts, cost: KernelCostModel, policy: PolicyFacts = PolicyFacts()) -> HeadPlan:
    """Evaluate actual Q/KV lengths on every call, then freeze before capture.

    No precise-shape lookup is required. No implicit KV threshold or cached
    winner omitting Nkv is used. Ties and insufficient predicted gains stay
    unsplit. Invalid/untrusted profiles fail closed without accessing a device.
    """
    facts = plan_in
    error = layout_error(facts)
    if error:
        return HeadPlan(None, error)
    heads = facts.heads // facts.n
    if facts.n == 1 or not 2 * policy.min_width <= heads <= policy.max_rank_heads:
        return HeadPlan(None, "world size or rank-local heads do not permit splitting")
    if facts.prefix_rows > policy.max_prefix_rows:
        return HeadPlan(None, "prefix exceeds policy support range")
    bucket = next(b for b in policy.prefix_buckets if facts.prefix_rows <= b)
    error = cost.unsupported_reason(facts)
    if error:
        return HeadPlan(None, error, prefix_capacity=bucket)
    residual = cost.relative_error
    if not cost.trusted or not math.isfinite(residual) or not 0 <= residual <= policy.max_model_error:
        return HeadPlan(
            None,
            "untrusted cost model or excessive validation residual",
            prefix_capacity=bucket,
        )
    try:
        native = estimate_makespan(facts, cost, (heads,))
        native_split = cost.split_kv(facts, heads)
        if type(native_split) is not int or native_split < 1:
            raise ValueError("split-K factors must be positive integers")
        choices = candidates(facts, cost, policy)
    except (UnsupportedCostError, ValueError, OverflowError) as exc:
        return HeadPlan(None, f"unsupported or invalid cost model: {exc}", prefix_capacity=bucket)
    best, winner, allocation = native, None, 0
    for parts in choices:
        if not 2 <= len(parts) <= 4 or not valid_widths(parts, heads, policy.min_width):
            continue
        needed = workspace_bytes(facts, len(parts), bucket)
        if policy.max_workspace_bytes is not None and needed > policy.max_workspace_bytes:
            continue
        try:
            if policy.preserve_split_k and any(cost.split_kv(facts, w) != native_split for w in parts):
                continue
            predicted = estimate_makespan(facts, cost, parts)
        except (UnsupportedCostError, ValueError, OverflowError):
            continue
        margin = max(policy.min_gain_us, policy.min_gain_fraction * native)
        if predicted < best and native - predicted > margin:
            best, winner, allocation = predicted, parts, needed
    if winner is None:
        return HeadPlan(
            None,
            "no supported candidate beats the unsplit reference and minimum gain threshold",
            native,
            native,
            bucket,
        )
    return HeadPlan(
        winner,
        f"predicted saving {native - best:.3f} us exceeds the minimum gain threshold",
        best,
        native,
        bucket,
        allocation,
    )
