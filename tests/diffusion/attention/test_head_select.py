# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only selection regressions, using explicit synthetic costs, not GPU timings."""

import math
import random
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from vllm_omni.diffusion.attention.parallel.head_overlap.head_select import (
    LayoutFacts,
    PolicyFacts,
    candidates,
    estimate_makespan,
    pipeline_makespan,
    select,
    valid_widths,
    workspace_bytes,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@dataclass(frozen=True)
class FakeCost:
    trusted: bool = True
    relative_error: float = 0.0
    extra: float = 0.0
    local_slope: float = 0.0
    in_slope: float = 1 / (4608 * 128 * 2)
    out_slope: float = 1 / (4608 * 128 * 2)
    wave_slope: float = 5 / 10240
    split_small: bool = False

    def unsupported_reason(self, facts):
        return None

    def waves(self, facts, width):
        return math.ceil(math.ceil(facts.nq / 128) * width / 132)

    def split_kv(self, facts, width):
        return 2 if self.split_small and width < facts.heads // facts.n else 1

    def attention_time(self, facts, width):
        return self.waves(facts, width) * self.wave_slope * facts.nkv

    def comm_time(self, nbytes, direction):
        return nbytes * (self.in_slope if direction == "in" else self.out_slope)

    def local_copy_time(self, nbytes):
        return nbytes * self.local_slope

    def fixed(self):
        return self.extra


FACTS = LayoutFacts(2, 0, 32, 128, "bfloat16", 9216, 9216)
COST = FakeCost()


def test_import_and_selection_need_no_accelerator_libraries():
    script = """
import sys
from pathlib import Path
from types import ModuleType
package = ModuleType('head_overlap')
package.__path__ = [str(Path(sys.argv[1]) / 'vllm_omni/diffusion/attention/parallel/head_overlap')]
sys.modules['head_overlap'] = package
for name in ('torch', 'vllm', 'triton', 'numpy'):
    sys.modules[name] = None
from head_overlap.head_select import LayoutFacts, select
from head_overlap.fa3_cost import (
    AffineCost, Fa3CostModel, KernelRegime, TransportCost,
)
r = KernelRegime((1, 8192), (1, 8192), (1, 16), 128, 128, 1, AffineCost(1, .001))
t = TransportCost(AffineCost(1, .001), AffineCost(1, .001), AffineCost(1, .001))
m = Fa3CostModel('synthetic', 2, 128, 'bfloat16', 'dense', 132, (r,), t)
p = select(LayoutFacts(2, 0, 32, 128, 'bfloat16', 4096, 4096), m)
assert p.widths is None and 'untrusted' in p.reason
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[3])], check=True)


def test_single_group_fill_compute_drain_and_extra_group_cost():
    assert pipeline_makespan((10,), (20,), (3,), 99) == 33
    assert pipeline_makespan((15, 33), (15, 30), (5, 11)) == 89
    assert pipeline_makespan((21, 27), (20, 25), (7, 9)) == 82
    assert pipeline_makespan((15, 33), (45, 90), (5, 11), 4) == 165
    assert pipeline_makespan((4, 20, 2), (8, 3, 9), (2, 30, 1), 2) == 62


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1])
def test_invalid_pipeline_costs_are_rejected(invalid):
    with pytest.raises(ValueError):
        pipeline_makespan((1,), (invalid,), (1,))


def test_pipeline_handles_empty_or_mismatched_stages():
    for stages in [((), (), ()), ((1,), (1, 2), (1,))]:
        with pytest.raises(ValueError):
            pipeline_makespan(*stages)


def test_optimal_partition_changes_with_actual_kv_and_no_cache():
    policy = PolicyFacts(
        min_gain_fraction=0, max_prefix_rows=32768, prefix_buckets=(0, 32768), candidate_widths=((5, 11), (7, 9))
    )
    short = replace(FACTS, variant="prefix_kv", prefix_rows=1024, nkv=10240)
    long = replace(short, prefix_rows=21504, nkv=30720)
    assert estimate_makespan(short, COST, (5, 11)) == 89
    assert estimate_makespan(short, COST, (7, 9)) == 82
    assert estimate_makespan(long, COST, (5, 11)) == 161
    assert estimate_makespan(long, COST, (7, 9)) == 165
    assert select(short, COST, policy).widths == (7, 9)
    assert select(long, COST, policy).widths == (5, 11)
    assert select(short, COST, policy).widths == (7, 9)


def test_same_profile_and_metadata_give_identical_plans_across_ranks():
    for world in (2, 4, 8):
        facts = replace(FACTS, n=world, heads=16 * world)
        plans = [select(replace(facts, rank=rank), COST) for rank in range(world)]
        assert all(plan == plans[0] for plan in plans)


def test_unvalidated_or_bad_costs_fail_closed():
    for model in [
        replace(COST, trusted=False),
        replace(COST, relative_error=0.16),
        replace(COST, relative_error=math.nan),
        replace(COST, in_slope=math.inf),
        replace(COST, wave_slope=-1),
        replace(COST, extra=math.nan),
    ]:
        assert select(FACTS, model).widths is None
    assert select(FACTS, replace(COST, wave_slope=-1, local_slope=1)).widths is None


def test_native_for_high_fixed_cost_ties_or_minimum_gain():
    assert select(FACTS, replace(COST, extra=1000)).widths is None
    assert select(FACTS, replace(COST, in_slope=0, out_slope=0)).widths is None
    assert select(FACTS, COST, PolicyFacts(min_gain_us=1e9)).widths is None
    facts = replace(FACTS, variant="prefix_kv", prefix_rows=1024, nkv=10240)
    policy = PolicyFacts(candidate_widths=((7, 9),), min_gain_fraction=0)
    assert select(facts, COST, policy).widths == (7, 9)
    assert select(facts, replace(COST, relative_error=0.15), policy).widths == (7, 9)


@pytest.mark.parametrize("residual", [0.0, 0.066, 0.15])
def test_six_percent_gain_is_not_blocked_by_trusted_absolute_time_residual(residual):
    class NarrowGainCost(FakeCost):
        def attention_time(self, facts, width):
            return {16: 100.0, 8: 47.0}[width]

    cost = NarrowGainCost(relative_error=residual, in_slope=0, out_slope=0)
    policy = PolicyFacts(candidate_widths=((8, 8),))
    plan = select(FACTS, cost, policy)
    assert plan.widths == (8, 8)
    assert (plan.native_us, plan.predicted_us) == (100.0, 94.0)
    assert select(FACTS, cost, replace(policy, min_gain_fraction=0.06)).widths is None
    assert select(FACTS, cost, replace(policy, min_gain_us=6.0)).widths is None


@pytest.mark.parametrize(
    "changes",
    [
        {"n": 0},
        {"n": 1},
        {"rank": -1},
        {"rank": 2},
        {"heads": 31},
        {"heads": 128},
        {"nq": 0},
        {"nkv": -1},
        {"nq": True},
        {"dtype": "float32"},
        {"variant": "sparse"},
        {"documents": 2},
        {"batch_size": 2},
        {"dense_heads": False},
        {"query_prefix_rows": 10},
        {"tail_rows": 2},
        {"prefix_rows": -1},
        {"prefix_rows": 1},
        {"nkv": 10000},
        {"local_rows": 10},
        {"local_rows": 5000},
        {"local_rows": -1},
        {"direct_output": True, "n": 4},
        {"variant": "prefix_kv", "prefix_rows": 2048, "nkv": 11264},
    ],
)
def test_illegal_or_unsupported_layouts_return_reason(changes):
    plan = select(replace(FACTS, **changes), COST)
    assert plan.widths is None and plan.reason


@pytest.mark.parametrize("rows", [128, 1024, 9216, 16384])
def test_bounded_candidates_preserve_uniform_controls_and_cover_heads(rows):
    for heads in range(2, 33):
        facts = replace(FACTS, nq=rows, nkv=rows, heads=heads * 2)
        parts = candidates(facts, COST, PolicyFacts())
        assert len(parts) <= 8 and len(parts) == len(set(parts))
        assert all(valid_widths(p, heads) and 2 <= len(p) <= 4 for p in parts)
        for groups in (2, 4):
            if heads % groups == 0:
                assert (heads // groups,) * groups in parts


@pytest.mark.parametrize("extra, expected", [(85.0, (2, 8)), (10.0, (2, 7, 1))])
def test_candidates_include_the_communication_cover_point_and_asymmetric_triples(extra, expected):
    facts = replace(FACTS, n=4, heads=40, nq=14040, nkv=14040, local_rows=3510)
    model = replace(COST, extra=extra, wave_slope=0.012, in_slope=4.2e-6, out_slope=4.2e-6)
    parts = candidates(facts, model, PolicyFacts())
    assert expected in parts
    assert select(facts, model).widths == expected
    all_parts: list[tuple[int, ...]] = [(a, 10 - a) for a in range(1, 10)]
    all_parts += [(a, b, 10 - a - b) for a in range(1, 9) for b in range(1, 10 - a)]
    best = min(estimate_makespan(facts, model, p) for p in all_parts)
    assert estimate_makespan(facts, model, expected) == pytest.approx(best)


def test_candidate_ranking_evaluates_each_width_once():
    attention_widths = []

    class CountingCost(FakeCost):
        def attention_time(self, facts, width):
            attention_widths.append(width)
            return super().attention_time(facts, width)

    candidates(FACTS, CountingCost(), PolicyFacts())
    assert sorted(attention_widths) == list(range(1, 16))


def test_min_width_and_invalid_explicit_candidates():
    policy = PolicyFacts(min_width=3, candidate_widths=((1, 15), (8, 7), (0, 16), (8, 8)))
    plan = select(FACTS, COST, policy)
    assert plan.widths in (None, (8, 8))
    assert all(min(p) >= 3 for p in candidates(FACTS, COST, PolicyFacts(min_width=3)))


def test_precision_guard_rejects_changed_split_k_dispatch():
    assert select(FACTS, replace(COST, split_small=True)).widths is None
    assert select(FACTS, replace(COST, split_small=True), PolicyFacts(preserve_split_k=False)).widths is not None


def test_communication_is_three_inputs_one_output_and_prefix_is_local():
    zero_compute = replace(COST, wave_slope=0)
    assert estimate_makespan(FACTS, zero_compute, (16,)) == 64
    prefix = replace(FACTS, variant="prefix_kv", prefix_rows=1024, nkv=10240)
    assert estimate_makespan(prefix, zero_compute, (16,)) == 64
    copy_cost = replace(zero_compute, in_slope=0, out_slope=0, local_slope=1)
    expected = (4 * 4608 + 2 * 1024) * 16 * 128 * 2
    assert estimate_makespan(prefix, copy_cost, (16,)) == expected
    direct = replace(FACTS, direct_output=True)
    assert estimate_makespan(direct, copy_cost, (16,)) == 3 * 4608 * 16 * 128 * 2


def test_packed_physical_rows_determine_transfer_not_logical_rows():
    packed = replace(FACTS, variant="packed_dense", nq=9000, nkv=9000, local_rows=4608)
    assert estimate_makespan(packed, replace(COST, wave_slope=0), (16,)) == 64


def test_prefix_buckets_are_capacity_only_and_workspace_is_in_bytes():
    facts = replace(FACTS, variant="prefix_kv", prefix_rows=65, nkv=9281)
    plan = select(facts, COST)
    assert plan.prefix_capacity == 256
    expected = 8192 + (3 * 9216 + 2 * 256) * 16 * 128 * 2 + 4608 * 32 * 128 * 2
    assert workspace_bytes(facts, 4, 256) == expected
    assert select(facts, COST, PolicyFacts(max_workspace_bytes=expected - 1)).widths is None
    assert workspace_bytes(replace(FACTS, direct_output=True), 2, 0) == (
        8192 + 3 * 9216 * 16 * 128 * 2 + 9216 * 32 * 128 * 2
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"min_width": 0},
        {"max_rank_heads": 33},
        {"min_gain_us": math.nan},
        {"min_gain_fraction": 1},
        {"max_model_error": math.nan},
        {"prefix_buckets": (0, 64, 64, 1024)},
        {"prefix_buckets": (64, 1024)},
        {"prefix_buckets": (0, 64)},
        {"max_workspace_bytes": -1},
        {"candidate_widths": ((8, 8),) * 9},
    ],
)
def test_invalid_policy_fails_fast(changes):
    with pytest.raises(ValueError):
        PolicyFacts(**changes)


def test_selected_plan_is_best_admissible_candidate_for_random_shapes():
    rng = random.Random(11769)
    policy = PolicyFacts(min_gain_fraction=0)
    for _ in range(100):
        rows = rng.randrange(1, 150) * 128
        facts = replace(FACTS, nq=rows, nkv=rows, heads=2 * rng.randrange(2, 33))
        model = replace(COST, extra=rng.random() * 10)
        plan = select(facts, model, policy)
        native = estimate_makespan(facts, model, (facts.heads // facts.n,))
        scores = [estimate_makespan(facts, model, p) for p in candidates(facts, model, policy)]
        assert plan.predicted_us == pytest.approx(min(native, *scores))
        if plan.widths is not None:
            assert valid_widths(plan.widths, facts.heads // facts.n)


def test_each_fixed_plan_is_monotone_in_kv_in_this_calibrated_regime():
    for parts in ((16,), (5, 11), (7, 9), (4, 4, 4, 4)):
        times = [
            estimate_makespan(replace(FACTS, variant="prefix_kv", prefix_rows=p, nkv=9216 + p), COST, parts)
            for p in (1, 64, 256, 1024, 4096)
        ]
        assert times == sorted(times)
