# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Budget-based N admission (RFC #10537 PR2): pure arithmetic, no device."""

from __future__ import annotations

import pytest

from vllm_omni.diffusion.vae_tile_admission import (
    SignatureCost,
    VaeTileAdmissionError,
    VaeTileBudget,
    VaeTileCostProfile,
    WorkShape,
    m_bound,
    replica_counts,
    select_streams,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

NO_MARGIN = dict(margin_ratio=0.0, margin_bytes=0)


def _profile(costs, *, shared=100, max_streams=4) -> VaeTileCostProfile:
    return VaeTileCostProfile(shared_bytes=shared, signatures=costs, max_streams=max_streams)


def test_selects_largest_n_that_fits_budget():
    work = WorkShape({"A": 6})
    profile = _profile({"A": SignatureCost(50, 30)})
    budget = VaeTileBudget(limit_bytes=225, peak_headroom_bytes=10)
    report = select_streams(work, profile, budget, concurrent_safe=True, **NO_MARGIN)
    assert report.selected_n == 3
    assert report.predicted_peak_bytes == 220
    assert report.predicted_by_n == {4: 250, 3: 220}
    assert report.limited_by == "memory"
    assert report.replicas == {"A": 3}


def test_cap_and_local_work_bound_n_even_with_unlimited_budget():
    big = VaeTileBudget(limit_bytes=10**12)
    profile = _profile({"A": SignatureCost(1, 1)}, max_streams=8)
    capped = select_streams(WorkShape({"A": 10}), profile, big, concurrent_safe=True, qualified_cap=4, **NO_MARGIN)
    assert capped.selected_n == 4
    assert capped.limited_by == "qualified_cap"
    short = select_streams(WorkShape({"A": 2}), profile, big, concurrent_safe=True, **NO_MARGIN)
    assert short.selected_n == 2
    assert short.limited_by == "local_work"


def test_n1_not_admissible_fails_instead_of_clamping():
    work = WorkShape({"A": 4})
    profile = _profile({"A": SignatureCost(500, 100)})
    with pytest.raises(VaeTileAdmissionError) as info:
        select_streams(work, profile, VaeTileBudget(limit_bytes=599), concurrent_safe=True, **NO_MARGIN)
    report = info.value.report
    assert report is not None
    assert report.selected_n == 0
    assert report.limited_by == "memory"
    assert report.predicted_by_n[1] == 600
    assert set(report.predicted_by_n) == {1, 2, 3, 4}


def test_unqualified_concurrency_pins_n_to_one():
    report = select_streams(
        WorkShape({"A": 8}),
        _profile({"A": SignatureCost(1, 1)}),
        VaeTileBudget(limit_bytes=10**9),
        concurrent_safe=False,
        **NO_MARGIN,
    )
    assert report.selected_n == 1
    assert report.qualified_cap == 1
    assert "concurrent_safe" in (report.fallback_reason or "")


@pytest.mark.parametrize("limit", [599, 10**9])
@pytest.mark.parametrize("concurrent_safe", [True, False])
def test_missing_cost_cannot_establish_a_serial_bound(limit, concurrent_safe):
    work = WorkShape({"A": 1, "B": 1})
    profile = _profile({"A": SignatureCost(500, 0)}, shared=100)
    with pytest.raises(VaeTileAdmissionError, match="missing cost"):
        select_streams(work, profile, VaeTileBudget(limit), concurrent_safe=concurrent_safe, **NO_MARGIN)


def test_unused_signature_does_not_hide_measured_costs():
    work = WorkShape({"A": 1, "B": 0})
    profile = _profile({"A": SignatureCost(500, 0)}, shared=100)
    with pytest.raises(VaeTileAdmissionError, match="600"):
        select_streams(work, profile, VaeTileBudget(599), concurrent_safe=True, **NO_MARGIN)
    report = select_streams(work, profile, VaeTileBudget(600), concurrent_safe=True, **NO_MARGIN)
    assert report.predicted_peak_bytes == 600


def test_full_batches_and_separate_tail_replica_counts():
    work = WorkShape({"full": 3, "tail": 1})
    assert replica_counts(work, 1) == {"full": 1, "tail": 1}
    assert replica_counts(work, 4) == {"full": 3, "tail": 1}


def test_different_shapes_are_not_averaged():
    work = WorkShape({"small": 4, "large": 4})
    costs = {"small": SignatureCost(10, 10), "large": SignatureCost(1000, 1000)}
    profile = _profile(costs, shared=0)
    budget = VaeTileBudget(limit_bytes=0)
    assert m_bound(2, work, profile, budget, **NO_MARGIN) == 2020


def test_margin_is_applied_per_replica():
    cost = SignatureCost(1000, 500)
    assert cost.bound(1, margin_ratio=0.1, margin_bytes=64) == 1100 + 64
    assert cost.bound(3, margin_ratio=0.1, margin_bytes=64) == int(2000 * 1.1) + 3 * 64
    assert cost.bound(0, margin_ratio=0.1, margin_bytes=64) == 0


def test_inactive_signatures_still_count_against_the_budget():
    work = WorkShape({"A": 1, "B": 1})
    profile = _profile({"A": SignatureCost(10, 0), "B": SignatureCost(90, 0)}, shared=0)
    assert m_bound(1, work, profile, VaeTileBudget(0), **NO_MARGIN) == 100


def test_invalid_values_rejected():
    with pytest.raises(ValueError):
        SignatureCost(-1, 0)
    with pytest.raises(ValueError):
        VaeTileBudget(limit_bytes=-1)
    with pytest.raises(ValueError):
        VaeTileCostProfile(shared_bytes=0, signatures={}, max_streams=0)
