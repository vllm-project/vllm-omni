# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
from dataclasses import replace

import pytest

from vllm_omni.diffusion.attention.parallel.head_overlap.fa3_cost import (
    AffineCost,
    Fa3CostModel,
    GroupOverheadObservation,
    KernelObservation,
    KernelRegime,
    Observation,
    PlanObservation,
    TransportCost,
    fit_affine_cost,
    fit_group_overhead,
    fit_wave_cost,
    validate_model,
)
from vllm_omni.diffusion.attention.parallel.head_overlap.head_select import (
    LayoutFacts,
    PolicyFacts,
    estimate_makespan,
    select,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

FACTS = LayoutFacts(2, 0, 32, 128, "bfloat16", 9216, 9216)
REGIME = KernelRegime((1, 32768), (1, 65536), (1, 32), 128, 128, 1, AffineCost(1, 0.001))
TRANSPORT = TransportCost(AffineCost(3, 1 / 1e6), AffineCost(1, 1 / 1e6), AffineCost(0.5, 1 / 1e8), 0.2)
MODEL = Fa3CostModel(
    "synthetic-only:gpu/topology/fa3-build/graph", 2, 128, "bfloat16", "dense", 132, (REGIME,), TRANSPORT
)


def observations(model=MODEL, facts=FACTS):
    return tuple(PlanObservation(parts, estimate_makespan(facts, model, parts or (16,))) for parts in (None, (8, 8)))


def test_unvalidated_model_is_disabled_then_held_out_check_enables_it():
    assert not MODEL.trusted and select(FACTS, MODEL).widths is None
    verified = validate_model(MODEL, FACTS, observations())
    assert verified.trusted and verified.relative_error == 0
    assert verified.validation.samples == 2
    assert select(FACTS, verified).widths is not None
    assert not MODEL.trusted


def test_tile_and_occupancy_change_grid():
    assert MODEL.tile(FACTS, 16) == (128, 128, 1)
    assert MODEL.waves(FACTS, 16) == 9
    d64 = replace(MODEL, d=64, regimes=(replace(REGIME, tile_m=256, ctas_per_sm=2),))
    assert d64.waves(replace(FACTS, d=64), 16) == 3
    assert d64.attention_time(replace(FACTS, d=64), 16) < MODEL.attention_time(FACTS, 16)


def test_split_kv_changes_grid_scan_length_and_reduction():
    regime = replace(REGIME, split_k=4, reduce_us_per_element=1e-6)
    model = replace(MODEL, regimes=(regime,))
    facts = replace(FACTS, nq=128, nkv=128)
    assert model.waves(facts, 16) == 1
    long_kv = replace(facts, variant="prefix_kv", nkv=4096, prefix_rows=3968)
    model = replace(model, variant="prefix_kv")
    assert model.wave_time(long_kv, 16) == pytest.approx(1 + 0.001 * 1024)
    assert model.attention_time(long_kv, 16) == pytest.approx(2.024 + 128 * 16 * 128 * 3e-6)
    with pytest.raises(ValueError, match="reduction"):
        replace(REGIME, split_k=2)


def test_tile_n_boundary_rounds_work_up():
    a = replace(FACTS, nq=128, nkv=128)
    b = replace(a, nkv=129, variant="prefix_kv", prefix_rows=1)
    assert MODEL.wave_time(a, 16) == pytest.approx(1.128)
    assert MODEL.wave_time(b, 16) == pytest.approx(1.256)


def test_width_specific_dispatch_and_unknown_regime():
    small = replace(REGIME, width_range=(1, 4), split_k=2, reduce_us_per_element=1e-6)
    large = replace(REGIME, width_range=(5, 32))
    model = replace(MODEL, regimes=(small, large))
    assert model.split_kv(FACTS, 4) == 2 and model.split_kv(FACTS, 5) == 1
    model = validate_model(model, FACTS, observations(model))
    assert select(replace(FACTS, nq=65536, nkv=65536), model).widths is None
    with pytest.raises(ValueError, match="overlapping"):
        replace(MODEL, regimes=(REGIME, REGIME))


@pytest.mark.parametrize(
    "changes", [{"n": 4}, {"dtype": "float16"}, {"d": 64}, {"variant": "prefix_kv", "prefix_rows": 1, "nkv": 9217}]
)
def test_model_identity_is_checked(changes):
    model = validate_model(MODEL, FACTS, observations())
    assert select(replace(FACTS, **changes), model).widths is None


def test_fit_recovers_latency_and_byte_cost():
    samples = tuple(Observation(x, 3.0 + x / 4096) for x in (1024, 4096, 16384, 65536))
    fit = fit_affine_cost(samples)
    assert fit.intercept_us == pytest.approx(3)
    assert fit.us_per_unit == pytest.approx(1 / 4096)


@pytest.mark.parametrize(
    "samples",
    [
        (),
        (Observation(1, 1),),
        (Observation(1, 1), Observation(1, 2)),
        (Observation(1, 2), Observation(2, 1)),
        (Observation(1, 1), Observation(2, math.nan)),
        (Observation(1, 1), Observation(2, 0)),
        (Observation(-1, 1), Observation(2, 2)),
        (Observation(1, 1), Observation(2, 3)),
    ],
)
def test_invalid_or_unphysical_fit_is_rejected(samples):
    with pytest.raises(ValueError):
        fit_affine_cost(samples)


def test_attention_fit_normalizes_waves_and_launch_cost():
    regime = replace(REGIME, wave=AffineCost(2, 0.003), launch_us=4)
    samples = tuple(
        KernelObservation(9216, kv, width, 4 + regime.waves(9216, width, 132) * (2 + 0.003 * regime.scanned_rows(kv)))
        for kv, width in ((512, 5), (1024, 16), (2048, 8), (4096, 16), (8192, 16))
    )
    fit = fit_wave_cost(replace(regime, wave=AffineCost(0, 0)), 132, 128, samples)
    assert fit.wave.intercept_us == pytest.approx(2)
    assert fit.wave.us_per_unit == pytest.approx(0.003)
    with pytest.raises(ValueError, match="dispatch"):
        fit_wave_cost(regime, 132, 128, (KernelObservation(99999, 512, 16, 2),))


def test_fixed_overhead_subtracts_predicted_compute_and_overlap_delta():
    fit = fit_group_overhead((GroupOverheadObservation(1, -17, -20), GroupOverheadObservation(3, -31, -40)))
    assert fit == 3
    with pytest.raises(ValueError):
        fit_group_overhead((GroupOverheadObservation(1, -30, -20),))


@pytest.mark.parametrize("times", [(0, 1), (1, math.nan), (1, math.inf), (1, -1)])
def test_validation_rejects_invalid_measurements(times):
    samples = (PlanObservation(None, times[0]), PlanObservation((8, 8), times[1]))
    assert not validate_model(MODEL, FACTS, samples).trusted


def test_validation_requires_both_reference_and_real_partition():
    assert not validate_model(MODEL, FACTS, observations()[:1]).trusted
    assert not validate_model(MODEL, FACTS, observations()[1:]).trusted
    assert not validate_model(MODEL, FACTS, (PlanObservation(None, 100), PlanObservation((16,), 100))).trusted


def test_failed_revalidation_revokes_previous_trust():
    verified = validate_model(MODEL, FACTS, observations())
    broken = tuple(replace(sample, elapsed_us=sample.elapsed_us * 2) for sample in observations())
    invalid = validate_model(verified, FACTS, broken)
    assert not invalid.trusted and invalid.relative_error == pytest.approx(0.5)
    assert select(FACTS, invalid).widths is None


def test_modified_profile_cannot_reuse_stale_validation():
    verified = validate_model(MODEL, FACTS, observations())
    for changed in (
        replace(verified, profile_id="another kernel build"),
        replace(verified, sms=120),
        replace(verified, regimes=(replace(REGIME, tile_m=256),)),
        replace(verified, transport=replace(TRANSPORT, extra_group_us=9)),
    ):
        assert not changed.trusted
        assert select(FACTS, changed).widths is None


def test_small_residual_does_not_hide_reversed_performance_ranking():
    native = estimate_makespan(FACTS, MODEL, (16,))
    split = estimate_makespan(FACTS, MODEL, (8, 8))
    model = replace(
        MODEL, transport=replace(TRANSPORT, extra_group_us=TRANSPORT.extra_group_us + native * 0.98 - split)
    )
    measured = (PlanObservation(None, native), PlanObservation((8, 8), native * 1.01))
    checked = validate_model(model, FACTS, measured)
    assert checked.relative_error < 0.15 and not checked.trusted
    assert "reverses" in checked.validation.reason


def test_partial_shape_coverage_skips_candidates_but_keeps_reference():
    model = replace(MODEL, regimes=(replace(REGIME, width_range=(16, 16)),))
    checked = validate_model(model, FACTS, observations(MODEL))
    assert not checked.trusted


def test_policy_can_require_stricter_validation_than_warmup():
    samples = tuple(replace(s, elapsed_us=s.elapsed_us / 1.1) for s in observations())
    model = validate_model(MODEL, FACTS, samples)
    assert model.trusted and model.relative_error == pytest.approx(0.1)
    assert select(FACTS, model, PolicyFacts(max_model_error=0.05)).widths is None
