# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 CPU tests for the deterministic zero-staleness 2-stage PP=2 1F1B phase planner."""

from __future__ import annotations

from dataclasses import replace

import pytest

from vllm_omni.diffusion.models.minimax_h3.pp2_scheduler import (
    PP2RequestSlot,
    PP2ScheduleConfig,
    PP2TickPlan,
    PP2TickPlanner,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _snapshot(planner: PP2TickPlanner, slots: dict[str, PP2RequestSlot]) -> tuple:
    return (
        planner.tick_id,
        planner.prev_stage1_dit_rid,
        planner._prev_was_vae,
        {
            rid: (s.admit_seq, s.num_steps, s.te_state, s.phase, s.vae_deferred, s.vae_done)
            for rid, s in sorted(slots.items())
        },
    )


def _simulate_workload(
    *,
    num_requests: int,
    concurrency: int,
    num_steps: int = 6,
    config: PP2ScheduleConfig | None = None,
) -> dict[str, int]:
    """Run a closed-loop simulation where the caller models shared-scheduler admission."""
    cfg = config or PP2ScheduleConfig()
    planner0 = PP2TickPlanner(cfg)
    planner1 = PP2TickPlanner(cfg)
    slots0: dict[str, PP2RequestSlot] = {}
    slots1: dict[str, PP2RequestSlot] = {}

    next_req = 0
    completed: set[str] = set()
    dit_ticks = 0
    dual_dit_ticks = 0
    cross_die_deps = 0
    max_live_h_mid = 0
    te_on_vae_ticks = 0
    drain_1die_count = 0
    mixed_vae_ticks = 0
    step_history: dict[str, list[tuple[int, int]]] = {}

    def admit_up_to_concurrency() -> None:
        nonlocal next_req
        in_flight = sum(1 for s in slots0.values() if not s.finished)
        while next_req < num_requests and in_flight < concurrency:
            rid = f"req-{next_req:03d}"
            slots0[rid] = PP2RequestSlot(rid, next_req, num_steps)
            slots1[rid] = PP2RequestSlot(rid, next_req, num_steps)
            step_history[rid] = []
            next_req += 1
            in_flight += 1

    admit_up_to_concurrency()
    max_ticks = max(200, num_requests * (num_steps * 4 + 10))
    for _ in range(max_ticks):
        admit_up_to_concurrency()
        p0: PP2TickPlan = planner0.plan_tick(slots0)
        p1: PP2TickPlan = planner1.plan_tick(slots1)
        # Bit-identical planning across both mirrored ranks.
        assert p0 == p1
        if p0.is_empty:
            break

        # Verify stage isolation and zero-staleness ordering.
        if p0.stage0_dit_rid is not None:
            assert p0.stage0_dit_rid != p0.stage1_dit_rid
            s0 = slots0[p0.stage0_dit_rid]
            assert s0.te_state == "TE_READY"
            assert s0.phase == 2 * p0.stage0_step_idx
            step_history[p0.stage0_dit_rid].append((0, s0.phase))
        if p0.stage1_dit_rid is not None:
            s1 = slots0[p0.stage1_dit_rid]
            assert s1.te_state == "TE_READY"
            assert s1.phase == 2 * p0.stage1_step_idx + 1
            step_history[p0.stage1_dit_rid].append((1, s1.phase))

        if p0.stage0_dit_rid is not None or p0.stage1_dit_rid is not None:
            dit_ticks += 1
        if p0.stage0_dit_rid is not None and p0.stage1_dit_rid is not None:
            dual_dit_ticks += 1
        if p0.has_cross_die_dep:
            cross_die_deps += 1
        if p0.finish_vae_rid is not None and (p0.stage0_te_rid is not None or p0.stage1_te_rid is not None):
            te_on_vae_ticks += 1
        if p0.finish_vae_rid is not None and p0.drain_1die_vae_rids:
            mixed_vae_ticks += 1
        drain_1die_count += len(p0.drain_1die_vae_rids)

        planner0.commit_tick(p0, slots0)
        planner1.commit_tick(p1, slots1)

        live_h_mid = sum(1 for s in slots0.values() if not s.dit_finished and (s.phase % 2) == 1)
        max_live_h_mid = max(max_live_h_mid, live_h_mid)

        for rid, s in slots0.items():
            if s.finished:
                completed.add(rid)

    assert len(completed) == num_requests
    expected_trace = [(p % 2, p) for p in range(2 * num_steps)]
    for rid, trace in step_history.items():
        assert trace == expected_trace, f"Request {rid} violated exact zero-staleness phase order: {trace}"

    return {
        "dit_ticks": dit_ticks,
        "dual_dit_ticks": dual_dit_ticks,
        "cross_die_deps": cross_die_deps,
        "max_live_h_mid": max_live_h_mid,
        "te_on_vae_ticks": te_on_vae_ticks,
        "drain_1die_count": drain_1die_count,
        "mixed_vae_ticks": mixed_vae_ticks,
    }


@pytest.mark.parametrize("num_requests", [1, 2, 5, 10, 15, 20])
def test_decoupled_1f1b_hits_exact_lower_bound_and_bounds_h_mid(num_requests):
    stats = _simulate_workload(num_requests=num_requests, concurrency=5, num_steps=6)
    expected_min_ticks = 6 * num_requests + 1 if num_requests >= 2 else 12
    assert stats["dit_ticks"] == expected_min_ticks
    assert stats["max_live_h_mid"] <= 2
    assert stats["mixed_vae_ticks"] == 0
    if num_requests == 15:
        assert stats["dual_dit_ticks"] == 89
        # Only cold-start ramp-up ticks (before 3 prompts are TE_READY) can incur a dep.
        assert stats["cross_die_deps"] <= 2
        assert stats["drain_1die_count"] >= 1
        no_defer = _simulate_workload(
            num_requests=15,
            concurrency=5,
            num_steps=6,
            config=PP2ScheduleConfig(drain_vae_1die_max=0),
        )
        assert no_defer["dit_ticks"] == 91
        assert no_defer["dual_dit_ticks"] == 89
        assert no_defer["drain_1die_count"] == 0


def test_drain_1die_and_2die_finish_vae_are_mutually_exclusive():
    planner = PP2TickPlanner(PP2ScheduleConfig(q_dit=3, drain_vae_1die_max=2))
    slots = {
        "req-0": PP2RequestSlot(
            "req-0", 0, num_steps=2, te_state="TE_READY", phase=4, vae_deferred=True, vae_done=False
        ),
        "req-1": PP2RequestSlot("req-1", 1, num_steps=2, te_state="TE_READY", phase=3),
    }
    p0 = planner.plan_tick(slots)
    assert p0.stage0_dit_rid is None
    assert p0.stage1_dit_rid == "req-1"
    assert p0.drain_1die_vae_rids == ("req-0",)
    assert p0.finish_vae_rid is None
    assert p0.defer_vae_rid == "req-1"
    planner.commit_tick(p0, slots)
    assert slots["req-0"].finished
    assert slots["req-1"].vae_deferred and not slots["req-1"].vae_done

    p1 = planner.plan_tick(slots)
    assert p1.drain_1die_vae_rids == ()
    assert p1.finish_vae_rid == "req-1"
    planner.commit_tick(p1, slots)
    assert slots["req-1"].finished


def test_deferred_vae_flushes_safely_when_new_online_request_arrives():
    cfg = PP2ScheduleConfig(q_dit=3, drain_vae_1die_max=2)
    planner = PP2TickPlanner(cfg)
    # Tail state: req-0 on final Stage-1 phase while req-1 has 1 Stage-0 tick left.
    slots = {
        "req-0": PP2RequestSlot("req-0", 0, num_steps=2, te_state="TE_READY", phase=3),
        "req-1": PP2RequestSlot("req-1", 1, num_steps=2, te_state="TE_READY", phase=2),
    }
    p0 = planner.plan_tick(slots)
    assert p0.defer_vae_rid == "req-0"
    assert p0.finish_vae_rid is None
    planner.commit_tick(p0, slots)
    assert slots["req-0"].vae_deferred and not slots["req-0"].vae_done

    # Shared scheduler admits a burst of fresh requests, pushing rem_d0_after > drain_vae_1die_max.
    for i in range(2, 5):
        slots[f"req-{i}"] = PP2RequestSlot(f"req-{i}", i, num_steps=6, te_state="TE_READY", phase=0)
    # Tick p1 completes req-1's inline 2-die VAE; tick p2 safety-flushes deferred req-0.
    p1 = planner.plan_tick(slots)
    assert p1.finish_vae_rid == "req-1"
    planner.commit_tick(p1, slots)
    p2 = planner.plan_tick(slots)
    assert p2.finish_vae_rid == "req-0"
    planner.commit_tick(p2, slots)
    assert slots["req-0"].finished and slots["req-1"].finished


def test_commit_tick_rejects_replayed_plan_and_wrong_step_without_mutation():
    planner = PP2TickPlanner()
    slots = {"req-0": PP2RequestSlot("req-0", 0, num_steps=3, te_state="TE_READY", phase=0)}

    # Advance req-0 from phase 0 -> phase 2 (same even parity as phase 0).
    p0 = planner.plan_tick(slots)
    assert p0.tick_id == 0 and p0.stage0_step_idx == 0
    planner.commit_tick(p0, slots)
    p1 = planner.plan_tick(slots)
    assert p1.tick_id == 1 and p1.stage1_step_idx == 0
    planner.commit_tick(p1, slots)
    assert slots["req-0"].phase == 2 and planner.tick_id == 2

    before = _snapshot(planner, slots)
    # 1. Exact replay of stale phase-0 plan fails on tick_id.
    with pytest.raises(ValueError, match="tick_id"):
        planner.commit_tick(p0, slots)
    assert _snapshot(planner, slots) == before

    # 2. Replaying phase-0 step_idx with a forged current tick_id still fails on exact phase check.
    forged_even = replace(p0, tick_id=planner.tick_id)
    with pytest.raises(ValueError, match="expected phase 0"):
        planner.commit_tick(forged_even, slots)
    assert _snapshot(planner, slots) == before

    # 3. Same check for odd phase: advance to phase 3 and reject replayed stage1_step_idx=0.
    p2 = planner.plan_tick(slots)
    planner.commit_tick(p2, slots)
    assert slots["req-0"].phase == 3 and planner.tick_id == 3
    before_odd = _snapshot(planner, slots)
    forged_odd = replace(p1, tick_id=planner.tick_id)
    with pytest.raises(ValueError, match="expected phase 1"):
        planner.commit_tick(forged_odd, slots)
    assert _snapshot(planner, slots) == before_odd


def test_commit_tick_validation_is_atomic_before_mutating_any_slot():
    planner = PP2TickPlanner()
    slots = {
        "te1": PP2RequestSlot("te1", 0, num_steps=3, te_state="NEED_TE1", phase=0),
        "te0": PP2RequestSlot("te0", 1, num_steps=3, te_state="NEED_TE0", phase=0),
        "d1": PP2RequestSlot("d1", 2, num_steps=3, te_state="TE_READY", phase=1),
        "d0": PP2RequestSlot("d0", 3, num_steps=3, te_state="TE_READY", phase=2),
    }
    before = _snapshot(planner, slots)
    # te1, te0, and d1 are all valid, while d0 carries stale step_idx=0 (phase 0 != phase 2).
    bad_plan = PP2TickPlan(
        tick_id=0,
        stage1_te_rid="te1",
        stage0_te_rid="te0",
        stage1_dit_rid="d1",
        stage1_step_idx=0,
        stage0_dit_rid="d0",
        stage0_step_idx=0,
    )
    with pytest.raises(ValueError, match="expected phase 0"):
        planner.commit_tick(bad_plan, slots)
    # Earlier valid TE/DiT slots must not be partially mutated.
    assert _snapshot(planner, slots) == before


def test_commit_tick_rejects_structural_and_vae_violations_atomically():
    planner = PP2TickPlanner()
    slots = {
        "r0": PP2RequestSlot("r0", 0, num_steps=2, te_state="TE_READY", phase=4, vae_deferred=True, vae_done=False),
        "r1": PP2RequestSlot("r1", 1, num_steps=2, te_state="TE_READY", phase=3),
        "r2": PP2RequestSlot("r2", 2, num_steps=2, te_state="NEED_TE0", phase=0),
        "r3": PP2RequestSlot("r3", 3, num_steps=2, te_state="TE_READY", phase=0),
    }
    before = _snapshot(planner, slots)

    bad_plans = [
        # Same rid on both DiT stages.
        PP2TickPlan(tick_id=0, stage0_dit_rid="r1", stage0_step_idx=1, stage1_dit_rid="r1", stage1_step_idx=1),
        # Missing step_idx pairing.
        PP2TickPlan(tick_id=0, stage1_dit_rid="r1", stage1_step_idx=None),
        # Mixed 2-die finish and 1-die drain VAE.
        PP2TickPlan(
            tick_id=0,
            stage1_dit_rid="r1",
            stage1_step_idx=1,
            finish_vae_rid="r1",
            drain_1die_vae_rids=("r0",),
        ),
        # Stage 0 DiT and 1-die drain VAE cannot share Stage 0 in the same tick.
        PP2TickPlan(
            tick_id=0,
            stage0_dit_rid="r3",
            stage0_step_idx=0,
            drain_1die_vae_rids=("r0",),
        ),
        # Wrong TE state (r2 is NEED_TE0, not NEED_TE1).
        PP2TickPlan(tick_id=0, stage1_te_rid="r2"),
        # Deferring a request that is not completing Stage 1 on this tick.
        PP2TickPlan(tick_id=0, defer_vae_rid="r2"),
        # Finishing VAE on an unfinished request that is not completing Stage 1 on this tick.
        PP2TickPlan(tick_id=0, finish_vae_rid="r2"),
        # Final Stage 1 phase without finish_vae_rid or defer_vae_rid cannot skip VAE.
        PP2TickPlan(tick_id=0, stage1_dit_rid="r1", stage1_step_idx=1),
    ]
    for bad in bad_plans:
        with pytest.raises(ValueError):
            planner.commit_tick(bad, slots)
        assert _snapshot(planner, slots) == before


def test_config_and_slot_validation():
    with pytest.raises(ValueError, match="q_dit"):
        PP2ScheduleConfig(q_dit=0)
    with pytest.raises(ValueError, match="drain_vae_1die_max"):
        PP2ScheduleConfig(drain_vae_1die_max=-1)
    with pytest.raises(ValueError, match="num_steps"):
        PP2RequestSlot("bad", 0, num_steps=0)
    with pytest.raises(ValueError, match="phase"):
        PP2RequestSlot("bad", 0, num_steps=2, phase=-1)
    with pytest.raises(ValueError, match="phase"):
        PP2RequestSlot("bad", 0, num_steps=2, phase=5)
