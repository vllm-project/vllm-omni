# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 CPU tests for the deterministic zero-staleness 2-stage PP=2 1F1B tick planner."""

from __future__ import annotations

import pytest

from vllm_omni.diffusion.models.minimax_h3.pp2_scheduler import (
    PP2Policy,
    PP2RequestSlot,
    PP2ScheduleConfig,
    PP2TickPlan,
    PP2TickPlanner,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _simulate_workload(
    *,
    num_requests: int,
    concurrency: int,
    num_steps: int = 6,
    config: PP2ScheduleConfig | None = None,
    sequential_indices: set[int] | None = None,
) -> dict[str, int]:
    """Run a closed-loop client simulation and assert all zero-staleness invariants."""
    cfg = config or PP2ScheduleConfig()
    planner0 = PP2TickPlanner(cfg)
    planner1 = PP2TickPlanner(cfg)
    slots0: dict[str, PP2RequestSlot] = {}
    slots1: dict[str, PP2RequestSlot] = {}
    seq_idx = sequential_indices or set()

    next_req = 0
    completed: set[str] = set()
    dit_ticks = 0
    dual_dit_ticks = 0
    cross_die_deps = 0
    max_live_h_mid = 0
    te_on_vae_ticks = 0
    drain_1die_count = 0
    mixed_seq_t2i_ticks = 0
    seq_dit_ticks = 0
    max_concurrent_seq = 0
    mixed_vae_ticks = 0
    step_history: dict[str, list[tuple[int, int]]] = {}

    def admit_up_to_concurrency() -> None:
        nonlocal next_req
        in_flight = sum(1 for s in slots0.values() if not s.finished)
        while next_req < num_requests and in_flight < min(concurrency, cfg.q_admit):
            rid = f"req-{next_req:03d}"
            is_seq = next_req in seq_idx
            slots0[rid] = PP2RequestSlot(rid, next_req, num_steps, is_sequential=is_seq)
            slots1[rid] = PP2RequestSlot(rid, next_req, num_steps, is_sequential=is_seq)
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
            assert s0.phase % 2 == 0
            step_history[p0.stage0_dit_rid].append((0, s0.phase))
        if p0.stage1_dit_rid is not None:
            s1 = slots0[p0.stage1_dit_rid]
            assert s1.te_state == "TE_READY"
            assert s1.phase % 2 == 1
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

        scheduled_rids = [
            rid for rid in (p0.stage0_dit_rid, p0.stage1_dit_rid, p0.stage0_te_rid, p0.stage1_te_rid) if rid is not None
        ]
        if scheduled_rids:
            seq_flags = {slots0[rid].is_sequential for rid in scheduled_rids}
            if len(seq_flags) > 1:
                mixed_seq_t2i_ticks += 1
        dit_rids = [rid for rid in (p0.stage0_dit_rid, p0.stage1_dit_rid) if rid is not None]
        if any(slots0[rid].is_sequential for rid in dit_rids):
            seq_dit_ticks += 1

        planner0.commit_tick(p0, slots0)
        planner1.commit_tick(p1, slots1)

        live_h_mid = sum(1 for s in slots0.values() if not s.dit_finished and (s.phase % 2) == 1)
        max_live_h_mid = max(max_live_h_mid, live_h_mid)
        in_flight_seq = sum(1 for s in slots0.values() if s.is_sequential and s.phase > 0 and not s.dit_finished)
        max_concurrent_seq = max(max_concurrent_seq, in_flight_seq)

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
        "mixed_seq_t2i_ticks": mixed_seq_t2i_ticks,
        "seq_dit_ticks": seq_dit_ticks,
        "max_concurrent_seq": max_concurrent_seq,
        "mixed_vae_ticks": mixed_vae_ticks,
    }


@pytest.mark.parametrize("num_requests", [1, 2, 5, 10, 15, 20])
def test_decoupled_1f1b_hits_exact_lower_bound_and_bounds_h_mid(num_requests):
    stats = _simulate_workload(num_requests=num_requests, concurrency=5, num_steps=6)
    expected_min_ticks = 6 * num_requests + 1 if num_requests >= 2 else 12
    assert stats["dit_ticks"] == expected_min_ticks
    assert stats["max_live_h_mid"] <= 2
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


@pytest.mark.parametrize("policy", ["1f1b_decoupled", "1f1b_finish_first", "1f1b_lowest_step"])
def test_all_policies_preserve_zero_staleness_and_complete(policy: PP2Policy):
    stats = _simulate_workload(
        num_requests=10,
        concurrency=5,
        num_steps=6,
        config=PP2ScheduleConfig(policy=policy),
    )
    assert stats["dit_ticks"] == 6 * 10 + 1
    assert stats["dual_dit_ticks"] == 59
    assert stats["max_live_h_mid"] <= 3
    assert stats["mixed_vae_ticks"] == 0


def test_sequential_edit_requests_do_not_interleave_with_t2i():
    stats = _simulate_workload(
        num_requests=6,
        concurrency=5,
        num_steps=4,
        sequential_indices={2, 4},
    )
    assert stats["mixed_seq_t2i_ticks"] == 0
    assert stats["seq_dit_ticks"] == 2 * 2 * 4
    assert stats["max_concurrent_seq"] == 1
    assert stats["mixed_vae_ticks"] == 0


def test_drain_1die_and_2die_finish_vae_are_mutually_exclusive():
    planner = PP2TickPlanner(PP2ScheduleConfig(q_dit=3, q_admit=5, drain_vae_1die_max=2))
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
    cfg = PP2ScheduleConfig(q_dit=3, q_admit=5, drain_vae_1die_max=2)
    planner = PP2TickPlanner(cfg)
    # Create a tail state where req-0 is on its final Stage-1 phase while req-1 has 1 Stage-0 tick left.
    slots = {
        "req-0": PP2RequestSlot("req-0", 0, num_steps=2, te_state="TE_READY", phase=3),
        "req-1": PP2RequestSlot("req-1", 1, num_steps=2, te_state="TE_READY", phase=2),
    }
    p0 = planner.plan_tick(slots)
    assert p0.defer_vae_rid == "req-0"
    assert p0.finish_vae_rid is None
    planner.commit_tick(p0, slots)
    assert slots["req-0"].vae_deferred and not slots["req-0"].vae_done

    # Now a burst of fresh online requests arrives, pushing rem_d0_after > drain_vae_1die_max.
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


def test_config_and_slot_validation():
    with pytest.raises(ValueError, match="q_dit"):
        PP2ScheduleConfig(q_dit=0)
    with pytest.raises(ValueError, match="q_admit"):
        PP2ScheduleConfig(q_dit=3, q_admit=2)
    with pytest.raises(ValueError, match="drain_vae_1die_max"):
        PP2ScheduleConfig(drain_vae_1die_max=-1)
    with pytest.raises(ValueError, match="num_steps"):
        PP2RequestSlot("bad", 0, num_steps=0)
