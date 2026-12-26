# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic zero-staleness 2-stage PP=2 1F1B tick planner for MiniMax-H3-Image.

This module implements the pure, device-agnostic scheduling core for 2-stage
Pipeline Parallelism (PP=2, 25/25 DiT + 25/25 Text Encoder + 2-die/1-die VAE)
used on dual-die accelerators (e.g., Ascend A3 / dual-GPU serving):

- Every request advances through exact, non-stale denoising steps:
    ``te_state``: ``NEED_TE0`` (Stage 0) -> ``NEED_TE1`` (Stage 1) -> ``TE_READY``
    ``phase``:    ``0`` (Stage 0 step 0) -> ``1`` (Stage 1 step 0) -> ...
                  -> ``2 * num_steps - 1`` (Stage 1 final step).
  Step ``t`` on Stage 0 strictly consumes the completed velocity update from
  step ``t - 1`` on Stage 1 (zero stale-feature PipeFusion).
- Both ranks run identical :class:`PP2TickPlanner` instances over mirrored
  :class:`PP2RequestSlot` state, guaranteeing bit-identical tick decisions
  without coordinator RPC overhead.
- With ``q_admit=5`` and ``q_dit=3`` under the default ``1f1b_decoupled``
  policy, ``C=5 x N`` executes the theoretical minimum ``6 * N + 1`` DiT ticks
  (for 6-step denoising: ``91`` DiT ticks, ``89/91`` dual-stage overlap, and
  ``0`` steady-state cross-stage dependencies once ``>= 3`` prompts are
  ``TE_READY``) while bounding Stage 1 live intermediate activations
  (``h_mid``) to at most ``2`` requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TEState = Literal["NEED_TE0", "NEED_TE1", "TE_READY"]
PP2Policy = Literal["1f1b_decoupled", "1f1b_finish_first", "1f1b_lowest_step"]


@dataclass(frozen=True)
class PP2ScheduleConfig:
    """Configuration for :class:`PP2TickPlanner`."""

    policy: PP2Policy = "1f1b_decoupled"
    q_dit: int = 3
    q_admit: int = 5
    drain_vae_1die_max: int = 3
    te_vae_decouple: bool = True

    def __post_init__(self) -> None:
        if self.q_dit < 1:
            raise ValueError(f"q_dit must be >= 1, got {self.q_dit}")
        if self.q_admit < self.q_dit:
            raise ValueError(f"q_admit ({self.q_admit}) must be >= q_dit ({self.q_dit})")
        if self.drain_vae_1die_max < 0:
            raise ValueError(f"drain_vae_1die_max must be >= 0, got {self.drain_vae_1die_max}")


@dataclass
class PP2RequestSlot:
    """Deterministic per-request scheduling state mirrored on Stage 0 and Stage 1."""

    request_id: str
    admit_seq: int
    num_steps: int
    te_state: TEState = "NEED_TE0"
    phase: int = 0
    is_sequential: bool = False
    vae_deferred: bool = False
    vae_done: bool = False

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")

    @property
    def total_phases(self) -> int:
        return 2 * self.num_steps

    @property
    def dit_finished(self) -> bool:
        return self.phase >= self.total_phases

    @property
    def finished(self) -> bool:
        return self.dit_finished and (not self.vae_deferred or self.vae_done)

    @property
    def completed_steps(self) -> int:
        return self.phase // 2


@dataclass(frozen=True)
class PP2TickPlan:
    """Synchronized execution plan for one PP=2 tick (identical on Stage 0 and Stage 1)."""

    tick_id: int
    stage0_dit_rid: str | None = None
    stage1_dit_rid: str | None = None
    stage0_te_rid: str | None = None
    stage1_te_rid: str | None = None
    finish_vae_rid: str | None = None
    defer_vae_rid: str | None = None
    drain_1die_vae_rids: tuple[str, ...] = ()
    stage0_step_idx: int | None = None
    stage1_step_idx: int | None = None
    has_cross_die_dep: bool = False

    @property
    def is_empty(self) -> bool:
        return (
            self.stage0_dit_rid is None
            and self.stage1_dit_rid is None
            and self.stage0_te_rid is None
            and self.stage1_te_rid is None
            and self.finish_vae_rid is None
            and not self.drain_1die_vae_rids
        )

    @property
    def is_te_only_tick(self) -> bool:
        return (
            self.stage0_dit_rid is None
            and self.stage1_dit_rid is None
            and (self.stage0_te_rid is not None or self.stage1_te_rid is not None)
        )


class PP2TickPlanner:
    """Deterministic 2-stage 1F1B tick planner shared identically across Stage 0 and Stage 1.

    Invariants guaranteed on every tick:
    1. ``stage0_dit_rid != stage1_dit_rid`` (even phase vs odd phase partition).
    2. ``stage0_te_rid != stage1_te_rid`` (``NEED_TE0`` vs ``NEED_TE1`` partition).
    3. Exact zero staleness: every request strictly traverses phases
       ``0, 1, 2, ..., 2 * num_steps - 1`` in order; step ``t`` never starts on
       Stage 0 before Stage 1 completes step ``t - 1``.
    4. ``is_sequential=True`` requests (e.g., multi-reference edit jobs) never
       interleave with concurrent text-to-image waves; in-flight T2I jobs drain
       first.
    5. Under ``1f1b_decoupled`` with ``q_admit=5, q_dit=3``, ``C=5 x N`` executes
       the theoretical lower bound ``6 * N + 1`` DiT ticks (for 6 steps) while
       bounding Stage 1 live intermediate activations to at most ``2`` requests.
    """

    def __init__(self, config: PP2ScheduleConfig | None = None) -> None:
        self.config: PP2ScheduleConfig = config or PP2ScheduleConfig()
        self.policy: PP2Policy = self.config.policy
        self.q_dit: int = self.config.q_dit
        self.q_admit: int = self.config.q_admit
        self.drain_vae_1die_max: int = self.config.drain_vae_1die_max
        self.te_vae_decouple: bool = self.config.te_vae_decouple
        self.tick_id: int = 0
        self.prev_stage1_dit_rid: str | None = None
        self._prev_was_vae: bool = False

    def plan_tick(self, slots: dict[str, PP2RequestSlot]) -> PP2TickPlan:
        """Compute the next synchronized :class:`PP2TickPlan` without mutating ``slots``."""
        active = [s for s in slots.values() if not s.finished]
        if not active:
            return PP2TickPlan(tick_id=self.tick_id)

        # Isolate sequential (edit) requests from concurrent T2I 1F1B waves cleanly.
        seq_slots = [s for s in active if s.is_sequential]
        t2i_slots = [s for s in active if not s.is_sequential]
        if seq_slots:
            started_t2i = [s for s in t2i_slots if s.phase > 0 or s.te_state != "NEED_TE0"]
            if started_t2i:
                pool = started_t2i
            else:
                seq_slots.sort(key=lambda s: s.admit_seq)
                pool = [seq_slots[0]]
        else:
            pool = t2i_slots

        # Exclude DiT-completed requests awaiting deferred 1-stage VAE from DiT/TE scheduling.
        dit_pool = [s for s in pool if not s.dit_finished]

        # 1. Select Stage 1 DiT job (odd phase, TE_READY): always highest phase so
        #    Stage 1 drains immediately and bounds live h_mid count to <= 2.
        d1_cands = [s for s in dit_pool if s.te_state == "TE_READY" and (s.phase % 2) == 1]
        stage1_dit: PP2RequestSlot | None = None
        if d1_cands:
            d1_cands.sort(key=lambda s: (-s.phase, s.admit_seq))
            stage1_dit = d1_cands[0]

        # 2. Select Stage 0 DiT job (even phase, TE_READY).
        d0_cands = [s for s in dit_pool if s.te_state == "TE_READY" and (s.phase % 2) == 0]
        stage0_dit: PP2RequestSlot | None = None
        if d0_cands:
            if self.policy == "1f1b_decoupled":
                total_rem = sum(s.total_phases - s.phase for s in dit_pool)
                t_min = total_rem // 2 + 1
                hard_crit = [s for s in d0_cands if (s.total_phases - s.phase) >= t_min]
                if hard_crit:
                    hard_crit.sort(key=lambda s: (-(s.total_phases - s.phase), s.admit_seq))
                    stage0_dit = hard_crit[0]
                else:
                    in_dit = [s for s in dit_pool if s.phase > 0]
                    if len(dit_pool) > self.q_dit + 1:
                        if len(in_dit) >= self.q_dit:
                            started_even = [s for s in d0_cands if s.phase > 0]
                            if started_even:
                                d0_cands = started_even
                        non_dep = [s for s in d0_cands if s.request_id != self.prev_stage1_dit_rid]
                        pool0 = non_dep if non_dep else d0_cands
                        pool0.sort(key=lambda s: (s.total_phases - s.phase, s.admit_seq))
                    else:
                        non_dep = [s for s in d0_cands if s.request_id != self.prev_stage1_dit_rid]
                        pool0 = non_dep if non_dep else d0_cands
                        pool0.sort(key=lambda s: (-(s.total_phases - s.phase), s.admit_seq))
                    stage0_dit = pool0[0]
            elif self.policy == "1f1b_lowest_step":
                non_dep = [s for s in d0_cands if s.request_id != self.prev_stage1_dit_rid]
                pool0 = non_dep if non_dep else d0_cands
                pool0.sort(key=lambda s: (s.phase, s.admit_seq))
                stage0_dit = pool0[0]
            else:
                d0_cands.sort(key=lambda s: (-s.phase, s.admit_seq))
                stage0_dit = d0_cands[0]

        # 3. Piggyback TE_0 (Stage 0) and TE_1 (Stage 1) for earliest waiting requests.
        te0_cands = sorted((s for s in dit_pool if s.te_state == "NEED_TE0"), key=lambda s: s.admit_seq)
        stage0_te = te0_cands[0] if te0_cands else None

        te1_cands = sorted((s for s in dit_pool if s.te_state == "NEED_TE1"), key=lambda s: s.admit_seq)
        stage1_te = te1_cands[0] if te1_cands else None

        # 4. Trailing 1-stage VAE drain hiding with online-arrival safety flush.
        drain_max = self.drain_vae_1die_max
        deferred_pool = sorted(
            (s for s in active if s.dit_finished and s.vae_deferred and not s.vae_done),
            key=lambda s: s.admit_seq,
        )
        dit_pool_cnt = len(dit_pool)
        rem_d0_before = sum((s.total_phases - s.phase) // 2 for s in dit_pool)
        rem_d0_after = rem_d0_before - (1 if stage0_dit is not None else 0)

        finish_vae_rid: str | None = None
        defer_vae_rid: str | None = None
        drain_1die_vae_rids: tuple[str, ...] = ()
        if stage0_dit is None and stage1_dit is not None and deferred_pool:
            drain_1die_vae_rids = tuple(s.request_id for s in deferred_pool)

        if stage1_dit is not None and (stage1_dit.phase + 1) >= stage1_dit.total_phases:
            can_defer = bool(drain_1die_vae_rids) or (
                drain_max > 0
                and stage0_dit is not None
                and dit_pool_cnt <= max(1, self.q_admit - 1)
                and rem_d0_after <= drain_max
                and len(deferred_pool) < drain_max
            )
            if can_defer:
                defer_vae_rid = stage1_dit.request_id
            else:
                finish_vae_rid = stage1_dit.request_id

        if (
            finish_vae_rid is None
            and not drain_1die_vae_rids
            and deferred_pool
            and (rem_d0_after > drain_max or (stage0_dit is None and stage1_dit is None))
        ):
            finish_vae_rid = deferred_pool[0].request_id

        # 5. Zero-bubble TE / 2-die VAE decoupling when >= 2 TE_READY slots remain.
        if self.te_vae_decouple and stage0_dit is not None and stage1_dit is not None:
            n_te_ready_after = sum(
                1
                for s in dit_pool
                if s.te_state == "TE_READY" and s.request_id != finish_vae_rid and s.request_id != defer_vae_rid
            )
            if finish_vae_rid is not None and n_te_ready_after >= 2:
                if stage0_te is not None and len(te0_cands) == 1:
                    stage0_te = None
                if stage1_te is not None and len(te1_cands) == 1:
                    stage1_te = None
            elif (
                finish_vae_rid is None
                and not self._prev_was_vae
                and stage1_te is not None
                and len(te1_cands) == 1
                and n_te_ready_after >= self.q_dit
            ):
                vae_imminent = any(s.te_state == "TE_READY" and (s.total_phases - s.phase) <= 3 for s in dit_pool)
                if vae_imminent:
                    stage1_te = None

        has_dep = stage0_dit is not None and stage0_dit.request_id == self.prev_stage1_dit_rid
        plan = PP2TickPlan(
            tick_id=self.tick_id,
            stage0_dit_rid=stage0_dit.request_id if stage0_dit is not None else None,
            stage1_dit_rid=stage1_dit.request_id if stage1_dit is not None else None,
            stage0_te_rid=stage0_te.request_id if stage0_te is not None else None,
            stage1_te_rid=stage1_te.request_id if stage1_te is not None else None,
            finish_vae_rid=finish_vae_rid,
            defer_vae_rid=defer_vae_rid,
            drain_1die_vae_rids=drain_1die_vae_rids,
            stage0_step_idx=(stage0_dit.phase // 2) if stage0_dit is not None else None,
            stage1_step_idx=(stage1_dit.phase // 2) if stage1_dit is not None else None,
            has_cross_die_dep=has_dep,
        )
        assert plan.stage0_dit_rid is None or plan.stage0_dit_rid != plan.stage1_dit_rid
        assert plan.stage0_te_rid is None or plan.stage0_te_rid != plan.stage1_te_rid
        assert not (plan.finish_vae_rid is not None and plan.drain_1die_vae_rids)
        return plan

    def commit_tick(self, plan: PP2TickPlan, slots: dict[str, PP2RequestSlot]) -> None:
        """Advance slot states deterministically on both ranks after tick + P2P complete."""
        if plan.stage1_te_rid is not None:
            s = slots[plan.stage1_te_rid]
            assert s.te_state == "NEED_TE1"
            s.te_state = "TE_READY"
        if plan.stage0_te_rid is not None:
            s = slots[plan.stage0_te_rid]
            assert s.te_state == "NEED_TE0"
            s.te_state = "NEED_TE1"
        if plan.stage1_dit_rid is not None:
            s = slots[plan.stage1_dit_rid]
            assert (s.phase % 2) == 1
            s.phase += 1
        if plan.stage0_dit_rid is not None:
            s = slots[plan.stage0_dit_rid]
            assert (s.phase % 2) == 0
            s.phase += 1
        if plan.defer_vae_rid is not None:
            slots[plan.defer_vae_rid].vae_deferred = True
        for drain_rid in plan.drain_1die_vae_rids:
            slots[drain_rid].vae_done = True
        if plan.finish_vae_rid is not None and plan.finish_vae_rid in slots:
            slots[plan.finish_vae_rid].vae_done = True
        self._prev_was_vae = plan.finish_vae_rid is not None
        self.prev_stage1_dit_rid = None if plan.finish_vae_rid is not None else plan.stage1_dit_rid
        self.tick_id += 1


__all__ = [
    "PP2Policy",
    "PP2RequestSlot",
    "PP2ScheduleConfig",
    "PP2TickPlan",
    "PP2TickPlanner",
    "TEState",
]
