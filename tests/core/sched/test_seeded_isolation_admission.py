# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-level admission tests for seeded-request isolation.

The pure decision-table tests in ``test_seeded_isolation.py`` do not exercise
upstream admission. These tests drive the real ``OmniARScheduler.schedule()``
wrapper with the vLLM admission condition copied from
``vllm/v1/core/sched/scheduler.py`` (0.33, L1062-1082):

    # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
    # in `running` but still hold a model-runner request slot.
    num_running = len(self.running) + self.num_waiting_for_streaming_input
    if num_running >= self.max_num_active_reqs:
        break

A paused streaming session therefore counts against the solo cap; if the cap is
``1`` the seeded request is never admitted while the unrelated session stays
parked (review P2 on #9937).
"""

from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar

import vllm_omni.core.sched.omni_ar_scheduler as ar_sched_mod
from tests.helpers.duplex_scheduler import (
    append_duplex_frame,
    engine_step,
    join_duplex_sessions,
    make_engine_duplex_scheduler,
)
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Params:
    def __init__(self, seed: int | None = None, extra_args: dict | None = None) -> None:
        self.seed = seed
        self.extra_args = extra_args


class _StubRequest:
    """Request stub carrying the fields the scheduler and the queues read.

    ``seed`` defaults to a client-marked seed; pass ``stage_default=True`` for a
    request whose seed came from ``default_sampling_params`` (unmarked).
    """

    def __init__(
        self,
        request_id: str,
        seed: int | None = None,
        status: RequestStatus = RequestStatus.WAITING,
        *,
        stage_default: bool = False,
        num_computed_tokens: int = 0,
    ) -> None:
        self.request_id = request_id
        self.status = status
        self.resumable = False
        self.rank: int | None = None
        self.num_computed_tokens = num_computed_tokens
        self.priority = 0
        self.arrival_time = 0.0
        extra_args = None
        if seed is not None and not stage_default:
            extra_args = {"omni_user_seed": True}
        self.sampling_params = _Params(seed, extra_args)

    def __lt__(self, other: _StubRequest) -> bool:
        return (self.priority, self.arrival_time) < (other.priority, other.arrival_time)


def _make_scheduler(
    *, parked: int, waiting, kv_holding=(), reserved_slots: int = 0, adapter_parked_running=(), cls=OmniARScheduler
) -> OmniARScheduler:
    """Real scheduler wrapper with the surface ``schedule()`` reads."""
    scheduler = cls.__new__(cls)
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
    for request in waiting:
        scheduler.waiting.add_request(request)
    scheduler.kv_holding_waiting = create_request_queue(SchedulingPolicy.FCFS)
    for request in kv_holding:
        # KV-holding stubs own blocks, which upstream reports through
        # ``num_computed_tokens > 0``; the restore path uses that classification.
        if getattr(request, "num_computed_tokens", 0) == 0:
            request.num_computed_tokens = 1
        scheduler.kv_holding_waiting.add_request(request)
    scheduler.deferred_waiting = set()
    scheduler.running = []
    scheduler.requests = {request.request_id: request for request in (*waiting, *kv_holding)}
    scheduler.num_waiting_for_streaming_input = parked
    scheduler.max_num_active_reqs = 8
    scheduler.max_num_running_reqs = 8
    scheduler.input_coordinator = None
    from types import SimpleNamespace

    scheduler.chunk_transfer_adapter = SimpleNamespace(
        waiting_for_chunk_running_requests=list(adapter_parked_running),
        _held_non_active=[],
    )
    scheduler.use_v2_model_runner = reserved_slots > 0
    for name in (
        "_drop_aborted_queued_requests",
        "_process_pending_omni_inputs",
        "_resync_streaming_input_counter",
        "_drop_talker_drafts_if_prefill_pending",
        "_restore_omni_wait_queues",
    ):
        setattr(scheduler, name, lambda *args, **kwargs: None)
    scheduler._should_defer_waiting_admission = lambda: False
    scheduler._async_chunk_transport_enabled = lambda: reserved_slots > 0
    scheduler._get_async_chunk_reserved_running_slots = lambda: reserved_slots
    scheduler._enforce_kstep_span_uniformity = lambda output: None
    scheduler._postprocess_omni_schedule_output = lambda *args, **kwargs: None
    scheduler.get_finished_requests_needing_kv_transfer = lambda: {}
    scheduler._wrap_omni_scheduler_output = lambda output, **kwargs: output
    return scheduler


def _run_schedule(scheduler: OmniARScheduler, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run ``OmniARScheduler.schedule`` with the upstream admission condition."""
    seen: dict = {
        "limit": None,
        "admitted": None,
        "waiting_len": None,
        "kv_len": None,
        "waiting_ids": None,
        "kv_ids": None,
    }

    def upstream_schedule(_self, _throttle_prefills: bool = False):
        seen["limit"] = scheduler.max_num_active_reqs
        seen["waiting_len"] = len(scheduler.waiting)
        seen["kv_len"] = len(scheduler.kv_holding_waiting)
        seen["waiting_ids"] = [request.request_id for request in scheduler.waiting]
        seen["kv_ids"] = [request.request_id for request in scheduler.kv_holding_waiting]
        # The ``not len(scheduler.waiting)`` guard is a test-only divergence: the
        # real upstream breaks out of its admission loop when the queue is empty,
        # while this stub has to return before popping. Keep it when editing.
        num_running = len(scheduler.running) + scheduler.num_waiting_for_streaming_input
        if num_running >= scheduler.max_num_active_reqs or not len(scheduler.waiting):
            seen["admitted"] = None
            return seen
        request = scheduler.waiting.pop_request()
        scheduler.running.append(request)
        seen["admitted"] = request.request_id
        return seen

    monkeypatch.setattr(ar_sched_mod.VLLMScheduler, "schedule", upstream_schedule)
    OmniARScheduler.schedule(scheduler)
    return seen


@pytest.mark.parametrize("resumable", [False, True])
def test_near_full_talker_refill_preserves_drafts_for_one_step(monkeypatch, resumable):
    incoming = _StubRequest("incoming")
    incoming.arrival_time = 10.0
    incoming.resumable = resumable
    scheduler = _make_scheduler(parked=0, waiting=[incoming])
    scheduler.max_num_running_reqs = scheduler.max_num_active_reqs = 16
    scheduler.num_spec_tokens = 15
    scheduler.max_model_len = 4096
    scheduler._talker_kstep_armed = lambda: True
    scheduler._talker_refill_coalesce = True
    scheduler._last_talker_refill_deferred = False
    scheduler.running = [
        SimpleNamespace(
            request_id=f"active-{i}",
            resumable=False,
            num_in_flight_tokens=0,
            num_computed_tokens=100,
            num_tokens=101,
            prompt_token_ids=[0] * 50,
            spec_token_ids=[1] * 15,
        )
        for i in range(15)
    ]
    active = scheduler.running.copy()
    del scheduler._drop_talker_drafts_if_prefill_pending
    monkeypatch.setattr(ar_sched_mod.time, "time", lambda: 10.2)
    first_step = _run_schedule(scheduler, monkeypatch)
    if resumable:
        assert first_step["admitted"] == "incoming"
        assert all(not request.spec_token_ids for request in active)
    else:
        assert first_step["admitted"] is None
        assert list(scheduler.waiting) == [incoming]
        assert all(len(request.spec_token_ids) == 15 for request in active)
        assert _run_schedule(scheduler, monkeypatch)["admitted"] == "incoming"
        assert all(not request.spec_token_ids for request in active)


def test_seeded_request_is_admitted_while_a_streaming_session_is_parked(monkeypatch) -> None:
    """Regression for review P2: a parked session must not consume the solo slot."""
    seeded = _StubRequest("seeded", seed=42)
    scheduler = _make_scheduler(parked=1, waiting=[seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["admitted"] == "seeded"
    assert [request.request_id for request in scheduler.running] == ["seeded"]
    assert seen["limit"] == 2  # one executing slot on top of one parked session


def test_solo_step_without_parked_sessions_keeps_the_single_slot(monkeypatch) -> None:
    seeded = _StubRequest("seeded", seed=42)
    scheduler = _make_scheduler(parked=0, waiting=[seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["admitted"] == "seeded"
    assert seen["limit"] == 1


def test_parked_slots_are_added_per_session(monkeypatch) -> None:
    seeded = _StubRequest("seeded", seed=0)  # seed 0 is an explicit seed
    scheduler = _make_scheduler(parked=3, waiting=[seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["admitted"] == "seeded"
    assert seen["limit"] == 4


def test_async_reservation_bounds_the_parked_aware_limit(monkeypatch) -> None:
    """The parked-aware solo budget is capped by the async-reserved capacity."""
    seeded = _StubRequest("seeded", seed=42)
    scheduler = _make_scheduler(parked=1, waiting=[seeded], reserved_slots=6)

    seen = _run_schedule(scheduler, monkeypatch)

    # original 8 - 6 reserved = 2, and 1 + 1 parked = 2: both fit, so the
    # seeded request gets its executing slot.
    assert seen["limit"] == 2
    assert seen["admitted"] == "seeded"


def test_async_reservation_can_still_block_the_solo_step(monkeypatch) -> None:
    """When reservations leave one slot, the parked session legitimately takes it."""
    seeded = _StubRequest("seeded", seed=42)
    scheduler = _make_scheduler(parked=1, waiting=[seeded], reserved_slots=7)

    seen = _run_schedule(scheduler, monkeypatch)

    # original 8 - 7 reserved = 1, below 1 + 1 parked: capacity wins and the
    # seeded request waits for the reservation to be released.
    assert seen["limit"] == 1
    assert seen["admitted"] is None


def test_parked_sessions_at_capacity_keep_the_solo_step_blocked(monkeypatch) -> None:
    """A full parked set must not let the solo budget exceed the worker capacity."""
    seeded = _StubRequest("seeded", seed=42)
    scheduler = _make_scheduler(parked=8, waiting=[seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    # 8 parked sessions fill the configured 8 active requests: the parked-aware
    # budget is capped at the original limit and nothing else is admitted.
    assert seen["limit"] == 8
    assert seen["admitted"] is None
    assert scheduler.running == []


def test_idle_seeded_session_does_not_block_unrelated_work(monkeypatch) -> None:
    """A parked seeded session awaits client input; it must not hide the waiting queue."""
    idle_seeded = _StubRequest("seeded-session", seed=42, status=RequestStatus.WAITING_FOR_STREAMING_REQ)
    plain = _StubRequest("plain")
    scheduler = _make_scheduler(parked=1, waiting=[plain])
    scheduler.kv_holding_waiting.add_request(idle_seeded)

    seen = _run_schedule(scheduler, monkeypatch)

    # The idle session is not runnable, so the step is a normal admission and
    # the unrelated request runs while the seeded client stays idle.
    assert seen["admitted"] == "plain"
    assert seen["limit"] == 8


def test_seeded_request_parked_in_the_adapter_keeps_isolation(monkeypatch) -> None:
    """A seeded running request parked for chunk processing still owns the step."""
    seeded = _StubRequest("seeded", seed=42, status=RequestStatus.RUNNING)
    plain = _StubRequest("plain")
    scheduler = _make_scheduler(parked=0, waiting=[plain], adapter_parked_running=[seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    # Admission is deferred: the seeded request is restored at the end of the
    # step, and admitting the plain request now would co-batch them.
    assert seen["admitted"] is None
    assert scheduler.running == []


def test_unseeded_adapter_park_still_counts_as_busy(monkeypatch) -> None:
    """An unseeded runner parked for the step must block the seeded solo admission."""
    parked_plain = _StubRequest("parked-plain", status=RequestStatus.RUNNING)
    seeded = _StubRequest("seeded", seed=42)
    scheduler = _make_scheduler(parked=0, waiting=[seeded], adapter_parked_running=[parked_plain])

    seen = _run_schedule(scheduler, monkeypatch)

    # The engine is busy: solo-admitting now would co-batch the seeded request
    # with the parked one once the step restores it.
    assert seen["admitted"] is None
    assert seen["limit"] == 8


def test_seeded_request_parked_in_the_coordinator_keeps_isolation(monkeypatch) -> None:
    """The native-coordinator park has the same contract as the adapter park."""
    from types import SimpleNamespace

    seeded = _StubRequest("seeded", seed=42, status=RequestStatus.RUNNING)
    plain = _StubRequest("plain")
    scheduler = _make_scheduler(parked=0, waiting=[plain])
    scheduler.chunk_transfer_adapter = None
    scheduler.input_coordinator = SimpleNamespace(_waiting_for_chunk_running=[seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["admitted"] is None


def test_resumed_seeded_session_waits_for_running_work(monkeypatch) -> None:
    """Once the session resumes it is runnable again and waits for the engine to drain."""
    running_plain = _StubRequest("plain", status=RequestStatus.RUNNING)
    resumed_seeded = _StubRequest("seeded-session", seed=42)
    scheduler = _make_scheduler(parked=0, waiting=[resumed_seeded])
    scheduler.running.append(running_plain)

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["admitted"] is None
    assert [request.request_id for request in scheduler.running] == ["plain"]


def test_unseeded_traffic_keeps_the_original_limit(monkeypatch) -> None:
    plain = _StubRequest("plain")
    scheduler = _make_scheduler(parked=2, waiting=[plain])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["admitted"] == "plain"
    assert seen["limit"] == 8


def test_kv_holding_seeded_request_is_promoted_before_a_fresh_one() -> None:
    """Review P2: upstream drains KV-holding requests first, so must the policy."""
    fresh = _StubRequest("seeded-fresh", seed=7)
    resumed = _StubRequest("seeded-kv", seed=9)
    scheduler = _make_scheduler(parked=0, waiting=[fresh], kv_holding=[resumed])

    promoted = scheduler._promote_seeded_request()
    assert promoted is not None and promoted[0] == "kv_holding"
    assert scheduler.kv_holding_waiting.peek_request() is resumed
    assert scheduler.waiting.peek_request() is fresh


def test_solo_step_hides_the_waiting_queue_when_promoting_kv_holding(monkeypatch) -> None:
    """A fresh request that cannot allocate must not hide a runnable KV-holding one.

    The promoted KV-holding request keeps its queue; the fresh ``waiting`` queue
    is the one emptied for the solo step, so the engine cannot livelock on a
    request whose prefill allocation keeps failing.
    """
    fresh = _StubRequest("seeded-fresh", seed=7)
    resumed = _StubRequest("seeded-kv", seed=9)
    scheduler = _make_scheduler(parked=0, waiting=[fresh], kv_holding=[resumed])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["waiting_len"] == 0
    assert seen["kv_len"] == 1
    # The stub only admits from ``waiting``; the point is that the fresh queue
    # is hidden and the KV-holding request stays eligible.
    assert seen["admitted"] is None


def test_stage_default_seed_keeps_normal_admission(monkeypatch) -> None:
    """Review P1: a deploy-level ``default_sampling_params.seed`` is not an opt-in.

    Those seeds are copied into every request by the serving layer, so treating
    them as seeded would serialize the whole AR engine and drop ``max_num_seqs``
    to one on the shipped configs that set them.
    """
    plain = _StubRequest("plain")
    default_seeded = _StubRequest("default-seeded", seed=42, stage_default=True)
    scheduler = _make_scheduler(parked=0, waiting=[plain, default_seeded])

    seen = _run_schedule(scheduler, monkeypatch)

    # Normal admission: the full active-request budget, no solo step.
    assert seen["limit"] == 8
    assert seen["admitted"] is not None


def test_unseeded_kv_holder_drains_before_a_fresh_seeded_request(monkeypatch) -> None:
    """A fresh seeded request must not hide an unseeded KV holder that can free blocks."""
    seeded = _StubRequest("seeded-fresh", seed=7)
    holder = _StubRequest("holder")
    scheduler = _make_scheduler(parked=0, waiting=[seeded], kv_holding=[holder])

    seen = _run_schedule(scheduler, monkeypatch)

    # Drain step: the holder keeps its queue and the fresh seeded request waits.
    assert seen["waiting_len"] == 0
    assert seen["kv_len"] == 1
    assert seen["limit"] == 8


def test_cfg_pair_is_one_isolation_unit() -> None:
    from vllm_omni.core.sched.omni_cfg_ar_scheduler import OmniCFGARScheduler

    scheduler = OmniCFGARScheduler.__new__(OmniCFGARScheduler)
    scheduler._request_pairs = {"a": "pair", "b": "pair"}

    class _Req:
        def __init__(self, request_id):
            self.request_id = request_id

    cond, uncond, single = _Req("a"), _Req("b"), _Req("c")
    scheduler.requests = {"a": cond, "b": uncond, "c": single}
    scheduler._pairs = {"pair": {"cond": "a", "uncond": "b"}}

    assert scheduler._isolation_unit(cond) == [cond, uncond]
    assert scheduler._isolation_group_size(cond) == 2
    assert scheduler._isolation_group_size(single) == 1

    scheduler._pairs["pair"] = {"cond": "a"}
    assert scheduler._isolation_unit(cond) is None
    assert scheduler._isolation_group_size(cond) is None


class _PairScheduler(OmniARScheduler):
    """Isolation unit of two branches for a request that names its partner."""

    def _isolation_unit(self, request):
        if getattr(request, "request_id", None) == "cond":
            return [request, self._partner]
        return [request]


def test_solo_step_restricts_the_queue_to_the_pair(monkeypatch) -> None:
    """A cap wide enough for a pair must not admit a request between its branches."""
    other = _StubRequest("other")
    cond = _StubRequest("cond", seed=7)
    uncond = _StubRequest("uncond", seed=7)
    scheduler = _make_scheduler(cls=_PairScheduler, parked=0, waiting=[other, cond, uncond])
    scheduler._partner = uncond

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["limit"] == 2
    assert seen["waiting_len"] == 2
    assert seen["admitted"] == "cond"


def test_incomplete_pair_defers_instead_of_splitting(monkeypatch) -> None:
    class _IncompletePairScheduler(OmniARScheduler):
        def _isolation_unit(self, request):
            return None if getattr(request, "request_id", None) == "cond" else [request]

    cond = _StubRequest("cond", seed=7)
    scheduler = _make_scheduler(cls=_IncompletePairScheduler, parked=0, waiting=[cond])

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["waiting_len"] == 0
    assert seen["kv_len"] == 0
    assert seen["admitted"] is None


def test_common_cfg_pair_is_one_isolation_unit() -> None:
    """Audex registers its CFG pair on the ordinary AR scheduler."""
    cond = _StubRequest("cond", seed=7)
    uncond = _StubRequest("uncond")  # the companion is not marked
    scheduler = _make_scheduler(parked=0, waiting=[cond, uncond])
    scheduler._cfg_pairs = {"pair": {"cond": "cond", "uncond": "uncond"}}
    scheduler._cfg_req_to_pair = {"cond": "pair", "uncond": "pair"}
    scheduler.requests = {"cond": cond, "uncond": uncond}

    assert scheduler._isolation_unit(cond) == [cond, uncond]
    assert scheduler._isolation_group_size(cond) == 2

    scheduler._cfg_pairs["pair"] = {"cond": "cond"}
    assert scheduler._isolation_unit(cond) is None


def test_unseeded_holder_drains_before_a_seeded_holder(monkeypatch) -> None:
    """A seeded holder that needs a block must not hide a holder that can finish."""
    fresh = _StubRequest("seeded-fresh", seed=7)
    seeded_holder = _StubRequest("seeded-holder", seed=9)
    unseeded_holder = _StubRequest("unseeded-holder")
    scheduler = _make_scheduler(parked=0, waiting=[fresh], kv_holding=[unseeded_holder, seeded_holder])

    seen = _run_schedule(scheduler, monkeypatch)

    # Only the unseeded holder is admitted so it can release its blocks; the
    # seeded holder stays queued for its own solo step.
    assert seen["waiting_len"] == 0
    assert seen["kv_len"] == 1
    assert seen["limit"] == 8


def test_solo_step_admits_a_common_cfg_pair_together(monkeypatch) -> None:
    """Audex-shaped pair: the companion does not carry the marker but must run too."""
    other = _StubRequest("other")
    cond = _StubRequest("cond", seed=7)
    uncond = _StubRequest("uncond")
    scheduler = _make_scheduler(parked=0, waiting=[other, cond, uncond])
    scheduler._cfg_pairs = {"pair": {"cond": "cond", "uncond": "uncond"}}
    scheduler._cfg_req_to_pair = {"cond": "pair", "uncond": "pair"}
    scheduler.requests = {"other": other, "cond": cond, "uncond": uncond}

    seen = _run_schedule(scheduler, monkeypatch)

    assert seen["limit"] == 2
    assert seen["waiting_len"] == 2
    assert seen["admitted"] == "cond"


def _audex_pair(scheduler, cond, uncond):
    scheduler._cfg_pairs = {"pair": {"cond": cond.request_id, "uncond": uncond.request_id}}
    scheduler._cfg_req_to_pair = {cond.request_id: "pair", uncond.request_id: "pair"}
    scheduler.requests = {cond.request_id: cond, uncond.request_id: uncond}


def test_paired_companion_is_not_drained_alone(monkeypatch) -> None:
    """A CFG companion must not drain without its seeded partner."""
    cond = _StubRequest("cond", seed=7)
    uncond = _StubRequest("uncond")
    scheduler = _make_scheduler(parked=0, waiting=[], kv_holding=[uncond, cond])
    _audex_pair(scheduler, cond, uncond)

    seen = _run_schedule(scheduler, monkeypatch)

    # The unit is restricted together from the holder queue, not drained apart.
    assert seen["limit"] == 2
    assert seen["waiting_len"] == 0
    assert seen["kv_ids"] == ["cond", "uncond"]


def test_standalone_holder_still_drains_before_a_paired_unit(monkeypatch) -> None:
    loose = _StubRequest("loose")
    cond = _StubRequest("cond", seed=7)
    uncond = _StubRequest("uncond")
    scheduler = _make_scheduler(parked=0, waiting=[], kv_holding=[loose, uncond, cond])
    _audex_pair(scheduler, cond, uncond)

    seen = _run_schedule(scheduler, monkeypatch)

    # Only the standalone unseeded holder drains; the pair stays queued.
    assert seen["kv_ids"] == ["loose"]
    assert seen["limit"] == 8


def test_unit_split_across_queues_is_gathered_not_deferred(monkeypatch) -> None:
    """A companion holding KV blocks must not make the seeded branch defer forever."""
    cond = _StubRequest("cond", seed=7)
    uncond = _StubRequest("uncond")
    scheduler = _make_scheduler(parked=0, waiting=[cond], kv_holding=[uncond])
    _audex_pair(scheduler, cond, uncond)

    seen = _run_schedule(scheduler, monkeypatch)

    # Both members are gathered into the promoted queue and admitted together.
    assert seen["limit"] == 2
    assert seen["waiting_ids"] == ["cond", "uncond"]
    assert seen["kv_len"] == 0


def test_stalled_drain_hands_the_next_step_to_the_seeded_holder(monkeypatch) -> None:
    """Inverse allocation pressure: a drain that scheduled nothing must alternate."""
    fresh = _StubRequest("seeded-fresh", seed=7)
    seeded_holder = _StubRequest("seeded-holder", seed=9)
    unseeded_holder = _StubRequest("unseeded-holder")
    scheduler = _make_scheduler(parked=0, waiting=[fresh], kv_holding=[unseeded_holder, seeded_holder])

    first = _run_schedule(scheduler, monkeypatch)
    assert first["kv_ids"] == ["unseeded-holder"]  # the drain step
    assert getattr(scheduler, "_isolation_drain_stalled", False) is True

    second = _run_schedule(scheduler, monkeypatch)
    # The next step promotes the seeded holder instead of repeating the drain.
    assert second["kv_ids"] == ["seeded-holder"]
    assert second["limit"] == 1


def test_restore_uses_current_kv_ownership(monkeypatch) -> None:
    """A request moved to KV holding mid-step must not be restored to waiting."""
    seeded = _StubRequest("seeded", seed=7)
    scheduler = _make_scheduler(parked=0, waiting=[seeded])
    scheduler._holds_kv_blocks = lambda request: request is seeded

    def upstream(_self, _throttle_prefills=False):
        # Simulate upstream starting an async KV load: the request leaves the
        # waiting queue for `kv_holding_waiting` and is not scheduled yet.
        scheduler.waiting.remove_requests([seeded])
        scheduler.kv_holding_waiting.add_request(seeded)
        return SimpleNamespace(num_scheduled_tokens={})

    monkeypatch.setattr(ar_sched_mod.VLLMScheduler, "schedule", upstream)
    OmniARScheduler.schedule(scheduler)

    assert [request.request_id for request in scheduler.kv_holding_waiting] == ["seeded"]
    assert [request.request_id for request in scheduler.waiting] == []


@pytest.mark.parametrize(
    "parked, running, rows, limit",
    [(0, 0, 1, 1), (3, 2, 1, 6), (3, 0, 2, 5), (3, 1, 2, 5), (3, 2, 2, 6), (0, 1, 4, 4), (5, 2, 4, 8), (2, 2, 0, 8)],
)
def test_bound_new_prefill_rows_preserves_parked_and_decoding_requests(monkeypatch, parked, running, rows, limit):
    scheduler = _make_scheduler(parked=parked, waiting=[_StubRequest("next")])
    scheduler.running = [_StubRequest(f"r{i}", status=RequestStatus.RUNNING) for i in range(running)]
    scheduler._init_prefill_admission_policy({"ar_max_prefill_rows_per_step": rows})
    assert _run_schedule(scheduler, monkeypatch)["limit"] == limit
    assert scheduler.max_num_active_reqs == 8


@pytest.mark.parametrize(
    "running,burst,prioritize,admissions",
    [
        (2, 0, True, [1] * 4),
        (1, 3, True, [0, 0, 0, 2]),
        (2, 3, True, [0, 0, 0, 2] * 2),
        (3, 1, True, [0, 2] * 2),
        (4, 1, True, [0, 1] * 2),
        (2, 3, False, [1] * 4),
    ],
)
def test_decode_burst_bounds_media_wait(monkeypatch, running, burst, prioritize, admissions):
    scheduler = _make_scheduler(parked=1, waiting=[_StubRequest("next")])
    scheduler.running = [_StubRequest(f"r{i}", status=RequestStatus.RUNNING) for i in range(running)]
    scheduler._init_prefill_admission_policy(
        {"ar_max_prefill_rows_per_step": 2, "ar_prioritize_streaming_turns": prioritize, "ar_decode_burst": burst}
    )
    scheduler._window_policy = SimpleNamespace(
        prefer_decode=lambda running, ready: True, on_schedule=lambda requests, output: []
    )
    scheduler._pause_state = ar_sched_mod.PauseState.UNPAUSED
    for allowed in admissions:
        result = _run_schedule(scheduler, monkeypatch)
        assert result["limit"] == 1 + running + allowed
        assert result["admitted"] == ("next" if allowed else None)
        if allowed:
            # Restore the same queue depth for the next scheduler tick.
            scheduler.waiting.add_request(scheduler.running.pop())
    assert scheduler.max_num_active_reqs == 8


def test_queued_media_resets_decode_burst_and_skips_ineligible_rows():
    ready = _StubRequest("ready")
    idle = _StubRequest("idle", status=RequestStatus.WAITING_FOR_STREAMING_REQ)
    other = _StubRequest("other")
    scheduler = _continuation_scheduler(ready, idle, other)
    other.resumable = False
    scheduler._init_prefill_admission_policy(
        {"ar_max_prefill_rows_per_step": 2, "ar_prioritize_streaming_turns": True, "ar_decode_burst": 2}
    )
    scheduler.running = [_StubRequest("running", status=RequestStatus.RUNNING)]
    calls = []

    def prefer(running, requests):
        calls.append((running, list(requests)))
        return len(calls) != 2

    scheduler._window_policy = SimpleNamespace(prefer_decode=prefer)
    for expected in (1, 3, 1, 1, 3):
        assert scheduler._begin_seeded_isolation().limit == expected
    assert calls == [(1, [ready])] * 4


def test_decode_burst_requires_a_model_policy():
    scheduler = _continuation_scheduler()
    scheduler._init_prefill_admission_policy(
        {"ar_max_prefill_rows_per_step": 2, "ar_prioritize_streaming_turns": True, "ar_decode_burst": 2}
    )
    scheduler.running = [_StubRequest("running", status=RequestStatus.RUNNING)]
    assert scheduler._begin_seeded_isolation().limit == 3


@pytest.mark.parametrize("invalid", [-1, True, 1.5])
def test_decode_burst_requires_nonnegative_integer(invalid):
    scheduler = _make_scheduler(parked=0, waiting=[])
    with pytest.raises(ValueError, match="ar_decode_burst"):
        scheduler._init_prefill_admission_policy({"ar_decode_burst": invalid})


def test_prefill_row_cap_rejects_negative_values():
    scheduler = _make_scheduler(parked=0, waiting=[])
    with pytest.raises(ValueError, match="ar_max_prefill_rows_per_step"):
        scheduler._init_prefill_admission_policy({"ar_max_prefill_rows_per_step": -1})


@pytest.mark.parametrize(
    "rows,usage,resumable,expected",
    [
        (1, 0.1, True, [0, 1, 0, 1]),
        (1, 0.8, True, [1] * 4),
        (0, 0.1, True, [1] * 4),
        (1, 0.1, False, [0, 1, 0, 1]),
    ],
)
def test_prefill_row_cap_allows_new_requests_to_progress(rows, usage, resumable, expected):
    from types import SimpleNamespace

    newcomer = _StubRequest("new")
    newcomer.resumable = resumable
    scheduler = _make_scheduler(parked=0, waiting=[newcomer], kv_holding=[_StubRequest("resume")])
    scheduler._init_prefill_admission_policy({"ar_max_prefill_rows_per_step": rows})
    scheduler._pause_state = ar_sched_mod.PauseState.UNPAUSED
    scheduler.kv_cache_manager = SimpleNamespace(usage=usage)
    original = scheduler.kv_holding_waiting
    for count in expected:
        step = scheduler._begin_seeded_isolation()
        assert len(scheduler.kv_holding_waiting) == count
        scheduler._finish_seeded_isolation(step, scheduled_any=True)
        assert scheduler.kv_holding_waiting is original
        assert original.peek_request().request_id == "resume"


@pytest.mark.parametrize(
    ("policy", "pause"),
    [
        (SchedulingPolicy.FCFS, ar_sched_mod.PauseState.PAUSED_NEW),
        (SchedulingPolicy.PRIORITY, ar_sched_mod.PauseState.UNPAUSED),
    ],
)
def test_prefill_fairness_preserves_pause_and_priority(policy, pause):
    scheduler = _make_scheduler(parked=0, waiting=[_StubRequest("chat")], kv_holding=[_StubRequest("resume")])
    scheduler._init_prefill_admission_policy({"ar_max_prefill_rows_per_step": 1})
    scheduler.policy = policy
    scheduler._pause_state = pause
    scheduler.kv_cache_manager = SimpleNamespace(usage=0.1)
    step = scheduler._begin_seeded_isolation()
    assert scheduler.kv_holding_waiting.peek_request().request_id == "resume"
    scheduler._finish_seeded_isolation(step, scheduled_any=True)


def test_chat_and_new_stream_progress_against_continuous_kv_appends(monkeypatch):
    chat, stream, resume = (_StubRequest(name) for name in ("chat", "stream", "resume"))
    stream.resumable = resume.resumable = True
    scheduler = _make_scheduler(parked=0, waiting=[chat, stream], kv_holding=[resume])
    scheduler._init_prefill_admission_policy({"ar_max_prefill_rows_per_step": 1, "ar_prioritize_streaming_turns": True})
    scheduler._pause_state = ar_sched_mod.PauseState.UNPAUSED
    scheduler.kv_cache_manager = SimpleNamespace(usage=0.1)
    admitted = []

    def admit_kv_first(self, throttle_prefills=False):
        assert self.max_num_active_reqs == 1
        request = (self.kv_holding_waiting or self.waiting).pop_request()
        admitted.append(request.request_id)
        return SimpleNamespace(num_scheduled_tokens={request.request_id: 1})

    monkeypatch.setattr(ar_sched_mod.VLLMScheduler, "schedule", admit_kv_first)
    for _ in range(4):
        scheduler.schedule()
        if not scheduler.kv_holding_waiting:
            scheduler.kv_holding_waiting.add_request(resume)
    assert admitted == ["chat", "resume", "stream", "resume"]


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("head", ["preempted", "grammar_ready", "grammar_pending"])
def test_prefill_fairness_visits_waiters_with_continuous_kv_appends(tmp_path, rows, head):
    """Let upstream resume, promote or skip the head before holders consume every slot."""
    scheduler = make_engine_duplex_scheduler(tmp_path, max_num_seqs=8)
    scheduler._init_prefill_admission_policy({"ar_max_prefill_rows_per_step": rows})
    streams = {f"stream-{i}": 5 for i in range(rows)}
    join_duplex_sessions(scheduler, streams)
    if head == "preempted":
        chat = Request("chat", [1, 2], SamplingParams(max_tokens=4), None)
        scheduler.add_request(chat)
        engine_step(scheduler)
        scheduler.running.remove(chat)
        scheduler._preempt_request(chat, 1.0)
        assert chat.status == RequestStatus.PREEMPTED
    else:
        params = SamplingParams(max_tokens=4, structured_outputs=StructuredOutputsParams(regex="[ab]"))
        chat = Request("chat", [1, 2], params, None)
        scheduler.add_request(chat)
        grammar: Future[StructuredOutputGrammar] = Future()
        chat.structured_output_request.grammar = grammar
        if head == "grammar_ready":
            grammar.set_result(Mock(spec=StructuredOutputGrammar))
        else:
            sampled, _ = append_duplex_frame(scheduler)
            assert set(sampled) == set(streams)
        assert chat.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    scheduler.add_request(Request("next", [3], SamplingParams(max_tokens=1), None))
    expected = "next" if head == "grammar_pending" else "chat"
    for _ in range(2):
        sampled, _ = append_duplex_frame(scheduler)
        if expected in sampled:
            break
        assert set(sampled) == set(streams)
    assert expected in sampled
    if head == "grammar_pending":
        assert chat.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR


def _continuation_scheduler(*requests, enabled=True, rows=2):
    scheduler = _make_scheduler(parked=0, waiting=[], kv_holding=requests)
    scheduler._init_prefill_admission_policy(
        {"ar_max_prefill_rows_per_step": rows, "ar_prioritize_streaming_turns": enabled}
    )
    scheduler._pause_state = ar_sched_mod.PauseState.UNPAUSED
    scheduler._window_policy = SimpleNamespace(continuation_priority=lambda request: request.rank)
    for request in requests:
        request.resumable = True
    return scheduler


@pytest.mark.parametrize("enabled", [False, True])
def test_turn_priority_is_opt_in_stable_and_scoped_to_continuations(enabled):
    requests = [_StubRequest(str(i)) for i in range(5)]
    for req, rank in zip(requests, [None, 3, 1, 0, 0], strict=True):
        req.rank = rank
    scheduler = _continuation_scheduler(*requests, enabled=enabled)
    requests[3].resumable = False
    scheduler._begin_seeded_isolation()
    expected = [4, 2, 0, 1, 3] if enabled else range(5)
    assert list(scheduler.kv_holding_waiting) == [requests[i] for i in expected]


def test_turn_priority_keeps_oldest_append_moving_under_continuous_speech():
    listener, reply = _StubRequest("listen"), _StubRequest("reply")
    listener.rank, reply.rank = None, 0
    scheduler = _continuation_scheduler(listener, reply)
    queue = scheduler.kv_holding_waiting
    for expected in [reply] * 15 + [listener]:
        scheduler._prioritize_continuations(1)
        assert queue.pop_request() is expected
        queue.add_request(expected)


@pytest.mark.parametrize("parked", [False, True])
def test_turn_priority_serves_oldest_after_partial_admission(parked):
    listener, reply, spoken = (_StubRequest(name) for name in ("listener", "reply", "spoken"))
    listener.rank, reply.rank, spoken.rank = 2, 0, 1
    listener.arrival_time, reply.arrival_time, spoken.arrival_time = 1.0, 2.0, 3.0
    idle = _StubRequest("idle", status=RequestStatus.WAITING_FOR_STREAMING_REQ)
    idle.arrival_time = 0.0
    requests = [listener, reply, spoken]
    if parked:
        requests.insert(0, idle)
    scheduler = _continuation_scheduler(*requests)
    scheduler._priority_steps = 14
    queue = scheduler.kv_holding_waiting
    scheduler._prioritize_continuations(2)
    assert queue.pop_request() is reply
    # Only one append fit. The other promoted row is still at the head.
    assert queue.peek_request() is spoken
    scheduler._prioritize_continuations(1)
    assert queue.pop_request() is listener
    assert queue.pop_request() is spoken
    if parked:
        assert queue.pop_request() is idle


def test_turn_priority_keeps_order_when_all_streams_are_parked():
    parked = [_StubRequest(name, status=RequestStatus.WAITING_FOR_STREAMING_REQ) for name in ("a", "b")]
    parked[0].arrival_time, parked[1].arrival_time = 2.0, 1.0
    scheduler = _continuation_scheduler(*parked)
    scheduler._priority_steps = 15
    scheduler._prioritize_continuations(1)
    assert list(scheduler.kv_holding_waiting) == parked


@pytest.mark.parametrize(
    ("priority", "rows", "running", "allowance"),
    [
        (False, 2, 1, 1),
        (False, 4, 1, 3),
        (True, 1, 1, 1),
        (True, 2, 0, 2),
        (True, 2, 1, 2),
        (True, 2, 2, 1),
        (True, 2, 4, 1),
        (True, 4, 0, 4),
        (True, 4, 1, 2),
        (True, 4, 2, 1),
    ],
)
def test_streaming_turns_limit_mixed_prefill(priority, rows, running, allowance):
    scheduler = _continuation_scheduler(*[_StubRequest(str(i)) for i in range(4)], enabled=priority, rows=rows)
    scheduler.running = [_StubRequest(str(i), status=RequestStatus.RUNNING) for i in range(running)]
    assert scheduler._begin_seeded_isolation().limit == running + allowance
