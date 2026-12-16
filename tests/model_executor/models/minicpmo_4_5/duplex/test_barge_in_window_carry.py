# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A barge-in keeps the MiniCPM-o 4.5 Stage-0 window.

The barge-in aborts the epoch's Stage-0 request and the next append opens a new
one. The scheduler and the worker each keep the aborted request's completed
window units, and the new request's first window plan puts them back. These
tests check that both sides keep the same units and agree on the rebuilt
prompt length, and native sampling after the user's input.
"""

from __future__ import annotations

import base64
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.request import Request, RequestStatus, StreamingUpdate

from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.window_policy import WindowCut, WindowOperation
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    _apply_first_append_context_tokens,
    build_duplex_data_plane_prompt,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import APPEND_TEXT_TOKEN_IDS_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45CarriedWindow,
    _MiniCPMO45Stage0SessionState,
    _MiniCPMO45WindowUnit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
    MiniCPMO45CarriedWindows,
    MiniCPMO45DuplexWindowManager,
    MiniCPMO45SchedulerWindowPolicy,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import (
    CARRIED_WINDOW_MAX_SESSIONS,
    CARRIED_WINDOW_OFFER_TTL_S,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

MARKER = [70, 71]
LISTEN, UNIT_END, TURN_EOS, CHUNK_EOS, CHUNK_TTS_EOS = 151705, 151684, 151717, 151718, 151721


def _stage0_id(session_id: str, epoch: int) -> str:
    encoded = base64.urlsafe_b64encode(session_id.encode()).decode().rstrip("=")
    return f"duplex-s.{encoded}.e.{epoch}.r.stage0"


def _carry(sched: OmniARScheduler) -> MiniCPMO45CarriedWindows:
    policy = sched._window_policy
    assert isinstance(policy, MiniCPMO45SchedulerWindowPolicy)
    if policy.carry is None:
        policy.carry = MiniCPMO45CarriedWindows()
    return policy.carry


def _kept(sched: OmniARScheduler) -> dict:
    return _carry(sched).windows


def _finish(sched: OmniARScheduler, request_ids: list[str], *, aborted: bool = True) -> list[WindowOperation]:
    """Requests finish, then the next step hands their finish to the worker (``schedule`` -> ``on_schedule``)."""
    _carry(sched)
    sched._window_policy.before_finish(sched.requests, request_ids, aborted=aborted)
    return sched._window_policy.on_schedule(
        sched.requests, SimpleNamespace(finished_req_ids=set(request_ids), scheduled_new_reqs=[])
    )


def _start(sched: OmniARScheduler, request: Request) -> None:
    """A session's new Stage-0 request gets its first scheduled step."""
    sched.requests[request.request_id] = request
    _carry(sched)
    sched._window_policy.on_schedule(
        sched.requests,
        SimpleNamespace(finished_req_ids=set(), scheduled_new_reqs=[SimpleNamespace(req_id=request.request_id)]),
    )


def _scheduler() -> OmniARScheduler:
    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched._window_policy = MiniCPMO45SchedulerWindowPolicy()
    sched._new_prompt_len_snapshot = {}
    sched._hold_payloadless_outputs = False
    sched.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0, session_mode="duplex"))
    sched.num_waiting_for_streaming_input = 0
    sched.collect_stats = False
    sched.num_sampled_tokens_per_step = 1
    sched.dropped_streaming_updates = []
    sched.queued_workload_tally = None
    sched.max_model_len = 4096
    sched.hash_block_size = 16
    sched.chunk_transfer_adapter = None
    sched.kv_holding_waiting = set()
    sched.deferred_waiting = set()
    sched._free_request_blocks = MagicMock()
    sched.encoder_cache_manager = MagicMock()
    sched._inflight_prefills = set()
    sched._outputs_awaiting_stage_payload = {}
    sched.requests = {}
    return sched


def _new_request(request_id: str) -> Request:
    """A new epoch's request after its first append: 3 context tokens, 6 unit tokens, 1 sample."""
    request = Request(
        request_id=request_id,
        prompt_token_ids=[0] * 9,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )
    request.append_output_token_ids([40])
    request.num_computed_tokens = 10
    request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    request._minicpmo45_started = True  # it has had its first scheduled step
    return request


def _second_append(mode: str, *, high: int = 100, low: int = 80, context_max_units: int = 24) -> StreamingUpdate:
    """The new request's second append: closing terminator + </unit>, then 6 unit tokens."""
    update = StreamingUpdate(
        mm_features=None,
        prompt_token_ids=[0] * 8,
        max_tokens=32,
        arrival_time=101.0,
        sampling_params=SamplingParams(max_tokens=16),
    )
    update.model_intermediate_buffer = {
        "duplex": {
            "data_plane": True,
            "seq": 2,
            "runtime_config": {
                "duplex_scheduler_token_id": 0,
                "duplex_first_append_context_tokens": 3,
                "duplex_window_prefix_tokens": 2,
                "duplex_window_suffix_token_ids": [3],
                "duplex_window_previous_marker_token_ids": MARKER,
                "duplex_window_special_token_ids": [99],
                "duplex_window_config": {
                    "sliding_window_mode": mode,
                    "basic_window_high_tokens": high,
                    "basic_window_low_tokens": low,
                    "context_previous_max_tokens": 4,
                    "context_max_units": context_max_units,
                },
            },
        }
    }
    return update


CARRIED = [{"length": 5, "generated_token_ids": [41]}, {"length": 6, "generated_token_ids": []}]


def test_first_plan_puts_the_aborted_window_back_ahead_of_the_new_unit() -> None:
    sched = _scheduler()
    session = _new_request(_stage0_id("s", 1))
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": []}
    update = _second_append("basic")

    sched._update_request_as_session(session, update)

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    # Context 3 + carried 5 + 6 + the new unit (6 tokens, 1 sample, 2 closing) + the pending 6.
    assert plan["replace"] is True
    assert plan["carried_units"] == 2
    assert plan["drop_units"] == 0
    assert plan["replacement_prompt_len"] == 29
    assert session.prompt_token_ids == [0] * 29
    assert session.num_computed_tokens == 0
    assert [unit["length"] for unit in session._minicpmo45_window_units] == [5, 6, 9]
    assert session._minicpmo45_window_open_start == 3 + 5 + 6 + 9
    assert session._minicpmo45_carried_window is None


def test_carried_window_over_the_high_watermark_is_trimmed_from_the_oldest_unit() -> None:
    sched = _scheduler()
    session = _new_request(_stage0_id("s", 1))
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": []}
    update = _second_append("basic", high=25, low=20)

    sched._update_request_as_session(session, update)

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["carried_units"] == 2
    assert plan["drop_units"] == 2
    assert plan["replacement_prompt_len"] == 29 - 11
    assert [unit["length"] for unit in session._minicpmo45_window_units] == [9]


def test_context_window_keeps_the_carried_previous_text() -> None:
    sched = _scheduler()
    session = _new_request(_stage0_id("s", 1))
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": [33]}
    update = _second_append("context", context_max_units=1)

    sched._update_request_as_session(session, update)

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["mode"] == "context"
    assert plan["carried_units"] == 2
    assert plan["drop_units"] == 2
    assert plan["previous_token_ids"] == [33, 41]
    # 29 + marker 2 + previous 2 - the 11 carried tokens moved into the previous text.
    assert plan["replacement_prompt_len"] == 29 + 4 - 11
    assert session._minicpmo45_window_previous_len == 4


def test_window_mode_off_drops_the_carried_window() -> None:
    """Mode off still emits the boundary plan that consumes the carried window."""
    sched = _scheduler()
    session = _new_request(_stage0_id("s", 1))
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": []}
    update = _second_append("off")

    sched._update_request_as_session(session, update)

    # The segment boundary still goes to the worker without a window. The worker
    # drops its carried units at that plan, so the scheduler must count it as one.
    window = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert window == {"completed_token_ids": [40]}
    assert session._minicpmo45_carried_window is None
    assert session._minicpmo45_window_planned is True


@pytest.mark.parametrize(("scheduled", "kept"), [(False, [5, 6]), (True, [9])])
def test_abort_keeps_the_window_the_worker_has(scheduled: bool, kept: list[int]) -> None:
    """The plan runs when the append arrives; the worker changes its units only when it runs that append.

    The plan below drops both old units and closes a new one. Aborted before the
    append is scheduled, the worker still has the two old units; aborted after,
    it has applied the plan.
    """
    sched = _scheduler()
    request_id = _stage0_id("s", 0)
    # Context 3, two closed units (5 + 6) and the open one (6 tokens, 1 sample).
    session = Request(
        request_id=request_id,
        prompt_token_ids=[0] * 20,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )
    session.append_output_token_ids([40])
    session.num_computed_tokens = 21
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session._minicpmo45_started = True  # it has had its first scheduled step
    session._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    session._minicpmo45_window_open_start = 14
    sched.requests[request_id] = session
    update = _second_append("basic", high=25, low=20)
    sched._update_request_as_session(session, update)
    assert update.model_intermediate_buffer["duplex"]["stage0_window"]["drop_units"] == 2
    if scheduled:
        sched._window_policy.before_book(sched.requests, SimpleNamespace(num_scheduled_tokens={request_id: 8}))

    _finish(sched, [request_id])

    stashed = _kept(sched)["s"]
    assert [unit["length"] for unit in stashed["units"]] == kept
    assert request_id not in _carry(sched).snapshot_ids


def test_a_second_append_before_booking_keeps_the_first_snapshot() -> None:
    sched = _scheduler()
    request_id = _stage0_id("s", 0)
    session = _new_request(request_id)
    session._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[request_id] = session

    sched._window_policy.snapshot_window(session)
    session._minicpmo45_window_units = [{"length": 9, "generated_token_ids": []}]
    sched._window_policy.snapshot_window(session)
    _finish(sched, [request_id])

    assert [unit["length"] for unit in _kept(sched)["s"]["units"]] == [5, 6]


def test_abort_before_the_first_plan_of_an_empty_window_keeps_nothing() -> None:
    """Epoch 0's second append records its first unit; aborted before it is booked, the worker has no closed unit."""
    sched = _scheduler()
    request_id = _stage0_id("s", 0)
    session = _new_request(request_id)
    sched.requests[request_id] = session
    sched._update_request_as_session(session, _second_append("basic"))
    assert session._minicpmo45_window_units

    _finish(sched, [request_id])

    assert "s" not in _kept(sched)


def test_restash_keeps_the_time_of_the_first_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    old_id = _stage0_id("s", 0)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old_id] = old
    _finish(sched, [old_id])
    first_time = _kept(sched)["s"]["time"]

    new_id = _stage0_id("s", 1)
    new = _new_request(new_id)
    _start(sched, new)
    sched.requests[new_id] = new
    later = first_time + 5
    monkeypatch.setattr(time, "monotonic", lambda: later)
    _finish(sched, [new_id])

    assert _kept(sched)["s"]["time"] == first_time


def test_abort_before_the_first_plan_passes_the_carried_window_on() -> None:
    sched = _scheduler()
    request_id = _stage0_id("s", 1)
    request = _new_request(request_id)
    request._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": [33]}
    sched.requests[request_id] = request

    _finish(sched, [request_id])

    stashed = _kept(sched)["s"]
    assert (stashed["units"], stashed["previous"]) == (CARRIED, [33])


def test_second_barge_in_before_the_carry_is_placed_keeps_the_carried_units() -> None:
    """The new request's first plan takes the carried units, then a second abort lands before the worker runs it."""
    sched = _scheduler()
    request_id = _stage0_id("s", 1)
    session = _new_request(request_id)
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": []}
    sched.requests[request_id] = session
    sched._update_request_as_session(session, _second_append("basic", high=25, low=20))
    assert session._minicpmo45_carried_window is None

    _finish(sched, [request_id])

    assert [unit["length"] for unit in _kept(sched)["s"]["units"]] == [5, 6]


def test_a_carry_older_than_its_ttl_is_not_attached(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    old_id = _stage0_id("s", 0)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old_id] = old
    _finish(sched, [old_id])

    later = time.monotonic() + CARRIED_WINDOW_OFFER_TTL_S + 1
    monkeypatch.setattr(time, "monotonic", lambda: later)
    new = _new_request(_stage0_id("s", 1))
    _start(sched, new)

    assert getattr(new, "_minicpmo45_carried_window", None) is None
    assert "s" not in _kept(sched)


def test_only_duplex_stage0_requests_are_kept_and_attached() -> None:
    sched = _scheduler()
    other = _new_request("chatcmpl-1")
    other._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests["chatcmpl-1"] = other
    _finish(sched, ["chatcmpl-1"])
    assert not _kept(sched)

    old_id = _stage0_id("s", 0)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    old._minicpmo45_window_open_start = 30
    old.num_computed_tokens = 30
    sched.requests[old_id] = old
    _finish(sched, [old_id])

    new = _new_request(_stage0_id("s", 1))
    _start(sched, new)
    assert [unit["length"] for unit in new._minicpmo45_carried_window["units"]] == [5, 6]
    assert "s" not in _kept(sched)


def _worker() -> MiniCPMO45Stage0DuplexRuntime:
    helper = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    helper._carried_window_units = {}
    helper._handed_window_units = {}
    helper._embed_token = lambda token_id: torch.full((1, 4), float(token_id))
    helper.listen_token_id = LISTEN
    return helper


def _keep(helper: MiniCPMO45Stage0DuplexRuntime, session_id: str, state, request_id: str = "old") -> None:
    """The scheduler's ``keep`` for a finished request whose state is ``state``."""
    helper.apply_carry_ops([WindowOperation("keep", session_id, request_id)], {request_id: state}.get, lambda sid: None)


def _hand(helper: MiniCPMO45Stage0DuplexRuntime, session_id: str, live=None) -> None:
    """The scheduler's ``hand`` to the session's new request (``live``: a state the session already has)."""
    helper.apply_carry_ops([WindowOperation("hand", session_id, "new")], lambda rid: None, lambda sid: live)


def _unit(first: int, length: int) -> _MiniCPMO45WindowUnit:
    return _unit_of(list(range(first, first + length)))


def _unit_of(ids: list[int]) -> _MiniCPMO45WindowUnit:
    return _MiniCPMO45WindowUnit(embeds=[torch.full((1, 4), float(i)) for i in ids], token_ids=list(ids))


def _state(**fields) -> _MiniCPMO45Stage0SessionState:
    state = _MiniCPMO45Stage0SessionState(session_id="s")
    state.window_enabled = True
    state.context_token_ids = [1, 2, 3]
    state.context_embeds = [torch.zeros(1, 4) for _ in range(3)]
    for name, value in fields.items():
        setattr(state, name, value)
    return state


def test_worker_rebuild_matches_the_scheduler_plan() -> None:
    sched = _scheduler()
    session = _new_request(_stage0_id("s", 1))
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": []}
    update = _second_append("basic")
    sched._update_request_as_session(session, update)
    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]

    helper = _worker()
    old = _state(window_units=[_unit(100, 5), _unit(200, 6)])
    _keep(helper, "s", old)
    _hand(helper, "s")
    new = _state()
    helper.restore_window_units(new)
    # The new request's first unit, closed while building its second append, and that append's pending unit.
    new.window_units = [_unit(300, 9)]
    new.pending_window_unit = _unit(400, 6)

    embeds, token_ids = helper._window_replacement_parts(new, plan)

    assert len(token_ids) == plan["replacement_prompt_len"] == 29
    assert token_ids[:3] == [1, 2, 3]
    assert token_ids[3:8] == list(range(100, 105))
    assert token_ids[8:14] == list(range(200, 206))
    assert token_ids[14:23] == list(range(300, 309))
    assert len(embeds) == len(token_ids)
    assert new.carried_window_units == []
    assert [len(unit.token_ids) for unit in new.window_units] == [5, 6, 9]


@pytest.mark.parametrize(
    ("body", "terminator", "closed_with"),
    [
        (202, CHUNK_EOS, LISTEN),
        (202, CHUNK_TTS_EOS, LISTEN),
        (202, LISTEN, LISTEN),
        (202, TURN_EOS, TURN_EOS),
        # The model had already ended its turn in this unit: its tokens are kept.
        (TURN_EOS, CHUNK_TTS_EOS, CHUNK_TTS_EOS),
    ],
)
def test_worker_ends_the_carried_speech_with_listen(body: int, terminator: int, closed_with: int) -> None:
    helper = _worker()
    helper.listen_token_id, helper.unit_end_token_id = LISTEN, UNIT_END
    helper.chunk_eos_token_id, helper.chunk_tts_eos_token_id = CHUNK_EOS, CHUNK_TTS_EOS
    helper.turn_eos_token_id = TURN_EOS
    spoke = _unit_of([100, 101, CHUNK_EOS, UNIT_END])
    last = _unit_of([200, 201, body, terminator, UNIT_END])
    state = _state(carried_window_units=[spoke, last], window_units=[_unit(300, 9)])
    plan = {"replace": True, "mode": "basic", "drop_units": 0, "carried_units": 2, "replacement_prompt_len": 21}

    embeds, token_ids = helper._window_replacement_parts(state, plan)

    # Only the last unit before the cut is closed; an earlier speech unit is left as it was.
    assert token_ids[3:7] == [100, 101, CHUNK_EOS, UNIT_END]
    assert token_ids[7:12] == [200, 201, body, closed_with, UNIT_END]
    assert len(embeds) == len(token_ids) == 21
    assert float(embeds[10][0, 0]) == float(closed_with)


def test_worker_drops_carried_units_no_plan_places() -> None:
    helper = _worker()
    state = _state(carried_window_units=[_unit(100, 5)], window_units=[_unit(300, 9)])

    assert helper._window_replacement_parts(state, {"completed_token_ids": [40]}) is None

    assert state.carried_window_units == []
    assert [len(unit.token_ids) for unit in state.window_units] == [9]


@pytest.mark.parametrize("terminator", [CHUNK_EOS, CHUNK_TTS_EOS])
def test_worker_closes_a_carried_unit_that_reopened_after_turn_eos(terminator: int) -> None:
    helper = _worker()
    helper.listen_token_id, helper.unit_end_token_id = LISTEN, UNIT_END
    helper.chunk_eos_token_id, helper.chunk_tts_eos_token_id = CHUNK_EOS, CHUNK_TTS_EOS
    helper.turn_eos_token_id = TURN_EOS
    # Later speech reopens the turn even though this unit contains an earlier turn_eos.
    spoke_again = [200, TURN_EOS, 151706, 202, terminator, UNIT_END]
    state = _state(carried_window_units=[_unit_of(spoke_again)])
    plan = {"replace": True, "mode": "basic", "drop_units": 0, "carried_units": 1, "replacement_prompt_len": 9}

    embeds, token_ids = helper._window_replacement_parts(state, plan)

    assert token_ids == [1, 2, 3, 200, TURN_EOS, 151706, 202, LISTEN, UNIT_END]
    assert len(embeds) == len(token_ids) == 9
    assert float(embeds[-2][0, 0]) == float(LISTEN)


def test_worker_places_the_newest_units_when_it_kept_more() -> None:
    helper = _worker()
    state = _state(carried_window_units=[_unit(100, 4), _unit(200, 5), _unit(300, 6)], window_units=[_unit(400, 9)])
    plan = {"replace": True, "mode": "basic", "drop_units": 0, "carried_units": 2, "replacement_prompt_len": 23}

    _, token_ids = helper._window_replacement_parts(state, plan)

    assert token_ids[3:8] == list(range(200, 205))
    assert token_ids[8:14] == list(range(300, 306))


@pytest.mark.parametrize("kept", [[], [5], [4, 6]])
def test_worker_fills_carried_units_it_does_not_have_instead_of_failing(kept: list[int]) -> None:
    """Fewer or different units than the plan: <|listen|> fillers keep the planned length; the step goes on."""
    helper = _worker()
    state = _state(carried_window_units=[_unit(100 + 10 * k, n) for k, n in enumerate(kept)])
    plan = {
        "replace": True,
        "mode": "basic",
        "drop_units": 0,
        "carried_units": 2,
        "carried_unit_lengths": [5, 6],
        "replacement_prompt_len": 14,
    }

    _, token_ids = helper._window_replacement_parts(state, plan)

    assert len(token_ids) == 14
    assert token_ids[3:14] == [LISTEN] * 11


def test_worker_keeps_the_stashed_window_in_host_memory() -> None:
    helper = _worker()
    _keep(helper, "s", _state(window_units=[_unit(100, 3), _unit(200, 2)]))

    kept = helper._carried_window_units["s"]
    assert kept.embeds.device.type == "cpu"
    assert kept.embeds.shape == (5, 4)
    _hand(helper, "s")
    restored = _state()
    helper.restore_window_units(restored)
    assert [unit.token_ids for unit in restored.carried_window_units] == [[100, 101, 102], [200, 201]]
    assert [float(embed[0, 0]) for embed in restored.carried_window_units[1].embeds] == [200.0, 201.0]


def test_model_follows_the_schedulers_decisions_before_freeing_the_state() -> None:
    """``on_scheduler_output`` keeps the finished request's units before ``on_requests_finished`` frees its state."""
    helper = _worker()
    helper.sessions = {"s": _state(window_units=[_unit(100, 5)]), "t": _state(session_id="t")}
    old_id, other_id = _stage0_id("s", 0), _stage0_id("t", 0)
    model = SimpleNamespace(
        _minicpmo45_duplex_request_sessions={old_id: "s", other_id: "t"},
        _minicpmo45_duplex_data_plane_helper=helper,
        model=SimpleNamespace(),
    )
    finished = {old_id, other_id}
    output = SimpleNamespace(finished_req_ids=finished, duplex_carry_ops=[WindowOperation("keep", "s", old_id)])

    MiniCPMO45OmniForConditionalGeneration.on_scheduler_output(model, output)
    MiniCPMO45OmniForConditionalGeneration.on_requests_finished(model, finished)

    assert helper.sessions == {}
    assert list(helper._carried_window_units) == ["s"]  # only what the scheduler kept
    new_id = _stage0_id("s", 1)
    MiniCPMO45OmniForConditionalGeneration.on_scheduler_output(
        model, SimpleNamespace(finished_req_ids=set(), duplex_carry_ops=[WindowOperation("hand", "s", new_id)])
    )
    state = _state()
    helper.restore_window_units(state)
    assert [unit.token_ids[0] for unit in state.carried_window_units] == [100]
    assert helper._carried_window_units == {} and helper._handed_window_units == {}


def test_a_hand_to_a_session_that_still_has_a_live_state_goes_to_that_state() -> None:
    helper = _worker()
    _keep(helper, "s", _state(window_units=[_unit(100, 5)]))
    live = _state()

    _hand(helper, "s", live=live)

    assert [unit.token_ids[0] for unit in live.carried_window_units] == [100]
    assert helper._handed_window_units == {}


def test_worker_drops_what_the_scheduler_drops() -> None:
    helper = _worker()
    _keep(helper, "s", _state(window_units=[_unit(100, 5)]))

    helper.apply_carry_ops([WindowOperation("drop", "s", "")], lambda rid: None, lambda sid: None)

    assert helper._carried_window_units == {}


def test_worker_stash_keeps_units_not_yet_placed() -> None:
    helper = _worker()
    state = _state(carried_window_units=[_unit(100, 5)], window_units=[_unit(300, 9)])

    _keep(helper, "s", state)
    _hand(helper, "s")
    restored = _state()
    helper.restore_window_units(restored)

    assert [unit.token_ids[0] for unit in restored.carried_window_units] == [100, 300]
    assert helper._carried_window_units == {}


def test_worker_without_a_window_keeps_nothing() -> None:
    helper = _worker()
    _keep(helper, "s", _state(window_enabled=False, window_units=[_unit(100, 5)]))
    _hand(helper, "s")
    state = _state()
    helper.restore_window_units(state)
    assert state.carried_window_units == []

    helper._handed_window_units["s"] = _MiniCPMO45CarriedWindow.pack([_unit(100, 5)])
    state = _state(window_enabled=False)
    helper.restore_window_units(state)
    assert state.carried_window_units == []


def _upstream(cls: type, name: str) -> type:
    """The class whose ``name`` an ``OmniARScheduler`` method reaches through ``super()``."""
    return next(base for base in cls.__mro__[1:] if name in base.__dict__)


@pytest.mark.parametrize(
    ("status", "carried"), [(RequestStatus.FINISHED_ABORTED, 1), (RequestStatus.FINISHED_STOPPED, 0)]
)
def test_scheduler_round_trip_carries_only_an_aborted_window(
    monkeypatch: pytest.MonkeyPatch, status: RequestStatus, carried: int
) -> None:
    """append -> booked -> finish -> the session's next request -> its second append, through the public methods."""
    monkeypatch.setattr(
        _upstream(OmniARScheduler, "add_request"),
        "add_request",
        lambda self, request: self.requests.__setitem__(request.request_id, request),
    )
    monkeypatch.setattr(_upstream(OmniARScheduler, "finish_requests"), "finish_requests", lambda self, ids, st: [])
    monkeypatch.setattr(
        _upstream(OmniARScheduler, "_update_after_schedule"), "_update_after_schedule", lambda self, out: None
    )
    sched = _scheduler()
    sched._enforce_kstep_span_uniformity = lambda out: None
    sched._clear_kv_wait_starts = lambda ids: None

    old_id = _stage0_id("s", 0)
    old = Request(
        request_id=old_id,
        prompt_token_ids=[0] * 20,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )
    old.append_output_token_ids([40])
    old.num_computed_tokens = 21
    old.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    old._minicpmo45_started = True  # it has had its first scheduled step
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    old._minicpmo45_window_open_start = 14
    sched.add_request(old)
    sched._update_request_as_session(old, _second_append("basic", high=25, low=20))
    sched._update_after_schedule(SimpleNamespace(num_scheduled_tokens={old_id: 8}))
    sched.finish_requests([old_id], status)
    sched.requests.pop(old_id)

    new = _new_request(_stage0_id("s", 1))
    sched.add_request(new)
    # The step that hands the finish to the worker and schedules the new request (OmniARScheduler.schedule).
    sched._window_policy.on_schedule(
        sched.requests,
        SimpleNamespace(finished_req_ids={old_id}, scheduled_new_reqs=[SimpleNamespace(req_id=new.request_id)]),
    )
    update = _second_append("basic")
    sched._update_request_as_session(new, update)

    plan = update.model_intermediate_buffer["duplex"].get("stage0_window") or {}
    assert plan.get("carried_units", 0) == carried


@pytest.mark.parametrize("raw_leader", ["repeated", "forbidden"])
def test_restored_window_preserves_native_listen_sampling(raw_leader: str) -> None:
    listen, leader, boundary = 3, 2, 4
    token_ids = {"listen_token_id": listen, "turn_eos_token_id": 9, "chunk_eos_token_id": boundary}
    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    model.model_stage = "llm"
    model._minicpmo45_native_duplex_token_ids_cache = token_ids
    model._minicpmo45_tokenizer_cache = SimpleNamespace(bad_token_ids=[leader] if raw_leader == "forbidden" else [])
    state = _state(carried_window_units=[_unit(100, 5)], current_turn_ended=True, pending_speech_context=True)
    _worker()._window_replacement_parts(
        state, {"replace": True, "mode": "basic", "drop_units": 0, "carried_units": 1, "replacement_prompt_len": 8}
    )
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(sessions={"s": state})
    row = SimpleNamespace(
        row_idx=0,
        request_id="new",
        session_id="s",
        seq=3,
        payload={"is_speech": False},
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        max_tokens=None,
    )
    logits = torch.tensor([[0.0, 0.0, 6.0, 5.9, 5.8] + [0.0] * 5])
    reference = logits.clone()
    model.prepare_duplex_sampling(logits, None, (row,))
    draw, early_listen_mask = model._minicpmo45_duplex_stage2_draws(
        logits,
        [0],
        {0: [leader] if raw_leader == "repeated" else []},
        token_ids,
        [(0.0, 1, 1.0)],
        SimpleNamespace(all_greedy=True),
    )
    assert draw.tolist() == [listen]
    assert early_listen_mask is None
    assert torch.equal(logits, reference)
    assert torch.equal(model._duplex_boundary_chunk_eos_probs(logits, boundary), reference.softmax(-1)[:, boundary])


def test_an_abort_with_nothing_to_keep_drops_the_sessions_earlier_window() -> None:
    """A later finish with nothing to keep replaces the session's earlier window; the worker is told to drop it."""
    sched = _scheduler()
    old_id = _stage0_id("s", 0)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old_id] = old
    _finish(sched, [old_id])
    assert "s" in _kept(sched)

    empty_id = _stage0_id("s", 1)
    sched.requests[empty_id] = _new_request(empty_id)
    _finish(sched, [empty_id])

    assert "s" not in _kept(sched)


def test_a_first_plan_that_places_nothing_drops_the_carry_on_both_sides() -> None:
    sched = _scheduler()
    session = _new_request(_stage0_id("s", 1))
    session._minicpmo45_carried_window = {"units": [dict(unit) for unit in CARRIED], "previous": []}
    # The open unit starts at the closing boundary, so this plan records no unit.
    session._minicpmo45_window_open_start = 12
    update = _second_append("basic")

    sched._update_request_as_session(session, update)

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert "replace" not in plan
    assert "carried_units" not in plan
    assert session._minicpmo45_carried_window is None

    helper = _worker()
    state = _state(carried_window_units=[_unit(100, 5), _unit(200, 6)])
    assert helper._window_replacement_parts(state, plan) is None
    assert state.carried_window_units == []


def test_two_sessions_keep_their_own_windows() -> None:
    sched = _scheduler()
    for name, units in (("a", CARRIED[:1]), ("b", CARRIED)):
        request_id = _stage0_id(name, 0)
        request = _new_request(request_id)
        request._minicpmo45_window_units = [dict(unit) for unit in units]
        sched.requests[request_id] = request
    _finish(sched, [_stage0_id("a", 0), _stage0_id("b", 0)])

    new_b = _new_request(_stage0_id("b", 1))
    _start(sched, new_b)
    assert [unit["length"] for unit in new_b._minicpmo45_carried_window["units"]] == [5, 6]
    assert list(_kept(sched)) == ["a"]

    helper = _worker()
    _keep(helper, "a", _state(session_id="a", window_units=[_unit(100, 5)]))
    _keep(helper, "b", _state(session_id="b", window_units=[_unit(200, 5), _unit(300, 6)]))
    _hand(helper, "b")
    restored = _state(session_id="b")
    helper.restore_window_units(restored)
    assert [unit.token_ids[0] for unit in restored.carried_window_units] == [200, 300]
    assert list(helper._carried_window_units) == ["a"]


def test_the_scheduler_keeps_at_most_the_session_cap_and_the_worker_follows() -> None:
    names = [f"s{k}" for k in range(CARRIED_WINDOW_MAX_SESSIONS + 1)]
    # s0 is kept again just before the last one, so it is the newest and s1 is the one dropped.
    order = [*names[:-1], names[0], names[-1]]

    sched = _scheduler()
    helper = _worker()
    for epoch, name in enumerate(order):
        request_id = _stage0_id(name, epoch)
        request = _new_request(request_id)
        request._minicpmo45_window_units = [dict(unit) for unit in CARRIED[:1]]
        sched.requests[request_id] = request
        ops = _finish(sched, [request_id])
        worker_state = _state(session_id=name, window_units=[_unit(100, 5)])
        helper.apply_carry_ops(ops, {request_id: worker_state}.get, lambda sid: None)

    expected = [*names[2:-1], names[0], names[-1]]
    assert list(_kept(sched)) == expected
    assert list(helper._carried_window_units) == expected


def test_ordinary_request_does_not_allocate_window_carry_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _upstream(OmniARScheduler, "add_request"),
        "add_request",
        lambda self, request: self.requests.__setitem__(request.request_id, request),
    )
    monkeypatch.setattr(_upstream(OmniARScheduler, "finish_requests"), "finish_requests", lambda self, ids, st: [])
    monkeypatch.setattr(
        _upstream(OmniARScheduler, "_update_after_schedule"), "_update_after_schedule", lambda self, out: None
    )
    sched = _scheduler()
    sched._enforce_kstep_span_uniformity = lambda out: None
    sched._clear_kv_wait_starts = lambda ids: None

    request = _new_request("chatcmpl-1")
    sched.add_request(request)
    sched._update_after_schedule(SimpleNamespace(num_scheduled_tokens={"chatcmpl-1": 1}))
    sched.finish_requests(["chatcmpl-1"], RequestStatus.FINISHED_ABORTED)
    assert sched._window_policy.carry is None


def test_an_abort_and_the_next_request_in_one_step_hand_the_window_over() -> None:
    """The worker adds finished requests' entries before it starts the step's new requests; so does the scheduler."""
    sched = _scheduler()
    old_id, new_id = _stage0_id("s", 0), _stage0_id("s", 1)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old_id] = old
    _carry(sched)
    sched._window_policy.before_finish(sched.requests, [old_id], aborted=True)
    new = _new_request(new_id)
    sched.requests[new_id] = new

    sched._window_policy.on_schedule(
        sched.requests, SimpleNamespace(finished_req_ids={old_id}, scheduled_new_reqs=[SimpleNamespace(req_id=new_id)])
    )

    assert [unit["length"] for unit in new._minicpmo45_carried_window["units"]] == [5, 6]
    assert "s" not in _kept(sched)


def test_a_request_whose_first_plan_already_went_out_gets_no_carry() -> None:
    """The worker drops its carried units at the first window plan; a carry handed over after it could not be placed."""
    sched = _scheduler()
    old_id = _stage0_id("s", 0)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old_id] = old
    _finish(sched, [old_id])
    new = _new_request(_stage0_id("s", 1))
    new._minicpmo45_window_planned = True

    _start(sched, new)

    assert getattr(new, "_minicpmo45_carried_window", None) is None
    assert "s" not in _kept(sched)


@pytest.mark.parametrize("seed", range(5))
def test_the_worker_restores_exactly_what_the_scheduler_hands_over(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    """Both sides through the same random steps: aborts, normal finishes, requests aborted before they ever ran,
    new requests, a moving clock and a cap of 3. The worker applies the scheduler's ops; every request the
    scheduler hands a window gets exactly those units on the worker, and no other request gets any."""
    import random

    import vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv as window_kv

    monkeypatch.setattr(window_kv, "CARRIED_WINDOW_MAX_SESSIONS", 3)
    rng = random.Random(seed)
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    sched = _scheduler()
    _carry(sched)
    helper = _worker()
    helper.sessions = {}
    sessions = [f"s{k}" for k in range(8)]
    epoch = dict.fromkeys(sessions, -1)
    running: dict[str, Request] = {}
    session_of: dict[str, str] = {}
    handed = 0
    for _ in range(400):
        clock[0] += rng.choice([0.0, 0.5, 2.0, 7.0])
        finishing = [s for s in sessions if s in running and rng.random() < 0.3]
        starting = [s for s in sessions if s not in running and s not in finishing and rng.random() < 0.3]
        never_ran = {s for s in starting if rng.random() < 0.2}
        aborted: list[str] = []
        normal: list[str] = []
        for s in finishing:
            (aborted if rng.random() < 0.7 else normal).append(running[s].request_id)
        new_reqs = []
        for s in starting:
            epoch[s] += 1
            req = _new_request(_stage0_id(s, epoch[s]))
            sched.requests[req.request_id] = req
            session_of[req.request_id] = s
            if s in never_ran:
                req._minicpmo45_started = False
                aborted.append(req.request_id)  # added and aborted before it was ever scheduled
            else:
                new_reqs.append(req)
        finished_ids = set(aborted) | set(normal)
        sched._window_policy.before_finish(sched.requests, aborted, aborted=True)
        sched._window_policy.before_finish(sched.requests, normal, aborted=False)
        ops = sched._window_policy.on_schedule(
            sched.requests,
            SimpleNamespace(
                finished_req_ids=finished_ids,
                scheduled_new_reqs=[SimpleNamespace(req_id=r.request_id) for r in new_reqs],
            ),
        )
        # The worker's step: the scheduler's ops while the finished requests' state still exists, then the frees,
        # then the new requests' first prefill.
        states = {rid: helper.sessions.get(session_of[rid]) for rid in finished_ids}
        helper.apply_carry_ops(ops, states.get, lambda sid: None)
        for request_id in finished_ids:
            helper.sessions.pop(session_of[request_id], None)
            running.pop(session_of[request_id], None)
            sched.requests.pop(request_id, None)
        for req in new_reqs:
            s = session_of[req.request_id]
            state = _state(session_id=s)
            helper.restore_window_units(state)
            handed_window = getattr(req, "_minicpmo45_carried_window", None)
            if handed_window is not None:
                handed += 1
                assert [len(unit.token_ids) for unit in state.carried_window_units] == [
                    unit["length"] for unit in handed_window["units"]
                ]
            else:
                assert state.carried_window_units == []
            # This request closes 0-2 units of its own before it finishes; both sides see the same ones.
            n = rng.randint(0, 2)
            req._minicpmo45_window_units = [{"length": 5, "generated_token_ids": []} for _ in range(n)]
            state.window_units = [_unit(100 + 10 * k, 5) for k in range(n)]
            helper.sessions[s] = state
            running[s] = req
        assert set(helper._carried_window_units) == set(_kept(sched))
    assert handed > 0


def test_finishes_of_one_session_are_ordered_by_epoch_number() -> None:
    """Epochs 9 and 10 finish in one step: the later epoch's window is the one kept, as on the worker."""
    sched = _scheduler()
    for ep, units in ((9, CARRIED[:1]), (10, CARRIED)):
        request_id = _stage0_id("s", ep)
        request = _new_request(request_id)
        request._minicpmo45_window_units = [dict(unit) for unit in units]
        sched.requests[request_id] = request

    ops = _finish(sched, [_stage0_id("s", 10), _stage0_id("s", 9)])

    assert [unit["length"] for unit in _kept(sched)["s"]["units"]] == [5, 6]
    assert [op.request_id for op in ops if op.kind == "keep"] == [_stage0_id("s", 10)]


def test_an_abort_of_a_request_that_already_finished_keeps_nothing() -> None:
    """Upstream skips such a request, so its finish never reaches the worker again; nothing may wait for it."""
    sched = _scheduler()
    request_id = _stage0_id("s", 0)
    request = _new_request(request_id)
    request._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    request.status = RequestStatus.FINISHED_STOPPED
    sched.requests[request_id] = request

    _carry(sched)
    sched._window_policy.before_finish(sched.requests, [request_id], aborted=True)

    assert _carry(sched).pending == {}


def test_a_request_aborted_before_its_first_step_leaves_the_sessions_window_for_the_next_one() -> None:
    """A second barge-in while the replacement request still waits: the window goes on to the request after it."""
    sched = _scheduler()
    old_id = _stage0_id("s", 0)
    old = _new_request(old_id)
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old_id] = old
    _finish(sched, [old_id])
    queued = _new_request(_stage0_id("s", 1))
    queued._minicpmo45_started = False
    sched.requests[queued.request_id] = queued

    _finish(sched, [queued.request_id])
    newer = _new_request(_stage0_id("s", 2))
    _start(sched, newer)

    assert [unit["length"] for unit in newer._minicpmo45_carried_window["units"]] == [5, 6]


def test_units_handed_to_a_request_that_never_got_its_state_go_on_with_its_abort() -> None:
    helper = _worker()
    _keep(helper, "s", _state(window_units=[_unit(100, 5)]), request_id="w")
    helper.apply_carry_ops([WindowOperation("hand", "s", "x")], lambda rid: None, lambda sid: None)

    packed = helper._handed_window_units["s"][1]
    # x is aborted before its state was created; the scheduler keeps the units it carried.
    helper.apply_carry_ops([WindowOperation("keep", "s", "x")], lambda rid: None, lambda sid: None)
    assert helper._carried_window_units["s"] is packed
    helper.apply_carry_ops([WindowOperation("hand", "s", "z")], lambda rid: None, lambda sid: None)
    state = _state()
    helper.restore_window_units(state)

    assert [unit.token_ids[0] for unit in state.carried_window_units] == [100]


def test_units_handed_to_a_request_that_finished_without_a_state_are_freed() -> None:
    helper = _worker()
    _keep(helper, "s", _state(window_units=[_unit(100, 5)]))
    helper.apply_carry_ops([WindowOperation("hand", "s", "x")], lambda rid: None, lambda sid: None)

    helper.forget_handed_window_units("s", "other")
    assert "s" in helper._handed_window_units
    helper.forget_handed_window_units("s", "x")
    assert helper._handed_window_units == {}


def test_the_real_schedule_hands_the_window_and_sends_the_decision_with_the_step() -> None:
    """Through OmniARScheduler.schedule() with the real KV allocator: the hand happens in the request's first
    scheduled step and the op travels in that step's output."""
    from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.structured_output import StructuredOutputManager

    config = VllmConfig()
    config.model_config = SimpleNamespace(
        scheduler_window_policy="vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv.MiniCPMO45SchedulerWindowPolicy",
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=64,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption="fail",
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=64, max_num_seqs=2, max_num_batched_tokens=64, is_encoder_decoder=False
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 4
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer = FullAttentionManager.layer_config(spec)
    kv_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer": layer})],
    )
    sched = OmniARScheduler(config, kv_config, MagicMock(spec=StructuredOutputManager), 16)
    _carry(sched).windows["s"] = {"units": [dict(unit) for unit in CARRIED], "previous": [], "time": time.monotonic()}
    request = Request(
        request_id=_stage0_id("s", 1),
        prompt_token_ids=[1] * 8,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        arrival_time=0.0,
        block_hasher=None,
    )
    sched.add_request(request)
    assert getattr(request, "_minicpmo45_carried_window", None) is None  # not at add_request any more

    output = sched.schedule()

    assert output.duplex_carry_ops == [WindowOperation("hand", "s", request.request_id)]

    assert [unit["length"] for unit in request._minicpmo45_carried_window["units"]] == [5, 6]
    assert sched.schedule().duplex_carry_ops == []


def test_a_keep_this_side_cannot_fill_stores_nothing_and_says_so(caplog: pytest.LogCaptureFixture) -> None:
    """The scheduler keeps only windows with units; a keep the worker has nothing for is the disagreement itself."""
    helper = _worker()
    _keep(helper, "s", _state(window_units=[_unit(100, 5)]), request_id="w")

    with caplog.at_level("WARNING"):
        helper.apply_carry_ops([WindowOperation("keep", "s", "x")], lambda rid: None, lambda sid: None)

    assert helper._carried_window_units == {}
    assert "kept request x for session s" in caplog.text


def _first_input(request: Request, mode: str = "basic") -> dict:
    info = _second_append(mode).model_intermediate_buffer
    duplex = info["duplex"]
    duplex.update(seq=1, payload={"is_speech": True})
    duplex["runtime_config"]["duplex_boundary_token_ids"] = {
        "listen_token_id": LISTEN,
        "turn_eos_token_id": TURN_EOS,
        "unit_end_token_id": UNIT_END,
        "chunk_eos_token_id": CHUNK_EOS,
        "chunk_tts_eos_token_id": CHUNK_TTS_EOS,
    }
    request.model_intermediate_buffer = info
    return duplex


@pytest.mark.parametrize("old_control", [False, True])
def test_rollback_to_zero_keeps_the_previous_epoch_intact(old_control):
    sched = _scheduler()
    new = _new_request(_stage0_id("s", 1))
    _first_input(new)
    units = [{**CARRIED[0], "seq": 7, "is_interruption": old_control}, CARRIED[1]]
    _kept(sched)["s"] = {
        "source": _stage0_id("s", 0),
        "seq": 8,
        "previous": [],
        "units": units,
        "close_on_next_input": False,
    }
    policy = sched._window_policy
    policy.prepare_admission(new, 4096)
    update = _second_append("basic")
    duplex = update.model_intermediate_buffer["duplex"]
    duplex["payload"] = {"duplex_interruption": True, "rollback_after_seq": 0}
    policy.prepare_append(sched, new, update, segment_output_ids=[40], completed_terminator=CHUNK_EOS)

    rollback = duplex["stage0_window"]["tail_rollback"]
    assert rollback["cut_pos"] == 3 + 5 + 6
    assert rollback["kept_unit_count"] == 2
    assert rollback["reclose_last_kept"] is False
    assert rollback["rolled_unit_inputs"] == [(1, 6)]


@pytest.mark.parametrize("owned", [False, True])
def test_tokenizerless_first_audio_rollback_excludes_reserved_context(owned):
    sched = _scheduler()
    request_id = _stage0_id("s", 0)
    new = _new_request(request_id)
    update = _second_append("basic", high=4096)
    duplex = update.model_intermediate_buffer["duplex"]
    duplex["payload"] = {"duplex_interruption": True, "rollback_after_seq": 0}
    cfg: dict[str, object] = {"duplex_window_config": duplex["runtime_config"]["duplex_window_config"]}
    _apply_first_append_context_tokens(
        cfg, tokenizer=None, instructions=None, initial_user_text=None, ref_sample_count=None
    )
    duplex["runtime_config"] = cfg
    prompt = build_duplex_data_plane_prompt(
        request_id=request_id,
        fence=DuplexFence("s", turn_id=0),
        session_config={},
        runtime_config=cfg,
        seq=1,
        turn_seq=1,
        payload={"audio": base64.b64encode(bytes(16000 * 4)).decode(), "format": "pcm_f32le"},
        final=False,
    )
    new.model_intermediate_buffer = prompt["model_intermediate_buffer"]
    first = new.model_intermediate_buffer["duplex"]
    first["session_window_owned"] = owned
    new.num_prompt_tokens = len(prompt["prompt_token_ids"])
    policy = sched._window_policy
    policy.prepare_admission(new, 4096)
    policy.prepare_append(sched, new, update, segment_output_ids=[40], completed_terminator=CHUNK_EOS)
    rollback = duplex["stage0_window"]["tail_rollback"]
    assert rollback["rolled_unit_inputs"] == [(1, 11)]
    assert rollback["cut_pos"] == first["open_input_start"] == cfg["duplex_window_prefix_tokens"] == 48
    assert rollback["replacement_prompt_len"] == 48 + 11 + 2 + 1


@pytest.mark.parametrize("mode", ["basic", "context", "off"])
@pytest.mark.parametrize("parked", [True, False])
def test_first_admission_replays_only_the_accepted_open_input(mode, parked):
    sched = _scheduler()
    old = _new_request(_stage0_id("partial", 0))
    _first_input(old, mode)
    policy = sched._window_policy
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    if parked:
        old.append_output_token_ids([CHUNK_EOS])
    # Three reserved rows still in flight. A partially executed prefill
    # must not commit the rest of the audio or its unconsumed sample.
    old.num_in_flight_tokens = 0 if parked else 3
    policy.observe_progress(old)
    policy.before_finish(sched.requests, [old.request_id], aborted=True)
    new = _new_request(_stage0_id("partial", 1))
    first = _first_input(new, mode)
    policy.prepare_admission(new, 4096)
    plan = first["stage0_window"]
    cut = policy.carry.pending[old.request_id]
    assert cut["rows"] == (6 if parked else 4)
    assert cut["tail"] == ([40, CHUNK_EOS, UNIT_END] if parked else [LISTEN, UNIT_END])
    assert plan["close_on_next_input"] == parked
    assert new.num_prompt_tokens == 9 + cut["rows"] + len(cut["tail"]) + int(parked)
    assert len(new.prompt_token_ids) == new.num_prompt_tokens
    assert plan["replay_cut"] == new.request_id
    ops = policy.on_schedule(
        {new.request_id: new}, SimpleNamespace(finished_req_ids={old.request_id}, scheduled_new_reqs=[])
    )
    assert [op.kind for op in ops] == ["keep", "restore"]
    assert ops[1].source_request_id == old.request_id


@pytest.mark.parametrize("sample_room", [1, 4])
@pytest.mark.parametrize("excess", [-1, 0, 1, 109])
def test_full_history_recovery_at_context_limit(mocker, sample_room, excess):
    sched = _scheduler()
    source = _stage0_id("full", 0)
    new = _new_request(_stage0_id("full", 1))
    first = _first_input(new, "off")
    new.client_index = 3
    units = [{"length": 400, "generated_token_ids": []}, {"length": 400, "generated_token_ids": []}]
    _kept(sched)["full"] = {"source": source, "seq": 5, "previous": [], "units": units, "close_on_next_input": True}
    projected = new.num_prompt_tokens + 800 + 1
    sched.num_sampled_tokens_per_step = sample_room
    sched.max_model_len = projected + sample_room - excess
    admit = mocker.patch.object(Scheduler, "add_request")
    sched.add_request(new)
    if excess <= 0:
        admit.assert_called_once_with(new)
        assert first["stage0_window"]["carried_unit_lengths"] == [400, 400]
        assert new.num_prompt_tokens == projected
        return

    admit.assert_not_called()
    assert "stage0_window" not in first
    assert not _carry(sched).admitted
    assert _kept(sched)["full"]["units"] == units
    # A late append with the same ID cannot start from an empty template.
    sched.add_request(_new_request(new.request_id))
    admit.assert_not_called()
    sched.release_overflowed_requests([new.request_id])
    sched.requests_needing_kv_transfer = sched.active_kv_transfers = sched.waiting_for_transfer_free = set()
    sched.finished_req_ids = set()
    sched.connector = sched.ec_connector = None
    mocker.patch.object(Scheduler, "has_unfinished_requests", return_value=False)
    assert sched.has_requests()
    outputs: dict[int, list[EngineCoreOutput]] = {}
    sched._emit_streaming_context_overflow_outputs(outputs)
    sched._emit_streaming_context_overflow_outputs(outputs)
    (error,) = outputs[3]
    assert error.request_id == new.request_id and error.finish_reason == FinishReason.ERROR
    assert not error.is_segment_finished
    assert error.stop_reason.startswith("context_length_exceeded:")
    assert str(projected) in error.stop_reason
    assert not sched.has_requests()


def test_window_survives_idle_until_session_release(monkeypatch):
    sched = _scheduler()
    old = _new_request(_stage0_id("lease", 0))
    _first_input(old)
    policy = sched._window_policy
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    policy.observe_progress(old)
    _finish(sched, [old.request_id])
    monkeypatch.setattr("time.monotonic", lambda: 1e15)
    empty = SimpleNamespace(finished_req_ids=set(), scheduled_new_reqs=[])
    assert policy.on_schedule({}, empty) == []
    new = _new_request(_stage0_id("lease", 1))
    first = _first_input(new)
    policy.prepare_admission(new, 4096)
    assert first["stage0_window"]["replay_cut"] == new.request_id
    policy.release_session("lease")
    assert policy.on_schedule({}, empty) == []
    assert "lease" not in _kept(sched)


def test_replay_preserves_native_raw_draws_at_the_settled_cut():
    state = _MiniCPMO45Stage0SessionState("raw")
    state.replay_samples[4] = ([51], [(71, LISTEN), (CHUNK_EOS, None), (85, 85)])
    assert state.accepted_sampling_history(4, [71, CHUNK_EOS]) == [51, LISTEN]
    assert state.accepted_sampling_history(4, [71, 99]) is None
    assert state.accepted_sampling_history(4, []) == [51]


def test_cut_before_first_decode_closes_seeded_active_turn():
    sched = _scheduler()
    request = _new_request(_stage0_id("seeded", 0))
    first = _first_input(request)
    first["runtime_config"]["initial_user_text"] = "tell a story"
    request.num_in_flight_tokens = 4
    policy = sched._window_policy
    policy.prepare_admission(request, 4096)
    policy.observe_progress(request)
    cut = request._minicpmo45_settled
    assert cut["accepted"] == []
    assert cut["tail"] == [TURN_EOS, LISTEN, UNIT_END]


@pytest.mark.parametrize("backend", [False, True], ids=["client-text", "tool-result"])
@pytest.mark.parametrize("forced", [False, True])
def test_cancel_at_text_prefill_boundary(backend, forced):
    policy = _scheduler()._window_policy
    old = _new_request(_stage0_id("text-cut", 0))
    duplex = _first_input(old)
    duplex["payload"] = {"force_listen": forced}
    if backend:
        duplex["runtime_config"][APPEND_TEXT_TOKEN_IDS_KEY] = [20, 21]
        duplex["runtime_config"]["duplex_tool_frame_lengths"] = [2]
    else:
        duplex["payload"].update(type="text", text_token_ids=[20, 21])
    policy.prepare_admission(old, 4096)
    # Observe the same append on both sides of its last input row, before
    # accepting a decoder token. A partial text prompt cannot open the turn.
    old.num_computed_tokens = old.num_prompt_tokens - 1
    policy.observe_progress(old)
    assert old._minicpmo45_settled["tail"] == [LISTEN, UNIT_END]
    assert "tool_lengths" not in old._minicpmo45_settled["units"][-1]
    old.num_computed_tokens += 1
    policy.observe_progress(old)
    assert old._minicpmo45_settled["units"][-1].get("tool_lengths", ()) == ((2,) if backend else ())
    turn_open = backend or not forced
    cut = old._minicpmo45_settled
    assert cut["turn"].pending_speech_context
    assert cut["tail"] == ([TURN_EOS] if turn_open else []) + [LISTEN, UNIT_END]
    old._all_token_ids[-1] = CHUNK_EOS
    policy.observe_progress(old)
    assert old._minicpmo45_settled["close_on_next_input"] is turn_open


@pytest.mark.parametrize("backend", [False, True], ids=["client-text", "tool-result"])
@pytest.mark.parametrize("parked", [False, True])
def test_first_text_after_cancel_reopens_the_turn(backend, parked):
    import numpy as np

    runtime = stage0_vision_runtime()
    token = runtime._embed_token
    previous = [31, runtime.chunk_eos_token_id, runtime.unit_end_token_id]
    kept = _MiniCPMO45CarriedWindow.pack([_MiniCPMO45WindowUnit([token(i) for i in previous], previous)])
    kept.sampling_history = [51, 52]
    sched = _scheduler()
    policy = sched._window_policy
    new = _new_request(_stage0_id("text-resume", 1))
    duplex = _first_input(new, "off")
    duplex["playback_rollback_floor_seq"] = 0
    duplex["payload"] = {"is_speech": False} if backend else {"type": "text", "text_token_ids": [20, 21]}
    if backend:
        duplex["runtime_config"][APPEND_TEXT_TOKEN_IDS_KEY] = [20, 21]
    policy.prepare_admission(new, 4096)
    policy.carry.windows["text-resume"] = {
        "source": _stage0_id("text-resume", 0),
        "seq": 1,
        "units": [{"length": len(previous), "generated_token_ids": []}],
        "previous": [],
        "close_on_next_input": parked,
    }
    policy.prepare_admission(new, 4096)
    assert not duplex["payload"].get("force_listen")
    runtime._replay_windows = {new.request_id: kept}
    state = _MiniCPMO45Stage0SessionState("text-resume", window_enabled=True)
    state.context_token_ids = [24, 25, 26]
    state.context_embeds = [token(i) for i in state.context_token_ids]
    kwargs = MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_prefill_kwargs(duplex, duplex["payload"])
    audio = np.zeros(4 if backend else 0, dtype=np.float32)
    result = runtime._stage_prefill_embeddings_only(state, audio, **kwargs)
    assert result["success"]
    assert not state.current_turn_ended and state.pending_speech_context and state.pending_speech_response_open
    closed = [31, *([runtime.turn_eos_token_id] if parked else []), *previous[-2:]]
    prefix = [*state.context_token_ids, *closed]
    assert result["input_token_ids"][: duplex["open_input_start"]] == prefix
    assert result["input_token_ids"][-2:] == [20, 21]
    assert result["num_input_tokens"] == new.num_prompt_tokens
    assert new._minicpmo45_window_units[-1]["length"] == len(closed)
    assert kept.token_ids == [previous]

    state.generated_tokens.append(81)
    control = _second_append("off")
    interrupt = control.model_intermediate_buffer["duplex"]
    interrupt["runtime_config"] = duplex["runtime_config"]
    interrupt["payload"] = {"duplex_interruption": True, "rollback_after_seq": 0}
    policy.prepare_append(sched, new, control, segment_output_ids=[81], completed_terminator=CHUNK_EOS)
    rollback = interrupt["stage0_window"]["tail_rollback"]
    runtime._build_tail_rollback_prefill(state, rollback, seq=2, append_identity=(1, 2), start_time=0.0)
    assert state.generated_tokens == [51, 52]


def test_window_unit_only_snapshots_sampling_history_when_tracking_playback():
    runtime = stage0_vision_runtime()
    for playback, expected in [({}, None), ({"playback_rollback_floor_seq": 0}, [71])]:
        state = _MiniCPMO45Stage0SessionState("history", window_enabled=True, generated_tokens=[71])
        payload = {"text_token_ids": [20, 21]}
        kwargs = MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_prefill_kwargs(
            {"seq": 1, **playback}, payload
        )
        result = runtime._stage_prefill_embeddings_only(state, None, **kwargs)
        assert result["success"]
        state.generated_tokens.append(81)
        assert state.pending_window_unit.history_before == expected


def test_already_listening_at_cancel_does_not_force_next_speech_to_listen():
    sched = _scheduler()
    old = _new_request(_stage0_id("listening", 0))
    _first_input(old)
    old._all_token_ids[-1] = LISTEN
    policy = sched._window_policy
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    policy.observe_progress(old)
    _finish(sched, [old.request_id])
    new = _new_request(_stage0_id("listening", 1))
    duplex = _first_input(new)
    policy.prepare_admission(new, 4096)
    assert not duplex["stage0_window"]["close_on_next_input"]
    assert "force_listen" not in duplex["payload"]


@pytest.mark.parametrize(
    ("samples", "close_next"),
    [([LISTEN], False), ([40, CHUNK_EOS], True), ([TURN_EOS, LISTEN], False)],
)
def test_explicit_response_cancellation_respects_native_turn_decision(samples, close_next):
    sched = _scheduler()
    policy = sched._window_policy
    old = _new_request(_stage0_id("explicit", 0))
    first = _first_input(old)
    first["payload"] = {"open_assistant_turn": True, "is_speech": False}
    old._all_token_ids[-1] = samples[0]
    old.append_output_token_ids(samples[1:])
    old.num_computed_tokens = old.num_tokens
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    # A repeated observation of the same unit must not reopen an ended turn.
    policy.observe_progress(old)
    policy.observe_progress(old)
    _finish(sched, [old.request_id])
    new = _new_request(_stage0_id("explicit", 1))
    first = _first_input(new)
    policy.prepare_admission(new, 4096)
    assert first["stage0_window"]["close_on_next_input"] is close_next
    assert bool(first["payload"].get("force_listen")) is close_next


def test_cancel_while_replaying_only_the_prefix_preserves_original_cut():
    sched = _scheduler()
    policy = sched._window_policy
    source = _new_request(_stage0_id("double-cut", 0))
    _first_input(source)
    policy.prepare_admission(source, 4096)
    _start(sched, source)
    policy.observe_progress(source)
    _finish(sched, [source.request_id])
    original = _kept(sched)["double-cut"]

    middle = _new_request(_stage0_id("double-cut", 1))
    first = _first_input(middle)
    policy.prepare_admission(middle, 4096)
    _start(sched, middle)
    middle.num_computed_tokens = first["open_input_start"] - 1
    middle.num_in_flight_tokens = 0
    policy.observe_progress(middle)
    assert not getattr(middle, "_minicpmo45_settled", None)
    policy.before_finish(sched.requests, [middle.request_id], aborted=True)

    last = _new_request(_stage0_id("double-cut", 2))
    first = _first_input(last)
    policy.prepare_admission(last, 4096)
    assert first["stage0_window"]["replay_cut"] == last.request_id
    ops = policy.on_schedule(
        {last.request_id: last},
        SimpleNamespace(
            finished_req_ids={middle.request_id}, scheduled_new_reqs=[SimpleNamespace(req_id=last.request_id)]
        ),
    )
    assert _kept(sched)["double-cut"] is original
    assert [(op.kind, op.source_request_id) for op in ops] == [("restore", source.request_id)]


def test_empty_explicit_opening_preserves_next_units_native_listen_at_cancel():
    sched = _scheduler()
    policy = sched._window_policy
    old = _new_request(_stage0_id("cross-unit", 0))
    first = _first_input(old)
    first["payload"] = {"open_assistant_turn": True, "is_speech": False}
    old._all_token_ids[-1] = CHUNK_EOS
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    policy.observe_progress(old)

    update = _second_append("basic")
    second = update.model_intermediate_buffer["duplex"]
    second["runtime_config"] = first["runtime_config"]
    second["payload"] = {"is_speech": False}
    sched._update_request_as_session(old, update)
    old.append_output_token_ids([LISTEN])
    old.num_computed_tokens = old.num_tokens
    policy.observe_progress(old)
    _finish(sched, [old.request_id])
    new = _new_request(_stage0_id("cross-unit", 1))
    first = _first_input(new)
    policy.prepare_admission(new, 4096)
    assert not first["stage0_window"]["close_on_next_input"]
    assert "force_listen" not in first["payload"]


def test_delayed_finish_does_not_publish_an_expired_offer(monkeypatch):
    sched = _scheduler()
    _carry(sched)
    old = _new_request(_stage0_id("delayed", 0))
    old._minicpmo45_window_units = CARRIED
    new = _new_request(_stage0_id("delayed", 1))
    sched.requests.update({old.request_id: old, new.request_id: new})
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    sched._window_policy.before_finish(sched.requests, [old.request_id], aborted=True)
    monkeypatch.setattr(time, "monotonic", lambda: 101.0 + CARRIED_WINDOW_OFFER_TTL_S)
    ops = sched._window_policy.on_schedule(
        sched.requests,
        SimpleNamespace(finished_req_ids={old.request_id}, scheduled_new_reqs=[SimpleNamespace(req_id=new.request_id)]),
    )
    assert all(op.kind not in {"keep", "hand"} for op in ops)
    assert "delayed" not in _kept(sched)
    assert getattr(new, "_minicpmo45_carried_window", None) is None


def test_capacity_elides_unretained_copies_but_preserves_same_step_handoff(monkeypatch):
    monkeypatch.setattr("vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv.CARRIED_WINDOW_MAX_SESSIONS", 1)
    sched = _scheduler()
    _carry(sched)
    old = [_new_request(_stage0_id(sid, 0)) for sid in ("a", "b", "c")]
    new = _new_request(_stage0_id("a", 1))
    for req in old:
        req._minicpmo45_window_units = CARRIED
        sched.requests[req.request_id] = req
    sched.requests[new.request_id] = new
    ids = {r.request_id for r in old}
    sched._window_policy.before_finish(sched.requests, ids, aborted=True)
    ops = sched._window_policy.on_schedule(
        sched.requests,
        SimpleNamespace(finished_req_ids=ids, scheduled_new_reqs=[SimpleNamespace(req_id=new.request_id)]),
    )
    assert [op.kind for op in ops if op.session_id == "a"] == ["keep", "hand"]
    assert [op.session_id for op in ops if op.kind == "keep"] == ["a", "c"]
    assert list(_kept(sched)) == ["c"]


def test_filler_reuses_one_embedding_and_preserves_unit_lengths():
    helper = _worker()
    helper._embed_token = MagicMock(wraps=helper._embed_token)
    units = helper._filler_units([3, 4000], 3)
    helper._embed_token.assert_called_once_with(LISTEN)
    assert [len(u.token_ids) for u in units] == [3, 4000, 1]
    for u in units:
        assert all(token == LISTEN for token in u.token_ids)
        assert torch.cat(u.embeds).shape == (len(u.token_ids), 4)


def test_early_successor_settles_only_the_same_sessions_older_epoch(monkeypatch):
    sched = _scheduler()
    monkeypatch.setattr(
        _upstream(OmniARScheduler, "add_request"),
        "add_request",
        lambda self, req: self.requests.__setitem__(req.request_id, req),
    )
    policy = sched._window_policy
    old = _new_request(_stage0_id("early", 0))
    _first_input(old)
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    policy.observe_progress(old)
    other = _new_request(_stage0_id("other", 0))
    _start(sched, other)

    def finish(request_ids, status):
        assert request_ids == [old.request_id] and status == RequestStatus.FINISHED_ABORTED
        policy.before_finish(sched.requests, request_ids, aborted=True)
        sched.requests.pop(old.request_id)

    sched.finish_requests = finish
    new = _new_request(_stage0_id("early", 1))
    duplex = _first_input(new)
    sched.add_request(new)
    assert duplex["stage0_window"]["replay_cut"] == new.request_id
    assert set(sched.requests) == {new.request_id, other.request_id}


def test_new_input_padding_follows_physical_header_and_carried_rows():
    helper = _worker()
    helper.stage_padding_token_id = lambda: 9
    header = _MiniCPMO45CarriedWindow.pack([_unit_of([9, 1]), _unit_of([2])])
    kept = _MiniCPMO45CarriedWindow.pack([_unit_of([3, 4])])
    kept.header = header
    helper._replay_windows = {"new": kept}
    state = _state(pending_window_unit=_unit_of([7, 8]))
    plan = {
        "replace": True,
        "mode": "basic",
        "replay_cut": "new",
        "carried_units": 1,
        "carried_unit_lengths": [2],
        "replacement_prompt_len": 8,
    }
    pieces, ids = helper._window_replacement_parts(state, plan)
    assert ids == [9, 1, 2, 3, 4, 9, 7, 8]
    assert torch.cat(pieces)[:, 0].tolist() == ids


@pytest.mark.parametrize("unit_padding", [0, 2])
def test_tokenizerless_context_eviction_keeps_previous_text_inside_the_physical_template(unit_padding):
    update = _second_append("context", context_max_units=1)
    cfg = {"duplex_window_config": update.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]}
    _apply_first_append_context_tokens(
        cfg, tokenizer=None, instructions=None, initial_user_text=None, ref_sample_count=None
    )
    reserve = cfg["duplex_first_append_context_tokens"]
    helper = _worker()
    helper.stage_padding_token_id = lambda: 99
    header = [10, 11, 12]
    state = _state(
        context_prefix_token_ids=header[:1], context_suffix_token_ids=header[1:], pending_window_unit=_unit_of([20])
    )
    helper.take_staged_prefill = lambda *args: {
        "success": True,
        "inputs_embeds": torch.cat(_unit_of([*header, 20]).embeds),
        "input_token_ids": [*header, 20],
    }
    model = SimpleNamespace(
        model_stage="llm",
        _duplex_data_plane_helper=lambda: helper,
        _minicpmo45_duplex_session_state=lambda *args: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *args: {"epoch": 0, "seq": 1},
        _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
        get_input_embeddings=lambda ids: ids.float().reshape(-1, 1).expand(-1, 4),
    )
    prompt_len = reserve + unit_padding + 1
    ids, embeds, _ = MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.zeros(prompt_len, dtype=torch.long),
        _omni_prompt_len=prompt_len,
        duplex={
            "session_id": "s",
            "data_plane": True,
            "payload": {},
            "open_input_start": reserve,
            "runtime_config": cfg,
        },
    )
    expected_prompt = [99] * (reserve - len(header)) + header + [99] * unit_padding + [20]
    assert ids.tolist() == embeds[:, 0].tolist() == expected_prompt
    assert state.replay_inputs[1][2] == [99] * unit_padding + [20]
    assert state.prepared_input_token_ids == expected_prompt
    assert state.prepared_inputs_embeds[:, 0].tolist() == expected_prompt
    session = _new_request(_stage0_id("s", 0))
    session.num_prompt_tokens = reserve + 5 + 6
    session._minicpmo45_window_open_start = reserve + 5
    session._minicpmo45_window_units = [{"length": 5, "generated_token_ids": [41]}]
    update.model_intermediate_buffer["duplex"]["runtime_config"] = cfg
    _scheduler()._update_request_as_session(session, update)
    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["previous_token_ids"] == [41] and plan["drop_units"] == 1
    retained_len = session._minicpmo45_window_units[0]["length"]
    state.window_units = [_unit(30, 5), _unit(50, retained_len)]
    new_len = plan["replacement_prompt_len"] - reserve - len(plan["previous_token_ids"]) - retained_len
    state.pending_window_unit = _unit(70, new_len)
    rows, ids = helper._window_replacement_parts(state, plan)
    expected = [99] * (reserve - len(header)) + [
        10,
        41,
        11,
        12,
        *range(50, 50 + retained_len),
        *range(70, 70 + new_len),
    ]
    assert ids == expected
    assert torch.cat(rows)[:, 0].tolist() == expected


@pytest.mark.parametrize("surplus", [0, 1])
@pytest.mark.parametrize("in_place_control", [False, True])
def test_preempted_mixed_span_keeps_generated_rows_after_the_prompt(surplus, in_place_control):
    helper = _worker()
    helper.stage_padding_token_id = lambda: 99
    state = _state(
        context_token_ids=[10, 11],
        context_embeds=_unit_of([10, 11]).embeds,
        window_units=[_unit_of([12, 13])],
        pending_window_unit=_unit_of([14, 15]),
    )
    state.pending_window_unit.seq = 3
    state.pending_window_unit.history_before = []
    if not in_place_control:
        state.replay_inputs = {2: ([], 0, [], torch.zeros(0, 4), (), [])}
    helper.take_staged_prefill = lambda *args: {
        "success": True,
        "inputs_embeds": torch.cat(_unit_of([14, 15]).embeds),
        "input_token_ids": [14, 15],
    }
    model = SimpleNamespace(
        model_stage="llm",
        _duplex_data_plane_helper=lambda: helper,
        _minicpmo45_duplex_session_state=lambda *args: state,
        _minicpmo45_duplex_prefill_kwargs=lambda *args: {"epoch": 1, "seq": 3},
        _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
        get_input_embeddings=lambda ids: ids.float().reshape(-1, 1).expand(-1, 4),
    )
    length = 6 + surplus
    ids, embeds, _ = MiniCPMO45OmniForConditionalGeneration.preprocess(
        model,
        torch.tensor([0] * length + [16, 17]),
        _omni_prompt_len=length,
        _omni_num_computed_tokens=0,
        duplex={
            "session_id": "mixed",
            "stage0_window": {"tail_rollback": {"in_place": True}} if in_place_control else {},
            "open_input_start": 4,
            "data_plane": True,
            "payload": {},
            "runtime_config": {"duplex_window_config": {"sliding_window_mode": "basic"}},
        },
    )
    expected = [10, 11, 12, 13] + [99] * surplus + [14, 15, 16, 17]
    assert ids.tolist() == expected
    assert embeds[:, 0].tolist() == expected
    helper.unit_token_id = 1
    helper.unit_end_token_id = 2
    helper.turn_eos_token_id = 3
    helper._special_token_ids = lambda: {}
    rollback = helper._build_tail_rollback_prefill(
        state,
        {"kept_unit_count": 1, "rolled_unit_inputs": [(3, length - 4)], "in_place": True, "new_tail_len": length - 1},
        seq=4,
        append_identity=(1, 4),
        start_time=0.0,
    )
    assert rollback["input_token_ids"] == [*expected[4:length], LISTEN, 2, 1]
    assert torch.equal(rollback["inputs_embeds"][: length - 4], embeds[4:length])


@pytest.mark.parametrize("mode", ["basic", "context"])
@pytest.mark.parametrize("trim", [False, True])
def test_unowned_window_handoff_while_interrupting_first_unit(mode, trim):
    sched = _scheduler()
    old = _new_request(_stage0_id("s", 0))
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    old._minicpmo45_window_previous_token_ids = [70]
    sched.requests[old.request_id] = old
    new = _new_request(_stage0_id("s", 1))
    first = _first_input(new, mode)
    first.update(session_window_owned=False, payload={"type": "audio", "is_speech": True})
    _finish(sched, [old.request_id])
    _start(sched, new)
    update = _second_append(mode, high=19 if trim else 100, low=18, context_max_units=2 if trim else 24)
    update.prompt_token_ids = [0] * 4
    control = update.model_intermediate_buffer["duplex"]
    control.update(
        session_window_owned=False,
        payload={"type": "text", "force_listen": True, "duplex_interruption": True, "rollback_after_seq": 0},
    )
    assert sched._update_request_as_session(new, update)
    rb = control["stage0_window"]["tail_rollback"]
    assert rb["carried_unit_lengths"] == [5, 6]
    assert rb["keep_seq"] == 0 and not rb["in_place"]
    assert rb["drop_units"] == (1 if trim else 0)
    helper = _worker()
    helper.unit_token_id = 1
    helper.unit_end_token_id, helper.turn_eos_token_id = UNIT_END, TURN_EOS
    helper.chunk_eos_token_id, helper.chunk_tts_eos_token_id = CHUNK_EOS, CHUNK_TTS_EOS
    helper._special_token_ids = lambda: {}
    first_ids = [10, 11, 41, CHUNK_EOS, UNIT_END]
    last_ids = [20, 21, 22, 23, CHUNK_EOS, UNIT_END]
    _keep(helper, "s", _state(window_units=[_unit_of(first_ids), _unit_of(last_ids)]))
    pending = _unit(30, 6)
    pending.seq = 1
    pending.history_before = [71]
    state = _state(
        context_embeds=_unit_of([1, 2, 3]).embeds,
        context_prefix_token_ids=[1, 2],
        context_prefix_embeds=_unit_of([1, 2]).embeds,
        context_suffix_token_ids=[3],
        context_suffix_embeds=_unit_of([3]).embeds,
        pending_window_unit=pending,
        generated_tokens=[71, 40],
    )
    _hand(helper, "s", state)
    result = helper._build_tail_rollback_prefill(state, rb, seq=2, append_identity=(1, 2), start_time=0.0)
    previous = [*MARKER, 70, *([41] if trim else [])] if mode == "context" else []
    expected = [
        1,
        2,
        *previous,
        3,
        *([] if trim else first_ids),
        *last_ids[:-2],
        LISTEN,
        UNIT_END,
        *range(30, 36),
        LISTEN,
        UNIT_END,
        1,
    ]
    assert result["input_token_ids"] == result["inputs_embeds"][:, 0].tolist() == expected
    assert len(new.prompt_token_ids) == len(expected)
    assert state.generated_tokens == [71]
    assert new._minicpmo45_window_units[-1]["generated_token_ids"] == []


def _make_duplex_mgr(req_id: str, *, blocks=(0, 1), num_cached: int = 1, remove_fn=None):
    duplex_mgr = MiniCPMO45DuplexWindowManager.__new__(MiniCPMO45DuplexWindowManager)
    duplex_mgr.enable_caching = False
    duplex_mgr.block_size = 16
    duplex_mgr._null_block = -1
    duplex_mgr.req_to_blocks = {req_id: list(blocks)}
    duplex_mgr.num_cached_block = {req_id: num_cached}
    if remove_fn is not None:
        duplex_mgr._remove_blocks_in_range = remove_fn
    return duplex_mgr


@pytest.mark.parametrize(
    ("max_len_source", "limit", "sample_room", "expect_overflow"),
    [
        ("scheduler", 12, 1, True),
        ("vllm_config", 14, 3, True),
        ("model_config_only", 12, 1, False),
    ],
)
def test_tail_rollback_max_model_len_overflow_finishes_request_without_mutating_state(
    max_len_source: str,
    limit: int,
    sample_room: int,
    expect_overflow: bool,
):
    sched = _scheduler()
    sched.finish_requests = MagicMock()
    sched.num_sampled_tokens_per_step = sample_room
    session = _new_request(_stage0_id("rb-ovf", 0))
    _first_input(session, "basic")
    session.streaming_queue = deque([object()])

    duplex_mgr = None
    if expect_overflow:
        duplex_mgr = _make_duplex_mgr(session.request_id)
        sched.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[duplex_mgr]))
    if max_len_source == "scheduler":
        sched.max_model_len = limit
    elif max_len_source == "vllm_config":
        sched.max_model_len = None
        sched.vllm_config.model_config.max_model_len = limit
    else:
        sched.max_model_len = None
        sched.model_config = SimpleNamespace(max_model_len=limit)

    update = _second_append("basic", high=100, low=80)
    update.prompt_token_ids = [0] * 4
    control = update.model_intermediate_buffer["duplex"]
    control["payload"] = {
        "type": "text",
        "force_listen": True,
        "duplex_interruption": True,
        "rollback_after_seq": 0,
    }

    applied = sched._update_request_as_session(session, update)
    if expect_overflow:
        assert applied is False
        assert duplex_mgr is not None and duplex_mgr.req_to_blocks[session.request_id] == [0, 1]
        assert "stage0_window" not in control
        assert list(session.streaming_queue) == []
        sched.finish_requests.assert_called_once_with((session.request_id,), RequestStatus.FINISHED_ERROR)
        _, reason = sched._streaming_context_overflow[session.request_id]
        assert reason.startswith("context_length_exceeded:")
        assert "12" in reason
    else:
        assert applied is True
        sched.finish_requests.assert_not_called()
        assert control["stage0_window"]["tail_rollback"]["in_place"] is False
        assert len(update.prompt_token_ids) == 12
        assert len(session.prompt_token_ids) == 12


@pytest.mark.parametrize("in_place", [False, True])
def test_mode_off_tail_rollback_drops_handed_carried_window(in_place: bool) -> None:
    sched = _scheduler()
    old = _new_request(_stage0_id("s-off", 0))
    old._minicpmo45_window_units = [dict(unit) for unit in CARRIED]
    sched.requests[old.request_id] = old
    new = _new_request(_stage0_id("s-off", 1))
    first = _first_input(new, "off")
    first["payload"] = {"type": "audio", "is_speech": True}
    _finish(sched, [old.request_id])
    _start(sched, new)

    if in_place:
        duplex_mgr = _make_duplex_mgr(new.request_id)
        duplex_mgr._remove_blocks_in_range = lambda req_id, start, end: duplex_mgr.req_to_blocks[req_id].__setitem__(
            slice(start, end), [-1] * (end - start)
        )
        sched.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[duplex_mgr]))

    update = _second_append("off")
    update.prompt_token_ids = [0] * 4
    control = update.model_intermediate_buffer["duplex"]
    control["runtime_config"]["duplex_boundary_token_ids"] = {
        "listen_token_id": LISTEN,
        "turn_eos_token_id": TURN_EOS,
        "chunk_eos_token_id": CHUNK_EOS,
        "chunk_tts_eos_token_id": CHUNK_TTS_EOS,
        "unit_end_token_id": UNIT_END,
    }
    control["payload"] = {
        "type": "text",
        "force_listen": True,
        "duplex_interruption": True,
        "rollback_after_seq": 0,
    }
    assert sched._update_request_as_session(new, update)
    rb = control["stage0_window"]["tail_rollback"]
    assert rb["mode"] == "off"
    assert rb["in_place"] is in_place
    assert "carried_unit_lengths" not in rb
    assert new._minicpmo45_carried_window is None

    helper = _worker()
    helper.unit_token_id = 1
    helper.unit_end_token_id, helper.turn_eos_token_id = UNIT_END, TURN_EOS
    helper.chunk_eos_token_id, helper.chunk_tts_eos_token_id = CHUNK_EOS, CHUNK_TTS_EOS
    helper._special_token_ids = lambda: {}
    _keep(
        helper,
        "s-off",
        _state(
            window_units=[
                _unit_of([10, 11, 41, CHUNK_EOS, UNIT_END]),
                _unit_of([20, 21, 22, 23, CHUNK_EOS, UNIT_END]),
            ]
        ),
    )
    pending = _unit(30, 6)
    pending.seq = 1
    pending.history_before = [71]
    state = _state(
        context_embeds=_unit_of([1, 2, 3]).embeds,
        context_token_ids=[1, 2, 3],
        pending_window_unit=pending,
        generated_tokens=[71, 40],
    )
    _hand(helper, "s-off", state)
    assert len(state.carried_window_units) == 2

    result = helper._build_tail_rollback_prefill(state, rb, seq=2, append_identity=(1, 2), start_time=0.0)
    assert result["success"] is True
    assert state.carried_window_units == []
    expected_tail = [*range(30, 36), LISTEN, UNIT_END, 1]
    expected = expected_tail if in_place else [1, 2, 3, *expected_tail]
    assert result["input_token_ids"] == expected
    assert state.generated_tokens == [71]


def test_tail_rollback_falls_back_to_replace_when_computed_tokens_below_cut_pos() -> None:
    sched = _scheduler()
    session = _new_request(_stage0_id("rb-uncomputed", 0))
    _first_input(session, "basic")
    session.num_computed_tokens = 0

    duplex_mgr = _make_duplex_mgr(session.request_id, remove_fn=MagicMock())
    sched.kv_cache_manager = SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=[duplex_mgr]))

    update = _second_append("basic", high=100, low=80)
    update.prompt_token_ids = [0] * 4
    control = update.model_intermediate_buffer["duplex"]
    control["payload"] = {
        "type": "text",
        "force_listen": True,
        "duplex_interruption": True,
        "rollback_after_seq": 0,
    }
    assert sched._update_request_as_session(session, update)
    rb = control["stage0_window"]["tail_rollback"]
    assert rb["in_place"] is False
    assert control.get("meta") is None
    assert update.model_intermediate_buffer["meta"]["replace_streaming_prompt"] is True
    assert session.num_computed_tokens == 0
    duplex_mgr._remove_blocks_in_range.assert_not_called()


@pytest.mark.parametrize("close_before_text", [False, True])
def test_eviction_after_interruption_preserves_tool_frame(close_before_text):
    helper = _worker()
    helper.turn_eos_token_id = 77
    helper._embed_token = lambda token: torch.full((1, 4), float(token))
    unit = _unit_of([20, 21, 22, 23, 24])
    unit.tool_frames = [[21, 22]]
    helper._replay_windows = {"new": _MiniCPMO45CarriedWindow.pack([unit])}
    state = _state()
    plan = {
        "replace": True,
        "mode": "basic",
        "replay_cut": "new",
        "carried_units": 1,
        "carried_unit_lengths": [5],
        "close_before_text": close_before_text,
        "replacement_prompt_len": 8 + int(close_before_text),
    }
    helper._window_replacement_parts(state, plan)
    pieces, ids = helper._window_replacement_parts(
        state, {"replace": True, "mode": "basic", "drop_units": 1, "replacement_prompt_len": 5}
    )
    assert ids == [1, 2, 3, 21, 22]
    assert torch.cat(pieces)[-2:, 0].tolist() == [21, 22]


@pytest.mark.parametrize("rows, expected", [(2, []), (3, [21, 22]), (4, [21, 22]), (5, [21, 22, 23, 24])])
def test_keep_cut_then_evict_replays_only_complete_backend_frames(rows, expected):
    helper = _worker()
    helper._replay_windows = {}
    helper._replay_sources = {}
    source = _state()
    ids = [20, 21, 22, 23, 24]
    tensor = torch.cat(_unit_of(ids).embeds)
    source.replay_inputs[2] = ([], 3, ids, tensor, (2, 2), [])
    cut = WindowCut(2, 3, rows, (), (LISTEN, UNIT_END))
    helper.apply_carry_ops([WindowOperation("keep", "s", "old", cut)], lambda _: source, lambda _: None)
    state = _state()
    helper._window_replacement_parts(
        state,
        {
            "replace": True,
            "mode": "basic",
            "replay_cut": "old",
            "carried_units": 1,
            "carried_unit_lengths": [rows + 2],
        },
    )
    _, rebuilt = helper._window_replacement_parts(
        state,
        {
            "replace": True,
            "mode": "basic",
            "drop_units": 1,
            "replacement_prompt_len": len(expected),
        },
    )
    assert rebuilt == expected


@pytest.mark.parametrize("mode", ["basic", "context"])
@pytest.mark.parametrize("unpacked", [False, True])
def test_admission_eviction_replays_complete_result_from_cut(mode, unpacked):
    sched = _scheduler()
    policy = sched._window_policy
    old = _new_request(_stage0_id("archive", 0))
    cfg = _first_input(old, mode)["runtime_config"]
    cfg[APPEND_TEXT_TOKEN_IDS_KEY] = [21, 22]
    cfg["duplex_tool_frame_lengths"] = [2]
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    old.num_computed_tokens = old.num_prompt_tokens
    policy.observe_progress(old)
    policy.before_finish(sched.requests, [old.request_id], aborted=True)
    new = _new_request(_stage0_id("archive", 1))
    first = _first_input(new, mode)
    first["runtime_config"]["duplex_window_config"].update(
        context_max_units=0, basic_window_high_tokens=12, basic_window_low_tokens=11
    )
    policy.prepare_admission(new, 4096)
    plan = first["stage0_window"]
    assert plan["evicted_at_cut"] == 1 and plan["carried_units"] == 0
    assert new._duplex_archived_tool_lengths == [2]
    assert new.num_prompt_tokens == 11 and first["open_input_start"] == 5
    ops = policy.on_schedule(
        {new.request_id: new}, SimpleNamespace(finished_req_ids={old.request_id}, scheduled_new_reqs=[])
    )
    helper = _worker()
    helper._replay_windows = {}
    helper._replay_sources = {}
    source = _state(context_prefix_embeds=_unit(1, 3).embeds, context_prefix_token_ids=[1, 2, 3])
    ids = [7, 8, 9, 10, 21, 22]
    tensor = torch.cat(_unit_of(ids).embeds)
    source.replay_inputs[1] = ([], 3, ids, tensor.double() if unpacked else tensor, (2,), [])
    helper.apply_carry_ops(ops, lambda _: source, lambda _: None)
    assert (helper._replay_windows[old.request_id].units is not None) == unpacked
    state = _state(pending_window_unit=_unit(40, 6))
    _, rebuilt = helper._window_replacement_parts(state, plan)
    assert rebuilt == [1, 2, 3, 21, 22, *range(40, 46)]

    _start(sched, new)
    new.num_computed_tokens = new.num_prompt_tokens
    policy.observe_progress(new)
    policy.before_finish(sched.requests, [new.request_id], aborted=True)
    third = _new_request(_stage0_id("archive", 2))
    incoming = _first_input(third, mode)
    incoming["runtime_config"]["duplex_window_config"].update(
        context_max_units=0, basic_window_high_tokens=12, basic_window_low_tokens=11
    )
    policy.prepare_admission(third, 4096)
    assert third.num_prompt_tokens == 11 and incoming["open_input_start"] == 5
    assert third._duplex_archived_tool_lengths == [2]
    ops = policy.on_schedule(
        {third.request_id: third}, SimpleNamespace(finished_req_ids={new.request_id}, scheduled_new_reqs=[])
    )
    ids = rebuilt[5:]
    state.replay_inputs[1] = ([], 5, ids, torch.cat(_unit_of(ids).embeds), (), list(state.archived_tools))
    helper.apply_carry_ops(ops, lambda _: state, lambda _: None)
    restored = _state(pending_window_unit=_unit(60, 6))
    _, replay = helper._window_replacement_parts(restored, incoming["stage0_window"])
    assert replay == [1, 2, 3, 21, 22, *range(60, 66)]


@pytest.mark.parametrize("mode", ["basic", "context"])
def test_admission_bounds_batched_results_individually(mode):
    sched = _scheduler()
    policy = sched._window_policy
    old = _new_request(_stage0_id("batch", 0))
    cfg = _first_input(old, mode)["runtime_config"]
    cfg[APPEND_TEXT_TOKEN_IDS_KEY] = [21, 22, 23]
    cfg["duplex_tool_frame_lengths"] = [1, 2]
    policy.prepare_admission(old, 4096)
    _start(sched, old)
    old._duplex_archived_tool_lengths = [1] * 7
    old.num_computed_tokens = old.num_prompt_tokens
    policy.observe_progress(old)
    policy.before_finish(sched.requests, [old.request_id], aborted=True)
    new = _new_request(_stage0_id("batch", 1))
    first = _first_input(new, mode)
    first["runtime_config"]["duplex_window_config"].update(
        context_max_units=0, basic_window_high_tokens=19, basic_window_low_tokens=18
    )
    policy.prepare_admission(new, 4096)
    assert new._duplex_archived_tool_lengths == [1] * 7 + [2]
    assert new.num_prompt_tokens == 18 and first["open_input_start"] == 12
    ops = policy.on_schedule(
        {new.request_id: new}, SimpleNamespace(finished_req_ids={old.request_id}, scheduled_new_reqs=[])
    )
    helper = _worker()
    helper._replay_windows = {}
    helper._replay_sources = {}
    source = _state(context_prefix_embeds=_unit(1, 3).embeds, context_prefix_token_ids=[1, 2, 3])
    ids = [7, 8, 9, 21, 22, 23]
    source.replay_inputs[1] = ([], 3, ids, torch.cat(_unit_of(ids).embeds), (1, 2), [[i] for i in range(10, 17)])
    helper.apply_carry_ops(ops, lambda _: source, lambda _: None)
    state = _state(pending_window_unit=_unit(40, 6))
    _, rebuilt = helper._window_replacement_parts(state, first["stage0_window"])
    assert state.archived_tools == [[i] for i in range(11, 17)] + [[21], [22, 23]]
    assert rebuilt == [1, 2, 3, *range(11, 17), 21, 22, 23, *range(40, 46)]
