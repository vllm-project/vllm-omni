# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A downstream submit commits only for the registration and turn that started it.

The upstream duplex orchestrator opens a real session and appends audio. A
partial forward then submits to stage 1 through the real stage pool. The
request build or the stage client holds that forward while the session
completes the model turn and ensures the same resumable request for the next
turn, which changes only ``turn_id``. A resumable forward that completes is
recorded on stage 1 under its original fence without rolling back the
session's accepted fence, so the next update or a downstream abort reaches
the stage client. It never schedules the close follow-up or fails the newer
turn, and a submit that raises does not fail the newer turn either.

A dead stage client is a replica health fact, not a request failure. Even
when the turn that sent to it was superseded, the client it reached is
evicted if it is still installed, the other requests bound to that replica
fail, and requests on a surviving replica are untouched. A replacement
client installed in the same slot during the await is never evicted.

The same holds for an ordinary rejection or a cancellation of a send whose
request was released and rebound to the replacement client meanwhile: the
replacement keeps its binding and processor entry and receives no abort.

A send that succeeds on a client displaced from its slot during the await
reached a client the pool no longer routes to. Whether it was the only
initial send or a streaming update, the current submission fails instead of
binding stage 1 or scheduling the follow-up, and the replacement client
receives no input and no abort.
"""

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from tests.engine import test_duplex_orchestrator as duplex
from tests.helpers.stage_pool import EntryProcessor
from vllm_omni.engine import orchestrator as orchestrator_module
from vllm_omni.engine.duplex.contracts import DuplexStageRequestContext
from vllm_omni.engine.duplex.plugin import PartialStageForward
from vllm_omni.engine.messages import ErrorMessage
from vllm_omni.engine.orchestrator import OrchestratorRequestState
from vllm_omni.errors import OmniClientError

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
]


class HeldSubmit:
    """Hold the stage client's next ``add_request_async`` until released."""

    def __init__(self, client, *, error=None, entered=None, release=None, close_only=False):
        self.close_only = close_only
        self.entered = asyncio.Event() if entered is None else entered
        self.release = asyncio.Event() if release is None else release
        self.error = error
        self.called = False
        self._inner = client.add_request_async
        client.add_request_async = self

    async def __call__(self, *args, **kwargs):
        if self.close_only and args[0].resumable:
            return await self._inner(*args, **kwargs)
        self.called = True
        self.entered.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return await self._inner(*args, **kwargs)


def _ownership(state, session, rid):
    resource = session.request_resources.get((1, rid))
    return (
        dict(state.stage_fences),
        dict(state.stage_submit_ts),
        None if resource is None else (resource.fence, resource.submitted),
    )


def _errors(output_q):
    messages = [output_q.get_nowait() for _ in range(output_q.qsize())]
    return [(m.request_id, m.stage_id) for m in messages if isinstance(m, ErrorMessage)]


def _recording(calls, name, submit):
    async def record(*args, **kwargs):
        calls.append(name)
        return await submit(*args, **kwargs)

    return record


def _partial_plan(rid, text):
    return PartialStageForward(output=duplex._StageView(request_id=rid, text=text), is_final_update=False)


def _refresh_request(orch, state, fence):
    orch.ensure_request(
        DuplexStageRequestContext(
            request_id=state.request_id,
            session_id=duplex.SESSION_ID,
            fence=fence,
            stage_id=0,
            final_stage_id=state.final_stage_id,
            config_generation=state.config_generation,
            sampling_params=tuple(state.sampling_params_list),
        )
    )


async def _held_partial_forward(
    monkeypatch,
    backend,
    *,
    advance,
    error=None,
    replicas=1,
    during_hold=None,
    cancel=False,
    presubmit=False,
    hold="send",
    submits=None,
    reset=False,
    supersede=None,
    ending=None,
):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, output_q = duplex._build(stages=2, replicas=replicas)
    assert (orch._native_duplex is not None) == (backend == "rust")
    orch.async_chunk = False
    try:
        await duplex._open(orch, rpc)
        await duplex._submit(orch, duplex._append_audio())
        rid = duplex._stage0_request_id()
        state = orch.request_states[rid]
        session = orch.session_manager.runner_for_request_id(rid).session
        token = orch.request_states.generation(rid) if backend == "rust" else state
        old_fence = state.fence
        before = _ownership(state, session, rid)
        _errors(output_q)
        entered, release = asyncio.Event(), asyncio.Event()

        async def build(req_id, next_stage_id, next_input, params, **kwargs):
            del next_stage_id, next_input, params
            ready = not presubmit or 1 in state.stage_submit_ts
            if hold == "build" and ready and (ending != "close" or not kwargs["resumable"]):
                entered.set()
                await release.wait()
            return SimpleNamespace(request_id=req_id, prompt_token_ids=[1, 2], resumable=kwargs.get("resumable", False))

        monkeypatch.setattr(
            orchestrator_module.StageEngineCoreClientBase,
            "process_engine_inputs",
            staticmethod(lambda *args, **kwargs: [{"prompt_token_ids": [1, 2]}]),
        )
        monkeypatch.setattr(orch, "_build_next_stage_request", build)
        monkeypatch.setattr(orch, "_build_payload_sender_info", lambda *args, **kwargs: None)
        followups = []

        def followup(plan, req_state):
            followups.append(req_state)
            if ending == "close" and plan.queue_close_after:
                return replace(_partial_plan(rid, ""), is_final_update=True, close_only=True)

        monkeypatch.setattr(orch.plugin, "partial_stage_followup", followup)
        assert orch.stage_pools[1].clients[0] is clients[1]
        if submits is not None:
            pool = orch.stage_pools[1]
            for name in ("submit_initial", "submit_update"):
                monkeypatch.setattr(pool, name, _recording(submits, name, getattr(pool, name)))
        plan = _partial_plan(rid, "SENTENCE")
        if presubmit:
            await orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
            assert 1 in state.stage_submit_ts and followups == [state]
            followups.clear()
            before = _ownership(state, session, rid)
            assert _errors(output_q) == []
        plan = replace(plan, is_final_update=ending == "final", queue_close_after=ending in ("queued", "close"))
        events = {"entered": entered, "release": release} if hold == "send" else {}
        holds = [
            HeldSubmit(client, error=error, close_only=ending == "close", **events)
            for client in orch.stage_pools[1].clients
        ]
        if hold == "build":
            for held_submit in holds:
                held_submit.release.set()
        task = asyncio.create_task(
            orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=plan.is_final_update, replica_id=0, req_state=state
            )
        )
        await asyncio.wait_for(entered.wait(), 3)
        if during_hold is not None:
            (held_replica,) = [index for index, held_submit in enumerate(holds) if held_submit.called]
            during_hold(orch, held_replica)
        new_fence = old_fence
        if advance:
            new_fence = replace(old_fence, turn_id=old_fence.turn_id + 1)
            session.complete_model_turn(old_fence.turn_id)
            assert session.accepted_fence == new_fence
        if advance and supersede != "session":
            _refresh_request(orch, state, session.accepted_fence)
            assert orch.request_states[rid] is state and state.fence == new_fence
        if supersede == "epoch":
            session.epoch += 1
            session.sync_fence()
        elif supersede == "stage":
            session.bind_stage_request(1, rid, fence=new_fence)
            state.stage_fences[1] = new_fence
        reset_task = None
        if reset:
            reset_task = asyncio.create_task(orch.abort_downstream_stages(rid, from_stage_id=1))
            if hold == "build":
                await asyncio.wait_for(reset_task, 3)
            else:
                await asyncio.sleep(0)
                assert not reset_task.done()
        if cancel:
            task.cancel()
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            assert task.cancelled()
        else:
            await asyncio.wait_for(task, 3)
        if reset_task is not None:
            await asyncio.wait_for(reset_task, 3)
        return orch, state, session, rid, token, before, followups, new_fence, _errors(output_q)
    except BaseException:
        await orch.session_manager.shutdown()
        raise


def _still_owns(orch, state, rid, token, backend):
    assert orch.request_states.get(rid) is state
    if backend == "rust":
        assert orch.request_states.is_current(rid, token)


@pytest.mark.parametrize("hold", ["build", "send"])
async def test_completed_submit_binds_its_own_turn(monkeypatch, backend, hold):
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=False, hold=hold
    )
    try:
        _still_owns(orch, state, rid, token, backend)
        assert before != _ownership(state, session, rid)
        assert state.stage_fences[1] == fence
        assert 1 in state.stage_submit_ts
        assert session.stage_request_submitted(1, rid)
        assert session.request_resources[(1, rid)].fence == fence
        assert followups == [state]
        assert errors == []
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("hold", ["build", "send"])
@pytest.mark.parametrize("then", ["update", "abort"])
async def test_resumable_submit_records_its_own_turn_across_a_turn_change(monkeypatch, backend, hold, then):
    submits: list[str] = []
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True, hold=hold, submits=submits
    )
    try:
        old_fence = replace(fence, turn_id=fence.turn_id - 1)
        client = orch.stage_pools[1].clients[0]
        _still_owns(orch, state, rid, token, backend)
        assert state.fence == fence
        assert session.accepted_fence == fence
        assert before != _ownership(state, session, rid)
        assert state.stage_fences[1] == old_fence
        assert 1 in state.stage_submit_ts
        assert session.stage_request_submitted(1, rid)
        assert session.request_resources[(1, rid)].fence == old_fence
        assert submits == ["submit_initial"]
        assert [call[0].request_id for call in client.add_request_calls] == [rid]
        assert followups == []
        assert errors == []

        if then == "update":
            await orch._submit_partial_stage_forward(
                _partial_plan(rid, "NEXT"), source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
            assert submits == ["submit_initial", "submit_update"]
            assert [call[0].request_id for call in client.add_request_calls] == [rid, rid]
            assert state.stage_fences[1] == fence
            assert session.request_resources[(1, rid)].fence == fence
            assert followups == [state]
            assert not client.abort_calls
        else:
            await orch.abort_downstream_stages(rid, from_stage_id=1)
            assert client.abort_calls == [[rid]]
            assert submits == ["submit_initial"]
            assert [call[0].request_id for call in client.add_request_calls] == [rid]
            assert followups == []

        _still_owns(orch, state, rid, token, backend)
        assert state.fence == fence
        assert session.accepted_fence == fence
        assert _errors(orch.output_async_queue) == []
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("hold", ["build", "send"])
async def test_downstream_reset_retires_held_forward(monkeypatch, backend, hold):
    orch, state, session, rid, token, _, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True, hold=hold, reset=True
    )
    try:
        _still_owns(orch, state, rid, token, backend)
        client = orch.stage_pools[1].clients[0]
        assert len(client.add_request_calls) == int(hold == "send")
        assert client.abort_calls == ([[rid]] if hold == "send" else [])
        assert 1 not in state.stage_submit_ts and 1 not in state.stage_fences
        assert session.accepted_fence == state.fence == fence
        assert not followups and not errors
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("hold", ["build", "send"])
@pytest.mark.parametrize("supersede", ["epoch", "stage"])
async def test_old_forward_cannot_claim_new_downstream_owner(monkeypatch, backend, hold, supersede):
    orch, state, session, rid, _, _, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True, hold=hold, supersede=supersede
    )
    try:
        assert len(orch.stage_pools[1].clients[0].add_request_calls) == int(hold == "send")
        assert 1 not in state.stage_submit_ts
        if supersede == "stage":
            assert session.request_resources[(1, rid)].fence == state.stage_fences[1] == fence
        else:
            assert (1, rid) not in session.request_resources
            assert 1 not in state.stage_fences
        assert not followups and not errors
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("hold", ["build", "send"])
@pytest.mark.parametrize("ending", ["queued", "final", "close"])
async def test_turn_end_restarts_downstream_before_next_sentence(monkeypatch, backend, hold, ending):
    submits: list[str] = []
    orch, state, session, rid, token, _, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True, hold=hold, ending=ending, submits=submits, presubmit=ending == "queued"
    )
    try:
        client = orch.stage_pools[1].clients[0]
        _still_owns(orch, state, rid, token, backend)
        assert state.stage_fences[1].turn_id == fence.turn_id - 1
        assert session.request_resources[(1, rid)].fence == state.stage_fences[1]
        assert submits == (["submit_initial", "submit_update"] if ending != "final" else ["submit_initial"])
        assert client.add_request_calls[-1][0].resumable == (ending == "queued")
        assert followups == ([state] if ending == "close" else [])
        assert not errors
        await orch._submit_partial_stage_forward(
            _partial_plan(rid, "NEXT"), source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
        )
        assert client.abort_calls == [[rid]]
        assert submits[-1] == "submit_initial"
        assert state.stage_fences[1] == session.accepted_fence == fence
        assert not _errors(orch.output_async_queue)
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("rejected", [False, True])
async def test_session_turn_advances_before_request_refresh(monkeypatch, backend, rejected):
    error = OmniClientError("rejected") if rejected else None
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True, supersede="session", error=error
    )
    try:
        _still_owns(orch, state, rid, token, backend)
        assert state.fence.turn_id < session.accepted_fence.turn_id == fence.turn_id
        assert not followups and not errors
        if rejected:
            assert _ownership(state, session, rid) == before
        else:
            assert state.stage_fences[1] == session.request_resources[(1, rid)].fence == state.fence
            assert 1 in state.stage_submit_ts
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("boundary", ["reset", "prewarm", "deferred"])
async def test_session_advance_stops_new_partial_work(monkeypatch, backend, boundary):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, _, rpc, _ = duplex._build(stages=2)
    try:
        await duplex._open(orch, rpc)
        await duplex._submit(orch, duplex._append_audio())
        rid = duplex._stage0_request_id()
        state = orch.request_states[rid]
        session = orch.session_manager.get(duplex.SESSION_ID)

        async def advance(*args, **kwargs):
            session.complete_model_turn(state.fence.turn_id)
            return True

        orch.async_chunk = True
        forward = AsyncMock()
        prewarm = AsyncMock(side_effect=advance if boundary == "prewarm" else None, return_value=True)
        monkeypatch.setattr(orch, "_forward_to_next_stage", forward)
        monkeypatch.setattr(orch, "_prewarm_async_chunk_stages", prewarm)
        plan = _partial_plan(rid, "OLD")
        if boundary == "deferred":
            plan = replace(plan, source_stage_id=0)
            monkeypatch.setattr(orch.plugin, "plan_partial_stage_output", lambda *args: plan)
            monkeypatch.setattr(orchestrator_module.Orchestrator, "_route_output", advance)
            await orch._route_output(1, 0, plan.output, state, None)
        else:
            state.finished_stage_ids.add(1)
            if boundary == "reset":
                monkeypatch.setattr(orch, "abort_downstream_stages", advance)
            await orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
        assert session.accepted_fence.turn_id > state.fence.turn_id
        assert prewarm.await_count == int(boundary == "prewarm")
        forward.assert_not_awaited()
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("mode", ["restart", "entry", "abort-failed"])
@pytest.mark.parametrize("receiver", [1, 2])
async def test_turn_change_inside_prewarm_aborts_accepted_receiver(monkeypatch, backend, mode, receiver):
    entry = mode != "restart"
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, _ = duplex._build(stages=3)
    try:
        await duplex._open(orch, rpc)
        rid = duplex._stage0_request_id()
        session = orch.session_manager.get(duplex.SESSION_ID)
        orch.async_chunk = entry
        if not entry:
            await duplex._submit(orch, duplex._append_audio())
        orch.async_chunk = True
        monkeypatch.setattr(orch, "_stage_receives_async_chunks", lambda stage: stage > 0)
        send = clients[receiver].add_request_async

        async def advance_after_send(*args, **kwargs):
            await send(*args, **kwargs)
            session.complete_model_turn(session.turn_id)

        monkeypatch.setattr(clients[receiver], "add_request_async", advance_after_send)
        if mode == "abort-failed":
            abort = AsyncMock(side_effect=RuntimeError("abort failed"))
            monkeypatch.setattr(clients[receiver], "abort_requests_async", abort)
        state = orch.request_states[rid]
        if entry:
            await duplex._submit(orch, duplex._append_audio())
        else:
            state.finished_stage_ids.add(1)
            await orch._submit_partial_stage_forward(
                _partial_plan(rid, "OLD"), source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
        assert len(clients[1].add_request_calls) == 1
        if mode == "abort-failed":
            abort.assert_awaited_once_with([rid])
            assert session.stage_request_submitted(receiver, rid)
            assert orch.stage_pools[receiver].get_bound_client(rid) is clients[receiver]
            abort.side_effect = None
            await orch.cleanup([rid], abort=True)
            assert abort.await_count == 2
            return
        assert clients[1].abort_calls == [[rid]]
        assert len(clients[2].add_request_calls) == int(receiver == 2)
        assert clients[2].abort_calls == ([[rid]] if receiver == 2 else [])
        monkeypatch.setattr(clients[receiver], "add_request_async", send)
        assert not session.stage_request_submitted(1, rid)
        assert not session.stage_request_submitted(2, rid)
        if entry:
            assert clients[0].abort_calls == [[rid]]
            assert rid not in orch.request_states
            entry_calls: list[str] = []
            pool = orch.stage_pools[0]
            for name in ("submit_initial", "submit_update"):
                monkeypatch.setattr(pool, name, _recording(entry_calls, name, getattr(pool, name)))
            await duplex._submit(orch, duplex._append_audio())
            state = orch.request_states[rid]
            assert entry_calls == ["submit_initial", "submit_update"]
            assert session.stage_request_submitted(0, rid)
        else:
            for stage in (1, 2):
                assert stage not in state.stage_submit_ts and stage not in state.stage_fences
            _refresh_request(orch, state, session.accepted_fence)
            assert await orch._prewarm_async_chunk_stages(rid, SimpleNamespace(prompt_token_ids=[0]), state)
        assert len(clients[1].add_request_calls) == 2
        assert len(clients[2].add_request_calls) == receiver
        assert state.stage_fences[1] == state.stage_fences[2] == session.accepted_fence
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("replacement", ["none", "new-resource", "new-fence"])
async def test_stale_stage0_update_retires_only_compensated_resources(monkeypatch, backend, replacement):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, _ = duplex._build(stages=2)
    try:
        orch.async_chunk = True
        monkeypatch.setattr(orch, "_stage_receives_async_chunks", lambda stage: stage == 1)
        await duplex._open(orch, rpc)
        rid = duplex._stage0_request_id()
        session = orch.session_manager.get(duplex.SESSION_ID)
        pool = orch.stage_pools[0]
        calls: list[str] = []
        for name in ("submit_initial", "submit_update"):
            monkeypatch.setattr(pool, name, _recording(calls, name, getattr(pool, name)))
        await duplex._submit(orch, duplex._append_audio())
        original = session.request_resources[(0, rid)]
        first = original.fence
        session.complete_model_turn(session.turn_id)
        send = clients[0].add_request_async
        cleanup = orch.cleanup

        async def advance(*args, **kwargs):
            await send(*args, **kwargs)
            session.complete_model_turn(session.turn_id)

        async def compensate(*args, **kwargs):
            await cleanup(*args, **kwargs)
            if replacement == "new-resource":
                session.request_resources[(0, rid)] = replace(original)
            elif replacement == "new-fence":
                session.bind_stage_request(0, rid, fence=session.accepted_fence)

        monkeypatch.setattr(clients[0], "add_request_async", advance)
        monkeypatch.setattr(orch, "cleanup", compensate)
        await duplex._submit(orch, duplex._append_audio())
        assert calls == ["submit_initial", "submit_update"]
        assert session.accepted_fence.turn_id == first.turn_id + 2
        assert clients[0].abort_calls == clients[1].abort_calls == [[rid]]
        assert not session.stage_request_submitted(1, rid)
        if replacement != "none":
            current = session.request_resources[(0, rid)]
            assert current.submitted
            if replacement == "new-resource":
                assert current is not original and current.fence == first
            else:
                assert current is original and current.fence == session.accepted_fence
            return
        assert not session.stage_request_submitted(0, rid)
        monkeypatch.setattr(clients[0], "add_request_async", send)
        await duplex._submit(orch, duplex._append_audio())
        assert calls[2] == "submit_initial" and calls.count("submit_initial") == 2
        assert len(clients[1].add_request_calls) == 2
        assert session.request_resources[(1, rid)].fence == session.accepted_fence
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("timing", ["entry", "deferred", "deferred-refreshed"])
async def test_stale_closing_plan_restarts_before_next_turn(monkeypatch, backend, timing):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, _ = duplex._build(stages=2)
    try:
        orch.async_chunk = True
        monkeypatch.setattr(orch, "_stage_receives_async_chunks", lambda stage: stage == 1)
        await duplex._open(orch, rpc)
        await duplex._submit(orch, duplex._append_audio())
        rid = duplex._stage0_request_id()
        state = orch.request_states[rid]
        session = orch.session_manager.get(duplex.SESSION_ID)
        assert state.stage_fences[1] == state.fence
        plan = replace(_partial_plan(rid, "LAST"), source_stage_id=0, queue_close_after=True)
        forward = AsyncMock()
        monkeypatch.setattr(orch, "_forward_to_next_stage", forward)

        async def advance(*args):
            session.complete_model_turn(state.fence.turn_id)
            if timing == "deferred-refreshed":
                _refresh_request(orch, state, session.accepted_fence)

        if timing != "entry":
            monkeypatch.setattr(orch.plugin, "plan_partial_stage_output", lambda *args: plan)
            monkeypatch.setattr(orchestrator_module.Orchestrator, "_route_output", advance)
            await orch._route_output(1, 0, plan.output, state, None)
        else:
            await advance()
            await orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
        forward.assert_not_awaited()
        _refresh_request(orch, state, session.accepted_fence)
        await orch._submit_partial_stage_forward(
            _partial_plan(rid, "NEW"), source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
        )
        assert clients[1].abort_calls == [[rid]]
        assert len(clients[1].add_request_calls) == 2
        assert state.stage_fences[1] == session.accepted_fence
        forward.assert_awaited_once()
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("control", [False, True], ids=["draining", "controller"])
async def test_session_turn_change_preserves_routable_output(monkeypatch, backend, control):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, _, rpc, _ = duplex._build(stages=2)
    try:
        await duplex._open(orch, rpc)
        await duplex._submit(orch, duplex._append_audio())
        rid = duplex._stage0_request_id()
        runner = orch.session_manager.runner_for_request_id(rid)
        state = orch.request_states[rid]
        state.is_control_plane = control
        stage = 0 if control else 1
        state.stage_fences[stage] = state.fence
        runner.session.complete_model_turn(state.fence.turn_id)
        assert runner.session.accepted_fence.turn_id > state.fence.turn_id
        received: list[tuple] = []

        def deliver(self, stage_id, output, *args, **kwargs):
            received.append((stage_id, output, kwargs.get("context")))
            return True

        method = "on_turn_controller_output" if control else "on_stage_output"
        monkeypatch.setattr(type(runner), method, deliver)
        output = duplex._StageView(rid, "TAIL")
        await orch._route_output(stage, 0, output, state, None)
        assert len(received) == 1
        assert received[0][:2] == (stage, output)
        if not control:
            assert received[0][2].identity.fence == state.fence
    finally:
        await orch.session_manager.shutdown()


async def test_stage0_send_reaches_append_compensation_after_session_advance(monkeypatch, backend):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, _ = duplex._build()
    try:
        await duplex._open(orch, rpc)
        session = orch.session_manager.get(duplex.SESSION_ID)
        send = clients[0].add_request_async

        async def advance_after_send(*args, **kwargs):
            await send(*args, **kwargs)
            session.complete_model_turn(session.turn_id)

        monkeypatch.setattr(clients[0], "add_request_async", advance_after_send)
        await duplex._submit(orch, duplex._append_audio())
        rid = duplex._stage0_request_id()
        assert len(clients[0].add_request_calls) == 1
        assert clients[0].abort_calls == [[rid]]
        assert rid not in orch.request_states
    finally:
        await orch.session_manager.shutdown()


async def test_failed_submit_fails_its_own_turn(monkeypatch, backend):
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=False, error=OmniClientError("rejected")
    )
    try:
        del session, token, before, fence
        assert (rid, 1) in errors
        assert orch.request_states.get(rid) is not state
        assert followups == []
    finally:
        await orch.session_manager.shutdown()


async def test_failed_submit_cannot_fail_a_later_turn(monkeypatch, backend):
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True, error=OmniClientError("rejected")
    )
    try:
        _still_owns(orch, state, rid, token, backend)
        assert state.fence == fence
        assert _ownership(state, session, rid) == before
        assert orch.session_manager.get(duplex.SESSION_ID) is session
        assert followups == []
        assert errors == []
    finally:
        await orch.session_manager.shutdown()


class DeadReplicaScene:
    """While a submit is held, bind one request to its replica and a survivor to the other."""

    def __init__(self, *, replace_client=False):
        self.replace_client = replace_client

    def __call__(self, orch, held_replica):
        self.pool = orch.stage_pools[1]
        self.dead = held_replica
        self.survivor = 1 - held_replica
        self.dead_client = self.pool.clients[held_replica]
        self.states = {}
        for request_id, replica in (("stranded", self.dead), ("survivor", self.survivor)):
            state = OrchestratorRequestState(request_id=request_id)
            state.stage_submit_ts[1] = time.time()
            orch.request_states[request_id] = state
            assert self.pool.bind_request_to_replica(request_id, replica) == replica
            self.states[request_id] = state
        self.replacement = None
        if self.replace_client:
            self.replacement = duplex.FakeStageClient(final_output=True)
            self.pool.clients[held_replica] = self.replacement

    def assert_survivor_untouched(self, orch, errors):
        assert orch.request_states.get("survivor") is self.states["survivor"]
        assert self.pool.get_bound_replica_id("survivor") == self.survivor
        assert self.pool.clients[self.survivor] is not None
        assert ("survivor", 1) not in errors


@pytest.mark.parametrize("advance", [True, False], ids=["superseded", "current"])
@pytest.mark.parametrize("replace_client", [False, True], ids=["original-client", "slot-reused"])
async def test_dead_submit_is_attributed_to_the_original_client(monkeypatch, backend, advance, replace_client):
    scene = DeadReplicaScene(replace_client=replace_client)
    orch, state, _, rid, token, _, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=advance, error=EngineDeadError("held replica died"), replicas=2, during_hold=scene
    )
    try:
        assert not scene.pool._pending_sends
        expected = []
        if advance:
            _still_owns(orch, state, rid, token, backend)
            assert state.fence == fence
        else:
            assert orch.request_states.get(rid) is not state
            expected.append((rid, 1))

        if replace_client:
            assert scene.pool.clients[scene.dead] is scene.replacement
            assert scene.replacement.shutdown_calls == 0
            assert orch.request_states.get("stranded") is scene.states["stranded"]
            assert scene.pool.get_bound_replica_id("stranded") == scene.dead
            assert not scene.replacement.abort_calls
            assert scene.pool.get_bound_replica_id(rid) is None
        else:
            assert scene.pool.clients[scene.dead] is None
            assert scene.dead_client.shutdown_calls == 1
            assert orch.request_states.get("stranded") is None
            expected.append(("stranded", 1))

        assert sorted(errors) == sorted(expected)
        scene.assert_survivor_untouched(orch, errors)
        assert followups == []
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("presubmit", [False, True], ids=["initial", "update"])
async def test_success_from_a_displaced_client_fails_the_current_submit(monkeypatch, backend, presubmit):
    scene = DeadReplicaScene(replace_client=True)
    orch, state, session, rid, _, before, followups, _, errors = await _held_partial_forward(
        monkeypatch, backend, advance=False, replicas=2, during_hold=scene, presubmit=presubmit
    )
    try:
        assert len(scene.dead_client.add_request_calls) == (2 if presubmit else 1)
        assert scene.replacement is not None
        assert not scene.replacement.add_request_calls
        assert errors == [(rid, 1)]
        assert orch.request_states.get(rid) is not state
        assert followups == []
        assert state.stage_submit_ts.get(1) in (None, before[1].get(1))
        assert state.stage_fences.get(1) in (None, before[0].get(1))
        if not presubmit:
            assert not session.stage_request_submitted(1, rid)
        assert scene.pool.get_bound_replica_id(rid) is None
        assert not scene.pool._pending_sends
        assert scene.pool.clients[scene.dead] is scene.replacement
        assert not scene.replacement.abort_calls
        assert scene.replacement.shutdown_calls == 0
        assert orch.request_states.get("stranded") is scene.states["stranded"]
        assert scene.pool.get_bound_replica_id("stranded") == scene.dead
        scene.assert_survivor_untouched(orch, errors)
    finally:
        await orch.session_manager.shutdown()


@pytest.mark.parametrize("outcome", ["dead", "rejected", "cancelled", "succeeded"])
async def test_late_send_preserves_a_rebound_request_in_the_reused_slot(monkeypatch, backend, outcome):
    monkeypatch.setattr(duplex, "FakeOutputProcessor", EntryProcessor)
    scene = DeadReplicaScene(replace_client=True)
    entry = SimpleNamespace(request_id=duplex._stage0_request_id())

    def rebind(orch, replica):
        scene(orch, replica)
        scene.pool.release_binding(entry.request_id)
        scene.pool.bind_request_to_replica(entry.request_id, replica)
        scene.pool.output_processor.add_request(request=entry)

    error = {"dead": EngineDeadError("old client died"), "rejected": OmniClientError("rejected")}.get(outcome)
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch,
        backend,
        advance=True,
        error=error,
        replicas=2,
        during_hold=rebind,
        cancel=outcome == "cancelled",
    )
    try:
        _still_owns(orch, state, rid, token, backend)
        assert state.fence == fence
        assert _ownership(state, session, rid) == before
        processor = scene.pool.output_processor
        assert scene.pool.get_bound_client(rid) is scene.replacement
        assert processor.request_states[rid] is entry
        assert rid not in processor.removed and rid not in processor.committed
        assert not [ids for ids in processor.abort_calls if rid in ids]
        assert not scene.replacement.abort_calls
        assert not scene.pool._pending_sends
        assert not errors and not followups
    finally:
        await orch.session_manager.shutdown()
