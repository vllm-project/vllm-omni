# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A downstream submit commits only for the registration and turn that started it.

The upstream duplex orchestrator opens a real session and appends audio. A
partial forward then submits to stage 1 through the real stage pool. The
stage client holds that submit while the session ensures the same resumable
request for the next turn, which changes only ``turn_id``. After the client
returns or raises, the old submit must not bind the stage, stamp progress,
schedule the close follow-up or fail the new turn.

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

import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from tests.engine import test_duplex_orchestrator as duplex
from tests.engine.test_orchestrator import FakeOutputProcessor
from vllm_omni.engine import orchestrator as orchestrator_module
from vllm_omni.engine.duplex.contracts import DuplexStageRequestContext
from vllm_omni.engine.duplex.plugin import PartialStageForward
from vllm_omni.engine.messages import ErrorMessage
from vllm_omni.engine.orchestrator import OrchestratorRequestState
from vllm_omni.errors import OmniClientError

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]


class HeldSubmit:
    """Hold the stage client's next ``add_request_async`` until released."""

    def __init__(self, client, *, error=None, entered=None, release=None):
        self.entered = asyncio.Event() if entered is None else entered
        self.release = asyncio.Event() if release is None else release
        self.error = error
        self.called = False
        self._inner = client.add_request_async
        client.add_request_async = self

    async def __call__(self, *args, **kwargs):
        self.called = True
        self.entered.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return await self._inner(*args, **kwargs)


class EntryProcessor(FakeOutputProcessor):
    """Fake processor that keeps the latest registered entry per request and records rollbacks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.removed: list[str] = []
        self.committed: list[str] = []

    def add_request(self, *args, **kwargs) -> None:
        super().add_request(*args, **kwargs)
        request = kwargs["request"] if "request" in kwargs else args[0]
        self.request_states[request.request_id] = request

    def remove_request(self, request_id: str) -> None:
        self.removed.append(request_id)
        self.request_states.pop(request_id, None)

    def commit_aborted_request_state(self, request_ids, *, internal: bool) -> None:
        del internal
        for request_id in request_ids:
            self.committed.append(request_id)
            self.request_states.pop(request_id, None)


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


async def _held_partial_forward(
    monkeypatch, backend, *, advance, error=None, replicas=1, during_hold=None, cancel=False, presubmit=False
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

        async def build(req_id, next_stage_id, next_input, params, **kwargs):
            del next_stage_id, next_input, params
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
            del plan
            followups.append(req_state)

        monkeypatch.setattr(orch.plugin, "partial_stage_followup", followup)
        assert orch.stage_pools[1].clients[0] is clients[1]
        plan = PartialStageForward(output=duplex._StageView(request_id=rid, text="SENTENCE"), is_final_update=False)
        if presubmit:
            await orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
            assert 1 in state.stage_submit_ts and followups == [state]
            followups.clear()
            before = _ownership(state, session, rid)
            assert _errors(output_q) == []
        entered, release = asyncio.Event(), asyncio.Event()
        holds = [
            HeldSubmit(client, error=error, entered=entered, release=release) for client in orch.stage_pools[1].clients
        ]
        held = holds[0]
        task = asyncio.create_task(
            orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
        )
        await asyncio.wait_for(held.entered.wait(), 3)
        if during_hold is not None:
            (held_replica,) = [index for index, hold in enumerate(holds) if hold.called]
            during_hold(orch, held_replica)
        new_fence = old_fence
        if advance:
            new_fence = replace(old_fence, turn_id=old_fence.turn_id + 1)
            orch.ensure_request(
                DuplexStageRequestContext(
                    request_id=rid,
                    session_id=duplex.SESSION_ID,
                    fence=new_fence,
                    stage_id=0,
                    final_stage_id=state.final_stage_id,
                    config_generation=state.config_generation,
                    sampling_params=tuple(state.sampling_params_list),
                )
            )
            assert orch.request_states[rid] is state and state.fence == new_fence
        if cancel:
            task.cancel()
        held.release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 3)
            assert task.cancelled()
        else:
            await asyncio.wait_for(task, 3)
        return orch, state, session, rid, token, before, followups, new_fence, _errors(output_q)
    except BaseException:
        await orch.session_manager.shutdown()
        raise


def _still_owns(orch, state, rid, token, backend):
    assert orch.request_states.get(rid) is state
    if backend == "rust":
        assert orch.request_states.is_current(rid, token)


async def test_completed_submit_binds_its_own_turn(monkeypatch, backend):
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=False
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


async def test_completed_submit_cannot_bind_a_later_turn(monkeypatch, backend):
    orch, state, session, rid, token, before, followups, fence, errors = await _held_partial_forward(
        monkeypatch, backend, advance=True
    )
    try:
        _still_owns(orch, state, rid, token, backend)
        assert state.fence == fence
        assert _ownership(state, session, rid) == before
        assert followups == []
        assert errors == []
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
    orch, state, _, rid, token, _, followups, fence, errors = await _held_partial_forward(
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
