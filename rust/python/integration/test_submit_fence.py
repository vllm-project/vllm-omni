# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A downstream submit commits only for the registration and turn that started it.

The upstream duplex orchestrator opens a real session and appends audio. A
partial forward then submits to stage 1 through the real stage pool. The
stage client holds that submit while the session ensures the same resumable
request for the next turn, which changes only ``turn_id``. After the client
returns or raises, the old submit must not bind the stage, stamp progress,
schedule the close follow-up or fail the new turn.
"""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.engine import test_duplex_orchestrator as duplex
from vllm_omni.engine import orchestrator as orchestrator_module
from vllm_omni.engine.duplex.contracts import DuplexStageRequestContext
from vllm_omni.engine.duplex.plugin import PartialStageForward
from vllm_omni.engine.messages import ErrorMessage
from vllm_omni.errors import OmniClientError

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]


class HeldSubmit:
    """Hold the stage client's next ``add_request_async`` until released."""

    def __init__(self, client, *, error=None):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.error = error
        self._inner = client.add_request_async
        client.add_request_async = self

    async def __call__(self, *args, **kwargs):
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


async def _held_partial_forward(monkeypatch, backend, *, advance, error=None):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orch, clients, rpc, output_q = duplex._build(stages=2)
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
        held = HeldSubmit(clients[1], error=error)
        plan = PartialStageForward(output=duplex._StageView(request_id=rid, text="SENTENCE"), is_final_update=False)
        task = asyncio.create_task(
            orch._submit_partial_stage_forward(
                plan, source_stage_id=0, is_final_update=False, replica_id=0, req_state=state
            )
        )
        await asyncio.wait_for(held.entered.wait(), 3)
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
        held.release.set()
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
