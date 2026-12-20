# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ownership of the requests stranded on a dead stage replica.

The upstream turn harness runs the real orchestrator loop over a two-replica
stage 0 and a final stage 1. Requests ``A`` and ``B`` are bound to stage-0
replica 0, ``X`` to replica 1. Replica 0 dies; the dead-replica cleanup holds
at ``A``'s stage-1 abort. Meanwhile the request queue aborts ``B`` and admits
it again on the survivor. Neither backend may let the remaining stranded
cleanup touch that replacement: it keeps its binding and finishes normally.
"""

import threading
from types import SimpleNamespace

import pytest
from vllm.v1.engine import FinishReason
from vllm.v1.engine.exceptions import EngineDeadError

from rust.python.integration._stage_outputs import terminal_batch
from rust.python.integration.test_blocked_retry import _add
from rust.python.integration.test_generation import GatedStageClient
from tests.engine import test_orchestrator as turn
from tests.engine.test_orchestrator_error_handling import _build_bare_orchestrator, _register_request
from vllm_omni.engine.messages import ErrorMessage

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]

HELD = "A"
SURVIVOR = "X"
REPLACED = "B"


class DyingStageClient(turn.FakeStageClient):
    """Stage client whose output poll raises ``EngineDeadError`` once ``dead`` is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dead = threading.Event()

    async def get_output_async(self):
        if self.dead.is_set():
            raise EngineDeadError("replica-0 dead")
        return await super().get_output_async()


class HeldAbortClient(GatedStageClient):
    """Stage client that holds only the abort RPCs naming ``HELD``."""

    async def abort_requests_async(self, request_ids):
        if HELD not in request_ids:
            return await turn.FakeStageClient.abort_requests_async(self, request_ids)
        return await super().abort_requests_async(request_ids)


class TerminalProcessor(turn.FakeOutputProcessor):
    """Final-stage processor that finishes every request with a terminal output."""

    def process_outputs(self, engine_core_outputs, *_args, **_kwargs):
        done = [output.request_id for output in engine_core_outputs if output.finish_reason is not None]
        return SimpleNamespace(request_outputs=turn._finished_outputs(*done), reqs_to_abort=[])


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
async def test_replacement_admitted_during_stranded_cleanup_keeps_ownership(monkeypatch, backend, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    dying = DyingStageClient(stage_type="llm", final_output=False)
    survivor = turn.FakeStageClient(stage_type="llm", final_output=False)
    final = HeldAbortClient(stage_type="llm", final_output=True)
    pools = turn._build_stage_pools(
        [[dying, survivor], [final]],
        output_processors=[turn.FakeOutputProcessor(), TerminalProcessor()],
    )
    fixture = turn._build_harness([], stage_pools=pools, async_chunk=True)
    orchestrator = fixture.orchestrator
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    stage0, stage1 = orchestrator.stage_pools
    try:
        for request_id in (HELD, SURVIVOR, REPLACED):
            await _add(fixture, request_id)
            await turn._wait_for(lambda rid=request_id: stage1.get_bound_replica_id(rid) == 0)
        assert [stage0.get_bound_replica_id(rid) for rid in (HELD, SURVIVOR, REPLACED)] == [0, 1, 0]
        old = orchestrator.request_states[REPLACED]

        dying.dead.set()
        errors = [await turn._get_error_message(fixture), await turn._get_error_message(fixture)]
        assert [(e.request_id, e.stage_id, e.fatal) for e in errors] == [(HELD, 0, True), (REPLACED, 0, True)]
        await turn._wait_for(final.entered.is_set)

        await turn._enqueue_abort_request(fixture, [REPLACED])
        await turn._wait_for(lambda: REPLACED not in orchestrator.request_states)
        await _add(fixture, REPLACED)
        await turn._wait_for(
            lambda: REPLACED in orchestrator.request_states and orchestrator.request_states[REPLACED] is not old
        )
        await turn._wait_for(lambda: stage1.get_bound_replica_id(REPLACED) == 0)
        replacement = orchestrator.request_states[REPLACED]

        final.release.set()
        await turn._wait_for(lambda: HELD not in orchestrator.request_states)
        assert orchestrator.request_states.get(REPLACED) is replacement
        assert stage0.get_bound_replica_id(REPLACED) == 1
        assert final.abort_calls.count([REPLACED]) == 1

        final.push_engine_core_outputs(terminal_batch(FinishReason.STOP, REPLACED))
        output = await turn._get_output_message(fixture)
        assert (output.request_id, output.stage_id, output.finished) == (REPLACED, 1, True)
        assert orchestrator.request_states[SURVIVOR] is not None
        assert stage0.get_bound_replica_id(SURVIVOR) == 1
    finally:
        final.release.set()
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()


@pytest.mark.asyncio
async def test_excluded_request_is_not_failed(monkeypatch, backend):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    pools = turn._build_stage_pools([[turn.FakeStageClient(stage_type="llm", final_output=True)]])
    orchestrator, queues = _build_bare_orchestrator(pools)
    try:
        for request_id in (HELD, REPLACED):
            _register_request(orchestrator, request_id)
            assert pools[0].select_replica_id(request_id) == 0

        await orchestrator._handle_dead_replica(0, 0, EngineDeadError("replica-0 dead"), excluded_request_id=HELD)

        message = queues[1].async_q.get_nowait()
        assert isinstance(message, ErrorMessage)
        assert message.request_id == REPLACED
        assert queues[1].async_q.empty()
        assert HELD in orchestrator.request_states
        assert REPLACED not in orchestrator.request_states
    finally:
        for queue in queues:
            queue.close()
