# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Turn-based abort cleanup when a request id is registered again mid-abort.

The upstream turn fixtures supply the orchestrator, stage pools and clients.
One stage client holds its abort RPC open until released. The native backend
holds admission of that same request id until the abort returns, since the
stage pools commit output-processor state by external id after the RPC, and
fences cleanup by registry generation; the Python backend keeps its legacy
id-keyed cleanup.
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from vllm.v1.engine import FinishReason

from rust.python.integration._stage_outputs import terminal_batch
from tests.engine import test_orchestrator as turn
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]

REQUEST_ID = "request"


class GatedStageClient(turn.FakeStageClient):
    """Stage client whose abort RPCs stay pending until ``release`` is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()

    async def abort_requests_async(self, request_ids):
        await super().abort_requests_async(request_ids)
        self.entered.set()
        while not self.release.is_set():
            await asyncio.sleep(0.005)


def _orchestrator(monkeypatch, backend, clients):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    pools = turn._build_stage_pools([[client] for client in clients])
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[turn.stage_metadata_for_client(i, pool.stage_client) for i, pool in enumerate(pools)],
    )
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    return orchestrator


def test_registration_ownership_across_await_boundaries(monkeypatch, backend):
    """Shared identity rules apply even when abort admission differs."""
    orch = _orchestrator(monkeypatch, backend, [turn.FakeStageClient(stage_type="llm", final_output=True)])
    state = OrchestratorRequestState(request_id=REQUEST_ID, final_stage_id=0)
    unregistered = orch._capture_registration(state)
    assert orch._registration_current(state, unregistered)

    orch.request_states[REQUEST_ID] = state
    assert not orch._registration_current(state, unregistered)
    first = orch._capture_registration(state)
    assert orch._registration_current(state, first)
    orch._aborting_outputs = {object(): {REQUEST_ID: state}}
    assert not orch._registration_current(state, first)
    orch._aborting_outputs.clear()

    del orch.request_states[REQUEST_ID]
    assert not orch._registration_current(state, first)
    replacement = OrchestratorRequestState(request_id=REQUEST_ID, final_stage_id=0)
    orch.request_states[REQUEST_ID] = replacement
    assert not orch._registration_current(state, first)
    assert not orch._registration_current(replacement, first)
    assert orch._registration_current(replacement, orch._capture_registration(replacement))


async def _add(fixture):
    await turn._enqueue_add_request(
        fixture,
        request_id=REQUEST_ID,
        prompt=turn.FakePromptRequest(request_id=REQUEST_ID, prompt_token_ids=[1, 2, 3]),
        original_prompt={"prompt": "hello"},
        sampling_params_list=[turn._sampling_params(), turn._sampling_params()],
        final_stage_id=1,
    )


class ExternalIdOutputProcessor(turn.FakeOutputProcessor):
    """Output processor keyed by external request id, like the real one.

    Aborted state is committed by external id after the abort RPC returns, so
    a registration admitted under the same id before that commit loses its
    mapping and its terminal output is never produced.
    """

    def __init__(self):
        super().__init__()
        self.mapped: set[str] = set()
        self.events: list[tuple[str, str]] = []

    def add_request(self, *args, **kwargs):
        super().add_request(*args, **kwargs)
        request_id = kwargs["request"].request_id
        self.mapped.add(request_id)
        self.events.append(("add", request_id))

    def commit_aborted_request_state(self, request_ids, internal: bool = False):
        del internal
        for request_id in request_ids:
            self.mapped.discard(request_id)
            self.events.append(("commit", request_id))

    def process_outputs(self, engine_core_outputs, *_args, **_kwargs):
        finished = [
            output.request_id
            for output in engine_core_outputs
            if output.finish_reason is not None and output.request_id in self.mapped
        ]
        return SimpleNamespace(request_outputs=turn._finished_outputs(*finished), reqs_to_abort=[])


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
async def test_same_id_admission_waits_for_stage_error_abort(monkeypatch, backend, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    stage0 = turn.FakeStageClient(stage_type="llm", final_output=False)
    stage1 = GatedStageClient(stage_type="llm", final_output=True)
    processor = ExternalIdOutputProcessor()
    fixture = turn._build_harness(
        [stage0, stage1],
        output_processors=[turn.FakeOutputProcessor(), processor],
        async_chunk=True,
    )
    orchestrator = fixture.orchestrator
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    counter = turn.FakeRunningCounter()
    orchestrator._running_counter = counter
    cleaned = threading.Event()
    real_cleanup = orchestrator._cleanup_request_ids

    async def cleanup(request_ids, **kwargs):
        try:
            return await real_cleanup(request_ids, **kwargs)
        finally:
            cleaned.set()

    monkeypatch.setattr(orchestrator, "_cleanup_request_ids", cleanup)
    try:
        await _add(fixture)
        await turn._wait_for(lambda: len(stage1.add_request_calls) == 1)
        old = orchestrator.request_states[REQUEST_ID]
        stage0.push_engine_core_outputs(terminal_batch(FinishReason.ERROR, REQUEST_ID))
        error = await turn._get_error_message(fixture)
        assert (error.request_id, error.stage_id) == (REQUEST_ID, 0)
        await turn._wait_for(stage1.entered.is_set)

        await _add(fixture)
        if backend == "python":
            await turn._wait_for(lambda: len(stage0.add_request_calls) == 2 and len(stage1.add_request_calls) == 2)
            assert orchestrator.request_states[REQUEST_ID] is not old
            stage1.release.set()
            await turn._wait_for(cleaned.is_set)
            assert processor.events == [("add", REQUEST_ID), ("add", REQUEST_ID), ("commit", REQUEST_ID)]
            assert REQUEST_ID not in processor.mapped
            assert REQUEST_ID not in orchestrator.request_states
            return

        await asyncio.sleep(0.05)
        assert (len(stage0.add_request_calls), len(stage1.add_request_calls)) == (1, 1)
        assert orchestrator.request_states.get(REQUEST_ID) is old
        assert REQUEST_ID in orchestrator._native_abort_latches
        stage1.release.set()
        await turn._wait_for(cleaned.is_set)
        await turn._wait_for(lambda: len(stage0.add_request_calls) == 2 and len(stage1.add_request_calls) == 2)
        replacement = orchestrator.request_states[REQUEST_ID]
        assert replacement is not old
        assert orchestrator._native_abort_latches == {}
        assert processor.events == [("add", REQUEST_ID), ("commit", REQUEST_ID), ("add", REQUEST_ID)]
        assert REQUEST_ID in processor.mapped
        assert stage0.abort_calls == stage1.abort_calls == [[REQUEST_ID]]
        assert (counter.value, old.running_counter_registered, replacement.running_counter_registered) == (
            1,
            False,
            True,
        )

        stage1.push_engine_core_outputs(terminal_batch(FinishReason.STOP, REQUEST_ID))
        output = await turn._get_output_message(fixture)
        assert (output.request_id, output.stage_id, output.finished) == (REQUEST_ID, 1, True)
        await turn._wait_for(lambda: REQUEST_ID not in orchestrator.request_states)
        assert counter.value == 0
    finally:
        stage1.release.set()
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()


@pytest.mark.asyncio
async def test_unrelated_admission_is_not_held_by_abort(monkeypatch, backend):
    gated = GatedStageClient(stage_type="llm", final_output=True)
    orchestrator = _orchestrator(monkeypatch, backend, [gated])
    orchestrator.stage_pools[0].bind_request_to_replica(REQUEST_ID, 0)
    task = asyncio.create_task(orchestrator._cleanup_request_ids([REQUEST_ID], abort=True))
    await turn._wait_for(gated.entered.is_set)
    if backend == "rust":
        waiter = asyncio.create_task(orchestrator._await_native_abort(REQUEST_ID))
        await asyncio.wait_for(orchestrator._await_native_abort("other"), 1.0)
        cancelled = asyncio.create_task(orchestrator._await_native_abort(REQUEST_ID))
        await asyncio.sleep(0.02)
        cancelled.cancel()
        assert not waiter.done()
        assert list(orchestrator._native_abort_latches) == [REQUEST_ID]
    else:
        assert orchestrator._native_abort_latches is None
    gated.release.set()
    await task
    if backend == "rust":
        await asyncio.wait_for(waiter, 1.0)
        assert orchestrator._native_abort_latches == {}


@pytest.mark.asyncio
async def test_abort_outputs_of_replaced_request_are_dropped(monkeypatch, backend):
    final = turn.FakeStageClient(stage_type="llm", final_output=True)
    gated = GatedStageClient(stage_type="llm", final_output=False)
    orchestrator = _orchestrator(monkeypatch, backend, [final, gated])
    orchestrator.request_states[REQUEST_ID] = OrchestratorRequestState(
        request_id=REQUEST_ID, final_stage_id=0, final_output_stage_ids={0}
    )
    for pool in orchestrator.stage_pools:
        pool.bind_request_to_replica(REQUEST_ID, 0)

    task = asyncio.create_task(orchestrator._abort_request_ids([REQUEST_ID]))
    await turn._wait_for(gated.entered.is_set)
    replacement = OrchestratorRequestState(request_id=REQUEST_ID, final_stage_id=0, final_output_stage_ids={0})
    orchestrator.request_states[REQUEST_ID] = replacement
    gated.release.set()
    outputs = await task

    assert orchestrator.request_states[REQUEST_ID] is replacement
    assert final.abort_calls == gated.abort_calls == [[REQUEST_ID]]
    if backend == "python":
        assert [(output.request_id, output.stage_id, output.finished) for output in outputs] == [(REQUEST_ID, 0, True)]
    else:
        assert outputs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("registered_midway", [False, True])
async def test_unregistered_request_cleanup(monkeypatch, backend, registered_midway):
    gated = GatedStageClient(stage_type="llm", final_output=False)
    final = turn.FakeStageClient(stage_type="llm", final_output=True)
    orchestrator = _orchestrator(monkeypatch, backend, [gated, final])
    for pool in orchestrator.stage_pools:
        pool.bind_request_to_replica(REQUEST_ID, 0)
    if not registered_midway:
        gated.release.set()

    task = asyncio.create_task(orchestrator._cleanup_request_ids([REQUEST_ID], abort=True))
    await turn._wait_for(gated.entered.is_set)
    replacement = OrchestratorRequestState(request_id=REQUEST_ID, final_stage_id=1, final_output_stage_ids={1})
    if registered_midway:
        orchestrator.request_states[REQUEST_ID] = replacement
        orchestrator.stage_pools[0].bind_request_to_replica(REQUEST_ID, 0)
        gated.release.set()
    outputs = await task

    assert len(outputs) == int(registered_midway and backend == "python")
    assert gated.abort_calls == [[REQUEST_ID]]
    bindings = [pool.get_bound_replica_id(REQUEST_ID) for pool in orchestrator.stage_pools]
    if registered_midway and backend == "rust":
        assert orchestrator.request_states.get(REQUEST_ID) is replacement
        assert final.abort_calls == []
        assert bindings == [0, 0]
    else:
        assert REQUEST_ID not in orchestrator.request_states
        assert final.abort_calls == [[REQUEST_ID]]
        assert bindings == [None, None]
