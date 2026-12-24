# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""End-to-end queue contracts with the Python scheduler unavailable."""

import asyncio
from dataclasses import replace
from unittest.mock import Mock

import pytest

from tests.engine import test_duplex_orchestrator as duplex
from tests.engine import test_orchestrator as turn
from tests.rust._extension import native
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexStageRequestContext
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.messages import AbortRequestMessage, AbortResultMessage, ShutdownRequestMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorBase, OrchestratorRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def native_only(monkeypatch):
    def disabled(*args, **kwargs):
        pytest.fail("entered the Python orchestrator")

    monkeypatch.setenv("OMNI_CONTROL_BACKEND", "rust")
    for method in (
        "run",
        "_request_handler",
        "_orchestration_output_handler",
        "_orchestration_loop",
        "_orchestration_loop_event_driven",
        "_output_events",
        "_plan_output_readers",
    ):
        monkeypatch.setattr(OrchestratorBase, method, disabled)
    for cls in (OrchestratorBase, Orchestrator, DuplexOrchestrator):
        monkeypatch.setattr(cls, "_dispatch_message", disabled)


@pytest.mark.parametrize("event_driven", ["0", "1"])
async def test_turn_native_only(native_only, monkeypatch, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    stage = turn.FakeStageClient(final_output=True)
    processor = turn.FakeOutputProcessor(request_outputs=turn._finished_outputs("native"))
    fixture = turn._build_harness([stage], output_processors=[processor])
    states = fixture.orchestrator.request_states
    try:
        assert isinstance(states, native.RequestRegistry)
        await turn._enqueue_add_request(
            fixture,
            request_id="native",
            prompt=turn.FakePromptRequest(request_id="native", prompt_token_ids=[1]),
            original_prompt={},
            sampling_params_list=[turn._sampling_params()],
            final_stage_id=0,
        )
        await turn._wait_for(lambda: bool(stage.add_request_calls))
        generation = states.generation("native")
        assert generation is not None
        stage.push_engine_core_outputs(turn._engine_core_outputs("raw", 1.0))
        output = await turn._get_output_message(fixture)
        assert (output.request_id, output.stage_id, output.finished) == ("native", 0, True)
        await turn._wait_for(lambda: not states.is_current("native", generation))
    finally:
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()


@pytest.mark.parametrize("event_driven", ["0", "1"])
async def test_duplex_and_turn_share_native_queue(native_only, monkeypatch, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    orch, clients, rpc, output = duplex._build(stages=2)
    states = orch.request_states
    assert isinstance(states, native.RequestRegistry)
    requests = orch.request_async_queue
    scope = asyncio.Event()
    neighbor = asyncio.create_task(scope.wait())
    task = asyncio.create_task(orch.run())
    try:
        await requests.put(duplex._open_message())
        opened = await asyncio.wait_for(rpc.get(), 3)
        assert opened.ok
        rid = duplex._stage0_request_id()
        await requests.put(
            duplex.DuplexSessionCommandMessage(session_id=duplex.SESSION_ID, command=duplex._append_audio())
        )
        await turn._wait_for(lambda: rid in states and bool(clients[0].add_request_calls))
        generation = states.generation(rid)
        assert states.owner(rid) == (duplex.SESSION_ID, 0, False)
        await requests.put(
            duplex.DuplexSessionCommandMessage(session_id=duplex.SESSION_ID, command=duplex.commands.CancelInput())
        )
        await turn._wait_for(lambda: rid not in states)
        assert not states.is_current(rid, generation)
        assert clients[0].abort_calls == [[rid]]
        await requests.put(AbortRequestMessage(request_ids=["absent"], rpc_id="ordinary"))
        abort = await asyncio.wait_for(rpc.get(), 3)
        assert isinstance(abort, AbortResultMessage)
        assert (abort.rpc_id, abort.success) == ("ordinary", True)
        await requests.put(
            duplex.CloseDuplexSessionMessage(control_id="close", session_id=duplex.SESSION_ID, reason="test")
        )
        closed = await asyncio.wait_for(rpc.get(), 3)
        assert closed.control_id == "close" and closed.ok
        events = [output.get_nowait() for _ in range(output.qsize())]
        assert events and all(isinstance(item, duplex.DuplexSessionEventMessage) for item in events)
        assert all(item.session_id == duplex.SESSION_ID for item in events)
    finally:
        await requests.put(ShutdownRequestMessage())
        try:
            await asyncio.wait_for(task, 5)
        finally:
            scope.set()
            await neighbor
    assert not states


async def test_duplex_guard_invalid_on_reuse_or_new_fence(native_only):
    orch, *_ = duplex._build()
    rid = duplex._stage0_request_id()
    context = DuplexStageRequestContext(
        request_id=rid,
        session_id=duplex.SESSION_ID,
        fence=DuplexFence(duplex.SESSION_ID),
        stage_id=0,
        final_stage_id=0,
        config_generation=0,
        sampling_params=(duplex._SamplingStub(),),
    )
    try:
        orch.ensure_request(context)
        state = orch.request_states[rid]
        guard = orch._capture_registration(state)
        assert orch._registration_current(state, guard)
        orch.ensure_request(replace(context, fence=DuplexFence(duplex.SESSION_ID, epoch=1)))
        assert orch.request_states.owner(rid) == (duplex.SESSION_ID, 1, False)
        assert not orch._registration_current(state, guard)
        guard = orch._capture_registration(state)
        orch.request_states[rid] = orch.request_states.pop(rid)
        assert not orch._registration_current(state, guard)
    finally:
        await orch.session_manager.shutdown()


async def test_shutdown_releases_unfinished_state(native_only, tmp_path):
    counter = turn.FakeRunningCounter()
    requests: asyncio.Queue[ShutdownRequestMessage] = asyncio.Queue()
    orch = Orchestrator(
        request_async_queue=requests,
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
        running_counter=counter,
    )
    broken_trace = Mock()
    broken_trace.end.side_effect = RuntimeError("trace exporter unavailable")
    orch.request_states["broken"] = OrchestratorRequestState(request_id="broken", trace=broken_trace)
    trace = Mock()
    directory = tmp_path / "abandoned"
    directory.mkdir()
    counter.increment()
    orch.request_states["abandoned"] = OrchestratorRequestState(
        request_id="abandoned",
        request_artifact_dirs={str(directory)},
        running_counter_registered=True,
        trace=trace,
    )
    await requests.put(ShutdownRequestMessage())
    await asyncio.wait_for(orch.run(), timeout=5)
    broken_trace.end.assert_called_once_with("error")
    trace.end.assert_called_once_with("error")
    assert counter.value == 0
    assert not directory.exists()
    assert not orch.request_states
