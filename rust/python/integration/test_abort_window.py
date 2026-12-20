# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Raw final-stage terminals that arrive while a turn abort is held at the stage pool.

The upstream turn harness runs the real orchestrator loop over two LLM stage
pools. The final stage's abort RPC stays open until released, and its output
processor holds partial tokens for the abort to collect. A raw ``STOP`` or
``ERROR`` from the final stage, for the request or for one of its parallel
samples, arrives inside that window. Neither backend may complete or fail the
request from it: the registration stays until the abort returns, and the
acknowledgement then carries exactly the final stage's partial tokens.

A multimodal cache miss reported inside a stage-0 abort window still
invalidates the owning sender cache, but never reaches the live request, or a
request that reuses its id, as an ordinary error.
"""

import asyncio
import threading
from types import SimpleNamespace

import janus
import pytest
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason

from rust.python.integration._stage_outputs import terminal_batch
from rust.python.integration.test_generation import REQUEST_ID, GatedStageClient, _add, _orchestrator
from tests.engine import test_orchestrator as turn
from tests.engine.test_orchestrator_error_handling import _register_request
from vllm_omni.engine.async_engine_utils import OutputQueueSink
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.messages import AbortRequestMessage, AbortResultMessage, ErrorMessage, OutputMessage

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]

CHILD_ID = f"0_{REQUEST_ID}"
PARTIAL = [7, 8]


class AbortWindowProcessor(turn.FakeOutputProcessor):
    """Final-stage processor that completes on any terminal and holds ``PARTIAL`` for the abort.

    ``CHILD_ID`` is registered as a parallel sample of ``REQUEST_ID``.
    """

    def __init__(self):
        super().__init__(request_outputs=[turn._build_request_output(REQUEST_ID, token_ids=PARTIAL, finished=False)])
        self.processed = threading.Event()
        self.seen = []
        self.request_states[CHILD_ID] = SimpleNamespace(parent_req=SimpleNamespace(external_req_id=REQUEST_ID))

    def process_outputs(self, engine_core_outputs, *_args, **_kwargs):
        self.seen.extend(output.request_id for output in engine_core_outputs)
        self.processed.set()
        done = [REQUEST_ID for output in engine_core_outputs if output.finish_reason is not None]
        return SimpleNamespace(request_outputs=turn._finished_outputs(*done[:1]), reqs_to_abort=[])


def _client_messages(fixture):
    messages = []
    while not fixture.output_sync_q.empty():
        message = fixture.output_sync_q.get_nowait()
        if isinstance(message, (OutputMessage, ErrorMessage)):
            messages.append(message)
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
@pytest.mark.parametrize("sample_id", [REQUEST_ID, CHILD_ID], ids=["request", "parallel-child"])
@pytest.mark.parametrize("reason", [FinishReason.STOP, FinishReason.ERROR], ids=["stop", "error"])
async def test_raw_final_terminal_inside_held_abort(monkeypatch, backend, event_driven, sample_id, reason):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    stage0 = turn.FakeStageClient(stage_type="llm", final_output=False)
    stage1 = GatedStageClient(stage_type="llm", final_output=True)
    processor = AbortWindowProcessor()
    fixture = turn._build_harness(
        [stage0, stage1],
        output_processors=[turn.FakeOutputProcessor(), processor],
        async_chunk=True,
    )
    orchestrator = fixture.orchestrator
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    try:
        await _add(fixture)
        await turn._wait_for(lambda: len(stage1.add_request_calls) == 1)
        state = orchestrator.request_states[REQUEST_ID]
        fixture.request_sync_q.put_nowait(AbortRequestMessage(request_ids=[REQUEST_ID], rpc_id="abort"))
        await turn._wait_for(stage1.entered.is_set)

        stage1.push_engine_core_outputs(terminal_batch(reason, sample_id))
        await turn._wait_for(processor.processed.is_set)
        assert processor.seen == []
        assert _client_messages(fixture) == []
        assert fixture.queues[2].sync_q.empty()
        assert orchestrator.request_states.get(REQUEST_ID) is state
        assert backend == "python" or REQUEST_ID in orchestrator._native_abort_latches

        stage1.release.set()
        result = await turn._get_rpc_message(fixture)
        assert isinstance(result, AbortResultMessage)
        assert (result.rpc_id, result.success, result.error) == ("abort", True, None)
        assert [(m.request_id, m.stage_id, m.finished) for m in result.abort_outputs or []] == [(REQUEST_ID, 1, True)]
        completion = result.abort_outputs[0].engine_outputs.outputs[0]
        assert (list(completion.token_ids), completion.finish_reason) == (PARTIAL, "abort")
        await turn._wait_for(lambda: REQUEST_ID not in orchestrator.request_states)
        assert not orchestrator._native_abort_latches
        assert stage0.abort_calls == stage1.abort_calls == [[REQUEST_ID]]
        assert not orchestrator._aborting_outputs
        assert _client_messages(fixture) == []
    finally:
        stage1.release.set()
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()


class RecordingSenderCache:
    """Sender cache stub that records invalidated hashes."""

    def __init__(self):
        self.invalidated = []

    def invalidate(self, mm_hash):
        self.invalidated.append(mm_hash)


def _frontend_engine(cache):
    engine = object.__new__(AsyncOmniEngine)
    engine.input_processor = SimpleNamespace(renderer=SimpleNamespace(mm_processor_cache=cache))
    engine.output_queue = janus.Queue()
    engine._output_sink = OutputQueueSink(engine.output_queue.sync_q)
    engine.orchestrator_thread = SimpleNamespace(is_alive=lambda: True)
    return engine


def _collect_frontend(orchestrator, engine, getter):
    while not orchestrator.output_async_queue.empty():
        engine._output_sink.put_nowait(orchestrator.output_async_queue.get_nowait())
    if getter == "async":
        return engine._drain_output_messages(64)
    messages = []
    while not engine.output_queue.sync_q.empty():
        if (message := engine.try_get_output()) is not None:
            messages.append(message)
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("getter", ["sync", "async"])
@pytest.mark.parametrize("owner", ["live", "reused"])
@pytest.mark.parametrize("stage_id", [0, 1])
async def test_cache_miss_inside_held_stage0_abort(monkeypatch, backend, getter, owner, stage_id):
    stage0 = GatedStageClient(stage_type="llm", final_output=False)
    stage1 = turn.FakeStageClient(stage_type="llm", final_output=True)
    orchestrator = _orchestrator(monkeypatch, backend, [stage0, stage1])
    frontend, stage_local = RecordingSenderCache(), RecordingSenderCache()
    orchestrator._stage_input_processors[1] = SimpleNamespace(renderer=SimpleNamespace(mm_processor_cache=stage_local))
    engine = _frontend_engine(frontend)
    _register_request(orchestrator, REQUEST_ID)
    state = orchestrator.request_states[REQUEST_ID]
    for pool in orchestrator.stage_pools:
        pool.bind_request_to_replica(REQUEST_ID, 0)
    raw = EngineCoreOutputs(
        outputs=[
            EngineCoreOutput(
                request_id=REQUEST_ID,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                mm_cache_miss_hashes=["missing"],
            )
        ],
        timestamp=1.0,
    )
    abort = asyncio.create_task(
        orchestrator._handle_abort(AbortRequestMessage(request_ids=[REQUEST_ID], rpc_id="abort"))
    )
    try:
        await turn._wait_for(stage0.entered.is_set)
        await orchestrator._process_llm_stage_outputs(stage_id, 0, raw, set())
        assert orchestrator.request_states.get(REQUEST_ID) is state
        assert stage_local.invalidated == ([] if stage_id == 0 else ["missing"])

        if owner == "reused":
            stage0.release.set()
            await abort
            result = orchestrator.rpc_async_queue.get_nowait()
            assert isinstance(result, AbortResultMessage)
            assert (result.rpc_id, result.success, result.error) == ("abort", True, None)
            assert REQUEST_ID not in orchestrator.request_states
            _register_request(orchestrator, REQUEST_ID)
            state = orchestrator.request_states[REQUEST_ID]

        assert orchestrator.output_async_queue.qsize() == int(stage_id == 0)
        assert _collect_frontend(orchestrator, engine, getter) == []
        assert frontend.invalidated == (["missing"] if stage_id == 0 else [])
        assert stage_local.invalidated == ([] if stage_id == 0 else ["missing"])
        assert orchestrator.request_states.get(REQUEST_ID) is state
        assert stage0.abort_calls == [[REQUEST_ID]]
    finally:
        stage0.release.set()
        await abort
        engine.output_queue.close()
