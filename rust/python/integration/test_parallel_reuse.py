# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Queued sample output of an aborted ``n=2`` request must not reach its replacement.

A native turn orchestrator serves parallel-sample request ``req`` with the real
multimodal output processor, so the engine sees the child ids ``0_req`` and
``1_req``. A poll result is read for ``0_req`` while the first registration is
live. Before it is dispatched, ``req`` is aborted and registered again with
``n=2``, which reuses the same child ids. Dispatching the earlier read, an
engine error or ordinary tokens, must neither abort the replacement nor feed the
old sample to the output processor; a fresh read for the replacement completes.

The fan-out must also stop once its parent is retired. The real orchestrator
loop submits ``req`` with ``n=2`` and the client holds the return of the
``0_req`` send. An engine error for ``0_req`` fails the parent and cleanup
retires it. Once the held send returns, ``1_req`` must not be sent and the parent
must not fail again; a later request through the serial request queue marks the
point where the held handler has finished.
"""

import asyncio

import pytest
from vllm.v1.engine import FinishReason

from rust.python.integration._stage_outputs import terminal_batch
from rust.python.integration.test_entry_ownership import EntryGatedStageClient, _client_messages
from tests.engine import test_orchestrator as turn
from tests.helpers.stage_metadata import stage_metadata_for_client
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.messages import AbortRequestMessage, ErrorMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PARENT_ID = "req"
SAMPLE_IDS = ("0_req", "1_req")
OTHER_ID = "other"


class RecordingOutputProcessor(MultimodalOutputProcessor):
    """Real multimodal processor that records every raw output it is given."""

    def __init__(self):
        super().__init__(tokenizer=None, log_stats=False)
        self.seen: list[tuple[str, list[int], FinishReason | None]] = []

    def process_outputs(self, engine_core_outputs, *args, **kwargs):
        self.seen.extend(
            (output.request_id, list(output.new_token_ids), output.finish_reason) for output in engine_core_outputs
        )
        return super().process_outputs(engine_core_outputs, *args, **kwargs)


def _stale_sample(kind: str) -> OmniEngineCoreOutput:
    if kind == "error":
        return OmniEngineCoreOutput(
            request_id=SAMPLE_IDS[0],
            new_token_ids=[],
            finish_reason=FinishReason.ERROR,
            stop_reason="old sample failed",
            stage_payload=b"stale",
        )
    return OmniEngineCoreOutput(request_id=SAMPLE_IDS[0], new_token_ids=[9], stage_payload=b"stale")


async def _register(orchestrator: Orchestrator, pool: StagePool) -> OrchestratorRequestState:
    request = _engine_request(PARENT_ID, 2)
    state = OrchestratorRequestState(
        request_id=PARENT_ID, sampling_params_list=[request.sampling_params], final_stage_id=0
    )
    orchestrator.request_states[PARENT_ID] = state
    await pool.submit_initial(PARENT_ID, state, request)
    return state


def _drain(output_queue: asyncio.Queue) -> list:
    messages = []
    while not output_queue.empty():
        messages.append(output_queue.get_nowait())
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", ["error", "tokens"])
async def test_queued_sample_output_skips_replacement_parallel_request(monkeypatch, stale):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", "rust")
    client = turn.FakeStageClient(final_output=True)
    processor = RecordingOutputProcessor()
    pool = StagePool(0, client, output_processor=processor)
    output_queue: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
    )
    registry = orchestrator._native_registry
    assert registry is not None

    old = await _register(orchestrator, pool)
    assert set(SAMPLE_IDS) <= set(processor.request_states)
    read_at = registry.sequence()

    await orchestrator._handle_abort(AbortRequestMessage(request_ids=[PARENT_ID]))
    assert PARENT_ID not in orchestrator.request_states
    assert not set(SAMPLE_IDS) & set(processor.request_states)
    assert not [m for m in _drain(output_queue) if isinstance(m, ErrorMessage)]

    replacement = await _register(orchestrator, pool)
    assert replacement is not old
    assert registry.sequence() != read_at
    assert set(SAMPLE_IDS) <= set(processor.request_states)
    aborts = [list(call) for call in client.abort_calls]

    orchestrator._output_sequence = read_at
    stale_batch = OmniEngineCoreOutputs(outputs=[_stale_sample(stale)], timestamp=1.0)
    processed = await orchestrator._process_llm_stage_outputs(0, 0, stale_batch, set())

    assert processed == []
    assert processor.seen == []
    assert output_queue.empty()
    assert [list(call) for call in client.abort_calls] == aborts
    assert orchestrator.request_states.get(PARENT_ID) is replacement
    assert set(SAMPLE_IDS) <= set(processor.request_states)
    assert b"stale" not in pool._stage_payloads.values()

    orchestrator._output_sequence = registry.sequence()
    fresh_batch = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(request_id=SAMPLE_IDS[0], new_token_ids=[5], finish_reason=FinishReason.STOP),
            OmniEngineCoreOutput(request_id=SAMPLE_IDS[1], new_token_ids=[6], finish_reason=FinishReason.STOP),
        ],
        timestamp=2.0,
    )
    processed = await orchestrator._process_llm_stage_outputs(0, 0, fresh_batch, set())

    assert processor.seen == [(SAMPLE_IDS[0], [5], FinishReason.STOP), (SAMPLE_IDS[1], [6], FinishReason.STOP)]
    fresh = [output for output in processed if getattr(output, "request_id", None) == PARENT_ID]
    assert any(output.finished for output in fresh)
    assert {completion.index: list(completion.token_ids) for output in fresh for completion in output.outputs} == {
        0: [5],
        1: [6],
    }
    assert output_queue.empty()
    assert [list(call) for call in client.abort_calls] == aborts
    assert orchestrator.request_states.get(PARENT_ID) is replacement


def _engine_request(request_id: str, n: int):
    request = turn._parallel_sample_request(n)
    request.request_id = request_id
    request.external_req_id = request_id
    request.sampling_params.detokenize = False
    return request


async def _add(fixture, request_id: str, n: int) -> None:
    request = _engine_request(request_id, n)
    await turn._enqueue_add_request(
        fixture,
        request_id=request_id,
        prompt=request,
        original_prompt={"prompt": "hello"},
        sampling_params_list=[request.sampling_params],
        final_stage_id=0,
    )


def _sent(client) -> list[str]:
    return [call[0].request_id for call in client.add_request_calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
@pytest.mark.parametrize("backend", ["python", "rust"])
async def test_retired_parent_stops_parallel_sample_fan_out(monkeypatch, backend, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    stage0 = EntryGatedStageClient(hold_call=1, stage_type="llm", final_output=True)
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    fixture = turn._build_harness([stage0], output_processors=[processor])
    orchestrator = fixture.orchestrator
    pool = orchestrator.stage_pools[0]
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    try:
        await _add(fixture, PARENT_ID, 2)
        await turn._wait_for(stage0.accepted.is_set)
        assert _sent(stage0) == [SAMPLE_IDS[0]]
        assert set(SAMPLE_IDS) <= set(processor.request_states)

        stage0.push_engine_core_outputs(terminal_batch(FinishReason.ERROR, SAMPLE_IDS[0]))
        error = await turn._get_error_message(fixture)
        assert (error.request_id, error.stage_id) == (PARENT_ID, 0)
        await turn._wait_for(
            lambda: PARENT_ID not in orchestrator.request_states
            and not orchestrator._aborting_outputs
            and not orchestrator._native_abort_latches
        )
        assert stage0.abort_calls
        assert not set(SAMPLE_IDS) & set(processor.request_states)
        assert pool.get_bound_replica_id(PARENT_ID) is None

        stage0.release.set()
        await _add(fixture, OTHER_ID, 1)
        await turn._wait_for(lambda: len(stage0.add_request_calls) > 1)
        assert _sent(stage0) == [SAMPLE_IDS[0], OTHER_ID]
        assert _client_messages(fixture, PARENT_ID) == []
        assert PARENT_ID not in orchestrator.request_states
        assert set(processor.request_states) == {OTHER_ID}
        assert pool.get_bound_replica_id(PARENT_ID) is None
        assert PARENT_ID not in pool._pending_sends
    finally:
        stage0.release.set()
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("swap_after", [1, 2])
async def test_parallel_samples_stay_on_the_original_client(monkeypatch, swap_after):
    original = turn.FakeStageClient(final_output=True)
    replacement = turn.FakeStageClient(final_output=True)
    processor = RecordingOutputProcessor()
    pool = StagePool(0, original, output_processor=processor)
    send = original.add_request_async

    async def swap_after_accept(*args, **kwargs):
        await send(*args, **kwargs)
        if len(original.add_request_calls) == swap_after:
            pool.clients[0] = replacement

    monkeypatch.setattr(original, "add_request_async", swap_after_accept)
    request = _engine_request(PARENT_ID, 2)
    state = OrchestratorRequestState(
        request_id=PARENT_ID, sampling_params_list=[request.sampling_params], final_stage_id=0
    )
    with pytest.raises(StageUnavailableError):
        await pool.submit_initial(PARENT_ID, state, request)

    assert _sent(original) == list(SAMPLE_IDS[:swap_after])
    assert not replacement.add_request_calls and not replacement.abort_calls
    assert pool.get_bound_replica_id(PARENT_ID) is None
    assert not processor.request_states and not pool._pending_sends
