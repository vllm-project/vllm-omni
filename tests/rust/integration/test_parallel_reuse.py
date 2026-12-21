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

from tests.engine import test_orchestrator as turn
from tests.helpers.stage_metadata import stage_metadata_for_client
from tests.helpers.stage_pool import (
    PARENT_ID,
    SAMPLE_IDS,
    RecordingOutputProcessor,
    engine_request,
    sent_ids,
    stale_sample,
)
from tests.rust import require_native
from tests.rust.integration._stage_outputs import terminal_batch
from tests.rust.integration.test_entry_ownership import EntryGatedStageClient, _client_messages
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.messages import AbortRequestMessage, ErrorMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

OTHER_ID = "other"


async def _register(orchestrator: Orchestrator, pool: StagePool) -> OrchestratorRequestState:
    request = engine_request(PARENT_ID, 2)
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
    require_native()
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
    stale_batch = OmniEngineCoreOutputs(outputs=[stale_sample(stale)], timestamp=1.0)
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


async def _add(fixture, request_id: str, n: int) -> None:
    request = engine_request(request_id, n)
    await turn._enqueue_add_request(
        fixture,
        request_id=request_id,
        prompt=request,
        original_prompt={"prompt": "hello"},
        sampling_params_list=[request.sampling_params],
        final_stage_id=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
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
        assert sent_ids(stage0) == [SAMPLE_IDS[0]]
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
        assert sent_ids(stage0) == [SAMPLE_IDS[0], OTHER_ID]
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
async def test_large_sample_count_rejects_without_leaking_reservation(backend, monkeypatch, tmp_path):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    pool, clients, _ = turn._distributed_routing_pool()
    downstream = turn.FakeStageClient(final_output=True)
    pools = turn._build_stage_pools([clients, [downstream]])
    fixture = turn._build_harness([], stage_pools=[pool, pools[1]])
    artifact_dir = tmp_path / "request-artifacts"
    artifact_dir.mkdir()
    try:
        later = turn._sampling_params()
        later.n = 2**63
        fixture.request_sync_q.put_nowait(
            turn.StageSubmissionMessage(
                type="add_request",
                request_id="overflow",
                prompt=turn.FakePromptRequest(request_id="overflow", prompt_token_ids=[1]),
                original_prompt={},
                output_prompt_text=None,
                sampling_params_list=[turn._sampling_params(), later],
                final_stage_id=1,
                preprocess_ms=0,
                request_timestamp=0,
                enqueue_ts=0,
                request_artifact_dirs=[str(artifact_dir)],
                requested_replica_id=1,
            )
        )
        error = await turn._get_error_message(fixture)
        assert (error.status_code, error.fatal) == (400, False)
        assert error.error == f"n > 1 is supported only on the entry stage 0; stage 1 has n={later.n}"
        assert not artifact_dir.exists()
        assert fixture.thread.is_alive()
        assert all(not client.add_request_calls for client in clients)
        await turn._wait_for(lambda: not pool._requested_replica_ids)
    finally:
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()
