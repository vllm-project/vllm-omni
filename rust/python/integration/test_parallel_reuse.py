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
"""

import asyncio

import pytest
from vllm.v1.engine import FinishReason

from tests.engine import test_orchestrator as turn
from tests.helpers.stage_metadata import stage_metadata_for_client
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.messages import AbortRequestMessage, ErrorMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PARENT_ID = "req"
SAMPLE_IDS = ("0_req", "1_req")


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
    request = turn._parallel_sample_request(2)
    request.sampling_params.detokenize = False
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
