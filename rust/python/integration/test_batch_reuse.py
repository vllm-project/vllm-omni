# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native turn-based LLM error batch whose later request id is registered again mid-batch.

The upstream turn fixtures supply the orchestrator, stage pool and client. One
raw poll carries ``FinishReason.ERROR`` for two active requests A and B. While
the stage error handling of A holds its abort RPC open, B is aborted and
registered again under the same id through the request queue. Once A's abort
returns, the old B error from the same batch must neither fail the replacement
B nor reach the output processor, and the replacement B completes normally.
"""

import asyncio
import queue
import threading
from types import SimpleNamespace

import pytest
from vllm.v1.engine import FinishReason

from tests.engine import test_orchestrator as turn
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.messages import ErrorMessage, OutputMessage

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("event_driven", ["0", "1"], ids=["poll", "event"]),
]

FIRST_ID = "first"
REUSED_ID = "reused"


class AbortGatedStageClient(turn.FakeStageClient):
    """Stage client whose abort RPCs naming ``FIRST_ID`` stay pending until ``release`` is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()

    async def abort_requests_async(self, request_ids):
        await super().abort_requests_async(request_ids)
        if FIRST_ID not in request_ids:
            return
        self.entered.set()
        while not self.release.is_set():
            await asyncio.sleep(0.005)


class RecordingExternalIdOutputProcessor(turn.FakeOutputProcessor):
    """External-id keyed output processor that records every raw output it processes."""

    def __init__(self):
        super().__init__()
        self.mapped: set[str] = set()
        self.seen: list[tuple[str, FinishReason | None]] = []

    def add_request(self, *args, **kwargs):
        super().add_request(*args, **kwargs)
        self.mapped.add(kwargs["request"].request_id)

    def commit_aborted_request_state(self, request_ids, internal: bool = False):
        del internal
        self.mapped.difference_update(request_ids)

    def process_outputs(self, engine_core_outputs, *_args, **_kwargs):
        self.seen.extend((output.request_id, output.finish_reason) for output in engine_core_outputs)
        finished = [
            output.request_id
            for output in engine_core_outputs
            if output.finish_reason is not None and output.request_id in self.mapped
        ]
        return SimpleNamespace(request_outputs=turn._finished_outputs(*finished), reqs_to_abort=[])


def _batch(reason: FinishReason, *request_ids: str) -> OmniEngineCoreOutputs:
    return OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id=request_id,
                new_token_ids=[],
                finish_reason=reason,
                stop_reason=f"{request_id} failed" if reason == FinishReason.ERROR else None,
            )
            for request_id in request_ids
        ],
        timestamp=1.0,
        finished_requests=set(request_ids),
    )


async def _add(fixture, request_id):
    await turn._enqueue_add_request(
        fixture,
        request_id=request_id,
        prompt=turn.FakePromptRequest(request_id=request_id, prompt_token_ids=[1, 2, 3]),
        original_prompt={"prompt": "hello"},
        sampling_params_list=[turn._sampling_params()],
        final_stage_id=0,
    )


def _drain(fixture) -> list:
    messages = []
    while True:
        try:
            messages.append(fixture.output_sync_q.get_nowait())
        except queue.Empty:
            return messages


def _errors_for(messages, request_id) -> list:
    return [message for message in messages if isinstance(message, ErrorMessage) and message.request_id == request_id]


@pytest.mark.asyncio
async def test_old_error_in_batch_skips_replacement_request(monkeypatch, event_driven):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", "rust")
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    client = AbortGatedStageClient(stage_type="llm", final_output=True)
    processor = RecordingExternalIdOutputProcessor()
    fixture = turn._build_harness([client], output_processors=[processor])
    orchestrator = fixture.orchestrator
    assert orchestrator._native_registry is not None
    assert orchestrator._event_driven_orch is (event_driven == "1")
    batch_done = threading.Event()
    real_process = orchestrator._process_llm_stage_outputs

    async def process(stage_id, replica_id, raw_outputs, raw_terminal_request_ids):
        ids = {getattr(output, "request_id", None) for output in raw_outputs.outputs}
        try:
            return await real_process(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        finally:
            if FIRST_ID in ids:
                batch_done.set()

    monkeypatch.setattr(orchestrator, "_process_llm_stage_outputs", process)
    try:
        await _add(fixture, FIRST_ID)
        await _add(fixture, REUSED_ID)
        await turn._wait_for(lambda: len(client.add_request_calls) == 2)
        old = orchestrator.request_states[REUSED_ID]

        client.push_engine_core_outputs(_batch(FinishReason.ERROR, FIRST_ID, REUSED_ID))
        error = await turn._get_error_message(fixture)
        assert (error.request_id, error.stage_id) == (FIRST_ID, 0)
        await turn._wait_for(client.entered.is_set)

        await turn._enqueue_abort_request(fixture, [REUSED_ID])
        await _add(fixture, REUSED_ID)
        await turn._wait_for(lambda: len(client.add_request_calls) == 3)
        replacement = orchestrator.request_states[REUSED_ID]
        assert replacement is not old
        assert REUSED_ID in processor.mapped
        messages = _drain(fixture)

        assert not batch_done.is_set()

        client.release.set()
        assert await asyncio.to_thread(batch_done.wait, 5)
        assert FIRST_ID not in orchestrator.request_states
        assert orchestrator.request_states.get(REUSED_ID) is replacement
        assert (REUSED_ID, FinishReason.ERROR) not in processor.seen
        released = _drain(fixture)
        assert not _errors_for(messages + released, REUSED_ID)
        assert not [m for m in released if isinstance(m, OutputMessage) and m.request_id == REUSED_ID]

        client.push_engine_core_outputs(_batch(FinishReason.STOP, REUSED_ID))
        output = await turn._get_output_message(fixture)
        assert (output.request_id, output.stage_id, output.finished) == (REUSED_ID, 0, True)
        await turn._wait_for(lambda: not orchestrator.request_states)
        assert orchestrator._native_abort_latches == {}
        assert client.abort_calls == [[FIRST_ID], [REUSED_ID]]
        assert not _errors_for(_drain(fixture), REUSED_ID)
    finally:
        client.release.set()
        await turn._shutdown_orchestrator(fixture)
        for janus_queue in fixture.queues:
            janus_queue.close()
