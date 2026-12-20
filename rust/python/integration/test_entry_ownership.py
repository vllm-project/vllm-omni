# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Entry-stage submissions keep their registration owner through async-chunk prewarm.

The upstream turn harness runs the real orchestrator loop over two LLM stage
pools with async chunking. The stage-0 client accepts the initial add or a
streaming update and then holds its return. While it is held, a stage-0 error
fails the request and cleanup retires its registration. Once the submit
returns, neither backend may prewarm stage 1 for the retired request or report
a second failure for it. A later request through the same serial request queue
marks the point where the held handler has finished.
"""

import asyncio
import threading

import pytest
from vllm.v1.engine import FinishReason

from rust.python.integration._stage_outputs import terminal_batch
from rust.python.integration.test_blocked_retry import _add, _update
from rust.python.integration.test_generation import REQUEST_ID
from tests.engine import test_orchestrator as turn
from vllm_omni.engine.messages import ErrorMessage, OutputMessage

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]

OTHER_ID = "other"


class EntryGatedStageClient(turn.FakeStageClient):
    """Stage client that holds the return of its ``hold_call``-th accepted request until ``release``."""

    def __init__(self, *, hold_call: int, **kwargs):
        super().__init__(**kwargs)
        self.hold_call = hold_call
        self.accepted = threading.Event()
        self.release = threading.Event()

    async def add_request_async(self, *args, **kwargs) -> None:
        await super().add_request_async(*args, **kwargs)
        if len(self.add_request_calls) == self.hold_call:
            self.accepted.set()
            await asyncio.to_thread(self.release.wait)


def _request_id(call) -> str:
    request = call[0]
    return getattr(request, "external_req_id", None) or request.request_id


def _client_messages(fixture, request_id):
    messages = []
    while not fixture.output_sync_q.empty():
        message = fixture.output_sync_q.get_nowait()
        if isinstance(message, (OutputMessage, ErrorMessage)) and message.request_id == request_id:
            messages.append(message)
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", ["0", "1"])
@pytest.mark.parametrize("entry", ["initial", "update"])
async def test_entry_submit_retired_while_held_skips_prewarm(monkeypatch, backend, event_driven, entry):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    stage0 = EntryGatedStageClient(hold_call=1 if entry == "initial" else 2, stage_type="llm", final_output=False)
    stage1 = turn.FakeStageClient(stage_type="llm", final_output=True)
    fixture = turn._build_harness(
        [stage0, stage1],
        output_processors=[turn.FakeOutputProcessor(), turn.FakeOutputProcessor()],
        async_chunk=True,
    )
    orchestrator = fixture.orchestrator
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    try:
        await _add(fixture, REQUEST_ID)
        if entry == "update":
            await turn._wait_for(lambda: len(stage1.add_request_calls) == 1)
            await _update(fixture, REQUEST_ID, [4, 5])
        await turn._wait_for(stage0.accepted.is_set)
        prewarmed = len(stage1.add_request_calls)
        assert prewarmed == (0 if entry == "initial" else 1)

        stage0.push_engine_core_outputs(terminal_batch(FinishReason.ERROR, REQUEST_ID))
        error = await turn._get_error_message(fixture)
        assert (error.request_id, error.stage_id) == (REQUEST_ID, 0)
        await turn._wait_for(
            lambda: REQUEST_ID not in orchestrator.request_states
            and not orchestrator._aborting_outputs
            and not orchestrator._native_abort_latches
        )
        assert stage0.abort_calls == [[REQUEST_ID]]

        stage0.release.set()
        await _add(fixture, OTHER_ID)
        await turn._wait_for(lambda: len(stage1.add_request_calls) > prewarmed)
        assert [_request_id(call) for call in stage1.add_request_calls[prewarmed:]] == [OTHER_ID]
        assert [_request_id(call) for call in stage0.add_request_calls[-1:]] == [OTHER_ID]
        assert REQUEST_ID not in orchestrator.request_states
        assert _client_messages(fixture, REQUEST_ID) == []
    finally:
        stage0.release.set()
        await turn._shutdown_orchestrator(fixture)
        for queue in fixture.queues:
            queue.close()
