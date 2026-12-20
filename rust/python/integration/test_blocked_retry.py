# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Queued same-id retries during abort cleanup on the real request queue.

A stage error aborts the request while one stage client holds its abort RPC
open. A retry or streaming update of that request id is then queued. The
native backend sets it and later messages for the same id aside until cleanup
releases the id, so an update queued ahead of the retry finds the request
retired and is dropped, while one queued behind it reaches the replacement,
while unrelated requests and shutdown keep flowing through the request queue;
shutdown drops a retry that is still set aside. The Python backend admits the
retry immediately.
"""

import asyncio
import threading
import time

import pytest
from vllm.v1.engine import FinishReason

from rust.python.integration._stage_outputs import terminal_batch
from tests.engine import test_orchestrator as turn
from vllm_omni.engine.messages import ShutdownRequestMessage, StageSubmissionMessage

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
    pytest.mark.parametrize("event_driven", ["0", "1"]),
]

REQUEST_ID = "request"
OTHER_ID = "other"


class GatedStageClient(turn.FakeStageClient):
    """Stage client whose first abort RPC stays pending until ``release`` is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()

    async def abort_requests_async(self, request_ids):
        await super().abort_requests_async(request_ids)
        if self.entered.is_set():
            return
        self.entered.set()
        while not self.release.is_set():
            await asyncio.sleep(0.005)


def _submitted(stage):
    return [getattr(call[0], "request_id", call[0]) for call in stage.add_request_calls]


async def _add(fixture, request_id):
    await turn._enqueue_add_request(
        fixture,
        request_id=request_id,
        prompt=turn.FakePromptRequest(request_id=request_id, prompt_token_ids=[1, 2, 3]),
        original_prompt={"prompt": "hello"},
        sampling_params_list=[turn._sampling_params(), turn._sampling_params()],
        final_stage_id=1,
    )


def _tokens(request):
    token_ids = getattr(request, "prompt_token_ids", None)
    return None if token_ids is None else [int(token) for token in token_ids]


def _chunks(stage):
    return [(getattr(call[0], "request_id", call[0]), _tokens(call[0])) for call in stage.add_request_calls]


async def _update(fixture, request_id, token_ids):
    fixture.request_sync_q.put_nowait(
        StageSubmissionMessage(
            type="streaming_update",
            request_id=request_id,
            prompt=turn.FakePromptRequest(request_id=request_id, prompt_token_ids=token_ids),
            original_prompt={"prompt": "hello"},
            output_prompt_text=None,
            sampling_params_list=[turn._sampling_params(), turn._sampling_params()],
            final_stage_id=1,
            final_output_stage_ids=None,
            yield_stage_id=None,
            preprocess_ms=0.0,
            request_timestamp=time.time(),
            enqueue_ts=time.perf_counter(),
        )
    )


async def _fail_with_held_abort(monkeypatch, backend, event_driven):
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", event_driven)
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    stage0 = turn.FakeStageClient(stage_type="llm", final_output=False)
    stage1 = GatedStageClient(stage_type="llm", final_output=True)
    fixture = turn._build_harness([stage0, stage1], async_chunk=True)
    orchestrator = fixture.orchestrator
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    await _add(fixture, REQUEST_ID)
    await turn._wait_for(lambda: len(stage1.add_request_calls) == 1)
    stage0.push_engine_core_outputs(terminal_batch(FinishReason.ERROR, REQUEST_ID))
    error = await turn._get_error_message(fixture)
    assert (error.request_id, error.stage_id) == (REQUEST_ID, 0)
    await turn._wait_for(stage1.entered.is_set)
    return fixture, stage0, stage1


async def _close(fixture, stage1):
    stage1.release.set()
    if fixture.thread.is_alive():
        await turn._shutdown_orchestrator(fixture)
    for queue in fixture.queues:
        queue.close()


@pytest.mark.asyncio
async def test_unrelated_request_passes_a_held_retry_and_the_retry_keeps_its_order(monkeypatch, backend, event_driven):
    fixture, stage0, stage1 = await _fail_with_held_abort(monkeypatch, backend, event_driven)
    orchestrator = fixture.orchestrator
    try:
        await _add(fixture, REQUEST_ID)
        await turn._enqueue_abort_request(fixture, [REQUEST_ID])
        await _add(fixture, OTHER_ID)
        await turn._wait_for(lambda: OTHER_ID in _submitted(stage0))
        if backend == "python":
            assert _submitted(stage0) == [REQUEST_ID, REQUEST_ID, OTHER_ID]
            return

        await asyncio.sleep(0.05)
        assert _submitted(stage0) == [REQUEST_ID, OTHER_ID]
        assert REQUEST_ID in orchestrator._native_abort_latches
        assert OTHER_ID in orchestrator.request_states
        stage1.release.set()
        await turn._wait_for(lambda: _submitted(stage0) == [REQUEST_ID, OTHER_ID, REQUEST_ID])
        await turn._wait_for(lambda: REQUEST_ID not in orchestrator.request_states)
        assert orchestrator._native_abort_latches == {}
        assert [REQUEST_ID] in stage0.abort_calls[1:] + stage1.abort_calls[1:]
        assert OTHER_ID in orchestrator.request_states
    finally:
        await _close(fixture, stage1)


@pytest.mark.asyncio
@pytest.mark.parametrize("update_first", [True, False], ids=["update-first", "retry-first"])
async def test_streaming_update_waits_for_cleanup_and_keeps_its_place_around_a_retry(
    monkeypatch, backend, event_driven, update_first
):
    fixture, stage0, stage1 = await _fail_with_held_abort(monkeypatch, backend, event_driven)
    orchestrator = fixture.orchestrator
    prompt = [1, 2, 3]
    try:
        if update_first:
            await _update(fixture, REQUEST_ID, [7])
            await _add(fixture, REQUEST_ID)
        else:
            await _add(fixture, REQUEST_ID)
            await _update(fixture, REQUEST_ID, [7])
        await _update(fixture, REQUEST_ID, [9])
        await _add(fixture, OTHER_ID)
        await _update(fixture, OTHER_ID, [5])
        await turn._wait_for(lambda: (OTHER_ID, [5]) in _chunks(stage0))
        if backend == "python":
            return

        await asyncio.sleep(0.05)
        assert _chunks(stage0) == [(REQUEST_ID, prompt), (OTHER_ID, prompt), (OTHER_ID, [5])]
        assert REQUEST_ID in orchestrator._native_abort_latches
        assert not stage1.release.is_set()
        stage1.release.set()
        replacement = [(REQUEST_ID, prompt), (REQUEST_ID, [9])]
        if not update_first:
            replacement.insert(1, (REQUEST_ID, [7]))
        await turn._wait_for(lambda: (REQUEST_ID, [9]) in _chunks(stage0))
        await asyncio.sleep(0.05)
        assert _chunks(stage0)[3:] == replacement
        assert orchestrator._native_abort_latches == {}
        assert REQUEST_ID in orchestrator.request_states
        assert OTHER_ID in orchestrator.request_states
    finally:
        await _close(fixture, stage1)


@pytest.mark.asyncio
async def test_shutdown_passes_a_held_retry_without_submitting_it(monkeypatch, backend, event_driven):
    fixture, stage0, stage1 = await _fail_with_held_abort(monkeypatch, backend, event_driven)
    try:
        await _add(fixture, REQUEST_ID)
        if backend == "python":
            await turn._wait_for(lambda: _submitted(stage0) == [REQUEST_ID, REQUEST_ID])
        else:
            await asyncio.sleep(0.05)
            assert REQUEST_ID in fixture.orchestrator._native_abort_latches
        fixture.request_sync_q.put_nowait(ShutdownRequestMessage())
        await turn._wait_for(fixture.orchestrator._shutdown_event.is_set)
        assert not stage1.release.is_set()
        stage1.release.set()
        await asyncio.to_thread(fixture.thread.join, 5)
        assert not fixture.thread.is_alive()
        fixture.result_future.result(timeout=0)
        expected = [REQUEST_ID, REQUEST_ID] if backend == "python" else [REQUEST_ID]
        assert _submitted(stage0) == expected
        assert len(stage1.add_request_calls) == len(expected)
    finally:
        await _close(fixture, stage1)
