# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Turn-based diffusion output read before an abort must not reach the replacement request.

The upstream turn fixtures supply the orchestrator, stage pool and client. An
earlier request's diffusion processing step holds the event-driven output
dispatcher while the stage poller has already read the old request's result
into the dispatch queue. The request is then aborted and registered again under
the same id through the request queue before the dispatcher is released.
"""

import asyncio
import queue
import threading

import pytest

from tests.engine import test_orchestrator as turn
from tests.rust import require_native
from vllm_omni.engine.messages import OutputMessage

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REQUEST_ID = "request"
BLOCKER_ID = "blocker"


class ReadSignallingStageClient(turn.FakeStageClient):
    """Diffusion client whose pushes return an event set once the poller reads that output."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.read_events: dict[int, threading.Event] = {}

    def push_diffusion_output(self, output) -> threading.Event:
        read = self.read_events[id(output)] = threading.Event()
        super().push_diffusion_output(output)
        return read

    def get_diffusion_output_nowait(self):
        output = super().get_diffusion_output_nowait()
        if output is not None:
            self.read_events[id(output)].set()
        return output


async def _add(fixture, request_id):
    await turn._enqueue_add_request(
        fixture,
        request_id=request_id,
        prompt={"prompt": "draw a cat"},
        original_prompt={"prompt": "draw a cat"},
        sampling_params_list=[turn.OmniDiffusionSamplingParams()],
        final_stage_id=0,
    )


async def _wait_event(event: threading.Event) -> None:
    assert await asyncio.to_thread(event.wait, 5)


@pytest.mark.asyncio
async def test_stale_diffusion_output_is_dropped_after_same_id_reuse(monkeypatch):
    require_native()
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", "rust")
    monkeypatch.setenv("VLLM_OMNI_EVENT_DRIVEN_ORCH", "1")
    dit = ReadSignallingStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    fixture = turn._build_harness([dit])
    orchestrator = fixture.orchestrator
    assert orchestrator._native_registry is not None
    assert orchestrator._event_driven_orch is True

    pool = orchestrator.stage_pools[0]
    real_process = pool.process_diffusion_output
    dispatcher_busy = threading.Event()
    release = threading.Event()

    async def process(output):
        if output.request_id == BLOCKER_ID:
            dispatcher_busy.set()
            assert await asyncio.to_thread(release.wait, 5)
        return await real_process(output)

    monkeypatch.setattr(pool, "process_diffusion_output", process)
    try:
        await _add(fixture, BLOCKER_ID)
        await _add(fixture, REQUEST_ID)
        await turn._wait_for(lambda: len(dit.add_request_calls) == 2)
        old = orchestrator.request_states[REQUEST_ID]

        dit.push_diffusion_output(turn.OmniRequestOutput(request_id=BLOCKER_ID, finished=True, images=["blocker"]))
        await _wait_event(dispatcher_busy)
        stale = turn.OmniRequestOutput(request_id=REQUEST_ID, finished=True, images=["stale"])
        await _wait_event(dit.push_diffusion_output(stale))

        await turn._enqueue_abort_request(fixture, [REQUEST_ID])
        await _add(fixture, REQUEST_ID)
        await turn._wait_for(lambda: len(dit.add_request_calls) == 3)
        assert dit.abort_calls == [[REQUEST_ID]]
        replacement = orchestrator.request_states[REQUEST_ID]
        assert replacement is not old

        fresh = turn.OmniRequestOutput(request_id=REQUEST_ID, finished=True, images=["fresh"])
        await _wait_event(dit.push_diffusion_output(fresh))
        release.set()

        blocker_output = await turn._get_output_message(fixture)
        assert (blocker_output.request_id, blocker_output.stage_id, blocker_output.finished) == (BLOCKER_ID, 0, True)
        output = await turn._get_output_message(fixture)
        assert (output.request_id, output.stage_id, output.finished) == (REQUEST_ID, 0, True)
        assert output.engine_outputs.images == ["fresh"]
        await turn._wait_for(lambda: not orchestrator.request_states)
        assert orchestrator._native_abort_latches == {}

        remaining = []
        while True:
            try:
                remaining.append(fixture.output_sync_q.get_nowait())
            except queue.Empty:
                break
        assert not [message for message in remaining if isinstance(message, OutputMessage)]
    finally:
        release.set()
        await turn._shutdown_orchestrator(fixture)
        for janus_queue in fixture.queues:
            janus_queue.close()
