# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Diffusion updates, interaction failures and queued events across worker or request replacement."""

import asyncio
import time

import pytest

from rust.python.integration.test_send_rollback import Gate
from tests.engine import test_orchestrator as turn
from tests.engine.test_orchestrator_error_handling import _build_bare_orchestrator
from vllm_omni.distributed.omni_coordinator import RoundRobinBalancer
from vllm_omni.engine.messages import (
    AbortRequestMessage,
    ErrorMessage,
    InteractionMessage,
    StageSubmissionMessage,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.parametrize("backend", ["python", "rust"]),
]

REQUEST_ID = "video"
REJECTION = {"error": True, "reason": "unsupported camera move"}


class InteractiveClient(turn.FakeStageClient):
    """Diffusion stage client that records interactions and answers each with ``reply``."""

    def __init__(self):
        super().__init__(stage_type="diffusion", final_output=True, final_output_type="image")
        self.interactions: list[str] = []
        self.reply: dict = {}

    async def submit_interaction_async(self, request_id, interaction):
        self.interactions.append(interaction["event_id"])
        return self.reply


def _orchestrator(monkeypatch, backend, client):
    monkeypatch.setenv("OMNI_CONTROL_BACKEND", backend)
    orchestrator, queues = _build_bare_orchestrator(turn._build_stage_pools([[client]]))
    assert (orchestrator._native_registry is not None) == (backend == "rust")
    return orchestrator, queues


def _submission(kind):
    return StageSubmissionMessage(
        type=kind,
        request_id=REQUEST_ID,
        prompt={"prompt": "walk forward"},
        original_prompt={"prompt": "walk forward"},
        output_prompt_text=None,
        sampling_params_list=[OmniDiffusionSamplingParams()],
        final_stage_id=0,
        preprocess_ms=0.0,
        request_timestamp=time.time(),
        enqueue_ts=time.perf_counter(),
    )


def _interaction(event_id):
    return InteractionMessage(request_id=REQUEST_ID, interaction={"event_id": event_id, "event": {}})


def _errors(queues):
    messages = []
    while not queues[1].async_q.empty():
        messages.append(queues[1].async_q.get_nowait())
    return [(m.request_id, m.event_id, m.fatal) for m in messages if isinstance(m, ErrorMessage)]


async def _assert_failed_once_then_readmitted(orchestrator, queues, replacement):
    pool = orchestrator.stage_pools[0]
    assert _errors(queues) == [(REQUEST_ID, None, True)]
    assert REQUEST_ID not in orchestrator.request_states
    assert pool.get_bound_replica_id(REQUEST_ID) is None
    assert not pool._pending_sends and not pool._pending_interactions
    assert not replacement.abort_calls and not replacement.add_request_calls

    await orchestrator._handle_add_request(_submission("add_request"))
    assert REQUEST_ID in orchestrator.request_states
    assert pool.get_bound_client(REQUEST_ID) is replacement
    assert len(replacement.add_request_calls) == 1
    assert not replacement.abort_calls
    assert not _errors(queues)


async def test_completed_interaction_does_not_hide_a_displaced_update(monkeypatch, backend):
    original, replacement = InteractiveClient(), InteractiveClient()
    orchestrator, queues = _orchestrator(monkeypatch, backend, original)
    pool = orchestrator.stage_pools[0]
    try:
        await orchestrator._handle_add_request(_submission("add_request"))
        assert pool.get_bound_client(REQUEST_ID) is original

        send = Gate(original, "add_request_async")
        update = asyncio.create_task(orchestrator._handle_streaming_update(_submission("streaming_update")))
        await asyncio.wait_for(send.entered.wait(), 3)
        await orchestrator._handle_interaction(_interaction("pan"))
        assert original.interactions == ["pan"]
        assert not _errors(queues)

        pool.clients[0] = replacement
        send.release.set()
        await asyncio.wait_for(update, 3)

        assert len(original.add_request_calls) == 2
        await _assert_failed_once_then_readmitted(orchestrator, queues, replacement)
    finally:
        for queue in queues:
            queue.close()


@pytest.mark.parametrize("newer_registration", [False, True], ids=["current", "superseded"])
@pytest.mark.parametrize("rejected", [False, True], ids=["success", "rejection"])
async def test_lost_worker_fails_the_generation_not_the_interaction(monkeypatch, backend, newer_registration, rejected):
    original, replacement = InteractiveClient(), InteractiveClient()
    orchestrator, queues = _orchestrator(monkeypatch, backend, original)
    pool = orchestrator.stage_pools[0]
    try:
        await orchestrator._handle_add_request(_submission("add_request"))
        state = orchestrator.request_states[REQUEST_ID]

        original.reply = REJECTION
        await orchestrator._handle_interaction(_interaction("tilt"))
        assert _errors(queues) == [(REQUEST_ID, "tilt", False)]
        assert orchestrator.request_states[REQUEST_ID] is state
        assert pool.get_bound_client(REQUEST_ID) is original
        assert not original.abort_calls

        original.reply = {}
        held = Gate(original, "submit_interaction_async", error=ValueError("late rejection") if rejected else None)
        interaction = asyncio.create_task(orchestrator._handle_interaction(_interaction("pan")))
        await asyncio.wait_for(held.entered.wait(), 3)
        await orchestrator._handle_streaming_update(_submission("streaming_update"))
        assert len(original.add_request_calls) == 2
        if newer_registration:
            await orchestrator._handle_abort(AbortRequestMessage(request_ids=[REQUEST_ID]))
            pool.clients[0] = replacement
            await orchestrator._handle_add_request(_submission("add_request"))
            newer = orchestrator.request_states[REQUEST_ID]
            assert newer is not state
        else:
            pool.clients[0] = replacement
        held.release.set()
        await asyncio.wait_for(interaction, 3)
        assert original.interactions == (["tilt"] if rejected else ["tilt", "pan"])

        if newer_registration:
            assert not _errors(queues)
            assert orchestrator.request_states[REQUEST_ID] is newer
            assert pool.get_bound_client(REQUEST_ID) is replacement
            assert len(replacement.add_request_calls) == 1
            assert not replacement.abort_calls
        else:
            await _assert_failed_once_then_readmitted(orchestrator, queues, replacement)
    finally:
        for queue in queues:
            queue.close()


async def test_interaction_worker_skips_queued_events_after_readmission(monkeypatch, backend):
    client = InteractiveClient()
    orchestrator, queues = _orchestrator(monkeypatch, backend, client)
    worker = None
    try:
        await orchestrator._handle_add_request(_submission("add_request"))
        await orchestrator._enqueue_interaction(_interaction("old"))
        await orchestrator._handle_abort(AbortRequestMessage(request_ids=[REQUEST_ID]))
        await orchestrator._handle_add_request(_submission("add_request"))
        await orchestrator._enqueue_interaction(_interaction("new"))
        worker = asyncio.create_task(orchestrator._interaction_worker())
        await turn._wait_for(lambda: "new" in client.interactions)
        assert client.interactions == ["new"]
        assert not _errors(queues)
    finally:
        if worker is not None:
            orchestrator._shutdown_event.set()
            await asyncio.wait_for(worker, 3)
        for queue in queues:
            queue.close()


@pytest.mark.parametrize("swap", ["slot", "address"])
@pytest.mark.parametrize("event", ["interaction", "update"])
async def test_replaced_worker_fails_the_generation_before_dispatch(monkeypatch, backend, event, swap):
    original, replacement = InteractiveClient(), InteractiveClient()
    original.client_addresses = {"input_address": "tcp://old"}
    orchestrator, queues = _orchestrator(monkeypatch, backend, original)
    pool = orchestrator.stage_pools[0]
    if swap == "address":
        hub = turn._RoutingHub([turn._routing_replica("tcp://old")])
        pool.attach_hub(hub)
        pool.attach_load_balancer(RoundRobinBalancer())
    worker = None
    try:
        await orchestrator._handle_add_request(_submission("add_request"))
        if event == "interaction":
            await orchestrator._enqueue_interaction(_interaction("pan"))
            await orchestrator._enqueue_interaction(_interaction("tilt"))
        if swap == "address":
            hub.replicas = [turn._routing_replica("tcp://new")]
            pool.add_client("tcp://new", replacement, replica_id=0)
        else:
            pool.clients[0] = replacement

        if event == "interaction":
            worker = asyncio.create_task(orchestrator._interaction_worker())
            await turn._wait_for(orchestrator._interaction_queue.empty)
        else:
            await orchestrator._handle_streaming_update(_submission("streaming_update"))

        assert not replacement.interactions
        assert len(original.add_request_calls) == 1
        await _assert_failed_once_then_readmitted(orchestrator, queues, replacement)

        if event == "interaction":
            await orchestrator._enqueue_interaction(_interaction("zoom"))
            await turn._wait_for(lambda: replacement.interactions)
            assert replacement.interactions == ["zoom"]
        else:
            await orchestrator._handle_streaming_update(_submission("streaming_update"))
            assert len(replacement.add_request_calls) == 2
        assert not replacement.abort_calls
        assert not _errors(queues)
    finally:
        if worker is not None:
            orchestrator._shutdown_event.set()
            await asyncio.wait_for(worker, 3)
        for queue in queues:
            queue.close()
