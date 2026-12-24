# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A failed or cancelled send rolls back only the registration that started it.

These tests drive a real ``StagePool`` with one LLM replica. A send to the
replica is held, or its rollback abort is held. Meanwhile the request's binding
is released and the same ID is admitted again, either on the same client or on
a replacement installed in the slot. When the old send or abort finishes, the
original rejection or cancellation still reaches the caller. The newer
registration keeps its binding and processor entry and receives no abort.

A follow-up refused because its client was replaced must also drop the
request's watermark state, so a same-ID readmission starts a fresh stream.
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.engine import test_orchestrator as turn
from tests.helpers import stage_pool as parallel
from tests.helpers.stage_pool import EntryProcessor, Gate
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.orchestrator import OrchestratorRequestState
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REQUEST_ID = "req"


class RecordingProcessor(EntryProcessor):
    """Record which registration consumes each raw output."""

    def __init__(self):
        super().__init__()
        self.consumed = []

    def process_outputs(self, outputs, *args, **kwargs):
        self.consumed.extend(self.request_states[item.request_id] for item in outputs)
        return super().process_outputs(outputs, *args, **kwargs)


class HeldAudioWatermarker(turn._OffsetAudioWatermarker):
    """Hold an audio chunk inside the watermarker while the pool retires its worker."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.stalled = False
        self.calls = 0

    def _watermark_audio(self, data, state):
        self.calls += 1
        self.entered.set()
        self.stalled = self.stalled or not self.release.wait(5)
        return super()._watermark_audio(data, state)


def _state(request_id=REQUEST_ID):
    return OrchestratorRequestState(
        request_id=request_id, sampling_params_list=[turn._sampling_params()], final_stage_id=0
    )


def _watermarked_state():
    state = _state()
    state.sampling_params_list[0].watermarking = True
    return state


async def _emit_audio(pool):
    output = OmniEngineCoreOutput(
        request_id=REQUEST_ID,
        new_token_ids=[],
        multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000},
    )
    await pool.process_llm_raw_outputs(0, OmniEngineCoreOutputs(outputs=[output], timestamp=1.0))


def _request(request_id=REQUEST_ID):
    return SimpleNamespace(request_id=request_id, prompt_token_ids=[1, 2])


def _failing_send(client, failure):
    return Gate(client, "add_request_async", error=OmniClientError("rejected") if failure == "rejected" else None)


async def _readmit(pool, old_client, slot):
    """Release the held registration's binding and admit the same ID again on replica 0."""
    pool.release_binding(REQUEST_ID)
    client = old_client if slot == "same-client" else turn.FakeStageClient()
    pool.clients[0] = client
    request = _request()
    await pool.submit_initial(REQUEST_ID, _state(), request, pinned_replica_id=0)
    assert client.add_request_calls[-1] == (request,)
    return client, request


async def _settle(task, send, failure):
    if failure == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert task.cancelled()
    else:
        with pytest.raises(OmniClientError) as raised:
            await asyncio.wait_for(task, 3)
        assert raised.value is send.error


def _assert_newer_registration_intact(pool, processor, client, request):
    assert pool.get_bound_client(REQUEST_ID) is client
    assert processor.request_states[REQUEST_ID] is request
    assert REQUEST_ID not in processor.removed
    assert REQUEST_ID not in processor.committed


@pytest.mark.parametrize("failure", ["rejected", "cancelled"])
@pytest.mark.parametrize("slot", ["same-client", "replacement"])
async def test_update_rollback_spares_a_newer_registration(failure, slot):
    old_client = turn.FakeStageClient()
    processor = EntryProcessor()
    pool = StagePool(0, [old_client], output_processor=processor)
    state = _state()
    await pool.submit_initial(REQUEST_ID, state, _request(), pinned_replica_id=0)

    send = _failing_send(old_client, failure)
    task = asyncio.create_task(pool.submit_update(REQUEST_ID, state, _request()))
    await asyncio.wait_for(send.entered.wait(), 3)
    client, request = await _readmit(pool, old_client, slot)
    if failure == "cancelled":
        task.cancel()
    send.release.set()
    await _settle(task, send, failure)

    _assert_newer_registration_intact(pool, processor, client, request)
    assert not processor.abort_calls
    assert not old_client.abort_calls and not client.abort_calls


@pytest.mark.parametrize("failure", ["rejected", "cancelled"])
@pytest.mark.parametrize("slot", ["same-client", "replacement"])
async def test_held_rollback_abort_spares_a_newer_registration(failure, slot):
    old_client = turn.FakeStageClient()
    processor = EntryProcessor()
    pool = StagePool(0, [old_client], output_processor=processor)

    send = _failing_send(old_client, failure)
    abort = Gate(old_client, "abort_requests_async")
    task = asyncio.create_task(pool.submit_initial(REQUEST_ID, _state(), _request(), pinned_replica_id=0))
    await asyncio.wait_for(send.entered.wait(), 3)
    if failure == "cancelled":
        task.cancel()
    send.release.set()
    await asyncio.wait_for(abort.entered.wait(), 3)
    assert not processor.committed and not processor.removed

    client, request = await _readmit(pool, old_client, slot)
    abort.release.set()
    await _settle(task, send, failure)

    assert old_client.abort_calls == [[REQUEST_ID]]
    if client is not old_client:
        assert not client.abort_calls
    _assert_newer_registration_intact(pool, processor, client, request)


@pytest.mark.parametrize("rejected", [False, True], ids=["success", "rejection"])
async def test_update_displaced_by_new_replica_address(rejected):
    original, replacement = turn.FakeStageClient(), turn.FakeStageClient()
    processor = EntryProcessor()
    pool = StagePool(0, original, output_processor=processor)
    pool.add_client("tcp://old", original, replica_id=0)
    pool.bind(REQUEST_ID, "tcp://old")
    error = OmniClientError("rejected") if rejected else None
    send = Gate(original, "add_request_async", error=error)
    task = asyncio.create_task(pool.submit_update(REQUEST_ID, _state(), _request()))
    await asyncio.wait_for(send.entered.wait(), 3)
    pool.add_client("tcp://new", replacement, replica_id=0)
    assert pool.get_bound_replica_id(REQUEST_ID) is None
    send.release.set()
    with pytest.raises(OmniClientError if rejected else StageUnavailableError) as raised:
        await asyncio.wait_for(task, 3)
    if rejected:
        assert raised.value is error
    assert not pool._pending_sends and REQUEST_ID not in pool._affinity
    assert not processor.request_states
    assert not replacement.add_request_calls and not replacement.abort_calls


@pytest.mark.parametrize("operation", ["append", "update", "pinned"])
async def test_replaced_client_cannot_continue_an_admitted_request(operation, monkeypatch):
    original, replacement = turn.FakeStageClient(), turn.FakeStageClient()
    append_text = AsyncMock()
    monkeypatch.setattr(replacement, "append_text_async", append_text, raising=False)
    processor = EntryProcessor()
    pool = StagePool(0, original, output_processor=processor)
    state = _state()
    await pool.submit_initial(REQUEST_ID, state, _request())
    pool.clients[0] = replacement
    with pytest.raises(StageUnavailableError):
        if operation == "append":
            await pool.append_text(_request())
        else:
            pin = 0 if operation == "pinned" else None
            await pool.submit_update(REQUEST_ID, state, _request(), pinned_replica_id=pin)

    assert pool.get_bound_replica_id(REQUEST_ID) is None
    assert not processor.request_states
    assert not replacement.add_request_calls and not replacement.abort_calls
    append_text.assert_not_awaited()


@pytest.mark.parametrize("when", ["before", "during"])
async def test_abort_skips_a_replacement_client_but_cleans_both_requests(when):
    first, second, replacement = (turn.FakeStageClient() for _ in range(3))
    processor = EntryProcessor()
    pool = StagePool(0, [first, second], output_processor=processor)
    for index, rid in enumerate(("first", "second")):
        await pool.submit_initial(rid, _state(rid), _request(rid), pinned_replica_id=index)

    if when == "before":
        pool.clients[1] = replacement
    gate = Gate(first, "abort_requests_async")
    pending = asyncio.create_task(pool.abort_requests(["first", "second"]))
    await asyncio.wait_for(gate.entered.wait(), 3)
    if when == "during":
        pool.clients[1] = replacement
    gate.release.set()
    await asyncio.wait_for(pending, 3)

    assert first.abort_calls == [["first"]]
    assert not replacement.abort_calls
    assert not processor.request_states


async def _reject_on_stale_client(pool, old_client, replacement, when):
    """Replace replica 0's client before or during a follow-up send, which must then be refused."""
    if when == "in-flight":
        send = Gate(old_client, "add_request_async")
        task = asyncio.create_task(pool.submit_update(REQUEST_ID, _watermarked_state(), _request()))
        await asyncio.wait_for(send.entered.wait(), 3)
        pool.clients[0] = replacement
        send.release.set()
    else:
        pool.clients[0] = replacement
        task = pool.submit_update(REQUEST_ID, _watermarked_state(), _request())
    with pytest.raises(StageUnavailableError):
        await asyncio.wait_for(task, 3)


@pytest.mark.parametrize("offload", ["idle", "held", "cancelled", "cancelled-twice"])
@pytest.mark.parametrize("when", ["before-dispatch", "in-flight"])
async def test_displacement_discards_watermark_state_across_readmission(when, offload):
    old_client, replacement = turn._audio_stage_client("llm"), turn._audio_stage_client("llm")
    marker = HeldAudioWatermarker()
    processor = RecordingProcessor()
    pool = StagePool(0, old_client, output_processor=processor, watermarkers={"audio": marker})
    await pool.submit_initial(REQUEST_ID, _watermarked_state(), _request())
    await _emit_audio(pool)
    original = processor.request_states[REQUEST_ID]
    previous = marker._request_states[REQUEST_ID]

    processing = None
    try:
        if offload != "idle":
            marker.entered.clear()
            marker.release.clear()
            processing = asyncio.create_task(_emit_audio(pool))
            assert await asyncio.to_thread(marker.entered.wait, 3)
            queued = asyncio.create_task(_emit_audio(pool))
            await asyncio.sleep(0)
            if offload.startswith("cancelled"):
                processing.cancel()
                await asyncio.sleep(0)
        await _reject_on_stale_client(pool, old_client, replacement, when)
        assert REQUEST_ID not in processor.request_states
        assert REQUEST_ID not in pool._request_watermarking
        assert not replacement.add_request_calls and not replacement.abort_calls
        if processing is None:
            await pool.abort_requests([REQUEST_ID])
            assert REQUEST_ID not in marker._request_states
        else:
            if offload == "cancelled-twice":
                processing.cancel()
                await asyncio.wait([processing], timeout=0.05)
            assert not processing.done()
        await pool.submit_initial(REQUEST_ID, _watermarked_state(), _request())
    finally:
        marker.release.set()

    if processing is not None:
        if offload.startswith("cancelled"):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(processing, 3)
        else:
            await asyncio.wait_for(processing, 3)
        await asyncio.wait_for(queued, 3)
    assert not marker.stalled
    assert REQUEST_ID not in marker._request_states
    await _emit_audio(pool)
    assert len(processor.consumed) == 2
    assert processor.consumed[0] is original
    assert processor.consumed[1] is processor.request_states[REQUEST_ID] is not original
    assert marker._request_states[REQUEST_ID] is not previous
    assert marker.calls == (2 if offload == "idle" else 3)
    assert not replacement.abort_calls


async def test_displaced_initial_rollback_discards_watermark_state():
    original, replacement = turn._audio_stage_client("llm"), turn._audio_stage_client("llm")
    marker = turn._OffsetAudioWatermarker()
    pool = StagePool(0, original, output_processor=EntryProcessor(), watermarkers={"audio": marker})
    send = _failing_send(original, "rejected")
    task = asyncio.create_task(pool.submit_initial(REQUEST_ID, _watermarked_state(), _request()))
    await asyncio.wait_for(send.entered.wait(), 3)
    await _emit_audio(pool)
    assert REQUEST_ID in marker._request_states
    pool.clients[0] = replacement
    send.release.set()
    await _settle(task, send, "rejected")
    assert REQUEST_ID not in marker._request_states
    assert not replacement.abort_calls


async def test_retired_strict_failure_does_not_mask_live_sibling():
    marker = HeldAudioWatermarker()
    processor = RecordingProcessor()
    pool = StagePool(
        0,
        turn._audio_stage_client("llm"),
        output_processor=processor,
        watermarkers={"audio": marker},
        strict_watermarking=True,
    )
    for rid in (REQUEST_ID, "live"):
        state = _state(rid)
        state.sampling_params_list[0].watermarking = True
        await pool.submit_initial(rid, state, _request(rid))
    stale = OmniEngineCoreOutput(
        request_id=REQUEST_ID, new_token_ids=[], multimodal_output={"model_outputs": torch.zeros(8)}
    )
    live = OmniEngineCoreOutput(
        request_id="live", new_token_ids=[], multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000}
    )
    batch = OmniEngineCoreOutputs(outputs=[stale, live], timestamp=1.0)
    marker.release.clear()
    processing = asyncio.create_task(pool.process_llm_raw_outputs(0, batch))
    try:
        assert await asyncio.to_thread(marker.entered.wait, 3)
        pool.release_binding(REQUEST_ID)
        await pool.submit_initial(REQUEST_ID, _watermarked_state(), _request())
    finally:
        marker.release.set()
    assert await asyncio.wait_for(processing, 3) == []
    assert processor.consumed == [processor.request_states["live"]]
    assert batch.outputs == [live]


async def test_retired_diffusion_audio_is_dropped_before_delivery():
    marker = HeldAudioWatermarker()
    pool = StagePool(0, turn._audio_stage_client("diffusion"), watermarkers={"audio": marker}, strict_watermarking=True)
    await pool.submit_initial(REQUEST_ID, _watermarked_state(), _request())
    marker.release.clear()
    output = turn._diffusion_audio_output(REQUEST_ID, 24_000)
    processing = asyncio.create_task(pool.process_diffusion_output(output))
    try:
        assert await asyncio.to_thread(marker.entered.wait, 3)
        pool.release_binding(REQUEST_ID)
        await pool.submit_initial(REQUEST_ID, _watermarked_state(), _request())
    finally:
        marker.release.set()
    assert await asyncio.wait_for(processing, 3) is None


async def test_retired_parallel_sample_skips_reused_parent_during_watermark():
    marker = HeldAudioWatermarker()
    processor = parallel.RecordingOutputProcessor()
    pool = StagePool(0, turn._audio_stage_client("llm"), output_processor=processor, watermarkers={"audio": marker})

    async def submit(rid, n):
        request = parallel.engine_request(rid, n)
        request.sampling_params.watermarking = n == 1
        state = OrchestratorRequestState(
            request_id=rid, sampling_params_list=[request.sampling_params], final_stage_id=0
        )
        await pool.submit_initial(rid, state, request)

    await submit(parallel.PARENT_ID, 2)
    await submit("live", 1)
    live = OmniEngineCoreOutput(
        request_id="live", new_token_ids=[1], multimodal_output={"model_outputs": torch.zeros(8), "sr": 24_000}
    )
    batch = OmniEngineCoreOutputs(outputs=[parallel.stale_sample("tokens"), live], timestamp=1.0)
    marker.release.clear()
    processing = asyncio.create_task(pool.process_llm_raw_outputs(0, batch))
    try:
        assert await asyncio.to_thread(marker.entered.wait, 3)
        pool._retire_binding(parallel.PARENT_ID)
        assert parallel.SAMPLE_IDS[0] not in processor.request_states
        await submit(parallel.PARENT_ID, 2)
    finally:
        marker.release.set()
    await asyncio.wait_for(processing, 3)
    assert processor.seen == [("live", [1], None)]

    fresh = OmniEngineCoreOutput(request_id=parallel.SAMPLE_IDS[0], new_token_ids=[5])
    sibling = OmniEngineCoreOutput(request_id="live", new_token_ids=[2])
    await pool.process_llm_raw_outputs(0, OmniEngineCoreOutputs(outputs=[fresh, sibling], timestamp=2.0))
    assert processor.seen[1:] == [(parallel.SAMPLE_IDS[0], [5], None), ("live", [2], None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("swap_after", [1, 2])
async def test_parallel_samples_stay_on_the_original_client(monkeypatch, swap_after):
    original = turn.FakeStageClient(final_output=True)
    replacement = turn.FakeStageClient(final_output=True)
    processor = parallel.RecordingOutputProcessor()
    pool = StagePool(0, original, output_processor=processor)
    send = original.add_request_async

    async def swap_after_accept(*args, **kwargs):
        await send(*args, **kwargs)
        if len(original.add_request_calls) == swap_after:
            pool.clients[0] = replacement

    monkeypatch.setattr(original, "add_request_async", swap_after_accept)
    request = parallel.engine_request(parallel.PARENT_ID, 2)
    state = OrchestratorRequestState(
        request_id=parallel.PARENT_ID, sampling_params_list=[request.sampling_params], final_stage_id=0
    )
    with pytest.raises(StageUnavailableError):
        await pool.submit_initial(parallel.PARENT_ID, state, request)

    assert parallel.sent_ids(original) == list(parallel.SAMPLE_IDS[:swap_after])
    assert not replacement.add_request_calls and not replacement.abort_calls
    assert pool.get_bound_replica_id(parallel.PARENT_ID) is None
    assert not processor.request_states and not pool._pending_sends
