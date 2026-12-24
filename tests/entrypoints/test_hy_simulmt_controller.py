# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio

import pytest

from vllm_omni.entrypoints import hy_simulmt_controller
from vllm_omni.entrypoints.hy_simulmt import Admission, InferenceRequest, SessionPhase, StreamingConfig
from vllm_omni.entrypoints.hy_simulmt_controller import ControllerEvent, StreamingSessionController

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]
PCM = b"\x01\x00" * 16  # One millisecond.


class FakeBackend:
    def __init__(self):
        self.started: asyncio.Queue[InferenceRequest] = asyncio.Queue()
        self.replies = {}
        self.aborted = []
        self.abort_entered = asyncio.Event()
        self.abort_release = asyncio.Event()
        self.abort_release.set()
        self.ignore_cancel = False
        self.abort_error = False

    async def infer(self, request):
        reply = asyncio.get_running_loop().create_future()
        self.replies[request.request_id] = reply
        self.started.put_nowait(request)
        try:
            return await asyncio.shield(reply)
        except asyncio.CancelledError:
            if not self.ignore_cancel:
                raise
            return await reply

    async def cancel(self, request_id):
        self.aborted.append(request_id)
        self.abort_entered.set()
        await self.abort_release.wait()
        reply = self.replies.get(request_id)
        if reply is not None and not reply.done():
            reply.set_result("late after cancel")
        if self.abort_error:
            raise RuntimeError("abort failed")

    def reply(self, request, text="translation"):
        self.replies[request.request_id].set_result(text)

    async def take(self):
        return await asyncio.wait_for(self.started.get(), 2)


class Harness:
    def __init__(self, cap=2, reset=30_000, context=16_384):
        self.backend = FakeBackend()
        self.events: asyncio.Queue[ControllerEvent] = asyncio.Queue()
        self.now = 0.0
        self.controller = StreamingSessionController(
            StreamingConfig("zh", cadence_ms=1, reset_ms=reset, max_pending_requests=cap),
            self.backend,
            self.events.put,
            max_context_chars=context,
            clock=lambda: self.now,
        )

    async def event(self):
        return await asyncio.wait_for(self.events.get(), 2)


async def settle(controller):
    # Await actual work and its completion callback, never an elapsed-time sleep.
    worker = controller._worker
    if worker is not None:
        await asyncio.wait_for(asyncio.shield(worker), 2)
    barrier = asyncio.get_running_loop().create_future()
    asyncio.get_running_loop().call_soon(barrier.set_result, None)
    await barrier


async def test_slow_inference_coalesces_and_final_replaces_pending():
    h = Harness()
    c = h.controller
    assert c.append_pcm(PCM) is Admission.ACCEPTED
    first = await h.backend.take()
    for _ in range(1000):
        c.append_pcm(PCM)
        assert c.pending_depth <= 2
    assert c.commit() is Admission.ACCEPTED
    with pytest.raises(ValueError):
        c.append_pcm(PCM)
    h.backend.reply(first, "obsolete")
    final = await h.backend.take()
    assert final.revision.status == "final"
    assert final.pcm16 == PCM * 1001
    assert h.events.empty()
    h.backend.reply(final, "authoritative")
    event = await h.event()
    await settle(c)
    assert event.hypothesis.text == "authoritative"
    assert c.counters.coalesced == 999
    assert c.counters.stale_results == 1
    assert c.pending_depth == c.audio_bytes == 0
    assert c.context == "authoritative"
    await c.close()


async def test_final_backpressure_is_atomic_and_retryable():
    h = Harness(cap=1)
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    for finalize in (c.commit, c.end_input):
        assert finalize() is Admission.BACKPRESSURE
        assert c.audio_bytes == len(PCM)
        assert c.session.phase is SessionPhase.OPEN
    h.backend.reply(first)
    await h.event()
    await settle(c)
    assert c.end_input() is Admission.ACCEPTED
    final = await h.backend.take()
    assert final.revision.revision_id == 2
    h.backend.reply(final)
    assert (await h.event()).hypothesis.revision.status == "final"
    await settle(c)
    assert c.session.phase is SessionPhase.CLOSED
    assert c.context == ""
    assert c.end_input() is Admission.ACCEPTED
    await c.close()


@pytest.mark.parametrize("operation", ["cancel", "close"])
async def test_cancel_late_results_and_repeated_lifecycle(operation):
    h = Harness()
    c = h.controller
    h.backend.ignore_cancel = True
    h.backend.abort_release.clear()
    c.append_pcm(PCM)
    first = await h.backend.take()
    c.append_pcm(PCM)
    closing = asyncio.create_task(getattr(c, operation)())
    await h.backend.abort_entered.wait()
    assert c.audio_bytes == 0
    assert c.context == ""
    assert c.pending_depth == 1  # Abort not acknowledged, reservation retained.
    with pytest.raises(ValueError):
        c.append_pcm(PCM)
    repeated = asyncio.create_task(c.close())
    h.backend.abort_release.set()
    await asyncio.gather(closing, repeated)
    await c.cancel()
    assert h.backend.aborted == [first.request_id]
    assert h.events.empty()
    assert c.pending_depth == 0
    assert c.counters.cancelled == 2
    assert c.counters.stale_results == 1


async def test_cancel_before_inference_starts():
    h = Harness()
    h.controller.append_pcm(PCM)
    await h.controller.close()
    assert h.controller.pending_depth == 0
    assert h.events.empty()
    assert len(h.backend.aborted) == 1


async def test_cancelled_cleanup_caller_does_not_cancel_engine_abort():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    await h.backend.take()
    h.backend.abort_release.clear()
    closing = asyncio.create_task(c.close())
    await h.backend.abort_entered.wait()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    h.backend.abort_release.set()
    await c.close()
    assert c.pending_depth == 0
    assert len(h.backend.aborted) == 1


async def test_abort_failure_is_observable_and_buffers_are_cleared():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    await h.backend.take()
    h.backend.abort_error = True
    with pytest.raises(RuntimeError, match="abort failed"):
        await c.close()
    assert c.counters.cancellation_errors == 1
    assert c.audio_bytes == 0
    assert c.context == ""
    assert c.session.phase is SessionPhase.CANCELLED


async def test_out_of_order_sessions_and_unique_engine_ids():
    a, b = Harness(), Harness()
    a.controller.append_pcm(PCM)
    old = await a.backend.take()
    a.controller.commit()
    b.controller.append_pcm(PCM)
    b.controller.commit()
    bfinal = await b.backend.take()
    assert old.request_id != bfinal.request_id
    assert bfinal.revision.status == "final"
    b.backend.reply(bfinal, "B")
    assert (await b.event()).hypothesis.text == "B"
    assert a.events.empty()
    a.backend.reply(old)
    afinal = await a.backend.take()
    a.backend.reply(afinal, "A")
    assert (await a.event()).hypothesis.text == "A"
    await asyncio.gather(a.controller.close(), b.controller.close())


async def test_audio_growth_failure_cancels_session_without_dispatching_final():
    class FailingAudioBuffer(bytearray):
        def extend(self, data):
            raise MemoryError("audio buffer growth failed")

    h = Harness()
    c = h.controller
    c._audio = FailingAudioBuffer()
    try:
        with pytest.raises(MemoryError, match="audio buffer growth failed"):
            c.append_pcm(PCM)
        # On the broken path the counted but missing audio lets a final dispatch.
        if c.session.phase is SessionPhase.OPEN:
            assert c.end_input() is Admission.ACCEPTED
            request = await h.backend.take()
            pytest.fail(f"final dispatched with {len(request.pcm16)} PCM bytes")
        assert c.session.phase is SessionPhase.CANCELLED
        assert c.session.segment_samples == c.session.context_samples == c.audio_bytes == 0
        assert c.counters.errors == 1
        with pytest.raises(ValueError):
            c.end_input()
    finally:
        await c.close()
    assert h.backend.started.empty()


async def test_end_input_skips_partial_that_has_not_started():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    assert c.end_input() is Admission.ACCEPTED
    try:
        final = await h.backend.take()
        assert final.revision.status == "final"
        h.backend.reply(final, "final")
        assert (await h.event()).hypothesis.text == "final"
        await settle(c)
        assert c.session.phase is SessionPhase.CLOSED
        assert c.counters.stale_results == 1
    finally:
        await c.close()


@pytest.mark.parametrize("fail_copy", [False, True])
async def test_coalescing_releases_old_snapshot_before_allocating(monkeypatch, fail_copy):
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    running = await h.backend.take()
    c.append_pcm(PCM)
    assert c.pending_depth == 2

    def snapshot(audio):
        # Only the running request may own a snapshot at allocation time.
        assert c.pending_depth == 1
        if fail_copy:
            raise MemoryError("snapshot allocation failed")
        return bytes(audio)

    monkeypatch.setattr(hy_simulmt_controller, "bytes", snapshot, raising=False)
    try:
        if fail_copy:
            with pytest.raises(MemoryError, match="snapshot allocation failed"):
                c.commit()
            assert c.session.phase is SessionPhase.CANCELLED
            assert c.audio_bytes == 0
            assert c.pending_depth == 1
        else:
            assert c.append_pcm(PCM) is Admission.COALESCED
            assert c.pending_depth == 2
            h.backend.reply(running)
            latest = await h.backend.take()
            assert latest.pcm16 == PCM * 3
    finally:
        await c.close()


async def test_reset_boundaries_and_bounded_replacement_context():
    h = Harness(reset=4, context=6)
    c = h.controller
    for text in ("aaaa", "bbbb"):
        c.append_pcm(PCM)
        request = await h.backend.take()
        h.backend.reply(request, text)
        await h.event()
        await settle(c)
    assert c.context == "bbbb"  # Replace partial, do not append it.
    assert c.commit() is Admission.ACCEPTED
    final = await h.backend.take()
    h.backend.reply(final, "cccc")
    await h.event()
    await settle(c)
    assert c.context == "cccc"
    c.append_pcm(PCM * 2)  # Exact cumulative reset boundary: no partial.
    assert c.pending_depth == 0
    with pytest.raises(ValueError):
        c.append_pcm(PCM)
    with pytest.raises(ValueError):
        await c.reset()
    c.commit()
    final = await h.backend.take()
    h.backend.reply(final, "dddd")
    await h.event()
    await settle(c)
    assert c.session.epoch == 1
    assert c.context == ""
    await c.reset()
    await c.reset()
    assert c.session.epoch == 3
    await c.close()


async def test_partial_error_is_stale_after_commit():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    c.commit()
    h.backend.replies[first.request_id].set_exception(RuntimeError("old failure"))
    final = await h.backend.take()
    assert h.events.empty()
    h.backend.reply(final, "final")
    assert (await h.event()).hypothesis.text == "final"
    assert c.counters.errors == 0
    await c.close()


@pytest.mark.parametrize("oversize", [False, True])
async def test_backend_failure_is_explicit(oversize):
    h = Harness(context=5)
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    if oversize:
        h.backend.reply(first, "too long")
    else:
        h.backend.replies[first.request_id].set_exception(RuntimeError("failed"))
    event = await h.event()
    assert event.error
    assert event.hypothesis is None
    assert c.counters.errors == 1
    assert c.audio_bytes == 0
    with pytest.raises(ValueError):
        c.append_pcm(PCM)
    await c.close()


async def test_timing_separates_queue_and_inference():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    h.now = 2
    c.commit()
    assert c.pending_depth == 2
    h.now = 5
    h.backend.reply(first)
    final = await h.backend.take()
    h.now = 12
    h.backend.reply(final)
    event = await h.event()
    assert (event.queue_delay, event.inference_time, event.total_latency) == (3, 7, 10)
    await settle(c)
    assert c.pending_depth == 0
    assert c.counters.completed == c.counters.stale_results == 1
    assert c.counters.pending_high_water == 2
    await c.close()


async def test_empty_input_completion_requires_no_reservation():
    h = Harness(cap=1)
    c = h.controller
    with pytest.raises(ValueError, match="empty segment"):
        c.commit()
    assert c.session.phase is SessionPhase.OPEN

    assert c.end_input() is Admission.ACCEPTED
    assert c.end_input() is Admission.ACCEPTED
    assert c.session.phase is SessionPhase.CLOSED
    assert c.pending_depth == c.counters.pending_high_water == c.counters.accepted == 0
    assert h.backend.started.empty()
    await c.close()


async def test_output_backpressure_retains_reservation():
    h = Harness(cap=1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def emit(event):
        entered.set()
        await release.wait()

    c = StreamingSessionController(h.controller.session.config, h.backend, emit)
    c.append_pcm(PCM)
    request = await h.backend.take()
    h.backend.reply(request)
    await entered.wait()
    assert c.pending_depth == 1
    assert c.commit() is Admission.BACKPRESSURE
    release.set()
    await settle(c)
    await c.close()


@pytest.mark.parametrize("pcm", [b"", b"x", PCM * 3, "abcd", [0, 0]])
async def test_rejected_audio_is_atomic(pcm):
    h = Harness(reset=2)
    c = h.controller
    with pytest.raises(ValueError):
        c.append_pcm(pcm)
    assert c.audio_bytes == c.session.segment_samples == c.session.context_samples == 0
    assert c.end_input() is Admission.ACCEPTED
    await c.close()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"max_context_chars": 0}, "max_context_chars"),
        ({"max_context_chars": True}, "max_context_chars"),
        ({"max_context_chars": 2.0}, "max_context_chars"),
        ({"worker_join_timeout_s": -1.0}, "worker_join_timeout_s"),
        ({"worker_join_timeout_s": float("nan")}, "worker_join_timeout_s"),
        ({"worker_join_timeout_s": float("inf")}, "worker_join_timeout_s"),
    ],
)
async def test_invalid_controller_config(options, message):
    h = Harness()
    with pytest.raises(ValueError, match=message):
        StreamingSessionController(h.controller.session.config, h.backend, h.events.put, **options)


async def test_backpressured_partial_still_accepts_audio_for_final():
    h = Harness(cap=1)
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    try:
        assert c.append_pcm(PCM) is Admission.BACKPRESSURE
        assert c.audio_bytes == 2 * len(PCM)
        assert c.pending_depth == c.counters.backpressured == 1
        assert h.backend.started.empty()
        h.backend.reply(first)
        await h.event()
        await settle(c)
        assert c.end_input() is Admission.ACCEPTED
        final = await h.backend.take()
        assert final.revision.status == "final"
        assert final.pcm16 == PCM * 2
    finally:
        await c.close()


async def test_final_delivery_remains_a_barrier():
    h = Harness()
    entered, release = asyncio.Event(), asyncio.Event()

    async def emit(event):
        entered.set()
        await release.wait()

    c = StreamingSessionController(h.controller.session.config, h.backend, emit)
    c.append_pcm(PCM)
    c.commit()
    final = await h.backend.take()
    assert final.revision.status == "final"
    h.backend.reply(final)
    await entered.wait()
    for action in (lambda: c.append_pcm(PCM), c.commit, c.end_input):
        with pytest.raises(ValueError):
            action()
    with pytest.raises(ValueError):
        await c.reset()
    assert c.session.phase is SessionPhase.FINALIZING
    release.set()
    await settle(c)
    assert c.session.phase is SessionPhase.OPEN
    await c.close()


@pytest.mark.parametrize("end_input", [False, True])
async def test_failed_final_never_becomes_success(end_input):
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    (c.end_input if end_input else c.commit)()
    h.backend.reply(first)
    final = await h.backend.take()
    h.backend.replies[final.request_id].set_exception(RuntimeError("final failed"))
    event = await h.event()
    await settle(c)
    assert event.error == "final failed"
    assert event.hypothesis is None
    assert c.session.phase is SessionPhase.CANCELLED
    assert c.counters.completed == 0
    await c.close()


async def test_backend_cancelled_error_is_reported():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    first = await h.backend.take()
    h.backend.replies[first.request_id].cancel()
    assert (await h.event()).error == "backend inference was cancelled"
    assert c.session.phase is SessionPhase.CANCELLED
    await c.close()


async def test_abort_reservation_survives_cooperative_task_exit():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    await h.backend.take()
    h.backend.abort_release.clear()
    closing = asyncio.create_task(c.close())
    await h.backend.abort_entered.wait()
    # Let the cancelled infer task's done callback run before abort acknowledgement.
    barrier = asyncio.get_running_loop().create_future()
    asyncio.get_running_loop().call_soon(barrier.set_result, None)
    await barrier
    assert c.pending_depth == 1
    h.backend.abort_release.set()
    await closing
    assert c.pending_depth == 0


async def test_emit_failure_terminates_session(caplog):
    h = Harness()

    async def emit(event):
        raise RuntimeError("transport failed")

    c = StreamingSessionController(h.controller.session.config, h.backend, emit)
    c.append_pcm(PCM)
    first = await h.backend.take()
    h.backend.reply(first)
    with pytest.raises(RuntimeError, match="transport failed"):
        await settle(c)
    assert c.session.phase is SessionPhase.CANCELLED
    assert c.counters.errors == 1
    assert "session worker failed" in caplog.text
    await c.close()


async def test_cancelled_emitter_does_not_strand_final():
    h = Harness()

    async def emit(event):
        raise asyncio.CancelledError

    c = StreamingSessionController(h.controller.session.config, h.backend, emit)
    c.append_pcm(PCM)
    c.commit()
    final = await h.backend.take()
    assert final.revision.status == "final"
    h.backend.reply(final)
    with pytest.raises(asyncio.CancelledError):
        await settle(c)
    assert c.session.phase is SessionPhase.CANCELLED
    assert c.audio_bytes == 0
    await c.close()


async def test_long_session_bounds_context_and_resets_epoch():
    h = Harness(reset=3, context=6)
    c = h.controller
    for segment in range(100):
        c.append_pcm(PCM)
        c.commit()
        request = await h.backend.take()
        assert request.revision.status == "final"
        assert len(request.context) <= 6
        assert request.revision.segment_id == segment
        h.backend.reply(request, "final")
        await h.event()
        await settle(c)
        assert len(c.context) <= 6
        assert c.audio_bytes == c.pending_depth == 0
    assert c.session.epoch == 33
    await c.close()


@pytest.mark.parametrize("finalize", [False, True])
async def test_revision_revalidated_after_output_lock(finalize):
    h = Harness()
    entered, release = asyncio.Event(), asyncio.Event()
    delivered: list[ControllerEvent] = []

    async def emit(event):
        entered.set()
        await release.wait()
        if c.session.is_current(event.request.revision):
            delivered.append(event)

    c = StreamingSessionController(h.controller.session.config, h.backend, emit)
    c.append_pcm(PCM)
    first = await h.backend.take()
    h.backend.reply(first, "obsolete")
    await entered.wait()
    assert c.session.is_current(first.revision)
    if finalize:
        c.commit()
    else:
        c.append_pcm(PCM)
    release.set()
    newer = await h.backend.take()
    assert [event.hypothesis.text for event in delivered] == ([] if finalize else ["obsolete"])
    assert c.context == ("" if finalize else "obsolete")
    h.backend.reply(newer, "current")
    await settle(c)
    assert [event.hypothesis.text for event in delivered] == (["current"] if finalize else ["obsolete", "current"])
    assert c.counters.stale_results == int(finalize)
    await c.close()


async def test_sustained_slow_backend_publishes_progress():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    for index in range(20):
        running = await h.backend.take()
        for _ in range(5):
            c.append_pcm(PCM)
        h.backend.reply(running, f"partial {index}")
        event = await h.event()
        assert event.hypothesis.text == f"partial {index}"
        assert event.hypothesis.revision.status == "partial"
        assert c.pending_depth <= 2
    assert c.counters.completed == 20
    assert c.counters.stale_results == 0
    await c.close()


async def test_inference_error_aborts_engine_before_forgetting_request():
    h = Harness()
    c = h.controller
    c.append_pcm(PCM)
    request = await h.backend.take()
    h.backend.replies[request.request_id].set_exception(RuntimeError("stream failed"))
    assert (await h.event()).error == "stream failed"
    await settle(c)
    await c.close()
    assert h.backend.aborted == [request.request_id]
    assert c.counters.cancelled == 1


async def test_inference_error_and_disconnect_share_engine_abort():
    h = Harness()
    c = h.controller
    h.backend.abort_release.clear()
    c.append_pcm(PCM)
    request = await h.backend.take()
    h.backend.replies[request.request_id].set_exception(RuntimeError("stream failed"))
    await h.backend.abort_entered.wait()
    closing = asyncio.create_task(c.close())
    h.backend.abort_release.set()
    await closing
    assert h.backend.aborted == [request.request_id]
    assert c.pending_depth == 0


async def test_inference_error_preserves_failed_abort_for_later_close():
    h = Harness()
    c = h.controller
    h.backend.abort_error = True
    c.append_pcm(PCM)
    request = await h.backend.take()
    h.backend.replies[request.request_id].set_exception(RuntimeError("stream failed"))
    event = await h.event()
    assert "engine cleanup failed: abort failed" in event.error
    await settle(c)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="abort failed"):
            await c.close()
    assert h.backend.aborted == [request.request_id]
    assert c.counters.cancellation_errors == 1


@pytest.mark.parametrize("abort_fails", [False, True])
@pytest.mark.parametrize("late_error", [False, True])
async def test_unresponsive_worker_does_not_hide_cleanup_outcome(abort_fails, late_error):
    class Backend:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def infer(self, request):
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                await self.release.wait()
            if late_error:
                raise RuntimeError("late inference failure")
            return "late result"

        async def cancel(self, request_id):
            if abort_fails:
                raise RuntimeError("engine abort failed")
            # Engine release succeeded, but its local waiter still hangs.

    backend = Backend()

    async def emit(event):
        pytest.fail("cancelled inference must not publish")

    c = StreamingSessionController(StreamingConfig("zh", cadence_ms=1), backend, emit, worker_join_timeout_s=0)
    c.append_pcm(PCM)
    await backend.started.wait()
    worker = c._worker
    try:
        with pytest.raises(RuntimeError if abort_fails else TimeoutError):
            await asyncio.wait_for(c.close(), 2)
        assert c.pending_depth == 1  # Failed worker remains tracked, never reusable.
        assert c.session.phase is SessionPhase.CANCELLED
        assert c.audio_bytes == 0
    finally:
        backend.release.set()
        await worker
        await settle(c)
    assert c.pending_depth == 0


async def test_cancelled_abort_hook_reports_original_inference_error():
    h = Harness()

    class Backend:
        async def infer(self, request):
            raise RuntimeError("inference failed")

        async def cancel(self, request_id):
            raise asyncio.CancelledError

    c = StreamingSessionController(h.controller.session.config, Backend(), h.events.put)
    c.append_pcm(PCM)
    event = await h.event()
    assert event.error == "inference failed; engine cleanup was cancelled"
    await settle(c)
    with pytest.raises(asyncio.CancelledError):
        await c.close()
    assert c.counters.cancellation_errors == 1
