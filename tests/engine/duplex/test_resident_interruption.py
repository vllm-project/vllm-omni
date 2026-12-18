# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Cancellation closes a native reply in order, retaining its resident request."""

import asyncio
import time
from dataclasses import replace

import pybase64 as base64
import pytest
import torch

from tests.engine.duplex.test_deadline_pacing_scheduler import FakeClock, _install_fake_clock
from tests.engine.duplex.test_minicpmo_input_clock import _speak_segment_end
from tests.engine.duplex.test_session_runner import (
    append_audio,
    close_harness,
    find,
    open_harness,
    tts_output,
    types,
)
from tests.engine.duplex.test_session_runner_minicpmo_thinker_only import (
    CHUNK_EOS,
    LISTEN,
    SPEAK,
    TURN_EOS,
    A,
    B,
    _stage0,
    _thinker_only_plugin,
)
from tests.engine.duplex.test_silence_input_priority import schedule_silence
from tests.engine.test_duplex_orchestrator import (
    SESSION_ID,
    _append_audio,
    _build,
    _close,
    _drain_events,
    _open,
    _settle,
    _stage0_request_id,
    _submit,
)
from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import _residual_unit_decided
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import (
    DuplexConfigError,
    DuplexSessionConfig,
    resolve_silence_continuation_max_lead_units,
)
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.engine.duplex.session.append_task import AppendAttempt
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _plugin(thinker_only: bool) -> MiniCPMO45DuplexPlugin:
    plugin = _thinker_only_plugin()
    if not thinker_only:
        plugin.configure_pipeline(MINICPMO_4_5_PIPELINE)
    return plugin


@pytest.fixture
async def h(request):
    """Own the runner and release any blocked submit before teardown."""
    options = getattr(request, "param", {})
    harness = await open_harness(
        plugin=_plugin(options.get("thinker_only", False)),
        stage_count=options.get("stages", 2),
        extra_body={"silence_continuation": False, **options.get("extra_body", {})},
    )
    try:
        yield harness
    finally:
        if harness.port.submit_gate is not None:
            harness.port.submit_gate.set()
        await close_harness(harness)


def _control(request_id, tokens=(LISTEN,)):
    output = _stage0(request_id, list(tokens), "", stop=True)
    output.multimodal_output[INTERRUPTION_KEY] = True
    return output


def _capped_reply(request_id):
    output = _stage0(request_id, [SPEAK, A, B, TURN_EOS], "嗯，好的", stop=True)
    output.outputs[0].finish_reason = "length"
    output.outputs[0].stop_reason = None
    return output


def _expired_silent_tail_deadline(h, monkeypatch):
    last_audio = time.monotonic() - 2.0
    h.runner.model_state.last_native_submit_monotonic = last_audio
    monkeypatch.setattr(h.runner, "_last_buffered_pcm_at", last_audio, raising=False)


@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize("tail", ["silence", "negative_zero", "after_barge_in", "quiet_pcm", "voiced", "force_listen"])
async def test_continue_with_an_idle_digital_silence_tail(h, monkeypatch, tail):
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()), stage_id=2)
    if tail == "after_barge_in":
        original = h.session.active_response_id
        events = await h.run(commands.BargeIn())
        assert find(events, "response.done").status == "cancelled"
        await h.deliver_and_settle(_control(h.stage0_request_id()), stage_id=0, segment_finished=True, model_turn_id=0)
        await h.run(append_audio())
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=48000, text="new answer", turn_id=1), stage_id=2
        )
        assert h.session.active_response_id not in (None, original)
    value = {"quiet_pcm": 0.001, "negative_zero": -0.0}.get(tail, 0.0)
    packet = append_audio(samples=4800, value=value, is_speech=tail == "voiced")
    if tail == "force_listen":
        packet = replace(packet, hints={"force_listen": True})
    await h.run(packet)
    _expired_silent_tail_deadline(h, monkeypatch)
    before = len(h.port.submissions)
    response_id = h.session.active_response_id
    should_pad = tail in ("silence", "negative_zero", "after_barge_in")
    assert await schedule_silence(h) is should_pad
    await h.settle()
    assert h.session.active_response_id == response_id
    assert h.session.epoch == 0
    if should_pad:
        assert len(h.port.submissions) == before + 1
        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        assert payload["sample_rate_hz"] == 16000
        assert payload["format"] == "pcm_f32le"
        assert base64.b64decode(payload["audio"]) == packet.audio + bytes(64_000 - len(packet.audio))
        assert h.session.pending_input_bytes == 0
    else:
        assert len(h.port.submissions) == before
        assert h.session.pending_input_bytes == len(packet.audio)


@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize("clear_at", ["never", "idle", "append"])
async def test_silence_tail_wait_starts_a_new_continuation_period(h, monkeypatch, clear_at):
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()), stage_id=2)
    await h.run(append_audio(samples=4800, value=0.0, is_speech=False))
    runner = h.runner
    state = runner.model_state
    clock = FakeClock(start=100.98)
    sleep = asyncio.sleep
    cleared = []

    def clear_tail():
        assert h.session.pending_input_bytes == 19_200
        runner._on_clear_input()
        cleared.append(clock.value)

    async def during_wait(delay):
        if clear_at == "idle" and clock.value > 101.0 and not cleared:
            clear_tail()
        await sleep(delay)

    if clear_at == "append":
        original = AppendAttempt._run

        async def clear_before_append(attempt, predecessor):
            if not cleared:
                clear_tail()
            return await original(attempt, predecessor)

        monkeypatch.setattr(AppendAttempt, "_run", clear_before_append)

    _install_fake_clock(monkeypatch, clock=clock, real_sleep=during_wait)
    state.last_native_submit_monotonic = 100.0
    state.silence_deadline_monotonic = 101.0
    runner._last_buffered_pcm_at = 100.95

    before = len(h.port.submissions)
    assert await schedule_silence(h) is (clear_at != "append")
    if clear_at == "append":
        await h.settle()
    assert await runner.tasks.append_tail
    assert cleared == ([] if clear_at == "never" else [pytest.approx(101.95)])
    tail_submitted_at = state.last_native_submit_monotonic
    assert len(h.port.submissions) == before + 1
    if clear_at == "append":
        assert tail_submitted_at >= cleared[0]
    else:
        assert tail_submitted_at == pytest.approx(101.95)
    assert h.session.pending_input_bytes == 0

    assert await schedule_silence(h)
    assert await runner.tasks.append_tail
    assert state.last_native_submit_monotonic == pytest.approx(tail_submitted_at + 1.0)


@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize("hold_input", [False, True], ids=["buffered", "queued"])
async def test_rearm_silence_after_first_short_zero_packet(h, monkeypatch, hold_input):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(tts_output(request_id), stage_id=2)
    runner = h.runner
    response_id = h.session.active_response_id
    assert response_id and not runner.model_state.audio_buffer.has_pending()
    _expired_silent_tail_deadline(h, monkeypatch)

    entered, release = asyncio.Event(), asyncio.Event()
    input_entered, input_release = asyncio.Event(), asyncio.Event()
    append_run = AppendAttempt._run
    append_audio_command = runner._on_append_audio

    async def hold_silence(attempt, predecessor):
        if attempt.ctx.model_state.pending_silence_task is asyncio.current_task() and not entered.is_set():
            entered.set()
            await release.wait()
        return await append_run(attempt, predecessor)

    async def hold_client_input(event, *, release_queued_input=None):
        if hold_input:
            input_entered.set()
            await input_release.wait()
        await append_audio_command(event, release_queued_input=release_queued_input)

    async def wait_for_client_input():
        while runner._pending_input_appends:
            await asyncio.sleep(0)

    monkeypatch.setattr(AppendAttempt, "_run", hold_silence)
    monkeypatch.setattr(runner, "_on_append_audio", hold_client_input)
    before = len(h.port.submissions)
    continuation = asyncio.create_task(
        runner.model.maybe_continue_response(expected_epoch=h.session.epoch, expected_response_id=response_id)
    )
    tail = append_audio(samples=4800, value=0.0, is_speech=False)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        skipped_unit = runner.model_state.pending_silence_task
        assert skipped_unit is not None
        h.submit(tail)
        if hold_input:
            await asyncio.wait_for(input_entered.wait(), 2)
        else:
            await asyncio.wait_for(wait_for_client_input(), 2)
        release.set()
        await asyncio.wait_for(skipped_unit, 2)
        await asyncio.wait_for(continuation, 2)
        assert len(h.port.submissions) == before
        assert runner.model_state.continuation_units == 0
    finally:
        release.set()
        input_release.set()
        await continuation

    await h.settle()
    assert h.session.active_response_id == response_id
    assert len(h.port.submissions) == before + 1
    assert runner.model_state.continuation_units == 1
    assert h.session.pending_input_bytes == 0
    payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert base64.b64decode(payload["audio"]) == bytes(64_000)
    events = await h.deliver_and_settle(tts_output(request_id, tts_is_last_chunk=True, turn_end=True), stage_id=2)
    done = find(events, "response.done")
    assert done.response_id == response_id and done.status == "completed"


@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize("remaining_units", [1, 2])
async def test_overlapping_silence_checks_use_the_accepted_budget(h, remaining_units):
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()), stage_id=2)
    response_id = h.session.active_response_id
    assert response_id is not None
    runner = h.runner
    state = runner.model_state
    limit = runner.model._AUTO_RESPONSE_MAX_CONTINUATION_UNITS
    state.continuation_owner_id = f"response:{response_id}"
    state.continuation_units = limit - remaining_units
    state.last_native_submit_monotonic = time.monotonic() - 2.0
    before = len(h.port.submissions)
    h.port.submit_gate = asyncio.Event()

    def continue_reply():
        return runner.model.maybe_continue_response(expected_epoch=h.session.epoch, expected_response_id=response_id)

    first = asyncio.create_task(continue_reply())
    second = None
    try:
        await asyncio.wait_for(h.port.submit_started.wait(), 2)
        second = asyncio.create_task(continue_reply())
        await asyncio.sleep(0)
        assert not second.done()
    finally:
        h.port.submit_gate.set()
        await asyncio.wait_for(first, 3)
        if second is not None:
            await asyncio.wait_for(second, 3)

    events = await h.settle()
    submitted = h.port.submissions[before:]
    assert len(submitted) == remaining_units
    payload = submitted[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert payload["force_listen"] is True
    if remaining_units == 1:
        done = find(events, "response.done")
        assert done.response_id == response_id and done.status == "incomplete"
        assert state.continuation_units == 0
    else:
        assert h.session.active_response_id == response_id
        assert state.continuation_units == limit


@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize(
    "arrival", ["full_frame", "queued_full_frame", "partial_speech", "partial_silence", "clear", "clear_stage_progress"]
)
async def test_client_input_supersedes_an_unsubmitted_silence_tail(h, monkeypatch, arrival):
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()), stage_id=2)
    tail = append_audio(samples=4800, value=0.0, is_speech=False)
    await h.run(tail)
    _expired_silent_tail_deadline(h, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    queued, client_release = asyncio.Event(), asyncio.Event()
    original = AppendAttempt._run

    async def held(attempt, predecessor):
        if attempt.ctx.model_state.pending_silence_task is asyncio.current_task():
            entered.set()
            await release.wait()
        return await original(attempt, predecessor)

    monkeypatch.setattr(AppendAttempt, "_run", held)
    before = len(h.port.submissions)
    response_id = h.session.active_response_id

    def submitted_audio():
        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        return base64.b64decode(payload["audio"])

    async def wait_for_client_input():
        while h.runner._pending_input_appends:
            await asyncio.sleep(0)

    if arrival == "queued_full_frame":
        append = h.runner._on_append_audio

        async def hold_client_append(*args, **kwargs):
            await append(*args, **kwargs)
            queued.set()
            await client_release.wait()

        monkeypatch.setattr(h.runner, "_on_append_audio", hold_client_append)

    continuation = asyncio.create_task(schedule_silence(h))
    progress_continuation = None
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if arrival in ("clear", "clear_stage_progress"):
            if arrival == "clear_stage_progress":
                progress_continuation = asyncio.create_task(
                    h.runner.model.maybe_continue_response(
                        expected_epoch=h.session.epoch, expected_response_id=response_id
                    )
                )
                await asyncio.sleep(0)
                assert not progress_continuation.done()
            h.submit(commands.ClearInput())
            await h.settle(timeout_s=0.1)
            assert h.session.pending_input_bytes == 0
        else:
            samples = 11200 if arrival in ("full_frame", "queued_full_frame") else 1600
            is_speech = arrival != "partial_silence"
            audio = append_audio(samples=samples, value=0.05 if is_speech else 0.0, is_speech=is_speech)
            h.submit(audio)
            if arrival == "queued_full_frame":
                await asyncio.wait_for(queued.wait(), 2)
                assert h.runner._pending_input_appends == 1
                release.set()
                assert not await continuation
                assert h.runner._deferred_silence is None
            else:
                await asyncio.wait_for(wait_for_client_input(), 2)
    finally:
        release.set()
        client_release.set()
        assert not await continuation
        if progress_continuation is not None:
            await asyncio.wait_for(progress_continuation, 2)
    await h.settle()
    assert h.session.active_response_id == response_id
    if arrival in ("full_frame", "queued_full_frame"):
        assert len(h.port.submissions) == before + 1
        assert submitted_audio() == tail.audio + audio.audio
        assert h.session.pending_input_bytes == 0
    elif arrival == "partial_speech":
        assert len(h.port.submissions) == before
        assert h.session.pending_input_bytes == len(tail.audio) + len(audio.audio)
    else:
        assert len(h.port.submissions) == before + 1
        assert submitted_audio() == bytes(64_000)
        assert h.session.pending_input_bytes == 0


@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
async def test_switching_to_manual_mode_during_silence_tail_wait_keeps_audio(h):
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()), stage_id=2)
    tail = append_audio(samples=4800, value=0.0, is_speech=False)
    await h.run(tail)
    h.runner.model_state.last_native_submit_monotonic = time.monotonic() - 2.0
    h.runner._last_buffered_pcm_at = time.monotonic()
    before = len(h.port.submissions)
    continuation = asyncio.create_task(schedule_silence(h))
    await asyncio.sleep(0)
    assert not continuation.done()
    await h.run(commands.UpdateSession(patch={"extra_body": {"auto_response": False}}))
    assert not h.runner._session_auto_responds()
    assert not await asyncio.wait_for(continuation, 2)
    assert len(h.port.submissions) == before
    assert h.session.pending_input_bytes == len(tail.audio)


@pytest.mark.asyncio
async def test_interrupt_does_not_cancel_an_inflight_append(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    events = await h.deliver_and_settle(tts_output(request_id, tts_is_last_chunk=True))
    response_id = find(events, "response.created").response_id
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
    h.port.submit_gate = asyncio.Event()
    h.submit(append_audio())
    await asyncio.wait_for(h.port.submit_started.wait(), 2)
    h.submit(commands.CancelResponse())
    await h.settle(timeout_s=0.1)
    assert h.runner.run.interruption_pending
    assert not h.port.aborts and not h.port.cleanups
    h.port.submit_gate.set()
    await h.settle()
    payloads = [
        submission.prompt["model_intermediate_buffer"]["duplex"]["payload"] for submission in h.port.submissions
    ]
    assert len(payloads) == 3
    assert payloads[1]["type"] == "audio"
    assert payloads[2][INTERRUPTION_KEY] is True
    assert payloads[2]["rollback_after_seq"] == 1
    assert not h.port.aborts and not h.port.cleanups


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_predecessor", [False, True])
async def test_failed_interruption_submission_allows_the_next_reply(h, mocker, fail_predecessor):
    release = asyncio.Event()
    started = asyncio.Event()
    try:
        await h.run(append_audio())
        await h.deliver_and_settle(tts_output(h.stage0_request_id()))
        original = h.runner.model.append_runtime_input

        async def reject_once(*args, **kwargs):
            started.set()
            await release.wait()
            raise DuplexInputCapacityError("Capacity exhausted", code="test_capacity")

        mocked = mocker.patch.object(h.runner.model, "append_runtime_input", side_effect=reject_once)
        if fail_predecessor:
            h.submit(append_audio())
            await asyncio.wait_for(started.wait(), 2)
        h.submit(commands.CancelResponse())
        await h.settle(timeout_s=0.1)
        assert h.runner.run.interruption_pending
        h.submit(commands.AppendText(text="Queued behind the rejected control"))
        release.set()
        failure_events = await h.settle()
        mocked.side_effect = original
        assert not h.runner.closing
        assert not h.runner.run.interruption_pending
        assert h.session.epoch == 1
        assert find(failure_events, "input_audio_buffer.cleared").epoch == 1

        await h.run(append_audio())
        events = await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), text="recovered", epoch=h.session.epoch, turn_id=h.session.turn_id)
        )
        assert "response.created" in types(events)
        assert "response.output_audio.delta" in types(events)
        assert find(events, "response.output_audio_transcript.delta").delta == "recovered"
    finally:
        release.set()


@pytest.mark.asyncio
async def test_cancelled_control_task_does_not_cancel_the_replacement_epoch(h):
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()))
    h.port.submit_gate = asyncio.Event()
    h.submit(commands.CancelResponse())
    await asyncio.wait_for(h.port.submit_started.wait(), 2)
    h.submit(commands.CancelInput())
    events = await h.settle()
    assert h.session.epoch == 1
    assert not h.runner.run.interruption_pending
    assert types(events).count("input_audio_buffer.cleared") == 1
    h.port.submit_gate.set()
    await h.run(append_audio())
    events = await h.deliver_and_settle(tts_output(h.stage0_request_id(), epoch=h.session.epoch))
    assert "response.output_audio.delta" in types(events)
    assert h.session.epoch == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_cancelled_audio_cannot_consume_next_turn_text(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    # Cancellation may precede the first transcript, while codec output
    # from the interrupted turn is still in flight.
    await h.run(commands.BargeIn())
    events = await h.deliver_and_settle(tts_output(request_id, text=""), stage_id=2)
    assert "response.output_audio.delta" not in types(events)
    control = _control(request_id)
    await h.deliver_and_settle(control, stage_id=0, segment_finished=True, model_turn_id=0)
    await h.run(commands.AppendText(text="New question"))
    events = await h.deliver_and_settle(tts_output(request_id, samples=0, text="new answer", turn_id=1), stage_id=2)
    assert "response.output_audio.delta" not in types(events)
    events += await h.deliver_and_settle(
        tts_output(request_id, samples=48000, text="new answer", turn_id=1), stage_id=2
    )
    assert types(events).count("response.output_audio_transcript.delta") == 1
    assert find(events, "response.output_audio_transcript.delta").delta == "new answer"
    assert "response.output_audio.delta" in types(events)
    assert not h.port.aborts and not h.port.cleanups


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("clear_input", [False, True])
async def test_barge_in_retains_partial_input_until_explicit_clear(h, clear_input):
    h.runner.plugin._tokenizers.clear()  # Audio-only serving can run without an orchestrator tokenizer.
    await h.run(append_audio())
    request_id = h.port.submissions[0].context.request_id
    await h.run(append_audio(samples=4000))  # 250 ms, below the native unit size.
    await h.run(commands.BargeIn())
    assert h.session.epoch == 0
    assert len(h.port.submissions) == 2  # First unit, then interruption control.
    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    assert h.session.turn_id == 1 and not h.runner.run.interruption_pending
    if clear_input:
        await h.run(commands.ClearInput())
    await h.run(append_audio(samples=12000))  # Another 750 ms.
    if clear_input:
        assert len(h.port.submissions) == 2
        await h.run(append_audio(samples=4000))
    assert len(h.port.submissions) == 3
    assert all(submission.context.request_id == request_id for submission in h.port.submissions)
    payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert len(base64.b64decode(payload["audio"])) == 16000 * 4
    assert not h.port.aborts and not h.port.cleanups


@pytest.mark.asyncio
@pytest.mark.parametrize("old_tail", [[TURN_EOS, CHUNK_EOS], [CHUNK_EOS, LISTEN]])
@pytest.mark.parametrize("h", [{"thinker_only": True, "stages": 1}], indirect=True)
async def test_control_uses_producer_turn_when_snapshot_includes_cancelled_units(h, old_tail):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_stage0(request_id, [SPEAK, A], "嗯，", stop=False), stage_id=0)
    await h.run(commands.CancelResponse())
    # The cancelled unit ended naturally before the control. A cumulative
    # snapshot may deliver both boundaries at once; only the control's
    # producer identity owns the transition out of suppression.
    control = _control(request_id, [SPEAK, A, *old_tail, LISTEN])
    await h.deliver_and_settle(control, stage_id=0, segment_finished=True, model_turn_id=0)
    assert h.session.turn_id == 1
    assert not h.runner.run.interruption_pending


@pytest.mark.parametrize("h", [{"thinker_only": True, "stages": 1}, {"stages": 3}], indirect=True)
@pytest.mark.parametrize("control_confirmed", [False, True])
async def test_only_new_text_response_after_interrupt_gets_a_user_turn(h, control_confirmed):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.run(commands.BargeIn())
    if control_confirmed:
        await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)

    for text, forced in (("context", True), ("new question", False), ("continuation", False)):
        await h.run(commands.AppendText(text=text, force_listen=forced))
        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        framed = text == "new question"
        assert bool(payload.get("text_before_unit")) is framed
        expected = f"\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n" if framed else text
        tokenizer = next(iter(h.runner.plugin._tokenizers.values()))
        assert payload["text_token_ids"] == tokenizer.encode(expected, add_special_tokens=False)
    assert not h.port.aborts and all(s.context.request_id == request_id for s in h.port.submissions)


@pytest.mark.parametrize("early_listen_step", [True, False])
@pytest.mark.parametrize("capped_at_turn_eos", [True, False])
async def test_cancelled_thinker_length_stop_preserves_the_followup(capped_at_turn_eos, early_listen_step):
    orchestrator, clients, rpc, output_q = _build(stages=1, plugin=_plugin(True))
    buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    try:
        await _open(orchestrator, rpc, output_buffer=buffer, extra_body={"silence_continuation": False})
        await _submit(orchestrator, _append_audio())
        request_id = _stage0_request_id()
        state = orchestrator.request_states[request_id]
        session = orchestrator.session_manager.get(SESSION_ID)
        bridge = state.streaming.bridge_states["duplex"]

        async def deliver(output, *, finished=True):
            output.is_segment_finished = finished
            await orchestrator._intercept_stage_output(0, 0, output, state, None, None)
            await _settle(orchestrator)
            return await _drain_events(buffer, output_q)

        await deliver(_stage0(request_id, [SPEAK, A], "嗯，", stop=False), finished=False)
        await _submit(orchestrator, commands.CancelResponse())
        cancelled = find(await _drain_events(buffer, output_q), "response.done")
        assert cancelled.status == "cancelled"
        await _submit(orchestrator, commands.AppendText(text="New question"))
        followup = await _drain_events(buffer, output_q)
        new_id = find(followup, "response.created").response_id
        assert new_id != cancelled.response_id

        capped = _capped_reply(request_id)
        if not capped_at_turn_eos:
            capped.outputs[0].token_ids.pop()
        late = await deliver(capped)
        tokens = [*capped.outputs[0].token_ids, LISTEN]
        control = _control(request_id, tokens)
        control.outputs[0].cumulative_token_ids = tokens
        control.outputs[0].token_ids = [LISTEN]
        # A streaming step can already contain LISTEN before the segment stop.
        if early_listen_step:
            late += await deliver(control, finished=False)
            assert bridge["model_turn_id"] == session.turn_id == 0
        late += await deliver(control)
        assert not {"error", "response.done", "response.output_text.delta"}.intersection(types(late))
        assert bridge["model_turn_id"] == session.turn_id == 1
        assert session.active_response_id == new_id

        reply = _stage0(request_id, [*tokens, SPEAK, B, TURN_EOS, CHUNK_EOS], "好的", stop=True)
        reply.multimodal_output["duplex_text_input"] = True
        followup += await deliver(reply)
        assert types(followup).count("response.created") == types(followup).count("response.done") == 1
        delta = find(followup, "response.output_text.delta")
        done = find(followup, "response.done")
        assert delta.response_id == done.response_id == new_id
        assert delta.delta == "好的" and done.status == "completed"
        assert orchestrator.request_states[request_id] is state
        assert all(not client.abort_calls for client in clients)
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.asyncio
async def test_overlap_barge_in_queues_control_before_user_audio(h):
    await h.run(commands.UpdateSession(patch={"overlap_policy": "barge_in_on_speech", "overlap_short_ack_ms": 0}))
    await h.run(append_audio())
    await h.deliver_and_settle(tts_output(h.stage0_request_id()))
    events = await h.run(append_audio(is_speech=True))
    assert find(events, "response.done").status == "cancelled"
    assert h.session.epoch == 0
    assert not h.port.aborts and not h.port.cleanups
    payloads = [
        submission.prompt["model_intermediate_buffer"]["duplex"]["payload"] for submission in h.port.submissions
    ]
    assert [payload["type"] for payload in payloads] == ["audio", "text", "audio"]
    assert payloads[1][INTERRUPTION_KEY] is True
    await h.run(commands.BargeIn())
    assert len(h.port.submissions) == 4
    assert h.runner.run.pending_interruptions == 2
    for turn in (0, 1):
        control = _control(h.stage0_request_id())
        await h.deliver_and_settle(control, stage_id=0, segment_finished=True, model_turn_id=turn)
        assert h.runner.run.pending_interruptions == 1 - turn
    assert h.session.turn_id == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h", [{"stages": 3, "extra_body": {"clock": "input", "silence_continuation": True}}], indirect=True
)
async def test_input_clock_keeps_submitted_units_and_control_adds_no_input_duration(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    h.deliver(_speak_segment_end(request_id), stage_id=0, segment_finished=True)
    h.deliver(_stage0(request_id, [], "", stop=False), stage_id=1, segment_finished=True)
    await h.deliver_and_settle(tts_output(request_id), stage_id=2)
    assert "input_audio_buffer.processed" not in types(h.events)
    await h.run(commands.CancelResponse())
    await h.run(append_audio())
    control = _control(request_id)
    await h.deliver_and_settle(control, stage_id=0, segment_finished=True, model_turn_id=0)
    # Even discarded old output completes the work owed to its input.
    await h.deliver_and_settle(tts_output(request_id, tts_is_last_chunk=True), stage_id=2)
    h.deliver(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    h.deliver(_stage0(request_id, [], "", stop=False), stage_id=1, segment_finished=True)
    await h.deliver_and_settle(tts_output(request_id, samples=48000, turn_id=1, tts_is_last_chunk=True), stage_id=2)
    acks = [event for event in h.events if event.type == "input_audio_buffer.processed"]
    assert [(ack.input_index, ack.units) for ack in acks] == [
        (1, ({"end_ms": 1000, "decision": "speak"},)),
        (2, ({"end_ms": 1000, "decision": "listen"}, {"end_ms": 2000, "decision": "speak"})),
    ]
    assert h.session.epoch == 0
    assert not h.port.aborts and not h.port.cleanups


@pytest.mark.parametrize(
    "thinker_only,cancel",
    [
        (False, commands.CancelResponse()),
        (False, commands.BargeIn()),
        (False, commands.ClearOutputAudio()),
        (True, commands.CancelResponse()),
    ],
)
async def test_cancel_keeps_request_and_filters_output_through_orchestrator(thinker_only, cancel):
    final_stage = 0 if thinker_only else 1
    orchestrator, clients, rpc, output_q = _build(stages=final_stage + 1, plugin=_plugin(thinker_only))
    buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    try:
        await _open(orchestrator, rpc, output_buffer=buffer, extra_body={"silence_continuation": False})
        await _submit(orchestrator, _append_audio())
        request_id = _stage0_request_id()
        state = orchestrator.request_states[request_id]
        session = orchestrator.session_manager.get(SESSION_ID)
        bridge = state.streaming.bridge_states["duplex"]

        async def deliver(output, stage_id=final_stage):
            output.is_segment_finished = True
            await orchestrator._intercept_stage_output(stage_id, 0, output, state, None, None)
            await _settle(orchestrator)
            return await _drain_events(buffer, output_q)

        old_tokens = [SPEAK, A, CHUNK_EOS]
        await deliver(_stage0(request_id, old_tokens, "嗯，", stop=True) if thinker_only else tts_output(request_id))
        old_response = session.active_response_id
        assert old_response is not None
        await _submit(orchestrator, cancel)
        assert find(await _drain_events(buffer, output_q), "response.done").status == "cancelled"
        assert session.epoch == 0 and session.active_request_id == request_id
        assert bridge["model_turn_id"] == 0  # Enqueuing the control cannot advance the producer.
        submitted = clients[0].add_request_calls[-1][0]
        control = submitted.model_intermediate_buffer["duplex"]
        assert submitted.request_id == request_id and control["seq"] == 2
        assert control["payload"][INTERRUPTION_KEY] and control["payload"]["force_listen"]
        assert control["payload"]["type"] == "text"
        late = await deliver(tts_output(request_id, text="late"))
        assert not {
            "response.created",
            "response.output_audio_transcript.delta",
            "response.output_audio.delta",
        }.intersection(types(late))
        await deliver(_control(request_id, [*old_tokens, LISTEN] if thinker_only else [LISTEN]), stage_id=0)
        assert bridge["model_turn_id"] == session.turn_id == 1
        if not thinker_only:
            assert "response.created" not in types(await deliver(tts_output(request_id, turn_end=True)))
        await _submit(orchestrator, _append_audio())
        assert orchestrator.request_states[request_id] is state
        assert clients[0].add_request_calls[-1][0].model_intermediate_buffer["duplex"]["seq"] == 3
        reply = (
            _stage0(request_id, [*old_tokens, LISTEN, SPEAK, A, CHUNK_EOS], "嗯，", stop=True)
            if thinker_only
            else tts_output(request_id, samples=48000, turn_id=1)
        )
        assert "response.created" in types(await deliver(reply))
        assert session.active_response_id != old_response
        assert all(not client.abort_calls for client in clients)
        await _close(orchestrator, rpc)
        assert clients[0].abort_calls == [[request_id]]
    finally:
        await orchestrator.session_manager.shutdown()


@pytest.mark.parametrize(
    "h", [{"thinker_only": True, "stages": 1}, {"stages": 3}], indirect=True, ids=["text", "cancelled"]
)
async def test_repeated_clear_after_a_drained_reply_without_pcm(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    if h.runner.plugin.data_plane.thinker_only:
        events = await h.deliver_and_settle(
            _stage0(request_id, [SPEAK, A, TURN_EOS, LISTEN], "嗯，", stop=True),
            stage_id=0,
            segment_finished=True,
            model_turn_id=0,
        )
        assert find(events, "response.done").status == "completed"
    else:
        await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        await h.deliver_and_settle(tts_output(request_id), stage_id=2)
        events = await h.run(commands.CancelResponse())
        assert find(events, "response.done").status == "cancelled"
        await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)

    response_id = find(events, "response.done").response_id
    assert h.session.playback.sent_ms == h.session.playback.generated_ms == 0
    submissions = len(h.port.submissions)
    turn_id = h.session.turn_id
    for _ in range(2):
        cleared = await h.run(commands.ClearOutputAudio())
        assert types(cleared) == ["output_audio_buffer.cleared"] and cleared[0].response_id == response_id
        assert not h.runner.run.interruption_pending
        assert h.session.turn_id == turn_id
        assert len(h.port.submissions) == submissions


@pytest.mark.parametrize("h", [{"thinker_only": True, "stages": 1}], indirect=True)
@pytest.mark.parametrize("next_input", ["none", "submitted", "output_queued"])
async def test_clear_after_failed_thinker_reply(h, next_input):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_stage0(request_id, [SPEAK, A], "嗯，", stop=False), stage_id=0, model_turn_id=0)
    if next_input != "none":
        await h.run(append_audio())
    events = await h.deliver_and_settle(_capped_reply(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    failed = find(events, "response.done")
    assert failed.status == "failed"
    submissions = len(h.port.submissions)
    h.submit(commands.ClearOutputAudio())
    if next_input == "output_queued":
        # Stage 0 has produced the next input's output, but the session
        # mailbox must process the client's clear before delivering it.
        tokens = [SPEAK, A, B, TURN_EOS, SPEAK, B, TURN_EOS, CHUNK_EOS]
        h.deliver(_stage0(request_id, tokens, "好的", stop=True), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.settle()
    assert types(events) == ["output_audio_buffer.cleared"] and events[0].response_id == failed.response_id
    assert h.runner.run.interruption_pending is (next_input != "none")
    assert len(h.port.submissions) == submissions + int(next_input != "none")
    if next_input == "none":
        events = await h.run(commands.ClearOutputAudio())
        assert types(events) == ["output_audio_buffer.cleared"] and events[0].response_id == failed.response_id
        assert len(h.port.submissions) == submissions


@pytest.mark.parametrize("h", [{"thinker_only": True, "stages": 1}, {"stages": 3}], indirect=True)
@pytest.mark.parametrize("after_reply", [False, True])
async def test_clear_after_passive_listen(h, after_reply):
    request_id = h.stage0_request_id()
    tokens = []
    response_id = None
    if after_reply:
        await h.run(append_audio())
        tokens = [SPEAK, A, TURN_EOS, CHUNK_EOS]
        events = await h.deliver_and_settle(
            _stage0(request_id, tokens, "嗯，", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
        )
        if not h.runner.plugin.data_plane.thinker_only:
            events = await h.deliver_and_settle(tts_output(request_id, turn_end=True), stage_id=2)
        response_id = find(events, "response.done").response_id
        await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))

    await h.run(append_audio())
    turn_id = h.session.turn_id
    await h.deliver_and_settle(
        _stage0(request_id, [*tokens, LISTEN], "", stop=True),
        stage_id=0,
        segment_finished=True,
        model_turn_id=turn_id,
    )
    submissions = len(h.port.submissions)
    for _ in range(2):
        cleared = await h.run(commands.ClearOutputAudio())
        assert types(cleared) == ["output_audio_buffer.cleared"] and cleared[0].response_id == response_id
        assert h.session.turn_id == turn_id and not h.runner.run.interruption_pending
        assert len(h.port.submissions) == submissions


@pytest.mark.parametrize("input_first", [False, True])
async def test_clear_observes_mailbox_input_order(h, input_first):
    await h.run(append_audio())
    await h.deliver_and_settle(
        _stage0(h.stage0_request_id(), [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
    )
    clear, append = commands.ClearOutputAudio(), append_audio()
    before = len(h.port.submissions)
    for command in (append, clear) if input_first else (clear, append):
        h.submit(command)
    assert types(await h.settle()).count("output_audio_buffer.cleared") == 1
    assert h.runner.run.interruption_pending is input_first
    assert len(h.port.submissions) == before + 1 + int(input_first)


@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_clear_precedes_a_queued_passive_listen(h):
    await h.run(append_audio())
    count = len(h.port.submissions)
    h.submit(commands.ClearOutputAudio())
    h.deliver(_stage0(h.stage0_request_id(), [LISTEN], "", stop=True), stage_id=0, segment_finished=True)
    assert types(await h.settle()) == ["output_audio_buffer.cleared"]
    assert h.runner.run.interruption_pending and len(h.port.submissions) == count + 1


@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_passive_listen_does_not_hide_pending_tts(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.run(append_audio())
    await h.deliver_and_settle(
        _stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
    )
    count = len(h.port.submissions)
    assert types(await h.run(commands.ClearOutputAudio())) == ["output_audio_buffer.cleared"]
    assert h.runner.run.interruption_pending and len(h.port.submissions) == count + 1


@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("last_chunk", [True, False])
async def test_retired_turn_releases_audio_and_terminal_text_flushes_once(h, last_chunk):
    request_id = h.stage0_request_id()
    samples = 0
    for turn_id in range(4):
        await h.run(append_audio())
        samples += 24000
        events = await h.deliver_and_settle(
            tts_output(request_id, samples=samples, text="", turn_id=turn_id), stage_id=2
        )
        assert "response.output_audio.delta" not in types(events)
        turn_state = h.runner.plugin.data_plane._requests[request_id].turns[turn_id]
        assert turn_state.pending_audio_without_text

        text = "answer" if turn_id % 2 else ""
        # A turn boundary may also bring the last piece of the waveform.
        if turn_id >= 2:
            samples += 12000
        terminal = tts_output(
            request_id, samples=samples, text=text, turn_end=True, turn_id=turn_id, tts_is_last_chunk=last_chunk
        )
        events = await h.deliver_and_settle(terminal, stage_id=2)
        assert h.session.turn_id == turn_id + 1
        assert not turn_state.pending_audio_without_text
        if text:
            done = find(events, "response.done")
            assert done.status == "completed"
            transcript = [event for event in events if event.type == "response.output_audio_transcript.delta"]
            assert "".join(event.delta for event in transcript) == text
            assert all(event.response_id == done.response_id for event in transcript)
            packets = [event for event in events if event.type == "response.output_audio.delta"]
            assert packets and all(packet.response_id == done.response_id for packet in packets)
            assert [packet.delta for packet in packets] == (
                ["wav-24000", "wav-12000"] if turn_id >= 2 else ["wav-24000"]
            )
            await h.run(commands.AckPlayback(response_id=done.response_id, played_ms=1500 if turn_id >= 2 else 1000))
        else:
            assert "response.created" not in types(events) and "response.output_audio.delta" not in types(events)
        replay = await h.deliver_and_settle(terminal, stage_id=2)
        assert not {"response.output_audio.delta", "response.done"}.intersection(types(replay))


@pytest.mark.parametrize("pending", ["none", "queued", "completed", "awaiting-tts"])
async def test_clear_only_interrupts_undrained_input(h, pending):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    if pending != "none":
        await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        await h.deliver_and_settle(tts_output(request_id))
        await h.run(append_audio())
        if pending != "queued":
            await h.deliver_and_settle(
                _speak_segment_end(request_id),
                stage_id=0,
                segment_finished=True,
                model_turn_id=int(pending == "awaiting-tts"),
            )
    events = await h.deliver_and_settle(tts_output(request_id, turn_end=True))
    response_id = find(events, "response.done").response_id
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
    count = len(h.port.submissions)
    events = await h.run(commands.ClearOutputAudio())
    assert types(events) == ["output_audio_buffer.cleared"] and events[0].response_id == response_id
    needs_control = pending in {"queued", "awaiting-tts"}
    assert h.runner.run.interruption_pending is needs_control
    assert len(h.port.submissions) == count + int(needs_control)
    if pending == "none":
        await h.run(append_audio())
        assert h.session.active_response_id is None
        await h.run(commands.ClearOutputAudio())
        assert h.runner.run.interruption_pending
        assert h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"][INTERRUPTION_KEY]


@pytest.mark.parametrize(
    "input_kind,interruptions,submit_inflight",
    [
        ("append", 1, True),
        ("text", 1, False),
        ("commit", 1, False),
        ("commit", 1, True),
        ("commit", 2, False),
        ("commit", 2, True),
    ],
)
async def test_followup_keeps_response_across_control_completion(h, input_kind, interruptions, submit_inflight):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(tts_output(request_id))
    await h.run(commands.CancelResponse())
    for _ in range(1, interruptions):
        await h.run(commands.BargeIn())
    assert h.runner.run.pending_interruptions == interruptions
    start = len(h.events)
    if input_kind == "commit":
        await h.run(append_audio(samples=3200, is_speech=True))
        command = commands.Commit(create_response=True)
    else:
        command = commands.AppendText(text="New question") if input_kind == "text" else append_audio()
    if submit_inflight:
        h.port.submit_gate = asyncio.Event()
        h.port.submit_started.clear()
        h.submit(command)
        await asyncio.wait_for(h.port.submit_started.wait(), 2)
        await h.settle(timeout_s=0.1)
    else:
        await h.run(command)
    precreated = h.session.active_response_id
    assert (precreated is not None) is (input_kind != "append")
    if precreated is not None:
        assert find(h.events[start:], "response.created").response_id == precreated
    for turn in range(interruptions):
        events = await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=turn)
        assert "response.done" not in types(events)
    if submit_inflight:
        h.port.submit_gate.set()
        await h.settle()
    assert h.session.input_seq == interruptions + 2 and not h.runner.closing
    assert h.runner.run.submitted_unit_ledger[-1].turn_id == interruptions
    if input_kind == "commit":
        final = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
        assert final["final"] is True and final["payload"]["_native_explicit_reply"] is True
        committed = find(h.events[start:], "input_audio_buffer.committed")
        processed = await h.deliver_and_settle(
            _speak_segment_end(request_id),
            stage_id=0,
            model_turn_id=interruptions,
            segment_finished=True,
            segment_output_metadata={
                "meta.duplex_input_item_id_utf8": torch.tensor(list(committed.item_id.encode()), dtype=torch.uint8)
            },
        )
        ack = find(processed, "duplex.input.processed").to_realtime()["event"]
        assert (ack["model_turn_id"], ack["response_id"]) == (interruptions, precreated)
    events = await h.deliver_and_settle(tts_output(request_id, samples=48000, text="new answer", turn_id=interruptions))
    response_id = find(events, "response.output_audio.delta").response_id
    assert precreated is None or response_id == precreated
    assert find(events, "response.output_audio_transcript.delta").delta == "new answer"
    assert h.session.active_response_turn_id == interruptions
    await h.deliver_and_settle(
        tts_output(request_id, samples=48000, text="new answer", turn_id=interruptions, turn_end=True)
    )
    followup = h.events[start:]
    assert types(followup).count("response.created") == types(followup).count("response.done") == 1
    done = find(followup, "response.done")
    assert done.response_id == response_id and done.status == "completed"
    assert h.session.epoch == 0 and not h.port.aborts and not h.port.cleanups


@pytest.mark.parametrize("h", [{"thinker_only": True, "stages": 1}], indirect=True)
async def test_committed_reply_matches_processing_ack_after_interruption(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    prefix = [SPEAK, A]
    await h.deliver_and_settle(_stage0(request_id, prefix, "嗯，", stop=False), stage_id=0)
    await h.run(commands.CancelResponse())
    start = len(h.events)
    await h.run(append_audio(samples=3200, is_speech=True))
    events = await h.run(commands.Commit(create_response=True))
    committed = find(events, "input_audio_buffer.committed")
    assert committed.details["processing_required"] is True
    created = find(events, "response.created")
    response_id = created.response_id
    assert "model_turn_id" not in created.to_realtime()["response"]["metadata"]["duplex_event"]

    prefix.append(LISTEN)
    await h.deliver_and_settle(_control(request_id, prefix), stage_id=0, segment_finished=True, model_turn_id=0)
    assert h.session.active_response_id == response_id and h.session.active_response_turn_id == 1
    tokens = [*prefix, SPEAK, B, TURN_EOS, CHUNK_EOS]
    events = await h.deliver_and_settle(
        _stage0(request_id, tokens, "好的", stop=True),
        stage_id=0,
        segment_finished=True,
        model_turn_id=1,
        segment_token_ids=tokens[-1:],
        segment_output_metadata={
            "meta.duplex_input_item_id_utf8": torch.tensor(list(committed.item_id.encode()), dtype=torch.uint8)
        },
    )
    ack = find(events, "duplex.input.processed").to_realtime()["event"]
    assert ack["model_listen"] is False and ack["model_turn_id"] == 1
    done = find(events, "response.done")
    assert done.status == "completed" and done.response_id == response_id
    wire = [event.to_realtime() for event in h.events[start:]]
    done_at = next(index for index, event in enumerate(wire) if event["type"] == "response.done")
    assert not _residual_unit_decided(wire[:done_at], 0)
    assert _residual_unit_decided(wire[: done_at + 1], 0)
    assert ack["response_id"] == response_id


async def test_text_queued_during_interruption_can_be_cancelled(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(tts_output(request_id))
    await h.run(commands.CancelResponse())
    response_id = find(await h.run(commands.AppendText(text="New question")), "response.created").response_id
    cancelled = find(await h.run(commands.CancelResponse()), "response.done")
    assert cancelled.response_id == response_id and cancelled.status == "cancelled"
    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(tts_output(request_id, samples=48000, text="answer", turn_id=1))
    assert not {"response.created", "response.output_audio.delta"}.intersection(types(events))
    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    assert h.session.active_response_id is None and not h.runner.run.interruption_pending
    assert not h.port.aborts and not h.port.cleanups


def test_silence_lead_config_accepts_false_and_rejects_true_and_negative_limits():
    key = "silence_continuation_max_lead_units"
    config = DuplexSessionConfig.from_event({"session": {"extra_body": {key: False}}})
    assert resolve_silence_continuation_max_lead_units(config.extra_body) == 0
    for value in (True, -1):
        with pytest.raises(DuplexConfigError) as error:
            DuplexSessionConfig.from_event({"session": {"extra_body": {key: value}}})
        assert error.value.code == "invalid_silence_continuation_max_lead_units"


async def _append_partial_during_playback_resume(h, monkeypatch, ack, arrival):
    paused = asyncio.get_running_loop().create_future()
    resume = asyncio.Event()
    real_sleep = asyncio.sleep

    async def pause():
        paused.set_result(asyncio.current_task())
        await resume.wait()

    if arrival == "before_append":
        original = AppendAttempt._run

        async def hold_append(attempt, predecessor):
            if not paused.done():
                await pause()
            return await original(attempt, predecessor)

        monkeypatch.setattr(AppendAttempt, "_run", hold_append)
    else:

        async def hold_idle_wait(delay):
            if delay > 0.1 and not paused.done():
                await pause()
            else:
                await real_sleep(delay)

        monkeypatch.setattr(asyncio, "sleep", hold_idle_wait)

    h.submit(ack)
    try:
        task = await asyncio.wait_for(paused, 2)
        if arrival in ("queued", "competing"):
            append = h.runner._on_append_audio

            async def wait_for_resume(*args, **kwargs):
                await asyncio.shield(task)
                await append(*args, **kwargs)

            monkeypatch.setattr(h.runner, "_on_append_audio", wait_for_resume)
        h.submit(append_audio(samples=1600, value=0.001, is_speech=False))
        if arrival in ("queued", "competing"):
            assert h.runner._pending_input_appends == 1
            if arrival == "competing":
                await h.runner.model.maybe_continue_response(
                    expected_epoch=h.session.epoch, expected_response_id=h.session.active_response_id
                )
        else:
            while h.runner._pending_input_appends:
                await real_sleep(0)
    finally:
        resume.set()
    await asyncio.wait_for(task, 2)
    await h.settle()
    assert h.session.pending_input_bytes == 22_400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 1}}],
    indirect=True,
)
@pytest.mark.parametrize(
    "partial_input", ["none", "speech", "silence", "late_audio", "queued", "before_append", "competing"]
)
async def test_silence_continuation_pauses_at_playback_lead_limit_and_resumes_on_ack(
    h, mocker, monkeypatch, partial_input
):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    assert len(h.port.submissions) == 1

    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="first ", tts_is_last_chunk=True),
        stage_id=2,
    )
    response_id = find(events, "response.created").response_id
    assert len(h.port.submissions) == 1
    assert h.runner._deferred_silence is not None
    assert h.runner._deferred_silence.playback_backpressured is True

    if partial_input == "speech":
        await h.run(append_audio(samples=4000))
    elif partial_input != "none":
        await h.run(append_audio(samples=4000, value=0.0, is_speech=False))
        if partial_input in ("silence", "before_append"):
            _expired_silent_tail_deadline(h, monkeypatch)
        assert len(h.port.submissions) == 1
        assert h.session.pending_input_bytes == 16_000
    ack = commands.AckPlayback(response_id=response_id, played_ms=1000)
    late = partial_input in ("late_audio", "queued", "before_append", "competing")
    if late:
        await _append_partial_during_playback_resume(h, monkeypatch, ack, partial_input)
    else:
        await h.run(ack)
    if partial_input == "speech" or late:
        assert len(h.port.submissions) == 1
        await h.run(commands.ClearInput())
    await h.settle()
    assert len(h.port.submissions) == 2
    duplex_env = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
    assert duplex_env.get("silence_continuation") is True
    assert h.runner._deferred_silence is None
    assert h.session.playback.played_ms == h.session.playback.sent_ms == 1000
    assert h.session.pending_input_bytes == 0
    assert h.runner.model.silence_continuation_playback_backpressured()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 2}}],
    indirect=True,
)
async def test_interrupt_attaches_playback_ack_rollback_seq_and_updates_unit_ledger(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="one ", tts_is_last_chunk=True),
        stage_id=2,
    )
    response_id = find(events, "response.created").response_id
    assert len(h.port.submissions) == 2
    assert h.port.submissions[1].prompt["model_intermediate_buffer"]["duplex"].get("silence_continuation") is True

    await h.deliver_and_settle(
        tts_output(request_id, samples=48000, text="one two ", tts_is_last_chunk=True),
        stage_id=2,
    )
    assert len(h.port.submissions) == 2

    await h.run(append_audio(is_speech=True))
    assert len(h.port.submissions) == 3
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))

    await h.run(commands.CancelResponse())
    assert len(h.port.submissions) == 4
    control_payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert control_payload[INTERRUPTION_KEY] is True
    assert control_payload["rollback_after_seq"] == 1

    assert not h.runner.run.submitted_unit_ledger


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 1}}],
    indirect=True,
)
async def test_playback_deferred_silence_resumes_on_session_update_cap_relaxation(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="first ", tts_is_last_chunk=True),
        stage_id=2,
    )
    assert len(h.port.submissions) == 1
    assert h.runner._deferred_silence is not None
    assert h.runner._deferred_silence.playback_backpressured is True

    await h.run(commands.UpdateSession(patch={"extra_body": {"silence_continuation_max_lead_units": 0}}))
    await h.settle()
    assert len(h.port.submissions) == 2
    assert h.runner._deferred_silence is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True}}],
    indirect=True,
)
async def test_post_end_of_turn_playing_interrupt_and_turn2_ack_latch_roll_back_unplayed_tail(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="one ", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    resp1 = find(events, "response.created").response_id
    assert len(h.port.submissions) == 2

    await h.deliver_and_settle(
        tts_output(request_id, samples=48000, text="one two.", tts_is_last_chunk=True, turn_end=True, turn_id=0),
        stage_id=2,
    )
    assert h.session.active_response_id is None
    assert h.session.turn_id == 1

    await h.run(commands.AckPlayback(response_id=resp1, played_ms=1000))
    await h.run(commands.BargeIn())
    assert len(h.port.submissions) == 3
    ctrl1 = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl1[INTERRUPTION_KEY] is True
    assert ctrl1["rollback_after_seq"] == 1
    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=1)

    assert h.session.playback_ack_received is True
    await h.run(append_audio())
    await h.deliver_and_settle(
        tts_output(request_id, samples=72000, text="turn2 ", tts_is_last_chunk=True, turn_id=2),
        stage_id=2,
    )
    await h.run(commands.CancelResponse())
    ctrl2 = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl2[INTERRUPTION_KEY] is True
    assert ctrl2["rollback_after_seq"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize(
    "signal_turn,cutoff,expected_seq,interrupt",
    [
        (False, 0, 0, commands.ClearOutputAudio),
        (False, 1000, 1, commands.BargeIn),
        (True, 0, 0, commands.BargeIn),
        (True, 1000, 1, commands.ClearOutputAudio),
    ],
)
async def test_hard_truncate_after_response_done_retains_rollback_boundary(
    h, interrupt, cutoff, expected_seq, signal_turn
):
    await h.run(append_audio())
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    for samples, text, ended in [(24000, "one ", False), (48000, "one two.", True)]:
        await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        events = await h.deliver_and_settle(
            tts_output(request_id, samples=samples, text=text, tts_is_last_chunk=True, turn_end=ended, turn_id=0),
            stage_id=2,
        )
    response_id = find(events, "response.done").response_id
    item_id = f"item_{response_id}"
    if signal_turn:
        invalid = await h.run(
            commands.SignalTurn(event="conversation.item.truncate", signal_payload={"item_id": item_id}, event_id="bad")
        )
        assert find(invalid, "error").related_event_id == "bad"
        command = commands.SignalTurn(
            event="conversation.item.truncate", signal_payload={"item_id": item_id, "audio_end_ms": cutoff}
        )
    else:
        command = commands.TruncateItem(item_id=item_id, audio_end_ms=cutoff)
    stopped = await h.run(command)
    assert types(stopped) == ["conversation.item.truncated", "playback.acknowledged"]
    assert h.session.playback.sent_ms == 0
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=2000))
    interrupted = await h.run(interrupt())
    if interrupt is commands.ClearOutputAudio:
        assert find(interrupted, "output_audio_buffer.cleared").response_id == response_id
    assert len(h.port.submissions) == 3
    payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert payload["rollback_after_seq"] == expected_seq
    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    await h.run(commands.ClearOutputAudio())
    assert len(h.port.submissions) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_final_ack_then_hard_truncate_reaches_evicted_playback_boundaries(h):
    count = 132
    for i in range(1, count + 1):
        h.submit(append_audio())
        await h.settle(idle_s=0)
        request_id = h.stage0_request_id()
        h.deliver(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        await h.settle(idle_s=0)
        h.deliver(
            tts_output(
                request_id, samples=i * 240, text="x " * i, tts_is_last_chunk=True, turn_end=i == count, turn_id=0
            ),
            stage_id=2,
        )
        events = await h.settle(idle_s=0)
        if i == 1:
            response_id = find(events, "response.created").response_id
        h.submit(commands.AckPlayback(response_id=response_id, played_ms=i * 10))
        await h.settle(idle_s=0)
    assert find(events, "response.done").response_id == response_id
    assert h.runner.run.submitted_unit_ledger[0].seq == 5
    assert h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["playback_rollback_floor_seq"] == 0
    for cutoff, expected in [(30, 3), (11, 2), (10, 1), (0, 0)]:
        stopped = await h.run(commands.TruncateItem(item_id=f"item_{response_id}", audio_end_ms=cutoff))
        assert "error" not in types(stopped)
        snapshot = h.runner.model.capture_interruption_playback_snapshot()
        assert h.runner.model.resolve_interruption_rollback_seq(snapshot) == expected
    await h.run(commands.BargeIn())
    assert h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]["rollback_after_seq"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize("ledger_pressure", [False, True])
async def test_heard_unit_then_synthetic_listen_is_rolled_back(h, mocker, ledger_pressure):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="heard", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=1000))
    await h.run(commands.UpdateSession(patch={"extra_body": {"silence_continuation": False}}))
    await h.deliver_and_settle(
        _stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
    )
    unit = h.runner.run.submitted_unit_ledger[1]
    assert unit.silence_continuation and unit.stage0_decided == "listen"
    if ledger_pressure:
        for _ in range(260):
            h.submit(append_audio(is_speech=False))
        await h.settle()
        for _ in range(260):
            h.deliver(_stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0)
        await h.settle()
        ledger = h.runner.run.submitted_unit_ledger
        assert len(ledger) == 128 and ledger[-1].seq == 262
        assert all(unit.stage0_decided == "listen" for unit in ledger)
        first_live = ledger[0].seq
        await h.run(append_audio(is_speech=False))
        duplex = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
        assert duplex["playback_rollback_floor_seq"] == 0
        gaps = [
            (start, stop)
            for sub in h.port.submissions
            for start, stop in sub.prompt["model_intermediate_buffer"]["duplex"].get(
                "playback_rollback_idle_ranges", []
            )
        ]
        assert [seq for start, stop in gaps for seq in range(start, stop)] == list(range(3, first_live))
    await h.run(commands.CancelResponse())
    payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert payload["rollback_after_seq"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [
        {
            "thinker_only": True,
            "stages": 1,
            "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 1},
        }
    ],
    indirect=True,
)
async def test_thinker_only_text_deployment_skips_audio_backpressure_and_tail_rollback(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(
        _stage0(request_id, [SPEAK, A, CHUNK_EOS], "hello ", stop=True),
        stage_id=0,
        segment_finished=True,
    )
    assert len(h.port.submissions) == 2

    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl[INTERRUPTION_KEY] is True
    assert "rollback_after_seq" not in ctrl


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 1}}],
    indirect=True,
)
async def test_pipelined_stage0_speak_then_fast_listen_and_completed_turn_listen_keep_ledger_aligned(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()

    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.run(append_audio(is_speech=False))
    await h.deliver_and_settle(
        _stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
    )

    await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="hello", tts_is_last_chunk=True, turn_end=True, turn_id=0),
        stage_id=2,
    )
    ledger = h.runner.run.submitted_unit_ledger
    assert [(u.seq, u.stage0_decided, u.audio_start_ms, u.audio_completed) for u in ledger] == [
        (1, "speak", 0, True),
        (2, "listen", None, False),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_interrupt_before_first_tts_chunk_rolls_back_speaking_unit_preceding_listen(h):
    await h.run(append_audio())
    await h.run(append_audio(is_speech=False))
    request_id = h.stage0_request_id()

    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.deliver_and_settle(
        _stage0(request_id, [LISTEN], "", stop=True),
        stage_id=0,
        segment_finished=True,
        model_turn_id=0,
    )
    ledger = h.runner.run.submitted_unit_ledger
    assert [(u.seq, u.stage0_decided) for u in ledger] == [
        (1, "speak"),
        (2, "listen"),
    ]

    await h.run(commands.AckPlayback(played_ms=0))
    await h.run(commands.BargeIn())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl[INTERRUPTION_KEY] is True
    assert ctrl["rollback_after_seq"] == 0
    assert not h.runner.run.submitted_unit_ledger


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 2}}],
    indirect=True,
)
@pytest.mark.parametrize("later_heard", [False, True])
async def test_rollback_only_removes_the_unheard_suffix_after_zero_pcm(h, mocker, later_heard):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="one ", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    response_id = find(events, "response.created").response_id
    assert len(h.port.submissions) == 2

    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.deliver_and_settle(
        tts_output(request_id, samples=0, text="", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    unit2 = next(u for u in h.runner.run.submitted_unit_ledger if u.seq == 2)
    assert unit2.audio_completed is True
    assert unit2.audio_start_ms is None

    if later_heard:
        await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        await h.deliver_and_settle(
            tts_output(request_id, samples=48000, text="one three ", tts_is_last_chunk=True),
            stage_id=2,
        )
        await h.run(commands.AckPlayback(response_id=response_id, played_ms=1100))
        assert len(h.port.submissions) == 4

    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl[INTERRUPTION_KEY] is True
    assert ctrl["rollback_after_seq"] == (3 if later_heard else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("followup_heard", [False, True])
async def test_second_interruption_uses_only_the_followup_playback(h, followup_heard):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(tts_output(request_id, tts_is_last_chunk=not followup_heard), stage_id=2)
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=500))
    await h.run(commands.CancelResponse())
    assert "rollback_after_seq" not in h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]

    await h.run(commands.AppendText(text="New question"))
    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=48000, text="new", tts_is_last_chunk=True, turn_id=1), stage_id=2
    )
    if followup_heard:
        response_id = find(events, "response.output_audio.delta").response_id
        await h.run(commands.AckPlayback(response_id=response_id, played_ms=100))
        await h.run(append_audio())
    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl["rollback_after_seq"] == (3 if followup_heard else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 1}}],
    indirect=True,
)
async def test_empty_text_unit_does_not_consume_the_continuation_audio(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(commands.AppendText(text="Say it now."))
    request_id = h.stage0_request_id()
    empty = _stage0(request_id, [CHUNK_EOS], "", stop=True)
    empty.multimodal_output["duplex_text_input"] = True
    await h.deliver_and_settle(
        empty,
        stage_id=0,
        segment_finished=True,
        model_turn_id=0,
        segment_token_ids=[CHUNK_EOS],
        segment_output_metadata=empty.multimodal_output,
    )
    assert len(h.port.submissions) == 2
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.deliver_and_settle(tts_output(request_id, tts_is_last_chunk=True), stage_id=2)
    assert len(h.port.submissions) == 2
    await h.run(commands.AckPlayback(response_id=h.session.active_response_id, played_ms=1000))
    assert len(h.port.submissions) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("mode", ["single_pending", "single_decided", "two_early_tts"])
async def test_early_pcm_before_stage0_decisions_preserves_only_heard_prefix(h, mode):
    await h.run(append_audio())
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    events = await h.deliver_and_settle(tts_output(request_id, tts_is_last_chunk=True), stage_id=2)
    if mode == "two_early_tts":
        await h.deliver_and_settle(tts_output(request_id, samples=48000, tts_is_last_chunk=True), stage_id=2)
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=100))
    if mode != "two_early_tts":
        await h.run(append_audio())
    if mode == "single_decided":
        await h.deliver_and_settle(
            _stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
        )
        await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        first, second, _ = h.runner.run.submitted_unit_ledger
        assert (first.stage0_decided, first.audio_start_ms) == ("listen", None)
        assert (second.stage0_decided, second.audio_start_ms, second.audio_completed) == ("speak", 0, True)

    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl["rollback_after_seq"] == (1 if mode == "two_early_tts" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("tts_first", [False, True])
async def test_unit_ledger_keeps_stage0_decisions_in_order_past_4096_units(h, tts_first):
    model = h.runner.model
    for seq in range(1, 4098):
        model._record_submitted_unit(epoch=h.session.epoch, seq=seq, turn_id=0, silence_continuation=False)
    ledger = h.runner.run.submitted_unit_ledger
    first, second = ledger[:2]
    model._record_unit_listened({}, model_turn_id=0)
    progress = dict(turn_id=0, previous_sent_ms=0, mark_duration_ms=10, segment_ended=True, has_audio=True)
    if tts_first:
        model._record_unit_audio_progress(**progress)
    model.record_unit_stage0_forwarded(epoch=h.session.epoch, model_turn_id=0)
    if not tts_first:
        assert ledger[0] is second and not second.audio_completed
        model._record_unit_audio_progress(**progress)
    assert (first.seq, first.stage0_decided) == (1, "listen")
    assert (second.seq, second.stage0_decided, second.audio_start_ms, second.audio_completed) == (2, "speak", 0, True)
    assert (ledger[0].seq, ledger[0].stage0_decided) == (3, None)
    assert len(ledger) == 4095


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_unit_ledger_retains_unacknowledged_boundary_past_128_units(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="unheard ", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    response_id = find(events, "response.created").response_id
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=0))

    for _ in range(130):
        await h.run(append_audio(is_speech=True))
    assert h.runner.run.submitted_unit_ledger[0].seq == 1

    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl[INTERRUPTION_KEY] is True
    assert ctrl["rollback_after_seq"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_listen_during_initial_submit_preserves_heard_unit(h):
    h.port.submit_gate = asyncio.Event()
    h.submit(append_audio())
    await asyncio.wait_for(h.port.submit_started.wait(), 2)
    request_id = h.stage0_request_id()
    h.deliver(_stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.settle(timeout_s=0.05)
    h.port.submit_gate.set()
    await h.settle()
    await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="heard", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=1000))
    await h.run(append_audio())
    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl["rollback_after_seq"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_input", [False, True])
async def test_rejected_submit_removes_provisional_pcm_fence(h, mocker, prior_input):
    if prior_input:
        await h.run(append_audio())
    model = h.runner.model

    async def reject_with_early_pcm(submission):
        for start_ms in (0, 1000):
            model._record_unit_audio_progress(
                turn_id=0,
                previous_sent_ms=start_ms,
                mark_duration_ms=start_ms + 1000,
                segment_ended=True,
                has_audio=True,
            )
        raise DuplexInputCapacityError("input exceeds capacity")

    rejected = mocker.patch.object(h.port, "submit", side_effect=reject_with_early_pcm)
    with pytest.raises(DuplexInputCapacityError, match="input exceeds capacity"):
        await model._append_via_data_plane(
            {"type": "text", "text": "test input"},
            final=False,
            operation_id=None,
            expected_epoch=h.session.epoch,
            input_audio_part=None,
        )
    mocker.stop(rejected)
    assert [u.seq for u in h.runner.run.submitted_unit_ledger] == ([1] if prior_input else [])
    assert [s.through_seq for s in model._pending_tts] == ([1] if prior_input else [])
    await h.run(append_audio())
    if prior_input:
        model.record_unit_stage0_forwarded(epoch=h.session.epoch, model_turn_id=0)
        assert h.runner.run.submitted_unit_ledger[0].audio_completed
    model.record_unit_stage0_forwarded(epoch=h.session.epoch, model_turn_id=0)
    assert h.runner.run.submitted_unit_ledger[-1].audio_start_ms is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 2}}],
    indirect=True,
)
async def test_interrupt_rolls_back_inflight_append_resolved_in_wire_order(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)

    h.port.submit_gate = asyncio.Event()
    h.port.submit_started.clear()
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="one ", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    response_id = find(events, "response.created").response_id
    await asyncio.wait_for(h.port.submit_started.wait(), 2)
    assert [u.seq for u in h.runner.run.submitted_unit_ledger] == [1, 2]

    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
    h.submit(commands.CancelResponse())
    await h.settle(timeout_s=0.05)

    h.port.submit_gate.set()
    await h.settle()
    assert len(h.port.submissions) == 3
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl[INTERRUPTION_KEY] is True
    assert ctrl["rollback_after_seq"] == 1
    assert not h.runner.run.submitted_unit_ledger


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 1}}],
    indirect=True,
)
async def test_backpressured_natural_end_of_turn_clears_stale_deferred_silence_for_buffer_clear(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="first ", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    response_id = find(events, "response.created").response_id
    assert h.runner._deferred_silence is not None
    assert h.runner._deferred_silence.playback_backpressured is True

    await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="first.", tts_is_last_chunk=True, turn_end=True, turn_id=0),
        stage_id=2,
    )
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
    await h.settle()
    assert h.runner._deferred_silence is None
    assert len(h.port.submissions) == 1

    cleared = await h.run(commands.ClearOutputAudio())
    assert types(cleared) == ["output_audio_buffer.cleared"]
    assert not h.runner.run.interruption_pending
    assert len(h.port.submissions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_empty_tts_turn_cannot_roll_back_the_next_turns_heard_audio(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    empty = tts_output(request_id, samples=0, text="", turn_end=True, tts_is_last_chunk=True)
    await h.deliver_and_settle(empty, stage_id=2)
    assert h.session.active_response_id is None

    await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    await h.deliver_and_settle(empty, stage_id=2)
    assert not h.runner.run.submitted_unit_ledger[-1].audio_completed
    events = await h.deliver_and_settle(
        tts_output(request_id, text="heard", turn_id=1, tts_is_last_chunk=True), stage_id=2
    )
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=100))
    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl[INTERRUPTION_KEY] is True
    assert "rollback_after_seq" not in ctrl


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("third_input", [None, "before_turn_end", "after_turn_end"])
async def test_queued_audio_is_bound_to_the_turn_that_speaks_it(h, third_input):
    await h.run(append_audio())
    await h.run(append_audio())
    if third_input == "before_turn_end":
        await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(tts_output(request_id, turn_end=True, tts_is_last_chunk=True), stage_id=2)
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=1000))

    if third_input == "after_turn_end":
        await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=48000, text="new", turn_id=1, tts_is_last_chunk=True), stage_id=2
    )
    if third_input == "before_turn_end":
        await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=100))
    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl["rollback_after_seq"] == (2 if third_input == "before_turn_end" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("wire", [True, False])
async def test_playback_signal_uses_ack_owner_and_cursor(h, wire):
    def signal(payload):
        if wire:
            return commands.command_from_realtime(
                {"type": "turn.signal", "event": "playback_ack", "payload": payload, "event_id": "ack"}
            )
        return commands.SignalTurn(event="playback_ack", signal_payload=payload, event_id="ack")

    for i in (1, 2):
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        events = await h.deliver_and_settle(
            tts_output(request_id, samples=240 * i, text="word " * i, tts_is_last_chunk=True, turn_id=0), stage_id=2
        )
        if i == 1:
            response_id = find(events, "response.created").response_id
    invalid = await h.run(signal({"response_id": response_id}))
    assert find(invalid, "error").related_event_id == "ack"
    invalid = await h.run(signal({"response_id": "missing", "played_ms": 20}))
    assert find(invalid, "error").code == "playback_item_not_found"
    assert not h.session.playback_ack_received
    events = await h.run(signal({"response_id": response_id, "played_ms": 10}))
    assert find(events, "turn.event").event == "playback_ack"
    assert find(events, "playback.acknowledged")
    await h.run(commands.BargeIn())
    assert h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]["rollback_after_seq"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 2}}],
    indirect=True,
)
@pytest.mark.parametrize("tts_first", [True, False])
async def test_two_short_unplayed_units_exhaust_lead_until_one_finishes_playing(h, mocker, tts_first):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    for i in (1, 2):
        if not tts_first:
            await h.deliver_and_settle(
                _speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0
            )
        events = await h.deliver_and_settle(
            tts_output(request_id, samples=5760 * i, text="hi " * i, tts_is_last_chunk=True, turn_id=0), stage_id=2
        )
        if i == 1:
            response_id = find(events, "response.created").response_id
            await h.run(commands.AckPlayback(response_id=response_id, played_ms=0))
        if tts_first:
            await h.deliver_and_settle(
                _speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0
            )
    assert len(h.port.submissions) == 2
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=239))
    assert len(h.port.submissions) == 2
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=240))
    assert len(h.port.submissions) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3, "extra_body": {"silence_continuation": True}}], indirect=True)
@pytest.mark.parametrize("ack_after_done", [False, True])
async def test_barge_in_after_drained_audio_rewinds_the_zero_pcm_synthetic_tail(h, mocker, ack_after_done):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=24000, text="one ", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    owner = find(events, "response.created").response_id
    ack = commands.AckPlayback(response_id=owner, played_ms=1000)
    if not ack_after_done:
        await h.run(ack)
    await h.run(commands.UpdateSession(patch={"extra_body": {"silence_continuation": False}}))
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=0, text="", turn_end=True, tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    assert find(events, "response.done").response_id == owner
    if ack_after_done:
        await h.run(ack)
    assert types(await h.run(commands.ClearOutputAudio())) == ["output_audio_buffer.cleared"]
    assert len(h.port.submissions) == 2
    await h.run(commands.BargeIn())
    assert h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]["rollback_after_seq"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_batched_decisions_publish_all_newly_settled_listen_ranges(h):
    for _ in range(3):
        for _ in range(50):
            h.submit(append_audio(is_speech=False))
        assert "error" not in types(await h.settle())
    assert len(h.port.submissions) == 150
    model = h.runner.model
    for seq in range(1, 23):
        if seq in (1, 12):
            model.record_unit_stage0_forwarded(epoch=h.session.epoch, model_turn_id=0)
            model._record_unit_audio_progress(
                turn_id=0,
                previous_sent_ms=0 if seq == 1 else 10,
                mark_duration_ms=10 if seq == 1 else 20,
                segment_ended=True,
                has_audio=True,
            )
        else:
            model._record_unit_listened({}, model_turn_id=0)
    assert h.runner.run.submitted_unit_ledger[0].seq == 23
    await h.run(append_audio())
    duplex = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
    assert duplex["playback_rollback_floor_seq"] == 0
    assert duplex["playback_rollback_idle_ranges"] == [(2, 12), (13, 23)]


@pytest.mark.asyncio
@pytest.mark.parametrize("ack_second_turn_ms", [None, 0, 100])
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_later_turn_rollback_preserves_completed_earlier_turn_and_uses_owner_cursor(h, ack_second_turn_ms):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=4800, text="turn0", turn_end=True, tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    first_owner = find(events, "response.done").response_id
    await h.run(commands.AckPlayback(response_id=first_owner, played_ms=200))

    await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    second_events = await h.deliver_and_settle(
        tts_output(request_id, samples=9600, text="turn1a", tts_is_last_chunk=True, turn_id=1),
        stage_id=2,
    )
    second_owner = find(second_events, "response.created").response_id
    await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    await h.deliver_and_settle(
        tts_output(request_id, samples=14400, text="turn1b", tts_is_last_chunk=True, turn_id=1),
        stage_id=2,
    )
    if ack_second_turn_ms is not None:
        await h.run(commands.AckPlayback(response_id=second_owner, played_ms=ack_second_turn_ms))

    assert [u.turn_id for u in h.runner.run.submitted_unit_ledger] == [0, 1, 1]
    await h.run(commands.BargeIn())
    expected_keep = 2 if ack_second_turn_ms == 100 else 1
    assert (
        h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]["rollback_after_seq"]
        == expected_keep
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 2}}],
    indirect=True,
)
async def test_early_tts_with_multiple_undecided_units_does_not_double_count_backpressure(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=5760, text="one ", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    response_id = find(events, "response.created").response_id
    await h.run(commands.AckPlayback(response_id=response_id, played_ms=240))

    assert len(h.port.submissions) == 2
    assert h.runner.run.submitted_unit_ledger[-1].silence_continuation is True
    await h.run(append_audio())
    assert len(h.port.submissions) == 3

    model = h.runner.model
    await h.deliver_and_settle(
        tts_output(request_id, samples=5760 * 2, text="two ", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    assert [seg.through_seq for seg in model._pending_tts] == [3]
    assert len(h.port.submissions) == 4
    assert h.runner.run.submitted_unit_ledger[-1].silence_continuation is True
    assert model.silence_continuation_playback_backpressured() is True


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
@pytest.mark.parametrize("pipelined", [False, True])
async def test_post_interruption_stage0_forwarded_fences_stale_and_keeps_pipelined(h, pipelined):
    from vllm_omni.engine.duplex.session.runner import _Internal

    await h.run(append_audio())
    request_id = h.stage0_request_id()
    stale_generation = h.runner.run.submitted_unit_ledger_generation
    await h.run(commands.BargeIn())
    assert h.runner.run.interruption_pending

    if pipelined:
        await h.run(append_audio())
        assert len(h.runner.run.submitted_unit_ledger) == 1
        assert h.runner.run.submitted_unit_ledger[0].stage0_decided is None
        h.deliver(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
        assert h.runner.run.interruption_pending
        h.deliver(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
        await h.settle()
        assert not h.runner.run.interruption_pending
        assert h.runner.run.submitted_unit_ledger[0].stage0_decided == "speak"
        return

    await h.deliver_and_settle(_control(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    assert not h.runner.run.interruption_pending
    await h.run(append_audio())
    assert len(h.runner.run.submitted_unit_ledger) == 1
    assert h.runner.run.submitted_unit_ledger[0].stage0_decided is None

    for generation, expected in (
        (stale_generation, None),
        (h.runner.run.submitted_unit_ledger_generation, "speak"),
    ):
        await h.runner._on_internal(
            _Internal(
                "stage0_unit_forwarded",
                {
                    "epoch": h.session.epoch,
                    "model_turn_id": None,
                    "ledger_generation": generation,
                },
            )
        )
        assert h.runner.run.submitted_unit_ledger[0].stage0_decided == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_buffering_result_removes_oldest_undecided_unit_in_fifo_order(h):
    await h.run(append_audio())
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    assert [u.seq for u in h.runner.run.submitted_unit_ledger] == [1, 2]

    await h.runner.model._send_one_model_output_event(
        {"is_buffering": True, "prefill_success": False, "reason": "buffering"},
        expected_epoch=h.session.epoch,
    )
    assert [u.seq for u in h.runner.run.submitted_unit_ledger] == [2]

    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    events = await h.deliver_and_settle(
        tts_output(request_id, samples=4800, text="two", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    await h.run(commands.AckPlayback(response_id=find(events, "response.created").response_id, played_ms=100))
    await h.run(append_audio())
    await h.run(commands.CancelResponse())
    ctrl = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
    assert ctrl["rollback_after_seq"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_draining_earlier_turn_preserves_completed_audio_and_completes_on_drain(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    first_events = await h.deliver_and_settle(
        tts_output(request_id, samples=4800, text="t0a", tts_is_last_chunk=True, turn_id=0), stage_id=2
    )
    turn0_resp = find(first_events, "response.created").response_id
    await h.run(commands.AckPlayback(response_id=turn0_resp, played_ms=200))

    await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    h.session.bind_draining_request("draining-t0-tts", turn0_resp)
    h.session.complete_model_turn(0)
    h.session.begin_response(turn_id=1)

    await h.run(append_audio())
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    await h.deliver_and_settle(
        tts_output(request_id, samples=4800, text="t1a", tts_is_last_chunk=True, turn_id=1), stage_id=2
    )

    model = h.runner.model
    snap_draining = model.capture_interruption_playback_snapshot()
    assert snap_draining is not None
    assert snap_draining.active_turn == 0
    assert snap_draining.playback_owner_turn == 1
    assert model.resolve_interruption_rollback_seq(snap_draining) == 1

    await model._send_one_model_output_event(
        {
            "stage_role": "tts",
            "is_listen": False,
            "data_plane_request_id": "draining-t0-tts",
            "text": "",
            "audio_data": "",
            "abort_data_plane_request": True,
            "end_of_turn": False,
            "model_turn_id": 0,
        },
        expected_epoch=h.session.epoch,
    )
    assert h.runner.run.submitted_unit_ledger[1].audio_completed is True
    assert h.runner.run.submitted_unit_ledger[2].turn_id == 1
    snap_settled = model.capture_interruption_playback_snapshot()
    assert snap_settled is not None
    assert snap_settled.active_turn == 1
    assert model.resolve_interruption_rollback_seq(snap_settled) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("h", [{"stages": 3}], indirect=True)
async def test_stale_older_turn_outputs_do_not_consume_newer_turn_ledger_units(h):
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.deliver_and_settle(
        tts_output(request_id, samples=4800, text="turn0", turn_end=True, tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    assert h.session.turn_id == 1

    await h.run(append_audio())
    unit2 = h.runner.run.submitted_unit_ledger[-1]
    assert (unit2.seq, unit2.turn_id, unit2.stage0_decided) == (2, 1, None)

    await h.deliver_and_settle(
        _stage0(request_id, [LISTEN], "", stop=True), stage_id=0, segment_finished=True, model_turn_id=0
    )
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    assert unit2.stage0_decided is None

    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=1)
    assert unit2.stage0_decided == "speak"
    assert unit2.audio_completed is False

    await h.runner.model._send_one_model_output_event(
        {
            "stage_role": "tts",
            "is_listen": False,
            "data_plane_request_id": request_id,
            "text": "",
            "audio_data": "",
            "abort_data_plane_request": True,
            "end_of_turn": False,
            "model_turn_id": 0,
        },
        expected_epoch=h.session.epoch,
    )
    assert unit2.audio_completed is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "h",
    [{"stages": 3, "extra_body": {"silence_continuation": True, "silence_continuation_max_lead_units": 2}}],
    indirect=True,
)
async def test_buffered_silence_unit_rearms_playback_backpressured_continuation(h, mocker):
    mocker.patch(
        "vllm_omni.engine.duplex.session.runner.compute_silence_continuation_deadline", return_value=(0.0, 0.0)
    )
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(_speak_segment_end(request_id), stage_id=0, segment_finished=True, model_turn_id=0)
    await h.deliver_and_settle(
        tts_output(request_id, samples=4800, text="one ", tts_is_last_chunk=True, turn_id=0),
        stage_id=2,
    )
    assert len(h.port.submissions) == 2
    assert h.runner.model.silence_continuation_playback_backpressured() is True

    await h.runner.model.maybe_continue_response(
        expected_epoch=h.session.epoch,
        expected_response_id=h.session.active_response_id,
    )
    assert h.runner._deferred_silence is not None
    assert h.runner._deferred_silence.playback_backpressured is True

    await h.runner.model._send_one_model_output_event(
        {"is_buffering": True, "prefill_success": False, "reason": "buffering"},
        expected_epoch=h.session.epoch,
    )
    await h.settle()
    assert len(h.port.submissions) == 3
    assert [u.seq for u in h.runner.run.submitted_unit_ledger] == [1, 3]
    assert h.runner.run.submitted_unit_ledger[-1].silence_continuation is True
