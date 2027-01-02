# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A native tool must finish before later admitted microphone audio is heard."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace

import pytest

from tests.engine.duplex.test_session_manager import FakeClock
from tests.engine.duplex.test_session_runner import append_audio, tts_output
from tests.engine.duplex.test_session_runner_nemotron_voicechat import (
    answer,
    decode_a_different_call,
    deliver,
    expose_function_call,
    open_nemotron_harness,
    submitted_payloads,
)
from tests.engine.duplex.test_tool_call_ledger import FakeTimerScheduler
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.contracts import ToolCallAbandonReason
from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command
from vllm_omni.engine.duplex.session.tool_input import NativeToolInput
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.input import decode_pcm_f32le

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TOOLS = [{"name": "lookup", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}]


@asynccontextmanager
async def buffered(monkeypatch, *, timers=None, **kwargs):
    timers = timers or FakeTimerScheduler()
    monkeypatch.setattr(NativeToolInput, "_timer", lambda self, delay: timers.call_later(delay, self.wake))
    extra_body: dict[str, object] = {"realtime_tools": TOOLS, "tool_input_policy": "buffer"}
    extra_body.update(kwargs.pop("extra_body", {}))
    async with open_nemotron_harness(monkeypatch, extra_body=extra_body, **kwargs) as h:
        yield h


async def tick(h):
    h.runner.tool_input.deadline = 0
    await h.runner.tool_input.tick(h.runner.tool_input.generation)
    await h.settle()


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_once", [False, True])
async def test_later_audio_is_charged_and_replayed_only_after_the_result_reply(monkeypatch, refuse_once):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    async with buffered(monkeypatch, clock=clock, timers=timers) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        count = len(h.port.submissions)
        later = append_audio(samples=1280, value=0.35)
        await h.run(later)
        await tick(h)
        assert len(h.port.submissions) == count
        assert not timers.pending_delays()
        assert h.session.pending_input_bytes == len(later.audio)

        if refuse_once:
            h.port.fail_submit = DuplexInputCapacityError("full")
        await answer(h, call_id, "31")
        if refuse_once:
            assert len(h.port.submissions) == count
            assert timers.pending_delays() == pytest.approx([0.08])
            h.port.fail_submit = None
            clock.advance(0.08)
            timers.fire_all()
            await h.settle()
        assert len(h.port.submissions) == count + 1
        assert h.runner.tool_input.tool_units == 1
        injected = h.port.submissions[-1]
        assert injected.context.runtime_config["nvc_function_response_generation"] == 1
        assert decode_pcm_f32le(submitted_payloads(h)[-1]) == bytes(1280 * 4)
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        await tick(h)
        assert h.session.pending_input_bytes == len(later.audio)
        await deliver(h, token_id=99, nvc_function_token=[12])
        await deliver(h, token_id=1, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=6 * 1920), stage_id=2, segment_finished=False
        )
        if h.session.pending_input_bytes and h.runner.tool_input.inflight:
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.session.pending_input_bytes == 0
        replayed = [decode_pcm_f32le(payload) for payload in submitted_payloads(h)]
        assert replayed.count(later.audio) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("clear_input", [False, True])
async def test_repeated_tool_frame_refusal_settles_queued_input(monkeypatch, clear_input):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    async with buffered(monkeypatch, clock=clock, timers=timers) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        await h.run(append_audio(samples=1280))
        await tick(h)
        h.port.fail_submit = DuplexInputCapacityError("full")
        await answer(h, call_id)
        assert h.session.pending_input_bytes == 5120
        if clear_input:
            await h.run(commands.ClearInput())
        clock.advance(0.08)
        timers.fire_all()
        await h.settle()
        assert h.runner.closing
        assert not timers.pending_delays()
        assert not h.runner.tool_input.commands
        assert h.session.pending_input_bytes == 0
        assert any(getattr(e, "code", None) == "tool_reply_stalled" for e in h.events)


@pytest.mark.asyncio
async def test_pending_tool_audio_obeys_backpressure_and_cancel_releases_it(monkeypatch):
    limits = DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=6000)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        await h.run(append_audio(samples=1280))
        assert h.session.pending_input_bytes == 5120
        events = await h.run(append_audio(samples=1280))
        assert any(getattr(e, "code", None) == "input_backpressure" for e in events)
        assert h.session.pending_input_bytes == 5120
        await h.run(commands.CancelInput())
        assert h.session.pending_input_bytes == 0
        assert not h.runner.tool_input.commands


@pytest.mark.asyncio
async def test_reply_uses_the_session_frame_period(monkeypatch):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        await answer(h, call_id)
        h.session.capabilities = replace(h.session.capabilities, chunk_period_ms=120)
        await tick(h)
        assert h.runner.tool_input.deadline == pytest.approx(10.12)


@pytest.mark.asyncio
async def test_buffered_response_create_shares_pending_turn_limit(monkeypatch):
    limits = DuplexSessionRuntimeConfig(max_pending_turns_per_session=1)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        await h.run(commands.CreateResponse(event_id="first"))
        assert h.session.pending_input_turns == 1
        for command in (commands.CreateResponse(event_id="second"), commands.Commit(event_id="commit")):
            events = await h.run(command)
            assert any(
                e.type == "error" and e.code == "input_backpressure" and e.related_event_id == command.event_id
                for e in events
            )
        assert len(h.runner.tool_input.commands) == 1
        await h.run(commands.CancelInput())
        assert h.session.pending_input_turns == 0
        await h.run(commands.CreateResponse())
        await tick(h)
        assert h.session.pending_input_turns == 0


@pytest.mark.asyncio
async def test_update_cannot_hold_a_stalled_native_submission(monkeypatch):
    clock = FakeClock(100.0)
    async with buffered(monkeypatch, clock=clock) as h:
        h.port.submit_gate = asyncio.Event()
        try:
            h.submit(append_audio(samples=1280))
            await asyncio.wait_for(h.port.submit_started.wait(), timeout=2)
            h.submit(append_audio(samples=1280))
            clock.advance(60)
            h.submit(commands.UpdateSession(patch={}, event_id="update"))
            await h.settle(timeout_s=0.5)
            assert h.runner.closing
            assert any(getattr(e, "code", None) == "tool_reply_stalled" for e in h.events)
            assert h.session.pending_input_bytes == 0
        finally:
            h.port.submit_gate.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("command_type", [commands.CreateResponse, commands.Commit])
async def test_clear_preserves_turn_admitted_later_in_the_mailbox(monkeypatch, command_type):
    limits = DuplexSessionRuntimeConfig(max_pending_turns_per_session=1)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        await h.run(commands.CreateResponse(event_id="before-clear"))
        h.submit(commands.ClearInput())
        await h.settle()
        assert h.session.pending_input_turns == 0
        h.submit(commands.ClearInput())
        h.submit(command_type(event_id="first"))
        await h.settle()
        assert h.session.pending_input_turns == 1
        events = await h.run(command_type(event_id="second"))
        assert any(
            e.type == "error" and e.code == "input_backpressure" and e.related_event_id == "second" for e in events
        )
        await h.run(commands.ClearInput())
        assert h.session.pending_input_turns == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity_refusals", [1, 2])
async def test_replayed_mic_refusal_retries_already_admitted_commit(monkeypatch, capacity_refusals):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    limits = DuplexSessionRuntimeConfig(max_pending_turns_per_session=1)
    async with buffered(monkeypatch, clock=clock, timers=timers, runtime_config=limits) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        later = append_audio(samples=1280, value=0.35)
        await h.run(later)
        await h.run(commands.Commit())
        submit = h.port.submit
        refused = 0

        async def refuse_mic(submission):
            nonlocal refused
            payload = submission.prompt["model_intermediate_buffer"]["duplex"]["payload"]
            if decode_pcm_f32le(payload) == later.audio and refused < capacity_refusals:
                refused += 1
                raise DuplexInputCapacityError("full")
            return await submit(submission)

        monkeypatch.setattr(h.port, "submit", refuse_mic)
        await answer(h, call_id, "31")
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        await tick(h)
        await deliver(h, token_id=99, nvc_function_token=[12])
        await deliver(h, token_id=1, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=6 * 1920), stage_id=2, segment_finished=False
        )
        if h.runner.tool_input.inflight:
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert refused == 1
        assert h.session.pending_input_turns == 1
        assert h.session.pending_input_bytes == len(later.audio)
        assert timers.pending_delays() == pytest.approx([0.08])
        clock.advance(0.08)
        timers.fire_all()
        await h.settle()
        assert h.session.pending_input_turns == 0
        assert h.session.pending_input_bytes == 0
        replayed = [decode_pcm_f32le(payload) for payload in submitted_payloads(h)]
        assert replayed.count(later.audio) == (1 if capacity_refusals == 1 else 0)
        assert h.runner.closing is (capacity_refusals == 2)


@pytest.mark.asyncio
async def test_clear_retires_refused_mic_retry_before_new_input(monkeypatch):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    limits = DuplexSessionRuntimeConfig(max_pending_turns_per_session=1)
    async with buffered(monkeypatch, clock=clock, timers=timers, runtime_config=limits) as h:
        h.port.fail_submit = DuplexInputCapacityError("full")
        old = append_audio(samples=1280, value=0.25)
        h.submit(old)
        h.submit(commands.Commit())
        await h.settle()
        assert h.runner.tool_input.retrying
        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        new = append_audio(samples=1280, value=0.5)
        h.submit(new)
        h.submit(commands.Commit())
        await h.settle()
        await tick(h)
        assert not h.runner.closing
        assert h.runner.tool_input.retrying
        assert h.session.pending_input_turns == 1
        h.port.fail_submit = None
        clock.advance(0.08)
        timers.fire_all()
        await h.settle()
        replayed = [decode_pcm_f32le(payload) for payload in submitted_payloads(h)]
        assert replayed.count(old.audio) == 0
        assert replayed.count(new.audio) == 1
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_tick", [True, False], ids=["wait-tick", "immediate-result"])
async def test_second_tool_reply_cannot_reuse_first_injection_budget(monkeypatch, wait_tick):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(append_audio(samples=1280))
        h.tokenizer.decode = lambda *args, **kwargs: (
            '[{"name":"lookup","arguments":{"x":1}},{"name":"lookup","arguments":{"x":2}}]'
        )
        first, events = await expose_function_call(h)
        second = next(
            e.call_id for e in events if e.type == "response.function_call_arguments.done" and e.call_id != first
        )
        await answer(h, first)
        await tick(h)
        h.runner.tool_input.tool_units = 501
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        if wait_tick:
            await tick(h)
            assert h.runner.tool_input.previous_mode == "wait"
        await answer(h, second)
        await tick(h)
        assert h.runner.tool_input.tool_units == 1
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=2)
        h.runner.tool_input.tool_units = 512
        h.runner.tool_input.inflight = False
        await tick(h)
        assert not h.runner.closing
        assert h.runner.tool_input.tool_units == 513
        await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.runner.closing
        assert any(getattr(e, "code", None) == "tool_reply_stalled" for e in h.events)


@pytest.mark.asyncio
async def test_tools_without_explicit_buffering_preserve_realtime_input(monkeypatch):
    async with open_nemotron_harness(monkeypatch, extra_body={"realtime_tools": TOOLS}) as h:
        assert not h.runner.tool_input.enabled
        assert h.session.runtime_config["nvc_tool_input_policy"] == "realtime"


@pytest.mark.asyncio
async def test_wrong_response_cancel_cannot_discard_pending_tool_audio(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        await h.run(append_audio(samples=1280))
        await h.run(commands.CancelResponse(response_id="not-active"))
        assert h.session.pending_input_bytes == 5120
        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("clear_partial", [False, True], ids=["rejected-create", "clear-partial"])
async def test_active_reply_resumes_after_last_input_is_discarded(monkeypatch, clear_partial):
    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    async with buffered(monkeypatch, clock=clock, timers=timers) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=1764, text="answer"), stage_id=2, segment_finished=False
        )
        assert h.session.active_response_id is not None
        clock.advance(0.2)
        if clear_partial:
            await h.run(append_audio(samples=100))
            clock.advance(0.2)
            timers.fire_all()
            await h.settle()
            assert h.runner.model_state.audio_buffer.has_pending()
            assert not timers.pending_delays()
            await h.run(commands.ClearInput())
        else:
            events = await h.run(commands.CreateResponse())
            assert any(getattr(e, "code", None) == "response_already_active" for e in events)
        assert len(h.port.submissions) == 2
        assert decode_pcm_f32le(submitted_payloads(h)[-1]) == bytes(1280 * 4)


@pytest.mark.asyncio
async def test_fragmented_pcm_is_not_clocked_as_multiple_model_frames(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1000))
        assert h.port.submissions == []
        await h.run(append_audio(samples=280))
        assert len(h.port.submissions) == 1
        assert h.session.pending_input_bytes == 0


@pytest.mark.asyncio
async def test_burst_replays_one_frame_at_a_time_and_stops_at_a_tool(monkeypatch):
    async with buffered(monkeypatch) as h:
        for _ in range(4):
            h.submit(append_audio(samples=1280))
        await h.settle()
        assert len(h.port.submissions) == 1
        assert h.session.pending_input_bytes == 5120 * 3
        await expose_function_call(h)
        count = len(h.port.submissions)
        await tick(h)
        assert len(h.port.submissions) == count
        assert h.session.pending_input_bytes == 5120 * 3


@pytest.mark.asyncio
async def test_close_releases_admitted_audio_while_waiting_for_a_tool(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        await h.run(append_audio(samples=1280))
        assert h.session.pending_input_bytes == 5120
        await h.run(commands.CloseSession())
        assert h.session.pending_input_bytes == 0
        assert not h.runner.tool_input.commands


@pytest.mark.asyncio
async def test_recoverable_append_refusal_can_be_retried_without_stalling_the_clock(monkeypatch):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    async with buffered(monkeypatch) as h:
        h.port.fail_submit = DuplexInputCapacityError("full")
        await h.run(append_audio(samples=1280))
        assert h.session.pending_input_bytes == 5120
        assert h.runner.tool_input.failed
        h.port.fail_submit = None
        await h.run(commands.Commit())
        await tick(h)
        assert h.port.submissions
        assert h.session.pending_input_bytes == 0


@pytest.mark.asyncio
async def test_long_accepted_result_has_its_own_budget_even_after_batch_retirement(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        later = append_audio(samples=1280, value=0.35)
        await h.run(later)
        h.runner.tool_input.tool_units = 511
        h.tokenizer.encode = lambda *args, **kwargs: [42] * 512 + [22]
        await answer(h, call_id, "long result")
        for index in range(513):
            await tick(h)
            assert not h.runner.closing
            assert h.session.pending_input_bytes == len(later.audio)
            metadata = {"nvc_function_response_consumed_generation": 1} if index == 0 else {}
            await deliver(h, nvc_function_token=[22 if index == 512 else 42], **metadata)
        assert h.session.runtime_config["nvc_function_response_batches"] == []
        await deliver(h, token_id=99, nvc_function_token=[12])
        await deliver(h, token_id=1, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=520 * 1920), stage_id=2, segment_finished=False
        )
        if h.runner.tool_input.inflight:
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.session.pending_input_bytes == 0
        assert [decode_pcm_f32le(p) for p in submitted_payloads(h)].count(later.audio) == 1


@pytest.mark.asyncio
async def test_generated_reply_still_stalls_after_its_budget_and_releases_charges(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        await h.run(append_audio(samples=1280))
        await answer(h, call_id)
        await tick(h)
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        h.runner.tool_input.tool_units = 513
        h.runner.tool_input.inflight = False
        await tick(h)
        assert h.runner.closing
        assert h.session.pending_input_bytes == 0
        assert any(getattr(event, "code", None) == "tool_reply_stalled" for event in h.events)


@pytest.mark.asyncio
async def test_refused_call_after_settled_tombstone_does_not_freeze_microphone(monkeypatch):
    limits = DuplexSessionRuntimeConfig(max_tool_calls_per_session=1)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        await answer(h, call_id)
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        decode_a_different_call(h)
        events = []
        for token in (20, 7, 21):
            events.extend(await deliver(h, nvc_function_token=[token]))
        assert any(getattr(event, "code", None) == "resource_exhausted" for event in events)
        later = append_audio(samples=1280, value=0.35)
        await h.run(later)
        if h.runner.tool_input.inflight:
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert not h.runner.closing
        assert h.session.pending_input_bytes == 0
        assert [decode_pcm_f32le(p) for p in submitted_payloads(h)].count(later.audio) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True])
async def test_abandonment_is_applied_before_microphone_can_resume(monkeypatch, replacement):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        later = append_audio(samples=1280, value=0.35)
        await h.run(later)
        applied = []

        def recover(config, current, abandonment, *, history_len=None):
            applied.append(abandonment)
            return h.runner.plugin._queue_function_response(current, "Tool unavailable") if replacement else None

        monkeypatch.setattr(h.runner.plugin, "runtime_config_for_abandoned_tool_call", recover)
        h.runner.tool_input.inflight = False
        h.runner.tool_input.deadline = 0
        h.runner.tool_calls.cancel(call_id, reason=ToolCallAbandonReason.TIMEOUT, epoch=h.session.epoch)
        await h.runner.tool_input.tick(h.runner.tool_input.generation)
        assert not applied
        assert h.session.pending_input_bytes == len(later.audio)
        await h.settle()
        assert len(applied) == 1
        assert not h.runner.closing
        if replacement:
            assert h.runner.tool_input.inflight
            assert h.session.pending_input_bytes == len(later.audio)
            assert h.session.runtime_config["nvc_function_response_generation"] == 1
        else:
            assert h.session.pending_input_bytes == 0
            assert [decode_pcm_f32le(p) for p in submitted_payloads(h)].count(later.audio) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["input.text.append", "input_text.append", "push_text"])
async def test_pending_native_tool_rejects_text_at_admission(monkeypatch, event_type):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        await h.run(append_audio(samples=1280))
        submitted = len(h.port.submissions)
        charged = h.session.pending_input_bytes
        events = await h.run(translate_realtime_command({"type": event_type, "text": "A later question"}))
        assert any(getattr(event, "code", None) == "native_text_append_unsupported" for event in events)
        assert len(h.port.submissions) == submitted
        assert h.session.pending_input_bytes == charged
        assert h.runner.tool_calls.record(call_id).is_pending
        assert not h.session.capabilities.accepts_input_modality("text")


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_metadata", [False, True], ids=["no-output", "missing-function-token"])
async def test_unacknowledged_native_frame_times_out_and_releases_input(monkeypatch, missing_metadata):
    clock = FakeClock(100.0)
    async with buffered(monkeypatch, clock=clock) as h:
        await h.run(append_audio(samples=1280))
        await h.run(append_audio(samples=1280))
        if missing_metadata:
            await deliver(h)
        assert h.runner.tool_input.inflight
        assert h.session.pending_input_bytes == 5120
        clock.advance(59.0)
        await tick(h)
        assert not h.runner.closing
        clock.advance(1.0)
        await tick(h)
        assert h.runner.closing
        assert h.session.pending_input_bytes == 0
        assert not h.runner.tool_input.commands
        assert any(getattr(event, "code", None) == "tool_reply_stalled" for event in h.events)


@pytest.mark.asyncio
async def test_completed_frame_gives_the_next_frame_its_own_deadline(monkeypatch):
    clock = FakeClock(100.0)
    async with buffered(monkeypatch, clock=clock) as h:
        await h.run(append_audio(samples=1280))
        await h.run(append_audio(samples=1280))
        clock.advance(59.0)
        await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert len(h.port.submissions) == 2
        clock.advance(1.0)
        await tick(h)
        assert not h.runner.closing
        clock.advance(59.0)
        await tick(h)
        assert h.runner.closing


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [None, 0, -1, 7])
async def test_idle_drain_uses_the_shared_continuation_limit(monkeypatch, override):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        monkeypatch.setattr(h.runner.plugin, "auto_response_max_continuation_units", override)
        monkeypatch.setattr(h.runner.model, "_AUTO_RESPONSE_MAX_CONTINUATION_UNITS", 3)
        h.runner.tool_input.last_input_at = 0
        h.runner.tool_input.deadline = 0
        if override is not None and override <= 0:
            with pytest.raises(ValueError, match="must be positive"):
                await h.runner.tool_input.tick(h.runner.tool_input.generation)
        else:
            h.runner.tool_input.idle_units = 3 if override is None else override
            submitted = len(h.port.submissions)
            await tick(h)
            assert len(h.port.submissions) == submitted
            assert h.runner.tool_input.timer is None


@pytest.mark.asyncio
async def test_idle_drain_finishes_active_reply_at_continuation_limit(monkeypatch):
    clock = FakeClock(10.0)
    async with buffered(monkeypatch, clock=clock) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=1920, text="answer"), stage_id=2, segment_finished=False
        )
        response_id = h.session.active_response_id
        assert response_id is not None
        monkeypatch.setattr(h.runner.plugin, "auto_response_max_continuation_units", 1)
        h.runner.tool_input.idle_units = 1
        clock.advance(0.2)
        await tick(h)

        (done,) = [event for event in h.events if event.type == "response.done"]
        assert done.response_id == response_id
        assert done.response["status_details"] == {"type": "incomplete", "reason": "continuation_limit"}


def audio_item(*parts, item_id="spoken"):
    return translate_realtime_command(
        {
            "type": "conversation.item.create",
            "event_id": item_id,
            "item": {
                "type": "message",
                "role": "user",
                "id": item_id,
                "content": [{**part.payload(), "type": "input_audio"} for part in parts],
            },
        }
    )


@contextmanager
def block_weights(h, monkeypatch, *, at_submit):
    fence = h.manager.weight_sync_fence
    begin = fence.begin_submit

    def arm_and_submit(session_id):
        fence.arm()
        begin(session_id)

    with monkeypatch.context() as patch:
        if at_submit:
            patch.setattr(fence, "begin_submit", arm_and_submit)
        else:
            fence.arm()
        try:
            yield
        finally:
            if fence.refusal() is not None:
                fence.disarm()


@pytest.mark.asyncio
@pytest.mark.parametrize(("block_index", "at_submit"), [(None, False), (0, False), (0, True), (1, True)])
async def test_audio_item_replays_in_wire_order_after_spoken_reply(monkeypatch, block_index, at_submit):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        count = len(h.port.submissions)
        mic, first, second = [append_audio(samples=1280, value=v) for v in (0.2, 0.3, 0.4)]
        h.submit(mic)
        h.submit(audio_item(first, second))
        assert h.session.pending_input_bytes == 3 * 5120
        assert h.session.pending_input_turns == 1
        events = await h.settle()
        assert any(e.type == "conversation.item.created" and e.item.get("id") == "spoken" for e in events)
        assert len(h.port.submissions) == count
        await answer(h, call_id, "31")
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        await tick(h)
        await deliver(h, token_id=99, nvc_function_token=[12])
        await deliver(h, token_id=1, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=6 * 1920), stage_id=2, segment_finished=False
        )
        if h.runner.tool_input.inflight:
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.session.pending_input_bytes == 2 * 5120
        await deliver(h, nvc_function_token=[12])
        for index in range(2):
            if index == block_index:
                submitted = len(h.port.submissions)
                with block_weights(h, monkeypatch, at_submit=at_submit):
                    await tick(h)
                    assert h.manager.weight_sync_fence.refusal() is not None
                    await tick(h)
                    assert len(h.port.submissions) == submitted
                    assert h.session.pending_input_bytes == (2 - index) * 5120
                    assert h.session.pending_input_turns == 1
                    assert not any(getattr(e, "code", None) == "weight_sync_in_progress" for e in h.events)
            await tick(h)
            assert h.session.pending_input_bytes == (1 - index) * 5120
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.session.pending_input_turns == 0
        assert sum(e.type == "input_audio_buffer.committed" and e.item_id == "spoken" for e in h.events) == 1
        replayed = [decode_pcm_f32le(p) for p in submitted_payloads(h)[count:]]
        assert [pcm for pcm in replayed if any(pcm)] == [mic.audio, first.audio, second.audio]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["bytes", "turns"])
async def test_audio_item_admission_is_atomic(monkeypatch, limit):
    limits = DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=10240, max_pending_turns_per_session=1)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        part = append_audio(samples=1280)
        await h.run(audio_item(part) if limit == "turns" else part)
        events = await h.run(audio_item(*([part] * (2 if limit == "bytes" else 1)), item_id="refused"))
        assert any(getattr(e, "code", None) == "input_backpressure" and e.related_event_id == "refused" for e in events)
        assert "refused" not in h.runner.out.projector.conversation_items
        assert h.session.pending_input_bytes == 5120
        assert h.session.pending_input_turns == int(limit == "turns")
        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("command_type", [commands.CreateResponse, commands.Commit])
async def test_idle_cancel_preserves_later_turn(monkeypatch, command_type):
    limits = DuplexSessionRuntimeConfig(max_pending_turns_per_session=1)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        h.submit(commands.CancelInput())
        h.submit(append_audio(samples=1280))
        h.submit(command_type(event_id="first"))
        await h.settle()
        assert h.session.pending_input_turns == 1
        events = await h.run(command_type(event_id="second"))
        assert any(
            e.type == "error" and e.code == "input_backpressure" and e.related_event_id == "second" for e in events
        )


@pytest.mark.asyncio
async def test_failed_generated_silence_closes_without_new_input(monkeypatch):
    clock = FakeClock(10.0)
    async with buffered(monkeypatch, clock=clock) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=1920, text="answer"), stage_id=2, segment_finished=False
        )
        assert h.session.active_response_id is not None
        h.port.fail_submit = ValueError("max_model_len exceeded")
        clock.advance(0.2)
        await tick(h)
        assert h.runner.closing
        assert any(getattr(e, "code", None) == "tool_reply_stalled" for e in h.events)
        assert any(e.type in {"session.closed", "session.expired"} for e in h.events)


@pytest.mark.asyncio
async def test_playback_limit_pauses_reply_but_not_fast_call(monkeypatch):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(append_audio(samples=1280))
        monkeypatch.setattr(h.runner.model, "silence_continuation_playback_backpressured", lambda: True)
        count = len(h.port.submissions)
        await deliver(h, nvc_function_token=[20])
        await tick(h)
        call_id, _ = await expose_function_call(h, tokens=(7, 21))
        assert len(h.port.submissions) == count + 2
        await answer(h, call_id)
        await tick(h)
        assert h.runner.tool_input.playback_paused
        assert h.runner.tool_input.tool_units == 0
        assert len(h.port.submissions) == count + 2


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", ["ack", "update"])
async def test_paced_silence_waits_for_playback(monkeypatch, resume):
    clock = FakeClock(10.0)
    key = "silence_continuation_max_lead_units"
    async with buffered(monkeypatch, clock=clock, extra_body={key: 1}) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=1920, text="answer"), stage_id=2, segment_finished=False
        )
        assert h.runner.model.silence_continuation_playback_backpressured()
        count = len(h.port.submissions)
        clock.advance(0.2)
        await tick(h)
        assert len(h.port.submissions) == count
        assert h.runner.tool_input.idle_units == 0
        assert h.runner.tool_input.timer is None
        if resume == "ack":
            await h.run(commands.AckPlayback(played_ms=80, response_id=h.session.active_response_id))
        else:
            await h.run(commands.UpdateSession(patch={"extra_body": {key: 0}}))
        assert len(h.port.submissions) == count + 1
        assert h.runner.tool_input.idle_units == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("silence", [False, True])
async def test_weight_sync_refusal_does_not_spend_frame_retry(monkeypatch, silence):
    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    async with buffered(monkeypatch, clock=clock, timers=timers) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        count = len(h.port.submissions)
        fence = h.manager.weight_sync_fence
        if not silence:
            h.submit(append_audio(samples=1280, value=0.25))
        clock.advance(0.2)
        fence.arm()
        try:
            if silence:
                timers.fire_all()
            await h.settle()
            assert any(getattr(e, "code", None) == "weight_sync_in_progress" for e in h.events)
            assert h.session.pending_input_bytes == 0
            for _ in range(3):
                clock.advance(0.2)
                timers.fire_all()
                await h.settle()
            assert not h.runner.closing
            assert not h.runner.tool_input.retrying
            assert not h.runner.tool_input.idle_units
            assert len(h.port.submissions) == count
        finally:
            fence.disarm()
        clock.advance(0.2)
        if silence:
            timers.fire_all()
            await h.settle()
        else:
            await h.run(append_audio(samples=1280, value=0.25))
        assert len(h.port.submissions) == count + 1
        assert (
            decode_pcm_f32le(submitted_payloads(h)[-1])
            == append_audio(samples=1280, value=0.0 if silence else 0.25).audio
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", ["clear", "delete"])
async def test_removing_queued_audio_item_releases_projection_and_admission(monkeypatch, remove):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        await h.run(audio_item(append_audio(samples=1280)))
        assert "spoken" in h.runner._require_projector().conversation_items
        command = commands.ClearInput() if remove == "clear" else commands.DeleteItem(item_id="spoken")
        events = await h.run(command)
        assert "spoken" not in h.runner._require_projector().conversation_items
        assert any(e.type == "conversation.item.deleted" for e in events)
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        assert not h.runner.tool_input.commands


@pytest.mark.asyncio
async def test_audio_item_uses_format_from_earlier_mailbox_update(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        await expose_function_call(h)
        part = append_audio(samples=1280).payload()
        part.pop("format")
        item = translate_realtime_command(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "id": "spoken",
                    "content": [{**part, "type": "input_audio"}],
                },
            }
        )
        assert h.runner._require_projector().input_audio_format == "pcm16"
        h.submit(commands.UpdateSession(patch={"input_audio_format": "pcm_f32le"}))
        h.submit(item)
        await h.settle()
        assert h.runner._require_projector().input_audio_format == "pcm_f32le"
        assert h.session.pending_input_bytes == 5120
        assert h.session.pending_input_turns == 1


@pytest.mark.asyncio
async def test_audio_item_expansion_obeys_decoded_byte_limit(monkeypatch):
    limits = DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=6000)
    async with buffered(monkeypatch, runtime_config=limits) as h:
        part = append_audio(samples=1280, audio_format="pcm16")
        events = await h.run(audio_item(part, part))
        assert any(getattr(e, "code", None) == "input_backpressure" for e in events)
        assert "spoken" not in h.runner._require_projector().conversation_items
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        assert not h.port.submissions


@pytest.mark.asyncio
async def test_retry_does_not_strand_next_full_frame_without_commit(monkeypatch):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    clock = FakeClock(10.0)
    async with buffered(monkeypatch, clock=clock) as h:
        first, second = (append_audio(samples=1280, value=v) for v in (0.25, 0.5))
        h.port.fail_submit = DuplexInputCapacityError("full")
        h.submit(first)
        h.submit(second)
        await h.settle()
        assert h.session.pending_input_bytes == 10240
        h.port.fail_submit = None
        await tick(h)
        assert [decode_pcm_f32le(p) for p in submitted_payloads(h)] == [first.audio]
        await deliver(h, nvc_function_token=[12])
        clock.advance(0.2)
        await tick(h)
        assert [decode_pcm_f32le(p) for p in submitted_payloads(h)] == [first.audio, second.audio]
        assert h.session.pending_input_bytes == 0


@pytest.mark.asyncio
async def test_delete_cannot_detach_the_commit_of_a_partially_replayed_item(monkeypatch):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(audio_item(append_audio(samples=640), append_audio(samples=1280)))
        assert h.session.pending_input_bytes == 640 * 4
        events = await h.run(commands.DeleteItem(item_id="spoken"))
        assert any(getattr(event, "code", None) == "item_in_progress" for event in events)
        assert h.session.pending_input_turns == 1
        await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("clear", [False, True])
async def test_weight_sync_during_item_commit_preserves_partial_frame(monkeypatch, clear):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        first = append_audio(samples=1280, value=0.25)
        last = append_audio(samples=640, value=0.5)
        await h.run(audio_item(first, last))
        await deliver(h, nvc_function_token=[12])
        with block_weights(h, monkeypatch, at_submit=True):
            await tick(h)
            await tick(h)
            assert h.manager.weight_sync_fence.refusal() is not None
            assert h.session.pending_input_bytes == len(last.audio)
            assert len(h.port.submissions) == 1
            events = await h.run(commands.DeleteItem(item_id="spoken"))
            assert any(getattr(event, "code", None) == "item_in_progress" for event in events)
            if clear:
                await h.run(commands.ClearInput())
                assert h.session.pending_input_bytes == 0
        await tick(h)
        expected = [first.audio] if clear else [first.audio, last.audio + bytes(640 * 4)]
        assert [decode_pcm_f32le(p) for p in submitted_payloads(h)] == expected
        assert sum(e.type == "input_audio_buffer.committed" and e.item_id == "spoken" for e in h.events) == 1
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        assert not any(getattr(e, "code", None) == "weight_sync_in_progress" for e in h.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("fence", ["none", "before", "between"])
@pytest.mark.parametrize("exhaust", [False, True])
async def test_item_commit_capacity_retry_preserves_audio_and_budget(monkeypatch, fence, exhaust):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError

    clock = FakeClock(10.0)
    timers = FakeTimerScheduler()
    async with buffered(monkeypatch, clock=clock, timers=timers) as h:
        first = append_audio(samples=1280, value=0.25)
        tail = append_audio(samples=640, value=0.5)
        later = append_audio(samples=1280, value=0.75)
        await h.run(audio_item(first, tail))
        await deliver(h, nvc_function_token=[12])
        if fence == "before":
            with block_weights(h, monkeypatch, at_submit=True):
                await tick(h)
                assert h.manager.weight_sync_fence.refusal() is not None
        h.port.fail_submit = DuplexInputCapacityError("full")
        await tick(h)
        assert h.session.pending_input_bytes == len(tail.audio)
        assert h.session.pending_input_turns == 0
        assert timers.pending_delays() == pytest.approx([0.08])
        await h.run(later)
        if fence == "between":
            with block_weights(h, monkeypatch, at_submit=True):
                clock.advance(0.08)
                timers.fire_all()
                await h.settle()
                assert h.manager.weight_sync_fence.refusal() is not None
        if not exhaust:
            h.port.fail_submit = None
        clock.advance(0.08)
        timers.fire_all()
        await h.settle()
        assert sum(e.type == "input_audio_buffer.committed" and e.item_id == "spoken" for e in h.events) == 1
        assert not any(getattr(e, "code", None) == "input_capacity_exceeded" for e in h.events)
        if exhaust:
            assert h.runner.closing
            assert any(getattr(e, "code", None) == "tool_reply_stalled" for e in h.events)
            assert any(e.type in {"session.closed", "session.expired"} for e in h.events)
            assert len(h.port.submissions) == 1
        else:
            assert h.session.pending_input_bytes == len(later.audio)
            await deliver(h, nvc_function_token=[12])
            await tick(h)
            assert [decode_pcm_f32le(p) for p in submitted_payloads(h)] == [
                first.audio,
                tail.audio + bytes(640 * 4),
                later.audio,
            ]
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0


@pytest.mark.asyncio
async def test_clear_retires_weight_blocked_item_before_reopening(monkeypatch):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        part = append_audio(samples=1280, value=0.25)
        with block_weights(h, monkeypatch, at_submit=True):
            await h.run(audio_item(part, part))
            assert h.manager.weight_sync_fence.refusal() is not None
            assert h.session.pending_input_bytes == 2 * len(part.audio)
            assert h.session.pending_input_turns == 1
            await h.run(commands.ClearInput())
            assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        fresh = append_audio(samples=1280, value=0.5)
        await h.run(fresh)
        await tick(h)
        assert [decode_pcm_f32le(p) for p in submitted_payloads(h)] == [fresh.audio]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("weight_sync", [False, True])
async def test_cancel_retires_item_refusal_before_failure_tick(monkeypatch, cancel_first, split, weight_sync):
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
    from vllm_omni.engine.duplex.session.weight_sync_fence import DuplexWeightSyncInProgressError

    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=1920, text="answer"), stage_id=2, segment_finished=False
        )
        assert h.session.active_response_id is not None
        cleared = asyncio.Event()
        clear = h.runner.tool_input.clear
        submit = h.runner.model.append_runtime_input

        def on_clear():
            clear()
            cleared.set()

        async def refuse(*args, **kwargs):
            monkeypatch.setattr(h.runner.model, "append_runtime_input", submit)
            h.submit(commands.CancelResponse())
            if cancel_first:
                await asyncio.wait_for(cleared.wait(), timeout=1)
            if weight_sync:
                raise DuplexWeightSyncInProgressError("sync")
            raise DuplexInputCapacityError("full")

        monkeypatch.setattr(h.runner.tool_input, "clear", on_clear)
        monkeypatch.setattr(h.runner.model, "append_runtime_input", refuse)
        parts = [append_audio(samples=640)] if split else []
        await h.run(audio_item(*parts, append_audio(samples=1280)))
        await tick(h)
        assert cleared.is_set()
        assert not h.runner.model_state.audio_buffer.has_reserved()
        assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        assert not h.runner.closing
        fresh = append_audio(samples=1280, value=0.5)
        await h.run(fresh)
        await tick(h)
        assert decode_pcm_f32le(submitted_payloads(h)[-1]) == fresh.audio


@pytest.mark.asyncio
async def test_clear_before_weight_refusal_tick_releases_final_request(monkeypatch):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(audio_item(append_audio(samples=1280), append_audio(samples=640)))
        await deliver(h, nvc_function_token=[12])
        fence = h.manager.weight_sync_fence
        begin = fence.begin_submit

        def clear_at_submit(session_id):
            h.submit(commands.ClearInput())
            fence.arm()
            begin(session_id)

        monkeypatch.setattr(fence, "begin_submit", clear_at_submit)
        try:
            await tick(h)
            assert fence.refusal() is not None
            assert h.session.active_request_id is None
            assert h.session.pending_input_bytes == h.session.pending_input_turns == 0
        finally:
            fence.disarm()


@pytest.mark.asyncio
async def test_cancel_item_tail_preserves_earlier_microphone_prefix(monkeypatch):
    async with buffered(monkeypatch, clock=FakeClock(10.0)) as h:
        await h.run(append_audio(samples=1280))
        await deliver(h, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=1920, text="answer"), stage_id=2, segment_finished=False
        )
        prefix = append_audio(samples=320, value=0.125)
        await h.run(prefix)
        await tick(h)
        assert h.session.pending_input_bytes == len(prefix.audio)
        replay = h.runner.tool_input.replay_item_part

        async def cancel_after_part(command):
            await replay(command)
            h.submit(commands.CancelResponse())

        monkeypatch.setattr(h.runner.tool_input, "replay_item_part", cancel_after_part)
        await h.run(audio_item(append_audio(samples=640, value=0.25)))
        await tick(h)
        assert h.session.pending_input_turns == 0
        assert h.session.pending_input_bytes == len(prefix.audio)
        fresh = append_audio(samples=960, value=0.5)
        await h.run(fresh)
        await tick(h)
        assert decode_pcm_f32le(submitted_payloads(h)[-1]) == prefix.audio + fresh.audio
