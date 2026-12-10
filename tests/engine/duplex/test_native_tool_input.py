# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A native tool must finish before later admitted microphone audio is heard."""

from contextlib import asynccontextmanager

import pytest

from tests.engine.duplex.test_session_runner import append_audio, tts_output
from tests.engine.duplex.test_session_runner_nemotron_voicechat import (
    answer,
    decode_a_different_call,
    deliver,
    expose_function_call,
    open_nemotron_harness,
    submitted_payloads,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.contracts import ToolCallAbandonReason
from vllm_omni.engine.duplex.session.tool_input import NativeToolInput
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.input import decode_pcm_f32le

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TOOLS = [{"name": "lookup", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}]


@asynccontextmanager
async def buffered(monkeypatch, **kwargs):
    # The tests advance the frame clock explicitly; a wall-clock sleeper is
    # neither the tool timer nor a condition these orderings need to test.
    async def no_timer(_self):
        return

    monkeypatch.setattr(NativeToolInput, "_timer", no_timer)
    async with open_nemotron_harness(monkeypatch, extra_body={"realtime_tools": TOOLS}, **kwargs) as h:
        yield h


async def tick(h):
    h.runner.tool_input.deadline = 0
    await h.runner.tool_input.tick(h.runner.tool_input.generation)
    await h.settle()


@pytest.mark.asyncio
async def test_later_audio_is_charged_and_replayed_only_after_the_result_reply(monkeypatch):
    async with buffered(monkeypatch) as h:
        await h.run(append_audio(samples=1280))
        call_id, _ = await expose_function_call(h)
        count = len(h.port.submissions)
        later = append_audio(samples=1280, value=0.35)
        await h.run(later)
        await tick(h)
        assert len(h.port.submissions) == count  # the tool is still pending
        assert h.session.pending_input_bytes == len(later.audio)

        await answer(h, call_id, "31")  # result admission must bypass the audio queue
        await tick(h)
        injected = h.port.submissions[-1]
        assert injected.context.runtime_config["nvc_function_response_generation"] == 1
        assert decode_pcm_f32le(submitted_payloads(h)[-1]) == bytes(1280 * 4)
        # EOTR is not sufficient: the answer's codec boundary must cover text
        # produced after EOTR, not the earlier tool acknowledgement.
        await deliver(h, nvc_function_token=[22], nvc_function_response_consumed_generation=1)
        await tick(h)
        assert h.session.pending_input_bytes == len(later.audio)
        await deliver(h, token_id=99, nvc_function_token=[12])
        await deliver(h, token_id=1, nvc_function_token=[12])
        await h.deliver_and_settle(
            tts_output(h.stage0_request_id(), samples=6 * 1920), stage_id=2, segment_finished=False
        )
        # Stage 0 may already own one silent unit while the codec finishes
        # this boundary. Acknowledge it before expecting microphone replay.
        if h.session.pending_input_bytes and h.runner.tool_input.inflight:
            await deliver(h, nvc_function_token=[12])
        await tick(h)
        assert h.session.pending_input_bytes == 0
        replayed = [decode_pcm_f32le(payload) for payload in submitted_payloads(h)]
        assert replayed.count(later.audio) == 1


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
        h.runner.tool_input.tool_units = 511  # call generation used almost its whole allowance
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
        h.runner.tool_input.tool_units = 513  # one injection frame plus 512 generated frames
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
        # The ledger is already terminal, but its mailbox recovery is not applied.
        await h.runner.tool_input.tick(h.runner.tool_input.generation)
        assert not applied
        assert h.session.pending_input_bytes == len(later.audio)
        await h.settle()
        assert len(applied) == 1
        await tick(h)
        assert not h.runner.closing
        if replacement:
            assert h.session.pending_input_bytes == len(later.audio)
            assert h.session.runtime_config["nvc_function_response_generation"] == 1
        else:
            assert h.session.pending_input_bytes == 0
            assert [decode_pcm_f32le(p) for p in submitted_payloads(h)].count(later.audio) == 1
