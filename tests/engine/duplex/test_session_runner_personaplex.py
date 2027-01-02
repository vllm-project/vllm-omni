# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The session runner driven by the real PersonaPlex plugin.

Same harness as ``test_session_runner.py`` (recording stage port, typed
commands through the manager, stage outputs pushed by hand), plugin swapped:
this pins the lockstep contract -- one Stage 0 submission per 80 ms frame,
prefill slots only on the first append of an epoch, auto-response implied by
``supports_client_commit=False``, DELTA Code2Wav output passed through as
24 kHz audio deltas, and a cancel restarting the epoch.
"""

from __future__ import annotations

import asyncio
import base64
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from vllm.outputs import CompletionOutput

from tests.engine.duplex.test_session_runner import (
    SESSION_ID,
    Harness,
    RecordingStagePort,
    _fake_encode_audio,
    close_harness,
    find,
    types,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import DuplexControlResultMessage, OpenDuplexSessionMessage
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.model_executor.models.personaplex.duplex import stage0
from vllm_omni.model_executor.models.personaplex.duplex.config import FRAME_SIZE, SAMPLE_RATE
from vllm_omni.model_executor.models.personaplex.duplex.data_plane import PersonaPlexDataPlaneSession
from vllm_omni.model_executor.models.personaplex.duplex.plugin import PersonaPlexDuplexPlugin
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PREFILL_SLOTS = 4


@pytest.fixture(autouse=True)
def _fake_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage0, "personaplex_prefill_slots", lambda model_path, voice, persona: PREFILL_SLOTS)
    monkeypatch.setattr(PersonaPlexDataPlaneSession, "load_tokenizer", lambda self, path: None)


async def open_personaplex_harness(*, extra_body: dict[str, object] | None = None) -> Harness:
    plugin = PersonaPlexDuplexPlugin(_fake_encode_audio)
    port = RecordingStagePort(stage_count=2)
    output: asyncio.Queue[Any] = asyncio.Queue()
    results: asyncio.Queue[Any] = asyncio.Queue()
    limits = DuplexSessionRuntimeConfig()
    output_buffer = DuplexOutputBuffer(
        max_bytes=limits.max_pending_output_bytes_per_session,
        max_events=limits.max_pending_output_events_per_session,
    )
    manager = DuplexSessionManager(
        plugin=plugin,
        stage_port=port,
        output_sink=output,
        result_sink=results,
        runtime_config=limits,
        model_config=SimpleNamespace(model="/models/personaplex-7b-v1"),
    )
    config = DuplexSessionConfig(
        model="nvidia/personaplex-7b-v1",
        modalities=["audio", "text"],
        instructions="Be concise.",
        voice="NATF2.pt",
        extra_body=dict(extra_body or {}),
    )
    await manager.handle(
        OpenDuplexSessionMessage(
            control_id="c-open", session_id=SESSION_ID, session_config=config, output_buffer=output_buffer
        )
    )
    result = await asyncio.wait_for(results.get(), timeout=2.0)
    assert isinstance(result, DuplexControlResultMessage) and result.ok, result
    harness = Harness(
        manager=manager,
        port=port,
        output=output,
        output_buffer=output_buffer,
        results=results,
        runner=manager.runners[SESSION_ID],
    )
    await harness.settle()
    return harness


def frame(samples: int = FRAME_SIZE, *, value: float = 0.05) -> commands.AppendAudio:
    return commands.AppendAudio(
        audio=struct.pack(f"<{samples}f", *([value] * samples)),
        format="pcm_f32le",
        sample_rate_hz=SAMPLE_RATE,
        is_speech=True,
    )


def code2wav_output(request_id: str, *, samples: int, text: str) -> SimpleNamespace:
    """A DELTA Stage 1 (Code2Wav) output the way the orchestrator hands it to the runner.

    ``samples`` is the new chunk only; ``text`` stays cumulative.
    """
    return SimpleNamespace(
        request_id=request_id,
        finished=False,
        outputs=[SimpleNamespace(text=text, token_ids=[], multimodal_output={})],
        multimodal_output={"audio": np.zeros(samples, dtype=np.float32), "sr": SAMPLE_RATE},
    )


def submitted_duplex(port: RecordingStagePort) -> list[dict[str, object]]:
    return [dict(sub.prompt["model_intermediate_buffer"]["duplex"]) for sub in port.submissions]


@pytest.mark.asyncio
async def test_open_advertises_the_lockstep_capabilities_and_reserves_stage0() -> None:
    h = await open_personaplex_harness()
    try:
        created = find(h.events, "session.created")
        capabilities = created.session["capabilities"]
        assert capabilities["chunk_period_ms"] == 80
        assert capabilities["supports_client_commit"] is False
        assert capabilities["supports_barge_in"] is False
        # Not on the wire: the api server reads it from the plugin to decide the chat route.
        assert h.session.capabilities.supports_chat_completions is False
        assert [context.request_id for context in h.port.ensured] == [h.stage0_request_id(epoch=0)]
        assert h.session.runtime_config["personaplex_prefill_slots"] == PREFILL_SLOTS
        assert h.session.runtime_config["personaplex_voice_prompt"] == "NATF2.pt"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_session_without_the_auto_response_flag_still_auto_responds() -> None:
    h = await open_personaplex_harness(extra_body={})
    try:
        assert h.runner.out.auto_responds() is True
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_each_frame_is_one_stage0_submission_with_prefill_only_on_the_first() -> None:
    h = await open_personaplex_harness()
    try:
        await h.run(frame())
        await h.run(frame())
        await h.run(frame())

        assert len(h.port.submissions) == 3
        assert [len(sub.prompt["prompt_token_ids"]) for sub in h.port.submissions] == [1 + PREFILL_SLOTS, 1, 1]
        duplex = submitted_duplex(h.port)
        assert [item["seq"] for item in duplex] == [1, 2, 3]
        assert not h.runner.run.submitted_unit_ledger
        assert all(item["epoch"] == 0 for item in duplex)
        assert all(item["session_id"] == SESSION_ID for item in duplex)
        assert all("incarnation" not in item for item in duplex)
        assert all(sub.context.request_id == h.stage0_request_id(epoch=0) for sub in h.port.submissions)
        assert [sub.already_submitted for sub in h.port.submissions] == [False, True, True]
        assert h.port.submissions[0].context.stage_sampling_params.max_tokens == 1
        assert not [event for event in h.events if event.type == "error"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_half_frames_are_buffered_until_a_whole_frame_exists() -> None:
    h = await open_personaplex_harness()
    try:
        await h.run(frame(FRAME_SIZE // 2))
        assert h.port.submissions == []
        assert h.runner.model_state.audio_buffer.pending_byte_count == FRAME_SIZE * 2

        await h.run(frame(FRAME_SIZE // 2))
        assert len(h.port.submissions) == 1
        assert h.runner.model_state.audio_buffer.pending_byte_count == 0
        payload = submitted_duplex(h.port)[0]["payload"]
        assert isinstance(payload, dict)
        assert len(base64.b64decode(payload["audio"])) == FRAME_SIZE * 4
    finally:
        await close_harness(h)


def _submitted_audio(items: list[dict[str, object]]) -> bytes:
    audio = bytearray()
    for item in items:
        payload = item["payload"]
        assert isinstance(payload, dict)
        audio.extend(base64.b64decode(payload["audio"]))
    return bytes(audio)


@pytest.mark.asyncio
async def test_an_append_submits_every_complete_frame_and_retains_only_the_partial_tail() -> None:
    h = await open_personaplex_harness()
    try:
        samples = np.arange(FRAME_SIZE * 2 + FRAME_SIZE // 2, dtype="<f4") / (FRAME_SIZE * 3)
        raw = samples.tobytes()
        events = await h.run(
            commands.AppendAudio(audio=raw, format="pcm_f32le", sample_rate_hz=SAMPLE_RATE, is_speech=True)
        )

        submissions = submitted_duplex(h.port)
        assert [item["seq"] for item in submissions] == [1, 2]
        assert [len(sub.prompt["prompt_token_ids"]) for sub in h.port.submissions] == [1 + PREFILL_SLOTS, 1]
        forwarded = _submitted_audio(submissions)
        complete_bytes = FRAME_SIZE * 8
        assert forwarded == raw[:complete_bytes]
        retained_bytes = len(raw) - complete_bytes
        assert h.runner.model_state.audio_buffer.pending_byte_count == retained_bytes
        assert h.session.pending_input_bytes == retained_bytes
        assert not any(event.type == "error" for event in events)

        next_half = frame(FRAME_SIZE // 2, value=0.5)
        await h.run(next_half)

        submission = submitted_duplex(h.port)[-1]
        assert submission["seq"] == 3
        payload = submission["payload"]
        assert isinstance(payload, dict)
        assert base64.b64decode(payload["audio"]) == raw[complete_bytes:] + next_half.audio
        assert h.session.pending_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [0, FRAME_SIZE // 2])
async def test_weight_sync_refusal_drops_the_whole_append_but_keeps_earlier_pcm(prefix: int) -> None:
    h = await open_personaplex_harness()
    try:
        partial = frame(prefix, value=0.1)
        if prefix:
            await h.run(partial)
        packet = frame(4800, value=0.2)
        h.submit(packet)
        fence = h.manager.weight_sync_fence
        fence.arm()
        try:
            events = await h.settle()
        finally:
            fence.disarm()
        assert [event.code for event in events if event.type == "error"] == ["weight_sync_in_progress"]
        assert not submitted_duplex(h.port)
        assert h.session.pending_input_bytes == len(partial.audio)
        assert h.runner.model_state.audio_buffer.pending_byte_count == len(partial.audio)

        await h.run(packet)
        expected = partial.audio + packet.audio
        forwarded = _submitted_audio(submitted_duplex(h.port))
        assert forwarded == expected[: len(expected) // (4 * FRAME_SIZE) * (4 * FRAME_SIZE)]
        assert h.session.pending_input_bytes == len(expected) - len(forwarded)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("send_half", [False, True])
async def test_cancel_keeps_a_queued_frame_for_the_next_epoch(monkeypatch: pytest.MonkeyPatch, send_half: bool) -> None:
    h = await open_personaplex_harness()
    resume = asyncio.Event()
    accepted = asyncio.Event()
    try:
        await h.run(frame())
        old = h.stage0_request_id(epoch=0)
        await h.deliver_and_settle(code2wav_output(old, samples=FRAME_SIZE, text="he"), stage_id=1)
        submit = h.runner.model.append_runtime_input

        async def pause_after_submit(*args: Any, **kwargs: Any) -> tuple[bool, bool]:
            result = await submit(*args, **kwargs)
            accepted.set()
            await resume.wait()
            return result

        monkeypatch.setattr(h.runner.model, "append_runtime_input", pause_after_submit)
        samples = np.arange(FRAME_SIZE * 2 + FRAME_SIZE // 2, dtype="<f4") / (FRAME_SIZE * 3)
        packet = commands.AppendAudio(
            audio=samples.tobytes(), format="pcm_f32le", sample_rate_hz=SAMPLE_RATE, is_speech=True
        )
        h.submit(packet)
        await asyncio.wait_for(accepted.wait(), timeout=2)
        h.submit(commands.CancelResponse())

        async def cancelled() -> None:
            while h.session.epoch == 0:
                await asyncio.sleep(0)

        await asyncio.wait_for(cancelled(), timeout=2)
        buffer = h.runner.model_state.audio_buffer
        next_half = frame(FRAME_SIZE // 2, value=0.5)
        if send_half:
            h.submit(next_half)
        expected_tail = 0 if send_half else FRAME_SIZE * 2

        async def reserved() -> None:
            while buffer.pending_byte_count != expected_tail:
                await asyncio.sleep(0)

        await asyncio.wait_for(reserved(), timeout=2)
        resume.set()
        await h.settle()
        new = [item for item in submitted_duplex(h.port) if item["epoch"] == 1]
        expected = packet.audio[FRAME_SIZE * 4 :] + (next_half.audio if send_half else b"")
        assert _submitted_audio(new) == expected[: len(expected) - expected_tail]
        assert h.session.pending_input_bytes == expected_tail
        assert not [event for event in h.events if event.type == "error"]
    finally:
        resume.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_wrong_rate_append_is_refused_without_a_submission() -> None:
    h = await open_personaplex_harness()
    try:
        events = await h.run(
            commands.AppendAudio(audio=b"\x00" * 64, format="pcm_f32le", sample_rate_hz=16000, is_speech=None)
        )

        error = find(events, "error")
        assert error.code == "bad_event"
        assert "24000" in error.message
        assert h.port.submissions == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_delta_code2wav_output_becomes_24k_audio_and_text_deltas() -> None:
    h = await open_personaplex_harness()
    try:
        await h.run(frame())
        request_id = h.stage0_request_id(epoch=0)

        first = await h.deliver_and_settle(code2wav_output(request_id, samples=FRAME_SIZE, text="he"), stage_id=1)
        second = await h.deliver_and_settle(code2wav_output(request_id, samples=FRAME_SIZE, text="hello"), stage_id=1)

        assert types(first)[0] == "response.created"
        delta = find(first, "response.output_audio.delta")
        assert delta.delta == f"wav-{FRAME_SIZE}"
        assert delta.sample_rate_hz == SAMPLE_RATE
        assert find(first, "response.output_audio_transcript.delta").delta == "he"
        assert h.session.active_response_id is not None

        [delta_2] = [event for event in second if event.type == "response.output_audio.delta"]
        assert delta_2.delta == f"wav-{FRAME_SIZE}"
        assert find(second, "response.output_audio_transcript.delta").delta == "llo"
        assert not [event for event in second if event.type == "response.created"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_talker_captions_do_not_consume_stage0_or_close_the_audio_response() -> None:
    h = await open_personaplex_harness()
    try:
        await h.run(frame())
        request_id = h.stage0_request_id(epoch=0)
        h.runner.plugin.data_plane._text_pieces = ("", " Hello", " world", "")

        def talker_output(ids):
            completion = CompletionOutput(index=0, text="", token_ids=ids[-1:], cumulative_logprob=None, logprobs=None)
            completion.cumulative_token_ids = ids
            return OmniRequestOutput(request_id=request_id, stage_id=0, finished=False, outputs=[completion])

        assert h.deliver(talker_output([0, 1]), stage_id=0, segment_finished=True) is False
        first = await h.settle()
        response_id = h.session.active_response_id
        assert response_id is not None
        assert find(first, "response.output_audio_transcript.delta").delta == " Hello"
        repeated = await h.deliver_and_settle(talker_output([0, 1, 3]), stage_id=0)
        assert "response.output_audio_transcript.delta" not in types(repeated)
        second = await h.deliver_and_settle(talker_output([0, 1, 3, 2]), stage_id=0)
        assert find(second, "response.output_audio_transcript.delta").delta == " world"
        audio = await h.deliver_and_settle(code2wav_output(request_id, samples=FRAME_SIZE, text=""), stage_id=1)
        assert find(audio, "response.output_audio.delta").response_id == response_id
        assert "response.done" not in types(first + second + audio)
        assert h.runner.plugin.project_intermediate_output(stage_id=0, output=None, context=None)
        assert not h.runner.plugin.project_intermediate_output(stage_id=1, output=None, context=None)
        cancelled = await h.run(commands.CancelResponse())
        final = find(cancelled, "response.output_audio_transcript.done")
        deltas = [
            e.delta for e in first + repeated + second + audio if e.type == "response.output_audio_transcript.delta"
        ]
        assert final.response_id == response_id
        assert final.transcript == "".join(deltas) == " Hello world"
        h.runner.plugin.data_plane.close_session(SESSION_ID, active_request_id=request_id)
        assert not h.runner.plugin.data_plane._text_offsets
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancel_restarts_the_epoch_and_the_next_frame_replays_the_prefill() -> None:
    h = await open_personaplex_harness()
    try:
        await h.run(frame())
        old_request_id = h.stage0_request_id(epoch=0)
        await h.deliver_and_settle(code2wav_output(old_request_id, samples=FRAME_SIZE, text="he"), stage_id=1)

        cancelled = await h.run(commands.CancelResponse())
        await h.run(frame())

        assert h.session.epoch == 1
        assert "audio.cancelled" in types(cancelled) or "response.done" in types(cancelled)
        assert ([old_request_id], True) in h.port.cleanups
        assert h.port.submissions[-1].context.request_id == h.stage0_request_id(epoch=1)
        assert submitted_duplex(h.port)[-1]["seq"] == 1
        assert len(h.port.submissions[-1].prompt["prompt_token_ids"]) == 1 + PREFILL_SLOTS
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_close_aborts_the_stage0_request() -> None:
    h = await open_personaplex_harness()
    await h.run(frame())
    request_id = h.stage0_request_id(epoch=0)

    await h.run(commands.CloseSession(reason="client_close"))

    assert h.port.cleanups == [([request_id], True)]
    await close_harness(h)
