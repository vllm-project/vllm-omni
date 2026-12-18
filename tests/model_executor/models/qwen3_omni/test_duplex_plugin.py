# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import ast
import asyncio
import base64
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.config import ModelConfig

from tests.engine.duplex.test_session_runner import (
    SESSION_ID,
    Harness,
    RecordingStagePort,
    _speech_then_stop,
    append_audio,
    tts_output,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.commands import (
    AckPlayback,
    AppendAudio,
    BargeIn,
    CancelResponse,
    ClearInput,
    ClearOutputAudio,
    CloseSession,
    Commit,
    CreateItem,
    CreateResponse,
    DeleteItem,
    UpdateSession,
)
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import InputCommitted, InputTranscriptionCompleted, InputTranscriptionFailed
from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage, OpenDuplexSessionMessage
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session import history_calibration as history_calibration_module
from vllm_omni.engine.duplex.session.history_calibration import HistoryCalibrationPolicy
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.engine.duplex.session.tool_calls import ToolCallOrigin, ToolCallState
from vllm_omni.entrypoints.duplex_omni import _SessionRecognizer
from vllm_omni.entrypoints.transcription import SameModelTranscriber, TranscriptionStage
from vllm_omni.model_executor.models.qwen3_omni.duplex.input import QwenPcmBuffer
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import MAX_PROMPT_IMAGES, Qwen3OmniDuplexPlugin
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.protocol.realtime.items import normalize_conversation_item

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _without_src(messages):
    return [{key: value for key, value in message.items() if key != "_src"} for message in messages]


def test_buffer_commit_and_rollback_preserve_all_samples():
    buffer = QwenPcmBuffer()
    raw = np.ones(101, dtype="<f4").tobytes()
    payload = {"audio": base64.b64encode(raw).decode(), "format": "pcm_f32le", "sample_rate_hz": 16000}
    assert buffer.prepare_append(payload, operation_id="a", chunk_period_ms=1000, allow_emit=True) is None
    reservation = buffer.prepare_commit(operation_id="c", chunk_period_ms=1000)
    assert base64.b64decode(reservation.payload["audio"]) == raw
    reservation.rollback()
    assert buffer.pending_byte_count == len(raw)
    final = buffer.prepare_commit(operation_id="d", chunk_period_ms=1000)
    final.commit()
    assert not buffer.has_pending() and not buffer.has_reserved()


def test_buffer_refuses_video_frames_and_points_at_the_openai_interface():
    buffer = QwenPcmBuffer()
    payload = {
        "audio": base64.b64encode(np.ones(16, dtype="<f4").tobytes()).decode(),
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "video_frames": ["a-frame"],
    }
    with pytest.raises(ValueError, match="input_image"):
        buffer.prepare_append(payload, operation_id="first", chunk_period_ms=200, allow_emit=True)
    # The refusal must not swallow the audio it was sent with.
    assert not buffer.has_pending()

    del payload["video_frames"]
    buffer.prepare_append(payload, operation_id="second", chunk_period_ms=200, allow_emit=True)
    committed = buffer.prepare_commit(operation_id="second-commit", chunk_period_ms=200)
    assert "video_frames" not in committed.payload
    committed.commit()


def test_capabilities_advertise_image_items_not_append_frames():
    """Clients choose how to send frames from these fields; they must match the buffer's refusal."""
    caps = Qwen3OmniDuplexPlugin(lambda audio, *args: "AAAA").capabilities(max_sessions=1)
    assert caps.supports_image_input
    assert not caps.accepts_input_modality("video")
    assert caps.validate_append_modalities(has_audio=True, has_video=True) == (
        "This duplex model does not accept video_frames"
    )
    assert caps.validate_append_modalities(has_audio=True, has_video=False) is None


async def open_qwen(
    *,
    collect_stats=False,
    calibrate=None,
    calibration_timeout_ms=1000,
    history_max_bytes=8 * 1024 * 1024,
    requires_audio=True,
    history_policy=None,
    clock=None,
    recognizer=None,
    max_sessions=1,
    **config_overrides: Any,
):
    plugin = Qwen3OmniDuplexPlugin(lambda audio, *args: "AAAA")
    if calibrate is not None:
        plugin.history_calibrator = lambda config: HistoryCalibrationPolicy(calibrate, requires_audio=requires_audio)
        plugin.data_plane.retain_history_audio = requires_audio
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kw: repr(messages))
    port = RecordingStagePort(stage_count=3)
    output: asyncio.Queue[Any] = asyncio.Queue()
    results: asyncio.Queue[Any] = asyncio.Queue()
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
    manager = DuplexSessionManager(
        plugin=plugin,
        stage_port=port,
        output_sink=output,
        result_sink=results,
        runtime_config=DuplexSessionRuntimeConfig(
            max_sessions=max_sessions,
            model_custom_options={} if history_policy is None else {"history_policy": history_policy},
            collect_stats=collect_stats,
            history_calibration_timeout_ms=calibration_timeout_ms,
            history_audio_max_bytes_per_session=history_max_bytes,
        ),
        model_config=None,
        clock=clock,
    )
    config = DuplexSessionConfig(model="qwen", modalities=["text", "audio"], overlap_policy="barge_in_on_speech")
    for key, value in config_overrides.items():
        setattr(config, key, value)
    await manager.handle(
        OpenDuplexSessionMessage(
            control_id="open",
            session_id=SESSION_ID,
            session_config=config,
            output_buffer=output_buffer,
            recognizer=recognizer,
        )
    )
    result = await asyncio.wait_for(results.get(), timeout=5)
    assert result.ok, result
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


def _session_recognizer(mocker):
    model = mocker.Mock(supported_languages={"en": "English", "de": "German"})
    model.get_speech_to_text_config.return_value = SimpleNamespace(sample_rate=16000, max_audio_clip_s=30)
    transcriber = SameModelTranscriber(mocker.Mock(), TranscriptionStage(0, object(), model), {"qwen"})
    mocker.patch.object(transcriber, "transcribe_committed")
    return _SessionRecognizer(transcriber, "qwen")


def _captions(events):
    return [event for event in events if isinstance(event, (InputTranscriptionCompleted, InputTranscriptionFailed))]


@pytest.mark.asyncio
async def test_transcription_updates_echo_only_accepted_settings(mocker):
    recognizer = _session_recognizer(mocker)
    h = await open_qwen(recognizer=recognizer)
    try:

        async def update(patch, expected):
            (ack,) = await h.run(UpdateSession(patch=patch))
            assert ack.type == "session.updated"
            assert ack.session["input_audio_transcription"] == expected
            assert ack.session["audio"]["input"]["transcription"] == expected

        spec = {"language": "de", "prompt": "Anna"}
        accepted = {"model": "qwen", **spec}
        await update({"audio": {"input": {"transcription": spec}}}, accepted)
        await update({"instructions": "brief"}, accepted)
        for invalid in ({"model": "other"}, {"language": "xx"}, {"delay": "low"}):
            (error,) = await h.run(UpdateSession(patch={"instructions": "lost", "input_audio_transcription": invalid}))
            assert error.type == "error" and error.code == "bad_event"
            assert h.session.config.instructions == "brief"
            assert h.session.as_public_dict()["input_audio_transcription"] == accepted
        await update({"input_audio_transcription": {"language": "en"}}, {"model": "qwen", "language": "en"})
        await update({"audio": {"input": {"transcription": None}}}, None)
        await h.run(append_audio())
        events = await h.run(Commit(final=True, create_response=True))
        assert any(isinstance(event, InputCommitted) for event in events)
        assert len(h.port.submissions) == 1 and not _captions(events)
        recognizer.recognizer.transcribe_committed.assert_not_awaited()
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_supplied_transcript_is_published_once_even_without_recognition(mocker, enabled):
    recognizer = _session_recognizer(mocker) if enabled else None
    h = await open_qwen(recognizer=recognizer)
    try:
        (reply,) = await h.run(UpdateSession(patch={"input_audio_transcription": {}}))
        if enabled:
            assert reply.type == "session.updated"
        else:
            assert reply.type == "error" and reply.code == "bad_event"
            assert h.session.as_public_dict()["input_audio_transcription"] is None
        await h.run(replace(append_audio(), hints={"transcript": "provided"}))
        events = await h.run(Commit(final=True, create_response=False))
        (caption,) = _captions(events)
        assert caption.transcript == "provided"
        index = events.index(caption)
        assert events[index - 1].type == "input_audio_buffer.committed"
        assert events[index - 1].item_id == caption.item_id
        assert events[index + 1].type == "conversation.item.done"
        assert h.session.input_audio_part(caption.item_id)["transcript"] == "provided"
        if enabled:
            recognizer.recognizer.transcribe_committed.assert_not_awaited()
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_manual_commits_recognize_separate_recordings_and_answer_selected_audio(mocker):
    recognizer = _session_recognizer(mocker)
    recognize = recognizer.recognizer.transcribe_committed
    recognize.side_effect = [("first", 1.0), ("second", 1.0)]
    h = await open_qwen(recognizer=recognizer)
    try:
        await h.run(UpdateSession(patch={"audio": {"input": {"transcription": {"language": "en"}}}}))
        item_ids = []
        for value, text in ((0.25, "first"), (0.5, "second")):
            await h.run(append_audio(value=value))
            events = await h.run(Commit(final=True, create_response=False))
            (committed,) = [e for e in events if isinstance(e, InputCommitted)]
            (completed,) = _captions(events)
            assert events.index(committed) < events.index(completed)
            assert completed.item_id == committed.item_id
            assert completed.transcript == h.session.input_audio_part(committed.item_id)["transcript"] == text
            assert completed.usage == {"type": "duration", "seconds": 1.0}
            item_ids.append(committed.item_id)
            parts, settings, _ = recognize.await_args.args
            assert settings == {"model": "qwen", "language": "en"}
            (part,) = parts
            assert part["format"] == "pcm_f32le" and part["sample_rate_hz"] == 16000
            np.testing.assert_array_equal(
                np.frombuffer(base64.b64decode(part["audio"]), dtype="<f4"), np.full(16000, value)
            )
        assert not h.port.submissions
        await h.run(CreateResponse(options={"metadata": {"input_item_id": item_ids[0]}}))
        (audio,) = h.port.submissions[-1].prompt["multi_modal_data"]["audio"]
        np.testing.assert_array_equal(audio[0], np.full(16000, 0.25))
        pending = h.runner.model_state.committed_audio_payload
        assert pending["realtime_item_id"] == item_ids[1]
        np.testing.assert_array_equal(
            np.frombuffer(base64.b64decode(pending["audio"]), dtype="<f4"), np.full(16000, 0.5)
        )
        assert recognize.await_count == 2
        assert len({call.args[2] for call in recognize.await_args_list}) == 2
        assert len(_captions(h.events)) == 2
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_manual_caption_during_active_response_keeps_its_own_audio(mocker):
    recognizer = _session_recognizer(mocker)
    backend = recognizer.recognizer.transcribe_committed
    backend.return_value = ("second", 1.0)
    h = await open_qwen(recognizer=recognizer)
    try:
        await h.run(UpdateSession(patch={"turn_detection": None}))
        await h.run(append_audio(value=0.25))
        await h.run(Commit(final=True, create_response=True))
        response_id = h.session.active_response_id
        assert response_id is not None

        await h.run(UpdateSession(patch={"input_audio_transcription": {}}))
        # Explicit listen buffers speech without advancing the overlap counter.
        await h.run(replace(append_audio(value=0.5), hints={"overlap_action": "listen"}))
        assert h.session.overlap_speech_ms == 0
        events = await h.run(Commit(final=True, create_response=False, realtime_item_id="second"))
        (caption,) = _captions(events)
        assert (caption.item_id, caption.transcript) == ("second", "second")
        (part,) = backend.await_args.args[0]
        assert base64.b64decode(part["audio"]) == append_audio(value=0.5).audio
        assert h.session.active_response_id == response_id and len(h.port.submissions) == 1

        await h.run(CancelResponse(response_id=response_id))
        pending = h.runner.model_state.committed_audio_payload
        assert pending["realtime_item_id"] == "second"
        assert pending["audio"] == part["audio"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "empty", "failure", "cancelled"])
async def test_vad_answer_starts_before_transcription_finishes(mocker, outcome):
    started = asyncio.Event()
    release = asyncio.Event()

    async def recognize(parts, settings, request_id):
        started.set()
        await release.wait()
        if outcome == "failure":
            raise RuntimeError("private detail")
        if outcome == "cancelled":
            raise asyncio.CancelledError
        return (" " if outcome == "empty" else "hello", 1.0)

    recognizer = _session_recognizer(mocker)
    recognizer.recognizer.transcribe_committed.side_effect = recognize
    h = await open_qwen(recognizer=recognizer)
    try:
        await h.run(UpdateSession(patch={"input_audio_transcription": {"language": "en"}}))
        h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio(value=0.25))
        # Harness.settle waits for all background tasks, including this held job.
        h.port.submit_gate = asyncio.Event()
        h.port.submit_gate.set()
        h.submit(append_audio(is_speech=False, value=0.0))
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.wait_for(h.port.submit_started.wait(), timeout=5)
        (answer,) = h.port.submissions
        (audio,) = answer.prompt["multi_modal_data"]["audio"]
        np.testing.assert_array_equal(audio[0][:16000], np.full(16000, 0.25))
        release.set()
        events = await h.settle()
        (commit,) = [event for event in events if isinstance(event, InputCommitted)]
        (terminal,) = _captions(events)
        assert events.index(commit) < events.index(terminal)
        assert (terminal.item_id, terminal.content_index) == (commit.item_id, 0)
        assert not h.runner._recognition_jobs
        assert h.session.active_request_id == answer.context.request_id
        if outcome == "success":
            assert terminal.transcript == "hello"
        else:
            assert terminal.error["code"] == ("transcription_empty" if outcome == "empty" else "transcription_error")
            assert "private detail" not in str(terminal.error)
            assert "transcript" not in h.session.input_audio_part(commit.item_id)
    finally:
        release.set()
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_queued_captions_keep_commit_settings_and_reject_only_overflow(mocker, monkeypatch):
    monkeypatch.setattr("vllm_omni.engine.duplex.session.runner.MAX_PENDING_TRANSCRIPTIONS", 2)
    started = asyncio.Event()
    release = asyncio.Event()

    async def recognize(parts, settings, request_id):
        started.set()
        await release.wait()
        return settings["language"], 1.0

    recognizer = _session_recognizer(mocker)
    backend = recognizer.recognizer.transcribe_committed
    backend.side_effect = recognize
    h = await open_qwen(recognizer=recognizer)
    try:
        for item_id, language, value in (("first", "en", 0.25), ("queued", "de", 0.5), ("overflow", "en", 0.75)):
            h.submit(UpdateSession(patch={"input_audio_transcription": {"language": language}}))
            h.submit(append_audio(value=value))
            h.submit(Commit(final=True, create_response=False, realtime_item_id=item_id))
            if item_id == "first":
                await asyncio.wait_for(started.wait(), timeout=5)

        # The overflow event proves all three commits landed before the first job finished.
        while True:
            event = await asyncio.wait_for(h.output_buffer.get(), timeout=5)
            assert event is not None and event.type != "error"
            assert not isinstance(event, InputTranscriptionCompleted)
            if isinstance(event, InputTranscriptionFailed):
                assert (event.item_id, event.error["code"]) == ("overflow", "transcription_queue_full")
                break
        assert backend.await_count == 1
        assert set(h.runner._recognition_jobs) == {"first", "queued"}
        release.set()
        completed = _captions(await h.settle())
        assert [(event.item_id, event.transcript) for event in completed] == [("first", "en"), ("queued", "de")]
        assert backend.await_count == 2
        # The answer buffer merged all three commits while the first job waited.
        for call, value in zip(backend.await_args_list, (0.25, 0.5), strict=True):
            (part,) = call.args[0]
            assert base64.b64decode(part["audio"]) == append_audio(value=value).audio
        assert not h.runner._recognition_jobs
        assert "transcript" not in h.session.input_audio_part("overflow")
    finally:
        release.set()
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_transcription_timeout_keeps_the_committed_audio_answerable(mocker, monkeypatch):
    monkeypatch.setattr("vllm_omni.engine.duplex.session.runner.TRANSCRIPTION_TIMEOUT_S", 0)
    recognizer = _session_recognizer(mocker)
    h = await open_qwen(recognizer=recognizer)
    try:
        await h.run(UpdateSession(patch={"input_audio_transcription": {}}))
        await h.run(append_audio(value=0.25))
        events = await h.run(Commit(final=True, create_response=False))
        (commit,) = [event for event in events if isinstance(event, InputCommitted)]
        (failure,) = _captions(events)
        assert (failure.item_id, failure.error["code"]) == (commit.item_id, "transcription_error")
        assert not h.runner._recognition_jobs
        await h.run(CreateResponse(options={"metadata": {"input_item_id": commit.item_id}}))
        (answer,) = h.port.submissions
        (audio,) = answer.prompt["multi_modal_data"]["audio"]
        np.testing.assert_array_equal(audio[0], np.full(16000, 0.25))
        assert len(_captions(h.events)) == 1
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("retire", ["delete", "shutdown"])
async def test_retiring_one_session_does_not_cancel_another_sessions_same_item(mocker, retire):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def recognize(parts, settings, request_id):
        if settings["language"] == "de":
            return "zweite", 1.0
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    recognizer = _session_recognizer(mocker)
    recognize_audio = recognizer.recognizer.transcribe_committed
    recognize_audio.side_effect = recognize
    h = await open_qwen(recognizer=recognizer, max_sessions=2)
    try:
        await h.run(UpdateSession(patch={"input_audio_transcription": {"language": "en"}}))
        await h.run(append_audio())
        commit = Commit(final=True, create_response=False, realtime_item_id="shared")
        h.submit(commit)
        await asyncio.wait_for(started.wait(), timeout=5)
        output = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
        await h.manager.handle(
            OpenDuplexSessionMessage(
                control_id="second-open",
                session_id="second",
                session_config=DuplexSessionConfig(
                    model="qwen", extra_body={"realtime_input_audio_transcription": {"language": "de"}}
                ),
                output_buffer=output,
                recognizer=recognizer,
            )
        )
        result = await asyncio.wait_for(h.results.get(), timeout=5)
        assert result.ok, result
        for command in (append_audio(value=0.5), commit):
            h.manager.dispatch(DuplexSessionCommandMessage(session_id="second", command=command))
        while True:
            event = await asyncio.wait_for(output.get(), timeout=5)
            assert event is not None and event.type != "error"
            if isinstance(event, InputTranscriptionCompleted):
                assert (event.session_id, event.item_id, event.transcript) == ("second", "shared", "zweite")
                break
        first, second = recognize_audio.await_args_list
        assert first.args[2] != second.args[2]
        assert "transcript" not in h.session.input_audio_part("shared")
        if retire == "delete":
            h.submit(DeleteItem(item_id="shared"))
        else:
            h.submit(CloseSession(reason="finished"))
        await asyncio.wait_for(cancelled.wait(), timeout=5)
        assert not _captions(await h.settle())
        assert not h.runner._recognition_jobs
        assert h.manager.runners["second"].session.input_audio_part("shared")["transcript"] == "zweite"
        if retire == "delete":
            assert h.session.input_audio_part("shared") is None
            await h.run(UpdateSession(patch={"input_audio_transcription": {"language": "de"}}))
            await h.run(append_audio())
            (replacement,) = _captions(await h.run(commit))
            assert (replacement.item_id, replacement.transcript) == ("shared", "zweite")
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_explicit_insertion_keeps_model_and_projected_order():
    h = await open_qwen()
    try:

        async def create(key, predecessor=None):
            item = normalize_conversation_item(
                {"type": "message", "role": "user", "id": key, "content": [{"type": "input_text", "text": key}]}
            )
            return await h.run(CreateItem(item=item, previous_item_id=predecessor))

        for key, predecessor in [("last", None), ("first", "root"), ("middle", "first"), ("tail", None)]:
            events = await create(key, predecessor)
            (created,) = [e for e in events if e.type == "conversation.item.created"]
            assert created.item["id"] == key
            assert created.previous_item_id == {"last": None, "first": None, "middle": "first", "tail": "last"}[key]
        for key, predecessor in [("rejected", "unknown"), ("first", None)]:
            assert [e.type for e in await create(key, predecessor)] == ["error"]
        _, ids = h.session.history_for_prompt()
        assert ids == tuple(h.runner._require_projector().conversation_items) == ("first", "middle", "last", "tail")
    finally:
        await h.manager.shutdown()


def _register_exposed_call(
    h,
    call_id: str,
    *,
    name: str = "get_weather",
    arguments: str = '{"city":"Paris"}',
    note: bool = True,
) -> None:
    """Record the call the session publishes, not a history item.

    Admission reads the ledger. Stuffing ``conversation_items`` does not
    expose a call. ``note`` is false when the test already stored the Qwen
    history anchor at an earlier length.
    """
    h.runner.tool_calls.register(
        ToolCallOrigin(
            call_id=call_id,
            epoch=h.session.epoch,
            turn_id=h.session.turn_id,
            response_id=f"resp_{call_id}",
            item_id=f"item_{call_id}",
            name=name,
            arguments=arguments,
        )
    )
    if not note:
        return
    noted = h.runner.plugin.note_published_function_call(
        h.session.runtime_config,
        call_id=call_id,
        history_len=len(h.session.history),
    )
    if noted is not None:
        h.session.replace_runtime_config(noted)


async def _publish_call(
    h,
    call_id: str,
    *,
    name: str = "get_weather",
    arguments: str = '{"city":"Paris"}',
) -> None:
    """Publish through ``_expose_function_call``, the session's real path.

    That records the ledger origin, stores the Qwen anchor, and emits
    ``function_call.done``. Calling ``register`` by itself can drift from
    the ids and ordering production uses.
    """
    await h.runner.model._expose_function_call({"call_id": call_id, "name": name, "arguments": arguments})
    await h.settle()


def _published_call(events, call_id: str):
    return [
        event
        for event in events
        if event.type == "response.function_call_arguments.done" and getattr(event, "call_id", None) == call_id
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("predecessor", ["user", "item_response"])
async def test_filling_response_slot_rebases_call_after_inserted_message(predecessor):
    h = await open_qwen()
    try:

        async def create(key, previous=None):
            item = normalize_conversation_item(
                {"type": "message", "role": "user", "id": key, "content": [{"type": "input_text", "text": key}]}
            )
            await h.run(CreateItem(item=item, previous_item_id=previous))

        await create("user")
        h.session.reserve_history_item("item_response")
        h.runner.emit({"type": "response.created", "response_id": "response", "modalities": ["text"]})
        await _publish_call(h, "call")
        await create("new", predecessor)
        assert h.session.runtime_config["qwen_call_anchors"]["call"] == 2
        h.session._store_history_item_message("item_response", {"role": "assistant", "content": "reply"})
        _, ids = h.session.history_for_prompt()
        assert ids == (("user", "new", "item_response") if predecessor == "user" else ("user", "item_response", "new"))
        assert h.session.runtime_config["qwen_call_anchors"]["call"] == 3
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_parsed_qwen_call_registers_the_publish_anchor():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "Paris"})
        await h.runner.model._send_one_model_output_event(
            {
                "qwen_function_call": {
                    "call_id": "call_paris",
                    "name": "get_weather",
                    "arguments": {"city": "Paris"},
                }
            }
        )
        published = await h.settle()
        done = _published_call(published, "call_paris")
        assert len(done) == 1
        assert done[0].arguments == '{"city": "Paris"}'
        record = h.runner.tool_calls.record("call_paris")
        assert record is not None and record.origin.arguments == '{"city": "Paris"}'
        assert h.session.runtime_config["qwen_call_anchors"]["call_paris"] == 1
        created = await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_paris", "output": "18C"}
                ),
            )
        )
        assert not any(getattr(event, "code", None) for event in created)
        turns = h.session.runtime_config["qwen_tool_turns"]
        assert turns[0]["history_len"] == 1
        assert turns[0]["messages"][1]["content"] == "18C"
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_conversation_history_alone_does_not_expose_a_call():
    h = await open_qwen()
    try:
        projector = h.runner.out.require_projector()
        projector.conversation_items["item_call"] = {
            "type": "function_call",
            "call_id": "call_x",
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        }
        created = await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_x", "output": "18C"}
                ),
            )
        )
        assert any(getattr(event, "code", None) == "invalid_function_call_output" for event in created)
        assert "conversation.item.created" not in [event.type for event in created]
        assert not h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        started = await h.run(CreateResponse())
        assert any(getattr(event, "code", None) == "response_create_without_input" for event in started)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_nonserializable_arguments_are_not_published():
    h = await open_qwen()
    try:
        await h.runner.model._send_one_model_output_event(
            {"function_call": True, "call_id": "call_1", "name": "get_weather", "arguments": object()}
        )
        events = await h.settle()
        assert any(getattr(event, "code", None) == "invalid_function_call" for event in events)
        assert _published_call(events, "call_1") == []
        assert h.runner.tool_calls.record("call_1") is None
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_note_published_failure_closes_the_unpublished_call():
    h = await open_qwen()
    try:

        def boom(*args, **kwargs):
            raise RuntimeError("anchor failed")

        h.runner.plugin.note_published_function_call = boom
        await h.runner.model._expose_function_call({"call_id": "call_paris", "name": "get_weather", "arguments": "{}"})
        events = await h.settle()
        assert any(getattr(event, "code", None) == "tool_call_registration_failed" for event in events)
        assert _published_call(events, "call_paris") == []
        assert any(event.type == "session.closed" for event in events)
        assert h.runner.tool_calls.record("call_paris") is None
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("collect_stats", "history_policy"), [(False, None), (True, None), (True, "recent")])
async def test_session_stats_tag_the_qwen_prompt_for_stage_work(collect_stats, history_policy):
    from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer

    h = await open_qwen(collect_stats=collect_stats, history_policy=history_policy)
    try:
        assert h.manager.runtime_config.model_custom_options == (
            {} if history_policy is None else {"history_policy": history_policy}
        )
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        chunk = perf_chunk_from_buffer(prompt.get("model_intermediate_buffer"))
        if collect_stats:
            assert h.session.perf is not None
            (turn,) = h.session.perf.snapshot()["turns"]
            assert chunk == (turn["epoch"], turn["chunks"][0]["seq"])
        else:
            assert chunk is None
            assert "model_intermediate_buffer" not in prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_session_voice_is_forwarded_to_the_talker_speaker_field():
    """session.update voice must reach the Talker as additional_information.speaker.

    The chat-completions path puts the requested voice into
    ``prompt["additional_information"]["speaker"]`` and the thinker→talker
    stage processor forwards it; the duplex plan is the only other prompt
    producer, so it must set the same field (#8815). Re-targeting is only
    legal while no audio output has started; the harness never plays audio,
    which is exactly the pre-audio window these assertions cover.
    """
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"voice": " Chelsie "}))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        assert prompt["additional_information"]["speaker"] == ["chelsie"]

        # Still before any audio output: re-targeting the following turns is legal.
        await h.run(UpdateSession(patch={"voice": "Ethan"}))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        assert prompt["additional_information"]["speaker"] == ["ethan"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_open_session_voice_is_forwarded_to_the_talker_speaker_field():
    h = await open_qwen(voice="Aiden")
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        assert prompt["additional_information"]["speaker"] == ["aiden"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_nested_session_voice_is_forwarded_to_the_talker_speaker_field():
    """GA-shaped clients carry the voice under ``audio.output.voice``."""
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"audio": {"output": {"voice": " Chelsie "}}}))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        assert prompt["additional_information"]["speaker"] == ["chelsie"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_unsupported_session_voice_is_rejected_and_keeps_the_previous_one():
    h = await open_qwen(voice="chelsie")
    h.manager.plugin._supported_speakers = {"chelsie", "ethan"}
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert h.port.submissions[-1].prompt["additional_information"]["speaker"] == ["chelsie"]

        events = await h.run(UpdateSession(patch={"voice": "nova"}))
        errors = [e.to_realtime() for e in events if e.to_realtime().get("type") == "error"]
        assert errors, events
        assert "Invalid speaker" in str(errors[0])
        assert h.session.config.voice == "chelsie"

        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert h.port.submissions[-1].prompt["additional_information"]["speaker"] == ["chelsie"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_clearing_session_voice_drops_the_speaker_field():
    h = await open_qwen(voice="chelsie")
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert h.port.submissions[-1].prompt["additional_information"]["speaker"] == ["chelsie"]

        # Clearing is a voice change like any other; before audio output it is
        # legal and simply falls back to the Talker default. After playback the
        # guard rejects it — see the companion test below.
        await h.run(UpdateSession(patch={"voice": None}))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert "additional_information" not in h.port.submissions[-1].prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_voice_update_after_audio_output_is_rejected_and_keeps_the_speaker():
    """Once audio has played, setting or clearing the voice must be rejected.

    The harness passes updates with ``audio_started=False`` elsewhere; this
    test plays and acknowledges an answer first, so the config guard is on
    the production path and the session keeps its original speaker.
    """
    h = await open_qwen(voice="chelsie")
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert h.session.playback.sent_ms > 0

        for patch in ({"voice": "Ethan"}, {"voice": None}):
            events = await h.run(UpdateSession(patch=patch))
            errors = [e.to_realtime() for e in events if e.to_realtime().get("type") == "error"]
            assert errors, events
            assert "voice" in str(errors[0])
        assert h.session.config.voice == "chelsie"

        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        assert prompt["additional_information"]["speaker"] == ["chelsie"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_round_trip_voice_update_after_playback_is_a_no_op():
    """Realtime clients resend the whole session object, voice field included.

    A voice-less session echoes ``"voice": null``, so after playback every
    later update — temperature, turn detection — must still go through
    instead of being rejected as a voice change. The next turn keeps the
    Talker default (no speaker field).
    """
    h = await open_qwen()
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert h.session.playback.sent_ms > 0

        events = await h.run(UpdateSession(patch={"voice": None, "temperature": 0.5}))
        assert not any(e.to_realtime().get("type") == "error" for e in events)
        assert h.session.config.voice is None
        assert h.session.config.temperature == 0.5

        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert "additional_information" not in h.port.submissions[-1].prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_resending_the_current_voice_after_playback_is_a_no_op():
    h = await open_qwen(voice="chelsie")
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert h.session.playback.sent_ms > 0

        # Same voice, different spelling: an echo, not a change — and the
        # stored spelling is preserved for plugins that compare it exactly.
        events = await h.run(UpdateSession(patch={"voice": " Chelsie "}))
        assert not any(e.to_realtime().get("type") == "error" for e in events)
        assert h.session.config.voice == "chelsie"

        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt
        assert prompt["additional_information"]["speaker"] == ["chelsie"]
    finally:
        await h.manager.shutdown()


def test_supported_speakers_come_from_the_talker_config():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(talker_config=SimpleNamespace(speaker_id={"Chelsie": 1, "Ethan": 2}))
    )
    plugin._load_supported_speakers(model_config)
    assert plugin._supported_speakers == {"chelsie", "ethan"}
    # A config without a speaker mapping leaves validation off, not empty-named.
    plugin2 = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin2._load_supported_speakers(SimpleNamespace(hf_config=SimpleNamespace(talker_config=SimpleNamespace())))
    assert plugin2._supported_speakers == set()
    plugin2.runtime_config_for_update(DuplexSessionConfig(voice="Nova"), {})
    # A missing model config defers the load; names stay unvalidated.
    plugin3 = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin3._load_supported_speakers(None)
    assert plugin3._supported_speakers is None
    assert plugin3.runtime_config_for_update(DuplexSessionConfig(voice="Nova"), {})["voice"] == "nova"


def test_runtime_config_voice_validation_rejects_unknown_names():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin._supported_speakers = {"chelsie"}
    assert plugin.runtime_config_for_update(DuplexSessionConfig(voice=" CHELSIE "), {})["voice"] == "chelsie"
    assert plugin.runtime_config_for_update(DuplexSessionConfig(voice=None), {})["voice"] is None
    assert plugin.runtime_config_for_update(DuplexSessionConfig(voice="  "), {})["voice"] is None
    with pytest.raises(DuplexRuntimeConfigError, match="Invalid speaker 'Nova'") as exc_info:
        plugin.runtime_config_for_update(DuplexSessionConfig(voice="Nova"), {})
    assert exc_info.value.code == "invalid_speaker"


@pytest.mark.asyncio
async def test_prepare_runtime_config_rejects_an_unknown_voice_at_open():
    """The open path loads the checkpoint speakers and validates the session voice."""
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    # ``prepare_runtime_config`` only loads a processor when this is unset.
    plugin.processor = SimpleNamespace()
    model_config = Mock(
        spec=ModelConfig,
        hf_config=SimpleNamespace(talker_config=SimpleNamespace(speaker_id={"Chelsie": 1})),
        model="qwen",
        trust_remote_code=True,
        max_model_len=4096,
        multimodal_config=None,
    )

    with pytest.raises(DuplexRuntimeConfigError, match="Invalid speaker 'nova'") as exc_info:
        await plugin.prepare_runtime_config(DuplexSessionConfig(model="qwen", voice="nova"), model_config=model_config)
    assert exc_info.value.code == "invalid_speaker"
    assert plugin._supported_speakers == {"chelsie"}

    runtime_config = await plugin.prepare_runtime_config(
        DuplexSessionConfig(model="qwen", voice=" CHELSIE "), model_config=model_config
    )
    assert runtime_config["voice"] == "chelsie"


@pytest.mark.asyncio
async def test_two_committed_turns_stream_text_and_audio_and_release_requests():
    h = await open_qwen()
    try:
        ids = []
        for i in range(2):
            await h.run(append_audio())
            assert len(h.port.submissions) == i
            await h.run(Commit(final=True, create_response=True))
            assert len(h.port.submissions) == i + 1, [e.to_realtime() for e in h.events]
            request_id = h.port.submissions[-1].context.request_id
            ids.append(request_id)
            assert h.session.active_request_id == request_id
            assert len(h.port.submissions[-1].prompt["multi_modal_data"]["audio"]) == i + 1
            text = OmniRequestOutput.from_stage_output(
                tts_output(request_id, samples=0, text="hello", finished=True),
                request_id=request_id,
                stage_id=None,
            )
            assert not h.deliver(text, stage_id=0), "Thinker output must still forward to Talker"
            await h.settle()
            assert text.finished, "projection must not mutate the output forwarded to Talker"
            assert h.session.active_response_id is not None, "Thinker finished must not end the response"
            response_id = h.session.active_response_id
            await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
            await h.run(AckPlayback(response_id=response_id, played_ms=1000))
            assert h.session.active_response_id is None
            assert h.port.cleanups[-1][0] == [request_id]
        assert len(set(ids)) == 2
        assert h.session.capabilities.as_dict()["implementation_level"] == "turn_based_duplex"
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("played_ms", [0, 500, 1000])
async def test_clear_completed_qwen_playback_allows_next_manual_turn(played_ms):
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"turn_detection": None}))
        assert h.session.config.overlap_policy == "listen_only"
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=False))
        await h.run(CreateResponse())
        old = h.port.submissions[-1].context
        response_id = h.session.active_response_id
        await h.deliver_and_settle(
            tts_output(old.request_id, samples=0, text="first answer", finished=True), stage_id=0
        )
        await h.deliver_and_settle(tts_output(old.request_id, finished=True), stage_id=2)
        if played_ms:
            await h.run(AckPlayback(response_id=response_id, played_ms=played_ms, committed_ms=played_ms))
        assert h.session.active_response_id is None
        assert h.session.playback.sent_ms == 1000

        events = await h.run(ClearOutputAudio(response_id=response_id))
        cleared = [event for event in events if event.type == "output_audio_buffer.cleared"]
        assert len(cleared) == 1
        assert cleared[0].response_id == response_id
        assert h.session.playback.sent_ms == h.session.playback.committed_ms == 0
        # Repeated clear after the queue is empty still identifies the old turn.
        repeated = await h.run(ClearOutputAudio(response_id=response_id))
        assert [event.response_id for event in repeated if event.type == "output_audio_buffer.cleared"] == [response_id]

        await h.run(append_audio(value=-0.25))
        await h.run(Commit(final=True, create_response=False))
        await h.run(CreateResponse())
        assert len(h.port.submissions) == 2, [event.to_realtime() for event in h.events]
        latest = h.port.submissions[-1]
        assert latest.context.request_id != old.request_id
        assert latest.prompt["prompt"] == repr(
            [
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": "first answer" if played_ms == 1000 else ""},
                {"role": "user", "content": [{"type": "audio"}]},
            ]
        )
        newest_audio, sample_rate = latest.prompt["multi_modal_data"]["audio"][-1]
        assert sample_rate == 16000
        np.testing.assert_array_equal(newest_audio, np.full(16000, -0.25, dtype=np.float32))

        new_response_id = h.session.active_response_id
        new_epoch = h.session.epoch
        await h.deliver_and_settle(tts_output(latest.context.request_id, finished=False), stage_id=2)
        new_playback = h.session.playback.as_dict()
        late_clear = await h.run(ClearOutputAudio(response_id=response_id))
        assert [event.response_id for event in late_clear if event.type == "output_audio_buffer.cleared"] == [
            response_id
        ]
        assert h.session.active_response_id == new_response_id
        assert h.session.active_request_id == latest.context.request_id
        assert h.session.epoch == new_epoch
        assert h.session.playback.as_dict() == new_playback
        terminals = [event for event in h.events if event.type == "response.done" and event.response_id == response_id]
        assert len(terminals) == 1 and terminals[0].status == "completed"
        assert not any(event.to_realtime().get("type") == "error" for event in h.events)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_command", [None, CancelResponse, ClearOutputAudio, BargeIn])
@pytest.mark.parametrize("next_input", [False, True])
@pytest.mark.parametrize("delete_before_ack", [False, True])
async def test_audio_without_transcript_accepts_playback_ack(cancel_command, next_input, delete_before_ack):
    h = await open_qwen()
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True), stage_id=0)
        audio = await h.deliver_and_settle(tts_output(request_id, text="", finished=cancel_command is None), stage_id=2)
        assert any(event.type == "response.output_audio.delta" for event in audio)
        if cancel_command is not None:
            await h.run(cancel_command())
            assert h.session.playback.sent_ms == 0
            assert h.session.playback_for_response(response_id).sent_ms == 1000
        assert h.session.active_response_id is None
        assert all(message["role"] == "user" for message in h.session.history)
        if next_input:
            await h.run(append_audio())
            await h.run(Commit(final=True, create_response=True))
        current_response = h.session.active_response_id
        history = h.session.history
        if delete_before_ack:
            assert h.session.delete_history_item(f"item_{response_id}") is True
            ack = await h.run(AckPlayback(response_id=response_id, played_ms=1000))
            assert ack[0].to_realtime()["error"]["code"] == "playback_item_not_found"
            assert response_id not in h.session._playback.by_response
            assert h.session.history == history
            return
        for played_ms in (500, 1000):
            ack = await h.run(AckPlayback(response_id=response_id, played_ms=played_ms))
            assert [event.type for event in ack] == ["playback.acknowledged"], [event.to_realtime() for event in ack]
            assert ack[0].details["history_committed"] is False
            assert ack[0].details["playback"]["played_ms"] == played_ms
            expected_history = history if next_input else (*history, {"role": "assistant", "content": ""})
            assert h.session.history == expected_history
            assert h.session.active_response_id == current_response
        # Fully played audio must not leave response bookkeeping behind.
        assert response_id not in h.session._playback.by_response
        assert not h.session.has_audio_only_response(response_id)
        assert f"item_{response_id}" not in h.session.pending_history_item_ids
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_cancel_drops_old_output_and_accepts_next_turn():
    h = await open_qwen()
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        old = h.port.submissions[-1].context
        await h.run(CancelResponse())
        await h.deliver_and_settle(tts_output(old.request_id, finished=True), stage_id=2, epoch=old.fence.epoch)
        assert h.session.active_response_id is None
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert len(h.port.submissions) == 2
        assert h.port.submissions[-1].context.request_id != old.request_id
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_vad_commits_and_speech_interrupts_active_qwen_response():
    h = await open_qwen()
    try:
        h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio())
        await h.run(append_audio(is_speech=False, value=0.0))
        assert len(h.port.submissions) == 1
        old = h.port.submissions[-1].context
        h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio())
        assert h.session.epoch > old.fence.epoch
        await h.run(append_audio(is_speech=False, value=0.0))
        assert len(h.port.submissions) == 2
        assert h.port.submissions[-1].context.request_id != old.request_id
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("generation_finished", [False, True])
async def test_vad_interrupts_queued_qwen_audio_and_keeps_the_new_utterance(generation_finished):
    h = await open_qwen()
    try:
        h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio(value=0.125))
        await h.run(append_audio(is_speech=False, value=0.0))
        old = h.port.submissions[-1].context
        response_id = h.session.active_response_id
        await h.deliver_and_settle(
            tts_output(old.request_id, samples=0, text="first answer", finished=True), stage_id=0
        )
        await h.deliver_and_settle(tts_output(old.request_id, samples=240000, finished=generation_finished), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000, committed_ms=1000))
        assert h.session.playback.sent_ms == 10000
        assert h.session.playback.committed_ms == 1000
        if generation_finished:
            assert h.session.active_response_id is None
            assert h.session.active_request_id is None

        h.runner.control._detector = _speech_then_stop()
        events = await h.run(append_audio(value=-0.25))
        if generation_finished:
            cleared = [event for event in events if event.type == "output_audio_buffer.cleared"]
            assert len(cleared) == 1, [event.to_realtime() for event in events]
            assert cleared[0].response_id == response_id
        else:
            assert any(event.type == "response.done" and event.status == "cancelled" for event in events)
        assert h.session.epoch > old.fence.epoch
        # Generation already completed is still completed: stopping playback
        # must not emit a second, cancelled terminal for the same response.
        terminals = [event for event in h.events if event.type == "response.done" and event.response_id == response_id]
        assert len(terminals) == 1
        assert terminals[0].status == ("completed" if generation_finished else "cancelled")

        await h.run(append_audio(is_speech=False, value=0.0))
        assert len(h.port.submissions) == 2
        latest = h.port.submissions[-1]
        assert latest.context.request_id != old.request_id
        assert latest.prompt["prompt"] == repr(
            [
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": [{"type": "audio"}]},
            ]
        )
        newest_audio, sample_rate = latest.prompt["multi_modal_data"]["audio"][-1]
        assert sample_rate == 16000
        np.testing.assert_array_equal(newest_audio, np.full(16000, -0.25, dtype=np.float32))
    finally:
        await h.manager.shutdown()


def test_audio_projector_handles_delta_tensor_lists_and_sample_rate():
    import torch

    encoded: list[tuple[Any, object]] = []

    def _encode(audio: object, rate: int, *_args: object) -> str:
        encoded.append((audio, rate))
        return "encoded"

    plugin = Qwen3OmniDuplexPlugin(_encode)
    output = SimpleNamespace(
        request_id="r",
        stage_id=2,
        finished=True,
        outputs=[],
        multimodal_output={"audio": [torch.ones(8), torch.ones(16)], "sr": [torch.tensor(24000)]},
    )
    events = list(plugin.data_plane.project({"data_plane_outputs": [output]}, context={"modalities": ["audio"]}))
    assert len(encoded) == 1 and encoded[0][0].shape == (24,)
    assert events[0]["audio_duration_ms"] == 1
    assert events[0]["end_of_turn"] is True


def test_format_history_merges_user_parts_but_preserves_empty_assistant_boundary():
    text = {"type": "text", "text": "first question"}
    image = {"type": "image"}
    audio = {"type": "audio"}
    source = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": [image]},
        {"role": "user", "content": "first question"},
        {"role": "user", "content": [audio]},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "next question"},
        {"role": "user", "content": [image, audio]},
    ]
    before = repr(source)
    assert Qwen3OmniDuplexPlugin.format_history(source) == [
        source[0],
        {"role": "user", "content": [image, text, audio]},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [image, audio, {"type": "text", "text": "next question"}]},
    ]
    assert repr(source) == before


def test_audio_byte_budget_evicts_whole_multimodal_turn():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_policy": "recent"}))
    state = plugin.create_session_state()
    first = {"role": "user", "content": [{"type": "audio_url"}]}
    image = {"role": "user", "content": [{"type": "image_url"}]}
    source = [first, image]
    plugin.prepare_prompt_config({"conversation": source}, state=state, payload={"audio": "A" * (5 * 1024 * 1024)})
    source.extend(
        [
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": [{"type": "audio_url"}]},
        ]
    )
    current = {"audio": "B" * (4 * 1024 * 1024)}
    config = plugin.prepare_prompt_config({"conversation": source}, state=state, payload=current)
    assert _without_src(config["qwen_messages"]) == [{"role": "user", "audio_payload": current}]
    assert len(state.audio_history) == 1
    assert source[1] is image


def test_audio_history_is_bounded_and_does_not_cross_sessions():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_policy": "recent"}))
    state, other = plugin.create_session_state(), plugin.create_session_state()
    history = []
    for i in range(6):
        history.append({"role": "user", "content": [{"type": "audio_url"}]})
        config = plugin.prepare_prompt_config({"conversation": history}, state=state, payload={"audio": str(i)})
        history.append({"role": "assistant", "content": f"reply-{i}"})
    assert len(state.audio_history) == 4
    assert [m["audio_payload"]["audio"] for m in config["qwen_messages"] if "audio_payload" in m] == [
        "2",
        "3",
        "4",
        "5",
    ]
    assert other.audio_history == []


@pytest.mark.parametrize("assistant_text", ["", "previous answer"])
def test_dropped_audio_removes_its_image_and_assistant(assistant_text):
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_policy": "recent"}))
    state = plugin.create_session_state()
    image = {"role": "user", "content": [{"type": "image_url"}]}
    history = [image]
    for i in range(6):
        history.append({"role": "user", "content": [{"type": "audio_url"}]})
        config = plugin.prepare_prompt_config({"conversation": history}, state=state, payload={"audio": str(i)})
        history.append({"role": "assistant", "content": assistant_text})
    assert _without_src(config["qwen_messages"]) == [
        {"role": "user", "audio_payload": {"audio": "2"}},
        {"role": "assistant", "content": assistant_text},
        {"role": "user", "audio_payload": {"audio": "3"}},
        {"role": "assistant", "content": assistant_text},
        {"role": "user", "audio_payload": {"audio": "4"}},
        {"role": "assistant", "content": assistant_text},
        {"role": "user", "audio_payload": {"audio": "5"}},
    ]


@pytest.mark.asyncio
async def test_late_playback_ack_keeps_answer_before_new_user_input():
    h = await open_qwen()
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="first answer", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
        # The unplayed answer reserves its turn without exposing unheard text.
        assert [m["role"] for m in h.session.history] == ["user", "assistant"]
        assert h.session.history[1]["content"] == ""
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        assert h.port.submissions[-1].prompt["prompt"] == repr(
            [
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": [{"type": "audio"}]},
            ]
        )
        current_response = h.session.active_response_id
        events = await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert not any(e.to_realtime().get("type") == "error" for e in events)
        assert [m["role"] for m in h.session.history] == ["user", "assistant", "user"]
        assert h.session.history[1]["content"] == "first answer"
        assert h.session.active_response_id == current_response
    finally:
        await h.manager.shutdown()


@pytest.fixture
def scripted_turn_detectors(monkeypatch):
    from vllm_omni.engine.duplex.turn_detection import SemanticTurnDetector, TurnDetectionConfig

    def build_detector(config, backend_provider=None, semantic_backend_provider=None):
        detector = (
            SemanticTurnDetector(config, turn_scorer=lambda _: 0.1)
            if config.type == "semantic_vad"
            else original_build(config, backend_provider, semantic_backend_provider)
        )
        detector.vad._frame_scorer = lambda frame: 0.95 if np.abs(frame).max() > 0.1 else 0.02
        return detector

    original_build = TurnDetectionConfig.build_detector
    monkeypatch.setattr(TurnDetectionConfig, "build_detector", build_detector)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("mode", ["semantic_vad", "server_vad"])
@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.asyncio
async def test_identical_vad_update_preserves_pending_audio(scripted_turn_detectors, nested, mode, paused):
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"turn_detection": {"type": mode}}))
        detector = h.runner.control._detector
        events = await h.run(append_audio(value=0.2, is_speech=None))
        if paused:
            pause_samples = 16000 if mode == "semantic_vad" else 3200
            events += await h.run(append_audio(samples=pause_samples, value=0.0, is_speech=None))
        assert h.runner.model_state.audio_buffer.has_pending()
        assert not h.port.submissions
        # Re-send the normalized public echo, including defaults, through either spelling.
        turn_detection = dict(h.session.as_public_dict()["turn_detection"])
        patch = (
            {"audio": {"input": {"turn_detection": turn_detection}}} if nested else {"turn_detection": turn_detection}
        )
        updated = await h.run(UpdateSession(patch=patch))
        assert [event.type for event in updated] == ["session.updated"]
        for _ in range(10):
            events += await h.run(append_audio(value=0.0, is_speech=None))
        assert sum(event.type == "input_audio_buffer.committed" for event in events) == 1
        assert sum(event.type == "input_audio_buffer.speech_started" for event in events) == 1
        assert sum(event.type == "input_audio_buffer.speech_stopped" for event in events) == 1
        assert h.runner.control._detector is detector
        assert len(h.port.submissions) == 1
        audio, rate = h.port.submissions[0].prompt["multi_modal_data"]["audio"][-1]
        assert rate == 16000
        assert np.count_nonzero(audio == np.float32(0.2)) == 16000
        expected_end_ms = 5024 if mode == "semantic_vad" else 1536
        assert audio.size == expected_end_ms * 16, "the update must not restart the silence deadline"
    finally:
        await h.manager.shutdown()


@pytest.mark.parametrize(
    "turn_detection",
    [
        {"type": "semantic_vad", "eagerness": "high"},
        {"type": "semantic_vad", "create_response": False},
        {"type": "server_vad"},
        None,
    ],
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.asyncio
async def test_vad_changes_reject_pending_input_atomically(scripted_turn_detectors, turn_detection, nested):
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"turn_detection": {"type": "semantic_vad"}}))
        await h.run(append_audio(value=0.2, is_speech=None))
        await h.run(append_audio(value=0.0, is_speech=None))
        detector = h.runner.control._detector
        config, runtime = h.session.config, dict(h.session.runtime_config)
        generation = h.session.config_generation
        pending_bytes = h.runner.model_state.audio_buffer.pending_byte_count

        def update():
            patch = (
                {"audio": {"input": {"turn_detection": turn_detection}}}
                if nested
                else {"turn_detection": turn_detection}
            )
            return UpdateSession(patch={**patch, "temperature": 0.3}, event_id="vad-update")

        rejected = await h.run(update())
        assert [event.type for event in rejected] == ["error"]
        assert rejected[0].code == "unsupported_turn_detection"
        assert rejected[0].related_event_id == "vad-update"
        assert "commit or clear" in rejected[0].message
        assert h.session.config is config and h.session.runtime_config == runtime
        assert h.session.config_generation == generation
        assert h.runner.control._detector is detector
        assert h.runner.model_state.audio_buffer.pending_byte_count == pending_bytes

        events = []
        for _ in range(10):
            events += await h.run(append_audio(value=0.0, is_speech=None))
        assert sum(event.type == "input_audio_buffer.committed" for event in events) == 1
        assert len(h.port.submissions) == 1
        audio, _ = h.port.submissions[0].prompt["multi_modal_data"]["audio"][-1]
        assert audio.size == 5024 * 16
        assert np.count_nonzero(audio == np.float32(0.2)) == 16000

        # Once the old input is committed, the same requested change can succeed.
        accepted = await h.run(update())
        assert [event.type for event in accepted] == ["session.updated"]
        assert h.session.config.temperature == 0.3
        assert h.runner.control._detector is not detector
        if turn_detection is None:
            assert h.runner.control._detector is None
        else:
            for key, value in turn_detection.items():
                assert accepted[0].session["turn_detection"][key] == value
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_enabling_vad_requires_pending_manual_input_to_be_cleared(scripted_turn_detectors):
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"turn_detection": None}))
        await h.run(append_audio(value=0.2))
        pending_bytes = h.runner.model_state.audio_buffer.pending_byte_count
        rejected = await h.run(UpdateSession(patch={"turn_detection": {"type": "semantic_vad"}}))
        assert [event.type for event in rejected] == ["error"]
        assert rejected[0].code == "unsupported_turn_detection"
        assert h.runner.control._detector is None
        assert h.runner.model_state.audio_buffer.pending_byte_count == pending_bytes

        await h.run(ClearInput())
        accepted = await h.run(UpdateSession(patch={"turn_detection": {"type": "semantic_vad"}}))
        assert [event.type for event in accepted] == ["session.updated"]
        events = await h.run(append_audio(value=0.4, is_speech=None))
        for _ in range(6):
            events += await h.run(append_audio(value=0.0, is_speech=None))
        assert sum(event.type == "input_audio_buffer.committed" for event in events) == 1
        audio, _ = h.port.submissions[0].prompt["multi_modal_data"]["audio"][-1]
        assert np.count_nonzero(audio == np.float32(0.4)) == 16000
        assert not np.any(audio == np.float32(0.2))
    finally:
        await h.manager.shutdown()


@pytest.mark.parametrize("mode", ["server_vad", "semantic_vad"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("recovery", ["clear", "commit"])
@pytest.mark.asyncio
async def test_same_config_recovery_requires_finishing_buffered_input(monkeypatch, mode, nested, recovery):
    from vllm_omni.engine.duplex.smart_turn import SemanticVADUnavailableError
    from vllm_omni.engine.duplex.vad import ServerVADUnavailableError

    h = await open_qwen()
    try:
        windows = []

        class Silero:
            def new_state(self):
                return object()

            def infer(self, frame, state):
                return (0.95 if np.abs(frame).max() > 0.1 else 0.02), state

        class SmartTurn:
            def predict(self, audio):
                windows.append(audio.copy())
                return 0.9

        failed = False

        def fail_once():
            nonlocal failed
            if not failed:
                failed = True
                error = SemanticVADUnavailableError if mode == "semantic_vad" else ServerVADUnavailableError
                raise error("one-time initialization failure")
            return SmartTurn() if mode == "semantic_vad" else Silero()

        monkeypatch.setattr(h.manager.vad_backend_provider, "get", fail_once if mode == "server_vad" else Silero)
        monkeypatch.setattr(
            h.manager.semantic_vad_backend_provider, "get", fail_once if mode == "semantic_vad" else SmartTurn
        )
        await h.run(UpdateSession(patch={"turn_detection": {"type": mode}}))
        events = await h.run(append_audio(value=0.2, is_speech=None))
        assert any(getattr(event, "code", None) == f"{mode}_unavailable" for event in events)
        assert h.runner.control._detector is None
        pending_bytes = h.runner.model_state.audio_buffer.pending_byte_count
        assert pending_bytes > 0
        config, runtime = h.session.config, dict(h.session.runtime_config)
        generation = h.session.config_generation
        turn_detection = dict(h.session.as_public_dict()["turn_detection"])
        patch = (
            {"audio": {"input": {"turn_detection": turn_detection}}} if nested else {"turn_detection": turn_detection}
        )
        rejected = await h.run(UpdateSession(patch={**patch, "temperature": 0.3}, event_id="retry-vad"))
        assert [event.type for event in rejected] == ["error"]
        assert rejected[0].code == "unsupported_turn_detection"
        assert rejected[0].related_event_id == "retry-vad"
        assert h.runner.control._detector is None
        assert h.session.config is config and h.session.runtime_config == runtime
        assert h.session.config_generation == generation
        assert h.runner.model_state.audio_buffer.pending_byte_count == pending_bytes

        finished = await h.run(ClearInput() if recovery == "clear" else Commit(final=True, create_response=False))
        assert not h.runner.model_state.audio_buffer.has_pending()
        if recovery == "commit":
            assert sum(event.type == "input_audio_buffer.committed" for event in finished) == 1
        accepted = await h.run(UpdateSession(patch=patch))
        assert [event.type for event in accepted] == ["session.updated"]
        events = await h.run(append_audio(value=0.4, is_speech=None))
        for _ in range(6):
            events += await h.run(append_audio(value=0.0, is_speech=None))
        assert sum(event.type == "input_audio_buffer.committed" for event in events) == 1
        assert len(h.port.submissions) == 1
        audio, _ = h.port.submissions[0].prompt["multi_modal_data"]["audio"][-1]
        assert np.count_nonzero(audio == np.float32(0.4)) == 16000
        # An explicit manual commit preserves A as earlier user context. Clear
        # discards it. In either case the recovered detector's new turn is B.
        assert np.count_nonzero(audio == np.float32(0.2)) == (16000 if recovery == "commit" else 0)
        if mode == "semantic_vad":
            assert len(windows) == 1
            assert np.count_nonzero(windows[0] == np.float32(0.4)) == 16000
            assert not np.any(windows[0] == np.float32(0.2))
    finally:
        await h.manager.shutdown()


@pytest.mark.parametrize("mode", ["server_vad", "semantic_vad"])
@pytest.mark.parametrize("overlap_policy", ["listen_only", "barge_in_on_speech"])
@pytest.mark.parametrize("queued_appends", [False, True])
@pytest.mark.asyncio
async def test_large_vad_append_submits_separate_audio_turns(mode, overlap_policy, queued_appends):
    from vllm_omni.engine.duplex.turn_detection import SemanticTurnDetector, TurnDetectionConfig

    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"overlap_policy": overlap_policy}))
        config = TurnDetectionConfig(type=mode)
        detector = (
            SemanticTurnDetector(config, turn_scorer=lambda _: 0.1)
            if mode == "semantic_vad"
            else config.build_detector()
        )
        detector.vad._frame_scorer = lambda frame: 0.95 if np.abs(frame).max() > 0.1 else 0.02
        h.runner.control._detector = detector
        audio = np.concatenate([np.full(16000, 0.2), np.zeros(80000), np.full(16000, 0.4), np.zeros(80000)])
        for chunk in np.split(audio, 2) if queued_appends else [audio]:
            h.submit(AppendAudio(audio=chunk.astype("<f4").tobytes(), format="pcm_f32le", sample_rate_hz=16000))
        events = await h.settle()
        assert sum(event.type == "input_audio_buffer.committed" for event in events) == 2
        assert not any(event.type == "error" for event in events)
        if overlap_policy == "listen_only":
            assert len(h.port.submissions) == 1
            first, _ = h.port.submissions[0].prompt["multi_modal_data"]["audio"][-1]
            assert np.count_nonzero(first == np.float32(0.2)) == 16000
            assert not np.any(first == np.float32(0.4))
            request_id = h.port.submissions[0].context.request_id
            await h.deliver_and_settle(tts_output(request_id, samples=0, text="first", finished=True), stage_id=0)
            await h.deliver_and_settle(tts_output(request_id, samples=0, finished=True), stage_id=2)
            assert len(h.port.submissions) == 2
        else:
            assert len(h.port.submissions) in (1, 2)
            if len(h.port.submissions) == 2:
                first, _ = h.port.submissions[0].prompt["multi_modal_data"]["audio"][-1]
                assert np.count_nonzero(first == np.float32(0.2)) == 16000
                assert not np.any(first == np.float32(0.4))
        # With barge-in, the second turn can cancel the first before its
        # background submission runs. Its audio must still be a separate turn.
        second, _ = h.port.submissions[-1].prompt["multi_modal_data"]["audio"][-1]
        assert np.count_nonzero(second == np.float32(0.4)) == 16000
        assert not np.any(second == np.float32(0.2))
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming_vad", [False, True])
async def test_finished_qwen_response_does_not_repeat_during_silence(streaming_vad):
    h = await open_qwen()
    try:
        if streaming_vad:
            from vllm_omni.engine.duplex.turn_detection import ServerTurnDetector, TurnDetectionConfig

            detector = ServerTurnDetector(TurnDetectionConfig())
            # Exercise framing, endpointing and reset across the entire response.
            # A deterministic scorer avoids requiring an ONNX artifact in CPU tests.
            detector.vad._frame_scorer = lambda frame: float(np.max(np.abs(frame)) > 0.01)
            h.runner.control._detector = detector
        else:
            h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio())
        await h.run(append_audio(is_speech=False, value=0.0))
        if not streaming_vad:
            h.runner.control._detector = None
        assert len(h.port.submissions) == 1
        request_id = h.port.submissions[0].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="story", finished=True), stage_id=0)
        for _ in range(3):
            await h.run(append_audio(is_speech=False, value=0.0))
        await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
        for _ in range(3):
            await h.run(append_audio(is_speech=False, value=0.0))
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        await h.settle()
        assert len(h.port.submissions) == 1
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert h.runner.model_state.committed_audio_payload is None
    finally:
        await h.manager.shutdown()


def test_current_audio_is_not_replaced_by_history_ending_with_assistant():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: repr(messages))
    state = plugin.create_session_state()
    first = {"audio": base64.b64encode(np.full(160, 0.1, dtype="<f4").tobytes()).decode()}
    current = {"audio": base64.b64encode(np.full(320, 0.2, dtype="<f4").tobytes()).decode()}
    history = [{"role": "user", "content": [{"type": "audio_url"}]}]
    plugin.prepare_prompt_config({"conversation": history}, state=state, payload=first)
    history.append({"role": "assistant", "content": "Previous answer"})
    config = plugin.prepare_prompt_config({"conversation": history}, state=state, payload=current)
    plan = plugin.plan_append(
        request_id="new",
        fence=None,
        session_config=config,
        runtime_config={},
        seq=1,
        turn_seq=1,
        payload=current,
        final=True,
        sampling_params=None,
    )
    audios = plan.prompt["multi_modal_data"]["audio"]
    assert len(audios) == 2
    np.testing.assert_allclose(audios[-1][0], np.full(320, 0.2, dtype="<f4"))
    assert config["qwen_messages"][-1]["audio_payload"] is current


@pytest.mark.parametrize("current_in_history", [False, True])
def test_empty_assistant_keeps_turn_boundary_in_audio_prompt(current_in_history):
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: repr(messages))
    state = plugin.create_session_state()
    first = {"audio": base64.b64encode(np.full(160, 0.1, dtype="<f4").tobytes()).decode()}
    current = {"audio": base64.b64encode(np.full(320, 0.2, dtype="<f4").tobytes()).decode()}
    history = [{"role": "user", "content": [{"type": "audio_url"}]}]
    plugin.prepare_prompt_config({"conversation": history}, state=state, payload=first)
    # Playback was interrupted before any unaligned Thinker text was committed.
    # The assistant turn still separates the old request from the new utterance.
    history.append({"role": "assistant", "content": ""})
    if current_in_history:
        history.append({"role": "user", "content": [{"type": "audio_url"}]})
    config = plugin.prepare_prompt_config({"conversation": history}, state=state, payload=current)
    plan = plugin.plan_append(
        request_id="after-interruption",
        fence=None,
        session_config=config,
        runtime_config={},
        seq=1,
        turn_seq=1,
        payload=current,
        final=True,
        sampling_params=None,
    )
    assert plan.prompt["prompt"] == repr(
        [
            {"role": "user", "content": [{"type": "audio"}]},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": [{"type": "audio"}]},
        ]
    )
    audios = plan.prompt["multi_modal_data"]["audio"]
    assert len(audios) == 2
    np.testing.assert_allclose(audios[0][0], np.full(160, 0.1, dtype="<f4"))
    np.testing.assert_allclose(audios[1][0], np.full(320, 0.2, dtype="<f4"))


@pytest.mark.asyncio
async def test_partial_playback_does_not_commit_unaligned_thinker_text():
    h = await open_qwen()
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="entire answer", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=False), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert not any(m["role"] == "assistant" for m in h.session.history)
        await h.deliver_and_settle(tts_output(request_id, samples=216000, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert [m for m in h.session.history if m["role"] == "assistant"] == [{"role": "assistant", "content": ""}]
        await h.run(AckPlayback(response_id=response_id, played_ms=10000))
        assert h.session.history[-1]["content"] == "entire answer"
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_prompt_preparation_runs_off_loop_and_cancellation_prevents_submission():
    import threading

    h = await open_qwen()
    entered, release = threading.Event(), threading.Event()
    thread_ids = []
    original = h.manager.plugin.plan_append

    def slow_plan(**kwargs):
        thread_ids.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return original(**kwargs)

    h.manager.plugin.plan_append = slow_plan
    try:
        await h.run(append_audio())
        commit = asyncio.create_task(h.run(Commit(final=True, create_response=True)))
        for _ in range(100):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set()
        assert thread_ids != [threading.get_ident()]
        await h.run(CancelResponse())
        release.set()
        await commit
        await h.settle()
        assert not h.port.submissions
    finally:
        release.set()
        await h.manager.shutdown()


def camera_frame():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def pcm16_base64(samples=16000):
    """Loud PCM16, so the projection reads it as speech rather than silence."""
    pcm = (np.sin(np.arange(samples) * 0.05) * 20000).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode()


def image_item(item_id="camera"):
    return {
        "id": item_id,
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + camera_frame()},
            {"type": "input_text", "text": "What color is this?"},
        ],
    }


@pytest.mark.asyncio
async def test_image_item_is_context_until_response_create_and_delete_removes_it():
    from vllm_omni.engine.duplex.commands import CreateResponse, DeleteItem

    h = await open_qwen()
    try:
        from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command

        await h.run(translate_realtime_command({"type": "conversation.item.create", "item": image_item()}))
        assert not h.port.submissions
        await h.run(CreateResponse())
        assert len(h.port.submissions) == 1
        prompt = h.port.submissions[-1].prompt
        assert len(prompt["multi_modal_data"]["image"]) == 1
        assert "audio" not in prompt["multi_modal_data"]
        assert "What color is this?" in prompt["prompt"]
        await h.run(CancelResponse())
        await h.run(DeleteItem(item_id="camera"))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=False))
        assert len(h.port.submissions) == 1
        await h.run(CreateResponse())
        assert "image" not in h.port.submissions[-1].prompt["multi_modal_data"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_image_context_reaches_audio_turn_and_survives_commit():
    from vllm_omni.engine.duplex.commands import CreateItem

    h = await open_qwen()
    try:
        await h.run(CreateItem(item=image_item()))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        mm = h.port.submissions[-1].prompt["multi_modal_data"]
        assert len(mm["image"]) == 1 and len(mm["audio"]) == 1
        assert any(
            isinstance(m["content"], list) and any(p.get("type") == "image_url" for p in m["content"])
            for m in h.session.history
        )
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_multiple_commits_before_response_keep_one_combined_audio_in_history():
    from vllm_omni.engine.duplex.commands import CreateItem

    h = await open_qwen()
    try:
        await h.run(append_audio(value=0.1))
        await h.run(Commit(final=True, create_response=False))
        await h.run(CreateItem(item=image_item()))
        await h.run(append_audio(value=0.2))
        await h.run(Commit(final=True, create_response=False))
        await h.run(CreateResponse())
        assert len(h.port.submissions) == 1, [e.to_realtime() for e in h.events]
        first = h.port.submissions[-1]
        audio = first.prompt["multi_modal_data"]["audio"]
        assert len(audio) == 1
        np.testing.assert_allclose(audio[0][0], np.repeat(np.array([0.1, 0.2], dtype=np.float32), 16000))
        response_id = h.session.active_response_id
        await h.deliver_and_settle(
            tts_output(first.context.request_id, samples=0, text="combined answer", finished=True), stage_id=0
        )
        await h.deliver_and_settle(tts_output(first.context.request_id, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000, committed_ms=1000))
        await h.run(append_audio(value=0.3))
        await h.run(Commit(final=True, create_response=True))
        next_audio = h.port.submissions[-1].prompt["multi_modal_data"]["audio"]
        assert len(next_audio) == 2
        np.testing.assert_array_equal(next_audio[0][0], audio[0][0])
        np.testing.assert_allclose(next_audio[1][0], 0.3)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("image_after_commit", [False, True])
async def test_multimodal_turn_is_merged_retained_and_evicted_with_its_answer(image_after_commit):
    from vllm_omni.engine.duplex.commands import CreateItem

    h = await open_qwen(history_policy="recent")
    try:
        for turn in range(6):
            if turn == 0 and not image_after_commit:
                await h.run(CreateItem(item=image_item()))
            await h.run(append_audio(value=(turn + 1) / 10))
            await h.run(Commit(final=True, create_response=False))
            assert len(h.port.submissions) == turn
            if turn == 0 and image_after_commit:
                await h.run(CreateItem(item=image_item()))
            await h.run(CreateResponse())
            submission = h.port.submissions[-1]
            prompt = submission.prompt
            messages = ast.literal_eval(prompt["prompt"])
            first_retained = max(0, turn - 3)
            assert [m["role"] for m in messages] == ["user", "assistant"] * (turn - first_retained) + ["user"]
            assert [m["content"] for m in messages if m["role"] == "assistant"] == [
                f"answer-{i}" for i in range(first_retained, turn)
            ]
            audios = prompt["multi_modal_data"]["audio"]
            assert len(audios) == turn - first_retained + 1
            for index, (audio, rate) in enumerate(audios, start=first_retained):
                assert rate == 16000
                np.testing.assert_allclose(audio, (index + 1) / 10)
            assert len(prompt["multi_modal_data"].get("image", [])) == int(first_retained == 0)
            if first_retained == 0:
                parts = messages[0]["content"]
                assert sum(p["type"] == "image" for p in parts) == 1
                assert sum(p["type"] == "audio" for p in parts) == 1
                assert {"type": "text", "text": "What color is this?"} in parts

            response_id = h.session.active_response_id
            request_id = submission.context.request_id
            await h.deliver_and_settle(
                tts_output(request_id, samples=0, text=f"answer-{turn}", finished=True), stage_id=0
            )
            await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
            await h.run(AckPlayback(response_id=response_id, played_ms=1000, committed_ms=1000))
            assert h.session.history[-1]["content"] == f"answer-{turn}"
        # Prompt eviction leaves source items individually addressable by the client.
        assert "camera" in h.session.history_item_ids
        assert not any(e.to_realtime().get("type") == "error" for e in h.events)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_image_only_item_reaches_the_prompt_the_way_the_camera_sends_it():
    """The camera sends each frame as its own item, with no text part.

    A user item used to be forwarded to the session only when it carried text
    or audio, so an image-only item was acknowledged to the client and then
    dropped. Nothing reported it and every prompt that followed was blind.
    """
    from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command

    h = await open_qwen()
    try:
        item = {
            "id": "camera_1",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": "data:image/jpeg;base64," + camera_frame()}],
        }
        await h.run(translate_realtime_command({"type": "conversation.item.create", "item": item}))
        assert [
            part
            for message in h.session.history
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part.get("type") == "image_url"
        ], "an image-only item never reached the session history"

        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        mm = h.port.submissions[-1].prompt["multi_modal_data"]
        assert len(mm["image"]) == 1 and len(mm["audio"]) == 1
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_one_item_carrying_both_speech_and_a_picture_keeps_both():
    """Audio and images leave the same item by different routes.

    The audio becomes buffered appends that a commit seals under this item's
    id; registering the spoken message there would overwrite an image stored
    under the same id, so the picture has to become its own item.
    """
    from vllm_omni.engine.duplex.commands import CreateResponse
    from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command

    h = await open_qwen()
    try:
        item = {
            "id": "mixed_1",
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:image/jpeg;base64," + camera_frame()},
                {"type": "input_audio", "audio": pcm16_base64(), "format": "pcm16", "sample_rate_hz": 16000},
            ],
        }
        await h.run(translate_realtime_command({"type": "conversation.item.create", "item": item}))
        await h.run(CreateResponse())
        mm = h.port.submissions[-1].prompt["multi_modal_data"]
        assert len(mm["image"]) == 1, "the picture was dropped on its way out of a mixed item"
        assert len(mm["audio"]) == 1
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_image_limit_rejects_atomically_and_delete_reclaims_capacity():
    from vllm_omni.engine.duplex.commands import CreateItem, DeleteItem

    h = await open_qwen(history_policy="recent")
    try:
        for i in range(8):
            await h.run(CreateItem(item=image_item(f"camera_{i}")))
        events = await h.run(CreateItem(item=image_item("overflow")))
        assert any(e.to_realtime()["type"] == "error" for e in events)
        assert len(h.session.history) == 8
        await h.run(DeleteItem(item_id="camera_0"))
        await h.run(CreateItem(item=image_item("replacement")))
        assert len(h.session.history) == 8
        assert not h.port.submissions
    finally:
        await h.manager.shutdown()


def test_prompt_holds_stored_images_to_the_stage_limit():
    """The prompt is the last guard before ``limit_mm_per_prompt``.

    A dropped image has to take its ``{"type": "image"}`` placeholder with
    it, because the processor pairs placeholders with ``mm["image"]``
    positionally.
    """
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_policy": "recent"}))
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: repr(messages))
    url = "data:image/jpeg;base64," + camera_frame()
    history: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": f"i{i}"}],
        }
        for i in range(MAX_PROMPT_IMAGES + 2)
    ]
    audio = base64.b64encode(np.full(160, 0.1, dtype="<f4").tobytes()).decode()
    history.append({"role": "user", "audio_payload": {"audio": audio}})

    plan = plugin.plan_append(
        request_id="r",
        fence=None,
        session_config={"qwen_messages": history},
        runtime_config={},
        seq=1,
        turn_seq=1,
        payload={"audio": audio},
        final=True,
        sampling_params=None,
    )

    prompt = plan.prompt
    assert len(prompt["multi_modal_data"]["image"]) == MAX_PROMPT_IMAGES
    assert prompt["prompt"].count("{'type': 'image'}") == MAX_PROMPT_IMAGES
    # Only the image part is retired; the message keeps what it said.
    assert "'i0'" in prompt["prompt"]


def test_text_only_turn_without_prepared_messages_is_refused_not_crashed():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: None)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: repr(messages))
    with pytest.raises(DuplexRuntimeConfigError):
        plugin.plan_append(
            request_id="r",
            fence=None,
            # An empty prepared list is not a missing one: it must not fall
            # back to a payload that has no audio to read.
            session_config={"qwen_messages": []},
            runtime_config={},
            seq=1,
            turn_seq=1,
            payload={"is_speech": True},
            final=True,
            sampling_params=None,
        )


@pytest.mark.asyncio
async def test_commit_all_on_done_keeps_unaligned_text_the_client_never_acks():
    h = await open_qwen()
    try:
        # The runner starts every session ack-gated; this client opts out.
        await h.run(UpdateSession(patch={"playback_commit_policy": "commit_all_on_done"}))
        assert h.session.config.playback_commit_policy == "commit_all_on_done"
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="entire answer", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=True), stage_id=2)
        # Qwen text is unaligned to its audio, but waiting for an ACK this
        # client will never send would drop the turn from history entirely.
        assert h.session.active_response_id is None
        assert h.session.history[-1]["content"] == "entire answer"
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_the_bound_request_id_is_the_one_the_stage_received():
    h = await open_qwen()
    try:
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        submitted = h.port.submissions[-1].context.request_id
        # Qwen has no resumable core request, so every turn gets its own stage
        # id. The runner names that id before the append runs and the model
        # channel names it again when it submits; they have to agree.
        assert submitted.endswith(".r.stage0-turn0"), submitted
        assert h.session.active_request_id == submitted
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_visual_capture_records_submitted_pixels_and_request(tmp_path, monkeypatch):
    import json

    from PIL import Image

    from vllm_omni.engine.duplex.commands import CreateItem

    monkeypatch.setenv("VLLM_OMNI_QWEN_VISUAL_DEBUG_DIR", str(tmp_path))
    h = await open_qwen()
    try:
        await h.run(CreateItem(item=image_item()))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        submission = h.port.submissions[-1]
        captures = list(tmp_path.glob("*/input.json"))
        assert len(captures) == 1
        metadata = json.loads(captures[0].read_text())
        assert metadata["request_id"] == submission.context.request_id
        assert metadata["audio_count"] == 1
        assert metadata["prompt"] == submission.prompt["prompt"]
        assert len(metadata["images"]) == 1
        with Image.open(captures[0].parent / metadata["images"][0]) as saved:
            actual = submission.prompt["multi_modal_data"]["image"][0]
            assert saved.size == actual.size
            assert saved.tobytes() == actual.tobytes()
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("targeted", [False, True])
async def test_pending_tool_result_reaches_the_prompt_after_an_intervening_turn(targeted):
    """Keep the published call and deliver its result without judging generated answers."""
    h = await open_qwen(
        modalities=["text"],
        playback_commit_policy="commit_all_on_done",
        extra_body={"function_call_interrupt_policy": "keep"},
    )
    try:
        if targeted:
            await h.run(append_audio(value=0.25))
            events = await h.run(Commit(final=True, create_response=False))
            (item_id,) = [event.item_id for event in events if event.type == "input_audio_buffer.committed"]
        else:
            await h.run(
                CreateItem(
                    item=normalize_conversation_item(
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "original input"}],
                        }
                    )
                )
            )
        await h.run(CreateResponse())
        assert len(h.port.submissions) == 1
        request_id = h.port.submissions[-1].context.request_id
        # Only model output is scripted: parsing, publication and registration
        # still go through the real Qwen data plane and session runner.
        await h.deliver_and_settle(
            tts_output(
                request_id,
                samples=0,
                text='<tool_call>{"name":"lookup","arguments":{"key":"original"}}</tool_call>',
                finished=True,
            ),
            stage_id=0,
        )
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True), stage_id=2)
        (published,) = [event for event in h.events if event.type == "response.function_call_arguments.done"]
        call_id = published.call_id
        record = h.runner.tool_calls.record(call_id)
        assert record is not None and record.state is ToolCallState.PENDING
        origin = record.origin
        anchor = h.session.runtime_config["qwen_call_anchors"][call_id]

        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "intervening input"}],
                    }
                )
            )
        )
        await h.run(CreateResponse())
        assert len(h.port.submissions) == 2
        request_id = h.port.submissions[-1].context.request_id
        await h.deliver_and_settle(
            tts_output(request_id, samples=0, text="intervening reply", finished=True), stage_id=0
        )
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True), stage_id=2)
        assert h.session.active_response_id is None
        assert h.runner.tool_calls.record(call_id) is record
        assert record.state is ToolCallState.PENDING and record.origin == origin
        assert h.session.runtime_config["qwen_call_anchors"][call_id] == anchor

        output = '{"marker":"result-A"}'
        accepted = await h.run(
            CreateItem(
                item=normalize_conversation_item({"type": "function_call_output", "call_id": call_id, "output": output})
            )
        )
        assert [event.item["call_id"] for event in accepted if event.type == "conversation.item.created"] == [call_id]
        assert record.state is ToolCallState.ACCEPTED
        await h.run(CreateResponse(options={"metadata": {"input_item_id": item_id}}) if targeted else CreateResponse())
        assert len(h.port.submissions) == 3
        messages = ast.literal_eval(h.port.submissions[-1].prompt["prompt"])
        original = [{"type": "audio"}] if targeted else [{"type": "text", "text": "original input"}]
        expected = [
            {"role": "user", "content": original},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": origin.name, "arguments": origin.arguments},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": output},
        ]
        if targeted:
            (audio,) = h.port.submissions[-1].prompt["multi_modal_data"]["audio"]
            np.testing.assert_array_equal(audio[0], np.full(16000, 0.25))
        else:
            expected.extend(
                [
                    {"role": "user", "content": [{"type": "text", "text": "intervening input"}]},
                    {"role": "assistant", "content": "intervening reply"},
                ]
            )
        assert messages == expected
        assert not any(event.type == "error" for event in h.events)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_only", [False, True])
async def test_response_create_after_function_call_output_opens_one_follow_up(audio_only):
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
        await _publish_call(h, "call_1")
        created = await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_1", "output": "18C"}
                ),
            )
        )
        assert "conversation.item.created" in [event.type for event in created]
        assert not any(getattr(event, "code", None) for event in created)
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        assert h.port.submissions, [event.to_realtime() for event in h.events]
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "get_weather" in prompt
        assert "18C" in prompt
        assert not h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(
            tts_output(request_id, samples=0, text="" if audio_only else "18C", finished=True), stage_id=0
        )
        await h.deliver_and_settle(
            tts_output(request_id, samples=24000 if audio_only else 0, finished=True), stage_id=2
        )
        if audio_only:
            inflight = h.session.runtime_config.get("qwen_tool_turns_inflight")
            assert inflight
            ack = await h.run(AckPlayback(response_id=response_id, played_ms=1000))
            assert ack[0].type == "playback.acknowledged"
            assert ack[0].details["history_committed"] is False
            assert not h.session.has_audio_only_response(response_id)
            assert h.session.runtime_config.get("qwen_tool_turns_inflight") == inflight
        # Neither unplayed text nor audio without a transcript stores answer text.
        # The tool pair is not in history, so it stays available.
        assert not any(message.get("content") for message in h.session.history if message.get("role") == "assistant")
        if audio_only:
            # An audible response retains its tool pair until the next input;
            # an empty text boundary must not count as a committed tool answer.
            await h.run(append_audio())
            continued = await h.run(Commit(final=True, create_response=True))
        else:
            assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
            continued = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in continued)
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "18C" in prompt
        assert "get_weather" in prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_ack", [False, True])
@pytest.mark.parametrize("calibration_enabled", [False, True])
@pytest.mark.parametrize("settlement_fails", [False, True])
async def test_late_playback_ack_stores_the_answer_and_drops_the_tool_pair(
    monkeypatch, raw_ack, calibration_enabled, settlement_fails
):
    async def calibrate(snapshot):
        pytest.fail("Fully played answers must not need history calibration")

    h = await open_qwen(calibrate=calibrate if calibration_enabled else None)
    try:
        h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
        await _publish_call(h, "call_1")
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_1", "output": "18C"}
                ),
            )
        )
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="sunny", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=True), stage_id=2)
        assert h.session.runtime_config.get("qwen_tool_turns_inflight")
        assert not h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        if settlement_fails:
            settle = h.runner.plugin.runtime_config_after_response

            def fail_settlement(
                runtime_config, *, committed, awaiting_playback=False, response_id=None, release_owner=False
            ):
                if committed:
                    raise RuntimeError("private ACK settlement failure")
                return settle(
                    runtime_config,
                    committed=committed,
                    awaiting_playback=awaiting_playback,
                    response_id=response_id,
                    release_owner=release_owner,
                )

            monkeypatch.setattr(h.runner.plugin, "runtime_config_after_response", fail_settlement)
        if raw_ack:
            await h.runner._run_internal_payload(
                {"type": "playback.ack", "response_id": response_id, "played_ms": 1000}
            )
        else:
            await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        if settlement_fails:
            await h.settle()
            assert h.session.session_id not in h.manager.runners
            assert not h.session.request_resources
            errors = [event for event in h.events if event.type == "error"]
            assert any(event.code == "tool_call_settlement_failed" for event in errors)
            assert all("private ACK settlement failure" not in str(event) for event in errors)
            return
        assert [message["content"] for message in h.session.history if message.get("role") == "assistant"] == ["sunny"]
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        assert not h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "sunny" in prompt
        assert "get_weather" not in prompt
        assert "18C" not in prompt
    finally:
        await h.manager.shutdown()


async def _interrupt_tool_answer(h: Harness, *, text: str = "sunny answer") -> str:
    h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
    await _publish_call(h, "call_1")
    await h.run(
        CreateItem(
            item=normalize_conversation_item({"type": "function_call_output", "call_id": "call_1", "output": "18C"}),
        )
    )
    await h.run(CreateResponse())
    request_id = h.port.submissions[-1].context.request_id
    response_id = h.session.active_response_id
    await h.deliver_and_settle(tts_output(request_id, samples=0, text=text, finished=True), stage_id=0)
    await h.deliver_and_settle(tts_output(request_id, samples=24000), stage_id=2)
    await h.run(AckPlayback(response_id=response_id, played_ms=500))
    await h.run(CancelResponse())
    assert response_id is not None
    return response_id


@pytest.mark.asyncio
@pytest.mark.parametrize("trailing_ack", [False, True])
@pytest.mark.parametrize(
    ("char_end", "heard"),
    [
        (5, "sunny"),
        (0, ""),
        (None, ""),
        (99, ""),
    ],
    ids=["nonempty", "empty", "refused", "invalid"],
)
async def test_interrupted_tool_answer_calibration_settles_without_another_ack(char_end, heard, trailing_ack):
    text = "sunny answer"
    entered = asyncio.Event()
    release = asyncio.Event()

    async def calibrate(snapshot):
        assert snapshot.text == text
        assert snapshot.played_ms == 500
        entered.set()
        await release.wait()
        return char_end

    h = await open_qwen(calibrate=calibrate)
    try:
        response_id = await _interrupt_tool_answer(h, text=text)
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        assert h.session.history_item_ids[f"item_{response_id}"]["content"] == ""

        release.set()
        await h.runner.ctx.history_calibration.before_prompt()
        assert h.session.history_item_ids[f"item_{response_id}"]["content"] == heard
        if trailing_ack:
            await h.run(AckPlayback(response_id=response_id, played_ms=500))

        # A nonempty stored answer consumes the pair regardless of another ACK.
        # An accepted empty prefix must leave it available for a retry.
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config) is (not heard)
        assert bool(h.session.runtime_config.get("qwen_tool_turns")) is (not heard)
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert ("get_weather" in prompt) is (not heard)
        assert ("18C" in prompt) is (not heard)
        if heard:
            assert heard in prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("char_end", "heard"), [(5, "sunny"), (0, ""), (None, ""), (99, "")])
async def test_commit_snapshots_tool_runtime_after_calibration_wait(monkeypatch, char_end, heard):
    entered, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def calibrate(snapshot):
        entered.set()
        await release.wait()
        return char_end

    h = await open_qwen(calibrate=calibrate)
    commit = None
    try:
        response_id = await _interrupt_tool_answer(h)
        await asyncio.wait_for(entered.wait(), 1)
        controller = h.runner.ctx.history_calibration
        before_prompt = controller.before_prompt

        async def observed_wait():
            waiting.set()
            await before_prompt()

        monkeypatch.setattr(controller, "before_prompt", observed_wait)
        await h.run(append_audio())
        commit = asyncio.create_task(h.run(Commit(final=True, create_response=True)))
        await asyncio.wait_for(waiting.wait(), 1)
        assert len(h.port.submissions) == 1
        assert h.session.history_item_ids[f"item_{response_id}"]["content"] == ""
        release.set()
        await asyncio.wait_for(commit, 2)

        assert h.session.history_item_ids[f"item_{response_id}"]["content"] == heard
        assert len(h.port.submissions) == 2
        submission = h.port.submissions[-1]
        prompt = submission.prompt["prompt"]
        assert ("get_weather" in prompt) is (not heard)
        assert ("18C" in prompt) is (not heard)
        assert bool(submission.context.runtime_config.get("qwen_tool_turns")) is (not heard)
        assert bool(h.session.runtime_config.get("qwen_tool_turns_inflight")) is (not heard)
        assert not h.session.runtime_config.get("qwen_tool_turns")
        if heard:
            assert heard in prompt
    finally:
        release.set()
        if commit is not None:
            await asyncio.gather(commit, return_exceptions=True)
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_commit", [False, True])
@pytest.mark.parametrize("failure_source", ["calibration", "settlement"])
async def test_calibrated_tool_settlement_failure_closes_session(monkeypatch, caplog, during_commit, failure_source):
    entered, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def calibrate(snapshot):
        entered.set()
        await release.wait()
        if failure_source == "calibration":
            raise RuntimeError("private calibration failure")
        return 5

    h = await open_qwen(calibrate=calibrate)
    commit = None
    # init_logger() does not propagate, so the root caplog handler never sees this warning.
    calibration_logger = history_calibration_module.logger
    calibration_logger.addHandler(caplog.handler)
    try:
        caplog.set_level(logging.WARNING, logger=calibration_logger.name)
        response_id = await _interrupt_tool_answer(h)
        await asyncio.wait_for(entered.wait(), 1)
        controller = h.runner.ctx.history_calibration
        settle = h.runner.plugin.runtime_config_after_response

        def fail_settlement(
            runtime_config, *, committed, awaiting_playback=False, response_id=None, release_owner=False
        ):
            if failure_source == "settlement" and committed:
                raise RuntimeError("private settlement failure")
            return settle(
                runtime_config,
                committed=committed,
                awaiting_playback=awaiting_playback,
                response_id=response_id,
                release_owner=release_owner,
            )

        monkeypatch.setattr(h.runner.plugin, "runtime_config_after_response", fail_settlement)
        calibration_tasks = tuple(controller.tasks.values())
        if during_commit:
            before_prompt = controller.before_prompt

            async def observed_wait():
                waiting.set()
                await before_prompt()

            monkeypatch.setattr(controller, "before_prompt", observed_wait)
            await h.run(append_audio())
            commit = asyncio.create_task(h.run(Commit(final=True, create_response=True)))
            await asyncio.wait_for(waiting.wait(), 1)
        release.set()
        await asyncio.gather(*calibration_tasks, return_exceptions=True)
        if commit is not None:
            await asyncio.wait_for(commit, 2)
        await h.settle()

        if failure_source == "settlement":
            assert h.session.session_id not in h.manager.runners
            assert controller.closed and not controller.tasks and not controller.audio
            assert len(h.port.submissions) == 1
            assert not h.session.request_resources
            assert any(event.type == "session.closed" for event in h.events)
            errors = [event for event in h.events if event.type == "error"]
            assert any(event.code == "tool_call_settlement_failed" for event in errors)
            assert all("private settlement failure" not in str(event) for event in errors)
            assert "Duplex history calibration failed" not in caplog.text
        else:
            assert h.session.session_id in h.manager.runners
            assert not controller.closed
            assert h.session.history_item_ids[f"item_{response_id}"]["content"] == ""
            assert "Duplex history calibration failed" in caplog.text
    finally:
        calibration_logger.removeHandler(caplog.handler)
        release.set()
        if commit is not None:
            await asyncio.gather(commit, return_exceptions=True)
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True], ids=["cancel", "close"])
async def test_calibration_wait_does_not_create_a_request_after_cancel_or_close(monkeypatch, close):
    entered, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def calibrate(snapshot):
        entered.set()
        await release.wait()
        return 5

    h = await open_qwen(calibrate=calibrate)
    commit = None
    try:
        await _interrupt_tool_answer(h)
        await asyncio.wait_for(entered.wait(), 1)
        controller = h.runner.ctx.history_calibration
        before_prompt = controller.before_prompt

        async def observed_wait():
            waiting.set()
            await before_prompt()

        monkeypatch.setattr(controller, "before_prompt", observed_wait)
        await h.run(append_audio())
        ensured = len(h.port.ensured)
        commit = asyncio.create_task(h.run(Commit(final=True, create_response=True)))
        await asyncio.wait_for(waiting.wait(), 1)
        assert len(h.port.ensured) == ensured
        h.submit(CloseSession() if close else CancelResponse())
        await h.settle()
        release.set()
        await asyncio.wait_for(commit, 2)
        await h.settle()
        assert len(h.port.submissions) == 1
        assert len(h.port.ensured) == ensured
        assert not h.session.request_resources
        if close:
            assert h.session.session_id not in h.manager.runners
            assert controller.closed and not controller.tasks
            assert sum(event.type == "session.closed" for event in h.events) == 1
        else:
            assert h.session.session_id in h.manager.runners
    finally:
        release.set()
        if commit is not None:
            await asyncio.gather(commit, return_exceptions=True)
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_ack", [False, True])
async def test_late_ack_for_retired_empty_prefix_keeps_the_tool_pair(raw_ack):
    async def calibrate(snapshot):
        return 0

    h = await open_qwen(calibrate=calibrate)
    try:
        response_id = await _interrupt_tool_answer(h)
        controller = h.runner.ctx.history_calibration
        await controller.before_prompt()
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        # Cache eviction uses discard to release the old evidence while keeping
        # the immutable (possibly empty) assistant item for late ACKs.
        controller.discard(response_id)
        assert h.session.history_calibration_retired(response_id)
        if raw_ack:
            await h.runner._run_internal_payload({"type": "playback.ack", "response_id": response_id, "played_ms": 500})
        else:
            await h.run(AckPlayback(response_id=response_id, played_ms=500))
        assert h.session.history_item_ids[f"item_{response_id}"]["content"] == ""
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_user_turn_before_playback_ack_still_sees_the_tool_pair():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
        await _publish_call(h, "call_1")
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_1", "output": "18C"}
                ),
            )
        )
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="sunny", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=True), stage_id=2)
        first_inflight = h.session.runtime_config.get("qwen_tool_turns_inflight")
        assert isinstance(first_inflight, list) and first_inflight
        assert first_inflight[0].get("response_id") == response_id
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "18C" in prompt
        assert "get_weather" in prompt
        assert "sunny" not in prompt
        # Barge-in restores the pair, then this turn owns it. It must not disappear.
        assert h.session.runtime_config.get("qwen_tool_turns_inflight") or h.runner.plugin.has_pending_tool_followup(
            h.session.runtime_config
        )
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        # The item was reserved, so this ACK still stores the answer and drops
        # the pair. The next prompt must not splice it again beside that text.
        assert [message["content"] for message in h.session.history if message.get("role") == "assistant"] == ["sunny"]
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        await h.run(append_audio(value=-0.25))
        await h.run(Commit(final=True, create_response=True))
        later = h.port.submissions[-1].prompt["prompt"]
        assert "sunny" in later
        assert "18C" not in later
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_playback_clear_before_ack_puts_the_tool_pair_back():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
        await _publish_call(h, "call_1")
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_1", "output": "18C"}
                ),
            )
        )
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="sunny", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=True), stage_id=2)
        assert h.session.runtime_config.get("qwen_tool_turns_inflight")
        await h.run(ClearOutputAudio(response_id=response_id))
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "18C" in prompt
        assert "get_weather" in prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_overlap_barge_in_before_playback_keeps_the_tool_result():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
        await _publish_call(h, "call_1")
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_1", "output": "18C"}
                ),
            )
        )
        await h.run(CreateResponse())
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="sunny", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=True), stage_id=2)
        assert h.session.playback.committed_ms == 0
        await h.run(append_audio())
        restored = h.session.runtime_config.get("qwen_tool_turns")
        assert isinstance(restored, list) and restored
        assert restored[0].get("response_id") == response_id
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "18C" in prompt
        assert "get_weather" in prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_overlap_barge_in_after_partial_playback_leaves_the_tool_pair_inflight():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "what is the weather in Paris"})
        await _publish_call(h, "call_1")
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_1", "output": "18C"}
                ),
            )
        )
        await h.run(CreateResponse())
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="sunny", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=24000, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=100, committed_ms=100))
        assert h.session.playback.committed_ms > 0
        assert h.session.runtime_config.get("qwen_tool_turns_inflight")
        await h.run(append_audio())
        inflight = h.session.runtime_config.get("qwen_tool_turns_inflight")
        assert isinstance(inflight, list) and inflight
        assert inflight[0].get("response_id") == response_id
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_listen_audio_commit_does_not_use_video_deferred_response():
    h = await open_qwen()
    try:
        await h.run(UpdateSession(patch={"turn_detection": None}))
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        request_id = h.port.submissions[-1].context.request_id
        response_id = h.session.active_response_id
        await h.run(replace(append_audio(), hints={"overlap_action": "listen"}))
        await h.run(Commit(final=True, create_response=True))
        assert not h.runner.model_state.deferred_response_create
        assert h.runner.model_state.committed_audio_payload is None
        assert h.runner.model_state.audio_buffer.has_pending()
        await h.deliver_and_settle(tts_output(request_id, text="Hello", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, finished=True), stage_id=2)
        await h.run(AckPlayback(response_id=response_id, played_ms=1000))
        assert len(h.port.submissions) == 1
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_failed_follow_up_stays_armed_and_keeps_the_call_time_anchor():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "Paris"})
        noted = h.runner.plugin.note_published_function_call(
            h.session.runtime_config,
            call_id="call_paris",
            history_len=len(h.session.history),
        )
        assert noted is not None
        h.session.replace_runtime_config(noted)
        h.session.append_history_message({"role": "user", "content": "Tokyo"})
        _register_exposed_call(h, "call_paris", note=False)
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_paris", "output": "18C"}
                ),
            )
        )
        turns = h.session.runtime_config["qwen_tool_turns"]
        assert turns[0]["history_len"] == 1
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        h.port.fail_submit = RuntimeError("stage down")
        failed = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in failed)
        assert h.port.submissions == []
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        assert h.session.runtime_config["qwen_tool_turns"][0]["history_len"] == 1
        h.port.fail_submit = None
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert prompt.index("Paris") < prompt.index("18C") < prompt.index("Tokyo")
        assert not h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_cancel_before_the_follow_up_is_stored_keeps_the_tool_pair():
    h = await open_qwen()
    try:
        h.session.append_history_message({"role": "user", "content": "Paris"})
        noted = h.runner.plugin.note_published_function_call(
            h.session.runtime_config,
            call_id="call_paris",
            history_len=len(h.session.history),
        )
        assert noted is not None
        h.session.replace_runtime_config(noted)
        _register_exposed_call(h, "call_paris", note=False)
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_paris", "output": "18C"}
                ),
            )
        )
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        assert h.session.runtime_config.get("qwen_tool_turns") == []
        assert h.session.runtime_config["qwen_tool_turns_inflight"]
        await h.run(CancelResponse())
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "18C" in prompt
        assert "get_weather" in prompt
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_conversation_none_completion_keeps_the_tool_pair():
    h = await open_qwen()
    try:
        h.session.config.extra_body["realtime_response_conversation"] = "none"
        h.session.append_history_message({"role": "user", "content": "Paris"})
        noted = h.runner.plugin.note_published_function_call(
            h.session.runtime_config,
            call_id="call_paris",
            history_len=len(h.session.history),
        )
        assert noted is not None
        h.session.replace_runtime_config(noted)
        _register_exposed_call(h, "call_paris", note=False)
        await h.run(
            CreateItem(
                item=normalize_conversation_item(
                    {"type": "function_call_output", "call_id": "call_paris", "output": "18C"}
                ),
            )
        )
        started = await h.run(CreateResponse())
        assert not any(getattr(event, "code", None) == "response_create_without_input" for event in started)
        request_id = h.port.submissions[-1].context.request_id
        await h.deliver_and_settle(tts_output(request_id, samples=0, text="18C", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(request_id, samples=0, finished=True), stage_id=2)
        assert all(message.get("role") != "assistant" for message in h.session.history)
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        await h.run(append_audio())
        await h.run(Commit(final=True, create_response=True))
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "18C" in prompt
        assert "get_weather" in prompt
    finally:
        await h.manager.shutdown()
