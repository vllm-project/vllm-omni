# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
import json
import logging
from types import SimpleNamespace

import pytest
from fastapi import WebSocketDisconnect
from openai.types import realtime as types
from openai.types.realtime.realtime_audio_input_turn_detection import SemanticVad, ServerVad
from vllm.sampling_params import SamplingParams

from tests.helpers.serving_chat import make_text_omni_output
from vllm_omni.engine.duplex.turn_detection import (
    SemanticTurnDetector,
    SemanticVADUnavailableError,
    ServerTurnDetector,
    ServerVADUnavailableError,
    SmartTurnBackendProvider,
    TurnDetectionConfig,
    TurnDetectionResult,
)
from vllm_omni.engine.duplex.vad import SileroStreamingVAD
from vllm_omni.entrypoints.openai.realtime.connection import (
    SAMPLE_RATE_HZ,
    OpenAIFullDuplexConnection,
)
from vllm_omni.entrypoints.transcription import SameModelTranscriber, TranscriptionSettings, TranscriptionStage

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def transcription_logs(caplog, monkeypatch):
    logger = logging.getLogger(f"{__name__}.transcription")
    monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.connection.logger", logger)
    caplog.set_level(logging.INFO, logger=logger.name)
    return caplog


@pytest.fixture(autouse=True)
def _synchronous_turn_detector_offload(monkeypatch):
    async def _to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _to_thread)


class _FakeWebSocket:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send_text(self, message: str) -> None:
        self.messages.append(message)


class _InboundFakeWebSocket(_FakeWebSocket):
    def __init__(self, incoming_messages: list[str]) -> None:
        super().__init__()
        self.incoming_messages = incoming_messages

    async def accept(self) -> None:
        pass

    async def receive_text(self) -> str:
        if not self.incoming_messages:
            raise WebSocketDisconnect()
        return self.incoming_messages.pop(0)


class _FakeTurnDetector(ServerTurnDetector):
    def __init__(
        self,
        results: list[TurnDetectionResult],
        *,
        config: TurnDetectionConfig | None = None,
    ) -> None:
        super().__init__(config or TurnDetectionConfig())
        self.results = results
        self.reset_count = 0

    def process(
        self,
        base64_audio: str,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        audio_end_ms: int | None = None,
    ) -> TurnDetectionResult:
        return self.results.pop(0)

    def reset(self) -> None:
        self.reset_count += 1
        super().reset()


class _FakeSemanticTurnDetector(SemanticTurnDetector):
    def __init__(
        self,
        results: list[TurnDetectionResult],
        *,
        config: TurnDetectionConfig | None = None,
    ) -> None:
        super().__init__(
            config or TurnDetectionConfig(type="semantic_vad"),
            turn_scorer=lambda _audio: 0.9,
            frame_scorer=lambda _frame: 0.9,
        )
        self.results = results

    def process(
        self,
        base64_audio: str,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        audio_end_ms: int | None = None,
    ) -> TurnDetectionResult:
        return self.results.pop(0)


class _UnavailableTurnDetector(ServerTurnDetector):
    def process(
        self,
        base64_audio: str,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        audio_end_ms: int | None = None,
    ) -> TurnDetectionResult:
        raise ServerVADUnavailableError("fake VAD backend is unavailable")


class _UnavailableSemanticTurnDetector(SemanticTurnDetector):
    def process(
        self,
        base64_audio: str,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        audio_end_ms: int | None = None,
    ) -> TurnDetectionResult:
        raise SemanticVADUnavailableError("fake Smart Turn backend is unavailable")


class _ResponseRecordingConnection(OpenAIFullDuplexConnection):
    response_creates: list[types.ResponseCreateEvent]

    async def _handle_response_create(self, event: types.ResponseCreateEvent) -> None:
        self.response_creates.append(event)


def _make_connection(
    websocket: _FakeWebSocket,
    *,
    semantic_vad_backend_provider: SmartTurnBackendProvider | None = None,
) -> _ResponseRecordingConnection:
    # An empty talker config avoids a warning from looking up the missing outer checkpoint config.
    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, hf_config=SimpleNamespace(talker_config={}))
    )
    chat_handler = SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=lambda: object()))
    connection = _ResponseRecordingConnection(
        websocket=websocket,
        engine=engine,
        model_name="test-model",
        chat_handler=chat_handler,
        semantic_vad_backend_provider=semantic_vad_backend_provider,
    )
    connection.response_creates = []
    return connection


def _audio_event(audio: bytes) -> types.InputAudioBufferAppendEvent:
    return types.InputAudioBufferAppendEvent(
        type="input_audio_buffer.append",
        audio=base64.b64encode(audio).decode("ascii"),
    )


def _session_update_event(turn_detection: object) -> types.SessionUpdateEvent:
    session = types.RealtimeSessionCreateRequest.model_validate(
        {
            "type": "realtime",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ},
                    "turn_detection": turn_detection,
                }
            },
        }
    )
    return types.SessionUpdateEvent(type="session.update", session=session)


def _speech_started_result() -> TurnDetectionResult:
    return TurnDetectionResult(
        is_speech=True,
        speech_active=True,
        speech_started=True,
        speech_probability=0.9,
        audio_start_ms=100,
    )


class _FakeTranscriber:
    def __init__(self, *, failure: Exception | None = None) -> None:
        self.calls = []
        self.failure = failure
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.transcript = "Wie geht es dir?"

    def validate_settings(self, settings):
        return TranscriptionSettings.model_validate(settings)

    async def transcribe_pcm(self, audio, sample_rate, settings, request_id):
        self.calls.append((audio, sample_rate, settings, request_id))
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        if self.failure:
            raise self.failure
        return self.transcript


async def _enable_transcription(connection, transcriber, *, language="de"):
    connection._transcriber = transcriber
    session = types.RealtimeSessionCreateRequest.model_validate(
        {"type": "realtime", "audio": {"input": {"transcription": {"language": language}}}}
    )
    await connection._handle_session_update(types.SessionUpdateEvent(type="session.update", session=session))


@pytest.fixture
async def caption_connection():
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    try:
        yield connection, websocket
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "empty", "fail", "backend_cancel", "delete", "disconnect"])
async def test_chunked_recognition_keeps_one_realtime_item_and_one_terminal_result(
    caption_connection, mocker, monkeypatch, outcome
):
    connection, websocket = caption_connection
    model_cls = mocker.Mock()
    model_cls.supported_languages = {"de": "German"}
    model_cls.no_space_languages = {"ja", "zh"}
    model_cls.get_speech_to_text_config.return_value = SimpleNamespace(sample_rate=24000, max_audio_clip_s=1)
    model_cls.get_generation_prompt.return_value = {"prompt": "recognize"}
    model_cls.post_process_output.side_effect = lambda text, model_config: text
    renderer = SimpleNamespace(render_cmpl_async=mocker.AsyncMock(return_value=[{"prompt_token_ids": [1]}]))
    engine = SimpleNamespace(renderer=renderer, default_sampling_params_list=[SamplingParams()])
    transcriber = SameModelTranscriber(
        engine, TranscriptionStage(0, SimpleNamespace(max_model_len=100), model_cls), {"test-model"}
    )
    monkeypatch.setattr("vllm_omni.entrypoints.transcription.parse_model_prompt", lambda config, prompt: prompt)
    second_started = asyncio.Event()
    release = asyncio.Event()
    submitted = []
    closed = []

    async def generate(**kwargs):
        submitted.append(kwargs["request_id"])
        try:
            if len(submitted) == 2:
                second_started.set()
                await release.wait()
                if outcome == "fail":
                    raise RuntimeError("later clip failed")
                if outcome == "backend_cancel":
                    raise asyncio.CancelledError
            text = "" if outcome == "empty" and len(submitted) == 2 else f"part{len(submitted)}"
            output = make_text_omni_output(text=text, finish_reason="stop")
            output.stage_id = 0
            yield output
        finally:
            closed.append(kwargs["request_id"])

    engine.generate = generate
    await _enable_transcription(connection, transcriber)
    original_audio = b"\x01\x00" * (24000 * 3 + 100)
    connection.session.input_audio_buffer.extend(original_audio)
    item = await connection._commit_audio_buffer()
    task = connection._transcription_tasks[item.id]
    await asyncio.wait_for(second_started.wait(), timeout=5)
    assert len(connection.session.items) == 1
    assert base64.b64decode(item.content[0].audio) == original_audio
    assert not item.content[0].transcript
    assert not any("input_audio_transcription.completed" in message for message in websocket.messages)
    assert connection.response_creates == []
    if outcome == "delete":
        await connection._handle_item_delete(
            types.ConversationItemDeleteEvent(type="conversation.item.delete", item_id=item.id)
        )
    elif outcome == "disconnect":
        await connection._cleanup()
    else:
        release.set()
        if outcome == "backend_cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        else:
            await asyncio.wait_for(task, timeout=5)
    terminal = [
        json.loads(message)
        for message in websocket.messages
        if "conversation.item.input_audio_transcription." in message
    ]
    if outcome == "complete":
        assert len(terminal) == 1
        assert terminal[0]["type"] == "conversation.item.input_audio_transcription.completed"
        assert terminal[0]["item_id"] == item.id
        assert terminal[0]["transcript"] == " ".join(f"part{i + 1}" for i in range(len(submitted)))
        retained = connection.session.find_item(item.id)
        assert retained.content[0].transcript == terminal[0]["transcript"]
        assert base64.b64decode(retained.content[0].audio) == original_audio
    elif outcome in {"empty", "fail", "backend_cancel"}:
        assert len(terminal) == 1
        assert terminal[0]["type"] == "conversation.item.input_audio_transcription.failed"
        assert terminal[0]["error"]["code"] == ("transcription_empty" if outcome == "empty" else "transcription_error")
        assert terminal[0]["item_id"] == item.id
        assert len(submitted) == 2
    else:
        assert terminal == []
        assert task.cancelled()
        assert len(submitted) == 2
    assert closed == submitted
    assert not connection._transcription_tasks
    assert connection.response_creates == []
    assert connection.session.active_response is None


@pytest.mark.asyncio
async def test_transcription_follows_commit_without_creating_response(caption_connection, transcription_logs):
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    await _enable_transcription(connection, transcriber)
    assert json.loads(websocket.messages[-1])["session"]["audio"]["input"]["transcription"]["model"] == "test-model"
    original_audio = b"\x01\x02" * 100
    connection.session.input_audio_buffer.extend(original_audio)
    await connection._handle_audio_commit(types.InputAudioBufferCommitEvent(type="input_audio_buffer.commit"))
    item = connection.session.items[-1]
    task = connection._transcription_tasks[item.id]
    await asyncio.wait_for(transcriber.started.wait(), timeout=5)
    assert [json.loads(message)["type"] for message in websocket.messages][-3:] == [
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.done",
    ]
    connection.session.input_audio_buffer.extend(b"\x03\x04")
    await _enable_transcription(connection, transcriber, language="en")
    transcriber.release.set()
    await asyncio.wait_for(task, timeout=5)
    event = json.loads(websocket.messages[-1])
    assert event["type"] == "conversation.item.input_audio_transcription.completed"
    assert event["item_id"] == item.id
    assert event["content_index"] == 0
    assert event["transcript"] == "Wie geht es dir?"
    assert event["usage"] == {"type": "duration", "seconds": len(original_audio) / 48000}
    types.ConversationItemInputAudioTranscriptionCompletedEvent.model_validate(event)
    retained = connection.session.find_item(item.id)
    assert base64.b64decode(retained.content[0].audio) == original_audio
    assert retained.content[0].transcript == event["transcript"]
    await connection._handle_item_retrieve(
        types.ConversationItemRetrieveEvent(type="conversation.item.retrieve", item_id=item.id)
    )
    retrieved = json.loads(websocket.messages[-1])["item"]
    assert retrieved["content"] == [{"type": "input_audio", "transcript": event["transcript"]}]
    assert all(base64.b64encode(original_audio).decode() not in message for message in websocket.messages)
    assert transcriber.calls[0][:2] == (original_audio, 24000)
    assert transcriber.calls[0][2].language == "de"
    assert connection.session.input_audio_buffer == b"\x03\x04"
    assert connection.response_creates == []
    assert connection.session.active_response is None
    assert not connection._transcription_tasks
    assert item.id in transcription_logs.text
    assert transcriber.transcript not in transcription_logs.text
    assert base64.b64encode(original_audio).decode() not in transcription_logs.text


@pytest.mark.asyncio
async def test_transcription_failure_is_item_specific_and_does_not_leak_details(caption_connection, transcription_logs):
    connection, websocket = caption_connection
    failure = RuntimeError("private recognition details")
    transcriber = _FakeTranscriber(failure=failure)
    transcriber.release.set()
    await _enable_transcription(connection, transcriber)
    connection.session.input_audio_buffer.extend(b"\x01\x02")
    item = await connection._commit_audio_buffer()
    await asyncio.wait_for(connection._transcription_tasks[item.id], timeout=5)
    event = json.loads(websocket.messages[-1])
    assert event["type"] == "conversation.item.input_audio_transcription.failed"
    assert event["item_id"] == item.id
    assert event["content_index"] == 0
    assert "private" not in websocket.messages[-1]
    assert connection._connected
    assert connection.response_creates == []
    errors = [record for record in transcription_logs.records if record.levelno >= logging.WARNING]
    assert len(errors) == 1
    record = errors[0]
    assert record.levelno == logging.ERROR
    assert record.exc_info[1] is failure
    assert transcriber.calls[0][3] in record.getMessage()


@pytest.mark.asyncio
async def test_empty_recognition_is_a_failed_item_not_a_fabricated_question(caption_connection):
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    transcriber.transcript = "  "
    transcriber.release.set()
    await _enable_transcription(connection, transcriber)
    connection.session.input_audio_buffer.extend(b"\x00\x00")
    item = await connection._commit_audio_buffer()
    await asyncio.wait_for(connection._transcription_tasks[item.id], timeout=5)
    event = json.loads(websocket.messages[-1])
    assert event["type"] == "conversation.item.input_audio_transcription.failed"
    assert event["item_id"] == item.id
    assert event["error"]["code"] == "transcription_empty"
    assert connection.response_creates == []


@pytest.mark.asyncio
async def test_committed_transcriptions_keep_order_and_survive_input_clear(caption_connection):
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    await _enable_transcription(connection, transcriber)
    connection.session.input_audio_buffer.extend(b"\x01\x02")
    first = await connection._commit_audio_buffer()
    await asyncio.wait_for(transcriber.started.wait(), timeout=5)
    await _enable_transcription(connection, transcriber, language="en")
    connection.session.input_audio_buffer.extend(b"\x03\x04")
    second = await connection._commit_audio_buffer()
    await _enable_transcription(connection, transcriber, language="fr")
    assert len(transcriber.calls) == 1
    tasks = list(connection._transcription_tasks.values())
    await connection._handle_audio_clear(types.InputAudioBufferClearEvent(type="input_audio_buffer.clear"))
    transcriber.release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
    completed = [
        json.loads(message) for message in websocket.messages if "input_audio_transcription.completed" in message
    ]
    assert [event["item_id"] for event in completed] == [first.id, second.id]
    assert [call[0] for call in transcriber.calls] == [b"\x01\x02", b"\x03\x04"]
    assert [call[2].language for call in transcriber.calls] == ["de", "en"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_item", [True, False])
async def test_removed_audio_does_not_deliver_late_transcription(caption_connection, delete_item, transcription_logs):
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    await _enable_transcription(connection, transcriber)
    connection.session.input_audio_buffer.extend(b"\x01\x02")
    item = await connection._commit_audio_buffer()
    await asyncio.wait_for(transcriber.started.wait(), timeout=5)
    if delete_item:
        await connection._handle_item_delete(
            types.ConversationItemDeleteEvent(type="conversation.item.delete", item_id=item.id)
        )
    else:
        await connection._cleanup()
    assert transcriber.cancelled.is_set()
    assert not connection._transcription_tasks
    assert connection.session.find_item(item.id) is None
    assert not any("input_audio_transcription.completed" in message for message in websocket.messages)
    assert not any("input_audio_transcription.failed" in message for message in websocket.messages)
    assert all(record.levelno < logging.WARNING and record.exc_info is None for record in transcription_logs.records)
    assert "ASR cancelled request_id=" in transcription_logs.text


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error"])
async def test_retired_recognition_cannot_publish_to_reused_input_id(outcome):
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    transcriber = _FakeTranscriber(failure=RuntimeError("retired") if outcome == "error" else None)
    await _enable_transcription(connection, transcriber)
    session = connection.session
    session.input_audio_buffer.extend(b"AA")
    original = await connection._commit_audio_buffer(item_id="same-id")
    job = connection._transcription_tasks[original.id]
    try:
        await asyncio.wait_for(transcriber.started.wait(), timeout=5)
        # Retire the source without cancelling the backend, so the late result
        # reaches the identity guard rather than taking the cancellation path.
        session.remove_item(original.id)
        replacement = original.model_copy(deep=True)
        replacement.content[0].audio = base64.b64encode(b"BB").decode()
        session.insert_item(replacement)
        transcriber.release.set()
        await asyncio.wait_for(job, timeout=5)
        assert session.find_item(original.id) is replacement
        assert not replacement.content[0].transcript
        assert not any("input_audio_transcription." in message for message in websocket.messages)
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
async def test_transcription_can_be_disabled_without_cancelling_committed_audio(caption_connection):
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    await _enable_transcription(connection, transcriber)
    connection.session.input_audio_buffer.extend(b"\x01\x02")
    first = await connection._commit_audio_buffer()
    task = connection._transcription_tasks[first.id]
    await connection._handle_session_update(
        types.SessionUpdateEvent.model_validate(
            {"type": "session.update", "session": {"type": "realtime", "audio": {"input": {"transcription": None}}}}
        )
    )
    connection.session.input_audio_buffer.extend(b"\x03\x04")
    second = await connection._commit_audio_buffer()
    assert second.id not in connection._transcription_tasks
    transcriber.release.set()
    await asyncio.wait_for(task, timeout=5)
    assert len(transcriber.calls) == 1
    (completed,) = [json.loads(message) for message in websocket.messages if "input_audio_transcription." in message]
    assert completed["item_id"] == first.id and completed["transcript"] == transcriber.transcript


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "history"])
async def test_transcription_limit_failure_has_terminal_event(
    caption_connection, monkeypatch, failure, transcription_logs
):
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    await _enable_transcription(connection, transcriber)
    if failure == "timeout":
        monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.connection.TRANSCRIPTION_TIMEOUT_S", 0)
    connection.session.input_audio_buffer.extend(b"\x01\x02")
    item = await connection._commit_audio_buffer()
    if failure == "history":
        monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.session.MAX_HISTORY_BYTES", 1)
        transcriber.release.set()
    await asyncio.wait_for(connection._transcription_tasks[item.id], timeout=5)
    event = json.loads(websocket.messages[-1])
    assert event["type"] == "conversation.item.input_audio_transcription.failed"
    assert event["item_id"] == item.id
    assert event["error"]["code"] == "transcription_error"
    assert not connection.session.find_item(item.id).content[0].transcript
    assert not connection._transcription_tasks
    warnings = [record for record in transcription_logs.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].exc_info is None
    assert item.id in warnings[0].getMessage()
    assert ("TimeoutError" if failure == "timeout" else "HistoryLimitError") in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_transcription_queue_limit_reports_item_failure(caption_connection, monkeypatch, transcription_logs):
    monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.connection.MAX_PENDING_TRANSCRIPTIONS", 1)
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    await _enable_transcription(connection, transcriber)
    connection.session.input_audio_buffer.extend(b"\x01\x02")
    first = await connection._commit_audio_buffer()
    connection.session.input_audio_buffer.extend(b"\x03\x04")
    second = await connection._commit_audio_buffer()
    event = json.loads(websocket.messages[-1])
    assert event["type"] == "conversation.item.input_audio_transcription.failed"
    assert event["item_id"] == second.id
    assert event["error"]["code"] == "transcription_queue_full"
    assert list(connection._transcription_tasks) == [first.id]
    task = connection._transcription_tasks[first.id]
    transcriber.release.set()
    await asyncio.wait_for(task, timeout=5)
    warnings = [record for record in transcription_logs.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].exc_info is None
    assert second.id in warnings[0].getMessage()
    assert [call[0] for call in transcriber.calls] == [b"\x01\x02"]
    assert connection.session.find_item(first.id).content[0].transcript == transcriber.transcript
    assert not connection.session.find_item(second.id).content[0].transcript


@pytest.mark.asyncio
async def test_server_vad_session_update_creates_turn_detector() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    session = types.RealtimeSessionCreateRequest.model_validate(
        {
            "type": "realtime",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500,
                    },
                },
                "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}},
            },
        }
    )

    await connection._handle_session_update(types.SessionUpdateEvent(type="session.update", session=session))

    events = [json.loads(message) for message in websocket.messages]
    assert events[-1]["type"] == "session.updated"
    assert isinstance(connection.session.config.audio.input.turn_detection, ServerVad)
    assert connection._turn_detector is not None


@pytest.mark.asyncio
async def test_semantic_vad_session_update_creates_turn_detector() -> None:
    websocket = _FakeWebSocket()
    provider = SmartTurnBackendProvider()
    connection = _make_connection(websocket, semantic_vad_backend_provider=provider)

    await connection._handle_session_update(_session_update_event({"type": "semantic_vad", "eagerness": "high"}))

    events = [json.loads(message) for message in websocket.messages]
    assert events[-1]["type"] == "session.updated"
    assert isinstance(connection.session.config.audio.input.turn_detection, SemanticVad)
    assert isinstance(connection._turn_detector, SemanticTurnDetector)
    assert connection._turn_detector.config.type == "semantic_vad"
    assert connection._turn_detector.config.eagerness == "high"


@pytest.mark.asyncio
async def test_semantic_vad_build_detector_receives_smart_turn_provider(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    provider = SmartTurnBackendProvider()
    connection = _make_connection(websocket, semantic_vad_backend_provider=provider)
    captured: list[tuple[object, object]] = []

    def build_detector(
        self,
        backend_provider=None,
        semantic_backend_provider=None,
    ):
        captured.append((backend_provider, semantic_backend_provider))
        return _FakeTurnDetector([], config=self)

    monkeypatch.setattr(TurnDetectionConfig, "build_detector", build_detector)
    await connection._handle_session_update(_session_update_event({"type": "semantic_vad", "eagerness": "high"}))

    assert captured == [(None, provider)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tracing_engine",
    [None, SimpleNamespace(), SimpleNamespace(tracer_provider=None)],
    ids=["no-engine", "no-provider", "disabled"],
)
async def test_server_vad_extra_field_is_ignored_before_consecutive_session_updates(tracing_engine) -> None:
    first_update = {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ},
                    "turn_detection": {"type": "server_vad", "min_speech_duration_ms": 250},
                }
            },
        },
    }
    second_update = {
        "type": "session.update",
        "session": {"type": "realtime", "instructions": "Answer briefly."},
    }
    websocket = _InboundFakeWebSocket([json.dumps(first_update), json.dumps(second_update)])
    connection = _make_connection(websocket)
    if tracing_engine is not None:
        connection.engine.engine = tracing_engine

    await connection.handle_connection()

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == ["session.created", "session.updated", "session.updated"]
    assert connection.session.config.instructions == "Answer briefly."

    audio = connection.session.config.audio
    assert audio is not None and audio.input is not None
    turn_detection = audio.input.turn_detection
    assert isinstance(turn_detection, ServerVad)
    assert not turn_detection.model_extra
    assert "min_speech_duration_ms" not in turn_detection.model_fields_set


@pytest.mark.asyncio
async def test_server_vad_commits_and_creates_response() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    connection._turn_detector = _FakeTurnDetector(
        [
            TurnDetectionResult(
                is_speech=True,
                speech_active=True,
                speech_started=True,
                speech_probability=0.9,
                audio_start_ms=100,
            ),
            TurnDetectionResult(
                is_speech=False,
                speech_active=False,
                speech_stopped=True,
                speech_probability=0.1,
                audio_end_ms=500,
                should_commit=True,
                create_response=True,
            ),
        ]
    )

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))
    await connection._handle_audio_append(_audio_event(b"\x00\x40"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.done",
    ]
    started, stopped, committed = events[:3]
    assert started["audio_start_ms"] == 100
    assert stopped["audio_end_ms"] == 500
    assert started["item_id"] == stopped["item_id"] == committed["item_id"]
    assert connection.session.items[0].id == started["item_id"]
    assert connection.session.input_audio_buffer == bytearray()
    assert connection._turn_detector.reset_count == 1
    assert len(connection.response_creates) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("create_response", [False, True])
async def test_server_vad_appends_with_real_detector(monkeypatch, create_response: bool) -> None:
    # Script only acoustic inference; keep the detector and its process API real.
    monkeypatch.setattr(SileroStreamingVAD, "_score_frame", lambda _self, frame: 0.9 if abs(frame).max() > 0.1 else 0.0)
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    await connection._handle_session_update(
        _session_update_event(
            {
                "type": "server_vad",
                "prefix_padding_ms": 0,
                "silence_duration_ms": 64,
                "create_response": create_response,
            }
        )
    )
    assert type(connection._turn_detector) is ServerTurnDetector

    speech = b"\x00\x20" * (SAMPLE_RATE_HZ * 96 // 1000)
    silence = b"\x00\x00" * (SAMPLE_RATE_HZ * 64 // 1000)
    for _ in range(2):
        await connection._handle_audio_append(_audio_event(speech))
        await connection._handle_audio_append(_audio_event(silence))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == ["session.updated"] + [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.done",
    ] * 2
    starts = [event for event in events if event["type"] == "input_audio_buffer.speech_started"]
    stops = [event for event in events if event["type"] == "input_audio_buffer.speech_stopped"]
    commits = [event for event in events if event["type"] == "input_audio_buffer.committed"]
    assert [event["audio_start_ms"] for event in starts] == [0, 160]
    assert [event["audio_end_ms"] for event in stops] == [160, 320]
    assert starts[0]["item_id"] != starts[1]["item_id"]
    for start, stop, commit, item in zip(starts, stops, commits, connection.session.items, strict=True):
        assert start["item_id"] == stop["item_id"] == commit["item_id"] == item.id
        assert base64.b64decode(item.content[0].audio) == speech + silence
    assert not connection.session.input_audio_buffer
    assert len(connection.response_creates) == (2 if create_response else 0)


@pytest.mark.asyncio
async def test_manual_commit_reuses_speech_item_id() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    connection._turn_detector = _FakeTurnDetector(
        [
            TurnDetectionResult(
                is_speech=True,
                speech_active=True,
                speech_started=True,
                speech_probability=0.9,
                audio_start_ms=100,
            )
        ]
    )

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))
    started = json.loads(websocket.messages[0])
    await connection._handle_audio_commit(types.InputAudioBufferCommitEvent(type="input_audio_buffer.commit"))

    events = [json.loads(message) for message in websocket.messages]
    committed = next(event for event in events if event["type"] == "input_audio_buffer.committed")
    assert committed["item_id"] == started["item_id"]
    assert connection.session.items[0].id == started["item_id"]
    assert connection._turn_detector.reset_count == 1
    assert connection._speech_item_id is None


@pytest.mark.asyncio
async def test_server_vad_disable_resets_state_and_commits_pending_audio_with_new_id() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    detector = _FakeTurnDetector([_speech_started_result()])
    connection._turn_detector = detector

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))
    started = json.loads(websocket.messages[0])
    assert started["type"] == "input_audio_buffer.speech_started"

    await connection._handle_session_update(_session_update_event(None))

    events = [json.loads(message) for message in websocket.messages]
    assert events[-1]["type"] == "session.updated"
    assert connection.session.config.audio.input.turn_detection is None
    assert connection._turn_detector is None
    assert connection._speech_item_id is None
    assert connection.session.input_audio_buffer == bytearray(b"\x00\x00")
    assert detector.reset_count == 1

    await connection._handle_audio_commit(types.InputAudioBufferCommitEvent(type="input_audio_buffer.commit"))

    events = [json.loads(message) for message in websocket.messages]
    committed = next(event for event in events if event["type"] == "input_audio_buffer.committed")
    assert committed["item_id"] != started["item_id"]
    assert connection.session.items[0].id == committed["item_id"]
    assert connection.session.input_audio_buffer == bytearray()


@pytest.mark.asyncio
async def test_turn_detector_type_switch_mid_utterance_clears_speech_item_id(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    provider = SmartTurnBackendProvider()
    connection = _make_connection(websocket, semantic_vad_backend_provider=provider)
    detector = _FakeTurnDetector([_speech_started_result()])
    connection._turn_detector = detector
    resumed = _FakeSemanticTurnDetector([_speech_started_result()])

    def build_detector(self, backend_provider=None, semantic_backend_provider=None):
        return resumed

    monkeypatch.setattr(TurnDetectionConfig, "build_detector", build_detector)
    await connection._handle_audio_append(_audio_event(b"\x00\x00"))
    started = json.loads(websocket.messages[0])
    assert started["type"] == "input_audio_buffer.speech_started"

    await connection._handle_session_update(_session_update_event({"type": "semantic_vad", "eagerness": "high"}))

    events = [json.loads(message) for message in websocket.messages]
    assert events[-1]["type"] == "session.updated"
    assert detector.reset_count == 1
    assert connection._speech_item_id is None
    assert connection.session.input_audio_buffer == bytearray(b"\x00\x00")
    assert connection._turn_detector is resumed

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))

    restarted = json.loads(websocket.messages[-1])
    assert restarted["type"] == "input_audio_buffer.speech_started"
    assert restarted["item_id"] != started["item_id"]


@pytest.mark.asyncio
async def test_semantic_vad_without_interrupt_response_is_rejected_without_mutating_state() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    detector = _FakeTurnDetector([])
    previous_turn_detection = ServerVad(type="server_vad")
    connection.session.config.audio.input.turn_detection = previous_turn_detection
    connection._turn_detector = detector
    connection._speech_item_id = "item_existing"

    await connection._handle_session_update(
        _session_update_event({"type": "semantic_vad", "eagerness": "high", "interrupt_response": False})
    )

    events = [json.loads(message) for message in websocket.messages]
    assert events[-1]["type"] == "error"
    assert events[-1]["error"]["code"] == "unsupported_turn_detection"
    assert connection.session.config.audio.input.turn_detection is previous_turn_detection
    assert connection._turn_detector is detector
    assert connection._speech_item_id == "item_existing"
    assert detector.reset_count == 0


@pytest.mark.asyncio
async def test_server_and_semantic_detectors_share_the_realtime_append_path() -> None:
    result = _speech_started_result()
    detectors = [
        _FakeTurnDetector([result], config=TurnDetectionConfig(create_response=False)),
        _FakeSemanticTurnDetector([result], config=TurnDetectionConfig(type="semantic_vad", create_response=False)),
    ]
    event_batches = []

    for detector in detectors:
        websocket = _FakeWebSocket()
        connection = _make_connection(websocket)
        connection._turn_detector = detector

        await connection._handle_audio_append(_audio_event(b"\x00\x00"))

        event_batches.append([json.loads(message) for message in websocket.messages])

    normalized_batches = [
        [{key: value for key, value in event.items() if key not in {"event_id", "item_id"}} for event in events]
        for events in event_batches
    ]
    assert normalized_batches[0] == normalized_batches[1]
    assert all([event["type"] for event in events] == ["input_audio_buffer.speech_started"] for events in event_batches)


@pytest.mark.asyncio
async def test_server_vad_unavailable_clears_detector_and_rejects_append() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    connection._turn_detector = _UnavailableTurnDetector(TurnDetectionConfig())
    connection._speech_item_id = "item_existing"

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))

    events = [json.loads(message) for message in websocket.messages]
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["error"] == {
        "type": "invalid_request_error",
        "code": "server_vad_unavailable",
        "message": "fake VAD backend is unavailable",
    }
    assert connection._turn_detector is None
    assert connection._speech_item_id is None
    assert connection.session.input_audio_buffer == bytearray()


@pytest.mark.asyncio
async def test_semantic_vad_unavailable_clears_detector_and_rejects_append() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    connection._turn_detector = _UnavailableSemanticTurnDetector(TurnDetectionConfig(type="semantic_vad"))
    connection._speech_item_id = "item_existing"

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))

    events = [json.loads(message) for message in websocket.messages]
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["error"] == {
        "type": "invalid_request_error",
        "code": "semantic_vad_unavailable",
        "message": "fake Smart Turn backend is unavailable",
    }
    assert connection._turn_detector is None
    assert connection._speech_item_id is None
    assert connection.session.input_audio_buffer == bytearray()


@pytest.mark.asyncio
async def test_server_vad_speech_started_interrupts_active_response() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    connection._turn_detector = _FakeTurnDetector(
        [_speech_started_result()],
        config=TurnDetectionConfig(interrupt_response=True),
    )
    cancellations = []

    async def _cancel_active_response() -> None:
        cancellations.append(True)

    connection._cancel_active_response = _cancel_active_response

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == ["input_audio_buffer.speech_started"]
    assert cancellations == [True]


@pytest.mark.asyncio
async def test_server_vad_coalesced_stop_restart_without_item_stays_open_until_later_stop() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    connection._turn_detector = _FakeTurnDetector(
        [
            TurnDetectionResult(
                is_speech=True,
                speech_active=True,
                speech_started=True,
                speech_stopped=True,
                speech_probability=0.9,
                audio_start_ms=300,
                audio_end_ms=200,
            ),
            TurnDetectionResult(
                is_speech=False,
                speech_active=False,
                speech_stopped=True,
                speech_probability=0.1,
                audio_end_ms=500,
                should_commit=True,
                create_response=False,
            ),
        ],
        config=TurnDetectionConfig(interrupt_response=True),
    )
    cancellations = []

    async def _cancel_active_response() -> None:
        cancellations.append(True)

    connection._cancel_active_response = _cancel_active_response

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == ["input_audio_buffer.speech_started"]
    started = events[0]
    item_id = started["item_id"]
    assert connection._speech_item_id == item_id
    assert connection.session.input_audio_buffer == bytearray(b"\x00\x00")
    assert cancellations == [True]

    await connection._handle_audio_append(_audio_event(b"\x00\x40"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.done",
    ]
    stopped, committed = events[1:3]
    assert stopped["item_id"] == committed["item_id"] == item_id
    assert stopped["audio_end_ms"] == 500
    assert connection.session.items[0].id == item_id
    assert connection.session.input_audio_buffer == bytearray()
    assert connection._speech_item_id is None
    assert cancellations == [True]


@pytest.mark.asyncio
async def test_server_vad_coalesced_stop_restart_with_open_item_stays_open_until_later_stop() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    detector = _FakeTurnDetector(
        [
            _speech_started_result(),
            TurnDetectionResult(
                is_speech=True,
                speech_active=True,
                speech_started=True,
                speech_stopped=True,
                speech_probability=0.9,
                audio_start_ms=300,
                audio_end_ms=200,
            ),
            TurnDetectionResult(
                is_speech=False,
                speech_active=False,
                speech_stopped=True,
                speech_probability=0.1,
                audio_end_ms=500,
                should_commit=True,
                create_response=False,
            ),
        ]
    )
    connection._turn_detector = detector

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))
    started = json.loads(websocket.messages[0])
    assert started["type"] == "input_audio_buffer.speech_started"
    item_id = started["item_id"]
    assert connection._speech_item_id == item_id

    await connection._handle_audio_append(_audio_event(b"\x00\x20"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == ["input_audio_buffer.speech_started"]
    assert connection._speech_item_id == item_id
    assert connection.session.input_audio_buffer == bytearray(b"\x00\x00\x00\x20")

    await connection._handle_audio_append(_audio_event(b"\x00\x40"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.done",
    ]
    stopped, committed = events[1:3]
    assert stopped["item_id"] == committed["item_id"] == item_id
    assert stopped["audio_end_ms"] == 500
    assert connection.session.items[0].id == item_id
    assert connection.session.input_audio_buffer == bytearray()
    assert connection._speech_item_id is None
    assert detector.reset_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("transcription", [False, True])
async def test_server_vad_commit_without_response_creation(caption_connection, transcription) -> None:
    connection, websocket = caption_connection
    transcriber = _FakeTranscriber()
    if transcription:
        await _enable_transcription(connection, transcriber)
        websocket.messages.clear()
    connection._turn_detector = _FakeTurnDetector(
        [
            _speech_started_result(),
            TurnDetectionResult(
                is_speech=False,
                speech_active=False,
                speech_stopped=True,
                speech_probability=0.1,
                audio_end_ms=500,
                should_commit=True,
                create_response=False,
            ),
        ]
    )

    await connection._handle_audio_append(_audio_event(b"\x00\x00"))
    await connection._handle_audio_append(_audio_event(b"\x00\x40"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.speech_stopped",
        "input_audio_buffer.committed",
        "conversation.item.added",
        "conversation.item.done",
    ]
    assert connection.response_creates == []
    assert connection.session.input_audio_buffer == bytearray()
    assert connection._speech_item_id is None

    if transcription:
        tasks = list(connection._transcription_tasks.values())
        transcriber.release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        assert len(transcriber.calls) == 1
        assert json.loads(websocket.messages[-1])["type"] == "conversation.item.input_audio_transcription.completed"
    else:
        assert not connection._transcription_tasks


@pytest.mark.asyncio
async def test_server_vad_clear_resets_detector_state(transcription_logs) -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket)
    detector = _FakeTurnDetector([])
    connection._turn_detector = detector
    connection._speech_item_id = "item_existing"
    connection.session.input_audio_buffer.extend(b"\x00\x00")

    await connection._handle_audio_clear(types.InputAudioBufferClearEvent(type="input_audio_buffer.clear"))

    events = [json.loads(message) for message in websocket.messages]
    assert [event["type"] for event in events] == ["input_audio_buffer.cleared"]
    assert connection.session.input_audio_buffer == bytearray()
    assert connection._speech_item_id is None
    assert detector.reset_count == 1
    assert len(transcription_logs.records) == 1
    record = transcription_logs.records[0]
    assert record.levelno == logging.INFO
    assert record.exc_info is None
    assert "Audio buffer cleared by client" in record.getMessage()
    assert connection.session.session_id in record.getMessage()
    assert "discarded_bytes=2 speech_active=True" in record.getMessage()
    transcription_logs.clear()
    await connection._handle_audio_clear(types.InputAudioBufferClearEvent(type="input_audio_buffer.clear"))
    assert not transcription_logs.records
