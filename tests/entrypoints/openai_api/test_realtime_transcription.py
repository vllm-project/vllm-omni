# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Realtime input audio transcription (#11074).

``session.type: "transcription"`` turns a conversation realtime session
into a transcription-only one: every committed audio turn — by server VAD or
by ``input_audio_buffer.commit`` — becomes a single ASR request whose text
streams back as ``conversation.item.input_audio_transcription.delta`` and
finishes with ``.completed`` or ``.failed``. The client-event adapter rejects the session
type itself (``Literal["realtime"]``), so the connection absorbs it from the
raw JSON and normalizes the frame before validation; the parsed mode and
knobs are normalized onto the session config and the mode is committed only
when the update is accepted, so a rejected update never changes the live
mode. ASR runs on a worker off the read loop, so frames keep being received
while a turn transcribes and a disconnect aborts the in-flight request.
"""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import WebSocketDisconnect
from openai.types import realtime as types
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import FinishReason

from tests.helpers.serving_chat import make_text_omni_output
from vllm_omni.engine.duplex.turn_detection import (
    ServerTurnDetector,
    TurnDetectionConfig,
    TurnDetectionResult,
)
from vllm_omni.entrypoints.duplex.openai import OpenAIRealtimeHandler
from vllm_omni.entrypoints.openai.api_server import _init_transcription_services
from vllm_omni.entrypoints.openai.realtime.connection import OpenAIFullDuplexConnection, _parse_client_event
from vllm_omni.entrypoints.transcription import SameModelTranscriber, TranscriptionStage, resolve_transcription_stage
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import Qwen2_5OmniForConditionalGeneration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeWebSocket:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send_text(self, message: str) -> None:
        self.messages.append(message)


class _InboundFakeWebSocket(_FakeWebSocket):
    """Feeds scripted client frames to ``handle_connection``'s read loop.

    Stay connected after the last frame until the test observes its reply.
    """

    def __init__(self, incoming_messages: list[str]) -> None:
        super().__init__()
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        for message in incoming_messages:
            self.incoming.put_nowait(message)
        self.sent = asyncio.Event()

    async def send_text(self, message: str) -> None:
        await super().send_text(message)
        self.sent.set()

    async def wait_for_event(self, event_type: str, count: int = 1) -> None:
        while len(_events_of_type(self, event_type)) < count:
            self.sent.clear()
            await asyncio.wait_for(self.sent.wait(), timeout=5)

    @asynccontextmanager
    async def connected(self, serve):
        task = asyncio.create_task(serve)
        try:
            yield
        finally:
            self.incoming.put_nowait(None)
            await asyncio.wait_for(task, timeout=5)

    async def accept(self) -> None:
        pass

    async def receive_text(self) -> str:
        message = await self.incoming.get()
        if message is None:
            raise WebSocketDisconnect()
        return message


class _FakeTurnDetector(ServerTurnDetector):
    def __init__(self, results: list[TurnDetectionResult]) -> None:
        super().__init__(TurnDetectionConfig())
        self.results = list(results)

    def process(
        self,
        base64_audio: str,
        *,
        fmt: str,
        sample_rate_hz: int | None,
        audio_end_ms: int | None = None,
    ) -> TurnDetectionResult:
        return self.results.pop(0)


class _TranscribingEngine(SimpleNamespace):
    """``engine.generate`` returns a scripted text-chunk stream."""

    def __init__(self, text_chunks: list[str]) -> None:
        super().__init__(
            model_config=SimpleNamespace(max_model_len=100),
            default_sampling_params_list=[SamplingParams()],
        )
        self.text_chunks = list(text_chunks)

    async def generate(self, *, prompt, request_id, sampling_params_list, output_modalities):
        for index, chunk in enumerate(self.text_chunks, start=1):
            reason = str(FinishReason.STOP) if index == len(self.text_chunks) else None
            yield make_text_omni_output(request_id=request_id, text=chunk, finish_reason=reason)


def _chat_handler():
    instructions = []

    async def preprocess_chat(request, messages, **kwargs):
        if messages and messages[0]["role"] == "system":
            instructions.append(messages[0]["content"])
        return messages, [{"prompt_token_ids": [1, 2]}]

    return SimpleNamespace(
        renderer=SimpleNamespace(get_tokenizer=lambda: object()),
        chat_template=None,
        chat_template_content_format="auto",
        _effective_chat_template_kwargs=lambda request: {},
        _preprocess_chat=preprocess_chat,
        _fix_audio_stream_output_kinds=lambda params, modalities: params,
        instructions=instructions,
    )


def _make_connection(websocket: _FakeWebSocket, engine) -> OpenAIFullDuplexConnection:
    engine.model_config.hf_config = SimpleNamespace()
    return OpenAIFullDuplexConnection(
        websocket=websocket,
        engine=engine,
        model_name="test-model",
        chat_handler=_chat_handler(),
    )


def _transcription_update() -> str:
    """A client's raw session.update asking for a transcription session."""
    return json.dumps(
        {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "input_audio_transcription": {"language": "en", "prompt": "board meeting"},
            },
        }
    )


def _audio_append(audio: bytes) -> str:
    return json.dumps(
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(audio).decode("ascii"),
        }
    )


def _sent_events(websocket: _FakeWebSocket) -> list[dict]:
    return [json.loads(message) for message in websocket.messages]


def _events_of_type(websocket: _FakeWebSocket, event_type: str) -> list[dict]:
    return [e for e in _sent_events(websocket) if e.get("type") == event_type]


@pytest.mark.asyncio
@pytest.mark.parametrize("native_available", [False, True])
async def test_transcription_session_over_wire(mocker, native_available) -> None:
    """The full loop: update, append, commit, stream, complete, disconnect."""
    websocket = _InboundFakeWebSocket(
        [
            _transcription_update(),
            _audio_append(b"\x01\x02" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
    )
    connection = _make_connection(websocket, _TranscribingEngine(["hello ", "world"]))
    if native_available:
        connection._transcriber = mocker.Mock(spec=SameModelTranscriber)
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("conversation.item.input_audio_transcription.completed")

    if native_available:
        connection._transcriber.transcribe_pcm.assert_not_awaited()
    events = _sent_events(websocket)
    event_types = [e["type"] for e in events]
    # The update was accepted — the normalized session type validates.
    assert "session.updated" in event_types
    assert "error" not in event_types
    deltas = _events_of_type(websocket, "conversation.item.input_audio_transcription.delta")
    completed = _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    assert [d["delta"] for d in deltas] == ["hello ", "world"]
    assert len(completed) == 1
    assert completed[0]["transcript"] == "hello world"
    assert completed[0]["item_id"] == deltas[0]["item_id"]
    # The legacy flat knobs are normalized onto the GA transcription config.
    transcription = connection.session.config.audio.input.transcription
    assert transcription is not None
    assert transcription.language == "en"
    assert transcription.prompt == "board meeting"


@pytest.mark.asyncio
async def test_transcription_session_turn_detection_null_disables_vad() -> None:
    """An explicit ``turn_detection: null`` update disables server VAD."""
    websocket = _InboundFakeWebSocket(
        [
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {"input": {"turn_detection": {"type": "server_vad"}}},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "transcription",
                        "audio": {"input": {"turn_detection": None}},
                    },
                }
            ),
        ],
    )
    connection = _make_connection(websocket, _TranscribingEngine([]))
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("session.updated", count=2)

    updates = _events_of_type(websocket, "session.updated")
    assert len(updates) == 2
    assert updates[0]["session"]["audio"]["input"]["turn_detection"]["type"] == "server_vad"
    assert "turn_detection" not in updates[1]["session"]["audio"]["input"]
    audio_input = connection.session.config.audio.input
    assert audio_input is not None
    assert audio_input.turn_detection is None
    assert connection._turn_detector is None


@pytest.mark.asyncio
async def test_realtime_session_transcribes_committed_audio() -> None:
    """audio.input.transcription uses the same worker in a conversation session."""
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine(["hello"]))
    session = types.RealtimeSessionCreateRequest.model_validate(
        {
            "type": "realtime",
            "audio": {
                "input": {
                    "transcription": {
                        "model": "whisper-1",
                        "language": "en",
                        "prompt": "board meeting",
                        "delay": "low",
                    }
                }
            },
        }
    )
    await connection._handle_session_update(types.SessionUpdateEvent(type="session.update", session=session))

    transcription = connection.session.config.audio.input.transcription
    assert transcription is not None
    assert transcription.model == "test-model"
    assert transcription.delay is None
    assert connection._transcription_mode is False

    connection.session.input_audio_buffer.extend(b"\x01\x02" * 100)
    await connection._handle_audio_commit(types.InputAudioBufferCommitEvent(type="input_audio_buffer.commit"))
    try:
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5.0)
    finally:
        await connection._cancel_active_transcription()

    completed = _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    assert len(completed) == 1
    assert completed[0]["transcript"] == "hello"
    completed_event = types.ConversationItemInputAudioTranscriptionCompletedEvent.model_validate(completed[0])
    assert completed_event.usage.type == "duration"
    assert completed_event.usage.seconds == pytest.approx(200 / (2 * 24000))
    assert "The language is en." in connection.chat_handler.instructions[-1]
    assert "Context: board meeting" in connection.chat_handler.instructions[-1]

    # A realtime session keeps its normal response path alongside input ASR.
    async def generate(**request):
        yield make_text_omni_output(text="answer", finish_reason="stop")

    connection.engine.generate = generate
    connection.engine.model_config.max_model_len = 4096
    await connection._handle_response_create(
        types.ResponseCreateEvent.model_validate(
            {"type": "response.create", "response": {"output_modalities": ["text"]}}
        )
    )
    assert connection._response_task is not None
    await asyncio.wait_for(connection._response_task, timeout=5.0)
    assert _events_of_type(websocket, "response.created")
    (done,) = _events_of_type(websocket, "response.done")
    assert done["response"]["status"] == "completed"
    assert connection.session.items[-1].content[0].text == "answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("flat", [False, True], ids=["nested", "flat"])
async def test_realtime_generic_transcription_wire_updates(flat: bool, mocker) -> None:
    engine = _TranscribingEngine(["hello"])
    engine.model_config.hf_config = SimpleNamespace()
    engine.output_modalities = ["text", "audio"]
    engine._compute_final_output_stage_ids = lambda modalities: [0]
    engine.engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(is_comprehension=True, final_output=True, final_output_type="text")],
        stage_vllm_configs=[SimpleNamespace(model_config=engine.model_config)],
    )
    resolve = mocker.patch(
        "vllm.model_executor.model_loader.get_model_cls", return_value=Qwen2_5OmniForConditionalGeneration
    )
    engine.transcription_stage = resolve_transcription_stage(engine)
    resolve.assert_called_once_with(engine.model_config)
    assert engine.transcription_stage is None
    paths = [SimpleNamespace(name="test-model")]
    state = SimpleNamespace(
        supported_tasks=("generate",),
        engine_client=engine,
        openai_serving_models=SimpleNamespace(base_model_paths=paths),
        openai_serving_chat=_chat_handler(),
    )
    _init_transcription_services(engine, state, SimpleNamespace(), paths, None)
    assert state.openai_serving_transcription is state.same_model_transcriber is None

    def transcription_fields(value):
        return {"input_audio_transcription": value} if flat else {"audio": {"input": {"transcription": value}}}

    options = {
        "model": "whisper-1",
        "language": "en",
        "prompt": "board meeting",
        "delay": "low",
        "keywords": ["budget"],
        "languages": ["en"],
    }
    commit = json.dumps({"type": "input_audio_buffer.commit"})
    websocket = _InboundFakeWebSocket(
        [
            _realtime_update(**transcription_fields(options)),
            _realtime_update(instructions="Be brief"),
            _realtime_update(**transcription_fields({"language": "de"})),
            _audio_append(b"\x01\x02" * 100),
            commit,
            _realtime_update(**transcription_fields(None)),
            _audio_append(b"\x03\x04" * 100),
            commit,
        ]
    )
    websocket.app = SimpleNamespace(state=state)
    websocket.query_params = {"model": "test-model"}
    handler = OpenAIRealtimeHandler.from_engine_client(engine)
    async with websocket.connected(handler.handle_websocket(websocket)):
        await websocket.wait_for_event("input_audio_buffer.committed", count=2)
        await websocket.wait_for_event("conversation.item.input_audio_transcription.completed")
    updates = _events_of_type(websocket, "session.updated")
    assert len(updates) == 4
    for event, language in zip(updates[:3], ("en", "en", "de"), strict=True):
        assert event["session"]["type"] == "realtime"
        assert event["session"]["audio"]["input"]["transcription"] == {
            "model": "test-model",
            "language": language,
            "prompt": "board meeting",
        }
    assert "transcription" not in updates[-1]["session"]["audio"]["input"]
    assert not _events_of_type(websocket, "error")
    first, second = _events_of_type(websocket, "input_audio_buffer.committed")
    assert first["item_id"] != second["item_id"]
    [completed] = _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    assert completed["item_id"] == first["item_id"]
    assert completed["transcript"] == "hello"
    (instructions,) = state.openai_serving_chat.instructions
    assert "The language is de." in instructions
    assert "Context: board meeting" in instructions


def _native_caption_connection(websocket, mocker):
    engine = _TranscribingEngine([])
    engine.renderer = mocker.Mock()
    model = mocker.Mock(supported_languages={"en": "English"})
    connection = _make_connection(websocket, engine)
    stage = TranscriptionStage(0, engine.model_config, model)
    connection._transcriber = SameModelTranscriber(engine, stage, {"test-model"})
    return connection


def _realtime_update(**fields):
    return json.dumps({"type": "session.update", "session": {"type": "realtime", **fields}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid,code",
    [
        ({"input_audio_transcription": {"model": "other"}}, "invalid_request_error"),
        ({"audio": {"input": {"transcription": {"language": "xx"}}}}, "invalid_request_error"),
        ({"input_audio_transcription": {"delay": "low"}}, "invalid_event"),
        ({"audio": {"input": None}, "input_audio_transcription": {}}, "invalid_event"),
        ({"audio": {"input": {"transcription": {}}}, "input_audio_transcription": None}, "invalid_event"),
    ],
)
async def test_native_caption_rejection_keeps_the_accepted_session(mocker, invalid, code):
    accepted = {"language": "en", "prompt": "names"}
    websocket = _InboundFakeWebSocket(
        [
            _realtime_update(input_audio_transcription=accepted, instructions="original"),
            _realtime_update(**invalid, instructions="rejected"),
            _audio_append(b"AB" * 240),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ]
    )
    connection = _native_caption_connection(websocket, mocker)
    recognize = mocker.patch.object(connection._transcriber, "transcribe_pcm", return_value="hello")
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("conversation.item.input_audio_transcription.completed")

    (error,) = _events_of_type(websocket, "error")
    assert error["error"]["code"] == code
    (ack,) = _events_of_type(websocket, "session.updated")
    assert connection.session.config.instructions == "original"
    recognize.assert_awaited_once()
    settings = recognize.await_args.args[2].model_dump()
    assert settings == ack["session"]["audio"]["input"]["transcription"] == {"model": "test-model", **accepted}


@pytest.mark.asyncio
async def test_native_caption_updates_replace_only_the_transcription_specification(mocker):
    websocket = _InboundFakeWebSocket(
        [
            _realtime_update(input_audio_transcription={"prompt": "names"}),
            _realtime_update(instructions="Answer briefly"),
            _realtime_update(input_audio_transcription={"language": "en"}),
            _realtime_update(input_audio_transcription=None),
        ]
    )
    connection = _native_caption_connection(websocket, mocker)
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("session.updated", count=4)

    assert not _events_of_type(websocket, "error")
    sessions = [event["session"] for event in _events_of_type(websocket, "session.updated")]
    assert all(session["type"] == "realtime" for session in sessions)
    assert sessions[-1]["instructions"] == "Answer briefly"
    assert [session["audio"]["input"].get("transcription") for session in sessions] == [
        {"model": "test-model", "prompt": "names"},
        {"model": "test-model", "prompt": "names"},
        {"model": "test-model", "language": "en"},
        None,
    ]


@pytest.mark.asyncio
async def test_realtime_transcription_and_response_complete_concurrently() -> None:
    """ASR and a VAD-triggered response run at the same time and both finish."""
    release_asr = asyncio.Event()
    asr_started = asyncio.Event()

    async def generate(*, request_id, **kwargs):
        if request_id.startswith("transcription"):
            asr_started.set()
            await release_asr.wait()
            yield make_text_omni_output(text="hello", finish_reason="stop")
        else:
            yield make_text_omni_output(text="answer", finish_reason="stop")

    websocket = _FakeWebSocket()
    engine = _TranscribingEngine([])
    engine.model_config.max_model_len = 4096
    engine.generate = generate
    connection = _make_connection(websocket, engine)
    session = types.RealtimeSessionCreateRequest.model_validate(
        {
            "type": "realtime",
            "output_modalities": ["text"],
            "audio": {
                "input": {
                    "transcription": {"language": "en"},
                    "turn_detection": {"type": "server_vad", "create_response": True},
                }
            },
        }
    )
    await connection._handle_session_update(types.SessionUpdateEvent(type="session.update", session=session))
    connection._turn_detector = _FakeTurnDetector(
        [
            TurnDetectionResult(
                is_speech=False,
                speech_active=False,
                speech_stopped=True,
                should_commit=True,
                create_response=True,
            )
        ]
    )

    try:
        await connection._dispatch_event(_parse_client_event(_audio_append(b"\x01\x02" * 100)))
        await asyncio.wait_for(asr_started.wait(), timeout=5)
        assert connection._response_task is not None
        await asyncio.wait_for(connection._response_task, timeout=5.0)
        (done,) = _events_of_type(websocket, "response.done")
        assert done["response"]["status"] == "completed"
        assert connection.session.items[-1].content[0].text == "answer"
        assert not _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
        release_asr.set()
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5.0)
    finally:
        await connection._cleanup()

    completed = _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    assert len(completed) == 1
    assert completed[0]["transcript"] == "hello"


@pytest.mark.asyncio
async def test_realtime_session_without_transcription_does_not_enqueue() -> None:
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine(["unused"]))
    connection.session.input_audio_buffer.extend(b"\x01\x02" * 100)

    await connection._handle_audio_commit(types.InputAudioBufferCommitEvent(type="input_audio_buffer.commit"))

    assert connection._transcription_task is None
    assert connection._transcription_queue.empty()


@pytest.mark.asyncio
async def test_session_update_clears_transcription_logprob_include() -> None:
    """Logprobs are not implemented, so session.updated must not echo them."""
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    session = types.RealtimeSessionCreateRequest.model_validate(
        {
            "type": "realtime",
            "include": ["item.input_audio_transcription.logprobs"],
            "audio": {"input": {"transcription": {"language": "en"}}},
        }
    )

    await connection._handle_session_update(types.SessionUpdateEvent(type="session.update", session=session))

    updated = _events_of_type(websocket, "session.updated")[-1]["session"]
    assert "include" not in updated
    assert connection.session.config.include is None
    assert connection.session.config.audio.input.transcription is not None


@pytest.mark.asyncio
async def test_rejected_update_keeps_live_mode_and_knobs() -> None:
    """A rejected session.update must not change the live mode or knobs.

    The second update is rejected at session-level validation (semantic_vad
    requires interrupt_response=true) while carrying an explicit realtime
    type and replacement ASR knobs; the following committed turn still
    transcribes with the original settings.
    """
    rejected_update = json.dumps(
        {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "input_audio_transcription": {"language": "fr", "prompt": "stadium tour"},
                "audio": {"input": {"turn_detection": {"type": "semantic_vad", "interrupt_response": False}}},
            },
        }
    )
    websocket = _InboundFakeWebSocket(
        [
            _transcription_update(),
            rejected_update,
            _audio_append(b"\x01\x02" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
    )
    connection = _make_connection(websocket, _TranscribingEngine(["hello"]))
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("conversation.item.input_audio_transcription.completed")

    # The second update was rejected, not silently applied.
    errors = _events_of_type(websocket, "error")
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == "unsupported_turn_detection"
    # The live mode and knobs are the ones from the accepted update.
    assert connection._pending_transcription_mode is None
    assert connection._transcription_mode is True
    transcription = connection.session.config.audio.input.transcription
    assert transcription is not None
    assert transcription.language == "en"
    assert transcription.prompt == "board meeting"
    instructions = connection.chat_handler.instructions[-1]
    assert "The language is en." in instructions
    assert "Context: board meeting" in instructions
    assert "fr" not in instructions
    assert "stadium" not in instructions


@pytest.mark.asyncio
async def test_invalid_event_discards_staged_transcription_mode() -> None:
    update = json.loads(_transcription_update())
    update["event_id"] = ["not a string"]
    websocket = _InboundFakeWebSocket([json.dumps(update)])
    connection = _make_connection(websocket, _TranscribingEngine([]))
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("error")

    assert connection._pending_transcription_mode is None
    assert not connection._transcription_mode
    assert not _events_of_type(websocket, "session.updated")


@pytest.mark.asyncio
async def test_partial_transcription_update_preserves_asr_options() -> None:
    """An unrelated transcription update keeps the existing language and prompt."""
    partial_update = json.dumps(
        {
            "type": "session.update",
            "session": {"type": "transcription", "audio": {"input": {"turn_detection": None}}},
        }
    )
    websocket = _InboundFakeWebSocket(
        [
            _transcription_update(),
            partial_update,
            _audio_append(b"\x01\x02" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
    )
    connection = _make_connection(websocket, _TranscribingEngine(["hello"]))
    async with websocket.connected(connection.handle_connection()):
        await websocket.wait_for_event("conversation.item.input_audio_transcription.completed")

    assert not _events_of_type(websocket, "error")
    transcription = connection.session.config.audio.input.transcription
    assert transcription is not None
    assert transcription.language == "en"
    assert transcription.prompt == "board meeting"
    instructions = connection.chat_handler.instructions[-1]
    assert "The language is en." in instructions
    assert "Context: board meeting" in instructions


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["realtime", "transcription"])
async def test_streaming_asr_skips_deleted_recordings_and_keeps_draining(mode) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    calls = []

    async def generate(**request):
        calls.append(request["request_id"])
        if len(calls) == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        yield make_text_omni_output(text="new recording", finish_reason="stop")

    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    connection.engine.generate = generate
    update = json.loads(_transcription_update())
    update["session"]["type"] = mode
    await connection._dispatch_event(_parse_client_event(connection._absorb_transcription_session(json.dumps(update))))
    try:
        for item_id in ("active", "queued"):
            connection.session.input_audio_buffer.extend(b"AA")
            await connection._commit_audio_buffer(item_id=item_id)
        await asyncio.wait_for(started.wait(), timeout=5)
        for item_id in ("queued", "active"):
            await connection._handle_item_delete(
                types.ConversationItemDeleteEvent(type="conversation.item.delete", item_id=item_id)
            )
        connection.session.input_audio_buffer.extend(b"BB")
        await connection._commit_audio_buffer(item_id="queued")
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)

        assert cancelled.is_set()
        assert len(calls) == 2
        captions = [event for event in _sent_events(websocket) if "input_audio_transcription." in event["type"]]
        assert [(event["item_id"], event["type"].split(".")[-1]) for event in captions] == [
            ("queued", "delta"),
            ("queued", "completed"),
        ]
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
async def test_delete_while_sending_delta_closes_suspended_generation() -> None:
    sending = asyncio.Event()
    closed = asyncio.Event()

    class BlockedSocket(_FakeWebSocket):
        async def send_text(self, message):
            if json.loads(message)["type"] == "conversation.item.input_audio_transcription.delta":
                sending.set()
                await asyncio.Event().wait()
            await super().send_text(message)

    async def stream():
        try:
            yield make_text_omni_output(text="partial")
        finally:
            closed.set()

    websocket = BlockedSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    # Keep a reference so garbage collection cannot mask a missing aclose().
    generator = stream()
    connection.engine.generate = lambda **kwargs: generator
    await connection._dispatch_event(
        _parse_client_event(connection._absorb_transcription_session(_transcription_update()))
    )
    try:
        connection.session.input_audio_buffer.extend(b"AA")
        await connection._commit_audio_buffer(item_id="active")
        await asyncio.wait_for(sending.wait(), timeout=5)
        delete = types.ConversationItemDeleteEvent(type="conversation.item.delete", item_id="active")
        await asyncio.wait_for(connection._handle_item_delete(delete), timeout=5)
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
        assert closed.is_set()
        assert not any("input_audio_transcription." in event["type"] for event in _sent_events(websocket))
    finally:
        await connection._cleanup()
        await generator.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,chunks", [("realtime", []), ("transcription", [" ", "\n"])])
async def test_streaming_asr_fails_empty_recording_result(mode, chunks) -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine(chunks))
    update = json.loads(_transcription_update())
    update["session"]["type"] = mode
    await connection._dispatch_event(_parse_client_event(connection._absorb_transcription_session(json.dumps(update))))
    try:
        connection.session.input_audio_buffer.extend(b"AA")
        await connection._commit_audio_buffer(item_id="silent")
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
        (failed,) = _events_of_type(websocket, "conversation.item.input_audio_transcription.failed")
        assert failed["item_id"] == "silent"
        assert failed["error"]["code"] == "transcription_empty"
        assert not _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["realtime", "transcription"])
@pytest.mark.parametrize("finish_reason", ["length", "abort", None])
async def test_streaming_asr_never_completes_partial_transcript(mode, finish_reason) -> None:
    async def generate(**kwargs):
        yield make_text_omni_output(text="partial")
        if finish_reason is not None:
            yield make_text_omni_output(text="", finish_reason=finish_reason)

    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    connection.engine.generate = generate
    update = json.loads(_transcription_update())
    update["session"]["type"] = mode
    await connection._dispatch_event(_parse_client_event(connection._absorb_transcription_session(json.dumps(update))))
    try:
        connection.session.input_audio_buffer.extend(b"AA")
        await connection._commit_audio_buffer(item_id="interrupted")
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
        (delta,) = _events_of_type(websocket, "conversation.item.input_audio_transcription.delta")
        assert delta["delta"] == "partial"
        (failed,) = _events_of_type(websocket, "conversation.item.input_audio_transcription.failed")
        assert failed["item_id"] == delta["item_id"] == "interrupted"
        assert failed["error"]["code"] == "transcription_error"
        assert not _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
async def test_streaming_asr_limit_counts_active_and_queued_recordings(monkeypatch) -> None:
    monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.connection.MAX_PENDING_TRANSCRIPTIONS", 2)
    started = asyncio.Event()
    release = asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await release.wait()
        yield make_text_omni_output(text="words", finish_reason="stop")

    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    connection.engine.generate = generate
    await connection._dispatch_event(
        _parse_client_event(connection._absorb_transcription_session(_transcription_update()))
    )
    try:
        for item_id in ("active", "queued", "overflow"):
            connection.session.input_audio_buffer.extend(b"AA")
            await connection._commit_audio_buffer(item_id=item_id)
            await asyncio.wait_for(started.wait(), timeout=5)
        (failed,) = _events_of_type(websocket, "conversation.item.input_audio_transcription.failed")
        assert failed["item_id"] == "overflow"
        assert failed["error"]["code"] == "transcription_queue_full"
        assert connection.session.find_item("overflow").content[0].audio == base64.b64encode(b"AA").decode()
        release.set()
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
        completed = _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
        assert [event["item_id"] for event in completed] == ["active", "queued"]
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("late_result", [False, True])
async def test_read_loop_stays_live_during_asr_and_abort_on_disconnect(late_result) -> None:
    """Frames are received while ASR is pending; disconnect aborts it once.

    The engine holds the generator open, so the committed turn's ASR never
    finishes on its own: the read loop must still serve a following
    ``input_audio_buffer.clear``, and the disconnect must abort the
    in-flight request exactly once and stop the worker.
    """
    started = asyncio.Event()
    closed = asyncio.Event()
    aborted: list[str] = []

    class _HeldEngine(SimpleNamespace):
        def __init__(self) -> None:
            super().__init__(
                model_config=SimpleNamespace(max_model_len=100),
                default_sampling_params_list=[SamplingParams()],
            )

        def generate(self, *, prompt, request_id, sampling_params_list, output_modalities):
            async def _stream():
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if not late_result:
                        raise
                    yield SimpleNamespace(outputs=[SimpleNamespace(text="too late")])
                finally:
                    closed.set()

            return _stream()

        async def abort(self, request_id):
            aborted.append(request_id)

    websocket = _InboundFakeWebSocket(
        [
            _transcription_update(),
            _audio_append(b"\x01\x02" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
    )
    connection = _make_connection(websocket, _HeldEngine())
    async with websocket.connected(connection.handle_connection()):
        await asyncio.wait_for(started.wait(), timeout=5)
        websocket.incoming.put_nowait(json.dumps({"type": "input_audio_buffer.clear"}))
        await websocket.wait_for_event("input_audio_buffer.cleared")
        job = connection._active_transcription_job
        assert job is not None and not job.done()
        assert not _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    assert len(aborted) == 1
    assert aborted[0].startswith("transcription")
    assert closed.is_set() and job.done()
    assert connection._active_transcription_job is None
    assert connection._transcription_task is None or connection._transcription_task.done()
    # No transcript events leak to a client that is already gone.
    assert not any("input_audio_transcription." in event["type"] for event in _sent_events(websocket))


async def _commit_vad_turn(connection, *, create_response: bool) -> None:
    connection._turn_detector = _FakeTurnDetector(
        [
            TurnDetectionResult(
                is_speech=False,
                speech_active=False,
                speech_stopped=True,
                should_commit=True,
                create_response=create_response,
            )
        ]
    )
    try:
        await connection._dispatch_event(_parse_client_event(_audio_append(b"\x01\x02" * 100)))
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
async def test_vad_committed_turn_transcribes_without_create_response() -> None:
    """A VAD turn committed under create_response=false still reaches ASR.

    The knob only gates the conversation response a transcription session
    never creates; without this routing the committed audio would be
    dropped from ASR with nothing but input_audio_buffer.committed sent.
    """
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine(["hello"]))
    connection._absorb_transcription_session(_transcription_update())
    connection._commit_transcription_session()
    await _commit_vad_turn(connection, create_response=False)

    events = _sent_events(websocket)
    completed = [e for e in events if e["type"] == "conversation.item.input_audio_transcription.completed"]
    assert len(completed) == 1
    assert completed[0]["transcript"] == "hello"
    assert not any(e["type"].startswith("response.") for e in events)


@pytest.mark.asyncio
async def test_realtime_session_vad_commit_transcribes() -> None:
    """A VAD commit in a conversation session also reaches input ASR."""
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine(["hello"]))
    session = types.RealtimeSessionCreateRequest.model_validate(
        {
            "type": "realtime",
            "audio": {"input": {"transcription": {"language": "en"}}},
        }
    )
    await connection._handle_session_update(types.SessionUpdateEvent(type="session.update", session=session))
    await _commit_vad_turn(connection, create_response=False)

    completed = _events_of_type(websocket, "conversation.item.input_audio_transcription.completed")
    assert len(completed) == 1
    assert completed[0]["transcript"] == "hello"
    assert connection._transcription_mode is False
    assert not [e for e in _sent_events(websocket) if e["type"].startswith("response.")]


@pytest.mark.asyncio
async def test_server_vad_committed_turn_transcribes() -> None:
    """A VAD end-of-speech commit routes to ASR, not response.create."""
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine(["hello"]))
    connection._absorb_transcription_session(_transcription_update())
    connection._commit_transcription_session()
    await _commit_vad_turn(connection, create_response=True)

    events = _sent_events(websocket)
    completed = [e for e in events if e["type"] == "conversation.item.input_audio_transcription.completed"]
    assert len(completed) == 1
    assert completed[0]["transcript"] == "hello"
    # No response lifecycle events leak into a transcription session.
    assert not [e for e in events if e["type"].startswith("response.")]


@pytest.mark.asyncio
async def test_response_create_rejected_in_transcription_session() -> None:
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    connection._absorb_transcription_session(_transcription_update())
    connection._commit_transcription_session()

    await connection._handle_response_create(
        types.ResponseCreateEvent(type="response.create", event_id="evt-1", response=None)
    )

    errors = [e for e in _sent_events(websocket) if e["type"] == "error"]
    assert len(errors) == 1
    assert "transcription session" in errors[0]["error"]["message"]


@pytest.mark.asyncio
async def test_transcription_engine_failure_emits_failed() -> None:
    class _FailingEngine(SimpleNamespace):
        def __init__(self) -> None:
            super().__init__(
                model_config=SimpleNamespace(max_model_len=100),
                default_sampling_params_list=[SamplingParams()],
            )

        def generate(self, **_kwargs):
            async def _stream():
                raise RuntimeError("engine exploded")
                yield  # pragma: no cover

            return _stream()

    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _FailingEngine())
    connection._absorb_transcription_session(_transcription_update())
    connection._commit_transcription_session()
    audio = base64.b64encode(b"\x01\x02" * 100).decode("ascii")
    item = types.RealtimeConversationItemUserMessage(
        type="message",
        role="user",
        status="completed",
        content=[{"type": "input_audio", "audio": audio}],
    )

    await connection._run_transcription(item, "en", "board meeting")

    failed = [e for e in _sent_events(websocket) if e["type"] == "conversation.item.input_audio_transcription.failed"]
    assert len(failed) == 1
    assert failed[0]["content_index"] == 0
    assert failed[0]["error"]["code"] == "transcription_error"


@pytest.mark.asyncio
async def test_committed_turns_snapshot_their_asr_options() -> None:
    """Options are snapshotted at commit time, not dequeue time.

    With the first turn's ASR held, a second turn is committed under the
    original knobs, then an accepted session.update changes the language
    before the first turn releases: the queued turn still transcribes with
    the options it was committed under, while a later turn — committed after
    the update — uses the new ones.
    """
    started = asyncio.Event()
    release_first = asyncio.Event()

    class _HoldFirstEngine(SimpleNamespace):
        def __init__(self) -> None:
            super().__init__(
                model_config=SimpleNamespace(max_model_len=100),
                default_sampling_params_list=[SamplingParams()],
            )
            self.calls = 0

        def generate(self, *, prompt, request_id, sampling_params_list, output_modalities):
            first = self.calls == 0
            self.calls += 1

            async def _stream():
                if first:
                    started.set()
                    await release_first.wait()
                yield make_text_omni_output(request_id=request_id, text="t", finish_reason="stop")

            return _stream()

    fr_update = json.dumps(
        {
            "type": "session.update",
            "session": {"type": "transcription", "input_audio_transcription": {"language": "fr"}},
        }
    )
    websocket = _InboundFakeWebSocket(
        [
            _transcription_update(),
            _audio_append(b"\x01\x02" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
            _audio_append(b"\x03\x04" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
            fr_update,
            _audio_append(b"\x05\x06" * 100),
            json.dumps({"type": "input_audio_buffer.commit"}),
        ],
    )
    connection = _make_connection(websocket, _HoldFirstEngine())
    async with websocket.connected(connection.handle_connection()):
        await asyncio.wait_for(started.wait(), timeout=5)
        await websocket.wait_for_event("input_audio_buffer.committed", count=3)
        assert connection._transcription_queue.qsize() == 2
        release_first.set()
        await websocket.wait_for_event("conversation.item.input_audio_transcription.completed", count=3)

    turn_a, turn_b, turn_c = connection.chat_handler.instructions
    assert "The language is en." in turn_a
    # B was committed under the en knobs — the later fr update does not
    # change how it transcribes.
    assert "The language is en." in turn_b
    assert "The language is fr." not in turn_b
    assert "Context: board meeting" in turn_b
    # C was committed after the update: it uses the new language.
    assert "The language is fr." in turn_c
    # The prompt was omitted from the update, so it must keep its prior value.
    assert "Context: board meeting" in turn_c


@pytest.mark.asyncio
async def test_flat_transcription_prompt_null_clears_prompt() -> None:
    """An explicit prompt null clears it while omitted options are retained."""
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine([]))
    normalized = connection._absorb_transcription_session(_transcription_update())
    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(json.loads(normalized)))

    clear_prompt = json.dumps(
        {
            "type": "session.update",
            "session": {"type": "transcription", "input_audio_transcription": {"prompt": None}},
        }
    )
    normalized = connection._absorb_transcription_session(clear_prompt)
    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(json.loads(normalized)))

    transcription = connection.session.config.audio.input.transcription
    assert transcription is not None
    assert transcription.language == "en"
    assert transcription.prompt is None


@pytest.mark.asyncio
async def test_ga_session_shape_knobs_reach_the_asr() -> None:
    """The GA session shape carries the knobs under audio.input.transcription.

    The OpenAI SDK's ``type: "transcription"`` session sends language and
    prompt there with no flat key; both shapes must reach the ASR.
    """
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine(["hello"]))
    ga_update = json.dumps(
        {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {"input": {"transcription": {"language": "en", "prompt": "board meeting"}}},
            },
        }
    )

    out = connection._absorb_transcription_session(ga_update)
    # The session type is normalized for the adapter (its Literal is
    # "realtime"); the GA knobs ride audio.input.transcription, a known
    # field the adapter validates as-is.
    normalized = json.loads(out)
    assert normalized["session"]["type"] == "realtime"
    assert normalized["session"]["audio"]["input"]["transcription"] == {"language": "en", "prompt": "board meeting"}

    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(normalized))

    transcription = connection.session.config.audio.input.transcription
    assert connection._transcription_mode is True
    assert transcription is not None
    assert transcription.language == "en"
    assert transcription.prompt == "board meeting"


@pytest.mark.asyncio
async def test_prompt_preparation_failure_is_a_per_item_event() -> None:
    """A prompt-preparation failure ends with a per-item .failed event.

    The committed item is already announced and turns run asynchronously,
    so a generic session error without an item_id would leave the client
    unable to tell which item failed.
    """
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    connection._absorb_transcription_session(_transcription_update())
    connection._commit_transcription_session()

    async def _failing_prompt(request, messages, **kwargs):
        raise RuntimeError("prompt rendering exploded")

    connection.chat_handler._preprocess_chat = _failing_prompt
    audio = base64.b64encode(b"\x01\x02" * 100).decode("ascii")
    item = types.RealtimeConversationItemUserMessage(
        type="message",
        role="user",
        status="completed",
        id="item-prompt-fail",
        content=[{"type": "input_audio", "audio": audio}],
    )

    await connection._run_transcription(item, "en", "board meeting")

    failed = [e for e in _sent_events(websocket) if e["type"] == "conversation.item.input_audio_transcription.failed"]
    assert len(failed) == 1
    assert failed[0]["item_id"] == item.id
    assert failed[0]["content_index"] == 0
    assert failed[0]["error"]["code"] == "transcription_error"
    assert "prompt rendering exploded" in failed[0]["error"]["message"]
    # No generic session-level error was sent instead.
    assert not _events_of_type(websocket, "error")


@pytest.mark.asyncio
async def test_session_acknowledgement_echo_keeps_transcription_on() -> None:
    """session.updated reports the effective transcription session.

    A client that echoes the acknowledged settings back as its next update
    must keep the mode (and the knobs) instead of switching it off.
    """
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine([]))
    normalized = connection._absorb_transcription_session(_transcription_update())
    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(json.loads(normalized)))

    session_obj = connection._build_session_object()
    assert session_obj["type"] == "transcription"
    assert session_obj["object"] == "realtime.transcription_session"
    assert session_obj["id"] == connection.session.session_id
    assert session_obj["expires_at"] == int(connection.session.expires_at)
    assert session_obj["audio"]["input"]["transcription"] == {
        "model": "test-model",
        "language": "en",
        "prompt": "board meeting",
    }

    # Echo the acknowledged session back as the next update.
    echo = json.dumps({"type": "session.update", "session": session_obj})
    normalized = connection._absorb_transcription_session(echo)
    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(json.loads(normalized)))
    assert connection._transcription_mode is True
    transcription = connection.session.config.audio.input.transcription
    assert transcription is not None
    assert transcription.language == "en"
    assert transcription.prompt == "board meeting"


def test_absorb_stages_the_mode_and_normalizes_for_the_adapter() -> None:
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine([]))

    out = connection._absorb_transcription_session(_transcription_update())

    # Staged, not applied: the live mode is untouched until the update is
    # accepted and the staged mode committed.
    assert connection._pending_transcription_mode is True
    assert connection._transcription_mode is False
    normalized = json.loads(out)
    assert normalized["session"]["type"] == "realtime"
    # The legacy flat knobs are published on the standard GA path.
    assert normalized["session"]["audio"]["input"]["transcription"] == {"language": "en", "prompt": "board meeting"}
    assert "input_audio_transcription" not in normalized["session"]


def test_absorb_without_type_keeps_the_mode() -> None:
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine([]))
    connection._absorb_transcription_session(_transcription_update())
    connection._commit_transcription_session()

    # A later update without a session type (the common case) stages no mode
    # change: committing it must not switch the transcription session off.
    connection._absorb_transcription_session(json.dumps({"type": "session.update", "session": {"voice": "alloy"}}))
    connection._commit_transcription_session()
    assert connection._transcription_mode is True
    # An explicit realtime type does switch back to a conversation session.
    connection._absorb_transcription_session(json.dumps({"type": "session.update", "session": {"type": "realtime"}}))
    connection._commit_transcription_session()
    assert connection._transcription_mode is False


@pytest.mark.asyncio
async def test_switching_back_to_realtime_clears_transcription_config() -> None:
    """A type-only realtime switch must not keep the old transcription knobs."""
    websocket = _FakeWebSocket()
    connection = _make_connection(websocket, _TranscribingEngine([]))
    normalized = connection._absorb_transcription_session(_transcription_update())
    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(json.loads(normalized)))
    assert connection._transcription_mode is True

    switch = json.dumps({"type": "session.update", "session": {"type": "realtime"}})
    normalized = connection._absorb_transcription_session(switch)
    await connection._handle_session_update(types.SessionUpdateEvent.model_validate(json.loads(normalized)))

    assert connection._transcription_mode is False
    audio_input = connection.session.config.audio.input
    assert audio_input is not None
    assert audio_input.transcription is None
    assert _events_of_type(websocket, "session.updated")[-1]["session"]["type"] == "realtime"

    connection.session.input_audio_buffer.extend(b"\x01\x02" * 100)
    await connection._handle_audio_commit(types.InputAudioBufferCommitEvent(type="input_audio_buffer.commit"))
    assert connection._transcription_task is None


def test_absorb_passes_other_frames_through() -> None:
    connection = _make_connection(_FakeWebSocket(), _TranscribingEngine([]))

    for text in (
        json.dumps({"type": "input_audio_buffer.append", "audio": "dGVzdA=="}),
        "not json at all",
        json.dumps({"type": "session.update", "session": "not-a-dict"}),
    ):
        assert connection._absorb_transcription_session(text) == text
    assert connection._pending_transcription_mode is None
    assert connection._transcription_mode is False
