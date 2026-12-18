# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import wave
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from openai.types import realtime as types
from pydantic import ValidationError
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import RequestOutputKind, SamplingParams

from tests.helpers.serving_chat import build_serving_chat
from vllm_omni.entrypoints.openai.realtime.connection import (
    RESPONSE_CANCEL_NOT_ACTIVE,
    SAMPLE_RATE_HZ,
    OpenAIFullDuplexConnection,
    _parse_client_event,
    _ResolvedResponse,
)
from vllm_omni.entrypoints.openai.realtime.session import (
    ActiveResponse,
    AudioFullDuplexSessionState,
)
from vllm_omni.entrypoints.transcription import SameModelTranscriber, TranscriptionStage

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_audio_transcript_metadata_does_not_replace_recording():
    connection, renderer = _make_connection(max_model_len=1000)
    audio = b"\x01\x02" * 100
    item = types.RealtimeConversationItemUserMessage(
        type="message",
        role="user",
        id="spoken-question",
        content=[{"type": "input_audio", "audio": base64.b64encode(audio).decode(), "transcript": "Wie geht es dir?"}],
    )
    context = types.RealtimeConversationItemSystemMessage(
        type="message", role="system", id="chat-context", content=[{"type": "input_text", "text": "Existing chat"}]
    )
    await connection._build_full_prompt(items=[context, item])
    messages = renderer.conversations[-1]
    assert messages[0] == {"role": "system", "content": "Existing chat"}
    assert len(messages) == 2
    _assert_recording(messages[1], audio)


def _assert_recording(message, audio):
    assert message["role"] == "user"
    (part,) = message["content"]
    assert part["type"] == "input_audio"
    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as recording:
        assert recording.getframerate() == 24000
        assert recording.readframes(recording.getnframes()) == audio


class _FakeRenderer:
    def get_tokenizer(self) -> object:
        return object()

    def __init__(self) -> None:
        self.raw_prompt_lengths: list[int] = []
        self.message_counts: list[int] = []
        self.skip_mm_cache: list[bool] = []
        self.tokenization_params: list[Any] = []
        self.engine_inputs: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []
        self.token_counts: dict[int, int] = {}
        self.errors: dict[int, VLLMValidationError] = {}

    async def render_chat_async(
        self,
        conversations: list[list[dict[str, Any]]],
        _chat_params: Any,
        tok_params: Any,
    ):
        message_count = len(conversations[0])
        self.message_counts.append(message_count)
        self.conversations.append(conversations[0])
        raw_prompt_length = 2 * len(conversations[0])
        self.raw_prompt_lengths.append(raw_prompt_length)
        self.tokenization_params.append(tok_params)
        error = self.errors.get(message_count)
        if error is not None:
            raise error
        # Model-side expansion makes the rendered prompt much longer than its text tokens.
        token_count = self.token_counts.get(
            message_count,
            10 + 20 * raw_prompt_length,
        )
        engine_input = {
            "prompt_token_ids": [0] * token_count,
            "message_count": message_count,
        }
        self.engine_inputs.append(engine_input)
        return conversations, [engine_input]


class _FakeWebSocket:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send_text(self, message: str) -> None:
        self.messages.append(message)


class _ScriptedWebSocket(_FakeWebSocket):
    def __init__(self, incoming: list[str]) -> None:
        super().__init__()
        self.incoming = list(incoming)

    async def accept(self) -> None:
        pass

    async def receive_text(self) -> str:
        if self.incoming:
            return self.incoming.pop(0)
        raise WebSocketDisconnect()


def _make_connection(
    *,
    max_model_len: int = 100,
    websocket: Any = None,
    engine: Any = None,
    chat_handler: Any = None,
    hf_config: Any = None,
) -> tuple[OpenAIFullDuplexConnection, _FakeRenderer]:
    renderer = _FakeRenderer()
    model_config = SimpleNamespace(max_model_len=max_model_len, multimodal_config=None, hf_config=hf_config)
    if engine is not None and not hasattr(engine.model_config, "hf_config"):
        engine.model_config.hf_config = hf_config

    async def preprocess_chat(request: Any, messages: list[dict[str, Any]], **kwargs: Any):
        tok_params = request.build_tok_params(model_config)
        renderer.skip_mm_cache.append(bool(kwargs.get("skip_mm_cache", False)))
        return await renderer.render_chat_async(
            [messages],
            kwargs.get("default_template_kwargs"),
            tok_params,
        )

    connection = OpenAIFullDuplexConnection(
        websocket=websocket,
        engine=engine if engine is not None else SimpleNamespace(model_config=model_config),
        model_name="test-model",
        chat_handler=chat_handler
        if chat_handler is not None
        else SimpleNamespace(
            renderer=renderer,
            chat_template=None,
            chat_template_content_format="auto",
            _effective_chat_template_kwargs=lambda _request: {},
            _preprocess_chat=preprocess_chat,
            _fix_audio_stream_output_kinds=lambda params, _modalities: params,
        ),
    )
    return connection, renderer


def _message_item(
    item_id: str,
    text: str | None = None,
) -> types.RealtimeConversationItemUserMessage:
    return types.RealtimeConversationItemUserMessage(
        id=item_id,
        type="message",
        role="user",
        content=[{"type": "input_text", "text": text or item_id}],
    )


def _audio_item(item_id: str, audio: bytes) -> types.RealtimeConversationItemUserMessage:
    return types.RealtimeConversationItemUserMessage(
        id=item_id,
        type="message",
        role="user",
        content=[
            {
                "type": "input_audio",
                "audio": base64.b64encode(audio).decode("ascii"),
            }
        ],
    )


def _assistant_item(item_id: str, text: str) -> types.RealtimeConversationItemAssistantMessage:
    return types.RealtimeConversationItemAssistantMessage(
        id=item_id,
        type="message",
        role="assistant",
        status="completed",
        content=[{"type": "output_text", "text": text}],
    )


@pytest.mark.asyncio
async def test_correlated_response_keeps_context_but_excludes_later_audio():
    connection, _ = _make_connection(max_model_len=1000)
    first = _audio_item("first", b"\x01\x02")
    second = _audio_item("second", b"\x03\x04")
    context = types.RealtimeConversationItemSystemMessage(
        type="message", role="system", id="context", content=[{"type": "input_text", "text": "Current chat"}]
    )
    for item in (first, second, context):
        connection.session.insert_item(item)
    event = types.ResponseCreateEvent.model_validate(
        {"type": "response.create", "response": {"metadata": {"input_item_id": "first"}}}
    )
    response = connection._resolve_response(event.response)
    assert response.input_item_id == "first"
    assert response.metadata == {"input_item_id": "first"}
    assert await connection._truncate_prompt_items(response) == [first, context]
    assert connection.session.items == [first, second, context]


def test_correlated_response_rejects_deleted_audio():
    connection, _ = _make_connection()
    event = types.ResponseCreateEvent.model_validate(
        {"type": "response.create", "response": {"metadata": {"input_item_id": "deleted"}}}
    )
    with pytest.raises(ValueError, match="retained model context"):
        connection._resolve_response(event.response)


def _websocket_events(websocket: _FakeWebSocket) -> list[dict[str, Any]]:
    return [json.loads(message) for message in websocket.messages]


def _prompt_texts(conversation: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for message in conversation:
        content = message["content"]
        if isinstance(content, str):
            texts.append(content)
            continue
        texts.extend(part["text"] for part in content if part.get("type") == "text")
    return texts


async def _create_response(
    connection: OpenAIFullDuplexConnection,
) -> list[dict[str, Any]]:
    submitted: list[dict[str, Any]] = []

    async def run_response(_response_id: str, _response: Any, engine_input: dict[str, Any]) -> None:
        submitted.append(engine_input)
        connection.session.active_response = None

    connection._run_response = run_response
    await connection._handle_response_create(SimpleNamespace(event_id="evt_create", response=None))
    if connection._response_task is not None:
        await connection._response_task
    return submitted


@pytest.mark.asyncio
async def test_preflight_truncates_by_rendered_token_count() -> None:
    connection, renderer = _make_connection()

    first = _message_item("first")
    second = _message_item("second")
    items = [first, second]
    response = _ResolvedResponse(
        input=items,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )

    prompt_items = await connection._truncate_prompt_items(response)
    engine_input = await connection._build_full_prompt(
        tools=response.tools,
        instructions=response.instructions,
        items=prompt_items,
    )

    assert renderer.raw_prompt_lengths == [4, 2, 2]
    assert [len(prompt["prompt_token_ids"]) for prompt in renderer.engine_inputs] == [90, 50, 50]
    assert all(params.max_total_tokens == 100 for params in renderer.tokenization_params)
    assert all(params.max_output_tokens == 0 for params in renderer.tokenization_params)
    assert items == [first, second]
    assert prompt_items == [second]
    assert engine_input is renderer.engine_inputs[-1]


@pytest.mark.asyncio
async def test_input_images_map_to_chat_multimodal_prompt() -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    png_data_url = "data:image/png;base64," + base64.b64encode(b"png-frame").decode("ascii")
    jpeg_data_url = "data:image/jpeg;base64," + base64.b64encode(b"jpeg-frame").decode("ascii")
    event = types.ConversationItemCreateEvent.model_validate_json(
        json.dumps(
            {
                "type": "conversation.item.create",
                "event_id": "evt_create_image",
                "item": {
                    "id": "camera",
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Watch the camera."},
                        {"type": "input_image", "image_url": png_data_url, "detail": "low"},
                        {"type": "input_image", "image_url": jpeg_data_url},
                    ],
                },
            }
        )
    )

    assert isinstance(event.item, types.RealtimeConversationItemUserMessage)
    await connection._handle_item_create(event)
    item = connection.session.items[-1]

    await connection._build_full_prompt(instructions="Describe changes.", items=[item])

    message = renderer.conversations[0][-1]
    assert message["role"] == "user"
    assert message["content"] == [
        {"type": "text", "text": "Watch the camera."},
        {"type": "image_url", "image_url": {"url": png_data_url, "detail": "low"}},
        {"type": "image_url", "image_url": {"url": jpeg_data_url}},
    ]


@pytest.mark.parametrize("image_url", [None, ""])
def test_input_image_requires_an_image_url(image_url: str | None) -> None:
    connection, _renderer = _make_connection()
    item = types.RealtimeConversationItemUserMessage(
        id="camera",
        type="message",
        role="user",
        content=[{"type": "input_image", "image_url": image_url}],
    )

    with pytest.raises(ValueError, match="input_image"):
        connection._validate_input_item(item)


def test_assistant_output_audio_is_rejected() -> None:
    connection, _renderer = _make_connection()
    item = types.RealtimeConversationItemAssistantMessage(
        id="assistant-audio",
        type="message",
        role="assistant",
        status="completed",
        content=[{"type": "output_audio", "audio": base64.b64encode(b"\x00\x00").decode("ascii")}],
    )

    with pytest.raises(ValueError, match="assistant audio"):
        connection._validate_input_item(item)


@pytest.mark.asyncio
async def test_persistent_model_context_cursor_reuses_truncated_window() -> None:
    connection, renderer = _make_connection()
    first = _message_item("first")
    second = _message_item("second")
    connection.session.insert_item(first)
    connection.session.insert_item(second)
    response = _ResolvedResponse(
        input=None,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )

    prompt_items = await connection._truncate_prompt_items(response)
    await connection._build_full_prompt(
        tools=response.tools,
        instructions=response.instructions,
        items=prompt_items,
    )
    connection.session.commit_model_context_items(prompt_items)
    renderer.raw_prompt_lengths.clear()

    prompt_items = await connection._truncate_prompt_items(response)

    assert renderer.raw_prompt_lengths == [2]
    assert prompt_items == [second]
    assert connection.session.model_context_first_item_id == "second"
    assert not connection.session.model_context_cursor_at_end


@pytest.mark.asyncio
async def test_empty_model_context_allows_a_later_appended_item() -> None:
    connection, renderer = _make_connection(max_model_len=20)
    response = _ResolvedResponse(
        input=None,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )

    prompt_items = await connection._truncate_prompt_items(response)
    connection.session.commit_model_context_items(prompt_items)
    connection.session.insert_item(_message_item("appended"))

    assert renderer.raw_prompt_lengths == [0]
    assert prompt_items == []
    assert [item.id for item in connection.session.model_context_items()] == ["appended"]
    assert connection.session.model_context_first_item_id == "appended"
    assert not connection.session.model_context_cursor_at_end


@pytest.mark.asyncio
async def test_truncation_to_empty_selects_no_items_when_overhead_fits() -> None:
    connection, renderer = _make_connection(max_model_len=20)
    connection.session.insert_item(_message_item("item"))
    response = _ResolvedResponse(
        input=None,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )

    prompt_items = await connection._truncate_prompt_items(response)
    connection.session.commit_model_context_items(prompt_items)
    connection.session.insert_item(_message_item("appended"))

    assert renderer.raw_prompt_lengths == [2, 0]
    assert prompt_items == []
    assert [item.id for item in connection.session.model_context_items()] == ["appended"]


def test_model_context_cursor_moves_only_forward() -> None:
    session = AudioFullDuplexSessionState()

    session.insert_item(_message_item("first"))
    session.insert_item(_message_item("second"))
    session.insert_item(_message_item("third"))
    assert session.model_context_first_item_id == "first"
    assert session.model_context_items() == session.items

    session.commit_model_context_items(session.items[1:])
    session.insert_item(_message_item("before-second"), previous_item_id="first")
    assert session.model_context_first_item_id == "second"
    assert [item.id for item in session.model_context_items()] == ["second", "third"]

    session.insert_item(_message_item("after-second"), previous_item_id="second")
    assert session.model_context_first_item_id == "second"
    assert [item.id for item in session.model_context_items()] == [
        "second",
        "after-second",
        "third",
    ]

    session.remove_item("second")
    assert session.model_context_first_item_id == "after-second"
    assert [item.id for item in session.model_context_items()] == ["after-second", "third"]

    session.commit_model_context_items([])
    session.insert_item(_message_item("fourth"))
    session.insert_item(_message_item("root"), previous_item_id="root")
    assert session.model_context_first_item_id == "fourth"
    assert not session.model_context_cursor_at_end
    assert [item.id for item in session.model_context_items()] == ["fourth"]


@pytest.mark.asyncio
async def test_prompt_truncation_bisects_the_model_context_cursor() -> None:
    connection, renderer = _make_connection()
    items = [
        SimpleNamespace(
            id=f"item_{index}",
            type="message",
            role="user",
            content=[SimpleNamespace(type="input_text", text=str(index))],
        )
        for index in range(8)
    ]
    response = _ResolvedResponse(
        input=items,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )

    prompt_items = await connection._truncate_prompt_items(response)
    await connection._build_full_prompt(
        tools=response.tools,
        instructions=response.instructions,
        items=prompt_items,
    )

    assert renderer.raw_prompt_lengths == [16, 8, 4, 2, 2]
    assert prompt_items == [items[-1]]


@pytest.mark.asyncio
async def test_realtime_auto_truncation_end_to_end() -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    audio = b"\x01\x00\x02\x00\x03\x00\x04\x00"
    items: list[Any] = [_message_item(f"item_{index}") for index in range(7)]
    items.append(_audio_item("item_audio", audio))
    for item in items:
        connection.session.insert_item(item)

    submitted = await _create_response(connection)

    assert len(submitted) == 1
    assert submitted[0]["message_count"] == 1
    assert renderer.message_counts == [8, 4, 2, 1, 1]
    assert renderer.skip_mm_cache == [True, True, True, True, False]
    assert connection.session.model_context_first_item_id == "item_audio"
    assert not connection.session.model_context_cursor_at_end
    assert len(connection.session.items) == 8

    events = _websocket_events(websocket)
    assert not [event for event in events if event["type"] == "conversation.item.deleted"]
    assert [event for event in events if event["type"] == "response.created"]

    await connection._handle_item_retrieve(
        types.ConversationItemRetrieveEvent(
            type="conversation.item.retrieve",
            event_id="evt_retrieve",
            item_id="item_0",
        )
    )
    retrieved = _websocket_events(websocket)[-1]
    assert retrieved["type"] == "conversation.item.retrieved"
    assert retrieved["item"]["id"] == "item_0"

    final_conversation = renderer.conversations[-1]
    assert len(final_conversation) == 1
    audio_content = final_conversation[0]["content"][0]["input_audio"]
    with wave.open(io.BytesIO(base64.b64decode(audio_content["data"]))) as wav:
        assert wav.readframes(wav.getnframes()) == audio


@pytest.mark.parametrize(
    ("truncation", "max_output_tokens", "expected_texts"),
    [
        ("auto", "inf", ["item_1", "item_2", "item_3"]),
        ("disabled", "inf", None),
        (
            types.RealtimeTruncationRetentionRatio(
                type="retention_ratio",
                retention_ratio=0.5,
                token_limits={"post_instructions": 70},
            ),
            "inf",
            ["item_3"],
        ),
        (
            types.RealtimeTruncationRetentionRatio(
                type="retention_ratio",
                retention_ratio=0.3,
            ),
            "inf",
            ["item_3"],
        ),
        ("auto", 25, ["item_3"]),
    ],
)
@pytest.mark.asyncio
async def test_realtime_truncation_configurations(
    truncation: Any,
    max_output_tokens: Any,
    expected_texts: list[str] | None,
) -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    connection.session.config.truncation = truncation
    connection.session.config.max_output_tokens = max_output_tokens
    renderer.token_counts = {0: 10, 1: 30, 2: 45, 3: 50, 4: 110}
    for index in range(4):
        connection.session.insert_item(_message_item(f"item_{index}"))

    submitted = await _create_response(connection)

    if expected_texts is None:
        assert submitted == []
        assert connection._response_task is None
        assert "exceeds the model's input token limit" in websocket.messages[-1]
        return

    assert len(submitted) == 1
    assert _prompt_texts(renderer.conversations[-1]) == expected_texts
    assert connection.session.model_context_first_item_id == f"item_{4 - len(expected_texts)}"


@pytest.mark.asyncio
async def test_realtime_truncation_render_errors() -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    renderer.token_counts = {0: 10}
    renderer.errors = {
        2: VLLMValidationError("Prompt is too long", parameter="input_tokens"),
        1: VLLMValidationError("Prompt is too long", parameter="input_tokens"),
    }
    connection.session.insert_item(_message_item("first"))
    connection.session.insert_item(_message_item("second"))

    submitted = await _create_response(connection)

    assert len(submitted) == 1
    assert submitted[0]["message_count"] == 0
    assert renderer.message_counts == [2, 1, 0, 0]
    assert renderer.skip_mm_cache == [True, True, True, False]
    assert connection.session.model_context_cursor_at_end

    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    renderer.errors = {
        2: VLLMValidationError("Tool rendering failed", parameter="tools"),
    }
    connection.session.insert_item(_message_item("first"))
    connection.session.insert_item(_message_item("second"))

    submitted = await _create_response(connection)

    assert submitted == []
    assert connection._response_task is None
    assert renderer.message_counts == [2]
    assert "Tool rendering failed" in websocket.messages[-1]


@pytest.mark.asyncio
async def test_realtime_truncation_survives_history_mutations() -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    renderer.token_counts = {0: 10, 1: 30, 2: 45, 3: 50, 4: 110}

    async def add_item(item: Any, previous_item_id: str | None = None) -> None:
        await connection._handle_item_create(
            types.ConversationItemCreateEvent(
                type="conversation.item.create",
                event_id=f"evt_create_{item.id}",
                item=item,
                previous_item_id=previous_item_id,
            )
        )

    await add_item(_message_item("item_0"))
    await add_item(_message_item("item_1"))
    await add_item(_assistant_item("assistant", "assistant text"))
    await add_item(_message_item("item_3"))

    submitted = await _create_response(connection)
    assert len(submitted) == 1
    assert _prompt_texts(renderer.conversations[-1]) == [
        "item_1",
        "assistant text",
        "item_3",
    ]
    assert connection.session.model_context_first_item_id == "item_1"

    renderer.message_counts.clear()
    renderer.skip_mm_cache.clear()
    await add_item(_message_item("before"), previous_item_id="item_0")
    await add_item(_message_item("after"), previous_item_id="item_3")
    assert connection.session.model_context_first_item_id == "item_1"

    await connection._handle_item_truncate(
        types.ConversationItemTruncateEvent(
            type="conversation.item.truncate",
            event_id="evt_truncate",
            item_id="assistant",
            content_index=0,
            audio_end_ms=0,
        )
    )
    truncated_part = connection.session.find_item("assistant").content[0]
    assert truncated_part.type == "output_audio"
    assert truncated_part.transcript == ""

    await connection._handle_item_delete(
        types.ConversationItemDeleteEvent(
            type="conversation.item.delete",
            event_id="evt_delete",
            item_id="item_1",
        )
    )
    assert connection.session.model_context_first_item_id == "assistant"

    active_item = _assistant_item("active", "active text")
    connection.session.insert_item(active_item)
    active = ActiveResponse(response_id="resp_active", request_id="req_active")
    active.item_id = active_item.id
    connection.session.active_response = active
    cancellation_cleanup: list[str] = []

    async def active_response_task() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            connection.session.remove_item(active_item.id)
            connection.session.active_response = None
            cancellation_cleanup.append(active_item.id)
            raise

    connection._response_task = asyncio.create_task(active_response_task())
    await asyncio.sleep(0)
    aborted_requests: list[str] = []

    async def abort(request_id: str) -> None:
        aborted_requests.append(request_id)

    connection.engine.abort = abort
    renderer.message_counts.clear()
    renderer.skip_mm_cache.clear()

    submitted = await _create_response(connection)

    assert aborted_requests == ["req_active"]
    assert cancellation_cleanup == ["active"]
    assert renderer.message_counts == [3, 2, 2]
    assert renderer.skip_mm_cache == [True, True, False]
    assert len(submitted) == 1
    assert _prompt_texts(renderer.conversations[-1]) == ["item_3", "after"]
    assert [item.id for item in connection.session.items] == [
        "item_0",
        "before",
        "assistant",
        "item_3",
        "after",
    ]
    assert connection.session.model_context_first_item_id == "assistant"
    assert connection.session.active_response is None


@pytest.mark.asyncio
async def test_audio_prompt_uses_standard_chat_audio_content() -> None:
    audio = b"\x00\x00\x00\x40"
    connection, renderer = _make_connection(websocket=_FakeWebSocket())
    connection.session.input_audio_buffer.extend(audio)
    item = await connection._commit_audio_buffer()

    assert item is not None
    assert base64.b64decode(item.content[0].audio) == audio

    await connection._build_full_prompt(items=[item])

    audio_content = renderer.conversations[0][0]["content"][0]["input_audio"]
    assert audio_content["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(audio_content["data"]))) as wav:
        assert wav.getframerate() == SAMPLE_RATE_HZ
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(2) == audio


@pytest.mark.asyncio
async def test_generated_audio_is_resampled_to_realtime_rate() -> None:
    source_rate = 32_000
    waveform = np.sin(2 * np.pi * 440 * np.arange(source_rate) / source_rate).astype(np.float32)
    outputs: list[Any] = []
    for chunk in np.split(waveform, 2):
        multimodal_output = {"audio": chunk, "sample_rate": source_rate}
        outputs.append(
            SimpleNamespace(
                final_output_type="audio",
                multimodal_output=multimodal_output,
                outputs=[SimpleNamespace(multimodal_output=multimodal_output)],
            )
        )

    async def generate(**_kwargs):
        for output in outputs:
            yield output

    model_config = SimpleNamespace(max_model_len=100, multimodal_config=None)
    engine = SimpleNamespace(
        model_config=model_config,
        default_sampling_params_list=[],
        generate=generate,
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["audio"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})

    events = [json.loads(message) for message in websocket.messages]
    audio_deltas = [event for event in events if event["type"] == "response.output_audio.delta"]
    pcm = b"".join(base64.b64decode(event["delta"]) for event in audio_deltas)
    assert active.item_id is not None
    assert len(pcm) == SAMPLE_RATE_HZ * 2
    assert connection.session.item_duration_ms[active.item_id] == pytest.approx(1000)


@pytest.mark.asyncio
async def test_generated_audio_honors_session_speed() -> None:
    samples = SAMPLE_RATE_HZ // 5
    waveform = np.sin(2 * np.pi * 440 * np.arange(samples) / SAMPLE_RATE_HZ).astype(np.float32)
    multimodal_output = {"audio": waveform, "sample_rate": SAMPLE_RATE_HZ}
    output = SimpleNamespace(
        final_output_type="audio",
        multimodal_output=multimodal_output,
        outputs=[SimpleNamespace(multimodal_output=multimodal_output)],
    )

    async def generate(**_kwargs):
        yield output

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    await connection._handle_session_update(_session_update("alloy", speed=0.5))
    assert connection.session.output_speed == 0.5

    response = connection._resolve_response(None)
    assert response.output_speed == 0.5
    # A later session update must not change the response that was already resolved.
    await connection._handle_session_update(_session_update("alloy", speed=1.0))
    assert connection.session.output_speed == 1.0
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})

    events = [json.loads(message) for message in websocket.messages]
    audio_deltas = [event for event in events if event["type"] == "response.output_audio.delta"]
    pcm = b"".join(base64.b64decode(event["delta"]) for event in audio_deltas)
    assert active.item_id is not None
    assert len(pcm) == int(samples / 0.5) * 2
    assert connection.session.item_duration_ms[active.item_id] == pytest.approx(400)


@pytest.mark.asyncio
async def test_generated_audio_stretches_each_delta() -> None:
    samples = SAMPLE_RATE_HZ // 5
    waveform = np.sin(2 * np.pi * 440 * np.arange(samples) / SAMPLE_RATE_HZ).astype(np.float32)
    outputs = []
    for chunk in np.split(waveform, 2):
        multimodal_output = {"audio": chunk, "sample_rate": SAMPLE_RATE_HZ}
        outputs.append(
            SimpleNamespace(
                final_output_type="audio",
                multimodal_output=multimodal_output,
                outputs=[SimpleNamespace(multimodal_output=multimodal_output)],
            )
        )

    async def generate(**_kwargs):
        for output in outputs:
            yield output

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    await connection._handle_session_update(_session_update("alloy", speed=0.5))

    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["audio"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
        output_speed=0.5,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})

    events = [json.loads(message) for message in websocket.messages]
    audio_deltas = [event for event in events if event["type"] == "response.output_audio.delta"]
    assert len(audio_deltas) == 2
    pcm = b"".join(base64.b64decode(event["delta"]) for event in audio_deltas)
    assert active.item_id is not None
    assert len(pcm) == int(samples / 0.5) * 2
    assert connection.session.item_duration_ms[active.item_id] == pytest.approx(400)


def test_stretch_audio_delta_is_noop_at_default_speed() -> None:
    chunk = np.zeros(128, dtype=np.float32)

    assert OpenAIFullDuplexConnection._stretch_audio_delta(chunk, 1.0) is chunk


@pytest.mark.asyncio
async def test_generated_audio_applies_speed_before_resampling() -> None:
    source_rate = 32_000
    samples = source_rate // 10
    waveform = np.sin(2 * np.pi * 440 * np.arange(samples) / source_rate).astype(np.float32)
    multimodal_output = {"audio": waveform, "sample_rate": source_rate}

    async def generate(**_kwargs):
        yield SimpleNamespace(
            final_output_type="audio",
            multimodal_output=multimodal_output,
            outputs=[SimpleNamespace(multimodal_output=multimodal_output)],
        )

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    await connection._handle_session_update(_session_update("alloy", speed=0.5))

    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["audio"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
        output_speed=0.5,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})

    events = [json.loads(message) for message in websocket.messages]
    pcm = b"".join(
        base64.b64decode(event["delta"]) for event in events if event["type"] == "response.output_audio.delta"
    )
    assert active.item_id is not None
    assert len(pcm) == int(samples / 0.5 / source_rate * SAMPLE_RATE_HZ) * 2
    assert connection.session.item_duration_ms[active.item_id] == pytest.approx(200)


@pytest.mark.asyncio
async def test_minicpmo45_realtime_keeps_thinker_final_only() -> None:
    model_arch = "MiniCPMO45OmniForConditionalGeneration"
    stages = [
        SimpleNamespace(engine_args=SimpleNamespace(model_arch=model_arch, model_stage="llm")),
        SimpleNamespace(engine_args=SimpleNamespace(model_arch=model_arch, model_stage="tts")),
    ]
    submitted_params: list[list[SamplingParams]] = []

    async def generate(**kwargs):
        submitted_params.append(kwargs["sampling_params_list"])
        yield SimpleNamespace(final_output_type="text", outputs=[])

    model_config = SimpleNamespace(max_model_len=100, multimodal_config=None)
    chat_handler = build_serving_chat()
    engine = chat_handler.engine_client
    engine.model_config = model_config
    engine.stage_configs = stages
    engine.default_sampling_params_list = [SamplingParams(), SamplingParams()]
    engine.generate = generate
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(
        websocket=websocket,
        engine=engine,
        chat_handler=chat_handler,
    )
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["audio"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})

    assert len(submitted_params) == 1
    assert [params.output_kind for params in submitted_params[0]] == [
        RequestOutputKind.FINAL_ONLY,
        RequestOutputKind.DELTA,
    ]


def _session_update(voice: str | dict[str, str], *, speed: float | None = None) -> types.SessionUpdateEvent:
    output: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": 24000},
        "voice": voice,
    }
    if speed is not None:
        output["speed"] = speed
    return types.SessionUpdateEvent(
        event_id="evt_test",
        type="session.update",
        session=types.RealtimeSessionCreateRequest.model_validate(
            {
                "type": "realtime",
                "audio": {"output": output},
            }
        ),
    )


_SPEAKER_HF_CONFIG = SimpleNamespace(
    talker_config={"speaker_id": {"vivian": 0, "ethan": 1}},
)


@pytest.mark.asyncio
async def test_session_update_normalizes_and_forwards_voice() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)

    await connection._handle_session_update(_session_update("Vivian"))

    updated_session = next(
        event["session"] for event in _websocket_events(websocket) if event["type"] == "session.updated"
    )
    assert updated_session["audio"]["output"]["voice"] == "vivian"

    engine_input = await connection._build_full_prompt()
    assert engine_input["additional_information"]["speaker"] == ["vivian"]


@pytest.mark.asyncio
async def test_session_update_rejects_unsupported_voice() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)

    await connection._handle_session_update(_session_update("uncle_fu"))

    error = next(event for event in _websocket_events(websocket) if event["type"] == "error")
    assert error["error"]["type"] == "invalid_request_error"
    assert error["error"]["code"] == "invalid_value"
    assert error["error"]["param"] == "session.audio.output.voice"
    assert error["error"]["event_id"] == "evt_test"
    assert "Invalid speaker 'uncle_fu'" in error["error"]["message"]
    assert connection.session.output_voice is None


@pytest.mark.asyncio
async def test_session_update_rejects_custom_voice_reference() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)

    await connection._handle_session_update(_session_update({"id": "voice_1234"}))

    error = next(event for event in _websocket_events(websocket) if event["type"] == "error")
    assert error["error"]["type"] == "invalid_request_error"
    assert error["error"].get("code") is None
    assert error["error"]["param"] == "voice_id"
    assert error["error"].get("event_id") is None
    assert "No voice found with id 'voice_1234'" in error["error"]["message"]
    assert connection.session.output_voice is None


@pytest.mark.asyncio
async def test_session_update_accepts_voice_without_speaker_list() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=SimpleNamespace())

    await connection._handle_session_update(_session_update("Alloy"))

    assert not [event for event in _websocket_events(websocket) if event["type"] == "error"]
    updated_session = next(
        event["session"] for event in _websocket_events(websocket) if event["type"] == "session.updated"
    )
    assert updated_session["audio"]["output"]["voice"] == "alloy"
    engine_input = await connection._build_full_prompt()
    assert engine_input["additional_information"]["speaker"] == ["alloy"]


@pytest.mark.asyncio
async def test_session_update_keeps_voice_when_update_omits_it() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)
    await connection._handle_session_update(_session_update("Vivian"))

    await connection._handle_session_update(
        types.SessionUpdateEvent(
            event_id="evt_test2",
            type="session.update",
            session=types.RealtimeSessionCreateRequest.model_validate({"type": "realtime", "instructions": "be brief"}),
        )
    )

    updated_session = [
        event["session"] for event in _websocket_events(websocket) if event["type"] == "session.updated"
    ][-1]
    assert updated_session["audio"]["output"]["voice"] == "vivian"
    assert updated_session["instructions"] == "be brief"
    engine_input = await connection._build_full_prompt()
    assert engine_input["additional_information"]["speaker"] == ["vivian"]


def test_resolve_response_honors_response_level_voice() -> None:
    connection, _ = _make_connection(hf_config=_SPEAKER_HF_CONFIG)
    connection.session.config.audio.output.voice = "vivian"
    response_cfg = types.RealtimeResponseCreateParams.model_validate({"audio": {"output": {"voice": "Ethan"}}})

    assert connection._resolve_response(response_cfg).voice == "ethan"


@pytest.mark.parametrize("response_voice", [None, ""])
def test_resolve_response_leaves_voice_override_unset(response_voice: str | None) -> None:
    connection, _ = _make_connection(hf_config=_SPEAKER_HF_CONFIG)
    connection.session.config.audio.output.voice = "vivian"
    response_cfg = (
        None
        if response_voice is None
        else types.RealtimeResponseCreateParams.model_validate({"audio": {"output": {"voice": response_voice}}})
    )

    assert connection._resolve_response(response_cfg).voice is None


@pytest.mark.asyncio
async def test_response_create_rejects_unsupported_voice() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)

    await connection._handle_response_create(
        types.ResponseCreateEvent(
            event_id="evt_resp",
            type="response.create",
            response=types.RealtimeResponseCreateParams.model_validate({"audio": {"output": {"voice": "uncle_fu"}}}),
        )
    )

    error = next(event for event in _websocket_events(websocket) if event["type"] == "error")
    assert error["error"]["type"] == "invalid_request_error"
    assert error["error"]["code"] == "invalid_value"
    assert error["error"]["param"] == "response.audio.output.voice"
    assert error["error"]["event_id"] == "evt_resp"


@pytest.mark.asyncio
async def test_response_create_rejects_custom_voice_reference() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)

    await connection._handle_response_create(
        types.ResponseCreateEvent(
            event_id="evt_resp",
            type="response.create",
            response=types.RealtimeResponseCreateParams.model_validate(
                {"audio": {"output": {"voice": {"id": "voice_1234"}}}}
            ),
        )
    )

    events = _websocket_events(websocket)
    assert [event["type"] for event in events] == ["error"]
    error = events[0]["error"]
    assert error["type"] == "invalid_request_error"
    assert error.get("code") is None
    assert error["param"] == "voice_id"
    assert error.get("event_id") is None
    assert error["message"] == "No voice found with id 'voice_1234'."
    assert connection.session.active_response is None


@pytest.mark.asyncio
async def test_build_full_prompt_applies_response_voice_override() -> None:
    connection, _ = _make_connection(hf_config=_SPEAKER_HF_CONFIG)
    connection.session.config.audio.output.voice = "vivian"

    engine_input = await connection._build_full_prompt(voice="ethan")

    assert engine_input["additional_information"]["speaker"] == ["ethan"]


@pytest.mark.asyncio
async def test_response_create_uses_response_voice_for_the_prompt() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)
    await connection._handle_session_update(_session_update("vivian"))
    captured: list[dict[str, Any]] = []

    async def truncate(response: Any) -> list[Any]:
        return []

    async def build_prompt(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {"prompt_token_ids": []}

    connection._truncate_prompt_items = truncate
    connection._build_full_prompt = build_prompt

    await connection._handle_response_create(
        types.ResponseCreateEvent(
            event_id="evt_resp",
            type="response.create",
            response=types.RealtimeResponseCreateParams.model_validate({"audio": {"output": {"voice": "Ethan"}}}),
        )
    )
    if connection._response_task is not None:
        connection._response_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await connection._response_task

    assert captured[0]["voice"] == "ethan"
    assert connection.session.output_voice == "vivian"


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["", "   "])
async def test_session_update_blank_voice_is_unset(voice: str) -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, hf_config=_SPEAKER_HF_CONFIG)

    await connection._handle_session_update(_session_update(voice))

    assert not [event for event in _websocket_events(websocket) if event["type"] == "error"]
    assert connection.session.output_voice is None
    engine_input = await connection._build_full_prompt()
    assert "speaker" not in engine_input.get("additional_information", {})


def test_output_speed_defaults_to_one() -> None:
    connection, _ = _make_connection()

    assert connection.session.output_speed == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("speed", [0.25, 0.5, 1.5])
async def test_session_update_accepts_speed_in_range(speed: float) -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)

    await connection._handle_session_update(_session_update("alloy", speed=speed))

    assert not [event for event in _websocket_events(websocket) if event["type"] == "error"]
    updated_session = next(
        event["session"] for event in _websocket_events(websocket) if event["type"] == "session.updated"
    )
    assert updated_session["audio"]["output"]["speed"] == speed
    assert connection.session.output_speed == speed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("speed", "code"),
    [
        (0.2, "decimal_below_min_value"),
        (0.0, "decimal_below_min_value"),
        (-1.0, "decimal_below_min_value"),
        (2.0, "decimal_above_max_value"),
    ],
)
async def test_session_update_rejects_speed_out_of_range(speed: float, code: str) -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)

    await connection._handle_session_update(_session_update("alloy", speed=speed))

    error = next(event for event in _websocket_events(websocket) if event["type"] == "error")
    assert error["error"]["type"] == "invalid_request_error"
    assert error["error"]["code"] == code
    assert error["error"]["param"] == "session.audio.output.speed"
    assert error["error"]["event_id"] == "evt_test"
    assert connection.session.output_speed == 1.0


@pytest.mark.asyncio
async def test_session_update_keeps_speed_when_update_omits_it() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    await connection._handle_session_update(_session_update("alloy", speed=0.5))

    await connection._handle_session_update(
        types.SessionUpdateEvent(
            event_id="evt_test2",
            type="session.update",
            session=types.RealtimeSessionCreateRequest.model_validate({"type": "realtime", "instructions": "be brief"}),
        )
    )

    updated_session = [
        event["session"] for event in _websocket_events(websocket) if event["type"] == "session.updated"
    ][-1]
    assert updated_session["audio"]["output"]["speed"] == 0.5
    assert connection.session.output_speed == 0.5


@pytest.mark.asyncio
async def test_session_update_rejected_speed_keeps_previous_value() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    await connection._handle_session_update(_session_update("alloy", speed=0.5))

    await connection._handle_session_update(_session_update("alloy", speed=2.0))

    assert connection.session.output_speed == 0.5
    assert len([event for event in _websocket_events(websocket) if event["type"] == "session.updated"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "test-model", "other-model"])
async def test_session_update_ignores_model(model: str | None) -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)

    await connection._handle_session_update(
        types.SessionUpdateEvent(
            event_id="evt_model",
            type="session.update",
            session=types.RealtimeSessionCreateRequest.model_validate({"type": "realtime", "model": model}),
        )
    )

    assert not [event for event in _websocket_events(websocket) if event["type"] == "error"]
    assert connection.session.config.model == "test-model"


@pytest.mark.parametrize(
    ("modalities", "expected"),
    [(["text"], "high"), (["audio"], None), (["text", "audio"], None)],
)
def test_resolve_response_gates_reasoning_on_output_modalities(modalities: list[str], expected: str | None) -> None:
    connection, _ = _make_connection()
    connection.session.config.output_modalities = modalities
    connection.session.config.reasoning = types.RealtimeReasoning(effort="high")

    response = connection._resolve_response(None)

    assert response.reasoning_effort == expected


def test_resolve_response_honors_response_level_reasoning() -> None:
    connection, _ = _make_connection()
    connection.session.config.output_modalities = ["text"]
    connection.session.config.reasoning = types.RealtimeReasoning(effort="high")
    response_cfg = types.RealtimeResponseCreateParams.model_validate({"reasoning": {"effort": "low"}})

    assert connection._resolve_response(response_cfg).reasoning_effort == "low"


def test_resolve_response_drops_response_level_reasoning_for_audio() -> None:
    connection, _ = _make_connection()
    response_cfg = types.RealtimeResponseCreateParams.model_validate({"reasoning": {"effort": "low"}})

    assert connection._resolve_response(response_cfg).reasoning_effort is None


def test_resolve_response_drops_session_reasoning_for_audio() -> None:
    connection, _ = _make_connection()
    connection.session.config.output_modalities = ["audio"]
    connection.session.config.reasoning = types.RealtimeReasoning(effort="high")

    assert connection._resolve_response(None).reasoning_effort is None


def test_resolve_response_applies_session_reasoning_to_text_only_override() -> None:
    connection, _ = _make_connection()
    connection.session.config.output_modalities = ["audio"]
    connection.session.config.reasoning = types.RealtimeReasoning(effort="high")
    response_cfg = types.RealtimeResponseCreateParams.model_validate({"output_modalities": ["text"]})

    assert connection._resolve_response(response_cfg).reasoning_effort == "high"


@pytest.mark.asyncio
async def test_build_full_prompt_forwards_reasoning_effort() -> None:
    connection, _ = _make_connection()
    captured: list[Any] = []
    original = connection.chat_handler._preprocess_chat

    async def capture(request, messages, **kwargs):
        captured.append(request)
        return await original(request, messages, **kwargs)

    connection.chat_handler._preprocess_chat = capture

    await connection._build_full_prompt(reasoning_effort="high")

    assert captured[0].reasoning_effort == "high"


class _StubResponseParser:
    """Combined-parser stand-in: text after END_MARKER is content."""

    END_MARKER = "__END__"
    END_TOKEN_ID = 999

    class _SubParser:
        engine_based_streaming = True

    reasoning_parser = _SubParser()
    tool_parser = None

    def __init__(self, *, preserve_special_tokens: bool = False) -> None:
        self._reasoning_ended = False
        self.preserve_special_tokens = preserve_special_tokens
        self.adjusted = False
        self.prompt_token_ids_seen: list[int] | None = None

    def adjust_request(self, request):
        self.adjusted = True
        if self.preserve_special_tokens:
            request.skip_special_tokens = False
        return request

    def set_prompt_token_ids(self, prompt_token_ids):
        self.prompt_token_ids_seen = list(prompt_token_ids)

    def parse_delta(self, delta_text, delta_token_ids, request, prompt_token_ids=None, *, finished):
        if prompt_token_ids and self.END_TOKEN_ID in prompt_token_ids:
            self._reasoning_ended = True
        if not self._reasoning_ended:
            if self.END_TOKEN_ID not in delta_token_ids:
                return None
            self._reasoning_ended = True
            delta_text = delta_text.split(self.END_MARKER, 1)[-1]
        return SimpleNamespace(content=delta_text or None, tool_calls=[])


def _stub_parser(parser: _StubResponseParser):
    def build(request):
        return parser

    return build


def _text_output(text: str, token_ids: list[int], finish_reason: str | None = None) -> Any:
    return SimpleNamespace(
        final_output_type="text",
        prompt_token_ids=[],
        outputs=[SimpleNamespace(text=text, token_ids=token_ids, finish_reason=finish_reason)],
    )


def _audio_output(chunk: np.ndarray, sample_rate: int) -> Any:
    multimodal_output = {"audio": chunk, "sample_rate": sample_rate}
    return SimpleNamespace(
        final_output_type="audio",
        multimodal_output=multimodal_output,
        outputs=[SimpleNamespace(multimodal_output=multimodal_output)],
    )


def _make_run_connection(
    websocket: _FakeWebSocket,
    *,
    sampling_params: list[Any] | None = None,
) -> OpenAIFullDuplexConnection:
    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=sampling_params or [],
        generate=None,
    )
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    return connection


async def _run_text_response(
    connection: OpenAIFullDuplexConnection,
    outputs: list[Any],
    prompt_token_ids: list[int],
    submitted_params: list[list[SamplingParams]] | None = None,
    tool_choice: str | None = "none",
    modalities: list[str] | None = None,
    reasoning_effort: str | None = None,
):
    async def generate(**kwargs):
        if submitted_params is not None:
            submitted_params.append(kwargs["sampling_params_list"])
        for output in outputs:
            yield output

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=modalities or ["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice=tool_choice,
        metadata=None,
        reasoning_effort=reasoning_effort,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": prompt_token_ids})
    return active


@pytest.mark.asyncio
async def test_run_response_strips_reasoning_from_text_output(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    end = _StubResponseParser.END_MARKER
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    await _run_text_response(
        connection,
        [
            _text_output("weighing the options", [10, 11]),
            _text_output("more " + end + "Hello", [12, _StubResponseParser.END_TOKEN_ID, 13]),
            _text_output(" world", [14]),
        ],
        prompt_token_ids=[7],
    )

    events = _websocket_events(websocket)
    deltas = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    assert deltas == ["Hello", " world"]
    done = next(event for event in events if event["type"] == "response.output_text.done")
    assert done["text"] == "Hello world"


@pytest.mark.asyncio
async def test_run_response_accepts_tool_choice_without_tools(monkeypatch) -> None:
    """Clearing a session's tools must not leave a tool_choice that rejects the request."""
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    await _run_text_response(
        connection,
        [_text_output("Hello", [7])],
        prompt_token_ids=[_StubResponseParser.END_TOKEN_ID],
        tool_choice="auto",
    )

    events = _websocket_events(websocket)
    deltas = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    assert deltas == ["Hello"]


@pytest.mark.asyncio
async def test_run_response_emits_content_when_prompt_already_ended_reasoning(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    await _run_text_response(
        connection,
        [_text_output("Hello", [7])],
        prompt_token_ids=[_StubResponseParser.END_TOKEN_ID],
    )

    events = _websocket_events(websocket)
    deltas = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    assert deltas == ["Hello"]


@pytest.mark.asyncio
async def test_run_response_accepts_unset_tool_choice(monkeypatch) -> None:
    """A session that never sets tool_choice must not fail request construction."""
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    await _run_text_response(
        connection,
        [_text_output("Hello", [7])],
        prompt_token_ids=[_StubResponseParser.END_TOKEN_ID],
        tool_choice=None,
    )

    events = _websocket_events(websocket)
    deltas = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    assert deltas == ["Hello"]


@pytest.mark.asyncio
async def test_run_response_strips_reasoning_from_audio_transcripts(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    end = _StubResponseParser.END_MARKER
    parser_requests: list[ChatCompletionRequest] = []

    def build(request: ChatCompletionRequest):
        parser_requests.append(request)
        return _StubResponseParser()

    monkeypatch.setattr(connection, "_build_response_parser", build)

    await _run_text_response(
        connection,
        [
            _text_output("weighing the options", [10, 11]),
            _text_output("more " + end + "Hello", [12, _StubResponseParser.END_TOKEN_ID, 13]),
        ],
        prompt_token_ids=[7],
        modalities=["audio"],
        reasoning_effort=None,
    )

    assert parser_requests[0].reasoning_effort is None
    events = _websocket_events(websocket)
    transcripts = [event["delta"] for event in events if event["type"] == "response.output_audio_transcript.delta"]
    assert transcripts == ["Hello"]


@pytest.mark.asyncio
async def test_run_response_applies_parser_request_adjustments(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket, sampling_params=[SamplingParams()])
    parser = _StubResponseParser(preserve_special_tokens=True)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(parser))
    submitted: list[list[SamplingParams]] = []

    await _run_text_response(
        connection,
        [_text_output("Hi", [7])],
        prompt_token_ids=[7, 8],
        submitted_params=submitted,
    )

    assert parser.adjusted
    assert parser.prompt_token_ids_seen == [7, 8]
    assert [params.skip_special_tokens for params in submitted[0]] == [False]


def _recorded_turns():
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket, max_model_len=4096)
    connection.engine.default_sampling_params_list = []
    for name in ("A", "B"):
        item = _audio_item(name, name.encode() * 480)
        item.content.extend(_message_item(name).content)
        connection.session.insert_item(item)
    return connection, renderer, websocket


async def _start_response(connection, target: str | None = None, *, modality: str = "text"):
    response: dict[str, Any] = {"output_modalities": [modality]}
    if target is not None:
        response["metadata"] = {"input_item_id": target}
    event = types.ResponseCreateEvent.model_validate({"type": "response.create", "response": response})
    previous_task = connection._response_task
    await connection._handle_response_create(event)
    assert connection._response_task is not None and connection._response_task is not previous_task
    return connection._response_task


async def _respond(connection, text: str, target: str | None = None) -> None:
    async def generate(**kwargs):
        yield _text_output(text, [1], finish_reason="stop")

    connection.engine.generate = generate
    task = await _start_response(connection, target)
    await asyncio.wait_for(task, timeout=5)


async def _dispatch_wire(connection, event_type, **fields):
    raw = json.dumps({"type": event_type, **fields})
    await connection._dispatch_event(_parse_client_event(connection._absorb_transcription_session(raw)))


@pytest.mark.asyncio
async def test_generic_captions_render_only_each_recording_and_keep_conversation_history():
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket, max_model_len=4096)
    connection.engine.default_sampling_params_list = [SamplingParams()]
    requests = []

    async def generate(**request):
        requests.append(request)
        yield _text_output("spoken ", [1])
        yield _text_output("words", [2], finish_reason="stop")

    connection.session.insert_item(_message_item("prior"))
    await _dispatch_wire(
        connection,
        "session.update",
        session={"type": "realtime", "input_audio_transcription": {"language": "en", "prompt": "names"}},
    )
    try:
        for index, pcm in enumerate((b"AA" * 240, b"BB" * 240), start=1):
            connection.engine.generate = generate
            await _dispatch_wire(connection, "input_audio_buffer.append", audio=base64.b64encode(pcm).decode())
            await _dispatch_wire(connection, "input_audio_buffer.commit")
            await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
            assert len(requests) == index
            request = requests[-1]
            assert request["output_modalities"] == ["text"]
            assert request["sampling_params_list"][0].output_kind == RequestOutputKind.DELTA
            assert request["prompt"] == renderer.engine_inputs[-1]
            assert renderer.skip_mm_cache[-1] is True
            instructions, recording = renderer.conversations[-1]
            assert instructions["role"] == "system"
            assert "Transcribe" in instructions["content"]
            assert "language is en" in instructions["content"]
            assert "Context: names" in instructions["content"]
            _assert_recording(recording, pcm)

            events = _websocket_events(websocket)
            item_id = [e["item_id"] for e in events if e["type"] == "input_audio_buffer.committed"][-1]
            captions = [e for e in events if e.get("item_id") == item_id and "input_audio_transcription" in e["type"]]
            assert [e["type"].split(".")[-1] for e in captions] == ["delta", "delta", "completed"]
            assert all(e["content_index"] == 0 for e in captions)
            assert "".join(e["delta"] for e in captions[:-1]) == captions[-1]["transcript"] == "spoken words"
            await _respond(connection, f"answer {index}")
            assert renderer.skip_mm_cache[-1] is False
            _assert_recording(renderer.conversations[-1][-1], pcm)
        assert [m["role"] for m in renderer.conversations[-1]] == ["user", "user", "assistant", "user"]
        assert renderer.conversations[-1][-2]["content"] == "answer 1"
        assert connection.session.items[-1].content[0].text == "answer 2"
        assert requests[0]["request_id"] != requests[1]["request_id"]
        await _dispatch_wire(
            connection, "session.update", session={"type": "realtime", "input_audio_transcription": None}
        )
        connection.engine.generate = generate
        await _dispatch_wire(connection, "input_audio_buffer.append", audio=base64.b64encode(b"CC" * 240).decode())
        await _dispatch_wire(connection, "input_audio_buffer.commit")
        await asyncio.wait_for(connection._transcription_queue.join(), timeout=5)
        assert len(requests) == 2
        await _respond(connection, "answer without captions")
        _assert_recording(renderer.conversations[-1][-1], b"CC" * 240)
        events = _websocket_events(websocket)
        assert len([e for e in events if e["type"] == "input_audio_buffer.committed"]) == 3
        assert len([e for e in events if e["type"].endswith("input_audio_transcription.completed")]) == 2
        assert [e["response"]["status"] for e in events if e["type"] == "response.done"] == ["completed"] * 3
        assert not any(e["type"] == "error" for e in events)
    finally:
        await connection._cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["caption_first", "answer_first", "native_failure", "cancel_answer"])
async def test_native_caption_and_answer_use_independent_requests_for_original_audio(mocker, outcome):
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket, max_model_len=4096)
    engine = connection.engine
    engine.abort = mocker.AsyncMock()
    engine.default_sampling_params_list = [SamplingParams()]
    engine.renderer = SimpleNamespace(render_cmpl_async=mocker.AsyncMock(return_value=[{"prompt_token_ids": [1]}]))
    model = mocker.Mock(supported_languages={"en": "English"})
    model.get_speech_to_text_config.return_value = SimpleNamespace(sample_rate=24000, max_audio_clip_s=30)
    model.get_generation_prompt.return_value = {"prompt": "recognize"}
    model.post_process_output.side_effect = lambda text, model_config: text
    mocker.patch("vllm_omni.entrypoints.transcription.parse_model_prompt", side_effect=lambda config, prompt: prompt)
    connection._transcriber = SameModelTranscriber(
        engine, TranscriptionStage(0, engine.model_config, model), {"test-model"}
    )
    recognizing = asyncio.Event()
    answering = asyncio.Event()
    release_caption = asyncio.Event()
    release_answer = asyncio.Event()
    requests = []

    async def generate(**request):
        requests.append(request)
        if "entry_stage_id" in request:
            recognizing.set()
            await release_caption.wait()
            if outcome == "native_failure":
                raise RuntimeError("recognition failed")
            output = _text_output("caption", [1], finish_reason="stop")
            output.stage_id = 0
            output.error = None
            yield output
        else:
            answering.set()
            await release_answer.wait()
            yield _text_output("answer", [2], finish_reason="stop")

    engine.generate = generate
    options = {"language": "en", "prompt": "names"}
    pcm = b"\x00\x20" * 240
    try:
        await _dispatch_wire(
            connection, "session.update", session={"type": "realtime", "audio": {"input": {"transcription": options}}}
        )
        (updated,) = _websocket_events(websocket)
        assert updated["type"] == "session.updated"
        assert updated["session"]["audio"]["input"]["transcription"] == {"model": "test-model", **options}
        await _dispatch_wire(connection, "input_audio_buffer.append", audio=base64.b64encode(pcm).decode())
        await _dispatch_wire(connection, "input_audio_buffer.commit")
        await asyncio.wait_for(recognizing.wait(), timeout=5)
        (item,) = connection.session.items
        job = connection._transcription_tasks[item.id]
        assert connection.session.active_response is None
        answer = await _start_response(connection, item.id)
        await asyncio.wait_for(answering.wait(), timeout=5)
        _assert_recording(renderer.conversations[-1][-1], pcm)
        if outcome == "caption_first":
            release_caption.set()
            await asyncio.wait_for(job, timeout=5)
            assert not answer.done()
        if outcome == "cancel_answer":
            await asyncio.wait_for(_dispatch_wire(connection, "response.cancel"), timeout=5)
        else:
            release_answer.set()
        await asyncio.wait_for(answer, timeout=5)
        if outcome != "caption_first":
            assert not job.done()
            release_caption.set()
            await asyncio.wait_for(job, timeout=5)
        assert connection._transcription_task is None
        recognition, response = requests
        assert recognition["request_id"] != response["request_id"]
        assert recognition["output_modalities"] == ["text"]
        params = model.get_generation_prompt.call_args.args[0]
        assert (params.language, params.request_prompt) == ("en", "names")
        np.testing.assert_array_equal(params.audio, np.full(240, 0.25))
        events = _websocket_events(websocket)
        (caption,) = [e for e in events if "input_audio_transcription" in e["type"]]
        assert (caption["item_id"], caption["content_index"]) == (item.id, 0)
        (done,) = [e for e in events if e["type"] == "response.done"]
        assert (events.index(caption) < events.index(done)) == (outcome == "caption_first")
        recording, reply = connection.session.items
        assert base64.b64decode(recording.content[0].audio) == pcm
        if outcome == "cancel_answer":
            engine.abort.assert_awaited_once_with(response["request_id"])
            assert done["response"]["status"] == "cancelled"
            assert reply.status == "incomplete"
        else:
            engine.abort.assert_not_awaited()
            assert done["response"]["status"] == "completed"
            assert reply.content[0].text == "answer"
        if outcome == "native_failure":
            assert caption["type"] == "conversation.item.input_audio_transcription.failed"
            assert caption["error"]["code"] == "transcription_error"
            assert not recording.content[0].transcript
        else:
            assert caption["type"] == "conversation.item.input_audio_transcription.completed"
            assert recording.content[0].transcript == caption["transcript"] == "caption"
    finally:
        release_caption.set()
        release_answer.set()
        await connection._cleanup()


@pytest.mark.asyncio
async def test_targeted_answer_precedes_next_recording_in_ordinary_prompt() -> None:
    connection, renderer, websocket = _recorded_turns()
    session = connection.session
    a, b = session.items

    await _respond(connection, "answer_A", "A")

    assert _prompt_texts(renderer.conversations[-1]) == ["A"]
    events = _websocket_events(websocket)
    [done] = [e["response"] for e in events if e["type"] == "response.done"]
    assert done["status"] == "completed"
    answer = session.find_item(done["output"][0]["id"])
    assert answer is not None
    assert session.items == [a, answer, b]
    assert session.model_context_items() == [a, answer, b]
    for kind in ("conversation.item.added", "conversation.item.done"):
        [event] = [e for e in events if e["type"] == kind]
        assert event["item"]["id"] == answer.id
        assert event["previous_item_id"] == "A"

    await _respond(connection, "answer_B")

    assert _prompt_texts(renderer.conversations[-1]) == ["A", "answer_A", "B"]
    assert session.items[:-1] == [a, answer, b]
    assert session.items[-1].content[0].text == "answer_B"


@pytest.mark.asyncio
async def test_repeated_target_extends_turn_before_text_user_and_later_system() -> None:
    connection, renderer, _ = _recorded_turns()
    session = connection.session
    source = session.source_tokens["A"]
    updated = session.items[0].model_copy(deep=True)
    updated.content[0].transcript = "transcript"
    session.replace_item(updated)
    session.insert_item(_message_item("text"), previous_item_id="A")
    system = types.ConversationItemCreateEvent.model_validate(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "system",
                "id": "system",
                "content": [{"type": "input_text", "text": "later"}],
            },
        }
    )
    await connection._handle_item_create(system)

    await _respond(connection, "first", "A")
    await _respond(connection, "second", "A")

    assert _prompt_texts(renderer.conversations[-1]) == ["A", "first", "later"]
    a, first, second, text, b, last = session.items
    assert [a.id, text.id, b.id, last.id] == ["A", "text", "B", "system"]
    assert [first.content[0].text, second.content[0].text] == ["first", "second"]
    assert session.response_sources[second.id] is source


class _ToolCallResponseParser(_StubResponseParser):
    """Combined-parser stand-in that reports complete tool calls."""

    def __init__(self, count: int = 1):
        super().__init__()
        self.count = count

    def parse_delta(self, delta_text, delta_token_ids, request, prompt_token_ids=None, *, finished):
        return SimpleNamespace(
            content=delta_text or None,
            tool_calls=[
                SimpleNamespace(
                    index=index,
                    id=f"call_{index + 1}",
                    function=SimpleNamespace(name="get_time", arguments='{"tz":"UTC"}'),
                )
                for index in range(self.count)
            ],
        )


async def _submit_result(connection, call_id: str, previous: str | None = None) -> None:
    event = types.ConversationItemCreateEvent(
        type="conversation.item.create",
        previous_item_id=previous,
        item=types.RealtimeConversationItemFunctionCallOutput(
            type="function_call_output",
            call_id=call_id,
            output=f"result_{call_id}",
        ),
    )
    await connection._handle_item_create(event)


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["", "checking"])
async def test_targeted_calls_follow_message_or_replace_empty_placeholder(monkeypatch, message) -> None:
    connection, _, websocket = _recorded_turns()
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser(2)))
    await _respond(connection, message, "A")

    session = connection.session
    stored = session.items[1:-1]
    assert [session.items[0].id, session.items[-1].id] == ["A", "B"]
    assert [item.type for item in stored] == (["message"] if message else []) + ["function_call"] * 2
    assert [item.call_id for item in stored[-2:]] == ["call_1", "call_2"]
    assert all(session.response_sources[item.id] is session.source_tokens["A"] for item in stored)
    events = _websocket_events(websocket)
    ids = [item.id for item in stored]
    for kind in ("conversation.item.added", "conversation.item.done"):
        pairs = [(e["item"]["id"], e["previous_item_id"]) for e in events if e["type"] == kind]
        assert pairs == list(zip(ids, ["A", *ids[:-1]], strict=True))
    output = [e for e in events if e["type"] == "response.output_item.done"]
    assert [e["output_index"] for e in output] == [0, 1, 2]
    assert [e["item"]["id"] for e in output[-2:]] == ids[-2:]
    [done] = [e["response"] for e in events if e["type"] == "response.done"]
    assert [item["id"] for item in done["output"]] == ids


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_audio", [False, True])
async def test_targeted_tool_truncation_respects_streamed_audio(monkeypatch, stream_audio) -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    async def generate(**kwargs):
        if stream_audio:
            yield _audio_output(np.zeros(240, dtype=np.float32), SAMPLE_RATE_HZ)
        yield _text_output("", [1], finish_reason="stop")
        await connection._handle_item_truncate(
            types.ConversationItemTruncateEvent(
                type="conversation.item.truncate",
                event_id="truncate",
                item_id=session.active_response.item_id,
                content_index=0,
                audio_end_ms=0,
            )
        )

    connection.engine.generate = generate
    task = await _start_response(connection, "A", modality="audio")
    await asyncio.wait_for(task, timeout=5)
    events = _websocket_events(websocket)
    assert not session.pending_truncations_ms and not session.item_in_progress
    assert session.items[-2].call_id == "call_1"
    assert session.items[-1].id == "B"
    if stream_audio:
        message = session.items[1]
        assert message.role == "assistant"
        assert session.item_duration_ms[message.id] == pytest.approx(10)
        assert message.id not in session.item_token_ids
        assert [e["item_id"] for e in events if e["type"] == "conversation.item.truncated"] == [message.id]
    else:
        assert len(session.items) == 3
        assert [e["error"]["event_id"] for e in events if e["type"] == "error"] == ["truncate"]


@pytest.mark.asyncio
async def test_rejected_targeted_call_still_answers_deferred_truncate(monkeypatch, mocker) -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))
    insert = mocker.spy(session, "insert_item")
    limit = session._history_size()

    async def generate(**kwargs):
        yield _text_output("", [1], finish_reason="stop")
        await connection._handle_item_truncate(
            types.ConversationItemTruncateEvent(
                type="conversation.item.truncate",
                event_id="truncate",
                item_id=session.active_response.item_id,
                content_index=0,
                audio_end_ms=0,
            )
        )
        # Only the two recordings fit once the placeholder is dropped.
        monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.session.MAX_HISTORY_BYTES", limit)
        insert.reset_mock()

    connection.engine.generate = generate
    task = await _start_response(connection, "A", modality="audio")
    await asyncio.wait_for(task, timeout=5)

    insert.assert_called_once()
    assert insert.call_args.kwargs["previous_item_id"] == "A"
    assert [item.id for item in session.items] == ["A", "B"]
    assert not session.pending_truncations_ms and not session.item_in_progress
    assert not session.targeted_call_item_ids and not session.response_sources
    events = _websocket_events(websocket)
    assert [e["error"]["event_id"] for e in events if e["type"] == "error"] == ["truncate"]
    assert not any(e["type"] == "response.function_call_arguments.done" for e in events)
    assert [e["response"]["status"] for e in events if e["type"] == "response.done"] == ["failed"]


@pytest.mark.asyncio
async def test_targeted_results_and_continuation_precede_next_recording(monkeypatch) -> None:
    connection, renderer, websocket = _recorded_turns()
    with monkeypatch.context() as patch:
        patch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser(2)))
        await _respond(connection, "", "A")
    await _submit_result(connection, "call_2")
    await _submit_result(connection, "call_1")
    a, first, second, result2, result1, b = connection.session.items
    assert [a.id, b.id] == ["A", "B"]
    assert [first.call_id, second.call_id, result2.call_id, result1.call_id] == ["call_1", "call_2", "call_2", "call_1"]
    for kind in ("conversation.item.added", "conversation.item.done"):
        events = [e for e in _websocket_events(websocket) if e["type"] == kind]
        assert [e["previous_item_id"] for e in events[-2:]] == [second.id, result2.id]

    await _respond(connection, "continuation", "A")
    prompt = renderer.conversations[-1]
    assert _prompt_texts(prompt) == ["A", "", "", "result_call_2", "result_call_1"]
    assert [m["tool_calls"][0]["id"] for m in prompt[1:3]] == ["call_1", "call_2"]
    assert [m["tool_call_id"] for m in prompt[3:]] == ["call_2", "call_1"]

    await _respond(connection, "answer_B")
    ordinary = renderer.conversations[-1]
    assert ordinary[:-2] == prompt
    assert _prompt_texts(ordinary[-2:]) == ["continuation", "B"]


@pytest.mark.asyncio
async def test_targeted_turn_keeps_its_late_tool_result_and_assistant_message(monkeypatch):
    connection, renderer, _ = _recorded_turns()
    session = connection.session
    with monkeypatch.context() as patch:
        patch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))
        await _respond(connection, "", "A")
    call = session.items[1]
    await _submit_result(connection, call.call_id)
    await _respond(connection, "Done", "A")

    # An explicit insertion splits the stored turn; its result and answer still belong to A.
    session.insert_item(_message_item("other"), previous_item_id=call.id)
    await _respond(connection, "follow-up", "A")
    assert _prompt_texts(renderer.conversations[-1]) == ["A", "", "result_call_1", "Done"]
    assert session.items[2].content[0].text == "follow-up"
    assert session.items[3].id == "other"


@pytest.mark.asyncio
async def test_targeted_call_accepts_result_at_arguments_done(monkeypatch) -> None:
    connection, _, _ = _recorded_turns()
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser(2)))
    send = connection._send_event

    async def immediate_result(event):
        await send(event)
        if event.type == "response.function_call_arguments.done" and event.call_id == "call_1":
            await _submit_result(connection, event.call_id)

    monkeypatch.setattr(connection, "_send_event", immediate_result)
    await _respond(connection, "", "A")
    a, first, second, result, b = connection.session.items
    assert [a.id, first.call_id, second.call_id, result.output, b.id] == ["A", "call_1", "call_2", "result_call_1", "B"]


@pytest.mark.asyncio
async def test_explicit_and_unrelated_result_placement(monkeypatch) -> None:
    connection, _, _ = _recorded_turns()
    session = connection.session
    with monkeypatch.context() as patch:
        patch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser(2)))
        await _respond(connection, "", "A")
    await _submit_result(connection, "call_1", "root")
    await _submit_result(connection, "call_2", "B")
    await _submit_result(connection, "unknown")
    assert session.items[0].call_id == "call_1"
    assert session.items[-3].id == "B"
    assert [item.call_id for item in session.items[-2:]] == ["call_2", "unknown"]
    await _respond(connection, "continuation", "A")
    assert session.items[-4].content[0].text == "continuation"


@pytest.mark.asyncio
async def test_ordinary_call_result_still_appends_after_later_user(monkeypatch) -> None:
    connection, _, _ = _recorded_turns()
    session = connection.session
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))
    await _respond(connection, "")
    call = session.items[-1]
    assert session.response_sources[call.id] is session.source_tokens["B"]
    session.insert_item(_message_item("C"))
    await _submit_result(connection, call.call_id)
    assert session.items[-1].output == "result_call_1"


@pytest.mark.asyncio
async def test_targeted_placeholder_stays_in_turn_across_commit() -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    started = asyncio.Event()
    resume = asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await resume.wait()
        yield _text_output("answer", [1], finish_reason="stop")

    connection.engine.generate = generate
    task = await _start_response(connection, "A")
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        a, placeholder, b = session.items
        assert placeholder.status == "in_progress"
        session.input_audio_buffer.extend(b"\x01\x02" * 240)
        c = await connection._commit_audio_buffer(item_id="C")
        earlier = _assistant_item("earlier", "earlier")
        session.insert_item(earlier, previous_item_id="A")
    finally:
        resume.set()
        await asyncio.wait_for(task, timeout=5)

    answer = session.find_item(placeholder.id)
    assert session.items == [a, earlier, answer, b, c]
    assert answer.content[0].text == "answer"
    events = _websocket_events(websocket)
    for kind in ("conversation.item.added", "conversation.item.done"):
        [event] = [e for e in events if e["type"] == kind and e["item"]["id"] == answer.id]
        assert event["previous_item_id"] == earlier.id


@pytest.mark.asyncio
async def test_tool_only_chain_survives_source_deletion_without_inheriting_reused_id(monkeypatch) -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    source = session.source_tokens["A"]
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    async def generate(**kwargs):
        session.remove_item("A")
        session.insert_item(_audio_item("A", b"AA"))
        yield _text_output("", [1], finish_reason="stop")

    connection.engine.generate = generate
    task = await _start_response(connection, "A")
    await asyncio.wait_for(task, timeout=5)
    call, b, replacement = session.items
    assert session.source_tokens["A"] is not source
    assert session.response_sources[call.id] is source
    assert call.id in session.targeted_call_item_ids
    events = _websocket_events(websocket)
    for kind in ("conversation.item.added", "conversation.item.done"):
        [event] = [e for e in events if e["type"] == kind]
        assert event["previous_item_id"] is None
    await _submit_result(connection, call.call_id)
    assert session.items[1].output == "result_call_1"
    assert session.items[2:] == [b, replacement]

    session.remove_item(call.id)
    assert call.id not in session.targeted_call_item_ids
    assert call.id not in session.response_sources
    session.insert_item(call, previous_item_id="root")
    await _submit_result(connection, call.call_id)
    assert session.items[-1].output == "result_call_1"


@pytest.mark.asyncio
async def test_deleted_targeted_placeholder_cannot_overwrite_reused_id(monkeypatch) -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    async def generate(**kwargs):
        item_id = session.active_response.item_id
        session.remove_item(item_id)
        session.insert_item(_message_item(item_id, "replacement"))
        yield _text_output("", [1], finish_reason="stop")

    connection.engine.generate = generate
    task = await _start_response(connection, "A")
    await asyncio.wait_for(task, timeout=5)
    assert [item.role for item in session.items] == ["user", "user", "user"]
    assert session.items[-1].content[0].text == "replacement"
    assert not session.item_in_progress and not session.response_sources
    assert [e["response"]["status"] for e in _websocket_events(websocket) if e["type"] == "response.done"] == ["failed"]


@pytest.mark.asyncio
async def test_cancelled_targeted_response_finalizes_once_in_turn(mocker) -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    started = asyncio.Event()

    async def generate(**kwargs):
        yield _text_output("partial", [1])
        started.set()
        await asyncio.Event().wait()

    connection.engine.generate = generate
    connection.engine.abort = mocker.AsyncMock()
    task = await _start_response(connection, "A")
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await connection._handle_response_cancel(types.ResponseCancelEvent(type="response.cancel"))
        await asyncio.wait_for(task, timeout=5)
    finally:
        if not task.done():
            await connection._cleanup()
    a, incomplete, b = session.items
    assert [a.id, incomplete.status, b.id] == ["A", "incomplete", "B"]
    assert incomplete.content[0].text == ""
    assert not session.item_in_progress and session.active_response is None
    [done] = [e["response"] for e in _websocket_events(websocket) if e["type"] == "response.done"]
    assert done["status"] == "cancelled"
    assert done["output"][0]["content"][0]["text"] == "partial"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidate", ["reuse", "cursor", "capacity"])
async def test_targeted_start_failure_never_retries_at_tail(monkeypatch, mocker, invalidate) -> None:
    connection, _, websocket = _recorded_turns()
    session = connection.session
    send = connection._send_event
    insert = mocker.spy(session, "insert_item")

    async def invalidate_before_start(event):
        await send(event)
        if event.type != "response.created":
            return
        if invalidate == "reuse":
            session.remove_item("A")
            session.insert_item(_audio_item("A", b"AA"))
        elif invalidate == "cursor":
            session.commit_model_context_items(session.items[1:])
        else:
            monkeypatch.setattr(
                "vllm_omni.entrypoints.openai.realtime.session.MAX_HISTORY_BYTES", session._history_size()
            )
        insert.reset_mock()

    monkeypatch.setattr(connection, "_send_event", invalidate_before_start)
    await _respond(connection, "unrelated", "A")
    assert insert.call_count == (1 if invalidate == "capacity" else 0)
    assert len(session.items) == 2
    assert not session.item_in_progress and not session.response_sources
    [done] = [e["response"] for e in _websocket_events(websocket) if e["type"] == "response.done"]
    assert done["status"] == "failed"


@pytest.mark.asyncio
async def test_targeted_preflight_does_not_commit_shortened_context() -> None:
    connection, renderer, _ = _recorded_turns()
    session = connection.session
    session.insert_item(_message_item("prefix"), previous_item_id="root")
    session.commit_model_context_items(session.items)
    session.insert_item(_audio_item("excluded", b"xx"), previous_item_id="root")
    renderer.token_counts[2] = 5000
    await _respond(connection, "answer", "A")
    assert _prompt_texts(renderer.conversations[-1]) == ["A"]
    assert session.model_context_first_item_id == "prefix"
    assert session.model_context_items() == session.items[1:]
    with pytest.raises(ValueError, match="retained model context"):
        session.targeted_context("excluded")


@pytest.mark.asyncio
async def test_run_response_streams_tool_calls_from_parser(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])

    events = _websocket_events(websocket)
    added = [
        event
        for event in events
        if event["type"] == "response.output_item.added" and event["item"]["type"] == "function_call"
    ]
    assert [event["item"]["call_id"] for event in added] == ["call_1"]
    assert [event["item"]["name"] for event in added] == ["get_time"]
    deltas = [event["delta"] for event in events if event["type"] == "response.function_call_arguments.delta"]
    assert deltas == ['{"tz":"UTC"}']


@pytest.mark.asyncio
async def test_run_response_streams_tool_calls_from_audio(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    await _run_text_response(
        connection,
        [_text_output("", [1], finish_reason="stop"), _audio_output(np.zeros(240, dtype=np.float32), 24000)],
        prompt_token_ids=[7],
        modalities=["audio"],
        reasoning_effort=None,
    )

    events = _websocket_events(websocket)
    added = [
        event
        for event in events
        if event["type"] == "response.output_item.added" and event["item"]["type"] == "function_call"
    ]
    assert [event["item"]["call_id"] for event in added] == ["call_1"]
    assert [event["item"]["name"] for event in added] == ["get_time"]
    deltas = [event["delta"] for event in events if event["type"] == "response.function_call_arguments.delta"]
    assert deltas == ['{"tz":"UTC"}']
    assert not [event for event in events if event["type"] == "response.output_audio_transcript.delta"]
    assert not [event for event in events if event["type"] == "response.output_audio.delta"]


def test_build_response_parser_matches_chat_path() -> None:
    calls: dict[str, Any] = {}

    class _ParserCls:
        reasoning_parser_cls = object()

        def __init__(self, tokenizer: Any, tools: Any, **kwargs: Any) -> None:
            calls.update(tokenizer=tokenizer, tools=tools, **kwargs)

    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    connection.chat_handler.parser_cls = _ParserCls
    connection.chat_handler._effective_chat_template_kwargs = lambda _request: {"enable_thinking": False}
    request = ChatCompletionRequest(messages=[])

    parser = connection._build_response_parser(request)

    assert isinstance(parser, _ParserCls)
    assert calls["tokenizer"] is connection._tokenizer
    assert calls["tools"] is None
    assert calls["chat_template_kwargs"] == {"enable_thinking": False}
    assert calls["model_config"] is connection.engine.model_config


def test_build_response_parser_returns_none_without_parser_cls() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    connection.chat_handler.parser_cls = None

    request = ChatCompletionRequest(messages=[])

    assert connection._build_response_parser(request) is None


def _function_tool_response() -> types.RealtimeResponseCreateParams:
    return types.RealtimeResponseCreateParams(
        tools=[
            types.RealtimeFunctionTool(
                type="function",
                name="get_time",
                description="Return the current time",
                parameters={"type": "object", "properties": {}},
            )
        ],
        tool_choice="auto",
    )


def test_resolve_response_rejects_tools_without_a_tool_parser() -> None:
    connection, _ = _make_connection(websocket=_FakeWebSocket())

    with pytest.raises(ValueError, match="--tool-call-parser"):
        connection._resolve_response(_function_tool_response())


def test_resolve_response_keeps_tools_when_a_tool_parser_is_configured() -> None:
    connection, _ = _make_connection(websocket=_FakeWebSocket())
    connection.chat_handler.parser_cls = SimpleNamespace(tool_parser_cls=object)

    resolved = connection._resolve_response(_function_tool_response())

    assert resolved.tools is not None
    assert resolved.tool_choice == "auto"


@pytest.mark.asyncio
async def test_session_update_rejects_mcp_tools() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    update = types.SessionUpdateEvent(
        event_id="evt_mcp",
        type="session.update",
        session=types.RealtimeSessionCreateRequest.model_validate(
            {
                "type": "realtime",
                "tools": [
                    {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com"},
                ],
            }
        ),
    )

    await connection._handle_session_update(update)

    error = next(msg for msg in _websocket_events(websocket) if msg["type"] == "error")
    assert error["error"]["type"] == "invalid_request_error"
    assert error["error"]["code"] == "unsupported_feature"
    assert error["error"]["param"] == "session.tools"
    assert error["error"]["message"] == "Remote MCP tools are not supported"
    assert connection.session.config.tools is None


@pytest.mark.asyncio
async def test_session_update_rejects_mcp_tool_choice() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    update = types.SessionUpdateEvent(
        event_id="evt_mcp_choice",
        type="session.update",
        session=types.RealtimeSessionCreateRequest.model_validate(
            {
                "type": "realtime",
                "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
                "tool_choice": {"type": "mcp", "server_label": "docs", "name": "search"},
            }
        ),
    )

    await connection._handle_session_update(update)

    error = next(msg for msg in _websocket_events(websocket) if msg["type"] == "error")
    assert error["error"]["code"] == "unsupported_feature"
    assert error["error"]["param"] == "session.tool_choice"
    assert connection.session.config.tool_choice is None


@pytest.mark.asyncio
async def test_response_create_rejects_mcp_tools() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    event = types.ResponseCreateEvent.model_validate(
        {
            "type": "response.create",
            "event_id": "evt_mcp_response",
            "response": {
                "tools": [
                    {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com"},
                ],
            },
        }
    )

    await connection._handle_response_create(event)

    error = next(msg for msg in _websocket_events(websocket) if msg["type"] == "error")
    assert error["error"]["type"] == "invalid_request_error"
    assert error["error"]["code"] == "unsupported_feature"
    assert error["error"]["param"] == "response.tools"
    assert error["error"]["message"] == "Remote MCP tools are not supported"


@pytest.mark.parametrize(
    ("audio_end_ms", "expected"),
    [(0, ""), (250, "0"), (500, "01"), (999, "012"), (1000, "0123")],
)
def test_truncate_transcript_uses_item_audio_duration(audio_end_ms: float, expected: str) -> None:
    connection, _ = _make_connection()
    connection._tokenizer = SimpleNamespace(decode=lambda ids, **_kwargs: "".join(map(str, ids)))
    connection.session.item_duration_ms["item"] = 1000
    connection.session.item_token_ids["item"] = [0, 1, 2, 3]

    assert connection._truncate_transcript("item", audio_end_ms) == expected


def test_truncate_transcript_falls_back_without_tokens_or_duration() -> None:
    connection, _ = _make_connection()
    connection._tokenizer = SimpleNamespace(decode=lambda ids, **_kwargs: "".join(map(str, ids)))
    connection.session.item_token_ids["missing_duration"] = [0, 1, 2, 3]
    connection.session.item_duration_ms["missing_tokens"] = 1000

    assert connection._truncate_transcript("missing_duration", 500) == ""
    assert connection._truncate_transcript("missing_tokens", 500) == ""


@pytest.mark.asyncio
async def test_rejected_response_create_does_not_cancel_active_response() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(max_model_len=5, websocket=websocket)
    active_response = SimpleNamespace(response_id="active", request_id="active-request")
    connection.session.active_response = active_response

    await connection._handle_response_create(SimpleNamespace(event_id="evt_create", response=None))

    assert connection.session.active_response is active_response
    assert not connection._response_cancel_event.is_set()
    assert len(websocket.messages) == 1
    assert "exceeds the model's input token limit" in websocket.messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("active_response_id", [None, "resp_active"])
async def test_cancel_without_matching_active_response_uses_openai_error_code(active_response_id: str | None) -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    if active_response_id is not None:
        connection.session.active_response = SimpleNamespace(
            response_id=active_response_id, request_id=f"rt-{active_response_id}"
        )

    await connection._handle_response_cancel(
        types.ResponseCancelEvent(type="response.cancel", event_id="evt_cancel", response_id="resp_finished")
    )

    (event,) = _websocket_events(websocket)
    assert event["type"] == "error"
    assert event["error"]["code"] == RESPONSE_CANCEL_NOT_ACTIVE
    assert event["error"]["event_id"] == "evt_cancel"
    assert not connection._response_cancel_event.is_set()
    if active_response_id is None:
        assert connection.session.active_response is None
    else:
        assert connection.session.active_response.response_id == active_response_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_updates", "expected_generate_wm_vals", "expected_echo_wm_vals"),
    [
        ([], [], []),
        ([{"instructions": "Be brief."}], [], [None]),
        ([{"watermarking": False, "unsupported": True}, {"instructions": "Be brief."}], [False], [False, False]),
        ([{"watermarking": True}], [True], [True]),
        ([{"watermarking": False}, {"watermarking": True}], [True], [False, True]),
        ([{"watermarking": True}, {"instructions": "Be brief."}], [True], [True, True]),
    ],
)
async def test_realtime_watermarking_follows_session_updates(
    session_updates,
    expected_generate_wm_vals,
    expected_echo_wm_vals,
) -> None:
    """Ensure responses use the latest session watermarking override and partial updates preserve it."""
    submitted_wm_vals: list[bool] = []

    async def generate(**kwargs: Any):
        if "watermarking" in kwargs:
            submitted_wm_vals.append(kwargs["watermarking"])
        yield SimpleNamespace(final_output_type="text", outputs=[])

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    for session in session_updates:
        event = _parse_client_event(json.dumps({"type": "session.update", "session": {"type": "realtime", **session}}))
        await connection._dispatch_event(event)
    response = connection._resolve_response(None)
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active

    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})
    events = _websocket_events(websocket)
    assert events and events[-1]["response"]["status"] == "completed"

    actual_error_codes = [event["error"]["code"] for event in events if event["type"] == "error"]
    updated_sessions = [event["session"] for event in events if event["type"] == "session.updated"]

    # Ensure the watermark value submitted to generate is correct
    assert submitted_wm_vals == expected_generate_wm_vals
    assert actual_error_codes == []
    assert [session.get("watermarking") for session in updated_sessions] == expected_echo_wm_vals
    assert all("unsupported" not in session for session in updated_sessions)


@pytest.mark.asyncio
async def test_realtime_watermarking_is_snapshotted_when_response_is_resolved() -> None:
    """A later session.update must not change a response already being created."""
    submitted_wm_vals: list[bool] = []

    async def generate(**kwargs: Any):
        if "watermarking" in kwargs:
            submitted_wm_vals.append(kwargs["watermarking"])
        yield SimpleNamespace(final_output_type="text", outputs=[])

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
    )
    connection, _ = _make_connection(websocket=_FakeWebSocket(), engine=engine)
    await connection._dispatch_event(
        _parse_client_event(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "realtime", "watermarking": False},
                }
            )
        )
    )
    response = connection._resolve_response(None)
    assert response.watermarking is False

    await connection._dispatch_event(
        _parse_client_event(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "realtime", "watermarking": True},
                }
            )
        )
    )
    assert connection.session.watermarking is True

    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    await connection._run_response(active.response_id, response, {"prompt_token_ids": []})

    assert submitted_wm_vals == [False]


@pytest.mark.parametrize("watermarking", [None, "false", 0, 1])
def test_realtime_watermarking_rejects_non_booleans(watermarking: object) -> None:
    """Strict bool parsing rejects null and non-boolean JSON values."""
    with pytest.raises(ValidationError):
        _parse_client_event(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {"type": "realtime", "watermarking": watermarking},
                }
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "expected_message", "expected_param", "expected_event_id"),
    [
        ("{not-json", "Invalid JSON", None, None),
        (json.dumps({"type": "unknown.event"}), "does not match any of the expected tags", None, None),
        (json.dumps({"type": "session.update"}), "Field required", "session", None),
        (
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": "evt_invalid",
                    "session": {"type": "realtime", "watermarking": None},
                }
            ),
            "Input should be a valid boolean",
            "session.realtime.watermarking",
            "evt_invalid",
        ),
    ],
)
async def test_realtime_invalid_event_returns_pydantic_detail(
    frame: str,
    expected_message: str,
    expected_param: str | None,
    expected_event_id: str | None,
) -> None:
    websocket = _ScriptedWebSocket([frame])
    connection, _ = _make_connection(websocket=websocket)

    await connection.handle_connection()

    error = next(event for event in _websocket_events(websocket) if event["type"] == "error")
    assert error["error"]["code"] == "invalid_event"
    assert expected_message in error["error"]["message"]
    assert error["error"].get("param") == expected_param
    assert error["error"].get("event_id") == expected_event_id
