# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import threading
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

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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


def test_model_context_includes_root_insert_while_history_is_in_scope() -> None:
    session = AudioFullDuplexSessionState()
    session.insert_item(_message_item("first"))
    session.insert_item(_message_item("prepended"), previous_item_id="root")
    assert [item.id for item in session.model_context_items()] == ["prepended", "first"]

    session.commit_model_context_items(session.items)
    session.insert_item(_message_item("earliest"), previous_item_id="root")
    assert session.model_context_first_item_id == "earliest"
    assert [item.id for item in session.model_context_items()] == ["earliest", "prepended", "first"]


def test_model_context_root_insert_preserves_truncation() -> None:
    session = AudioFullDuplexSessionState()
    session.insert_item(_message_item("dropped"))
    session.insert_item(_message_item("kept"))
    session.commit_model_context_items(session.items[1:])
    session.insert_item(_message_item("before"), previous_item_id="root")
    assert [item.id for item in session.model_context_items()] == ["kept"]

    session.commit_model_context_items([])
    session.insert_item(_message_item("earlier"), previous_item_id="root")
    assert session.model_context_cursor_at_end
    assert session.model_context_items() == []
    session.insert_item(_message_item("next"))
    assert [item.id for item in session.model_context_items()] == ["next"]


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
    added_indices = [
        index
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.added" and event.get("item", {}).get("id") == active.item_id
    ]
    done_indices = [
        index
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.done" and event.get("item", {}).get("id") == active.item_id
    ]
    first_delta_index = next(
        index for index, event in enumerate(events) if event["type"] == "response.output_audio.delta"
    )
    assert len(added_indices) == 1
    assert len(done_indices) == 1
    assert added_indices[0] < first_delta_index < done_indices[0]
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


class _ToolCallResponseParser(_StubResponseParser):
    """Combined-parser stand-in that reports one complete tool call."""

    def parse_delta(self, delta_text, delta_token_ids, request, prompt_token_ids=None, *, finished):
        return SimpleNamespace(
            content=None,
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="call_1",
                    function=SimpleNamespace(name="get_time", arguments='{"tz":"UTC"}'),
                )
            ],
        )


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
    assert not [
        event for event in events if event["type"] == "conversation.item.added" and event["item"]["type"] == "message"
    ]


@pytest.mark.asyncio
async def test_run_response_announces_assistant_item_before_interleaved_user_message(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        yield _text_output(
            _StubResponseParser.END_MARKER + "Hello",
            [1, _StubResponseParser.END_TOKEN_ID, 2],
            finish_reason="stop",
        )

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    task = asyncio.create_task(connection._run_response(active.response_id, response, {"prompt_token_ids": [7]}))
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    assert any(
        event["type"] == "response.output_item.added" and event["item"]["id"] == active.item_id
        for event in _websocket_events(websocket)
    )

    await connection._dispatch_event(
        types.ConversationItemCreateEvent(
            type="conversation.item.create",
            item=_message_item("interleaved_user", "Also mention the moon."),
        )
    )
    release_generate.set()
    await asyncio.wait_for(task, timeout=5.0)

    events = _websocket_events(websocket)
    assistant_added = [
        (index, event)
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.added" and event["item"]["id"] == active.item_id
    ]
    user_added = next(
        (index, event)
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.added" and event["item"]["id"] == "interleaved_user"
    )
    assert len(assistant_added) == 1
    assert assistant_added[0][0] < user_added[0]
    assert user_added[1]["previous_item_id"] == active.item_id
    assert assistant_added[0][1]["item"]["status"] == "in_progress"
    assert assistant_added[0][1]["item"]["content"] == []

    assistant_done = [
        event for event in events if event["type"] == "conversation.item.done" and event["item"]["id"] == active.item_id
    ]
    assert len(assistant_done) == 1
    assert assistant_done[0]["item"]["status"] == "completed"
    assert assistant_done[0]["item"]["content"] == [{"type": "output_text", "text": "Hello"}]


@pytest.mark.asyncio
async def test_run_response_announces_assistant_item_before_first_delta(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    await _run_text_response(
        connection,
        [
            _text_output(
                _StubResponseParser.END_MARKER + "Hello",
                [1, _StubResponseParser.END_TOKEN_ID, 2],
                finish_reason="stop",
            )
        ],
        prompt_token_ids=[7],
    )

    events = _websocket_events(websocket)
    assistant_id = next(
        event["item"]["id"]
        for event in events
        if event["type"] == "response.output_item.added" and event["item"]["role"] == "assistant"
    )
    added = [
        (index, event)
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.added" and event["item"]["id"] == assistant_id
    ]
    first_delta = next(index for index, event in enumerate(events) if event["type"] == "response.output_text.delta")
    assert len(added) == 1
    assert added[0][0] < first_delta
    assert added[0][1]["item"]["status"] == "in_progress"
    assert added[0][1]["item"]["content"] == []
    assert [
        event["item"]["status"]
        for event in events
        if event["type"] == "conversation.item.done" and event["item"]["id"] == assistant_id
    ] == ["completed"]


@pytest.mark.asyncio
async def test_run_response_announces_assistant_item_before_committed_audio_item(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        yield _text_output(
            _StubResponseParser.END_MARKER + "Hello",
            [1, _StubResponseParser.END_TOKEN_ID, 2],
            finish_reason="stop",
        )

    connection.engine.generate = generate
    connection.session.input_audio_buffer.extend(b"\x00\x00")
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    task = asyncio.create_task(connection._run_response(active.response_id, response, {"prompt_token_ids": [7]}))
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)

    committed_item = await connection._commit_audio_buffer()
    assert committed_item is not None
    release_generate.set()
    await asyncio.wait_for(task, timeout=5.0)

    events = _websocket_events(websocket)
    assistant_added = next(
        index
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.added" and event["item"]["id"] == active.item_id
    )
    committed = next(index for index, event in enumerate(events) if event["type"] == "input_audio_buffer.committed")
    assert assistant_added < committed
    assert events[committed]["previous_item_id"] == active.item_id
    assert events[committed]["item_id"] == committed_item.id


@pytest.mark.asyncio
async def test_tool_only_response_retires_announced_placeholder(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        yield _text_output("", [1], finish_reason="stop")

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    task = asyncio.create_task(connection._run_response(active.response_id, response, {"prompt_token_ids": [7]}))
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    assert active.item_id is not None

    await connection._dispatch_event(
        types.ConversationItemCreateEvent(
            type="conversation.item.create",
            item=_message_item("interleaved_user", "Also mention the moon."),
        )
    )
    release_generate.set()
    await asyncio.wait_for(task, timeout=5.0)

    events = _websocket_events(websocket)
    assistant_item_events = [
        event["type"]
        for event in events
        if event["type"] in ("conversation.item.added", "conversation.item.done", "conversation.item.deleted")
        and (event.get("item", {}).get("id") == active.item_id or event.get("item_id") == active.item_id)
    ]
    assert assistant_item_events == ["conversation.item.added", "conversation.item.deleted"]
    assert connection.session.find_item(active.item_id) is None


@pytest.mark.asyncio
async def test_failed_response_retires_announced_placeholder(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        raise RuntimeError("engine failed")
        yield  # pragma: no cover

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    task = asyncio.create_task(connection._run_response(active.response_id, response, {"prompt_token_ids": [7]}))
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    assert active.item_id is not None

    await connection._dispatch_event(
        types.ConversationItemCreateEvent(
            type="conversation.item.create",
            item=_message_item("interleaved_user", "Also mention the moon."),
        )
    )
    release_generate.set()
    await asyncio.wait_for(task, timeout=5.0)

    events = _websocket_events(websocket)
    assistant_item_events = [
        event["type"]
        for event in events
        if event["type"] in ("conversation.item.added", "conversation.item.done", "conversation.item.deleted")
        and (event.get("item", {}).get("id") == active.item_id or event.get("item_id") == active.item_id)
    ]
    assert assistant_item_events == ["conversation.item.added", "conversation.item.deleted"]
    assert [event["response"]["status"] for event in events if event["type"] == "response.done"] == ["failed"]


@pytest.mark.asyncio
async def test_failed_response_keeps_predecessor_valid_through_audio_item_announcement(monkeypatch) -> None:
    committed_started = asyncio.Event()
    release_committed = asyncio.Event()

    class _SuspendedCommittedSocket(_FakeWebSocket):
        async def send_text(self, message: str) -> None:
            event = json.loads(message)
            if event["type"] == "input_audio_buffer.committed":
                await super().send_text(message)
                committed_started.set()
                await release_committed.wait()
                return
            await super().send_text(message)

    websocket = _SuspendedCommittedSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        raise RuntimeError("engine failed")
        yield  # pragma: no cover

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    item_id = active.item_id
    assert item_id is not None

    connection.session.input_audio_buffer.extend(b"\x00\x00")
    commit_task = asyncio.create_task(connection._commit_audio_buffer())
    committed_item = None
    try:
        await asyncio.wait_for(committed_started.wait(), timeout=5.0)
        release_generate.set()
        for _ in range(100):
            if item_id not in connection.session.item_in_progress:
                break
            await asyncio.sleep(0)
        else:
            raise AssertionError("failed response did not start retiring the placeholder")
        for _ in range(5):
            await asyncio.sleep(0)
        release_committed.set()
        committed_item = await asyncio.wait_for(commit_task, timeout=5.0)
        await asyncio.wait_for(response_task, timeout=5.0)
    finally:
        release_committed.set()
        release_generate.set()
        for task in (commit_task, response_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(commit_task, response_task, return_exceptions=True)

    assert committed_item is not None
    events = _websocket_events(websocket)
    placed: set[str] = set()
    for event in events:
        if event["type"] == "conversation.item.added":
            previous_item_id = event["previous_item_id"]
            assert previous_item_id is None or previous_item_id in placed
            placed.add(event["item"]["id"])
        elif event["type"] == "conversation.item.deleted":
            placed.discard(event["item_id"])

    committed_index = next(
        index for index, event in enumerate(events) if event["type"] == "input_audio_buffer.committed"
    )
    assert events[committed_index]["previous_item_id"] == item_id
    assert events[committed_index]["item_id"] == committed_item.id
    added_index = next(
        index
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.added" and event["item"]["id"] == committed_item.id
    )
    done_index = next(
        index
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.done" and event["item"]["id"] == committed_item.id
    )
    deleted_index = next(
        index
        for index, event in enumerate(events)
        if event["type"] == "conversation.item.deleted" and event["item_id"] == item_id
    )
    assert committed_index < added_index < done_index < deleted_index
    assert events[added_index]["previous_item_id"] == item_id
    assert events[done_index]["previous_item_id"] == item_id
    assert connection.session.find_item(item_id) is None
    assert [event["response"]["status"] for event in events if event["type"] == "response.done"] == ["failed"]


async def _cancel_during_suspended_announcement(
    monkeypatch,
    *,
    record_before_wait: bool,
    release: bool = True,
    drain_timeout: float | None = None,
):
    announcement_started = asyncio.Event()
    release_announcement = asyncio.Event()
    blocked_once = False

    class _SuspendedAnnouncementSocket(_FakeWebSocket):
        async def send_text(self, message: str) -> None:
            nonlocal blocked_once
            event = json.loads(message)
            if event["type"] == "conversation.item.added" and not blocked_once:
                blocked_once = True
                if record_before_wait:
                    await super().send_text(message)
                announcement_started.set()
                await release_announcement.wait()
                if record_before_wait:
                    return
            await super().send_text(message)

    websocket = _SuspendedAnnouncementSocket()
    connection = _make_run_connection(websocket)
    if drain_timeout is not None:
        connection._closing_drain_timeout = drain_timeout
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_StubResponseParser()))

    settle_started = asyncio.Event()
    settle_cancelled_announcement = connection._settle_cancelled_announcement

    async def observe_settle(send_task):
        settle_started.set()
        return await settle_cancelled_announcement(send_task)

    monkeypatch.setattr(connection, "_settle_cancelled_announcement", observe_settle)

    async def generate(**kwargs):
        yield _text_output(
            _StubResponseParser.END_MARKER + "Hello",
            [1, _StubResponseParser.END_TOKEN_ID, 2],
            finish_reason="stop",
        )

    async def abort(_request_id: str) -> None:
        pass

    connection.engine.generate = generate
    connection.engine.abort = abort
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    connection._response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )
    await asyncio.wait_for(announcement_started.wait(), timeout=5.0)

    cancel_task = asyncio.create_task(
        connection._handle_response_cancel(
            types.ResponseCancelEvent(type="response.cancel", event_id=None, response_id=None)
        )
    )
    await asyncio.wait_for(settle_started.wait(), timeout=5.0)
    assert not connection._response_task.done()
    assert not cancel_task.done()
    if release:
        release_announcement.set()
    await asyncio.wait_for(cancel_task, timeout=5.0)
    await asyncio.wait_for(connection._response_task, timeout=5.0)
    return websocket, connection, active


def _assistant_item_event_types(websocket: _FakeWebSocket, item_id: str | None) -> list[str]:
    return [
        event["type"]
        for event in _websocket_events(websocket)
        if event["type"] in ("conversation.item.added", "conversation.item.done", "conversation.item.deleted")
        and (event.get("item", {}).get("id") == item_id or event.get("item_id") == item_id)
    ]


@pytest.mark.asyncio
async def test_cancelled_suspended_assistant_announcement_is_flushed_once(monkeypatch) -> None:
    websocket, connection, active = await _cancel_during_suspended_announcement(monkeypatch, record_before_wait=False)

    events = _websocket_events(websocket)
    assert _assistant_item_event_types(websocket, active.item_id) == [
        "conversation.item.added",
        "conversation.item.done",
    ]
    assert [event["response"]["status"] for event in events if event["type"] == "response.done"] == ["cancelled"]
    assert connection._connected


@pytest.mark.asyncio
async def test_cancelled_in_flight_announcement_after_write_is_not_duplicated(monkeypatch) -> None:
    websocket, connection, active = await _cancel_during_suspended_announcement(monkeypatch, record_before_wait=True)

    events = _websocket_events(websocket)
    assert _assistant_item_event_types(websocket, active.item_id) == [
        "conversation.item.added",
        "conversation.item.done",
    ]
    assert [event["response"]["status"] for event in events if event["type"] == "response.done"] == ["cancelled"]
    assert connection._connected


@pytest.mark.asyncio
async def test_cancelled_stalled_announcement_is_bounded_by_closing_drain_timeout(monkeypatch) -> None:
    websocket, connection, active = await _cancel_during_suspended_announcement(
        monkeypatch, record_before_wait=False, release=False, drain_timeout=0.1
    )

    assert not connection._connected
    assert not _assistant_item_event_types(websocket, active.item_id)
    assert not [event for event in _websocket_events(websocket) if event["type"] == "response.done"]


@pytest.mark.asyncio
async def test_delete_item_flushes_pending_assistant_added(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)

    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        yield _text_output("Hello", [1], finish_reason="stop")

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    task = asyncio.create_task(connection._run_response(active.response_id, response, {"prompt_token_ids": [7]}))
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    assert active.item_id is not None

    await connection._dispatch_event(
        types.ConversationItemDeleteEvent(
            type="conversation.item.delete",
            item_id=active.item_id,
        )
    )
    release_generate.set()
    await asyncio.wait_for(task, timeout=5.0)

    events = _websocket_events(websocket)
    assistant_item_events = [
        index
        for index, event in enumerate(events)
        if event["type"] in ("conversation.item.added", "conversation.item.done")
        and event["item"]["id"] == active.item_id
        or event["type"] == "conversation.item.deleted"
        and event["item_id"] == active.item_id
    ]
    assert len(assistant_item_events) == 2
    assert events[assistant_item_events[0]]["type"] == "conversation.item.added"
    assert events[assistant_item_events[1]]["type"] == "conversation.item.deleted"
    assert connection.session.find_item(active.item_id) is None


def _suspend_first_announcement(connection, monkeypatch):
    announcement_started = asyncio.Event()
    release_announcement = asyncio.Event()
    original_send_added = connection._send_conversation_item_added
    first_call = True

    async def suspended_send_added(item: Any, previous_item_id: str | None) -> bool:
        nonlocal first_call
        if first_call:
            first_call = False
            announcement_started.set()
            await release_announcement.wait()
        return await original_send_added(item, previous_item_id)

    monkeypatch.setattr(connection, "_send_conversation_item_added", suspended_send_added)
    return announcement_started, release_announcement


@pytest.mark.asyncio
async def test_delete_item_while_finalization_waits_for_announcement_skips_done(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    announcement_started, release_announcement = _suspend_first_announcement(connection, monkeypatch)
    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        yield _text_output("", [1], finish_reason="stop")

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    item_id = active.item_id
    assert item_id is not None

    delete_task = asyncio.create_task(
        connection._dispatch_event(types.ConversationItemDeleteEvent(type="conversation.item.delete", item_id=item_id))
    )
    await asyncio.wait_for(announcement_started.wait(), timeout=5.0)
    release_generate.set()
    try:
        for _ in range(100):
            if any(
                event["type"] == "response.output_item.done" and event["item"]["id"] == item_id
                for event in _websocket_events(websocket)
            ):
                break
            await asyncio.sleep(0)
        else:
            raise AssertionError("finalization did not reach response.output_item.done")
        await asyncio.sleep(0)
        release_announcement.set()
        await asyncio.wait_for(delete_task, timeout=5.0)
        await asyncio.wait_for(response_task, timeout=5.0)
    finally:
        release_announcement.set()
        for task in (delete_task, response_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(delete_task, response_task, return_exceptions=True)

    assert _assistant_item_event_types(websocket, item_id) == [
        "conversation.item.added",
        "conversation.item.deleted",
    ]
    assert connection.session.find_item(item_id) is None
    assert item_id not in connection._unannounced_item_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_end_ms", [0, 5000])
async def test_item_truncate_while_finalization_waits_for_announcement_is_applied(
    monkeypatch, audio_end_ms: int
) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    announcement_started, release_announcement = _suspend_first_announcement(connection, monkeypatch)
    generate_started = asyncio.Event()
    release_generate = asyncio.Event()

    async def generate(**kwargs):
        generate_started.set()
        await release_generate.wait()
        outputs: list[Any] = []
        for output in outputs:
            yield output

    connection.engine.generate = generate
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
    response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )
    await asyncio.wait_for(generate_started.wait(), timeout=5.0)
    item_id = active.item_id
    assert item_id is not None

    truncate_task = asyncio.create_task(
        connection._dispatch_event(
            types.ConversationItemTruncateEvent(
                type="conversation.item.truncate",
                event_id="evt_truncate",
                item_id=item_id,
                content_index=0,
                audio_end_ms=audio_end_ms,
            )
        )
    )
    await asyncio.wait_for(announcement_started.wait(), timeout=5.0)
    release_generate.set()
    try:
        for _ in range(100):
            if any(
                event["type"] == "response.output_item.done" and event["item"]["id"] == item_id
                for event in _websocket_events(websocket)
            ):
                break
            await asyncio.sleep(0)
        else:
            raise AssertionError("finalization did not reach response.output_item.done")
        await asyncio.sleep(0)
        release_announcement.set()
        await asyncio.wait_for(truncate_task, timeout=5.0)
        await asyncio.wait_for(response_task, timeout=5.0)
    finally:
        release_announcement.set()
        for task in (truncate_task, response_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(truncate_task, response_task, return_exceptions=True)

    events = _websocket_events(websocket)
    assert any(event["type"] == "response.done" for event in events)
    assert item_id not in connection.session.pending_truncations_ms
    assert not connection.session.item_in_progress.get(item_id, False)
    if audio_end_ms == 0:
        truncated = [event for event in events if event["type"] == "conversation.item.truncated"]
        assert len(truncated) == 1
        assert truncated[0]["item_id"] == item_id
        assert truncated[0]["content_index"] == 0
        assert truncated[0]["audio_end_ms"] == 0
    else:
        assert not [event for event in events if event["type"] == "conversation.item.truncated"]
        errors = [
            event for event in events if event["type"] == "error" and event["error"].get("event_id") == "evt_truncate"
        ]
        assert len(errors) == 1
        assert "audio_end_ms (5000)" in errors[0]["error"]["message"]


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
    assert not [
        event
        for event in events
        if event["type"] in ("conversation.item.added", "conversation.item.done", "conversation.item.deleted")
        and event.get("item", {}).get("type") == "message"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("later_item, truncated_prefix", [(False, False), (True, False), (True, True)])
async def test_run_response_tool_call_survives_deleted_previous_item(monkeypatch, later_item, truncated_prefix) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    session = connection.session
    if truncated_prefix:
        session.insert_item(_message_item("excluded"))
    await connection._handle_item_create(
        types.ConversationItemCreateEvent(
            type="conversation.item.create",
            event_id="evt_create_msg_1",
            item=_message_item("msg_1"),
        )
    )

    session.commit_model_context_items(session.items[-1:])

    class _DeletingDuringToolCallParser(_ToolCallResponseParser):
        def parse_delta(self, *args: Any, **kwargs: Any) -> Any:
            if session.find_item("msg_1") is not None:
                if later_item:
                    session.insert_item(_message_item("msg_2"))
                session.remove_item("msg_1")
            return super().parse_delta(*args, **kwargs)

    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_DeletingDuringToolCallParser()))

    await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])

    assert connection.session.find_item("msg_1") is None
    events = _websocket_events(websocket)
    done_event = next(event for event in events if event["type"] == "response.done")
    assert done_event["response"]["status"] == "completed"
    fc_items = [item for item in connection.session.items if item.type == "function_call"]
    assert [item.call_id for item in fc_items] == ["call_1"]
    expected = [fc_items[0].id, "msg_2"] if later_item else [fc_items[0].id]
    assert [item.id for item in session.model_context_items()] == expected
    if truncated_prefix:
        assert session.find_item("excluded") is not None

    await connection._handle_item_create(
        types.ConversationItemCreateEvent(
            type="conversation.item.create",
            event_id="evt_result",
            item=types.RealtimeConversationItemFunctionCallOutput(
                type="function_call_output", call_id="call_1", output="12:00"
            ),
        )
    )
    await connection._build_full_prompt(items=session.model_context_items())
    messages = connection.chat_handler.renderer.conversations[-1]
    assert [m["role"] for m in messages if m["role"] != "system"] == (
        ["assistant", "user", "tool"] if later_item else ["assistant", "tool"]
    )
    assistant = next(m for m in messages if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["id"] == messages[-1]["tool_call_id"] == "call_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("early_result", [False, True])
async def test_tool_call_predecessor_deleted_during_argument_done(monkeypatch, early_result) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    session = connection.session
    session.insert_item(_message_item("msg_1"))
    send_event = connection._send_event

    async def delete_on_arguments_done(event):
        if getattr(event, "type", None) == "response.function_call_arguments.done":
            session.insert_item(_message_item("msg_2"))
            session.remove_item("msg_1")
            if early_result:
                session.insert_item(
                    types.RealtimeConversationItemFunctionCallOutput(
                        id="result", type="function_call_output", call_id="call_1", output="12:00"
                    )
                )
        await send_event(event)

    monkeypatch.setattr(connection, "_send_event", delete_on_arguments_done)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))
    await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])

    events = _websocket_events(websocket)
    added = [event for event in events if event["type"] == "conversation.item.added"]
    assert len(added) == 1
    assert added[0]["previous_item_id"] == "msg_2"
    expected = ["msg_2", added[0]["item"]["id"]]
    if early_result:
        expected.append("result")
    assert [item.id for item in session.model_context_items()] == expected
    assert [event["response"]["status"] for event in events if event["type"] == "response.done"] == ["completed"]


@pytest.mark.asyncio
async def test_tool_call_keeps_original_position_when_placeholder_is_deleted(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    session = connection.session
    session.insert_item(_message_item("msg_1"))

    class _DeletePlaceholderParser(_ToolCallResponseParser):
        def parse_delta(self, *args: Any, **kwargs: Any) -> Any:
            session.insert_item(_message_item("msg_2"))
            active = session.active_response
            assert active is not None and active.item_id is not None
            session.remove_item(active.item_id)
            return super().parse_delta(*args, **kwargs)

    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_DeletePlaceholderParser()))
    await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])
    added = [event for event in _websocket_events(websocket) if event["type"] == "conversation.item.added"]
    assert len(added) == 1
    assert added[0]["previous_item_id"] == "msg_1"
    assert [item.id for item in session.model_context_items()] == ["msg_1", added[0]["item"]["id"], "msg_2"]


@pytest.mark.parametrize("prefix_id", ["excluded", "root"])
def test_generated_calls_stay_visible_without_reviving_a_hidden_prefix(prefix_id: str) -> None:
    session = AudioFullDuplexSessionState()
    session.insert_item(_message_item("later"))
    session.insert_item(_message_item(prefix_id), previous_item_id="root")
    session.commit_model_context_items(session.items[1:])
    session.remove_item("later")
    assert session.model_context_cursor_at_end

    def call(item_id: str) -> types.RealtimeConversationItemFunctionCall:
        return types.RealtimeConversationItemFunctionCall(
            id=item_id, type="function_call", name="get_time", call_id=f"call_{item_id}", arguments="{}"
        )

    assert session.insert_function_call(call("first"), None) == prefix_id
    assert not session.model_context_cursor_at_end
    assert session.insert_function_call(call("second"), "first") == "first"
    assert [item.id for item in session.model_context_items()] == ["first", "second"]

    session.remove_item(prefix_id)
    session.insert_item(_message_item(prefix_id))
    assert session.insert_function_call(call("third"), prefix_id) == prefix_id
    assert [item.id for item in session.model_context_items()] == ["first", "second", prefix_id, "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_pair", [False, True])
@pytest.mark.parametrize("retry_first", [True, False])
async def test_late_retry_cannot_answer_a_new_call_with_the_same_parser_id(monkeypatch, retry_first, delete_pair):
    class WeatherParser(_ToolCallResponseParser):
        def parse_delta(self, *args, **kwargs):
            delta = super().parse_delta(*args, **kwargs)
            delta.tool_calls[0].function.name = "get_weather"
            return delta

    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    session = connection.session

    async def generate(parser):
        monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(parser))
        await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])
        return [e for e in _websocket_events(websocket) if e["type"] == "response.function_call_arguments.done"][-1]

    weather = await generate(WeatherParser())
    answer = types.RealtimeConversationItemFunctionCallOutput(
        type="function_call_output", id="answer", call_id=weather["call_id"], output="rain"
    )
    session.insert_item(answer)
    if delete_pair:
        session.remove_item(weather["item_id"])
        session.remove_item("answer")

    clock = await generate(_ToolCallResponseParser())
    expected = ["12:00"] if delete_pair else ["rain", "12:00"]
    await _check_late_retry(connection, clock, answer, retry_first, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", ["deleted_call", "deleted_pair", "deleted_result", "inline"])
@pytest.mark.parametrize("retry_first", [True, False])
async def test_late_retry_of_import_cannot_answer_a_new_call(monkeypatch, prior, retry_first) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))
    weather = types.RealtimeConversationItemFunctionCall(
        type="function_call", id="weather", name="get_weather", arguments="{}", call_id="call_1"
    )
    answer = types.RealtimeConversationItemFunctionCallOutput(
        type="function_call_output", id="answer", call_id="call_1", output="rain"
    )

    if prior == "inline":

        async def generate(**kwargs):
            yield _text_output("", [1], finish_reason="stop")

        connection.engine.generate = generate
        await connection._handle_response_create(
            types.ResponseCreateEvent(
                type="response.create",
                response=types.RealtimeResponseCreateParams(input=[weather, answer], output_modalities=["text"]),
            )
        )
        assert connection._response_task is not None
        await connection._response_task
    else:
        items = {"deleted_call": [weather], "deleted_pair": [weather, answer], "deleted_result": [answer]}[prior]
        for item in items:
            await connection._handle_item_create(
                types.ConversationItemCreateEvent(type="conversation.item.create", item=item)
            )
        for item in items:
            await connection._handle_item_delete(
                types.ConversationItemDeleteEvent(type="conversation.item.delete", item_id=item.id)
            )
        await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])

    [clock] = [e for e in _websocket_events(websocket) if e["type"] == "response.function_call_arguments.done"]
    await _check_late_retry(connection, clock, answer, retry_first, ["12:00"])


async def _check_late_retry(connection, clock, answer, retry_first, expected):
    session = connection.session
    retry = answer.model_copy(update={"id": "retry"})
    fresh = answer.model_copy(update={"id": "fresh", "call_id": clock["call_id"], "output": "12:00"})
    for item in [retry, fresh] if retry_first else [fresh, retry]:
        session.insert_item(item)

    await connection._build_full_prompt(items=session.model_context_items())
    messages = connection.chat_handler.renderer.conversations[-1]
    assert [m["content"] for m in messages if m["role"] == "tool"] == expected
    assert clock["call_id"] != answer.call_id


def test_rejected_import_does_not_reserve_call_id() -> None:
    session = AudioFullDuplexSessionState()
    session.insert_item(_message_item("duplicate"))
    with pytest.raises(ValueError, match="already exists"):
        session.insert_item(
            types.RealtimeConversationItemFunctionCallOutput(
                type="function_call_output", id="duplicate", call_id="clock", output="12:00"
            )
        )
    assert session.new_function_call_id("clock") == "clock"


@pytest.mark.asyncio
async def test_rejected_inline_input_does_not_reserve_call_id() -> None:
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)
    output = types.RealtimeConversationItemFunctionCallOutput(
        type="function_call_output", call_id="clock", output="12:00"
    )
    await connection._handle_response_create(
        types.ResponseCreateEvent(type="response.create", response=types.RealtimeResponseCreateParams(input=[output]))
    )
    assert _websocket_events(websocket)[-1]["type"] == "error"
    assert connection.session.new_function_call_id("clock") == "clock"


def test_call_id_reservation_limit_switches_to_fresh_ids(monkeypatch) -> None:
    monkeypatch.setattr("vllm_omni.entrypoints.openai.realtime.session.MAX_HISTORY_BYTES", 1)
    session = AudioFullDuplexSessionState()
    assert session.new_function_call_id("weather") == "weather"
    assert session.new_function_call_id("weather") != "weather"
    assert session.new_function_call_id("clock") != "clock"


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", ["paired", "orphan", "truncated_pending"])
async def test_generated_call_avoids_ids_in_imported_history(monkeypatch, prior) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))
    stale = types.RealtimeConversationItemFunctionCallOutput(
        id="old", type="function_call_output", call_id="call_1", output="stale"
    )
    if prior != "orphan":
        connection.session.insert_item(
            types.RealtimeConversationItemFunctionCall(
                type="function_call", name="get_time", call_id="call_1", arguments="{}"
            )
        )
    if prior != "truncated_pending":
        connection.session.insert_item(stale)
    question = _message_item("question")
    connection.session.insert_item(question)
    if prior == "truncated_pending":
        connection.session.commit_model_context_items([question])
    await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])

    [call_id] = [
        e["call_id"] for e in _websocket_events(websocket) if e["type"] == "response.function_call_arguments.done"
    ]
    if prior == "paired":
        connection.session.insert_item(stale.model_copy(update={"id": "retry"}))
    elif prior == "truncated_pending":
        connection.session.insert_item(stale)
    connection.session.insert_item(stale.model_copy(update={"id": "new", "call_id": call_id, "output": "fresh"}))
    await connection._build_full_prompt(items=connection.session.model_context_items())
    messages = connection.chat_handler.renderer.conversations[-1]
    expected = ["stale", "fresh"] if prior == "paired" else ["fresh"]
    assert [m["content"] for m in messages if m["role"] == "tool"] == expected
    assert call_id != stale.call_id


@pytest.mark.asyncio
async def test_calls_sharing_a_parser_id_in_one_response_get_distinct_ids(monkeypatch) -> None:
    class RepeatingParser(_ToolCallResponseParser):
        def parse_delta(self, *args, **kwargs):
            delta = super().parse_delta(*args, **kwargs)
            delta.tool_calls.append(SimpleNamespace(index=1, id="call_1", function=delta.tool_calls[0].function))
            return delta

    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(RepeatingParser()))
    await _run_text_response(connection, [_text_output("", [1], finish_reason="stop")], prompt_token_ids=[7])
    ids = [
        event["call_id"]
        for event in _websocket_events(websocket)
        if event["type"] == "response.function_call_arguments.done"
    ]
    assert len(ids) == 2 and ids[0] == "call_1" and ids[1] != ids[0]
    assert [i.call_id for i in connection.session.items if i.type == "function_call"] == ids


@pytest.mark.asyncio
async def test_unmatched_outputs_stay_in_history_until_their_call_is_visible() -> None:
    connection = _make_run_connection(_FakeWebSocket())
    session = connection.session
    session.insert_item(_message_item("user"))
    for result in ("first", "duplicate"):
        await connection._handle_item_create(
            types.ConversationItemCreateEvent(
                type="conversation.item.create",
                item=types.RealtimeConversationItemFunctionCallOutput(
                    type="function_call_output", id=result, call_id="clock", output=result
                ),
            )
        )

    async def rendered_results():
        await connection._build_full_prompt(items=session.model_context_items())
        return [m["content"] for m in connection.chat_handler.renderer.conversations[-1] if m["role"] == "tool"]

    assert await rendered_results() == []
    assert [item.id for item in session.items] == ["user", "first", "duplicate"]
    call = types.RealtimeConversationItemFunctionCall(
        id="fc", type="function_call", name="get_time", call_id="clock", arguments="{}"
    )
    session.insert_function_call(call, "duplicate")
    assert await rendered_results() == ["first"]
    session.remove_item("fc")
    assert await rendered_results() == []


@pytest.mark.asyncio
async def test_imported_tool_results_match_once_per_call_in_the_selected_window() -> None:
    connection, renderer = _make_connection()

    def call(call_id):
        return types.RealtimeConversationItemFunctionCall(
            type="function_call", name="lookup", call_id=call_id, arguments="{}"
        )

    def result(call_id, output):
        return types.RealtimeConversationItemFunctionCallOutput(
            type="function_call_output", call_id=call_id, output=output
        )

    items = [
        call("a"),
        call("b"),
        result("b", "B"),
        result("a", "A"),
        result("a", "extra"),
        call("a"),
        result("a", "A2"),
    ]
    for item in items:
        connection.session.insert_item(item)
    for start, expected in [(0, [("b", "B"), ("a", "A"), ("a", "A2")]), (1, [("b", "B"), ("a", "A2")])]:
        await connection._build_full_prompt(items=connection.session.model_context_items()[start:])
        assert [
            (m["tool_call_id"], m["content"]) for m in renderer.conversations[-1] if m["role"] == "tool"
        ] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier_message", [False, True])
async def test_prompt_truncation_does_not_render_a_result_without_its_call(earlier_message) -> None:
    connection, renderer = _make_connection()
    if earlier_message:
        connection.session.insert_item(_message_item("older"))
    call = types.RealtimeConversationItemFunctionCall(type="function_call", name="lookup", call_id="x", arguments="{}")
    result = types.RealtimeConversationItemFunctionCallOutput(type="function_call_output", call_id="x", output="old")
    user = _message_item("latest")
    for item in (call, result, user):
        connection.session.insert_item(item)
    selected = await connection._truncate_prompt_items(connection._resolve_response(None))
    assert selected == [result, user]
    await connection._build_full_prompt(items=selected)
    assert [m["role"] for m in renderer.conversations[-1]] == ["user"]


@pytest.mark.asyncio
async def test_result_only_input_without_a_matching_call_returns_a_client_error() -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket)
    connection.session.insert_item(
        types.RealtimeConversationItemFunctionCallOutput(type="function_call_output", call_id="clock", output="12:00")
    )
    assert await _create_response(connection) == []
    assert renderer.conversations == []
    error = _websocket_events(websocket)[-1]["error"]
    assert error["type"] == "invalid_request_error"
    assert "No matching function call" in error["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("pair_tokens", [45, 90, 110])
async def test_truncation_search_reaches_the_call_before_a_result_only_suffix(pair_tokens) -> None:
    connection, renderer = _make_connection()
    renderer.token_counts = {3: 120, 2: pair_tokens}
    renderer.errors[0] = VLLMValidationError("Cannot render an empty conversation", parameter="messages")
    session = connection.session
    session.insert_item(_message_item("older"))
    session.insert_item(
        types.RealtimeConversationItemFunctionCall(type="function_call", name="lookup", call_id="x", arguments="{}")
    )
    session.insert_item(
        types.RealtimeConversationItemFunctionCallOutput(type="function_call_output", call_id="x", output="42")
    )
    selected = await connection._truncate_prompt_items(connection._resolve_response(None))
    assert selected == (session.items[1:] if pair_tokens <= connection.engine.model_config.max_model_len else None)
    assert renderer.message_counts == [3, 2]
    assert [m["role"] for m in renderer.conversations[-1]] == ["assistant", "tool"]


def test_early_tool_result_follows_its_call_even_with_a_live_predecessor() -> None:
    session = AudioFullDuplexSessionState()
    session.insert_item(_message_item("msg_1"))
    session.insert_item(
        types.RealtimeConversationItemFunctionCallOutput(
            id="result", type="function_call_output", call_id="call_1", output="12:00"
        ),
        previous_item_id="msg_1",
    )
    call = types.RealtimeConversationItemFunctionCall(
        id="fc", type="function_call", name="get_time", call_id="call_1", arguments="{}"
    )
    assert session.insert_function_call(call, "result") == "msg_1"
    session.insert_item(_message_item("msg_2"))
    assert session.insert_function_call(call.model_copy(update={"id": "fc_2"}), "deleted") == "msg_2"
    assert [item.id for item in session.model_context_items()] == ["msg_1", "fc", "result", "msg_2", "fc_2"]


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
@pytest.mark.parametrize(
    "scenario",
    [
        "during_created",
        "created_error",
        "before_start",
        "before_submit",
        "revoked",
        "finish_during_abort",
        "after_submit",
        "skip_cache",
        "submit_error",
    ],
)
async def test_invalidate_only_unsent_multimodal_items(scenario: str, monkeypatch: pytest.MonkeyPatch) -> None:
    websocket = _FakeWebSocket()
    connection, renderer = _make_connection(websocket=websocket, hf_config=SimpleNamespace())
    invalidated: list[str] = []
    reached = asyncio.Event()
    finish = asyncio.Event()
    signal: asyncio.Future[None] | None = None

    async def build_prompt(*, skip_mm_cache: bool = False, **_kwargs: Any) -> dict[str, Any]:
        if skip_mm_cache:
            return {"prompt_token_ids": [1]}
        return {
            "type": "multimodal",
            "skip_mm_cache": scenario == "skip_cache",
            "prompt_token_ids": [1],
            "mm_hashes": {"audio": ["old", "new_audio"], "image": ["new_image"]},
            "mm_kwargs": {"audio": [None, object()], "image": [object()]},
        }

    async def abort(_request_id: str) -> None:
        if scenario == "finish_during_abort":
            finish.set()
            await asyncio.sleep(0)
        if scenario == "revoked" and signal is not None and not signal.done():
            signal.set_result(None)

    async def generate(*, submitted: asyncio.Future[None] | None = None, **_kwargs: Any):
        nonlocal signal
        signal = submitted
        if scenario == "after_submit" and submitted is not None:
            submitted.set_result(None)
        reached.set()
        if scenario == "submit_error":
            raise RuntimeError("submission failed")
        await finish.wait()
        if scenario != "finish_during_abort":
            yield

    monkeypatch.setattr(renderer, "queue_mm_cache_invalidations", invalidated.extend, raising=False)
    connection._build_full_prompt = build_prompt
    connection.engine.abort = abort
    connection.engine.generate = generate
    connection.engine.default_sampling_params_list = []

    create = types.ResponseCreateEvent(type="response.create", event_id="evt_create")
    if scenario in {"during_created", "created_error"}:
        error = RuntimeError("send failed") if scenario == "created_error" else asyncio.CancelledError()

        async def fail_send(event: Any) -> None:
            assert event.type == "response.created"
            raise error

        monkeypatch.setattr(connection, "_send_event", fail_send)
        with pytest.raises(type(error)) as caught:
            await connection._handle_response_create(create)
        assert caught.value is error
        assert connection.session.active_response is None
        assert connection._response_task is None
    elif scenario == "submit_error":
        await connection._handle_response_create(create)
        assert connection._response_task is not None
        await asyncio.wait_for(connection._response_task, timeout=5)
        done = [e["response"]["status"] for e in _websocket_events(websocket) if e["type"] == "response.done"]
        assert done == ["failed"]
    else:
        await connection._handle_response_create(create)
        if scenario != "before_start":
            await asyncio.wait_for(reached.wait(), timeout=5)
        cancel = types.ResponseCancelEvent(type="response.cancel", event_id="evt_cancel")
        await connection._handle_response_cancel(cancel)

    assert reached.is_set() == (scenario not in {"during_created", "created_error", "before_start"})
    if scenario == "skip_cache":
        assert signal is None
    expected = [] if scenario in {"after_submit", "skip_cache"} else ["new_audio", "new_image"]
    if scenario == "finish_during_abort":
        assert connection._response_task is not None and connection._response_task.done()
    assert sorted(invalidated) == expected
    await asyncio.sleep(0)
    assert sorted(invalidated) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["revoked", "accepted", "cache_hit", "error"])
async def test_transcription_unsent_audio(scenario: str, monkeypatch: pytest.MonkeyPatch) -> None:
    connection, renderer = _make_connection(websocket=_FakeWebSocket(), hf_config=SimpleNamespace())
    invalidated: list[str] = []
    reached = asyncio.Event()
    signal: asyncio.Future[None] | None = None

    async def build_prompt(**_kwargs: Any) -> dict[str, Any]:
        return {
            "type": "multimodal",
            "prompt_token_ids": [1],
            "mm_hashes": {"audio": ["audio_hash"]},
            "mm_kwargs": {"audio": [None if scenario == "cache_hit" else object()]},
        }

    async def generate(*, submitted: asyncio.Future[None] | None = None, **_kwargs: Any):
        nonlocal signal
        signal = submitted
        if scenario == "accepted" and submitted is not None:
            submitted.set_result(None)
        reached.set()
        if scenario == "error":
            raise RuntimeError("submission failed")
        await asyncio.Event().wait()
        yield

    async def abort(_request_id: str) -> None:
        # Simulate late admission if disconnect failed to revoke the submit.
        if signal is not None and not signal.done():
            signal.set_result(None)

    monkeypatch.setattr(renderer, "queue_mm_cache_invalidations", invalidated.extend, raising=False)
    connection._build_full_prompt = build_prompt
    connection.engine.generate = generate
    connection.engine.abort = abort
    connection.engine.default_sampling_params_list = []
    item = _audio_item("item", b"\x00\x00")
    task = asyncio.create_task(connection._run_transcription(item, None, None))
    connection._transcription_task = task
    await asyncio.wait_for(reached.wait(), timeout=5)
    if scenario == "error":
        await asyncio.wait_for(task, timeout=5)
    await connection._cancel_active_transcription()
    assert (signal is None) == (scenario == "cache_hit")
    if scenario == "revoked":
        assert signal is not None and signal.cancelled()
    assert invalidated == (["audio_hash"] if scenario in {"revoked", "error"} else [])
    assert connection._active_transcription_request_id is None
    assert getattr(connection, "_transcription_submitted", None) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["transcription", "response"])
async def test_cancel_during_prompt_render_resends_audio(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    websocket = _ScriptedWebSocket([json.dumps({"type": "response.create"})])
    connection, renderer = _make_connection(websocket=websocket, hf_config=SimpleNamespace())
    invalidations: list[list[str]] = []
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    cleaned = asyncio.Event()
    cached = {"old"}
    payload = object()

    def render() -> dict[str, Any]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        audio = None if "audio" in cached else payload
        cached.add("audio")
        return {
            "type": "multimodal",
            "prompt_token_ids": [1],
            "mm_hashes": {"audio": ["old", "audio"]},
            "mm_kwargs": {"audio": [None, audio]},
        }

    async def build_prompt(*, skip_mm_cache: bool = False, **_kwargs: Any) -> dict[str, Any]:
        if skip_mm_cache:
            return {"prompt_token_ids": [1]}
        return await asyncio.to_thread(render)

    def invalidate(hashes: list[str]) -> None:
        invalidations.append(hashes)
        cached.difference_update(hashes)
        cleaned.set()

    monkeypatch.setattr(renderer, "queue_mm_cache_invalidations", invalidate, raising=False)
    connection._build_full_prompt = build_prompt
    item = _audio_item("item", b"\x00\x00")
    if path == "transcription":
        connection._transcription_task = asyncio.create_task(connection._run_transcription(item, None, None))
    else:
        connection.session.insert_item(item)
        host = asyncio.create_task(connection.handle_connection())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if path == "transcription":
            await asyncio.wait_for(connection._cancel_active_transcription(), timeout=2)
        else:
            host.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(host, timeout=2)
            assert connection.session.active_response is None
            assert "response.created" not in [event["type"] for event in _websocket_events(websocket)]
    finally:
        release.set()
    await asyncio.wait_for(cleaned.wait(), timeout=5)
    assert invalidations == [["audio"]]
    assert not connection._abandoned_renders
    assert cached == {"old"}
    assert (await build_prompt())["mm_kwargs"]["audio"] == [None, payload]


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
async def test_cancel_before_response_task_starts_still_emits_response_done() -> None:
    # #12987: response.cancel landing before the response task first runs
    # must still produce exactly one response.done with status cancelled.
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket)

    async def abort(_request_id: str) -> None:
        return None

    connection.engine.abort = abort
    history_before = list(connection.session.items)

    # Real response.create with explicit input; do not yield to the loop
    # afterwards, so the response task has not run yet when cancel lands.
    await connection._handle_response_create(
        types.ResponseCreateEvent(
            event_id="evt_create",
            type="response.create",
            response=types.RealtimeResponseCreateParams.model_validate(
                {
                    "output_modalities": ["text"],
                    "input": [
                        {
                            "id": "item_input",
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hello"}],
                        }
                    ],
                }
            ),
        )
    )
    assert connection.session.active_response is not None
    assert connection._active_resolved_response is not None
    response_id = connection.session.active_response.response_id

    await connection._handle_response_cancel(types.ResponseCancelEvent(type="response.cancel", event_id="evt_cancel"))

    events = _websocket_events(websocket)
    done_events = [event for event in events if event["type"] == "response.done"]
    assert len(done_events) == 1
    assert done_events[0]["response"]["id"] == response_id
    assert done_events[0]["response"]["status"] == "cancelled"
    assert connection.session.active_response is None
    assert connection._active_resolved_response is None
    assert connection.session.items == history_before

    # A subsequent response can still be created and complete normally.
    async def run_response(_response_id: str, _response: Any, _engine_input: dict[str, Any]) -> None:
        connection.session.active_response = None
        connection._active_resolved_response = None

    connection._run_response = run_response
    await connection._handle_response_create(
        types.ResponseCreateEvent(event_id="evt_create_2", type="response.create", response=None)
    )
    assert connection._response_task is not None
    await connection._response_task
    created = [event for event in _websocket_events(websocket) if event["type"] == "response.created"]
    assert len(created) == 2
    assert connection.session.active_response is None
    assert connection._active_resolved_response is None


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


@pytest.mark.asyncio
async def test_response_cancel_during_closing_keeps_the_finished_item() -> None:
    """#12880: a cancel landing while the closing events are still being sent
    must not tear the finished item out of the conversation.

    A websocket whose send blocks on the first closing event simulates the
    slow-client window; the cancel handler sees the response as closing and
    lets the remaining events finish, so response.done carries the full
    output and the item stays in the session.
    """

    class _SlowCloseWebSocket(_FakeWebSocket):
        def __init__(self) -> None:
            super().__init__()
            self.gate = asyncio.Event()

        async def send_text(self, message: str) -> None:
            data = json.loads(message)
            if data.get("type") == "response.output_text.done":
                await asyncio.wait_for(self.gate.wait(), timeout=30.0)
            await super().send_text(message)

    websocket = _SlowCloseWebSocket()
    connection = _make_run_connection(websocket)
    connection._response_task = asyncio.create_task(
        _run_text_response(connection, [_text_output("Hello world", [1], finish_reason="stop")], prompt_token_ids=[7])
    )

    # Let generation finish and the closing events reach the blocking send.
    await asyncio.sleep(0.2)
    active = connection.session.active_response
    assert active is not None and active.closing, "response should be in its closing phase"

    cancel_task = asyncio.create_task(
        connection._handle_response_cancel(
            types.ResponseCancelEvent(type="response.cancel", event_id=None, response_id=None)
        )
    )
    await asyncio.sleep(0.2)
    assert not connection._response_cancel_event.is_set()
    assert connection.session.active_response is active

    # The closing events complete: response.done carries the full output...
    websocket.gate.set()
    await asyncio.wait_for(connection._response_task, timeout=30.0)
    await asyncio.wait_for(cancel_task, timeout=30.0)
    events = _websocket_events(websocket)
    done = [event for event in events if event["type"] == "response.done"]
    assert [event["response"]["status"] for event in done] == ["completed"]
    assert done[0]["response"]["output"], done[0]["response"]
    # ...and the finished item stays in the conversation.
    assert [
        getattr(item, "id", None) for item in connection.session.items if getattr(item, "id", None) == active.item_id
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("end_during_abort", [False, True])
async def test_response_cancel_during_generation_still_cancels(end_during_abort: bool) -> None:
    """Cancellation must not interrupt response.done if the generator exits during abort."""
    started = asyncio.Event()
    finish = asyncio.Event()
    sending_done = asyncio.Event()
    release_done = asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await finish.wait()
        yield _text_output("last", [1], finish_reason="stop")

    class _GatedDoneSocket(_FakeWebSocket):
        async def send_text(self, message: str) -> None:
            if end_during_abort and json.loads(message)["type"] == "response.done":
                sending_done.set()
                await asyncio.wait_for(release_done.wait(), timeout=5.0)
            await super().send_text(message)

    async def abort(_request_id: str) -> None:
        if end_during_abort:
            finish.set()
            await asyncio.wait_for(sending_done.wait(), timeout=5.0)

    websocket = _GatedDoneSocket()
    connection = _make_run_connection(websocket)
    connection.engine.abort = abort
    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
        reasoning_effort=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    connection._response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )
    await asyncio.wait_for(started.wait(), timeout=30.0)
    assert not active.closing

    await connection._handle_response_cancel(
        types.ResponseCancelEvent(type="response.cancel", event_id=None, response_id=None)
    )
    if end_during_abort:
        assert sending_done.is_set()
        assert not connection._response_task.done()
    release_done.set()
    await asyncio.wait_for(connection._response_task, timeout=30.0)
    events = _websocket_events(websocket)
    done = [event for event in events if event["type"] == "response.done"]
    assert [event["response"]["status"] for event in done] == ["cancelled"]
    assert active.item_id in [getattr(item, "id", None) for item in connection.session.items]


@pytest.mark.asyncio
async def test_response_create_during_closing_waits_for_the_closing_task() -> None:
    """#13056 follow-up: a response.create landing while the closing events are
    still being sent must wait for them instead of replacing active_response
    mid-flight.

    Without the wait, the old task's _mark_terminal_response no longer
    matches (first response.done lost), its exit clears active_response from
    under the new response (second response never starts; later cancels hit
    response_cancel_not_active), and the new prompt is built before the
    finished item's content is committed.
    """

    class _SlowCloseWebSocket(_FakeWebSocket):
        def __init__(self) -> None:
            super().__init__()
            self.gate = asyncio.Event()

        async def send_text(self, message: str) -> None:
            data = json.loads(message)
            if data.get("type") == "response.output_text.done":
                await asyncio.wait_for(self.gate.wait(), timeout=30.0)
            await super().send_text(message)

    websocket = _SlowCloseWebSocket()
    connection = _make_run_connection(websocket)
    first_task = asyncio.create_task(
        _run_text_response(connection, [_text_output("Hello world", [1], finish_reason="stop")], prompt_token_ids=[7])
    )
    connection._response_task = first_task

    # Let generation finish and the closing events reach the blocking send.
    await asyncio.sleep(0.2)
    first_active = connection.session.active_response
    assert first_active is not None and first_active.closing, "response should be in its closing phase"

    # A new response.create lands inside the window; it must park on the
    # closing task instead of replacing active_response.
    connection.session.config.output_modalities = ["text"]
    second_prompts: list[Any] = []

    async def generate_second(**kwargs):
        second_prompts.append(kwargs.get("prompt_token_ids"))
        yield _text_output("Second reply", [2], finish_reason="stop")

    create_task = asyncio.create_task(
        connection._handle_response_create(
            types.ResponseCreateEvent(type="response.create", event_id="evt_create2", response=None)
        )
    )
    # While the create is parked, the old response must still be the active
    # one and no response.created may have been sent for the new response.
    await asyncio.sleep(0.2)
    assert connection.session.active_response is first_active
    assert not [event for event in _websocket_events(websocket) if event["type"] == "response.created"]
    connection.engine.generate = generate_second

    # The closing events complete; the create proceeds only afterwards.
    websocket.gate.set()
    await asyncio.wait_for(first_task, timeout=30.0)
    await asyncio.wait_for(create_task, timeout=30.0)
    assert connection._response_task is not first_task
    await asyncio.wait_for(connection._response_task, timeout=30.0)

    events = _websocket_events(websocket)
    done = [event for event in events if event["type"] == "response.done"]
    # Both responses get their terminal event, in order, with full output.
    assert [event["response"]["status"] for event in done] == ["completed", "completed"]
    assert done[0]["response"]["output"], done[0]["response"]
    assert done[1]["response"]["output"], done[1]["response"]
    assert len({event["response"]["id"] for event in done}) == 2
    # The finished item stays in the conversation and the session is clean.
    assert first_active.item_id in [getattr(item, "id", None) for item in connection.session.items]
    assert connection.session.active_response is None
    # The new response's prompt was built after the closing events, so it
    # contains the finished first reply.
    renderer_conversation = connection.chat_handler.renderer.conversations[-1]
    assert any("Hello world" in text for text in _prompt_texts(renderer_conversation)), renderer_conversation
    assert second_prompts, "the second response never generated"


class _GatedAcloseGen:
    def __init__(self, agen: Any, gate: asyncio.Event) -> None:
        self._agen = agen
        self.gate = gate
        # Set as soon as aclose() is entered, so the test can wait for
        # the task to be exactly in that window instead of sleeping.
        self.entered = asyncio.Event()

    def __aiter__(self):
        return self._agen.__aiter__()

    async def aclose(self) -> None:
        self.entered.set()
        await asyncio.wait_for(self.gate.wait(), timeout=30.0)
        await self._agen.aclose()


@pytest.mark.asyncio
async def test_early_tool_result_waits_for_closing_call(monkeypatch) -> None:
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    connection.chat_handler.parser_cls = SimpleNamespace(tool_parser_cls=object)
    monkeypatch.setattr(connection, "_build_response_parser", _stub_parser(_ToolCallResponseParser()))

    async def generate():
        yield _text_output("", [1], finish_reason="stop")

    gate = asyncio.Event()
    gen = _GatedAcloseGen(generate(), gate)
    connection.engine.generate = lambda **kwargs: gen if not gate.is_set() else generate()
    # Explicit input leaves no user message in the default history.
    response = _function_tool_response()
    response.input = [_message_item("question")]
    response.output_modalities = ["text"]
    await connection._handle_response_create(types.ResponseCreateEvent(type="response.create", response=response))
    first = connection._response_task
    assert first is not None
    await asyncio.wait_for(gen.entered.wait(), timeout=30.0)
    try:
        call = next(
            e["item"]
            for e in _websocket_events(websocket)
            if e["type"] == "response.output_item.added" and e["item"]["type"] == "function_call"
        )
        await connection._handle_item_create(
            types.ConversationItemCreateEvent(
                type="conversation.item.create",
                item=types.RealtimeConversationItemFunctionCallOutput(
                    type="function_call_output", call_id=call["call_id"], output="12:00"
                ),
            )
        )
        # Release cleanup on the next loop iteration, after the first preflight.
        asyncio.get_running_loop().call_soon(gate.set)
        await connection._handle_response_create(
            types.ResponseCreateEvent(
                type="response.create", response=types.RealtimeResponseCreateParams(output_modalities=["text"])
            )
        )
    finally:
        gate.set()
        await first

    assert not [e for e in _websocket_events(websocket) if e["type"] == "error"]
    assert connection._response_task is not None and connection._response_task is not first
    await connection._response_task
    messages = connection.chat_handler.renderer.conversations[-1]
    assert [m["role"] for m in messages] == ["assistant", "tool"]
    assert [tc["id"] for tc in messages[0]["tool_calls"]] == [call["call_id"]]
    assert messages[1] == {"role": "tool", "tool_call_id": call["call_id"], "content": "12:00"}


@pytest.mark.asyncio
async def test_response_cancel_during_generator_cleanup_keeps_the_finished_item() -> None:
    """A cancel landing while the response task is suspended in the generator's
    aclose() -- after the final delta was already sent -- must not tear the
    finished item out: the closing flag is set before the cleanup await, so the
    cancel waits for the closing events instead of cancelling the task."""
    gate = asyncio.Event()
    websocket = _FakeWebSocket()
    connection = _make_run_connection(websocket)
    wrapped: dict[str, Any] = {}
    generate_started = asyncio.Event()

    def generate(**kwargs):
        generate_started.set()

        async def _agen():
            yield _text_output("Hello world", [1], finish_reason="stop")

        wrapped["gen"] = _GatedAcloseGen(_agen(), gate)
        return wrapped["gen"]

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
        reasoning_effort=None,
    )
    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    connection._response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )

    # The final delta was sent; wait until the task is inside aclose().
    await asyncio.wait_for(generate_started.wait(), timeout=30.0)
    await asyncio.wait_for(wrapped["gen"].entered.wait(), timeout=30.0)
    assert connection.session.active_response is active
    assert active.closing, "the closing flag must be set before the generator cleanup await"

    # The cancel lands while the task is suspended in aclose().
    cancel_task = asyncio.create_task(
        connection._handle_response_cancel(
            types.ResponseCancelEvent(type="response.cancel", event_id=None, response_id=None)
        )
    )
    await asyncio.sleep(0.2)
    assert not connection._response_cancel_event.is_set()
    assert connection.session.active_response is active

    # Releasing the gate lets the closing events finish with the full output.
    gate.set()
    await asyncio.wait_for(connection._response_task, timeout=30.0)
    await asyncio.wait_for(cancel_task, timeout=30.0)
    events = _websocket_events(websocket)
    done = [event for event in events if event["type"] == "response.done"]
    assert [event["response"]["status"] for event in done] == ["completed"]
    assert done[0]["response"]["output"], done[0]["response"]
    assert active.item_id in [getattr(item, "id", None) for item in connection.session.items]


@pytest.mark.asyncio
async def test_stalled_closing_send_does_not_block_disconnect() -> None:
    """A closing send stuck on a client that stopped reading must not block
    the receive loop: the dispatcher's wait for the closing task is bounded, a
    replacement response.create is rejected without starting, and a queued
    disconnect still reaches cleanup, which cancels the stuck send."""

    class _GatedSendWebSocket(_ScriptedWebSocket):
        def __init__(self, incoming: list[str]) -> None:
            super().__init__(incoming)
            self.gate = asyncio.Event()
            self.parked = asyncio.Event()
            self.session_created = asyncio.Event()
            self.allow_receive = asyncio.Event()
            self.allow_disconnect = asyncio.Event()
            self._first_receive = True

        async def receive_text(self) -> str:
            if self.incoming:
                # Hold the replacement create back until the closing turn is
                # parked, so the dispatch lands exactly in the stuck window.
                if self._first_receive:
                    self._first_receive = False
                    await self.allow_receive.wait()
                return self.incoming.pop(0)
            await self.allow_disconnect.wait()
            raise WebSocketDisconnect()

        async def send_text(self, message: str) -> None:
            data = json.loads(message)
            if data.get("type") == "session.created":
                self.session_created.set()
            if data.get("type") == "response.output_text.done":
                self.parked.set()
                await asyncio.wait_for(self.gate.wait(), timeout=30.0)
            await super().send_text(message)

    websocket = _GatedSendWebSocket([json.dumps({"type": "response.create"})])
    connection = _make_run_connection(websocket)
    connection._closing_drain_timeout = 0.2
    generate_calls: list[Any] = []

    async def generate(**kwargs):
        generate_calls.append(kwargs)
        yield _text_output("Hello world", [1], finish_reason="stop")

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
        reasoning_effort=None,
    )

    # The receive loop starts first: the connection handshake completes
    # while the send lock is still free, then parks on the gated receive.
    connection_task = asyncio.create_task(connection.handle_connection())
    await asyncio.wait_for(websocket.session_created.wait(), timeout=30.0)

    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    connection._response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )

    # The closing events reach the gated send and park there.
    await asyncio.wait_for(websocket.parked.wait(), timeout=30.0)
    assert active.closing

    # A replacement create followed by a disconnect flow through the real
    # receive loop; the bounded wait rejects the create and lets the
    # disconnect in, so cleanup runs without the gate being released.
    websocket.allow_receive.set()
    websocket.allow_disconnect.set()
    await asyncio.wait_for(connection_task, timeout=30.0)

    assert not websocket.gate.is_set()
    assert not connection._connected
    assert connection._response_cancel_event.is_set()
    assert connection._response_task.done()
    # No second prompt reached the engine with incomplete history.
    assert len(generate_calls) == 1
    # The rejected create never announced a response of its own. Its
    # best-effort "still finishing" error may or may not be deliverable:
    # the client has disconnected by the time the stuck send's lock frees.
    assert not [event for event in _websocket_events(websocket) if event["type"] == "response.created"]


@pytest.mark.asyncio
async def test_response_cancel_during_stalled_closing_does_not_block_disconnect() -> None:
    """A response.cancel landing while a closing send is stuck must not park
    the receive loop: the cancel returns immediately (the turn finishes on
    its own), so a queued disconnect is read right away and its cleanup
    cancels the stuck send -- well before the closing drain timeout."""

    class _GatedSendWebSocket(_ScriptedWebSocket):
        def __init__(self, incoming: list[str]) -> None:
            super().__init__(incoming)
            self.gate = asyncio.Event()
            self.parked = asyncio.Event()
            self.session_created = asyncio.Event()
            self.allow_receive = asyncio.Event()
            self.allow_disconnect = asyncio.Event()
            self._first_receive = True

        async def receive_text(self) -> str:
            if self.incoming:
                if self._first_receive:
                    self._first_receive = False
                    await self.allow_receive.wait()
                return self.incoming.pop(0)
            await self.allow_disconnect.wait()
            raise WebSocketDisconnect()

        async def send_text(self, message: str) -> None:
            data = json.loads(message)
            if data.get("type") == "session.created":
                self.session_created.set()
            if data.get("type") == "response.output_text.done":
                self.parked.set()
                await asyncio.wait_for(self.gate.wait(), timeout=30.0)
            await super().send_text(message)

    websocket = _GatedSendWebSocket([json.dumps({"type": "response.cancel"})])
    connection = _make_run_connection(websocket)

    async def generate(**kwargs):
        yield _text_output("Hello world", [1], finish_reason="stop")

    connection.engine.generate = generate
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
        reasoning_effort=None,
    )

    # The receive loop starts first, completes the handshake, then parks on
    # the gated receive while the closing turn grabs the send lock.
    connection_task = asyncio.create_task(connection.handle_connection())
    await asyncio.wait_for(websocket.session_created.wait(), timeout=30.0)

    active = ActiveResponse(response_id="resp_test", request_id="req_test")
    connection.session.active_response = active
    connection._response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": [7]})
    )
    await asyncio.wait_for(websocket.parked.wait(), timeout=30.0)
    assert active.closing

    # response.cancel followed by a disconnect: the cancel dispatch must
    # return promptly, the disconnect is read, and cleanup tears the stuck
    # send down -- without releasing the gate and without ever waiting the
    # full closing drain timeout.
    websocket.allow_receive.set()
    websocket.allow_disconnect.set()
    await asyncio.wait_for(connection_task, timeout=5.0)

    assert not websocket.gate.is_set()
    assert not connection._connected
    assert connection._response_cancel_event.is_set()
    assert connection._response_task.done()
