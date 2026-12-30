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
async def test_cancel_during_closing_events_preserves_item() -> None:
    entering_closing = asyncio.Event()
    release_closing = asyncio.Event()
    abort_calls: list[str] = []

    class _PausedWebSocket(_FakeWebSocket):
        async def send_text(self, message: str) -> None:
            payload = json.loads(message)
            if payload.get("type") == "response.output_text.done":
                entering_closing.set()
                await release_closing.wait()
            await super().send_text(message)

    async def generate(**_kwargs: Any):
        yield _text_output("hello world", [1, 2], finish_reason="stop")

    async def abort(request_id: str) -> None:
        abort_calls.append(request_id)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
        abort=abort,
    )
    websocket = _PausedWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    connection._connected = True
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_close", request_id="req_close")
    connection.session.active_response = active
    response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": []})
    )
    connection._response_task = response_task

    await asyncio.wait_for(entering_closing.wait(), timeout=2.0)
    assert active.closing is True

    cancel_task = asyncio.create_task(connection._cancel_active_response())
    await asyncio.sleep(0)
    assert not response_task.done()

    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(cancel_task, timeout=2.0)
    await asyncio.sleep(0)
    assert not response_task.done()

    release_closing.set()
    await asyncio.wait_for(response_task, timeout=2.0)

    assert abort_calls == []
    events = _websocket_events(websocket)
    event_types = [event["type"] for event in events]
    assert "response.output_text.done" in event_types
    assert "response.output_item.done" in event_types
    assert "conversation.item.added" in event_types
    assert "conversation.item.done" in event_types
    assert sum(1 for event in events if event["type"] == "response.done") == 1
    done_event = events[-1]
    assert done_event["type"] == "response.done"
    assert len(done_event["response"]["output"]) == 1
    assert active.item_id is not None
    assert done_event["response"]["output"][0]["id"] == active.item_id
    assert connection.session.find_item_index(active.item_id) is not None


@pytest.mark.asyncio
async def test_cancel_during_closing_events_cancels_when_disconnected() -> None:
    entering_closing = asyncio.Event()
    never_release = asyncio.Event()
    abort_calls: list[str] = []

    class _StalledWebSocket(_FakeWebSocket):
        async def send_text(self, message: str) -> None:
            payload = json.loads(message)
            if payload.get("type") == "response.output_text.done":
                entering_closing.set()
                await never_release.wait()
            await super().send_text(message)

    async def generate(**_kwargs: Any):
        yield _text_output("hello world", [1, 2], finish_reason="stop")

    async def abort(request_id: str) -> None:
        abort_calls.append(request_id)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
        abort=abort,
    )
    websocket = _StalledWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_disc", request_id="req_disc")
    connection.session.active_response = active
    response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": []})
    )
    connection._response_task = response_task

    await asyncio.wait_for(entering_closing.wait(), timeout=2.0)
    assert active.closing is True

    connection._connected = False
    await asyncio.wait_for(connection._cancel_active_response(), timeout=2.0)
    assert abort_calls == ["req_disc"]
    assert response_task.done()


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
async def test_cancel_during_gen_aclose_preserves_item() -> None:
    """Cancel arriving while gen.aclose() suspends must wait cleanly and preserve the item."""
    aclose_started = asyncio.Event()
    release_aclose = asyncio.Event()
    abort_calls: list[str] = []

    class _SuspendingAcloseGen:
        def __init__(self) -> None:
            self._yielded = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._yielded:
                raise StopAsyncIteration
            self._yielded = True
            return SimpleNamespace(
                final_output_type="text",
                prompt_token_ids=None,
                outputs=[SimpleNamespace(text="hello", token_ids=[1, 2], finish_reason="stop")],
            )

        async def aclose(self) -> None:
            aclose_started.set()
            await release_aclose.wait()

    async def abort(request_id: str) -> None:
        abort_calls.append(request_id)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=lambda **_kwargs: _SuspendingAcloseGen(),
        abort=abort,
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    active = ActiveResponse(response_id="resp_aclose", request_id="req_aclose")
    connection.session.active_response = active
    response_task = asyncio.create_task(
        connection._run_response(active.response_id, response, {"prompt_token_ids": []})
    )
    connection._response_task = response_task

    await asyncio.wait_for(aclose_started.wait(), timeout=2.0)
    cancel_task = asyncio.create_task(
        connection._handle_response_cancel(
            types.ResponseCancelEvent(
                type="response.cancel",
                event_id="evt_cancel_aclose",
                response_id=active.response_id,
            )
        )
    )
    await asyncio.sleep(0)
    assert not cancel_task.done()
    assert abort_calls == []

    release_aclose.set()
    await asyncio.wait_for(asyncio.gather(cancel_task, response_task), timeout=2.0)

    assert abort_calls == []
    assert len(connection.session.items) == 1
    events = _websocket_events(websocket)
    assert any(event["type"] == "conversation.item.done" for event in events)
    assert any(event["type"] == "response.done" and event["response"]["status"] == "cancelled" for event in events)


@pytest.mark.asyncio
async def test_cancel_during_closing_events_timeout_does_not_hang_or_clobber_active_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stalled send_text during closing must time out without cancelling or clobbering newer turns."""
    monkeypatch.setattr(OpenAIFullDuplexConnection, "_CLOSING_CANCEL_WAIT_TIMEOUT_S", 0.05)
    stalled_send = asyncio.Event()
    release_send = asyncio.Event()
    abort_calls: list[str] = []

    websocket = _FakeWebSocket()
    orig_send_text = websocket.send_text

    async def stalled_send_text(data: str) -> None:
        payload = json.loads(data)
        if payload.get("type") == "conversation.item.done":
            stalled_send.set()
            await release_send.wait()
        await orig_send_text(data)

    monkeypatch.setattr(websocket, "send_text", stalled_send_text)

    async def generate(**_kwargs: Any):
        yield SimpleNamespace(
            final_output_type="text",
            prompt_token_ids=None,
            outputs=[SimpleNamespace(text="hello", token_ids=[1, 2], finish_reason="stop")],
        )

    async def abort(request_id: str) -> None:
        abort_calls.append(request_id)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
        abort=abort,
    )
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    response = _ResolvedResponse(
        input=[],
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    old_active = ActiveResponse(response_id="resp_stalled", request_id="req_stalled")
    connection.session.active_response = old_active
    response_task = asyncio.create_task(
        connection._run_response(old_active.response_id, response, {"prompt_token_ids": []})
    )
    connection._response_task = response_task

    await asyncio.wait_for(stalled_send.wait(), timeout=2.0)
    await asyncio.wait_for(
        connection._handle_response_cancel(
            types.ResponseCancelEvent(
                type="response.cancel",
                event_id="evt_cancel_stalled",
                response_id=old_active.response_id,
            )
        ),
        timeout=1.0,
    )

    assert abort_calls == []
    assert not response_task.done()

    newer_active = ActiveResponse(response_id="resp_newer", request_id="req_newer")
    connection.session.active_response = newer_active
    release_send.set()
    await asyncio.wait_for(response_task, timeout=2.0)

    assert connection.session.active_response is newer_active
    assert len(connection.session.items) == 1
    events = _websocket_events(websocket)
    assert any(event["type"] == "conversation.item.done" for event in events)
    assert any(
        event["type"] == "response.done" and event["response"]["id"] == old_active.response_id for event in events
    )


@pytest.mark.asyncio
async def test_replacement_response_create_during_closing_timeout_preserves_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second response.create must not rebuild history before a stalled closing turn commits."""
    monkeypatch.setattr(OpenAIFullDuplexConnection, "_CLOSING_CANCEL_WAIT_TIMEOUT_S", 0.05)
    stalled_send = asyncio.Event()
    release_send = asyncio.Event()
    abort_calls: list[str] = []
    submitted_conversations: list[list[dict[str, Any]]] = []

    websocket = _FakeWebSocket()
    orig_send_text = websocket.send_text

    async def stalled_send_text(data: str) -> None:
        payload = json.loads(data)
        if payload.get("type") == "response.output_text.done":
            stalled_send.set()
            await release_send.wait()
        await orig_send_text(data)

    monkeypatch.setattr(websocket, "send_text", stalled_send_text)

    async def generate(**_kwargs: Any):
        yield SimpleNamespace(
            final_output_type="text",
            prompt_token_ids=None,
            outputs=[SimpleNamespace(text="completed assistant turn", token_ids=[1, 2], finish_reason="stop")],
        )

    async def abort(request_id: str) -> None:
        abort_calls.append(request_id)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=generate,
        abort=abort,
    )
    connection, renderer = _make_connection(websocket=websocket, engine=engine)
    connection.session.insert_item(_message_item("user_1", "first user message"))
    response = _ResolvedResponse(
        input=None,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    old_active = ActiveResponse(response_id="resp_stalled", request_id="req_stalled")
    connection.session.active_response = old_active
    old_task = asyncio.create_task(connection._run_response(old_active.response_id, response, {"prompt_token_ids": []}))
    connection._response_task = old_task

    await asyncio.wait_for(stalled_send.wait(), timeout=2.0)

    # First replacement attempt times out while old_task holds _send_lock on output_text.done.
    await asyncio.wait_for(
        connection._handle_response_create(SimpleNamespace(event_id="evt_replace_1", response=None)),
        timeout=1.0,
    )

    assert abort_calls == []
    assert not old_task.done()
    assert connection.session.active_response is old_active
    assert connection._response_task is old_task

    # Let the stalled closing response finish and commit its assistant message.
    release_send.set()
    await asyncio.wait_for(old_task, timeout=2.0)
    assert connection.session.active_response is None
    assert any(item.role == "assistant" for item in connection.session.items)

    # Retrying response.create with default input now includes the committed assistant turn.
    async def capture_run(_response_id: str, _response: Any, _engine_input: dict[str, Any]) -> None:
        submitted_conversations.append(renderer.conversations[-1])
        connection.session.active_response = None

    connection._run_response = capture_run
    await connection._handle_response_create(SimpleNamespace(event_id="evt_replace_2", response=None))
    assert connection._response_task is not None
    await asyncio.wait_for(connection._response_task, timeout=2.0)

    assert len(submitted_conversations) == 1
    assert _prompt_texts(submitted_conversations[0]) == [
        "first user message",
        "completed assistant turn",
    ]


@pytest.mark.asyncio
async def test_replacement_response_create_during_aclose_timeout_emits_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When gen.aclose() times out without holding _send_lock, reject replacement with an error event."""
    monkeypatch.setattr(OpenAIFullDuplexConnection, "_CLOSING_CANCEL_WAIT_TIMEOUT_S", 0.05)
    aclose_started = asyncio.Event()
    release_aclose = asyncio.Event()

    class _StallingAcloseGen:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def aclose(self) -> None:
            aclose_started.set()
            await release_aclose.wait()

    engine = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=100, multimodal_config=None),
        default_sampling_params_list=[],
        generate=lambda **_kwargs: _StallingAcloseGen(),
        abort=lambda _rid: asyncio.sleep(0),
    )
    websocket = _FakeWebSocket()
    connection, _ = _make_connection(websocket=websocket, engine=engine)
    connection.session.insert_item(_message_item("user_1", "hello"))
    response = _ResolvedResponse(
        input=None,
        instructions=None,
        modalities=["text"],
        max_output_tokens="inf",
        tools=None,
        tool_choice="none",
        metadata=None,
    )
    old_active = ActiveResponse(response_id="resp_aclose_stalled", request_id="req_aclose_stalled")
    connection.session.active_response = old_active
    old_task = asyncio.create_task(connection._run_response(old_active.response_id, response, {"prompt_token_ids": []}))
    connection._response_task = old_task

    await asyncio.wait_for(aclose_started.wait(), timeout=2.0)
    await asyncio.wait_for(
        connection._handle_response_create(SimpleNamespace(event_id="evt_replace_aclose", response=None)),
        timeout=1.0,
    )

    assert not old_task.done()
    assert connection.session.active_response is old_active
    errors = [event for event in _websocket_events(websocket) if event["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == "conversation_already_has_active_response"
    assert errors[0]["error"]["event_id"] == "evt_replace_aclose"

    release_aclose.set()
    await asyncio.wait_for(old_task, timeout=2.0)
