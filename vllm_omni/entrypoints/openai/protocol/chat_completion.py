# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Annotated, Any, Literal

from openai.types.chat import ChatCompletionContentPartInputAudioParam
from openai.types.responses import ResponseInputTextParam
from pydantic import Field, SerializeAsAny, TypeAdapter, field_validator
from typing_extensions import NotRequired, TypedDict
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

from vllm_omni.entrypoints.openai.protocol.audio import AudioChunkMetadata


class _AudioMessage(TypedDict):
    role: Literal["user"]
    type: NotRequired[Literal["message"]]
    content: list[ResponseInputTextParam | ChatCompletionContentPartInputAudioParam]


_audio_message = TypeAdapter(_AudioMessage)


class SherryResponsesRequest(ResponsesRequest):
    """Allow inline audio in user messages without changing tool and history validation."""

    @field_validator("input", mode="wrap")
    @classmethod
    def validate_audio_input(cls, value, handler):
        if not isinstance(value, list):
            return handler(value)
        messages = {}
        for i, item in enumerate(value):
            parts = item.get("content") if isinstance(item, dict) else None
            if isinstance(parts, list) and any(isinstance(p, dict) and p.get("type") == "input_audio" for p in parts):
                messages[i] = _audio_message.validate_python(item)
        if not messages:
            return handler(value)
        # The SDK's Responses union does not include input_audio. Keep all
        # other items on the original validation path and preserve their order.
        others = iter(handler([item for i, item in enumerate(value) if i not in messages]))
        return [messages[i] if i in messages else next(others) for i in range(len(value))]


class OmniChatCompletionRequest(ChatCompletionRequest):
    output_compression: Annotated[int, Field(strict=True, ge=0, le=100)] | None = Field(
        default=None,
        description="PNG compression setting for generated images. Omit to use Pillow's default. "
        "100 requests uncompressed PNG.",
    )


class OmniChatCompletionResponseStreamChoice(ChatCompletionResponseStreamChoice):
    audio_metadata: AudioChunkMetadata | None = None


class OmniChatCompletionResponseChoice(ChatCompletionResponseChoice):
    audio_metadata: AudioChunkMetadata | None = None


class OmniChatCompletionStreamResponse(ChatCompletionStreamResponse):
    choices: list[SerializeAsAny[ChatCompletionResponseStreamChoice]]
    modality: str | None = "text"
    metrics: dict[str, Any] | None = None


class OmniChatCompletionResponse(ChatCompletionResponse):
    choices: list[SerializeAsAny[ChatCompletionResponseChoice]]
    metrics: dict[str, Any] | None = None
