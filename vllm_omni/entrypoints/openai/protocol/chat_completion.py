# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Annotated, Any

from pydantic import Field, SerializeAsAny
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
)

from vllm_omni.entrypoints.openai.protocol.audio import AudioChunkMetadata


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
    sample_rate_hz: int | None = None
    metrics: dict[str, Any] | None = None


class OmniChatCompletionResponse(ChatCompletionResponse):
    choices: list[SerializeAsAny[ChatCompletionResponseChoice]]
    metrics: dict[str, Any] | None = None
