# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for merging audio final outputs into text choices.

Covers #7376: a non-streaming chat request with
``modalities=["text", "audio"]`` used to return two choices with duplicate
``index=0`` — one carrying the text and one carrying the audio — so clients
reading ``choices[0]`` silently lost the audio.
"""

from __future__ import annotations

import json

import pytest
import torch
from openai.types.chat.chat_completion_audio import ChatCompletionAudio as OpenAIChatCompletionAudio
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo

from tests.helpers.serving_chat import (
    build_serving_chat,
    collect_stream,
    make_request,
    make_text_omni_output,
    mock_audio_choices,
    parse_sse_chunks,
)
from vllm_omni.entrypoints.openai.protocol.audio import AudioChunkMetadata
from vllm_omni.entrypoints.openai.protocol.chat_completion import (
    OmniChatCompletionResponse,
    OmniChatCompletionResponseChoice,
)
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
@pytest.mark.parametrize(
    "modalities", [("audio", "text"), ("text", "audio"), ("text",)], ids=["audio-first", "audio-last", "missing-audio"]
)
async def test_stream_preserves_text_termination_until_last_modality(mocker, finish_reason, modalities):
    serving = build_serving_chat()
    request = make_request(modalities=["text", "audio"], n=2)

    async def results():
        for modality in modalities:
            for index in range(2):
                reason = finish_reason if modality == "text" and index == 0 else "stop"
                output = make_text_omni_output(text="Hello", finish_reason=reason, index=index)
                output.final_output_type = modality
                yield output

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=mocker.Mock(),
            request_metadata=mocker.Mock(),
        )
    )
    chunks = parse_sse_chunks(lines)
    assert not any("error" in chunk for chunk in chunks)
    reasons = [
        (choice["index"], choice["finish_reason"])
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ]
    assert reasons == [(0, finish_reason), (1, "stop")]
    assert lines[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_first", [True, False])
@pytest.mark.parametrize(
    ("skipped", "text_index", "tool_call"),
    [(True, 0, True), (False, 0, True), (False, 0, False), (True, None, False), (True, 1, False)],
)
async def test_full_response_skipped_audio(mocker, audio_first, skipped, text_index, tool_call):
    serving = build_serving_chat()
    del serving._create_audio_choice  # Exercise the real audio path instead of the shared test stub.
    request = make_request(modalities=["audio"] if text_index is None else ["text", "audio"], stream=False)
    audio = make_text_omni_output(text="", token_ids=[], finish_reason="stop")
    audio.final_output_type = "audio"
    if skipped:
        audio.outputs[0].multimodal_output = {"skip_generation": True}
    text = make_text_omni_output(text="hello", finish_reason="stop", index=text_index or 0)
    if tool_call:
        request.tool_choice = ChatCompletionNamedToolChoiceParam.model_validate(
            {"type": "function", "function": {"name": "calculator"}}
        )
        text.outputs[0].text = '{"expression":"66*10"}'

    async def results():
        if audio_first:
            yield audio
        if text_index is not None:
            yield text
        if not audio_first:
            yield audio

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], mocker.Mock(), mocker.Mock()
    )
    if not skipped or text_index != 0:
        assert isinstance(response, ErrorResponse)
        assert "no audio was produced" in response.error.message
        return
    assert isinstance(response, OmniChatCompletionResponse)
    [choice] = response.choices
    assert choice.index == 0 and choice.message.audio is None
    [call] = choice.message.tool_calls
    assert call.function.name == "calculator"
    assert json.loads(call.function.arguments) == {"expression": "66*10"}


@pytest.mark.asyncio
async def test_full_response_skips_only_matching_audio_index(mocker):
    serving = build_serving_chat()
    del serving._create_audio_choice
    request = make_request(modalities=["text", "audio"], n=2, stream=False)
    audio = make_text_omni_output(text="", token_ids=[], finish_reason="stop")
    audio.final_output_type = "audio"
    audio.outputs[0].multimodal_output = {"skip_generation": True}
    spoken = make_text_omni_output(text="", token_ids=[], finish_reason="stop", index=1).outputs[0]
    spoken.multimodal_output = {"audio": torch.ones(240)}
    audio.outputs.append(spoken)

    async def results():
        yield audio
        for index in (0, 1):
            yield make_text_omni_output(text="hello", finish_reason="stop", index=index)

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], mocker.Mock(), mocker.Mock()
    )
    assert isinstance(response, OmniChatCompletionResponse)
    silent, audible = response.choices
    assert silent.index == 0 and silent.message.audio is None
    assert audible.index == 1 and audible.message.audio.data


def _audio_only_output(finish_reason: str, audio_reason: str = "stop") -> OmniRequestOutput:
    output = make_text_omni_output(text="", token_ids=[], finish_reason=audio_reason)
    output.final_output_type = "audio"
    output.outputs[0].multimodal_output = {"audio": torch.ones(240)}
    output.metrics = {
        "stage_metrics": {
            "0": {"num_tokens_in": 30, "num_tokens_out": 16, "finish_reason": finish_reason},
            "1": {"num_tokens_in": 0, "num_tokens_out": 353, "finish_reason": audio_reason},
        }
    }
    return output


def _bypassed_audio_only_output() -> OmniRequestOutput:
    output = _audio_only_output("length")
    output.metrics = {
        "stage_metrics": {
            "1": {"num_tokens_in": 30, "num_tokens_out": 16, "finish_reason": "length"},
            "2": {"num_tokens_in": 0, "num_tokens_out": 353, "finish_reason": "stop"},
        }
    }
    return output


def _audio_only_n2_output() -> OmniRequestOutput:
    output = _audio_only_output("length")
    second = make_text_omni_output(text="", token_ids=[], finish_reason="stop", index=1).outputs[0]
    second.multimodal_output = {"audio": torch.ones(240)}
    output.outputs.append(second)
    return output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_reason", "audio_reason", "expected"),
    [
        ("length", "stop", "length"),
        ("stop", "stop", "stop"),
        ("length", "abort", "abort"),
        ("stop", "abort", "abort"),
        ("stop", "length", "length"),
    ],
)
async def test_full_audio_only_response_uses_stage0_usage_and_finish_reason(
    mocker, entry_reason, audio_reason, expected
):
    serving = build_serving_chat()
    serving.enable_prompt_tokens_details = True
    del serving._create_audio_choice
    request = make_request(modalities=["audio"], stream=False)
    output = _audio_only_output(entry_reason, audio_reason)

    async def results():
        yield output

    response = await serving.chat_completion_full_generator(
        request,
        results(),
        "test-req",
        "test-model",
        [],
        mocker.Mock(),
        mocker.Mock(),
        mm_token_counts={"image": 7},
    )

    assert isinstance(response, OmniChatCompletionResponse)
    assert response.usage.prompt_tokens == 30
    assert response.usage.completion_tokens == 16
    assert response.usage.total_tokens == 46
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.multimodal_tokens == {"image": 7}
    assert response.choices[0].finish_reason == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry_reason", "audio_reason", "expected"),
    [
        ("length", "stop", "length"),
        ("stop", "stop", "stop"),
        ("length", "abort", "abort"),
        ("stop", "abort", "abort"),
        ("stop", "length", "length"),
    ],
)
async def test_stream_audio_only_response_uses_stage0_usage_and_finish_reason(
    mocker, entry_reason, audio_reason, expected
):
    serving = build_serving_chat()
    del serving._create_audio_choice
    request = make_request(modalities=["audio"], stream=True, include_usage=True)
    output = _audio_only_output(entry_reason, audio_reason)

    async def results():
        yield output

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=object(),
            request_metadata=mocker.Mock(),
        )
    )
    chunks = parse_sse_chunks(lines)
    finishes = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ]
    assert finishes == [expected]
    usage = next(chunk["usage"] for chunk in reversed(chunks) if not chunk.get("choices"))
    assert usage["prompt_tokens"] == 30
    assert usage["completion_tokens"] == 16
    assert usage["total_tokens"] == 46
    assert all("usage" not in chunk for chunk in chunks if chunk.get("choices"))


@pytest.mark.asyncio
async def test_stream_audio_only_omits_usage_without_usage_option(mocker):
    serving = build_serving_chat()
    request = make_request(modalities=["audio"], stream=True, include_usage=False)
    output = _audio_only_output("stop")

    async def results():
        yield output

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=object(),
            request_metadata=mocker.Mock(),
        )
    )

    chunks = parse_sse_chunks(lines)
    assert chunks
    assert all("usage" not in chunk for chunk in chunks)


@pytest.mark.asyncio
async def test_stream_audio_only_continuous_usage_and_middleware_totals(mocker):
    serving = build_serving_chat()

    def audio_choices(omni_res, role, request, stream=False, wav_header_sent=None):
        choices = mock_audio_choices(index=omni_res.outputs[0].index, role=role)
        if not omni_res.finished:
            choices[0].finish_reason = None
        return choices, set()

    serving._create_audio_choice.side_effect = audio_choices
    request = make_request(modalities=["audio"], stream=True, include_usage=True)
    request.stream_options.continuous_usage_stats = True
    request_metadata = mocker.Mock()
    first = _audio_only_output("stop")
    first.finished = False
    first.metrics = {}
    output = _audio_only_output("length")

    async def results():
        yield first
        yield output

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=object(),
            request_metadata=request_metadata,
        )
    )
    chunks = parse_sse_chunks(lines)
    content_chunks = [chunk for chunk in chunks if chunk.get("choices")]
    assert "usage" not in content_chunks[0]
    assert content_chunks[1]["usage"] == {"prompt_tokens": 30, "completion_tokens": 16, "total_tokens": 46}
    final_usage = next(chunk["usage"] for chunk in reversed(chunks) if not chunk.get("choices"))
    assert final_usage == {"prompt_tokens": 30, "completion_tokens": 16, "total_tokens": 46}
    middleware_usage = request_metadata.final_usage_info
    assert (
        middleware_usage.prompt_tokens,
        middleware_usage.completion_tokens,
        middleware_usage.total_tokens,
    ) == (30, 16, 46)


@pytest.mark.asyncio
async def test_full_audio_only_response_uses_bypassed_entry_stage_usage(mocker):
    serving = build_serving_chat()
    del serving._create_audio_choice
    request = make_request(modalities=["audio"], stream=False)
    output = _bypassed_audio_only_output()

    async def results():
        yield output

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], mocker.Mock(), mocker.Mock()
    )

    assert isinstance(response, OmniChatCompletionResponse)
    assert response.choices[0].finish_reason == "length"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (30, 16, 46)


@pytest.mark.asyncio
async def test_stream_audio_only_response_uses_bypassed_entry_stage_usage(mocker):
    serving = build_serving_chat()
    request = make_request(modalities=["audio"], stream=True, include_usage=True)
    output = _bypassed_audio_only_output()

    async def results():
        yield output

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=object(),
            request_metadata=mocker.Mock(),
        )
    )
    chunks = parse_sse_chunks(lines)
    finishes = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ]
    assert finishes == ["length"]
    usage = next(chunk["usage"] for chunk in reversed(chunks) if not chunk.get("choices"))
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (30, 16, 46)


@pytest.mark.asyncio
async def test_full_audio_only_n_gt_1_keeps_existing_usage_and_finish_reason(mocker):
    serving = build_serving_chat()
    del serving._create_audio_choice
    request = make_request(modalities=["audio"], n=2, stream=False)
    output = _audio_only_n2_output()

    async def results():
        yield output

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], mocker.Mock(), mocker.Mock()
    )

    assert isinstance(response, OmniChatCompletionResponse)
    assert [choice.finish_reason for choice in response.choices] == ["stop", "stop"]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("continuous", [False, True])
async def test_stream_audio_only_n_gt_1_keeps_existing_usage_and_finish_reason(mocker, continuous):
    serving = build_serving_chat()
    serving._create_audio_choice.side_effect = lambda omni_res, role, request, stream=False, wav_header_sent=None: (
        [mock_audio_choices(index=output.index, role=role)[0] for output in omni_res.outputs],
        set(),
    )
    request = make_request(modalities=["audio"], n=2, stream=True, include_usage=True)
    if continuous:
        request.stream_options.continuous_usage_stats = True
    output = _audio_only_n2_output()

    async def results():
        yield output

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=object(),
            request_metadata=mocker.Mock(),
        )
    )
    chunks = parse_sse_chunks(lines)
    finishes = [
        (choice["index"], choice["finish_reason"])
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ]
    assert finishes == [(0, "stop"), (1, "stop")]
    audio_chunks = [chunk for chunk in chunks if chunk.get("choices")]
    assert audio_chunks and all(
        chunk["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0} for chunk in audio_chunks
    )
    usage = next(chunk["usage"] for chunk in reversed(chunks) if not chunk.get("choices"))
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("continuous", [False, True])
async def test_stream_text_audio_preserves_legacy_audio_chunk_usage(mocker, continuous):
    serving = build_serving_chat()
    request = make_request(modalities=["text", "audio"], stream=True, include_usage=continuous)
    if continuous:
        request.stream_options.continuous_usage_stats = True
    text = make_text_omni_output(text="hello", finish_reason="stop")
    audio = _audio_only_output("stop")

    async def results():
        yield text
        yield audio

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=object(),
            request_metadata=mocker.Mock(),
        )
    )
    chunks = parse_sse_chunks(lines)
    audio_chunks = [chunk for chunk in chunks if chunk.get("modality") == "audio" and chunk.get("choices")]
    assert audio_chunks and all(
        chunk["usage"] == {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3} for chunk in audio_chunks
    )


def _text_choice(index: int, content: str) -> ChatCompletionResponseChoice:
    return ChatCompletionResponseChoice(
        index=index,
        message=ChatMessage(role="assistant", content=content),
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )


def _audio_choice(index: int, data: str = "Zm9v") -> OmniChatCompletionResponseChoice:
    return OmniChatCompletionResponseChoice(
        index=index,
        message=ChatMessage(
            role="assistant",
            audio=OpenAIChatCompletionAudio(id=f"audio-{index}", data=data, expires_at=0, transcript=""),
        ),
        audio_metadata=AudioChunkMetadata(format="wav", sample_rate_hz=24000, frame_count=17, channels=1),
        logprobs=None,
        finish_reason="stop",
        stop_reason=None,
    )


@pytest.fixture
def serving_chat():
    return object.__new__(OmniOpenAIServingChat)


class TestMergeAudioChoices:
    def test_text_and_audio_merge_into_single_choice(self, serving_chat):
        merged = serving_chat._merge_audio_choices([_text_choice(0, "hello")], [_audio_choice(0)])

        assert len(merged) == 1
        assert merged[0].index == 0
        assert merged[0].message.content == "hello"
        assert merged[0].message.audio is not None
        assert merged[0].message.audio.data == "Zm9v"
        assert isinstance(merged[0], OmniChatCompletionResponseChoice)
        assert merged[0].audio_metadata is not None
        assert merged[0].audio_metadata.format == "wav"

    def test_no_duplicate_indexes_in_serialized_response(self, serving_chat):
        """The exact #7376 symptom: two choices with index=0 in one response."""
        merged = serving_chat._merge_audio_choices([_text_choice(0, "hello")], [_audio_choice(0)])

        response = OmniChatCompletionResponse(
            id="chatcmpl-7376",
            created=0,
            model="test-model",
            choices=merged,
            usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )
        serialized = json.loads(response.model_dump_json())
        indexes = [c["index"] for c in serialized["choices"]]
        assert indexes == [0]
        assert serialized["choices"][0]["message"]["content"] == "hello"
        assert serialized["choices"][0]["message"]["audio"]["data"] == "Zm9v"
        assert serialized["choices"][0]["audio_metadata"]["format"] == "wav"

    def test_audio_only_request_keeps_standalone_choice(self, serving_chat):
        merged = serving_chat._merge_audio_choices([], [_audio_choice(0)])

        assert len(merged) == 1
        assert merged[0].message.audio is not None
        assert merged[0].message.content is None

    def test_n_gt_1_merges_by_index(self, serving_chat):
        text_choices = [_text_choice(0, "first"), _text_choice(1, "second")]
        audio_choices = [_audio_choice(0, "AAAA"), _audio_choice(1, "BBBB")]

        merged = serving_chat._merge_audio_choices(text_choices, audio_choices)

        assert len(merged) == 2
        assert [c.index for c in merged] == [0, 1]
        assert merged[0].message.content == "first"
        assert merged[0].message.audio.data == "AAAA"
        assert merged[1].message.content == "second"
        assert merged[1].message.audio.data == "BBBB"

    def test_audio_without_matching_text_choice_is_appended(self, serving_chat):
        # n=1 text but the audio stage reported a second index (defensive):
        # the unmatched audio choice must not be dropped.
        merged = serving_chat._merge_audio_choices([_text_choice(0, "only")], [_audio_choice(1)])

        assert len(merged) == 2
        assert merged[0].message.audio is None
        assert merged[1].message.audio is not None

    def test_text_choice_fields_survive_merge(self, serving_chat):
        text = ChatCompletionResponseChoice(
            index=0,
            message=ChatMessage(role="assistant", content="kept"),
            logprobs=None,
            finish_reason="length",
            stop_reason="max_tokens",
        )

        merged = serving_chat._merge_audio_choices([text], [_audio_choice(0)])

        assert merged[0].finish_reason == "length"
        assert merged[0].stop_reason == "max_tokens"
        assert merged[0].message.content == "kept"
