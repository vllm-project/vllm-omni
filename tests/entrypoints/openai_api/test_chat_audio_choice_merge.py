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
    parse_sse_chunks,
)
from vllm_omni.entrypoints.openai.protocol.audio import AudioChunkMetadata
from vllm_omni.entrypoints.openai.protocol.chat_completion import (
    OmniChatCompletionResponse,
    OmniChatCompletionResponseChoice,
)
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_responses_preserves_request_stats_and_omits_stage_metrics(mocker):
    from vllm_omni.entrypoints.openai.api_server import _ResponsesEngine

    first = make_text_omni_output()
    first.metrics = {"stage": 1}
    second = make_text_omni_output()
    second.metrics = mocker.Mock(last_token_ts=12.0)

    async def outputs():
        yield first
        yield second

    engine = _ResponsesEngine(mocker.Mock(generate=outputs))
    one, two = [result async for result in engine.generate()]
    assert one.metrics is None and first.metrics == {"stage": 1}
    assert two.metrics.last_token_ts == 12.0


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_first", [False, True])
async def test_sherry_full_call_has_no_audio_but_preserves_missing_audio_errors(mocker, audio_first):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tool_parsers import ToolParserManager

    serving = build_serving_chat(enable_auto_tools=True)
    serving.model_config.hf_config.model_type = "sherry_omni"
    serving.parser_cls = mocker.Mock(tool_parser_cls=ToolParserManager.get_tool_parser("qwen3_xml"))
    serving._create_audio_choice = OmniOpenAIServingChat._create_audio_choice.__get__(serving)
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "¿Qué tiempo hace en Madrid?"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        tool_choice="auto",
        modalities=["text", "audio"],
    )

    async def results(text, skipped):
        answer = make_text_omni_output(text=text, finish_reason="stop")
        audio = make_text_omni_output(text="", finish_reason="stop")
        audio.final_output_type = "audio"
        if skipped:
            audio.outputs[0].multimodal_output = {"skip_generation": True}
        for result in [audio, answer] if audio_first else [answer, audio]:
            yield result

    async def complete(text, skipped=False):
        return await serving.chat_completion_full_generator(
            request, results(text, skipped), "test-req", "test-model", [], mocker.MagicMock(), mocker.Mock()
        )

    call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    response = await complete(call, skipped=True)
    (choice,) = response.choices
    assert choice.finish_reason == "tool_calls" and not choice.message.audio
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {"city": "Madrid"}
    assert isinstance(await complete(call), ErrorResponse)
    assert isinstance(await complete("Hola"), ErrorResponse)


@pytest.mark.asyncio
@pytest.mark.parametrize("include_reasoning", [True, False])
async def test_sherry_reasoning_only_length_stop(mocker, include_reasoning):
    serving = build_serving_chat()
    serving.model_config.hf_config.model_type = "sherry_omni"
    del serving._create_audio_choice
    request = make_request(modalities=["text", "audio"], stream=False)
    request.include_reasoning = include_reasoning
    parser = mocker.Mock()
    parser.extract_reasoning.return_value = ("unfinished", None)

    async def results():
        audio = make_text_omni_output(text="", token_ids=[], finish_reason="stop")
        audio.final_output_type = "audio"
        audio.outputs[0].multimodal_output = {"skip_generation": True}
        yield audio
        yield make_text_omni_output(text="unfinished", finish_reason="length")

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], mocker.Mock(), mocker.Mock(), reasoning_parser=parser
    )
    assert isinstance(response, OmniChatCompletionResponse)
    (choice,) = response.choices
    assert choice.finish_reason == "length"
    assert not choice.message.audio and not choice.message.content
    assert choice.message.reasoning == ("unfinished" if include_reasoning else None)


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
