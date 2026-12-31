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
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from openai.types.chat.chat_completion_audio import ChatCompletionAudio as OpenAIChatCompletionAudio
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionResponseChoice,
    ChatCompletionToolsParam,
    ChatMessage,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.exceptions import GenerationError
from vllm.logprobs import Logprob
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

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
async def test_responses_preserves_request_stats_and_omits_stage_metrics(mocker):
    from vllm_omni.entrypoints.openai.api_server import _ResponsesEngine

    first = make_text_omni_output()
    first.metrics = {"stage": 1}
    second = make_text_omni_output()
    second.metrics = mocker.Mock(last_token_ts=12.0)
    audio = make_text_omni_output()
    audio.final_output_type = "audio"

    async def outputs(*, output_modalities=None):
        assert output_modalities == ["text"]
        yield audio
        yield first
        yield second

    engine = _ResponsesEngine(mocker.Mock(generate=outputs))
    one, two = [result async for result in engine.generate()]
    assert one.metrics is None and first.metrics == {"stage": 1}
    assert two.metrics.last_token_ts == 12.0


@pytest.mark.asyncio
async def test_responses_closes_engine_stream_on_early_exit(mocker):
    from contextlib import aclosing

    from vllm_omni.entrypoints.openai.api_server import _ResponsesEngine

    closed = False

    async def outputs(**kwargs):
        nonlocal closed
        try:
            yield make_text_omni_output()
            pytest.fail("The consumer did not close the stream after one result")
        finally:
            closed = True

    engine = _ResponsesEngine(mocker.Mock(generate=outputs))
    async with aclosing(engine.generate()) as stream:
        await anext(stream)
    assert closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_kwargs", "reasoning_enabled"),
    [
        ({"reasoning_effort": "none"}, False),
        ({"chat_template_kwargs": {"enable_thinking": False}}, False),
        ({"reasoning_effort": "low"}, True),
    ],
)
async def test_sherry_configured_parser_respects_reasoning_settings(mocker, request_kwargs, reasoning_enabled):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.base import BaseRenderer

    serving = build_serving_chat(models=SimpleNamespace(model_name=lambda _: "test"))
    serving.model_config.hf_config.model_type = "sherry_omni"
    serving._diffusion_mode = False
    serving._check_model = mocker.AsyncMock(return_value=None)
    serving._maybe_get_adapters = mocker.Mock(return_value=None)
    serving.engine_client.resolve_entry_stage_id.return_value = 0
    serving.renderer.resolve_chat_params.side_effect = lambda params: BaseRenderer.resolve_chat_params(
        serving.renderer, params
    )
    serving.online_renderer.validate_chat_template.return_value = None
    serving._preprocess_chat = mocker.AsyncMock(side_effect=ValueError("test stopped at preprocessing"))
    parser = mocker.Mock()
    serving.parser_cls = SimpleNamespace(tool_parser_cls=None, reasoning_parser_cls=parser)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "Hola"}], **request_kwargs)
    adjusted = request.model_copy(update={"skip_special_tokens": False})
    parser.return_value.adjust_request.return_value = adjusted

    await serving._create_chat_completion(request)

    serving._preprocess_chat.assert_awaited_once()
    if reasoning_enabled:
        parser.assert_called_once()
        assert serving._preprocess_chat.await_args.args[0] is adjusted
    else:
        parser.assert_not_called()
        assert serving._preprocess_chat.await_args.args[0] is request


@pytest.mark.asyncio
@pytest.mark.parametrize("tools_enabled", [False, True])
async def test_sherry_prompt_carries_tool_state_independent_of_template(mocker, tools_enabled):
    serving = build_serving_chat()
    serving.model_config.hf_config.model_type = "sherry_omni"
    serving.model_config.multimodal_config = None
    serving.model_config.stage_connector_config = {}
    serving.renderer.render_chat_async = mocker.AsyncMock(return_value=([[]], [{"prompt_token_ids": [1]}]))
    mocker.patch.object(serving, "_needs_multistage_multimodal_split", return_value=False)
    request = make_request(modalities=["text", "audio"])
    tools = [{"type": "function", "function": {"name": "get_weather"}}] if tools_enabled else None
    _, (prompt,) = await serving._preprocess_chat(request, request.messages, None, "auto", tool_dicts=tools)
    assert prompt["additional_information"]["sherry_tools_enabled"] is tools_enabled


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
        messages=[{"role": "user", "content": "¿Cuál es el tiempo en Madrid?"}],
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
    assert (await complete(call)).choices[0].finish_reason == "tool_calls"
    assert isinstance(await complete("Hola"), ErrorResponse)


@pytest.mark.asyncio
@pytest.mark.parametrize("include_reasoning", [True, False])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
async def test_sherry_reasoning_only_stop(mocker, include_reasoning, finish_reason):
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
        yield make_text_omni_output(text="unfinished", finish_reason=finish_reason)

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], mocker.Mock(), mocker.Mock(), reasoning_parser=parser
    )
    assert isinstance(response, OmniChatCompletionResponse)
    (choice,) = response.choices
    assert choice.finish_reason == finish_reason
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
    if not tool_call or text_index != 0:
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


_WEATHER_CALL = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'


_WEATHER_TOOL = ChatCompletionToolsParam.model_validate(
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
)


_NAMED_WEATHER = ChatCompletionNamedToolChoiceParam.model_validate(
    {"type": "function", "function": {"name": "get_weather"}}
)


class _JsonToolParser(Hermes2ProToolParser):
    pass


_JsonToolParser.supports_required_and_named = True


class _RaisingToolParser(Hermes2ProToolParser):
    def extract_tool_calls(self, *args, **kwargs):
        raise RuntimeError("parser failed")

    def extract_tool_calls_streaming(self, *args, **kwargs):
        raise RuntimeError("parser failed")


async def _run_with_tools(
    mocker,
    texts,
    *,
    stream,
    skipped=(),
    audio_overrides=None,
    audio_first=False,
    interleaved=False,
    finish_reason="stop",
    audio_finish_reason="stop",
    entry_reason=None,
    entry_tokens=None,
    continuous=False,
    num_cached_tokens=None,
    modalities=("audio",),
    tool_parser_cls=Hermes2ProToolParser,
    last_content="ECHO",
    text_result=True,
    **fields,
):
    serving = build_serving_chat(enable_auto_tools=True, enable_prompt_tokens_details=num_cached_tokens is not None)
    del serving._create_audio_choice
    reasoning_cls = ReasoningParserManager.get_reasoning_parser("qwen3") if "<think>" in texts[0] else None
    serving.parser_cls = SimpleNamespace(tool_parser_cls=tool_parser_cls, reasoning_parser_cls=reasoning_cls)
    vocab = {"<think>": 101, "</think>": 102, "<tool_call>": 103, "</tool_call>": 104}
    tokenizer = mocker.MagicMock()
    tokenizer.get_vocab.return_value = vocab
    request = make_request(modalities=list(modalities), n=len(texts), stream=stream, include_usage=stream)
    if continuous:
        request.stream_options.continuous_usage_stats = True
    request.tools = [_WEATHER_TOOL]
    request.tool_choice = "auto"
    for name, value in fields.items():
        setattr(request, name, value)

    reasons = finish_reason if isinstance(finish_reason, list) else [finish_reason] * len(texts)

    def text_output(index, pieces, reason):
        token_ids = [vocab.get(piece, 9) for piece in pieces]
        output = make_text_omni_output(
            text="".join(pieces),
            token_ids=token_ids,
            finish_reason=reason,
            index=index,
            num_cached_tokens=num_cached_tokens,
        )
        output.outputs[0].logprobs = [
            {token_id: Logprob(logprob=-0.1, rank=1, decoded_token=piece)}
            for token_id, piece in zip(token_ids, pieces, strict=True)
        ]
        return output

    if stream:
        text_results = [
            text_output(index, [piece], reasons[index] if position == len(pieces) - 1 else None)
            for index, pieces in enumerate(texts)
            for position, piece in enumerate(pieces)
        ]
    else:
        text = text_output(0, texts[0], reasons[0])
        text.outputs = [text_output(index, pieces, reasons[index]).outputs[0] for index, pieces in enumerate(texts)]
        text_results = [text]

    def audio_output(reason):
        audio = make_text_omni_output(text="", token_ids=[], finish_reason=reason)
        audio.final_output_type = "audio"
        if entry_reason is not None:
            audio.metrics = _audio_only_output(entry_reason, reason).metrics
            if entry_tokens is not None:
                audio.metrics["stage_metrics"]["0"]["num_tokens_out"] = entry_tokens
        audio.outputs = []
        for index in range(len(texts)):
            output = make_text_omni_output(text="", token_ids=[], finish_reason=reason, index=index).outputs[0]
            output.multimodal_output = {"skip_generation": True} if index in skipped else {"audio": torch.ones(240)}
            if audio_overrides is not None and index in audio_overrides:
                output.multimodal_output = audio_overrides[index]
            audio.outputs.append(output)
        return audio

    async def results():
        if audio_first:
            yield audio_output(audio_finish_reason)
        for output in text_results if text_result else []:
            yield output
            if interleaved:
                yield audio_output(None)
        if not audio_first:
            yield audio_output(audio_finish_reason)

    generator = serving.chat_completion_stream_generator if stream else serving.chat_completion_full_generator
    args = (request, results(), "test-req", "test-model", [{"role": "assistant", "content": last_content}])
    result = generator(*args, tokenizer, mocker.Mock(), reasoning_cls and reasoning_cls(tokenizer))
    summary: dict[int, dict[str, Any]] = {
        index: {"calls": [], "audio": False, "reasons": [], "text": "", "roles": []} for index in range(len(texts))
    }
    if not stream:
        response = await result
        if isinstance(response, ErrorResponse):
            return response, None
        assert [choice.index for choice in response.choices] == list(range(len(texts)))
        for choice in response.choices:
            item = summary[choice.index]
            item["calls"] = [
                (call.id, call.function.name, call.function.arguments) for call in choice.message.tool_calls or []
            ]
            item["audio"] = choice.message.audio is not None
            item["reasons"].append(choice.finish_reason)
            item["text"] = choice.message.content or ""
        return response.model_dump_json(), summary

    lines = await collect_stream(result)
    for chunk in parse_sse_chunks(lines):
        if "error" in chunk:
            return "".join(lines), None
        for choice in chunk["choices"]:
            item, delta = summary[choice["index"]], choice["delta"]
            if delta.get("tool_calls"):
                item["roles"].append(delta.get("role"))
            for call in delta.get("tool_calls") or []:
                if call.get("id"):
                    item["calls"].append((call["id"], call["function"]["name"], ""))
                call_id, name, arguments = item["calls"][-1]
                item["calls"][-1] = (call_id, name, arguments + (call["function"].get("arguments") or ""))
            if choice.get("finish_reason"):
                item["reasons"].append(choice["finish_reason"])
            if chunk.get("modality") == "audio":
                item["audio"] |= bool(delta.get("content"))
            else:
                item["text"] += delta.get("content") or ""
    return "".join(lines), summary


def _assert_weather_call(item):
    [(call_id, name, arguments)] = item["calls"]
    assert call_id
    assert name == "get_weather"
    assert json.loads(arguments) == {"city": "Paris"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("audio_first", [True, False])
@pytest.mark.parametrize("waveform", [None, torch.empty(0), []], ids=["none", "empty-tensor", "empty-list"])
@pytest.mark.parametrize("modalities", [["text", "audio"], ["audio"]])
async def test_empty_waveform_preserves_the_tool_call(mocker, stream, audio_first, waveform, modalities):
    _, summary = await _run_with_tools(
        mocker,
        [[_WEATHER_CALL]],
        stream=stream,
        modalities=modalities,
        audio_first=audio_first,
        audio_overrides={0: {"audio": waveform}},
    )
    assert summary is not None
    _assert_weather_call(summary[0])
    assert not summary[0]["audio"]
    assert summary[0]["reasons"] == ["tool_calls"]


@pytest.mark.asyncio
async def test_empty_aborted_audio_does_not_return_a_successful_tool_call(mocker):
    response, _ = await _run_with_tools(
        mocker,
        [[_WEATHER_CALL]],
        stream=False,
        modalities=["text", "audio"],
        audio_finish_reason="abort",
        audio_overrides={0: {"audio": None}},
    )
    assert isinstance(response, ErrorResponse)
    assert "no audio was produced" in response.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_index", [0, 1])
async def test_missing_waveform_requires_a_call_on_the_same_choice(mocker, empty_index):
    response, summary = await _run_with_tools(
        mocker,
        [[_WEATHER_CALL], ["Hello"]],
        stream=False,
        modalities=["text", "audio"],
        audio_overrides={empty_index: {"audio": None}},
    )
    if empty_index == 1:
        assert isinstance(response, ErrorResponse)
        assert "no audio was produced" in response.error.message
        return
    assert summary is not None
    _assert_weather_call(summary[0])
    assert not summary[0]["audio"]
    assert summary[1]["audio"] and summary[1]["text"] == "Hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
@pytest.mark.parametrize("tool_choice", ["auto", "required"])
@pytest.mark.parametrize("skipped", [True, False], ids=["skipped-audio", "with-audio"])
async def test_audio_only_returns_tool_call(mocker, stream, audio_first, tool_choice, skipped):
    call_pieces = [_WEATHER_CALL[start : start + 12] for start in range(0, len(_WEATHER_CALL), 12)]
    pieces = call_pieces if skipped else ["Let me ", "check. ", *call_pieces]
    raw, summary = await _run_with_tools(
        mocker,
        [pieces],
        stream=stream,
        skipped=[0] if skipped else [],
        audio_first=audio_first,
        tool_choice=tool_choice,
    )
    _assert_weather_call(summary[0])
    assert summary[0]["audio"] is not skipped
    assert summary[0]["reasons"] == ["tool_calls"]
    assert not summary[0]["text"]
    assert "Let me" not in raw and "<tool_call>" not in raw
    if stream:
        assert summary[0]["roles"][0] == "assistant" and not any(summary[0]["roles"][1:])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
async def test_audio_only_plain_reply_with_tools(mocker, stream, audio_first, finish_reason):
    raw, summary = await _run_with_tools(
        mocker, [["Hello", " there"]], stream=stream, audio_first=audio_first, finish_reason=finish_reason
    )
    assert summary[0] == {"calls": [], "audio": True, "reasons": [finish_reason], "text": "", "roles": []}
    assert "Hello" not in raw and "there" not in raw
    if stream:
        for chunk in parse_sse_chunks(raw.splitlines()):
            if chunk.get("modality") == "text":
                assert chunk["choices"][0]["finish_reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("answer", ["Hello", _WEATHER_CALL], ids=["plain", "tool-call"])
async def test_audio_only_hides_reasoning_and_text_details(mocker, stream, answer):
    raw, summary = await _run_with_tools(
        mocker,
        [["<think>", "SECRET", "</think>", answer]],
        stream=stream,
        echo=True,
        logprobs=True,
        top_logprobs=1,
        return_token_ids=True,
    )
    assert summary[0]["audio"]
    assert bool(summary[0]["calls"]) is (answer == _WEATHER_CALL)
    for hidden in (
        "SECRET",
        "think",
        "Hello",
        "ECHO",
        "decoded_token",
        '"logprob"',
        '"token_ids":[1',
        '"token_ids":[9',
    ):
        assert hidden not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize(
    ("audio_first", "interleaved"),
    [(True, False), (False, False), (False, True)],
    ids=["audio-first", "text-first", "interleaved"],
)
async def test_audio_only_complete_call_with_cut_off_audio_reports_tool_calls(mocker, stream, audio_first, interleaved):
    _, summary = await _run_with_tools(
        mocker,
        [[_WEATHER_CALL]],
        stream=stream,
        audio_first=audio_first,
        interleaved=interleaved,
        audio_finish_reason="length",
    )
    _assert_weather_call(summary[0])
    assert summary[0]["reasons"] == ["tool_calls"]
    assert summary[0]["audio"] and not summary[0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("skipped", [True, False], ids=["skipped-audio", "with-audio"])
async def test_audio_only_truncated_call_reports_length(mocker, stream, skipped):
    raw, summary = await _run_with_tools(
        mocker,
        [['<tool_call>{"name": "get_weather", ', '"argum']],
        stream=stream,
        skipped=[0] if skipped else [],
        finish_reason="length",
    )
    assert summary[0]["reasons"] == ["length"]
    assert stream or not summary[0]["calls"]
    assert summary[0]["audio"] is not skipped
    assert not summary[0]["text"] and "<tool_call>" not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
@pytest.mark.parametrize(
    ("piece", "tool_choice", "tool_parser_cls", "expected_arguments"),
    [
        ("<tool_call>", "auto", Hermes2ProToolParser, []),
        ("<tool_call>", "required", Hermes2ProToolParser, []),
        ("<tool_call>", _NAMED_WEATHER, Hermes2ProToolParser, []),
        ('[{"name": "get_weather", "parameters": {"ci', "required", _JsonToolParser, []),
        ('{"ci', _NAMED_WEATHER, _JsonToolParser, ['{"ci']),
    ],
    ids=["auto", "required", "named", "required-json", "named-json"],
)
async def test_audio_only_skipped_audio_cut_off_is_not_an_error(
    mocker, audio_first, piece, tool_choice, tool_parser_cls, expected_arguments
):
    _, summary = await _run_with_tools(
        mocker,
        [[piece]],
        stream=False,
        skipped=[0],
        audio_first=audio_first,
        finish_reason="length",
        tool_choice=tool_choice,
        tool_parser_cls=tool_parser_cls,
    )
    assert summary[0]["reasons"] == ["length"]
    assert not summary[0]["audio"] and not summary[0]["text"]
    assert [arguments for _, _, arguments in summary[0]["calls"]] == expected_arguments


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields", [{"tools": None, "tool_choice": None}, {"tool_choice": "none"}], ids=["no-tools", "choice-none"]
)
async def test_skipped_audio_cut_off_without_tool_use_is_still_an_error(mocker, fields):
    response, _ = await _run_with_tools(
        mocker, [["<tool_call>"]], stream=False, skipped=[0], finish_reason="length", **fields
    )
    assert "no audio was produced" in response.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "is_error"),
    [(["length", "length"], False), (["length", "stop"], True)],
    ids=["all-cut-off", "one-empty"],
)
async def test_audio_only_skipped_audio_cut_off_is_checked_per_choice(mocker, finish_reason, is_error):
    response, _ = await _run_with_tools(
        mocker, [["<tool_call>"], ["<tool_call>"]], stream=False, skipped=[0, 1], finish_reason=finish_reason
    )
    assert isinstance(response, ErrorResponse) is is_error


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_required_reply_without_call(mocker, stream):
    _, summary = await _run_with_tools(mocker, [["Hello", " there"]], stream=stream, tool_choice="required")
    assert summary[0] == {"calls": [], "audio": True, "reasons": ["stop"], "text": "", "roles": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_required_json_call(mocker, stream):
    pieces = ['[{"name": "get_weather", ', '"parameters": {"city": ', '"Paris"}}]']
    _, summary = await _run_with_tools(
        mocker, [pieces], stream=stream, tool_choice="required", tool_parser_cls=_JsonToolParser
    )
    _assert_weather_call(summary[0])
    assert summary[0]["audio"] and not summary[0]["text"]
    assert summary[0]["reasons"] == ["tool_calls"]


@pytest.mark.asyncio
async def test_invalid_required_call_is_still_an_error_with_text(mocker):
    with pytest.raises(ValueError, match="Invalid JSON"):
        await _run_with_tools(
            mocker,
            [["not json"]],
            stream=False,
            modalities=("text", "audio"),
            tool_choice="required",
            tool_parser_cls=_JsonToolParser,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_invalid_required_call_keeps_audio(mocker, stream):
    _, summary = await _run_with_tools(
        mocker, [["not json"]], stream=stream, tool_choice="required", tool_parser_cls=_JsonToolParser
    )
    assert summary[0]["audio"] and summary[0]["reasons"] == ["stop"] and not summary[0]["calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_named_tool_call(mocker, stream):
    raw, summary = await _run_with_tools(
        mocker, [["Let me check. ", _WEATHER_CALL]], stream=stream, tool_choice=_NAMED_WEATHER
    )
    assert "Let me" not in raw and "<tool_call>" not in raw
    _assert_weather_call(summary[0])
    assert summary[0]["audio"] and not summary[0]["text"]
    assert summary[0]["reasons"] == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_named_tool_not_called_is_an_error(mocker, stream):
    pieces = ["Hi. ", '<tool_call>{"name": "other", "arguments": {}}</tool_call>']
    run = _run_with_tools(mocker, [pieces], stream=stream, tool_choice=_NAMED_WEATHER)
    if stream:
        raw, summary = await run
        assert summary is None and "did not call the function" in raw
    else:
        with pytest.raises(GenerationError, match="did not call the function"):
            await run


@pytest.mark.asyncio
async def test_audio_only_named_json_choice_with_only_reasoning_has_no_call(mocker):
    _, summary = await _run_with_tools(
        mocker,
        [["<think>", "SECRET"]],
        stream=False,
        tool_choice=_NAMED_WEATHER,
        tool_parser_cls=_JsonToolParser,
        finish_reason="length",
        include_reasoning=False,
    )
    assert summary[0]["audio"] and not summary[0]["calls"]
    assert summary[0]["reasons"] == ["length"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_tool_parser_error_fails_the_request(mocker, stream):
    run = _run_with_tools(mocker, [[_WEATHER_CALL]], stream=stream, tool_parser_cls=_RaisingToolParser)
    if stream:
        raw, summary = await run
        assert summary is None and "parser failed" in raw
    else:
        with pytest.raises(RuntimeError, match="parser failed"):
            await run


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_returns_two_tool_calls(mocker, stream):
    second = _WEATHER_CALL.replace("Paris", "Tokyo")
    _, summary = await _run_with_tools(mocker, [["Sure. ", _WEATHER_CALL, second]], stream=stream)
    calls = summary[0]["calls"]
    assert [json.loads(arguments) for _, _, arguments in calls] == [{"city": "Paris"}, {"city": "Tokyo"}]
    assert calls[0][0] != calls[1][0]
    assert summary[0]["reasons"] == ["tool_calls"]
    if stream:
        assert summary[0]["roles"][0] == "assistant" and not any(summary[0]["roles"][1:])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
async def test_audio_only_echo_of_an_audio_message(mocker, stream):
    last_content = [{"type": "input_audio", "input_audio": {"data": "Zm9v", "format": "wav"}}]
    _, summary = await _run_with_tools(mocker, [["Hello"]], stream=stream, echo=True, last_content=last_content)
    assert summary[0]["audio"] and summary[0]["reasons"] == ["stop"]


@pytest.mark.asyncio
async def test_audio_only_stream_keeps_abort_when_text_never_finishes(mocker):
    _, summary = await _run_with_tools(
        mocker, [["Hello", " there"]], stream=True, finish_reason=None, audio_finish_reason="abort"
    )
    assert summary[0]["reasons"] == ["abort"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,skipped", [(True, False), (True, True), (False, False)], ids=["stream", "stream-skipped-audio", "full"]
)
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
async def test_audio_only_unparsed_call_reports_stop(mocker, stream, skipped, audio_first):
    _, summary = await _run_with_tools(
        mocker,
        [["<tool_call>", "oops", "</tool_call>"]],
        stream=stream,
        skipped=[0] if skipped else [],
        audio_first=audio_first,
    )
    assert not summary[0]["calls"]
    assert summary[0]["reasons"] == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
async def test_unparsed_call_in_a_text_request_still_reports_tool_calls(mocker, audio_first):
    _, summary = await _run_with_tools(
        mocker,
        [["<tool_call>", "oops", "</tool_call>"]],
        stream=True,
        modalities=("text", "audio"),
        audio_first=audio_first,
    )
    assert not summary[0]["calls"]
    assert summary[0]["reasons"] == ["tool_calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", None], ids=["text-finishes", "no-text-end"])
async def test_audio_only_stream_keeps_length_of_audio_that_ends_first(mocker, finish_reason):
    _, summary = await _run_with_tools(
        mocker,
        [["Hello", " there"]],
        stream=True,
        audio_first=True,
        audio_finish_reason="length",
        finish_reason=finish_reason,
    )
    assert summary[0]["reasons"] == ["length"]


@pytest.mark.asyncio
async def test_audio_only_stream_sends_nothing_after_abort(mocker):
    _, summary = await _run_with_tools(
        mocker, [[_WEATHER_CALL]], stream=True, audio_first=True, audio_finish_reason="abort"
    )
    assert summary[0]["reasons"] == ["abort"] and not summary[0]["calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
async def test_audio_only_stream_keeps_abort_after_text_hits_the_limit(mocker, audio_first):
    _, summary = await _run_with_tools(
        mocker,
        [["Hello", " there"]],
        stream=True,
        audio_first=audio_first,
        finish_reason="length",
        audio_finish_reason="abort",
    )
    assert summary[0]["reasons"] == ["abort"]


@pytest.mark.asyncio
async def test_audio_only_stream_with_interleaved_audio(mocker):
    raw, summary = await _run_with_tools(mocker, [["Let me check. ", _WEATHER_CALL]], stream=True, interleaved=True)
    _assert_weather_call(summary[0])
    assert summary[0]["reasons"] == ["tool_calls"] and "Let me" not in raw
    audio_chunks = [chunk for chunk in parse_sse_chunks(raw.splitlines()) if chunk.get("modality") == "audio"]
    assert len(audio_chunks) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
@pytest.mark.parametrize(
    ("pieces", "entry_reason", "audio_reason", "expected"),
    [
        (["Hello", " there"], None, "stop", "stop"),
        (["Hello", " there"], "length", "stop", "length"),
        (["Hello", " there"], "length", "abort", "abort"),
        (["Hello", " there"], "stop", "length", "length"),
        ([_WEATHER_CALL], "length", "stop", "tool_calls"),
    ],
)
async def test_audio_only_with_tools_reports_usage(
    mocker, stream, audio_first, pieces, entry_reason, audio_reason, expected
):
    raw, summary = await _run_with_tools(
        mocker,
        [pieces],
        stream=stream,
        audio_first=audio_first,
        num_cached_tokens=1,
        entry_reason=entry_reason,
        audio_finish_reason=audio_reason,
    )
    usage = (parse_sse_chunks(raw.splitlines())[-1] if stream else json.loads(raw))["usage"]
    expected_usage = (30, 16, 46) if entry_reason is not None else (3, 2, 5)
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == expected_usage
    if not (stream and audio_first and audio_reason == "abort"):
        assert usage["prompt_tokens_details"]["cached_tokens"] == 1
    assert summary[0]["reasons"] == [expected]
    if expected == "tool_calls":
        _assert_weather_call(summary[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("audio_first", "entry_tokens", "expected_usage"),
    [
        (True, None, [(3, 2, 5), (3, 2, 5)]),
        (False, None, [(3, 2, 5), (3, 2, 5)]),
        (True, 1, [(30, 1, 31), (30, 2, 32), (30, 2, 32)]),
        (False, 1, [(3, 2, 5), (30, 2, 32), (30, 2, 32)]),
        (True, 16, [(30, 16, 46), (30, 16, 46), (30, 16, 46)]),
        (False, 16, [(3, 2, 5), (30, 16, 46), (30, 16, 46)]),
    ],
)
async def test_audio_only_tool_stream_continuous_usage(mocker, audio_first, entry_tokens, expected_usage):
    raw, summary = await _run_with_tools(
        mocker,
        [["Let me check. ", _WEATHER_CALL]],
        stream=True,
        continuous=True,
        audio_first=audio_first,
        entry_reason="stop" if entry_tokens is not None else None,
        entry_tokens=entry_tokens,
    )
    _assert_weather_call(summary[0])
    chunks = parse_sse_chunks(raw.splitlines())
    usage = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
    assert [(u["prompt_tokens"], u["completion_tokens"], u["total_tokens"]) for u in usage] == expected_usage


@pytest.mark.asyncio
async def test_audio_only_tool_stream_continuous_usage_with_partial_deltas(mocker):
    pieces = [_WEATHER_CALL[start : start + 12] for start in range(0, len(_WEATHER_CALL), 12)]
    raw, summary = await _run_with_tools(
        mocker,
        [pieces],
        stream=True,
        continuous=True,
        audio_first=True,
        entry_reason="stop",
        entry_tokens=len(pieces),
    )
    _assert_weather_call(summary[0])
    chunks = parse_sse_chunks(raw.splitlines())
    assert sum(chunk.get("modality") == "text" for chunk in chunks) > 1
    assert all(chunk["usage"]["completion_tokens"] == len(pieces) for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("texts", [[["Hello"]], [[_WEATHER_CALL], ["Hello"]], [["Hello"], [_WEATHER_CALL]]])
async def test_audio_only_skipped_audio_without_call_is_an_error(mocker, texts):
    response, _ = await _run_with_tools(mocker, texts, stream=False, skipped=range(len(texts)))
    assert isinstance(response, ErrorResponse)
    assert "no audio was produced" in response.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize("audio_first", [True, False], ids=["audio-first", "text-first"])
async def test_audio_only_keeps_choices_separate(mocker, stream, audio_first):
    _, summary = await _run_with_tools(
        mocker, [["Hello"], [_WEATHER_CALL]], stream=stream, skipped=[1], audio_first=audio_first
    )
    assert summary[0] == {"calls": [], "audio": True, "reasons": ["stop"], "text": "", "roles": []}
    _assert_weather_call(summary[1])
    assert not summary[1]["audio"] and summary[1]["reasons"] == ["tool_calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "full"])
@pytest.mark.parametrize(
    ("modalities", "fields", "text", "calls"),
    [
        (("audio",), {"tool_choice": "none"}, "", 0),
        (("audio",), {"tools": None, "tool_choice": None}, "", 0),
        (("text", "audio"), {}, "Hi ", 1),
    ],
    ids=["tool-choice-none", "no-tools", "text-and-audio"],
)
async def test_other_requests_keep_requested_modalities(mocker, stream, modalities, fields, text, calls):
    _, summary = await _run_with_tools(mocker, [["Hi ", _WEATHER_CALL]], stream=stream, modalities=modalities, **fields)
    assert summary[0]["audio"]
    assert summary[0]["text"] == text
    assert len(summary[0]["calls"]) == calls


@pytest.mark.parametrize(
    ("modalities", "tools", "tool_choice", "expected"),
    [
        (["audio"], True, "auto", True),
        (["audio"], True, "required", True),
        (["audio"], True, "none", False),
        (["audio"], False, None, False),
        (["text", "audio"], True, "auto", False),
        (["text"], True, "auto", False),
        (["image"], True, "auto", False),
        (None, True, "auto", False),
    ],
)
def test_is_audio_only_tool_request(modalities, tools, tool_choice, expected):
    request = make_request(modalities=modalities)
    request.tools = [_WEATHER_TOOL] if tools else None
    request.tool_choice = tool_choice
    assert OmniOpenAIServingChat._is_audio_only_tool_request(request) is expected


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
