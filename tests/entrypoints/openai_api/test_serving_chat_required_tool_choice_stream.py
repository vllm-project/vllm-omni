# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, MagicMock

import jinja2
import pytest
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    ExtractedToolCallInformation,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.exceptions import GenerationError
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import SamplingParams
from vllm.tool_parsers import ToolParser
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

from tests.helpers.serving_chat import (
    build_serving_chat,
    collect_stream,
    make_text_omni_output,
    parse_sse_chunks,
)
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.entrypoints.openai.stage_params import to_sampling_params_list
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_NAMED_TOOL_CHOICE = {"type": "function", "function": {"name": "get_weather"}}

_QWEN3_OMNI_THINKING_TEMPLATE = (
    Path(__file__).resolve().parents[3]
    / "vllm_omni"
    / "transformers_utils"
    / "chat_templates"
    / "qwen3_omni_thinking.jinja"
)


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }


def _request(
    n: int = 1,
    *,
    modalities: list[str] | None = None,
    tool_choice: Literal["none", "auto", "required"] | dict | None = "required",
    include_tools: bool = True,
    include_reasoning: bool = True,
    parallel_tool_calls: bool | None = None,
) -> ChatCompletionRequest:
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "weather and time in Paris?"}],
        tools=[_tool("get_weather"), _tool("get_time")] if include_tools else None,
        tool_choice=tool_choice,
        stream=True,
        n=n,
        include_reasoning=include_reasoning,
        parallel_tool_calls=parallel_tool_calls,
    )
    request.modalities = modalities if modalities is not None else ["text"]  # type: ignore[attr-defined]
    return request


def _kimi_engine_client() -> MagicMock:
    engine_client = MagicMock()
    engine_client.errored = False
    engine_client.model_config.hf_config.model_type = "kimi_k2"
    return engine_client


def _audio_output(index: int = 0, *, finish_reason: str = "stop") -> OmniRequestOutput:
    res = RequestOutput(
        request_id="test-req",
        prompt="test",
        prompt_token_ids=[0, 1, 2],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=index,
                text="",
                token_ids=[],
                cumulative_logprob=0.0,
                logprobs=None,
                finish_reason=finish_reason,
                stop_reason=None,
            )
        ],
        finished=True,
    )
    return OmniRequestOutput.from_stage_output(
        res,
        request_id="test-req",
        final_output_type="audio",
        finished=True,
    )


async def _stream(
    outputs,
    *,
    n: int = 1,
    reasoning_parser=None,
    modalities: list[str] | None = None,
    tool_choice: Literal["none", "auto", "required"] | dict | None = "required",
    include_tools: bool = True,
    include_reasoning: bool = True,
    engine_client=None,
    parser_cls=None,
    tokenizer=None,
    enable_auto_tools: bool = False,
    parallel_tool_calls: bool | None = None,
    expect_error: bool = False,
) -> list[dict]:
    async def result_generator():
        for output in outputs:
            yield output

    serving = build_serving_chat(engine_client=engine_client, enable_auto_tools=enable_auto_tools)
    if parser_cls is not None:
        serving.parser_cls = parser_cls
    serving._create_audio_choice = OmniOpenAIServingChat._create_audio_choice.__get__(serving, OmniOpenAIServingChat)

    raw_lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=_request(
                n,
                modalities=modalities,
                tool_choice=tool_choice,
                include_tools=include_tools,
                include_reasoning=include_reasoning,
                parallel_tool_calls=parallel_tool_calls,
            ),
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=tokenizer if tokenizer is not None else MagicMock(),
            request_metadata=MagicMock(),
            reasoning_parser=reasoning_parser,
        )
    )
    chunks = parse_sse_chunks(raw_lines)
    assert any("error" in chunk for chunk in chunks) == expect_error
    return chunks


def _text_outputs(deltas: list[str], index: int = 0, *, final_finish_reason: str = "stop") -> list:
    last = len(deltas) - 1
    return [
        make_text_omni_output(
            text=delta,
            token_ids=[100 + position],
            finish_reason=final_finish_reason if position == last else None,
            index=index,
        )
        for position, delta in enumerate(deltas)
    ]


def _choices(chunks: list[dict], index: int = 0) -> list[dict]:
    return [choice for chunk in chunks for choice in chunk.get("choices", []) if choice["index"] == index]


def _assemble_tool_calls(chunks: list[dict], index: int = 0) -> list[dict]:
    calls: dict[int, dict] = {}
    for choice in _choices(chunks, index):
        for delta in choice["delta"].get("tool_calls") or []:
            call = calls.setdefault(delta["index"], {"ids": [], "names": [], "arguments": ""})
            function = delta.get("function") or {}
            if delta.get("id"):
                call["ids"].append(delta["id"])
            if function.get("name"):
                call["names"].append(function["name"])
            call["arguments"] += function.get("arguments") or ""
    return [calls[position] for position in sorted(calls)]


def _finish_reasons(chunks: list[dict], index: int = 0) -> list[str]:
    return [choice["finish_reason"] for choice in _choices(chunks, index) if choice.get("finish_reason")]


_HERMES_PARSER = SimpleNamespace(tool_parser_cls=Hermes2ProToolParser, reasoning_parser_cls=None)
_JSON_PARSER = SimpleNamespace(tool_parser_cls=ToolParser, reasoning_parser_cls=None)


def _hermes_call(name: str, city: str = "Paris") -> str:
    return f'<tool_call>{{"name":"{name}","arguments":{{"city":"{city}"}}}}</tool_call>'


def _split(text: str, size: int) -> list[str]:
    return [text[start : start + size] for start in range(0, len(text), size)]


def _full_choice(
    text: str,
    tool_choice,
    parallel_tool_calls: bool | None = None,
    finish_reason: str = "stop",
    parser_cls=_HERMES_PARSER,
):
    serving = build_serving_chat(enable_auto_tools=True)
    serving.parser_cls = parser_cls
    request = _request(tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls)
    request.stream = False
    result = make_text_omni_output(text=text, finish_reason=finish_reason)
    (choice,), *_ = serving._create_text_choice(request, result, MagicMock(), [], "assistant")
    return choice


@pytest.mark.asyncio
async def test_required_tool_choice_streams_call_split_across_deltas():
    chunks = await _stream(_text_outputs(['[{"name": "get_', 'weather", "parameters": {"city": "Par', 'is"}}]']))

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert len(call["ids"]) == 1
    assert call["arguments"] == '{"city": "Paris"}'
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
async def test_required_tool_choice_counts_every_call_started_by_one_delta():
    chunks = await _stream(
        _text_outputs(
            [
                '[{"name": "get_weather", "parameters": {"city": "Paris"}}, {"name": "get_time", "parameters": {"ci',
                'ty": "Paris"}}, {"name": "get_weather", "parameters": {"city": "Rome"}}]',
            ]
        ),
        engine_client=_kimi_engine_client(),
    )

    calls = _assemble_tool_calls(chunks)
    assert [call["ids"] for call in calls] == [
        ["functions.get_weather:0"],
        ["functions.get_time:1"],
        ["functions.get_weather:2"],
    ]
    assert [call["arguments"] for call in calls] == [
        '{"city": "Paris"}',
        '{"city": "Paris"}',
        '{"city": "Rome"}',
    ]
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
async def test_required_tool_choice_keeps_scanner_state_per_choice():
    first = _text_outputs(['[{"name": "get_weather", "parameters": {"city": "Par', 'is"}}]'], index=0)
    second = _text_outputs(['[{"name": "get_time", "parameters": {"city": "Ro', 'me"}}]'], index=1)
    chunks = await _stream([first[0], second[0], first[1], second[1]], n=2)

    (weather,) = _assemble_tool_calls(chunks, index=0)
    (time_,) = _assemble_tool_calls(chunks, index=1)
    assert (weather["names"], weather["arguments"]) == (["get_weather"], '{"city": "Paris"}')
    assert (time_["names"], time_["arguments"]) == (["get_time"], '{"city": "Rome"}')
    assert _finish_reasons(chunks, index=0) == ["tool_calls"]
    assert _finish_reasons(chunks, index=1) == ["tool_calls"]


@pytest.mark.asyncio
async def test_required_tool_choice_n2_kimi_k2_tracks_ids_per_choice():
    first = _text_outputs(['[{"name": "get_weather", "parameters": {"city": "Paris"}}]'], index=0)
    second = _text_outputs(['[{"name": "get_time", "parameters": {"city": "Rome"}}]'], index=1)
    chunks = await _stream([first[0], second[0]], n=2, engine_client=_kimi_engine_client())

    (weather,) = _assemble_tool_calls(chunks, index=0)
    (time_,) = _assemble_tool_calls(chunks, index=1)
    assert weather["ids"] == ["functions.get_weather:0"]
    assert time_["ids"] == ["functions.get_time:0"]
    assert _finish_reasons(chunks, index=0) == ["tool_calls"]
    assert _finish_reasons(chunks, index=1) == ["tool_calls"]


class _ThinkReasoningParser:
    END = "</think>"

    def is_reasoning_end(self, input_ids) -> bool:
        return 0 in input_ids

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text, *_token_ids) -> DeltaMessage:
        if self.END not in delta_text:
            return DeltaMessage(reasoning=delta_text)
        reasoning, content = delta_text.split(self.END, 1)
        return DeltaMessage(reasoning=reasoning or None, content=content or None)


class _StatefulThinkReasoningParser:
    END = "</think>"
    engine_based_streaming = True

    def __init__(self, tokenizer=None, **kwargs):
        self.model_tokenizer = tokenizer
        self._parser_engine_kwargs = kwargs
        self._ended = False

    def is_reasoning_end(self, input_ids) -> bool:
        return 0 in input_ids

    def has_engine_confirmed_reasoning_end(self) -> bool:
        return self._ended

    def finish_streaming(self) -> DeltaMessage | None:
        return None

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text, *_token_ids) -> DeltaMessage:
        if self._ended:
            return DeltaMessage(content=delta_text)
        if self.END not in delta_text:
            return DeltaMessage(reasoning=delta_text)
        self._ended = True
        reasoning, content = delta_text.split(self.END, 1)
        return DeltaMessage(reasoning=reasoning or None, content=content or None)


@pytest.mark.asyncio
@pytest.mark.parametrize("include_reasoning", [True, False])
async def test_reasoning_only_after_closed_prompt(include_reasoning: bool):
    chunks = await _stream(
        _text_outputs(["thinking again", "</think>answer"]),
        tool_choice=None,
        include_tools=False,
        include_reasoning=include_reasoning,
        reasoning_parser=_ThinkReasoningParser(),
    )

    deltas = [choice["delta"] for choice in _choices(chunks)]
    assert "".join(delta.get("content") or "" for delta in deltas) == "answer"
    assert "".join(delta.get("reasoning") or "" for delta in deltas) == ("thinking again" if include_reasoning else "")
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
async def test_required_tool_choice_after_reasoning_keeps_text_from_the_closing_delta():
    outputs = [
        make_text_omni_output(text="need the weather", token_ids=[7], num_prompt_tokens=0),
        make_text_omni_output(text='</think>[{"name": "get_', token_ids=[0], num_prompt_tokens=0),
        make_text_omni_output(text='weather", "parameters": {"city": "Par', token_ids=[8], num_prompt_tokens=0),
        make_text_omni_output(text='is"}}]', token_ids=[9], finish_reason="stop", num_prompt_tokens=0),
    ]
    chunks = await _stream(outputs, reasoning_parser=_ThinkReasoningParser())

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    reasoning = "".join(choice["delta"].get("reasoning") or "" for choice in _choices(chunks))
    assert reasoning == "need the weather"
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize("include_reasoning", [True, False])
async def test_required_tool_choice_reasoning_closing_final_chunk_emits_tool_calls(include_reasoning: bool):
    outputs = [
        make_text_omni_output(
            text='check weather</think>[{"name": "get_weather", "parameters": {"city": "Paris"}}]',
            token_ids=[7, 0, 8],
            finish_reason="stop",
            num_prompt_tokens=0,
        ),
    ]
    chunks = await _stream(
        outputs,
        reasoning_parser=_ThinkReasoningParser(),
        include_reasoning=include_reasoning,
    )

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    reasoning_parts = [choice["delta"].get("reasoning") for choice in _choices(chunks)]
    if include_reasoning:
        assert "".join(part or "" for part in reasoning_parts) == "check weather"
    else:
        assert all("reasoning" not in choice["delta"] for choice in _choices(chunks))
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
async def test_required_tool_choice_include_reasoning_false_suppresses_pure_and_mixed_chunks():
    outputs = [
        make_text_omni_output(text="first thought ", token_ids=[7], num_prompt_tokens=0),
        make_text_omni_output(text='last thought</think>[{"name": "get_', token_ids=[0], num_prompt_tokens=0),
        make_text_omni_output(
            text='weather", "parameters": {"city": "Paris"}}]',
            token_ids=[8],
            finish_reason="stop",
            num_prompt_tokens=0,
        ),
    ]
    chunks = await _stream(
        outputs,
        reasoning_parser=_ThinkReasoningParser(),
        include_reasoning=False,
    )

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    assert all("reasoning" not in choice["delta"] for choice in _choices(chunks))
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
async def test_required_tool_choice_n2_keeps_qwen3_reasoning_parser_per_choice():
    tokens = [
        "</think>",
        "<think>",
        "<tool_call>",
        "</tool_call>",
        "c0 think",
        "c1 still thinking ",
        "more",
        '[{"name": "get_weather", "parameters": {"city": "Paris"}}]',
        '[{"name": "get_time", "parameters": {"city": "Rome"}}]',
    ]
    tokenizer = MagicMock()
    tokenizer.get_vocab.return_value = {token: i for i, token in enumerate(tokens)}
    tokenizer.all_special_tokens = tokens[:4]
    tokenizer.all_special_ids = list(range(4))
    tokenizer.decode.side_effect = lambda ids: "".join(tokens[i] for i in ids)
    outputs = [
        make_text_omni_output(
            text=tokenizer.decode(ids), token_ids=ids, index=index, finish_reason=finish, num_prompt_tokens=0
        )
        for index, ids, finish in [(0, [4, 0], None), (1, [5], None), (0, [7], "stop"), (1, [6, 0, 8], "stop")]
    ]
    reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    chunks = await _stream(
        outputs,
        n=2,
        reasoning_parser=reasoning_parser_cls(tokenizer),
        parser_cls=SimpleNamespace(reasoning_parser_cls=reasoning_parser_cls, tool_parser_cls=None),
        tokenizer=tokenizer,
    )

    (weather,) = _assemble_tool_calls(chunks, index=0)
    (time_,) = _assemble_tool_calls(chunks, index=1)
    assert (weather["names"], weather["arguments"]) == (["get_weather"], '{"city": "Paris"}')
    assert (time_["names"], time_["arguments"]) == (["get_time"], '{"city": "Rome"}')

    c0_reasoning = "".join(choice["delta"].get("reasoning") or "" for choice in _choices(chunks, index=0))
    c1_reasoning = "".join(choice["delta"].get("reasoning") or "" for choice in _choices(chunks, index=1))
    c1_content = "".join(choice["delta"].get("content") or "" for choice in _choices(chunks, index=1))
    assert c0_reasoning == "c0 think"
    assert c1_reasoning == "c1 still thinking more"
    assert c1_content == ""
    assert _finish_reasons(chunks, index=0) == ["tool_calls"]
    assert _finish_reasons(chunks, index=1) == ["tool_calls"]


@pytest.mark.asyncio
async def test_parser_setup_failure_finishes_stream_with_error():
    class UncopyableParser(_ThinkReasoningParser):
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy parser state")

    serving = build_serving_chat()
    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=_request(n=2),
            result_generator=AsyncMock(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
            reasoning_parser=UncopyableParser(),
        )
    )
    assert lines[-1].strip() == "data: [DONE]"
    (error,) = parse_sse_chunks(lines)
    assert "cannot copy parser state" in error["error"]["message"]


@pytest.mark.asyncio
async def test_required_tool_choice_when_prompt_already_closed_reasoning():
    outputs = _text_outputs(['[{"name": "get_weather", "parameters": {"city": "Paris"}}]'])
    chunks = await _stream(outputs, reasoning_parser=_ThinkReasoningParser())

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
async def test_required_tool_choice_ignores_trailing_text_after_closed_array():
    chunks = await _stream(
        _text_outputs(
            [
                '[{"name": "get_weather", "parameters": {"city": "Paris"}}]',
                ' [{"name": "get_time", "parameters": {"city": "Rome"}}]',
            ]
        )
    )

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    assert _finish_reasons(chunks) == ["tool_calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize("modalities", [["text"], ["text", "audio"]])
async def test_required_tool_choice_preserves_length_when_tool_args_truncated(modalities: list[str]):
    outputs = _text_outputs(
        ['[{"name": "get_weather", "parameters": {"city": "Par'],
        final_finish_reason="length",
    )
    if "audio" in modalities:
        outputs.append(_audio_output(index=0, finish_reason="stop"))

    chunks = await _stream(outputs, modalities=modalities)

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Par'
    assert _finish_reasons(chunks) == ["length"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("emit_audio", "audio_finish_reason", "expected_finish_reason"),
    [
        (True, "stop", "tool_calls"),
        (True, "length", "length"),
        (False, "stop", "tool_calls"),
    ],
)
async def test_required_tool_choice_preserves_finish_reason_with_audio_modality(
    emit_audio: bool,
    audio_finish_reason: str,
    expected_finish_reason: str,
):
    outputs = _text_outputs(['[{"name": "get_weather", "parameters": {"city": "Par', 'is"}}]'])
    if emit_audio:
        outputs.append(_audio_output(index=0, finish_reason=audio_finish_reason))

    chunks = await _stream(outputs, modalities=["text", "audio"])

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    assert _finish_reasons(chunks) == [expected_finish_reason]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "finish_reason"),
    [("required", "tool_calls"), (_NAMED_TOOL_CHOICE, "stop")],
    ids=["required", "named"],
)
@pytest.mark.parametrize("single_chunk", [False, True])
async def test_forced_tool_choice_routes_qwen3_omni_hermes_format_via_tool_parser(
    single_chunk: bool, tool_choice, finish_reason: str
):
    template = jinja2.Template(_QWEN3_OMNI_THINKING_TEMPLATE.read_text(encoding="utf-8"))
    rendered_assistant = template.render(
        tools=[_tool("get_weather")],
        messages=[
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "check weather",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
                ],
            },
        ],
        add_generation_prompt=False,
    )
    assistant_turn = rendered_assistant.split("<|im_start|>assistant\n<think>\n", 1)[1].split("<|im_end|>", 1)[0]
    assert "<tool_call>" in assistant_turn and "</tool_call>" in assistant_turn
    assert Hermes2ProToolParser.supports_required_and_named is False

    if single_chunk:
        outputs = [
            make_text_omni_output(
                text=assistant_turn,
                token_ids=[7, 0, 8],
                finish_reason="stop",
                num_prompt_tokens=0,
            ),
        ]
    else:
        think_part, tool_part = assistant_turn.split("</think>", 1)
        mid = len(tool_part) // 2
        outputs = [
            make_text_omni_output(text=think_part, token_ids=[7], num_prompt_tokens=0),
            make_text_omni_output(text="</think>" + tool_part[:mid], token_ids=[0, 8], num_prompt_tokens=0),
            make_text_omni_output(
                text=tool_part[mid:],
                token_ids=[9],
                finish_reason="stop",
                num_prompt_tokens=0,
            ),
        ]

    chunks = await _stream(
        outputs,
        reasoning_parser=_StatefulThinkReasoningParser(MagicMock()),
        parser_cls=_HERMES_PARSER,
        tool_choice=tool_choice,
        enable_auto_tools=False,
    )

    (call,) = _assemble_tool_calls(chunks)
    assert call["names"] == ["get_weather"]
    assert call["arguments"] == '{"city": "Paris"}'
    assert _finish_reasons(chunks) == [finish_reason]


@pytest.mark.parametrize(
    ("tool_choice", "engine_finish_reason", "finish_reason"),
    [
        ("auto", "stop", "tool_calls"),
        ("auto", "length", "length"),
        ("required", "stop", "tool_calls"),
        ("required", "length", "length"),
        (_NAMED_TOOL_CHOICE, "stop", "stop"),
        (_NAMED_TOOL_CHOICE, "length", "length"),
    ],
)
def test_nonstreaming_tool_choice_uses_hermes_parser(tool_choice, engine_finish_reason: str, finish_reason: str):
    choice = _full_choice(_hermes_call("get_weather"), tool_choice, finish_reason=engine_finish_reason)

    (call,) = choice.message.tool_calls
    assert call.function.name == "get_weather"
    assert call.function.arguments == '{"city": "Paris"}'
    assert choice.finish_reason == finish_reason


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_nonstreaming_tool_choice_reports_stop_for_text(tool_choice: str):
    choice = _full_choice("It is sunny.", tool_choice)

    assert (choice.message.content, choice.message.tool_calls) == ("It is sunny.", [])
    assert choice.finish_reason == "stop"


def test_nonstreaming_required_tool_choice_reports_tool_calls_for_json_schema_parsers():
    text = '[{"name": "get_weather", "parameters": {"city": "Paris"}}]'
    choice = _full_choice(text, "required", parser_cls=_JSON_PARSER)

    (call,) = choice.message.tool_calls
    assert (call.function.name, call.function.arguments) == ("get_weather", '{"city": "Paris"}')
    assert choice.finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["It is sunny.", '{"city": "Paris"}'])
async def test_named_tool_choice_returns_content_when_hermes_finds_no_call(text: str):
    choice = _full_choice(text, _NAMED_TOOL_CHOICE)
    assert (choice.message.tool_calls, choice.message.content, choice.finish_reason) == ([], text, "stop")

    chunks = await _stream(_text_outputs(_split(text, 5)), tool_choice=_NAMED_TOOL_CHOICE, parser_cls=_HERMES_PARSER)
    assert _assemble_tool_calls(chunks) == []
    assert "".join(choice["delta"].get("content") or "" for choice in _choices(chunks)) == text
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delta_size", [1, 7, 1000])
@pytest.mark.parametrize("parallel_tool_calls", [None, False])
@pytest.mark.parametrize(
    "text",
    [
        _hermes_call("get_time", "Rome") + _hermes_call("get_weather"),
        _hermes_call("get_weather") + _hermes_call("get_time", "Rome"),
        _hermes_call("get_weather") + _hermes_call("get_weather", "Rome"),
        _hermes_call("my_get_weather", "Rome") + _hermes_call("get_weather_v2", "Rome") + _hermes_call("get_weather"),
    ],
    ids=["other_first", "other_last", "named_twice", "similar_names"],
)
async def test_named_tool_choice_returns_only_the_first_call_to_the_named_tool(
    text: str, parallel_tool_calls: bool | None, delta_size: int
):
    choice = _full_choice(text, _NAMED_TOOL_CHOICE, parallel_tool_calls)
    (call,) = choice.message.tool_calls
    assert (call.function.name, json.loads(call.function.arguments)) == ("get_weather", {"city": "Paris"})
    assert choice.finish_reason == "stop"

    chunks = await _stream(
        _text_outputs(_split(text, delta_size)),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
        enable_auto_tools=True,
        parallel_tool_calls=parallel_tool_calls,
    )
    (streamed,) = _assemble_tool_calls(chunks)
    assert (streamed["names"], json.loads(streamed["arguments"])) == (["get_weather"], {"city": "Paris"})
    assert len(streamed["ids"]) == 1
    deltas = [delta for choice in _choices(chunks) for delta in choice["delta"].get("tool_calls") or []]
    assert {delta["index"] for delta in deltas} == {0}
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delta_size", [1, 7, 1000])
@pytest.mark.parametrize("parallel_tool_calls", [None, False])
async def test_named_tool_choice_fails_when_only_another_tool_is_called(
    parallel_tool_calls: bool | None, delta_size: int
):
    text = _hermes_call("get_time")
    with pytest.raises(GenerationError, match="get_weather"):
        _full_choice(text, _NAMED_TOOL_CHOICE, parallel_tool_calls)

    chunks = await _stream(
        _text_outputs(_split(text, delta_size)),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
        parallel_tool_calls=parallel_tool_calls,
        expect_error=True,
    )
    assert _assemble_tool_calls(chunks) == []
    assert _finish_reasons(chunks) == []
    assert chunks[-1]["error"]["code"] == 500
    assert "get_weather" in chunks[-1]["error"]["message"]


@pytest.mark.asyncio
async def test_named_tool_choice_fails_when_audio_follows_a_call_to_another_tool():
    chunks = await _stream(
        [*_text_outputs([_hermes_call("get_time")]), _audio_output()],
        modalities=["text", "audio"],
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
        expect_error=True,
    )
    assert _assemble_tool_calls(chunks) == []
    assert chunks[-1]["error"]["code"] == 500


@pytest.mark.asyncio
async def test_named_tool_choice_fails_when_only_another_tool_is_called_after_reasoning():
    chunks = await _stream(
        [
            make_text_omni_output(text="thinking", token_ids=[7], num_prompt_tokens=0),
            make_text_omni_output(text="</think>", token_ids=[0], num_prompt_tokens=0),
            make_text_omni_output(
                text=_hermes_call("get_time"), token_ids=[8], finish_reason="stop", num_prompt_tokens=0
            ),
        ],
        reasoning_parser=_StatefulThinkReasoningParser(MagicMock()),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
        expect_error=True,
    )
    assert "".join(choice["delta"].get("reasoning") or "" for choice in _choices(chunks)) == "thinking"
    assert _assemble_tool_calls(chunks) == []
    assert _finish_reasons(chunks) == []
    assert "get_weather" in chunks[-1]["error"]["message"]


@pytest.mark.asyncio
async def test_named_tool_choice_returns_an_error_response_when_only_another_tool_is_called():
    async def generate(**_kwargs):
        yield make_text_omni_output(text=_hermes_call("get_time"), finish_reason="stop")

    serving = _tool_choice_serving("hermes")
    serving.engine_client.generate = generate
    request = _request(tool_choice=_NAMED_TOOL_CHOICE)
    request.stream = False

    response = await serving._create_chat_completion(request)

    assert isinstance(response, ErrorResponse)
    assert (response.error.code, response.error.type) == (500, "InternalServerError")
    assert "get_weather" in response.error.message


@pytest.mark.asyncio
async def test_named_tool_choice_n2_fails_when_one_choice_only_calls_another_tool():
    named, other = _hermes_call("get_weather"), _hermes_call("get_time")
    serving = build_serving_chat()
    serving.parser_cls = _HERMES_PARSER
    request = _request(2, tool_choice=_NAMED_TOOL_CHOICE)
    request.stream = False
    result = make_text_omni_output(text=named, finish_reason="stop")
    result.outputs.append(make_text_omni_output(text=other, finish_reason="stop", index=1).outputs[0])
    with pytest.raises(GenerationError):
        serving._create_text_choice(request, result, MagicMock(), [], "assistant")

    chunks = await _stream(
        _text_outputs([named]) + _text_outputs([other], index=1),
        n=2,
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
        expect_error=True,
    )
    assert [call["names"] for call in _assemble_tool_calls(chunks)] == [["get_weather"]]
    assert _assemble_tool_calls(chunks, index=1) == []
    assert (_finish_reasons(chunks), _finish_reasons(chunks, index=1)) == (["stop"], [])


@pytest.mark.asyncio
async def test_named_tool_choice_n2_keeps_text_in_the_other_choice():
    chunks = await _stream(
        _text_outputs([_hermes_call("get_weather")]) + _text_outputs(["It is sunny."], index=1),
        n=2,
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
    )
    assert [call["names"] for call in _assemble_tool_calls(chunks)] == [["get_weather"]]
    assert _assemble_tool_calls(chunks, index=1) == []
    assert "".join(choice["delta"].get("content") or "" for choice in _choices(chunks, index=1)) == "It is sunny."
    assert (_finish_reasons(chunks), _finish_reasons(chunks, index=1)) == (["stop"], ["stop"])


@pytest.mark.asyncio
@pytest.mark.parametrize("delta_size", [7, 1000])
async def test_named_tool_choice_keeps_text_before_the_call(delta_size: int):
    text = "Let me check." + _hermes_call("get_time") + _hermes_call("get_weather")
    choice = _full_choice(text, _NAMED_TOOL_CHOICE)
    assert choice.message.content == "Let me check."

    chunks = await _stream(
        _text_outputs(_split(text, delta_size)), tool_choice=_NAMED_TOOL_CHOICE, parser_cls=_HERMES_PARSER
    )
    assert "".join(choice["delta"].get("content") or "" for choice in _choices(chunks)) == "Let me check."
    assert [call["names"] for call in _assemble_tool_calls(chunks)] == [["get_weather"]]


@pytest.mark.asyncio
async def test_named_tool_choice_ignores_spaces_around_the_name():
    text = _hermes_call(" get_weather ")
    (call,) = _full_choice(text, _NAMED_TOOL_CHOICE).message.tool_calls
    assert call.function.name == "get_weather"

    chunks = await _stream(_text_outputs(_split(text, 7)), tool_choice=_NAMED_TOOL_CHOICE, parser_cls=_HERMES_PARSER)
    (streamed,) = _assemble_tool_calls(chunks)
    assert (streamed["names"], json.loads(streamed["arguments"])) == (["get_weather"], {"city": "Paris"})


@pytest.mark.asyncio
@pytest.mark.parametrize("delta_size", [1, 7, 1000])
@pytest.mark.parametrize(
    "call",
    [
        '{"arguments":{"city":"Paris"},"name":"get_weather"}',
        '{"name":"get_weather","arguments":{"city":"Paris"},"id":"x"}',
        '{"arguments":{"name":"Alice","city":"Paris"},"name":"get_weather"}',
    ],
    ids=["arguments_first", "key_after_arguments", "name_inside_arguments"],
)
async def test_named_tool_choice_streams_the_same_arguments_as_the_full_response(call: str, delta_size: int):
    text = f"<tool_call>{call}</tool_call>"
    (expected,) = _full_choice(text, _NAMED_TOOL_CHOICE).message.tool_calls

    chunks = await _stream(
        _text_outputs(_split(text, delta_size)), tool_choice=_NAMED_TOOL_CHOICE, parser_cls=_HERMES_PARSER
    )
    (streamed,) = _assemble_tool_calls(chunks)
    assert (streamed["names"], streamed["arguments"]) == (["get_weather"], expected.function.arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize("delta_size", [1, 7, 1000])
@pytest.mark.parametrize(
    ("text", "finish_reason"),
    [
        ('<tool_call>{"name":"get_weather","arguments":{"city":"Paris",}}</tool_call>', "stop"),
        ('Ok <tool_call>{"name":"get_weather","arguments":{"city":"Par', "length"),
        (_hermes_call("get_weather") + '<tool_call>{"name":"get_time","argu', "length"),
    ],
    ids=["bad_json", "cut_off", "second_call_cut_off"],
)
async def test_named_tool_choice_streams_the_text_when_no_call_can_be_parsed(
    text: str, finish_reason: str, delta_size: int
):
    choice = _full_choice(text, _NAMED_TOOL_CHOICE, finish_reason=finish_reason)

    chunks = await _stream(
        _text_outputs(_split(text, delta_size), final_finish_reason=finish_reason),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
    )
    assert _assemble_tool_calls(chunks) == []
    assert "".join(delta["delta"].get("content") or "" for delta in _choices(chunks)) == choice.message.content
    assert _finish_reasons(chunks) == [finish_reason]


@pytest.mark.asyncio
async def test_named_tool_choice_returns_no_call_when_reasoning_never_ends():
    chunks = await _stream(
        [
            make_text_omni_output(
                text=_hermes_call("get_weather"), token_ids=[7], finish_reason="length", num_prompt_tokens=0
            )
        ],
        reasoning_parser=_StatefulThinkReasoningParser(MagicMock()),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
    )
    assert _assemble_tool_calls(chunks) == []
    assert _finish_reasons(chunks) == ["length"]


@pytest.mark.asyncio
async def test_named_tool_choice_ignores_a_call_drafted_while_reasoning():
    chunks = await _stream(
        [
            make_text_omni_output(text=_hermes_call("get_weather", "Rome"), token_ids=[7], num_prompt_tokens=0),
            make_text_omni_output(text="</think>", token_ids=[0], num_prompt_tokens=0),
            make_text_omni_output(
                text=_hermes_call("get_weather"), token_ids=[8], finish_reason="stop", num_prompt_tokens=0
            ),
        ],
        reasoning_parser=_StatefulThinkReasoningParser(MagicMock()),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
    )
    (streamed,) = _assemble_tool_calls(chunks)
    assert json.loads(streamed["arguments"]) == {"city": "Paris"}


@pytest.mark.asyncio
async def test_named_tool_choice_adds_no_text_when_the_streamed_text_differs_from_the_full_text():
    class _SkippingToolParser(ToolParser):
        supports_required_and_named = False

        def extract_tool_calls_streaming(self, *args, **kwargs):
            return DeltaMessage(content="Done.")

        def extract_tool_calls(self, *args, **kwargs):
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content="Skipped. Done.")

    chunks = await _stream(
        _text_outputs(["Skipped. Done."]),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=SimpleNamespace(tool_parser_cls=_SkippingToolParser, reasoning_parser_cls=None),
    )
    assert "".join(choice["delta"].get("content") or "" for choice in _choices(chunks)) == "Done."


@pytest.mark.parametrize("tool_choice", ["auto", _NAMED_TOOL_CHOICE])
def test_nonstreaming_tool_choice_reports_stop_when_the_parser_returns_no_call(tool_choice):
    class _UnfinishedCallToolParser(ToolParser):
        supports_required_and_named = False

        def extract_tool_calls(self, *args, **kwargs):
            return ExtractedToolCallInformation(tools_called=True, tool_calls=[], content="unfinished")

    parser_cls = SimpleNamespace(tool_parser_cls=_UnfinishedCallToolParser, reasoning_parser_cls=None)
    choice = _full_choice("unfinished", tool_choice, parser_cls=parser_cls)
    assert (choice.message.tool_calls, choice.message.content, choice.finish_reason) == ([], "unfinished", "stop")


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "abort"])
async def test_named_tool_choice_keeps_finish_reason_when_cut_off_after_another_tool(finish_reason: str):
    text = _hermes_call("get_time")
    choice = _full_choice(text, _NAMED_TOOL_CHOICE, finish_reason=finish_reason)
    assert (choice.message.tool_calls, choice.finish_reason) == ([], finish_reason)

    chunks = await _stream(
        _text_outputs(_split(text, 7), final_finish_reason=finish_reason),
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
    )
    assert _assemble_tool_calls(chunks) == []
    assert _finish_reasons(chunks) == [finish_reason]


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "finish_reason"), [("", "stop"), (_hermes_call("get_time"), "length")])
async def test_nonstreaming_named_tool_choice_fails_when_audio_is_skipped_and_nothing_is_left(
    text: str, finish_reason: str
):
    serving = build_serving_chat()
    serving.parser_cls = _HERMES_PARSER
    request = _request(modalities=["text", "audio"], tool_choice=_NAMED_TOOL_CHOICE)
    request.stream = False
    audio = _audio_output()
    audio.outputs[0].multimodal_output = {"skip_generation": True}

    async def results():
        yield make_text_omni_output(text=text, finish_reason=finish_reason)
        yield audio

    response = await serving.chat_completion_full_generator(
        request, results(), "test-req", "test-model", [], MagicMock(), MagicMock()
    )
    assert isinstance(response, ErrorResponse)
    assert response.error.code == 400
    assert "no audio was produced" in response.error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", ["auto", "required"])
@pytest.mark.parametrize(("parallel_tool_calls", "names"), [(None, ["get_time", "get_weather"]), (False, ["get_time"])])
async def test_auto_and_required_tool_choice_keep_calls_to_every_tool(
    tool_choice: Literal["auto", "required"], parallel_tool_calls: bool | None, names: list[str]
):
    text = _hermes_call("get_time") + _hermes_call("get_weather")
    choice = _full_choice(text, tool_choice, parallel_tool_calls)
    assert [call.function.name for call in choice.message.tool_calls] == names

    chunks = await _stream(
        _text_outputs(_split(text, 7)),
        tool_choice=tool_choice,
        parser_cls=_HERMES_PARSER,
        enable_auto_tools=tool_choice == "auto",
        parallel_tool_calls=parallel_tool_calls,
    )
    assert [call["names"] for call in _assemble_tool_calls(chunks)] == [[name] for name in names]


@pytest.mark.asyncio
async def test_named_tool_choice_n2_selects_calls_per_choice():
    first = _text_outputs(_split(_hermes_call("get_time") + _hermes_call("get_weather"), 7), index=0)
    second = _text_outputs(_split(_hermes_call("get_weather", "Rome") + _hermes_call("get_time"), 7), index=1)
    chunks = await _stream(
        [output for pair in zip(first, second, strict=True) for output in pair],
        n=2,
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_HERMES_PARSER,
    )
    for index, city in enumerate(("Paris", "Rome")):
        (call,) = _assemble_tool_calls(chunks, index)
        assert (call["names"], json.loads(call["arguments"])) == (["get_weather"], {"city": city})


def test_nonstreaming_named_tool_choice_keeps_plain_arguments_for_json_schema_parsers():
    choice = _full_choice('{"city": "Paris"}', _NAMED_TOOL_CHOICE, parser_cls=_JSON_PARSER)

    (call,) = choice.message.tool_calls
    assert (call.function.name, call.function.arguments) == ("get_weather", '{"city": "Paris"}')


@pytest.mark.asyncio
async def test_named_tool_choice_n2_numbers_tool_calls_per_choice():
    first = _text_outputs(['{"city": ', '"Paris"}'], index=0)
    second = _text_outputs(['{"city": ', '"Rome"}'], index=1)
    chunks = await _stream(
        [first[0], second[0], first[1], second[1]],
        n=2,
        tool_choice=_NAMED_TOOL_CHOICE,
        parser_cls=_JSON_PARSER,
    )

    for index, city in enumerate(("Paris", "Rome")):
        calls = [call for choice in _choices(chunks, index) for call in choice["delta"].get("tool_calls") or []]
        assert [call["index"] for call in calls] == [0, 0]
        assert calls[0]["function"]["name"] == "get_weather"
        assert "".join(call["function"]["arguments"] for call in calls) == f'{{"city": "{city}"}}'


@pytest.mark.asyncio
async def test_required_tool_choice_propagates_structured_outputs_to_comprehension_stage():
    class _JsonRequiredToolParser(ToolParser):
        supports_required_and_named = True

        def extract_tool_calls(self, model_output, request):
            raise NotImplementedError

        def extract_tool_calls_streaming(self, *args, **kwargs):
            raise NotImplementedError

    from vllm.parser import DelegatingParser

    class _JsonParser(DelegatingParser):
        tool_parser_cls = _JsonRequiredToolParser

    serving = _tool_choice_serving()
    serving.parser_cls = _JsonParser
    request = _request()
    thinker = await _thinker_sampling(serving, request)

    assert request.structured_outputs is not None
    assert request.structured_outputs.json is not None
    assert thinker.structured_outputs == request.structured_outputs

    overridden = to_sampling_params_list(
        serving.engine_client,
        [{}, {}],
        request_overrides=serving._request_sampling_overrides(request),
    )
    assert overridden[0].structured_outputs == request.structured_outputs
    assert overridden[1].structured_outputs is None


def _tool_choice_serving(tool_parser: str | None = None) -> OmniOpenAIServingChat:
    defaults = [{"temperature": 0.4, "max_tokens": 512}, {"temperature": 0.9, "max_tokens": 1024}]
    engine_client = MagicMock()
    engine_client.errored = False
    engine_client.output_modalities = ["text", "audio"]
    engine_client.resolve_entry_stage_id.return_value = 0
    engine_client.get_diffusion_od_config.return_value = None
    engine_client.model_config.max_model_len = 4096
    engine_client.model_config.multimodal_config = None
    engine_client.model_config.is_encoder_decoder = False
    engine_client.stage_configs = [
        SimpleNamespace(
            stage_type="llm", is_comprehension=i == 0, model_config=SimpleNamespace(default_sampling_params=params)
        )
        for i, params in enumerate(defaults)
    ]
    engine_client.default_sampling_params_list = [SamplingParams(**params) for params in defaults]
    models = OpenAIServingModels(
        engine_client=engine_client,
        base_model_paths=[BaseModelPath(name="test-model", model_path="test-model")],
    )
    serving = build_serving_chat(
        engine_client=engine_client, models=models, enable_auto_tools=tool_parser is not None, tool_parser=tool_parser
    )
    serving.online_renderer.validate_chat_template.return_value = None
    serving.renderer.render_chat_async = AsyncMock(return_value=([[]], [{"prompt": "rendered"}]))
    return serving


async def _thinker_sampling(serving: OmniOpenAIServingChat, request: ChatCompletionRequest) -> SamplingParams:
    response = await serving._create_chat_completion(request)
    assert not isinstance(response, ErrorResponse)
    thinker, talker = serving.engine_client.generate.call_args.kwargs["sampling_params_list"]
    assert talker.structured_outputs is None
    return thinker


@pytest.mark.asyncio
async def test_non_required_stream_unaffected_when_scanners_unallocated():
    chunks = await _stream(
        _text_outputs(["hello ", "world"]),
        tool_choice="none",
        include_tools=False,
    )

    content = "".join(choice["delta"].get("content") or "" for choice in _choices(chunks))
    assert content == "hello world"
    assert _finish_reasons(chunks) == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize(
    ("choice", "parallel"),
    [("required", False), (_NAMED_TOOL_CHOICE, False), (_NAMED_TOOL_CHOICE, True)],
    ids=["required-single", "named-single", "named-parallel"],
)
async def test_hermes_forced_tool_choice_constrains_engine_sampling(stream: bool, choice: str | dict, parallel: bool):
    serving = _tool_choice_serving("hermes")
    serving.chat_completion_full_generator = AsyncMock()
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "Write one short sentence about cats."}],
        tools=[_tool("get_weather"), _tool("get_time")],
        tool_choice=choice,
        parallel_tool_calls=parallel,
        stream=stream,
    )

    thinker = await _thinker_sampling(serving, request)

    assert thinker.structured_outputs is not None
    tag = thinker.structured_outputs.structural_tag
    assert tag is not None
    assert json.loads(tag)["format"]["at_least_one"]
    assert "get_weather" in tag
    assert ("get_time" in tag) == (choice == "required")
    assert thinker.skip_special_tokens is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("choice", "parallel"), [("auto", False), ("none", False), ("required", True), ("required", None)]
)
async def test_hermes_unconstrained_tool_choice_preserves_sampling(choice, parallel):
    serving = _tool_choice_serving("hermes")
    request = _request(tool_choice=choice, parallel_tool_calls=parallel)

    thinker = await _thinker_sampling(serving, request)

    assert thinker.structured_outputs is None
    assert thinker.skip_special_tokens is (choice == "none")


@pytest.mark.asyncio
async def test_parser_receives_rendered_prompt_ids_before_adjustment(mocker):
    from vllm.inputs import tokens_input

    serving = _tool_choice_serving("hermes")
    serving.renderer.render_chat_async.return_value = ([[]], [tokens_input([17, 42, 9])])
    request = _request(parallel_tool_calls=False)
    parser = mocker.patch.object(serving, "_make_parser").return_value
    parser.adjust_request.return_value = request

    await _thinker_sampling(serving, request)

    parser.assert_has_calls([mocker.call.set_prompt_token_ids([17, 42, 9]), mocker.call.adjust_request(request)])


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["required", "auto"])
async def test_engine_samples_from_request_returned_by_parser(monkeypatch, choice):
    serving = _tool_choice_serving("hermes")
    parser_cls = serving.parser_cls if choice == "required" else serving.parser_cls.tool_parser_cls
    adjust_request = parser_cls.adjust_request

    def adjust_copy(parser, request):
        return adjust_request(parser, request.model_copy(deep=True))

    monkeypatch.setattr(parser_cls, "adjust_request", adjust_copy)
    request = _request(tool_choice=choice, parallel_tool_calls=False)
    request.skip_special_tokens = True

    thinker = await _thinker_sampling(serving, request)

    assert request.structured_outputs is None
    assert request.skip_special_tokens is True
    if choice == "required":
        assert thinker.structured_outputs is not None
        assert thinker.structured_outputs.structural_tag is not None
    else:
        assert thinker.structured_outputs is None
    assert thinker.skip_special_tokens is False
