# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming chat echo with template-rendered content."""

import asyncio

import pytest

from tests.helpers.serving_chat import (
    build_serving_chat,
    collect_stream,
    make_request,
    make_text_omni_output,
    parse_sse_chunks,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "role,content,echo,expected",
    [
        ("assistant", [{"type": "text", "text": "draft"}], True, "draft"),
        ("assistant", [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}], True, "a\nb"),
        ("assistant", [{"type": "image"}], True, ""),
        ("assistant", [], True, ""),
        ("assistant", "draft", True, "draft"),
        ("user", [{"type": "text", "text": "draft"}], True, ""),
        ("assistant", [{"type": "text", "text": "draft"}], False, ""),
    ],
)
def test_stream_echo_per_choice(mocker, role, content, echo, expected):
    serving = build_serving_chat()
    request = make_request(modalities=["text"], n=2)
    request.echo = echo

    async def outputs():
        for index in range(2):
            yield make_text_omni_output(index=index, text=f"next{index}", finish_reason="stop")

    stream = serving.chat_completion_stream_generator(
        request=request,
        result_generator=outputs(),
        request_id="test-req",
        model_name="test-model",
        conversation=[{"role": role, "content": content}],
        tokenizer=mocker.MagicMock(),
        request_metadata=mocker.MagicMock(),
    )
    lines = asyncio.run(collect_stream(stream))
    assert lines[-1] == "data: [DONE]\n\n"
    assert lines.count(lines[-1]) == 1
    chunks = parse_sse_chunks(lines)
    assert all("error" not in chunk for chunk in chunks)
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    assert {choice["index"] for choice in choices} == {0, 1}
    for index in range(2):
        items = [choice for choice in choices if choice["index"] == index]
        assert items[0]["delta"]["role"] == "assistant"
        text = [item["delta"].get("content") for item in items if item["delta"].get("content")]
        assert text == ([expected] if expected else []) + [f"next{index}"]
        assert [item["finish_reason"] for item in items if item.get("finish_reason")] == ["stop"]
