# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Function-tool protocol tests for Ming3's manual-turn Realtime connection."""

import copy
import json
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.ming3_realtime import Ming3RealtimeConnection

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]

MODEL = "test-ming3-model"
TOOL = {
    "type": "function",
    "name": "press",
    "description": "Press the named button",
    "parameters": {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
    },
}
CALL_ID = "native-call-press"


class FakeServing:
    def __init__(self):
        self.events = []
        self.requests = []

    def _is_model_supported(self, model):
        return True

    async def create_chat_completion(self, request):
        self.requests.append(request)

        async def stream():
            for line in self.events:
                yield line

        return stream()


def sse(delta, finish_reason=None):
    return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish_reason}]}) + "\n"


def tool_chunks():
    return [
        sse(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": CALL_ID,
                        "type": "function",
                        "function": {"name": "press", "arguments": ""},
                    }
                ],
            }
        ),
        sse({"tool_calls": [{"index": 0, "function": {"arguments": '{"id": "btn'}}]}),
        sse({"tool_calls": [{"index": 0, "function": {"arguments": '_online"}'}}]}),
        sse({}, "tool_calls"),
        "data: [DONE]\n",
    ]


async def make_connection(serving, **session_overrides):
    connection = Ming3RealtimeConnection(SimpleNamespace(query_params={"model": MODEL}), serving)
    connection._is_connected = True
    connection._is_model_validated = True
    connection.generation_task = None
    connection.events = []

    async def capture(payload):
        connection.events.append(json.loads(json.dumps(payload)))

    connection.send_json = capture
    session = {
        "audio": {"input": {"turn_detection": None}},
        "output_modalities": ["audio"],
        **session_overrides,
    }
    await connection._update_session({"type": "session.update", "session": session})
    return connection


async def test_session_tools_are_validated_and_persisted():
    connection = await make_connection(FakeServing(), tools=[TOOL], tool_choice="auto")

    assert connection._session["tools"] == [TOOL]
    assert connection._session["tool_choice"] == "auto"
    updated = connection.events[-1]
    assert updated["session"]["tools"] == [TOOL]

    with pytest.raises(ValueError, match="tools.*array"):
        await connection._update_session(
            {
                "type": "session.update",
                "session": {"audio": {"input": {"turn_detection": None}}, "tools": {}},
            }
        )
    assert connection._session["tools"] == [TOOL]


async def test_fragmented_native_tool_call_and_matching_result():
    serving = FakeServing()
    serving.events = tool_chunks()
    connection = await make_connection(serving, tools=[TOOL], tool_choice="auto")

    await connection._respond(copy.deepcopy(connection._session), {})

    request = serving.requests[-1].model_dump(exclude_none=True)
    assert request["tool_choice"] == "auto"
    assert request["tools"][0]["function"]["name"] == "press"
    assert request["tools"][0]["function"]["parameters"] == TOOL["parameters"]

    added = [event["item"] for event in connection.events if event["type"] == "response.output_item.added"]
    assert [item["type"] for item in added] == ["function_call"]
    fragments = [
        event["delta"] for event in connection.events if event["type"] == "response.function_call_arguments.delta"
    ]
    assert "".join(fragments) == '{"id": "btn_online"}'
    assert connection._messages[-1]["tool_calls"][0]["function"]["arguments"] == '{"id": "btn_online"}'

    completed = [event["response"] for event in connection.events if event["type"] == "response.done"]
    assert len(completed) == 1
    assert completed[0]["status"] == "completed"
    assert [item["type"] for item in completed[0]["output"]] == ["function_call"]

    with pytest.raises(ValueError, match="Unknown"):
        await connection._add_item(
            {"type": "function_call_output", "call_id": "unknown-call", "output": {"mock": True}}
        )

    await connection._add_item({"type": "function_call_output", "call_id": CALL_ID, "output": {"mock": True}})
    assert connection._messages[-1]["role"] == "tool"
    assert connection._messages[-1]["tool_call_id"] == CALL_ID
    assert json.loads(connection._messages[-1]["content"]) == {"mock": True}
    with pytest.raises(ValueError, match="Unknown"):
        await connection._add_item(
            {"type": "function_call_output", "call_id": CALL_ID, "output": {"mock": True}}
        )


async def test_tool_choice_none_preserves_text_responses():
    serving = FakeServing()
    serving.events = [sse({"content": "plain response"}), sse({}, "stop"), "data: [DONE]\n"]
    connection = await make_connection(serving, tools=[TOOL], tool_choice="none", output_modalities=["text"])

    await connection._respond(copy.deepcopy(connection._session), {})

    request = serving.requests[-1]
    assert not request.tools
    assert request.tool_choice is None
    text_deltas = [event["delta"] for event in connection.events if event["type"] == "response.output_text.delta"]
    assert "".join(text_deltas) == "plain response"
    done = [event["response"] for event in connection.events if event["type"] == "response.done"][-1]
    assert done["status"] == "completed"
    assert done["output"][0]["type"] == "message"
    assert done["output"][0]["content"][0]["text"] == "plain response"
