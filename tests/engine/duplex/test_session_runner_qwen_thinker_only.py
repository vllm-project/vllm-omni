# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The session runner driven by the Qwen3-Omni plugin on the Thinker-only pipeline."""

import ast
from types import SimpleNamespace

import pytest

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness, types
from tests.engine.duplex.test_session_runner_nemotron_voicechat import error_codes, output_item
from tests.engine.duplex.test_session_runner_qwen_tool_recovery import _thinker
from vllm_omni.engine.duplex import commands
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin
from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_DUPLEX_THINKER_ONLY_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PIXEL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
_CLICK = {"type": "function", "name": "click", "description": "Click", "parameters": {"type": "object"}}


@pytest.mark.asyncio
async def test_picture_and_speech_turn_publishes_a_tool_call_then_a_text_reply() -> None:
    plugin = Qwen3OmniDuplexPlugin(lambda *args: pytest.fail("a Thinker-only session has no audio to encode"))
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: repr(messages))
    plugin.configure_pipeline(QWEN3_OMNI_DUPLEX_THINKER_ONLY_PIPELINE)
    assert plugin.deployment_capabilities(max_sessions=1).supported_output_modalities == {"text"}
    h = await open_harness(
        plugin=plugin,
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        stage_count=1,
        auto_response=False,
        extra_body={"realtime_tools": [_CLICK]},
    )

    async def reply(text: str):
        request_id = h.port.submissions[-1].context.request_id
        events = await h.deliver_and_settle(_thinker(request_id, text), stage_id=0)
        events += await h.deliver_and_settle(_thinker(request_id, "", finished=True), stage_id=0)
        assert error_codes(events) == []
        assert not any("audio" in kind for kind in types(events)), types(events)
        (done,) = [event for event in events if event.type == "response.done"]
        assert done.status == "completed"
        return done.response["output"][-1]

    try:
        picture = {"type": "input_image", "image_url": _PIXEL}
        item = {"id": "item_picture", "type": "message", "role": "user", "content": [picture]}
        assert error_codes(await h.run(commands.CreateItem(item=item))) == []
        await h.run(append_audio())
        assert error_codes(await h.run(commands.Commit(create_response=True))) == []
        assert set(h.port.submissions[-1].prompt["multi_modal_data"]) == {"image", "audio"}

        call = await reply('<tool_call>\n{"name": "click", "arguments": {"x": 1, "y": 2}}\n</tool_call>')
        assert (call["type"], call["name"]) == ("function_call", "click")

        assert error_codes(await h.run(commands.CreateItem(item=output_item(call["call_id"], "clicked")))) == []
        assert error_codes(await h.run(commands.CreateResponse())) == []
        messages = ast.literal_eval(h.port.submissions[-1].prompt["prompt"])
        assert [message["content"] for message in messages if message["role"] == "tool"] == ["clicked"]

        message = await reply("Done.")
        assert [part["text"] for part in message["content"]] == ["Done."]
    finally:
        await close_harness(h)
