# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A Qwen call recovered from an unclosed ``<tool_call>`` stays in its turn's response.

The runner harness drives the real Qwen plugin with scripted stage outputs.
In the deferred case the turn is committed under ``listen_only`` while the
previous reply is still generating, so it is promoted without a precreated
response: the first PCM of the turn is what opens it.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness, types
from tests.engine.duplex.test_session_runner_nemotron_voicechat import error_codes, output_item
from vllm_omni.engine.duplex import commands
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_UNCLOSED_CALL = '<tool_call>\n{"name": "get_current_time", "arguments": {}}'
_TOOLS = [{"type": "function", "name": "get_current_time", "description": "Now"}]


def _encode(audio, sample_rate_hz, response_format, speed):
    del sample_rate_hz, response_format, speed
    return "AAAA" if np.asarray(audio).size else None


def _thinker(request_id: str, text: str, *, finished: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        finished=finished,
        outputs=[SimpleNamespace(text=text, token_ids=[], multimodal_output={})],
        multimodal_output={},
    )


def _codec(request_id: str, *, finished: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        finished=finished,
        outputs=[SimpleNamespace(text="", token_ids=[], multimodal_output={})],
        multimodal_output={"audio": np.full(2400, 0.1, dtype=np.float32), "sr": 24000},
    )


async def _open():
    plugin = Qwen3OmniDuplexPlugin(_encode)
    plugin.processor = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: "prompt")
    return await open_harness(
        plugin=plugin,
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        stage_count=3,
        modalities=("text", "audio"),
        auto_response=False,
        extra_body={"realtime_tools": _TOOLS},
    )


def _response_ids(events, wire_type: str) -> list[str]:
    return [event.response_id for event in events if event.type == wire_type]


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True], ids=["fresh", "deferred"])
async def test_recovered_call_and_terminal_pcm_share_one_response(deferred: bool) -> None:
    h = await _open()
    try:
        previous_response = None
        if deferred:
            await h.run(append_audio())
            assert error_codes(await h.run(commands.Commit(create_response=True))) == []
            previous = h.port.submissions[-1].context.request_id
            await h.deliver_and_settle(_thinker(previous, "Sure."), stage_id=0)
            await h.deliver_and_settle(_codec(previous), stage_id=2)
            previous_response = h.session.active_response_id
            assert previous_response is not None
        before = len(h.port.submissions)
        start = len(h.events)
        await h.run(append_audio())
        assert error_codes(await h.run(commands.Commit(create_response=True))) == []
        if deferred:
            assert len(h.port.submissions) == before, "the turn waits behind the reply still generating"
            await h.deliver_and_settle(_codec(previous, finished=True), stage_id=2)
        assert len(h.port.submissions) == before + 1
        request_id = h.port.submissions[-1].context.request_id

        await h.deliver_and_settle(_thinker(request_id, _UNCLOSED_CALL), stage_id=0)
        await h.deliver_and_settle(_thinker(request_id, "", finished=True), stage_id=0)
        await h.deliver_and_settle(_codec(request_id, finished=True), stage_id=2)
        turn = [
            event for event in h.events[start:] if getattr(event, "response_id", None) != previous_response
        ]

        assert error_codes(turn) == []
        created = _response_ids(turn, "response.created")
        done = [event for event in turn if event.type == "response.done"]
        assert len(created) == 1 and len(done) == 1, types(turn)
        response_id = created[0]
        assert done[0].response_id == response_id
        assert set(_response_ids(turn, "response.output_audio.delta")) == {response_id}
        calls = [
            event
            for event in turn
            if event.type == "response.output_item.done" and event.item.get("type") == "function_call"
        ]
        assert len(calls) == 1 and calls[0].response_id == response_id
        call_id = calls[0].item["call_id"]
        output = done[0].response["output"]
        assert [item.get("call_id") for item in output].count(call_id) == 1

        assert error_codes(await h.run(commands.CreateItem(item=output_item(call_id, "12:00")))) == []
        refused = await h.run(commands.CreateResponse())
        assert "response_already_active" in error_codes(refused)
        assert error_codes(await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))) == []
        follow_up = await h.run(commands.CreateResponse())
        assert error_codes(follow_up) == []
        follow_up_ids = _response_ids(follow_up, "response.created")
        assert len(follow_up_ids) == 1 and follow_up_ids[0] != response_id
    finally:
        await close_harness(h)
