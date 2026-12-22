# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real Omni client and runner, in-memory Mac and inference."""

import asyncio
import json

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("vllm")
from apps.vlive.backends.single_model.adapters.qwen import decision
from apps.vlive.backends.single_model.agent.tools import DesktopTools
from apps.vlive.backends.single_model.gateway import create_session
from vllm_omni.engine.duplex.session.tool_calls import ToolCallState

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize(
    "mode", ["ok", "reject", "interrupt", "close", "timeout", "malformed", "repeat", "early_interrupt"]
)
def test_desktop_runner(mode):
    async def run():
        sent: asyncio.Queue[dict] = asyncio.Queue()
        tools = [dict(function=dict(name="click"))]
        async with DesktopTools(tools, sent.put, timeout=0.1 if mode == "timeout" else 3) as client:
            s = create_session(sent.put, None, tools, desktop=client)

            async def propose(cid):
                fn = dict(name="click", arguments='{"x":170,"y":110}')
                s.result = (
                    decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[dict(id=cid, function=fn)]))),
                    "v1",
                )
                await s.publish()
                assert (await sent.get())["type"] == "response.created"

            async def reply(cid):
                output = (
                    "broken" if mode == "malformed" else json.dumps(dict(status="error" if mode == "reject" else "ok"))
                )
                await s.receive(
                    dict(
                        type="conversation.item.create",
                        item=dict(type="function_call_output", call_id=cid, output=output),
                    )
                )

            await propose("a")
            assert client.ledger.record("a").state == ToolCallState.PENDING
            if mode == "early_interrupt":
                await reply("a")
                assert s.waiting == "a" and not s.follow
                await s.receive(dict(type="input.clear"))
                await asyncio.sleep(0)
                assert client.ledger.record("a").state == ToolCallState.CANCELLED
                assert sent.empty() and not s.waiting
                return
            item = (await sent.get())["response"]["output"][0]
            assert item["call_id"] == "a"
            await reply("wrong")
            assert s.waiting == "a" and not s.follow
            await s.receive(dict(type="input_audio_buffer.append", event_id="a2", frame_id="v2", video_frames=["jpeg"]))
            assert s.image[0] == "v2" and not s.follow
            if mode == "close":
                return
            if mode == "interrupt":
                await s.receive(dict(type="input.clear"))
            if mode != "timeout":
                await reply("a")
            if mode in ("timeout", "malformed"):
                expected = "desktop_tool_failed" if mode == "timeout" else "invalid_desktop_receipt"
                assert (await sent.get())["error"]["code"] == expected
            if mode == "reject":
                assert (await sent.get())["type"] == "response.created"
                assert (await sent.get())["type"] == "response.output_text.delta"
                assert (await sent.get())["response"]["metadata"]["task_state"] == "rejected"
            assert not s.waiting
            expected_state = (
                ToolCallState.CANCELLED if mode in ("interrupt", "timeout", "malformed") else ToolCallState.ACCEPTED
            )
            assert client.ledger.record("a").state == expected_state
            assert not client.settle("a", s.tasks.epoch)
            assert s.follow == (mode in ("ok", "repeat"))
            if s.follow:
                assert s.execution.history[-1].receipt.accepted
                await reply("a")
                assert len(s.execution.history) == 1
            if mode == "repeat":
                await propose("b")
                assert "Blocked" in (await sent.get())["delta"]
                assert (await sent.get())["response"]["output"][0]["type"] == "message"
            assert sent.empty()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_review_uses_stacked_image_without_tools():
    import base64
    import io

    from PIL import Image

    from apps.vlive.backends.single_model.adapters.qwen import review_request
    from apps.vlive.core.desktop.evidence import ActionEvidence, Effect

    def picture(color):
        out = io.BytesIO()
        Image.new("RGB", (128, 80), color).save(out, format="JPEG")
        return base64.b64encode(out.getvalue()).decode()

    action = ActionEvidence("a", "v1", picture("black"), "click", (500, 500))
    body = review_request(action, picture("white"), {"type": "input_audio"}, Effect.CHANGED)
    assert "tools" not in body and body["response_format"]["type"] == "json_schema"
    schema = body["response_format"]["json_schema"]["schema"]
    assert "evidence" in schema["required"] and not schema["additionalProperties"]
    url = body["messages"][-1]["content"][1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as pair:
        assert pair.getpixel((10, 10))[0] < 10
        assert pair.getpixel((pair.width - 10, pair.height - 10))[0] > 240


def test_upstream_session_and_append_contract():
    from apps.vlive.backends.single_model.gateway import session_options, validate_append
    from vllm_omni.protocol.duplex import RealtimeProtocolError

    options = dict(audio={"input": {"format": {"type": "audio/pcm", "rate": 16000}}}, task_memory=[dict(text="old")])
    assert session_options(dict(type="session.update", session=options)) == options
    for bad in [
        dict(input_audio_format="wav"),
        dict(audio={"input": {"format": {"type": "audio/pcm", "rate": 24000}}}),
        dict(turn_detection={"type": "server_vad"}),
        dict(output_modalities=["audio"]),
        dict(tools=[dict(type="function", name="extension")] * 2),
    ]:
        with pytest.raises(RealtimeProtocolError):
            session_options(dict(type="session.update", session=bad))
    append = dict(
        event_id="a4",
        frame_id="v823",
        format="pcm_s16le",
        sample_rate_hz=16000,
        video_frames=["/9j/"],
        desktop_state={"app": "test"},
    )
    validate_append(append)
    assert append["frame_id"] == "v823" and append["desktop_state"] == {"app": "test"}
    for fields in [dict(format="wav"), dict(sample_rate_hz=48000), dict(video_frames=["corrupt"])]:
        with pytest.raises(RealtimeProtocolError):
            validate_append(dict(append, **fields))


def test_gateway_wire_preserves_observation_and_review():
    from apps.vlive.backends.single_model.gateway import wire_event

    created = wire_event(dict(type="response.created", response_id="r", frame_id="v7", voice_packet=42))
    delta = wire_event(dict(type="response.output_text.delta", response_id="r", delta="done"))
    review = dict(action_response="a", feedback_consumed=1, review_frame="v7")
    response = dict(id="r", status="completed", output=[], metadata=review)
    done = wire_event(dict(type="response.done", response=response))
    assert created["response"]["id"] == done["response"]["id"] == "r"
    assert created["frame_id"] == "v7" and created["voice_packet"] == 42
    assert delta["delta"] == "done" and done["response"]["metadata"] == review
    assert {e["response_id"] for e in (created, delta, done)} == {"r"}
    assert len({e["event_id"] for e in (created, delta, done)}) == 3


def test_gateway_realtime_envelopes_and_recovery():
    from aiohttp import test_utils, web

    from apps.vlive.backends.single_model.adapters.qwen import QwenAdapter
    from apps.vlive.backends.single_model.gateway import realtime
    from vllm_omni.clients.duplex import EventCollector

    async def run():
        app = web.Application()
        app["adapter"] = QwenAdapter
        app.router.add_get("/v1/realtime", realtime)
        async with test_utils.TestClient(test_utils.TestServer(app)) as client:
            ws = await client.ws_connect("/v1/realtime")
            await ws.send_json(dict(type="session.update", event_id="init", session=dict(input_audio_format="wav")))
            error = (await ws.receive_json())["error"]
            assert error["event_id"] == "init" and error["code"] == "unsupported_audio_format"
            assert error["type"] == "invalid_request_error"
            await ws.close()
            ws = await client.ws_connect("/v1/realtime")
            await ws.send_json(dict(type="session.update", session=dict(input_audio_format="pcm16")))
            created = await ws.receive_json()
            assert (
                created["type"] == "session.created" and created["session"]["capabilities"]["tool_mode"] == "declared"
            )
            collector = EventCollector()
            collector.add(created)
            await ws.send_json(dict(type="input_audio_buffer.append", event_id="a1", format="pcm_f32le"))
            invalid = await ws.receive_json()
            collector.add(invalid)
            assert invalid["error"]["event_id"] == "a1"
            await ws.send_json(dict(type="session.close"))
            closed = await ws.receive_json()
            assert closed["session_id"] == created["session"]["id"] and closed["event_id"]
            collector.add(closed)
            assert collector.count("error") == collector.count("session.closed") == 1
            await ws.close()

    asyncio.run(asyncio.wait_for(run(), timeout=10))


def test_tool_error_preserves_source_packet():
    from apps.vlive.backends.single_model.gateway import wire_event

    event = wire_event(dict(type="error", error=dict(code="invalid_tool_call"), voice_packet=425))
    assert event["voice_packet"] == 425
