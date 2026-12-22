# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise real Duplex memory classes and resume handshakes without a GPU."""

import asyncio
import base64
import io

import pytest

pytest.importorskip("vllm")
from aiohttp import test_utils, web
from PIL import Image

from apps.vlive.backends.single_model.adapters.qwen import QwenAdapter
from apps.vlive.backends.single_model.gateway import realtime
from apps.vlive.backends.single_model.session.memory import OmniTaskContext
from apps.vlive.backends.single_model.session.resume import STORE, ResumeStore

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_visual_history_retires_only_current_sources():
    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (40, 40)).save(buf, format="JPEG")
        jpeg = base64.b64encode(buf.getvalue()).decode()
        mem = OmniTaskContext([])
        for i in range(1, 21):
            mem.record(i, text=str(i))
            await mem.remember(i, f"v{i}", jpeg, f"fact-{i}.")
        assert mem.visual.memory.long_term
        before = mem.snapshot
        assert len(mem.frames) == len(before.messages) == 12
        assert "fact-20." in str(mem.prior(21)) and "fact-8." not in str(mem.prior(21))
        assert "fact-20." not in str(mem.prior(20))
        assert jpeg not in str(mem.prior(21))
        mem.record(20, text="corrected")
        assert "fact-20." not in str(mem.prior(21))
        assert "fact-19." in str(mem.prior(21))
        assert before.messages[-1]["text"] == "20"
        assert mem.snapshot.source_revisions[-1] > before.source_revisions[-1]

    asyncio.run(run())


def test_context_resume_rotates_credentials_without_replaying_actions():
    from apps.vlive.backends.single_model.adapters.protocol import Decision, Transcript

    class Adapter(QwenAdapter):
        async def transcribe(self, pcm, classify):
            return Transcript("operation", "request")

        async def decide(self, request):
            assert not request.steps
            return Decision(call=dict(id="pending", function=dict(name="click", arguments='{"x":10,"y":20}')))

    async def run():
        app = web.Application()
        app["adapter"] = Adapter
        store = app[STORE] = ResumeStore(grace=0.3)
        app.on_cleanup.append(store.shutdown)
        app.router.add_get("/ws", realtime)
        async with test_utils.TestClient(test_utils.TestServer(app)) as client:

            async def connect(event):
                ws = await client.ws_connect("/ws")
                await ws.send_json(event)
                return ws, await ws.receive_json(timeout=3)

            update = dict(
                type="session.update",
                session=dict(
                    context_resume=True,
                    tools=[dict(type="function", name="click")],
                    task_memory=[dict(text="first")],
                    input_audio_transcription=dict(model="vlive-solo"),
                ),
            )
            ws, created = await connect(update)
            sid = created["session"]["id"]
            resume = dict(
                type="session.resume",
                session_id=sid,
                resume_token=created["resume_token"],
                last_received_server_event_seq=0,
            )
            _, rejected = await connect(resume)
            assert rejected["type"] == "error"
            buf = io.BytesIO()
            Image.new("RGB", (40, 40)).save(buf, format="JPEG")
            jpeg = base64.b64encode(buf.getvalue()).decode()
            pcm = bytes([0, 3]) * 320 * 6 + bytes(640 * 16)
            frame = dict(type="input_audio_buffer.append", event_id="a22", frame_id="v5", video_frames=[jpeg])
            await ws.send_json(dict(frame, audio=base64.b64encode(pcm).decode()))
            proposal = None
            while True:
                event = await ws.receive_json(timeout=3)
                assert event["type"] != "error"
                if event["type"] == "response.created":
                    assert event["frame_id"] == "v5" and event["voice_packet"] == 6
                    proposal = event["response"]["id"]
                if event["type"] == "response.done":
                    assert proposal and event["response_id"] == proposal == event["response"]["id"]
                    assert event["event_id"]
                    assert event["response"]["output"][0]["call_id"] == "pending"
                    break
            await ws.close()
            await asyncio.sleep(0.02)
            assert store.pending[sid][0].memory.prior(1) == [dict(text="first")]
            for bad in (dict(resume, resume_token="invalid"), dict(resume, last_received_server_event_seq=1)):
                _, rejected = await connect(bad)
                assert rejected["type"] == "error" and created["resume_token"] not in str(rejected)
            ws, new = await connect(resume)
            assert new["type"] == "session.resumed" and new["session"]["id"] == sid
            assert new["resume_token"] != resume["resume_token"]
            item = dict(type="function_call_output", call_id="pending", output='{"status":"ok","evidence":"posted"}')
            await ws.send_json(dict(type="conversation.item.create", item=item))
            await ws.send_json(dict(frame, frame_id="v6"))

            await ws.send_json(dict(frame, audio=base64.b64encode(pcm).decode()))
            assert (await ws.receive_json(timeout=3))["error"]["code"] == "bad_event"
            await ws.close()
            await asyncio.sleep(0.02)
            _, rejected = await connect(resume)
            assert rejected["type"] == "error"
            ws, final = await connect(dict(resume, resume_token=new["resume_token"]))
            await ws.send_json({"type": "session.close"})
            assert (await ws.receive_json(timeout=3))["type"] == "session.closed"
            await ws.close()
            _, rejected = await connect(dict(resume, resume_token=final["resume_token"]))
            assert rejected["type"] == "error"
            ws, created = await connect(update)
            await ws.close()
            await asyncio.sleep(0.4)
            assert not store.pending
            _, rejected = await connect(
                dict(resume, session_id=created["session"]["id"], resume_token=created["resume_token"])
            )
            assert rejected["type"] == "error"

    asyncio.run(run())


def test_review_is_bound_to_the_observed_frame_and_reaches_following_model_request():
    from apps.vlive.backends.single_model.adapters.protocol import Decision
    from apps.vlive.backends.single_model.session.runtime import AgentSession
    from apps.vlive.core.desktop.evidence import Effect
    from apps.vlive.core.desktop.state import DesktopState

    async def run():
        buf = io.BytesIO()
        Image.new("RGB", (40, 40)).save(buf, format="JPEG")
        jpeg = base64.b64encode(buf.getvalue()).decode()
        entered, release = asyncio.Event(), asyncio.Event()
        events = []

        async def send(event):
            events.append(event)

        class Model:
            async def review(self, request, action, effect):
                assert effect == Effect.FRONTMOST and request.steps
                entered.set()
                await release.wait()
                return "matched", "visible evidence"

        memory = OmniTaskContext([])
        session = AgentSession(
            send, Model(), [dict(function=dict(name="open_app"))], transcribe=True, task_memory=memory
        )
        session.last_voice = session.packet = 7
        session.utterance.quiet = 16
        memory.record(7, text="goal", kind="request")
        session.image = ("v1", jpeg)
        session.frame_index = 1
        session.ui = DesktopState.read(dict(app="A"))
        session.source_ui = session.ui
        session.SETTLE = 0
        session.result = (
            Decision(call=dict(id="abc", function=dict(name="open_app", arguments='{"name":"Example"}'))),
            "v1",
        )
        await session.publish()
        item = dict(type="function_call_output", call_id="abc", output='{"status":"ok","evidence":"app_frontmost"}')
        await session.accept(dict(type="conversation.item.create", item=item))
        for frame in ("v2", "v3"):
            await session.receive(
                dict(
                    type="input_audio_buffer.append",
                    event_id="a7",
                    frame_id=frame,
                    video_frames=[jpeg],
                    desktop_state=dict(app="Example"),
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=1)
        release.set()
        await session.observer
        await session.close()
        assert events[-1]["response"]["metadata"]["review_frame"] == "v2"
        assert memory.frames[7][0] == "v2"

        async def infer(body):
            assert "visible evidence" in str(body["messages"][-1])
            assert "visible evidence" not in str(body["messages"][0])
            return dict(finish_reason="stop", message=dict(content="done"))

        session.last_voice = 8
        session.source = ("v4", jpeg)
        await QwenAdapter(infer).decide(session.model_input())

    asyncio.run(run())
