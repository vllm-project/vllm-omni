# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Trace real HTTP and Duplex boundaries with a simulated model and device."""

import asyncio
import base64
import io
import json
import uuid

import pytest

pytest.importorskip("aiohttp")
from aiohttp import ClientSession, test_utils, web
from PIL import Image

from apps.vlive.backends.single_model.adapters.qwen import QwenAdapter
from apps.vlive.backends.single_model.gateway import chat_completion, realtime
from apps.vlive.backends.single_model.session.journal import Journal, model_scope

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_trace_permissions_and_model_failure(tmp_path, monkeypatch):
    async def run():
        sid = uuid.uuid4().hex
        monkeypatch.delenv("VLIVE_TRACE_DIR", raising=False)
        disabled = Journal(sid, None)
        assert disabled.writer is None
        root = tmp_path / "private"
        root.mkdir()
        root.chmod(0o755)
        monkeypatch.setenv("VLIVE_TRACE_MODE", "full")
        monkeypatch.setenv("VLIVE_TRACE_DIR", str(root))
        with pytest.raises(PermissionError):
            Journal(sid, 1)
        root.chmod(0o700)
        journal = Journal(sid, 2)

        async def error(request):
            return web.Response(status=400, text="invalid tool", headers={"Set-Cookie": "secret"})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", error)
        async with test_utils.TestServer(app) as server, ClientSession() as http:
            body = dict(messages=[dict(content="original")])
            with model_scope("decide", 12, "v3"), pytest.raises(Exception, match="400"):
                await chat_completion(http, str(server.make_url("/")).rstrip("/"), "test", body, journal)
            body["messages"][0]["content"] = "changed"
        await journal.close()
        rows = list(map(json.loads, journal.path.read_text().splitlines()))
        assert [r["event"] for r in rows] == [
            "connected",
            "model_request",
            "model_response",
            "model_error",
            "trace_end",
        ]
        assert rows[1]["request_id"] == rows[2]["request_id"] == rows[3]["request_id"]
        assert rows[1]["voice_packet"] == 12 and rows[1]["frame_id"] == "v3"
        assert "original" in rows[1]["body"] and rows[2]["body"] == "invalid tool"
        assert "secret" not in str(rows) and journal.path.stat().st_mode & 0o777 == 0o600
        assert rows[-1]["lost"] == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "silero"),
    [("timeout", False), ("continue", False), ("revise", False), ("stop", False), ("continue", True)],
)
def test_ws_trace_matches_http_and_device(tmp_path, monkeypatch, mode, silero):
    pytest.importorskip("vllm")
    from apps.vlive.backends.single_model.session.resume import STORE, ResumeStore

    async def run():
        root = tmp_path / "trace"
        monkeypatch.setenv("VLIVE_TRACE_MODE", "full")
        monkeypatch.setenv("VLIVE_TRACE_DIR", str(root))
        requests, responses = [], []
        args = '{"name":"Example"}'

        goal = "Open Example, type SGLang and read the first paragraph"
        next_plan = "Locate the text field"

        async def model(request):
            body = await request.json()
            requests.append(body)
            msg: dict[str, object]
            if len(requests) == 1:
                msg = dict(content=json.dumps(dict(text=goal, kind="request", intent="action")))
            elif len(requests) == 2:
                msg = dict(tool_calls=[dict(type="function", id="abc", function=dict(name="open_app", arguments=args))])
            elif mode == "timeout":
                msg = dict(content='{"state":"unclear","evidence":"not visible"}')
            elif len(requests) == 3:
                msg = dict(
                    content=json.dumps(
                        dict(
                            state="continue",
                            evidence="frontmost",
                            completed=["Open the app"],
                            remaining=["Type", "Read the first paragraph"],
                            next_action_plan=next_plan,
                        )
                    )
                )
            elif len(requests) == 5:
                if mode == "continue":
                    msg = dict(content=json.dumps(dict(state="blocked", evidence="Login required")))
                else:
                    msg = dict(
                        content=json.dumps(
                            dict(text="Change to vLLM" if mode == "revise" else "Stop", kind="request", intent=mode)
                        )
                    )
            elif len(requests) == 7:
                msg = dict(content=json.dumps(dict(state="blocked", evidence="Login required")))
            else:
                value = "vLLM" if len(requests) == 6 else "SGLang"
                msg = dict(
                    tool_calls=[
                        dict(
                            type="function",
                            id="abc",
                            function=dict(name="type_text", arguments=json.dumps(dict(text=value))),
                        )
                    ]
                )
            result = dict(choices=[dict(message=msg, finish_reason="tool_calls" if "tool_calls" in msg else "stop")])
            responses.append(result)
            return web.json_response(result)

        mock = web.Application()
        mock.router.add_post("/v1/chat/completions", model)
        async with test_utils.TestServer(mock) as upstream:
            app = web.Application()
            app["adapter"], app["model"], app["url"] = QwenAdapter, "test", str(upstream.make_url("/")).rstrip("/")
            if silero:
                from apps.vlive.backends.single_model.session.audio_input import SileroInput
                from vllm_omni.engine.duplex.vad import SileroStreamingVAD, SileroVADConfig

                # Keep the upstream frame clock and endpoint rules, without requiring model weights in CI.
                app["make_vad"] = lambda: SileroInput(
                    SileroStreamingVAD(
                        SileroVADConfig(silence_duration_ms=320), frame_scorer=lambda f: float(f.min() > 0)
                    )
                )
            app[STORE] = ResumeStore()
            app.on_cleanup.append(app[STORE].shutdown)
            app.router.add_get("/ws", realtime)
            async with test_utils.TestClient(test_utils.TestServer(app)) as client:
                ws = await client.ws_connect("/ws")
                await ws.send_json(
                    dict(
                        type="session.update",
                        session=dict(
                            context_resume=True,
                            task_memory=[],
                            input_audio_transcription=dict(model="vlive-solo"),
                            tools=[dict(type="function", name=name) for name in ("open_app", "type_text")],
                        ),
                    )
                )
                created = await ws.receive_json()
                sid = created["session"]["id"]
                assert created["session"]["capabilities"]["vlive_vad"] == ("silero" if silero else "energy")
                image = io.BytesIO()
                Image.new("RGB", (64, 64)).save(image, format="JPEG")
                jpeg = base64.b64encode(image.getvalue()).decode()
                frame: dict[str, object] = dict(
                    type="input_audio_buffer.append", event_id="a22", frame_id="v1", video_frames=[jpeg]
                )
                pcm = bytes([0, 3]) * 320 * 6 + bytes(640 * 16)
                await ws.send_json(dict(frame, audio=base64.b64encode(pcm).decode()))

                async def done():
                    while True:
                        event = await ws.receive_json(timeout=5)
                        assert event["type"] != "error", event
                        if event["type"] == "response.done":
                            return event["response"]

                call = await done()
                assert call["output"][0]["arguments"] == args

                async def receipt(cid, raw):
                    await ws.send_json(
                        dict(
                            type="conversation.item.create",
                            item=dict(type="function_call_output", call_id=cid, output=raw),
                        )
                    )

                output = json.dumps(
                    dict(status="error", evidence="failed", phase="unknown", content="foreground_timeout")
                    if mode == "timeout"
                    else dict(status="ok", evidence="app_frontmost")
                )
                await receipt("abc", output)
                ui = dict(app="Example", role="editor", length=0, selection=0)
                await ws.send_json(dict(frame, frame_id="v2", desktop_state=ui))
                review = await done()
                if mode == "timeout":
                    assert review["metadata"]["feedback_consumed"] == 1
                    assert review["metadata"]["task_state"] == "unconfirmed"
                else:
                    pending = review["output"][0]["call_id"]
                    assert pending != "abc" and json.loads(review["output"][0]["arguments"]) == {"text": "SGLang"}
                    routed = requests[3]["messages"][-1]
                    assert next_plan in str(routed) and goal in str(routed)
                    posted = json.dumps(dict(status="ok", evidence="posted"))
                    if mode in ("revise", "stop"):
                        frame.update(event_id="a44", desktop_state=ui, frame_id="v3")
                        await ws.send_json(dict(frame, audio=base64.b64encode(pcm).decode()))
                        review = await done()
                        await receipt(pending, posted)
                        if mode == "stop":
                            assert "Stop" in review["output"][0]["content"][0]["text"]
                        else:
                            assert json.loads(review["output"][0]["arguments"]) == {"text": "vLLM"}
                            assert review["output"][0]["call_id"] not in (pending, "abc")
                            pending = review["output"][0]["call_id"]
                            routed = requests[5]["messages"][-1]
                            assert goal in str(routed) and "Change to vLLM" in str(routed)
                            assert next_plan not in str(routed)
                    if mode != "stop":
                        await receipt(pending, posted)
                        changed = io.BytesIO()
                        Image.new("RGB", (64, 64), "white").save(changed, format="JPEG")
                        await ws.send_json(
                            dict(
                                frame,
                                frame_id="v4",
                                desktop_state=dict(ui, length=5),
                                video_frames=[base64.b64encode(changed.getvalue()).decode()],
                            )
                        )
                        review = await done()
                        assert review["metadata"]["task_state"] == "blocked"
                        assert review["metadata"]["feedback_consumed"] == (1 if mode == "revise" else 2)
                        if mode == "revise":
                            assert goal in str(requests[-1]) and "Change to vLLM" in str(requests[-1])
                await ws.send_json(dict(type="session.close"))
                await ws.receive_json()
                await ws.close()
        (path,) = root.glob("*.jsonl")
        data = path.read_text()
        assert created["resume_token"] not in data
        rows = list(map(json.loads, data.splitlines()))
        assert all(r["session_id"] == sid for r in rows) and rows[-1]["lost"] == 0
        if silero:
            assert [r["event"] for r in rows if r["event"].startswith("vad_")] == ["vad_start", "vad_stop"]
        req = [r for r in rows if r["event"] == "model_request"]
        res = [r for r in rows if r["event"] == "model_response"]
        stages = ["transcribe", "decide", "review"]
        if mode != "timeout":
            stages.append("decide")
            if mode in ("revise", "stop"):
                stages.append("transcribe")
            if mode == "revise":
                stages.append("decide")
            if mode != "stop":
                stages.append("review")
        assert [r["stage"] for r in req] == stages
        assert [json.loads(r["body"]) for r in req] == requests
        assert [json.loads(r["body"]) for r in res] == responses
        assert all(r["voice_packet"] == (28 if i >= 4 and mode in ("revise", "stop") else 6) for i, r in enumerate(req))
        proposals = [r for r in rows if r["event"] == "tool_proposed"]
        results = [r for r in rows if r["event"] == "tool_result"]
        assert len(proposals) == stages.count("decide")
        assert len(results) == stages.count("review")
        consumed = [r for r in rows if r["event"] == "feedback_consumed"]
        assert {cid for row in consumed for cid in row["feedback"]} == {row["call_id"] for row in results}
        for row in consumed:
            request = next(r for r in req if r["span"] == row["span"])
            assert request["feedback"] == row["feedback"] and request["seq"] < row["seq"]
        assert sum(r["event"] == "late_receipt" for r in rows) == int(mode == "revise")
        proposed, result = proposals[0], results[0]
        assert [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
        if mode == "revise":
            assert any(r["event"] == "task_state" and r["task"] and r["task"]["revision"] == 2 for r in rows)
        assert proposed["decision_span"] == req[1]["span"] and proposed["item"]["arguments"] == args
        assert result["output"] == output and result["response_id"] == proposed["response_id"] == call["id"]
        assert any(r.get("payload", {}).get("response") == review for r in rows)

    asyncio.run(asyncio.wait_for(run(), 15))


def test_metrics_omit_payloads_before_queueing(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setenv("VLIVE_TRACE_DIR", str(tmp_path))
        monkeypatch.delenv("VLIVE_TRACE_MODE", raising=False)
        journal = Journal(uuid.uuid4().hex, 1)
        with model_scope("decide", 8, "sensitive", feedback=["sensitive"]) as scope:
            journal.record("model_request", body="sensitive", item={"text": "sensitive"}, audio_parts=1, image_parts=1)
        journal.record(
            "tool_proposed",
            decision_span=scope,
            call_id="sensitive",
            frame_id="v13",
            item=dict(name="key", arguments="sensitive"),
        )
        await journal.close()
        raw = journal.path.read_text()
        assert "sensitive" not in raw
        _, request, proposal, end = map(json.loads, raw.splitlines())
        assert request["image_parts"] == request["audio_parts"] == 1
        assert proposal["tool"] == "key" and proposal["frame_id"] == "v13"
        assert request["span"] == proposal["decision_span"]
        assert request["voice_packet"] == 8 and request["stage"] == "decide"
        assert end["lost"] == 0
        monkeypatch.setenv("VLIVE_TRACE_MODE", "typo")
        with pytest.raises(ValueError):
            Journal(uuid.uuid4().hex, 1)

    asyncio.run(run())
