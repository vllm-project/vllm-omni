# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The cascade proxy of the realtime agent test bench: event order, cancellation and the transcripts in its requests.

The proxy's detector is the real ``ServerTurnDetector`` with a backend that scores a frame by its loudness, so a loud
chunk is speech and two quiet chunks end the sentence.
"""

import asyncio
import base64
import importlib.util
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from vllm_omni.engine.duplex.turn_detection import ServerTurnDetector

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]

PROXY = Path(__file__).resolve().parents[2] / "examples/online_serving/realtime_agent_web/cascade_proxy.py"
spec = importlib.util.spec_from_file_location("cascade_proxy", PROXY)
assert spec is not None and spec.loader is not None
proxy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = proxy
spec.loader.exec_module(proxy)

CLICK = {
    "type": "function",
    "name": "click",
    "description": "Click.",
    "parameters": {"type": "object", "properties": {}},
}
FRAME = 512
LOUD = np.full(FRAME, 16_000, dtype="<i2").tobytes()
QUIET = bytes(FRAME * 2)
TURNS = {"type": "server_vad", "min_speech_duration_ms": 32, "silence_duration_ms": 64, "prefix_padding_ms": 0}
MANUAL = {"turn_detection": {**TURNS, "create_response": False}}
AUTO = {"turn_detection": TURNS}


class Loudness:
    frame_samples = FRAME

    def new_state(self):
        return None

    def infer(self, frame, state):
        return (0.9 if float(np.abs(frame).max()) > 0.1 else 0.0), state


class LoudnessProvider:
    def get(self):
        return Loudness()


def detector(turns):
    return ServerTurnDetector(turns, backend_provider=LoudnessProvider())


def pcm_of(wav):
    with wave.open(io.BytesIO(wav)) as file:
        return file.readframes(file.getnframes())


class Models:
    """Transcripts and answers released by the test, so it decides what finishes first."""

    def __init__(self):
        self.wavs = []
        self.heard = []
        self.asked = []
        self.answers = []

    async def transcribe(self, wav):
        done = asyncio.get_running_loop().create_future()
        self.wavs.append(wav)
        self.heard.append(done)
        return await done

    async def chat(self, body):
        done = asyncio.get_running_loop().create_future()
        self.asked.append(body)
        self.answers.append(done)
        return await done

    async def close(self):
        pass


def answer(*calls, text=None):
    tool_calls = [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}} for name in calls
    ]
    return {"choices": [{"message": {"content": text, "tool_calls": tool_calls}}]}


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def open_session(update):
    models, sent = Models(), []

    async def send(event):
        sent.append(event)

    session = proxy.Session(models, send, detector)
    await session.handle({"type": "session.update", "session": update})
    return session, models, sent


async def play(session, *chunks):
    for chunk in chunks:
        await session.handle({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
    await settle()


async def say(session, loud=1):
    await play(session, *[LOUD] * loud, QUIET, QUIET)


def types(sent):
    return [event["type"] for event in sent]


def done(sent, rid):
    return [e["response"]["status"] for e in sent if e["type"] == "response.done" and e["response"]["id"] == rid]


def user_text(body):
    return [part["text"] for m in body["messages"] if m["role"] == "user" for part in m["content"] if "text" in part]


def test_a_sentence_is_cut_from_the_stream_where_the_detector_says():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await play(session, QUIET, LOUD, LOUD, QUIET, QUIET)
        assert [e for e in sent if e["type"].startswith("input_audio_buffer")] == [
            {"type": "input_audio_buffer.speech_started", "audio_start_ms": 32},
            {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 160},
        ]
        assert pcm_of(models.wavs[0]) == LOUD + LOUD + QUIET + QUIET

    asyncio.run(run())


def test_a_call_goes_out_and_its_result_comes_back_in_the_next_request():
    async def run():
        session, models, sent = await open_session({"instructions": "Click.", "tools": [CLICK], **MANUAL})
        await say(session)
        models.heard[0].set_result("click blue")
        await session.handle({"type": "response.create"})
        await settle()
        models.answers[0].set_result(answer("click"))
        await settle()
        call = next(e["item"] for e in sent if e["type"] == "response.output_item.done")
        assert call["name"] == "click" and call["call_id"] == "call_click"
        assert sent[-1]["response"]["status"] == "completed"
        await session.handle(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "call_click", "output": "hit blue"},
            }
        )
        await session.handle({"type": "response.create"})
        await settle()
        messages = models.asked[1]["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
        assert messages[1]["content"] == [{"type": "text", "text": "The user said: click blue"}]
        assert messages[3] == {"role": "tool", "tool_call_id": "call_click", "content": "hit blue"}
        assert models.asked[0]["tools"] == [
            {"type": "function", "function": {k: CLICK[k] for k in ("name", "description", "parameters")}}
        ]

    asyncio.run(run())


def test_a_result_that_arrives_after_the_user_speaks_is_not_sent():
    async def run():
        session, models, sent = await open_session({"tools": [CLICK], **MANUAL})
        await say(session)
        models.heard[0].set_result("click blue")
        await session.handle({"type": "response.create"})
        await settle()
        await play(session, LOUD)
        assert types(sent)[-2:] == ["input_audio_buffer.speech_started", "response.done"]
        assert sent[-1]["response"]["status"] == "cancelled"
        assert models.answers[0].cancelled()
        await settle()
        assert "response.output_item.done" not in types(sent)

    asyncio.run(run())


def test_a_finished_sentence_starts_a_response_unless_turned_off():
    async def run():
        session, models, sent = await open_session(AUTO)
        await say(session)
        assert types(sent)[-2:] == ["input_audio_buffer.speech_stopped", "response.created"]
        models.heard[0].set_result("now red")
        await settle()
        assert user_text(models.asked[0]) == ["The user said: now red"]

        manual, _, quiet = await open_session(MANUAL)
        await say(manual)
        assert types(quiet)[-1] == "input_audio_buffer.speech_stopped"

    asyncio.run(run())


def test_a_request_waits_for_the_transcript_of_the_last_sentence():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        await session.handle({"type": "response.create"})
        await settle()
        assert models.asked == []
        models.heard[0].set_result("now red")
        await settle()
        assert user_text(models.asked[0]) == ["The user said: now red"]

    asyncio.run(run())


def test_a_late_transcript_keeps_its_place_and_sets_off_nothing():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        await session.handle(
            {
                "type": "conversation.item.create",
                "item": {
                    "id": "screen_1",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "data:image/jpeg;base64,AA"}],
                },
            }
        )
        await say(session)
        models.heard[1].set_result("now red")
        await settle()
        before = len(sent)
        models.heard[0].set_result("click blue")
        await settle()
        assert len(sent) == before and models.asked == []
        await session.handle({"type": "response.create"})
        await settle()
        content = models.asked[0]["messages"][1]["content"]
        assert [part.get("text", part["type"]) for part in content] == [
            "The user said: click blue",
            "image_url",
            "The user said: now red",
        ]

    asyncio.run(run())


def test_a_screenshot_sent_while_a_response_waits_for_its_transcript_stays_out_of_it():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        await session.handle({"type": "response.create"})
        await session.handle(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "x"}]},
            }
        )
        models.heard[0].set_result("now red")
        await settle()
        assert models.asked[0]["messages"][1:] == [
            {"role": "user", "content": [{"type": "text", "text": "The user said: now red"}]}
        ]

    asyncio.run(run())


def test_an_unheard_last_sentence_fails_every_response_until_it_is_heard():
    async def run():
        session, models, sent = await open_session({"tools": [CLICK], **MANUAL})
        await say(session)
        models.heard[0].set_result("click blue")
        await say(session)
        models.heard[1].set_exception(proxy.UpstreamError("asr down"))
        await session.handle({"type": "response.create"})
        await settle()
        models.heard[2].set_result("   ")
        await settle()
        assert done(sent, "resp_1") == ["failed"] and models.asked == []
        await session.handle({"type": "response.create"})
        await settle()
        assert models.asked == []
        models.heard[3].set_result("stop")
        await settle()
        assert user_text(models.asked[0]) == ["The user said: click blue", "The user said: stop"]

    asyncio.run(run())


def test_an_unheard_sentence_before_a_heard_one_is_named_as_unheard():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        models.heard[0].set_result("")
        await say(session)
        models.heard[1].set_result("now red")
        await session.handle({"type": "response.create"})
        await settle()
        models.heard[2].set_exception(proxy.UpstreamError("asr down"))
        await settle()
        assert user_text(models.asked[0]) == [proxy.UNHEARD, "The user said: now red"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "reply",
    [
        {"choices": []},
        {"choices": [{"message": {"tool_calls": [{"id": "c"}]}}]},
        {"choices": [{"message": {"content": ["not", "text"]}}]},
    ],
)
def test_an_unusable_answer_ends_the_response_once_as_failed(reply):
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        models.heard[0].set_result("click blue")
        await session.handle({"type": "response.create"})
        await settle()
        models.answers[0].set_result(reply)
        await settle()
        assert done(sent, "resp_1") == ["failed"]
        assert "response.output_item.done" not in types(sent)

    asyncio.run(run())


def test_back_to_back_requests_end_each_response_once():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        for _ in range(3):
            await session.handle({"type": "response.create"})
        await play(session, LOUD)
        assert done(sent, "resp_1") == ["cancelled"] and done(sent, "resp_2") == ["cancelled"]
        assert done(sent, "resp_3") == ["cancelled"]

    asyncio.run(run())


def test_a_second_session_update_keeps_the_audio_clock():
    async def run():
        session, models, sent = await open_session(MANUAL)
        await say(session)
        await session.handle({"type": "session.update", "session": {"instructions": "Click."}})
        await say(session)
        starts = [e["audio_start_ms"] for e in sent if e["type"] == "input_audio_buffer.speech_started"]
        assert starts == [0, 96]

    asyncio.run(run())


def test_silence_does_not_pile_up():
    async def run():
        session, _, _ = await open_session(MANUAL)
        await play(session, *[QUIET] * 100)
        assert len(session.pcm) <= proxy.KEPT_AUDIO_MS * proxy.BYTES_PER_MS

    asyncio.run(run())


def test_sessions_share_nothing_and_a_closed_one_stays_quiet():
    async def run():
        first, models, sent = await open_session(MANUAL)
        second, _, other = await open_session(MANUAL)
        await say(first)
        await first.handle({"type": "response.create"})
        await first.handle({"type": "session.close"})
        assert types(sent)[-1] == "session.closed"
        await settle()
        assert second.entries == []
        assert all(task.done() for task in [first.response, first.sentences[0].task] if task is not None)
        assert types(other) == ["session.created"]

    asyncio.run(run())


def test_the_page_question_hears_the_transcript_and_keeps_its_constraint():
    async def run():
        models = Models()
        body = {
            "model": "qwen",
            "structured_outputs": {"regex": "x"},
            "messages": [
                {"role": "system", "content": "Say whether to send."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(proxy.wav_of(bytes(64))).decode(),
                                "format": "wav",
                            },
                        }
                    ],
                },
            ],
        }
        task = asyncio.create_task(proxy.heard_question(models, body))
        await settle()
        models.heard[0].set_result("send it")
        await settle()
        models.answers[0].set_result({"choices": [{"message": {"content": "send"}}]})
        assert (await task)["choices"][0]["message"]["content"] == "send"
        asked = models.asked[0]
        assert asked["structured_outputs"] == {"regex": "x"}
        assert asked["messages"][1]["content"] == [{"type": "text", "text": "The user said: send it"}]

    asyncio.run(run())


class ReadyModels:
    async def transcribe(self, wav):
        return "send it"

    async def chat(self, body):
        return {"choices": [{"message": {"content": "send"}}]}

    async def close(self):
        pass


def test_the_page_reaches_the_proxy_over_http_and_websocket_and_other_pages_do_not():
    from fastapi.testclient import TestClient

    page = "http://localhost:7870"
    app = proxy.build_app(ReadyModels(), [page], detector)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime?duplex=1", headers={"origin": page}) as socket:
            socket.send_text(json.dumps({"type": "session.update", "session": {"turn_detection": {}}}))
            assert json.loads(socket.receive_text()) == {
                "type": "session.created",
                "session": {"capabilities": proxy.CAPABILITIES},
            }
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/v1/realtime?duplex=1", headers={"origin": "http://evil.test"}):
                pass
        reply = client.post("/v1/chat/completions", json={"messages": []}, headers={"origin": page})
        assert reply.status_code == 200
        assert reply.headers["access-control-allow-origin"] == page
