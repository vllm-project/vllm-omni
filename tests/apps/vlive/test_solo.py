# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Isolated prefix generation and explicit tool feedback."""

import asyncio
import base64
import io

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("PIL")
from PIL import Image

from apps.vlive.backends.single_model.adapters.qwen import decision
from apps.vlive.backends.single_model.gateway import create_session

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def desktop_frame(color):
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


async def wait_for_followup(s):
    await asyncio.wait_for(s.observer, 2)
    if s.job:
        await s.job


def test_prefix_interrupt_and_feedback():
    async def run():
        events = []
        requests = []

        async def send(event):
            events.append(event)

        async def infer(body):
            requests.append(body)
            if len(requests) == 1:
                return dict(finish_reason="stop", message=dict(content="early"))
            call = dict(id="op", type="function", function=dict(name="key", arguments='{"key":"TAB"}'))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        s = create_session(send, infer, [dict(function=dict(name="key"))])
        index = 0

        async def feed(n, loud):
            nonlocal index
            index += n
            pcm = (b"\0\x04" if loud else bytes(2)) * 320 * n
            await s.accept(dict(type="input_audio_buffer.append", event_id=f"a{index}", audio=base64.b64encode(pcm)))
            await asyncio.sleep(0)

        async def frame(i):
            await s.accept(
                dict(
                    type="input_audio_buffer.append",
                    event_id=f"a{index}",
                    frame_id=i,
                    video_frames=[desktop_frame("black" if i == "v1" else "white")],
                )
            )

        await frame("v1")
        await feed(60, False)
        assert not requests
        await feed(45, True)
        assert events == [dict(type="solo.preview", tool=False)]
        await feed(5, False)
        await feed(7, True)
        await feed(5, False)
        assert not any(x["type"] == "response.done" for x in events)
        await feed(11, False)
        assert events[-1]["response"]["output"][0]["call_id"] == "op"
        await s.accept(
            dict(
                type="conversation.item.create",
                item=dict(type="function_call_output", call_id="op", output='{"status":"ok"}'),
            )
        )
        count = len(requests)
        await feed(25, False)
        assert len(requests) == count
        await frame("v2")
        await wait_for_followup(s)
        assert requests[-1]["messages"][-2]["role"] == "tool"
        await s.accept(dict(type="input.clear"))
        assert not s.waiting and not s.utterance.audio and not s.image

    asyncio.run(run())


def test_cancelled_generation_cannot_publish():
    async def run():
        events = []

        async def infer(body):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                return dict(finish_reason="stop", message=dict(content="stale"))

        async def send(event):
            events.append(event)

        s = create_session(send, infer, [])
        s.image = ("frame", "jpeg")
        s.utterance.audio.extend(bytes(32000))
        s.start()
        await asyncio.sleep(0)
        s.reset()
        await asyncio.sleep(0)
        assert events == []

    asyncio.run(run())


@pytest.mark.parametrize("x,changed", [(170, True), (175, True), (200, True), (170, False), (200, False)])
def test_followup_click_depends_on_new_pixels_not_coordinate_distance(x, changed):
    async def run():
        events = []
        args = iter(['{"x":170,"y":110}', f'{{"y":110, "x":{x}}}', '{"x":170,"y":110}'])

        async def send(event):
            events.append(event)

        async def infer(body):
            call = dict(id=str(len(events)), type="function", function=dict(name="click", arguments=next(args)))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        s = create_session(send, infer, [dict(function=dict(name="click"))])
        s.CHANGE_TIMEOUT = 0.05
        s.SETTLE = 0
        for i in range(3):
            if i != 1:
                s.image = (str(i), desktop_frame("black"))
                s.utterance.quiet = 16
                s.start()
            else:
                await s.accept(
                    dict(
                        type="input_audio_buffer.append",
                        event_id="a1",
                        frame_id="v2",
                        video_frames=[desktop_frame("white" if changed else "black")],
                    )
                )
            if i == 1:
                await wait_for_followup(s)
            else:
                await s.job
            item = events[-1]["response"]["output"][0]
            if i == 1 and not changed:
                assert item["type"] == "message" and events[-1]["response"]["metadata"]["task_state"] == "no_change"
                assert not s.waiting and not s.follow and not s.execution.history
                continue
            assert item["type"] == "function_call"
            if i == 0:
                await s.accept(
                    dict(
                        type="conversation.item.create",
                        item=dict(type="function_call_output", call_id=item["call_id"], output='{"status":"ok"}'),
                    )
                )
            else:
                s.reset()

    asyncio.run(run())


@pytest.mark.parametrize(
    "arguments",
    ['{"x":1,"x":2,"y":3}', '{"x":true,"y":2}', '{"x":NaN,"y":2}', "[]", '{"x":1}', '{"x":1,"y":2,"z":3}'],
)
def test_reject_lossy_arguments_before_runner(arguments):
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        schema = dict(properties={"x": {"type": "integer"}, "y": {"type": "integer"}})
        s = create_session(events.put, None, [dict(function=dict(name="click", parameters=schema))])
        call = dict(id="op", function=dict(name="click", arguments=arguments))
        s.result = decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))), "v1"
        await s.publish()
        assert events.get_nowait()["type"] == "error"
        assert events.empty() and not s.waiting and not s.execution.history

    asyncio.run(run())


def test_receipt_cannot_resume_on_a_frame_already_seen():
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        requests = []

        async def infer(body):
            requests.append(body)
            return dict(
                finish_reason="tool_calls",
                message=dict(
                    tool_calls=[dict(id="second", function=dict(name="click", arguments='{"x":900,"y":200}'))]
                ),
            )

        s = create_session(events.put, infer, [dict(function=dict(name="click"))])
        s.utterance.quiet = 16
        s.utterance.voice = 8
        s.image = ("v1", desktop_frame("black"))
        call = dict(id="op", function=dict(name="click", arguments='{"x":1,"y":2}'))
        s.result = decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))), "v1"
        await s.publish()

        async def frame(i):
            await s.accept(
                dict(
                    type="input_audio_buffer.append",
                    event_id="a1",
                    frame_id=f"v{i}",
                    video_frames=[desktop_frame("white")],
                )
            )
            await asyncio.sleep(0)

        await frame(2)
        item = dict(type="function_call_output", call_id="op", output='{"status":"ok","evidence":"posted"}')
        await s.accept(dict(type="conversation.item.create", item=item))
        await frame(2)
        await frame(1)
        assert not requests and s.follow
        await frame(3)
        await wait_for_followup(s)
        assert requests and not s.follow
        assert requests[0]["messages"][-2]["role"] == "tool"

    asyncio.run(run())


@pytest.mark.parametrize(
    "output", ['{"status":"ok","evidence":"app_frontmost"}', '{"status":"error","status":"ok"}', "{}"]
)
def test_click_requires_consistent_receipt(output):
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        s = create_session(events.put, None, [dict(function=dict(name="click"))])
        call = dict(id="op", function=dict(name="click", arguments='{"x":1,"y":2}'))
        s.result = decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))), "v1"
        await s.publish()
        item = dict(type="function_call_output", call_id="op", output=output)
        await s.accept(dict(type="conversation.item.create", item=item))
        assert not s.execution.history and not s.waiting and not s.follow
        assert [events.get_nowait()["type"] for _ in range(3)] == ["response.created", "response.done", "error"]

    asyncio.run(run())


def test_close_joins_slow_cancellation():
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        stopped = asyncio.Event()

        async def infer(body):
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(0)
                stopped.set()

        s = create_session(events.put, infer, [])
        s.image = ("v1", "jpeg")
        s.start()
        await asyncio.sleep(0)
        await s.close()
        assert stopped.is_set() and events.empty() and not s.jobs

    asyncio.run(run())


def test_transcription_is_independent_and_preserves_turns():
    async def run():
        events, requests = [], []
        release = asyncio.Event()

        async def send(event):
            events.append(event)

        async def infer(body):
            requests.append(body)
            if "response_format" not in body:
                return dict(finish_reason="stop", message=dict(content="reply"))
            await release.wait()
            return dict(finish_reason="stop", message=dict(content='{"text":" Hello QQ  "}'))

        def packet(end, silence):
            data = b"\x00\x03" * (320 * 6) + bytes(640 * silence)
            return dict(type="input_audio_buffer.append", event_id=f"a{end}", audio=base64.b64encode(data))

        s = create_session(send, infer, [], transcribe=True)
        s.image = ("v1", desktop_frame("black"))
        await s.receive(packet(22, 16))
        await asyncio.sleep(0)
        assert events[-1]["type"] == "response.done"
        assert not s.utterance.audio and len(s.transcripts) == 1
        await s.receive(packet(28, 0))
        await s.receive({"type": "input.clear"})
        await s.receive(packet(34, 0))
        release.set()
        await s.close(drain=True)
        rows = [e for e in events if "transcript" in e]
        assert sorted(e["voice_packet"] for e in rows) == [6, 28, 34]
        assert all(e["transcript"] == " Hello QQ  " for e in rows)
        for req in requests[1:]:
            assert "tools" not in req
            assert [p["type"] for p in req["messages"][1]["content"]] == ["input_audio"]
        assert len(requests) == 4

    asyncio.run(run())


def test_bad_transcription_cannot_dispatch():
    async def run():
        events = []

        async def send(event):
            events.append(event)

        async def infer(body):
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[{}]))

        for enabled in (False, True):
            s = create_session(send, infer, [], transcribe=enabled)
            s.utterance.voice = s.last_voice = 5
            await s.close(drain=True)
            assert len(events) == int(enabled)
        assert events[0]["type"] == "conversation.item.input_audio_transcription.failed"

    asyncio.run(run())


def test_continuous_audio_does_not_end_session_or_commit_at_window_boundary():
    async def run():
        events, clips, requests = [], [], []

        async def send(event):
            events.append(event)

        async def infer(body):
            part = body["messages"][1]["content"][0]["input_audio"]
            pcm = base64.b64decode(part["data"])[44:]
            if "response_format" in body:
                clips.append(pcm)
                return dict(finish_reason="stop", message=dict(content='{"text":"speech"}'))
            requests.append(pcm)
            return dict(finish_reason="stop", message=dict(content="reply"))

        s = create_session(send, infer, [], transcribe=True)
        s.image = ("v1", desktop_frame("black"))
        n = 0

        async def feed(packets, value):
            nonlocal n
            for i in range(0, packets, 20):
                count = min(20, packets - i)
                n += count
                audio = base64.b64encode(value * (320 * count))
                await s.receive(dict(type="input_audio_buffer.append", event_id=f"a{n}", audio=audio))
                await asyncio.sleep(0)
                assert len(s.utterance.audio) <= s.AUDIO_WINDOW

        await feed(1500, b"\x00\x03")
        await feed(1520, b"\x00\x04")
        assert len(requests) >= 60
        assert all(len(pcm) <= s.AUDIO_WINDOW for pcm in requests)
        assert not any(e["type"].startswith("response.") for e in events)
        await feed(16, bytes(2))
        assert requests[-1].startswith(b"\x00\x04")
        assert [e["voice_packet"] for e in events if e["type"] == "response.created"] == [3020]
        assert [len(clip) // 640 for clip in clips] == [1500, 1500, 36]
        await feed(6000, bytes(2))
        assert not s.utterance.audio and len(s.utterance.pre) == 12
        await feed(10, b"\x00\x05")
        await feed(16, bytes(2))
        assert [e["voice_packet"] for e in events if e["type"] == "response.created"] == [3020, 9046]
        await s.close()

    asyncio.run(run())


def test_silero_stream_keeps_prefixes_and_interrupts_only_after_confirmed_speech():
    from apps.vlive.backends.single_model.session.audio_input import SileroInput
    from apps.vlive.core.audio.pcm import PACKET_BYTES, SAMPLES

    vad = pytest.importorskip("vllm_omni.engine.duplex.vad")

    async def run():
        events, requests = [], []
        # Negative loud samples represent noise. Quiet positive speech below
        # the Mac threshold deliberately separates the two packet clocks.
        detector = vad.SileroStreamingVAD(
            vad.SileroVADConfig(silence_duration_ms=320), frame_scorer=lambda frame: float(frame.mean() > 0)
        )

        async def send(event):
            events.append(event)

        async def infer(body):
            requests.append(body)
            call = dict(id="op", type="function", function=dict(name="key", arguments='{"key":"TAB"}'))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        session = create_session(send, infer, [dict(function=dict(name="key"))], vad=SileroInput(detector))

        async def feed(count, level, gap=0):
            end = session.packet + count + gap
            pcm = level.to_bytes(2, "little", signed=True) * SAMPLES * count
            await session.receive(
                dict(
                    type="input_audio_buffer.append",
                    event_id=f"a{end}",
                    audio=base64.b64encode(pcm),
                    frame_id=f"v{end}",
                    video_frames=["synthetic"],
                )
            )
            await session.vad_job
            if session.job:
                await session.job

        await feed(32, -900)
        assert not requests and not session.utterance.confirmed
        await feed(56, 800)
        assert requests and not session.utterance.ended
        assert events == [dict(type="solo.preview", tool=True)] and not session.waiting
        await feed(8, 100)
        await feed(8, 0)
        assert not session.waiting and not any(e["type"] == "response.created" for e in events)
        await feed(8, 0)
        assert session.waiting == "op"
        assert [e["voice_packet"] for e in events if e["type"] == "response.created"] == [88]
        assert session.last_voice == 97  # The next packet holds an incomplete scoring frame.
        await feed(8, -900)
        assert session.waiting == "op" and session.grant_packet == 88
        await feed(4, 800)
        assert session.waiting == "op"
        await feed(1, 800)
        assert not session.waiting and session.utterance.confirmed
        assert session.utterance.audio.endswith((800).to_bytes(2, "little") * SAMPLES * 5)
        await session.receive(dict(type="input.clear"))
        assert not detector.speech_active and not detector.scratch_bytes
        await feed(4, 800)
        await feed(1, 800, gap=3)
        assert not session.utterance.confirmed and detector.scratch_bytes == PACKET_BYTES * 2
        await session.close()

    asyncio.run(run())


def test_prefix_does_not_wait_for_vad_or_authorize_actions():
    import threading

    from apps.vlive.core.audio.pcm import PACKET_BYTES
    from apps.vlive.core.audio.speech import Activity

    async def run():
        entered = threading.Event()
        release = threading.Event()
        events = []
        requests = []

        class SlowDetector:
            def score(self, pcm, first):
                entered.set()
                assert release.wait(3)
                return [Activity(False, False, False, 0)] * (len(pcm) // PACKET_BYTES)

        async def infer(body):
            requests.append(body)
            call = dict(id="speculative", type="function", function=dict(name="key", arguments='{"key":"TAB"}'))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        async def send(event):
            events.append(event)

        session = create_session(send, infer, [dict(function=dict(name="key"))], vad=SlowDetector())
        try:
            for end in (10, 20, 30, 40, 50):
                await session.receive(
                    dict(
                        type="input_audio_buffer.append",
                        event_id=f"a{end}",
                        audio=base64.b64encode(bytes([0, 3]) * 3200),
                        frame_id=f"v{end}",
                        video_frames=["image"],
                    )
                )
                if end == 10:
                    assert await asyncio.to_thread(entered.wait, 1)
            await asyncio.wait_for(session.preview, 1)
            assert session.packet == 50 and session.frame_index == 50
            assert not session.vad_job.done() and len(requests) == 1
            assert events == [dict(type="solo.preview", tool=True)]
            assert not session.waiting and not session.result
        finally:
            release.set()
            await session.vad_job
            await session.close()
        assert len(events) == 1

    asyncio.run(run())


def test_client_markers_override_energy_and_preserve_prefix_and_grant():
    from apps.vlive.core.audio.pcm import PACKET_BYTES

    async def run():
        events = []

        async def send(event):
            events.append(event)

        async def infer(body):
            call = dict(id="op", type="function", function=dict(name="key", arguments='{"key":"TAB"}'))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        s = create_session(send, infer, [dict(function=dict(name="key"))], client_vad=True)

        async def feed(marks, loud=False):
            end = s.packet + len(marks)
            pcm = (b"\x00\x10" if loud else bytes(2)) * (PACKET_BYTES // 2) * len(marks)
            await s.receive(
                dict(
                    type="input_audio_buffer.append",
                    event_id=f"a{end}",
                    audio=base64.b64encode(pcm),
                    vlive_vad=marks,
                    frame_id=f"v{end}",
                    video_frames=["jpeg"],
                )
            )
            if s.job:
                await s.job

        await feed("." * 20, loud=True)
        assert not s.utterance.confirmed
        await feed("svvvvqqqqq")
        assert s.result and not s.waiting and not events
        await feed("q" * 12)
        assert not s.utterance.ended
        await feed("e")
        assert s.waiting == "op" and s.vad_job is None
        assert events[0]["voice_packet"] == 25
        await feed("s")
        assert not s.waiting and s.last_voice == 44
        await s.receive(dict(type="input.clear"))
        with pytest.raises(ValueError):
            await feed("v")
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("arrives", [True, False])
def test_client_speech_requires_current_frame_after_completed_turn(arrives):
    from apps.vlive.core.audio.pcm import PACKET_BYTES

    async def run():
        events, requests = [], []

        async def send(event):
            events.append(event)

        async def infer(body):
            requests.append(body)
            call = dict(id="op", type="function", function=dict(name="key", arguments='{"key":"TAB"}'))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        s = create_session(send, infer, [dict(function=dict(name="key"))], client_vad=True)
        s.FRAME_TIMEOUT = 0.1

        async def feed(marks, **frame):
            await s.receive(
                dict(
                    type="input_audio_buffer.append",
                    event_id=f"a{s.packet + len(marks)}",
                    audio=base64.b64encode(bytes(PACKET_BYTES * len(marks))),
                    vlive_vad=marks,
                    **frame,
                )
            )

        await feed(".", frame_id="v1", video_frames=["old"])
        s.reset()
        await feed("svvvvvqqqqqe")
        waiter = s.job
        await asyncio.sleep(0)
        assert not requests and not s.image
        if arrives:
            await feed(".", frame_id="v2", video_frames=["new"])
        await waiter
        if arrives:
            if s.job:
                await s.job
            assert len(requests) == 1 and events[0]["frame_id"] == "v2"
        else:
            assert not requests and events[-1]["response"]["metadata"]["effect"] == "missing_frame"
        await s.close()

    asyncio.run(run())
