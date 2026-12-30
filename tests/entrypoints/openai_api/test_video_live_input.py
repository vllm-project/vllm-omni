# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Live input sessions on ``/v1/realtime/video``: Vidu S3 Avatar speech and Editing camera frames."""

import asyncio
import base64
import io
import time
from collections import deque
from contextlib import contextmanager

import av
import numpy as np
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from PIL import ExifTags, Image, ImageChops, ImageOps

from vllm_omni.diffusion.data import (
    DIFFUSION_REQUEST_LIFECYCLE_KEY,
    DIFFUSION_REQUEST_STARTED,
    STREAM_UNIT_CONDITION_KEY,
    STREAM_UNIT_PREPARED_KEY,
)
from vllm_omni.diffusion.interaction.live_input import MAX_PENDING_UPDATES
from vllm_omni.diffusion.models.vidu_s3.live_input import (
    MAX_BUFFERED_FRAMES,
    MAX_BUFFERED_SPEECH_SECONDS,
    ViduS3AvatarInput,
    ViduS3EditingInput,
)
from vllm_omni.entrypoints.openai.serving_video_output_stream import (
    _MAX_CONTROL_RESPONSE_QUEUE_SIZE,
    OmniStreamingVideoOutputHandler,
)
from vllm_omni.entrypoints.openai.video import live_input as live_input_messages
from vllm_omni.entrypoints.openai.video.live_input import live_input_class
from vllm_omni.entrypoints.websocket import WebSocketTransport
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

UNIT = 24_000


def _pcm(level: int, samples: int = UNIT) -> bytes:
    return np.full(samples, level, dtype="<i2").tobytes()


def _image(level: int, size: tuple[int, int] = (64, 48)) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", size, (level, level, level)).save(data, format="PNG")
    return data.getvalue()


def _level(data: bytes) -> int:
    return Image.open(io.BytesIO(data)).getpixel((0, 0))[0]


class _Stage:
    stage_type = "diffusion"
    final_output = True
    final_output_type = "video"
    diffusion_config = None
    engine_args = None


class _Engine:
    """Answer units the way a Vidu S3 rollout does; the pipeline's side is tested in test_vidu_s3_unit_stream.py."""

    def __init__(self, task: str) -> None:
        self.task = task
        self.stage_configs = [_Stage()]
        self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
        self.render = asyncio.Event()
        self.render.set()
        self.reject_units = False
        self.fail_updates = False
        self.openings: list[dict] = []
        self.units: list[dict] = []
        self.sampling_params = None
        self.running: dict[str, asyncio.Queue] = {}
        self.aborted: list[str] = []

    async def generate(self, *, prompt, request_id, sampling_params_list):
        assert not self.running, "the engine takes one rollout at a time"
        self.sampling_params = sampling_params_list[0]
        queue = self.running[request_id] = asyncio.Queue()
        opening = prompt["multi_modal_data"]["vidu_s3_unit"]
        self.openings.append({"prompt": prompt["prompt"], **opening})
        queue.put_nowait(opening)
        updates: list[dict] = []
        opened = False
        try:
            if sampling_params_list[0].emit_request_lifecycle:
                yield self._output(
                    request_id,
                    custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
                )
            while (unit := await queue.get()) is not None:
                if "prepare" in unit:
                    condition = self._prepare(unit, updates) if opened else None
                    opened = True
                    custom: dict[str, object] = {STREAM_UNIT_PREPARED_KEY: True}
                    if condition is not None:
                        custom[STREAM_UNIT_CONDITION_KEY] = condition
                    yield self._output(request_id, custom_output=custom)
                    continue
                opened = True
                await self.render.wait()
                if "reset_kv" in unit:
                    updates.append({"type": "kv.reset", "revision": unit["reset_kv"]})
                if "switch_revision" in unit:
                    updates.append({"type": "editing.switched", "revision": unit["switch_revision"]})
                yield self._chunk(request_id, unit, updates)
                updates = []
        finally:
            del self.running[request_id]

    def _prepare(self, unit: dict, updates: list[dict]) -> dict | None:
        if "reset_kv" in unit:
            updates.append({"type": "kv.reset", "revision": unit["reset_kv"]})
            return None
        revision = unit["revision"]
        if self.task == "editing" or "reference_images" in unit:
            if self.fail_updates:
                return {"revision": revision, "ready": False, "reason": "reference_encoding_failed"}
            return {"revision": revision, "ready": True}
        kind = "prompt.failed" if self.fail_updates else "prompt.applied"
        updates.append({"type": kind, "revision": revision, "reason": "prompt_encoding_failed"})
        return None

    def _chunk(self, request_id, unit, updates):
        frames = [np.zeros((16, 16, 3), dtype=np.uint8)] * len(unit.get("video_frames", [0] * 12))
        output = self._output(request_id, images=[frames])
        # The engine counts the chunks of one request; the session's own count replaces it.
        metadata = {"stream": {"generation_chunk_index": 99, "started_event_ids": ["live-input-1"]}}
        metadata["vidu_s3"] = {"updates": updates} if updates else {}
        output._multimodal_output = {"metadata": metadata}
        if "audio" in unit:
            output._multimodal_output["audio"] = np.repeat(unit["audio"][:, None], 2, axis=1)
            metadata["audio"] = {"sample_rate": 48_000}
        return output

    @staticmethod
    def _output(request_id, *, images=(), custom_output=None):
        return OmniRequestOutput.from_diffusion(
            request_id=request_id, images=list(images), custom_output=custom_output, finished=False
        )

    async def submit_interaction_async(self, request_id, *, interaction, on_error=None):
        unit = interaction["event"]["multi_modal_data"]["vidu_s3_unit"]
        if self.reject_units:
            await on_error(interaction["event_id"], "rejected")
            return
        self.units.append(unit)
        self.running[request_id].put_nowait(unit)

    async def abort(self, request_id, *, timeout=None):
        del timeout
        self.aborted.append(request_id)
        if request_id in self.running:
            self.running[request_id].put_nowait(None)

    @property
    def media(self) -> list[dict]:
        return [unit for unit in self.units if "prepare" not in unit]

    @property
    def controls(self) -> list[dict]:
        return [unit for unit in self.units if "prepare" in unit]


class _Session:
    """A client whose ``send`` returns the reply, keeping the chunks that arrive in between."""

    def __init__(self, ws, engine: _Engine) -> None:
        self.ws = ws
        self.engine = engine
        self.chunks: list[dict] = []
        self.media_bytes = bytearray()
        self.num_bytes = 0
        self.replies: deque[dict] = deque()

    def _receive(self) -> None:
        message = self.ws.receive_json()
        if message["type"] == "video.chunk_metadata":
            payload = self.ws.receive_bytes()
            self.media_bytes.extend(payload)
            self.num_bytes += len(payload)
            if message["kind"] == "media":
                self.chunks.append(message)
        else:
            self.replies.append(message)

    def reply(self) -> dict:
        while not self.replies:
            self._receive()
        return self.replies.popleft()

    def send(self, kind: str, *data: bytes, **fields) -> dict:
        self.ws.send_json({"type": f"session.input.{kind}", **fields})
        for item in data:
            self.ws.send_bytes(item)
        while True:
            for message in self.replies:
                if message["type"].startswith("session.input.") or message.get("code") == "input_rejected":
                    self.replies.remove(message)
                    return message
            self._receive()

    def prompt(self, event_id: str, text: str) -> None:
        self.ws.send_json(
            {"type": "session.interaction", "interaction": {"event_id": event_id, "event": {"prompt": text}}}
        )
        assert self.reply()["type"] == "session.interaction.queued"

    def wait_for_chunks(self, count: int) -> list[dict]:
        while len(self.chunks) < count:
            self._receive()
            assert not self.replies, self.replies
        return self.chunks

    def hold_rendering(self) -> None:
        self.ws.portal.call(self.engine.render.clear)

    def render(self) -> None:
        self.ws.portal.call(self.engine.render.set)


def _app(engine, live_input, stall_timeout: float = 5) -> FastAPI:
    app = FastAPI()
    handler = OmniStreamingVideoOutputHandler(
        engine_client=engine,
        model_name="m",
        stage_configs=engine.stage_configs,
        stall_timeout=stall_timeout,
        live_input_class=live_input,
    )

    app.state.open_sessions = 0

    @app.websocket("/v1/realtime/video")
    async def endpoint(websocket: WebSocket):
        app.state.open_sessions += 1
        try:
            await handler.handle_session(websocket)
        finally:
            app.state.open_sessions -= 1

    return app


@contextmanager
def _connect(client: TestClient):
    """Open a session, and on leaving wait for the server to end it.

    The test client cancels a handler that is still running when it exits, and
    a handler interrupted during its own cleanup makes the test fail.
    """
    state = client.app.state
    others = state.open_sessions

    async def session_ended() -> None:
        while state.open_sessions > others:
            await asyncio.sleep(0.001)

    with client.websocket_connect("/v1/realtime/video") as ws:
        yield ws
        ws.close()
        ws.portal.call(asyncio.wait_for, session_ended(), 5)


def _start(ws, image: bytes | None = None, **fields) -> dict:
    message = {"type": "session.start", "prompt": "talk", "extra_params": {"live_input": True}, **fields}
    if image is not None:
        message["image_reference"] = {"image_url": "data:image/png;base64," + base64.b64encode(image).decode()}
    ws.send_json(message)
    return ws.receive_json()


@pytest.fixture
def avatar():
    engine = _Engine("avatar")
    with (
        TestClient(_app(engine, ViduS3AvatarInput)) as client,
        _connect(client) as ws,
    ):
        assert _start(ws, _image(1))["input"]["unit_samples"] == UNIT
        yield _Session(ws, engine)
        ws.portal.call(engine.render.set)


@pytest.fixture
def editing():
    engine = _Engine("editing")
    with (
        TestClient(_app(engine, ViduS3EditingInput)) as client,
        _connect(client) as ws,
    ):
        assert _start(ws, _image(1))["input"]["unit_frames"] == 4
        yield _Session(ws, engine)
        ws.portal.call(engine.render.set)


# ---- shared messages ----


def test_speech_renders_while_it_arrives(avatar):
    reply = avatar.send("append", _pcm(1, UNIT + 100), event_id="a1")
    assert reply["type"] == "session.input.appended" and reply["event_id"] == "a1"
    avatar.wait_for_chunks(1)
    avatar.send("append", _pcm(2))
    avatar.wait_for_chunks(2)
    assert avatar.send("commit")["buffered_samples"] in (0, UNIT)
    avatar.wait_for_chunks(3)

    assert [chunk["generation_chunk_index"] for chunk in avatar.chunks] == [0, 1, 2]
    spoken = np.concatenate([unit["audio"] for unit in avatar.engine.media]) * 32768
    assert (spoken[: UNIT + 100] == 1).all() and (spoken[UNIT + 100 : 2 * UNIT + 100] == 2).all()
    assert not spoken[2 * UNIT + 100 :].any()
    (opening,) = avatar.engine.openings
    assert opening["prompt"] == opening["prepare"] == "talk"
    assert _level(opening["reference_images"][0]) == 1
    assert avatar.engine.sampling_params.fps == 24


def test_clear_drops_all_but_the_units_in_flight_and_names_the_next_chunk(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.hold_rendering()
    avatar.send("append", _pcm(1, 10 * UNIT))
    cleared = avatar.send("clear", event_id="c1")
    assert cleared["discarded_samples"] == 8 * UNIT
    assert cleared["next_chunk_index"] == 3 and cleared["event_id"] == "c1"

    avatar.send("append", _pcm(2))
    avatar.render()
    avatar.wait_for_chunks(4)
    assert [round(unit["audio"][0] * 32768) for unit in avatar.engine.media] == [1, 1, 1, 2]


def test_finish_renders_everything_buffered_before_the_session_ends(avatar):
    avatar.hold_rendering()
    avatar.send("append", _pcm(1, 4 * UNIT + 10))
    reply = avatar.send("finish")
    assert reply["type"] == "session.input.finish.queued"
    late = avatar.send("append", _pcm(2))
    assert late["code"] == "input_rejected" and "finished" in late["message"]
    avatar.render()
    done = avatar.reply()
    assert done["type"] == "session.done" and not done["stopped"]
    assert len(avatar.chunks) == 5
    assert not avatar.engine.running


def test_cancel_after_finish_is_refused_and_the_buffered_input_still_renders(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.hold_rendering()
    avatar.send("append", _pcm(1, 4 * UNIT))
    avatar.send("finish")
    late = avatar.send("cancel")
    assert late["code"] == "input_rejected" and "finished" in late["message"]
    avatar.render()
    done = avatar.reply()
    assert done["type"] == "session.done" and not done["stopped"]
    assert len(avatar.chunks) == 5


def test_a_burst_of_messages_waits_for_the_replies_instead_of_ending_the_session(avatar, monkeypatch):
    send_json = WebSocketTransport.send_json

    async def slow_send_json(self, payload, **kwargs):
        await asyncio.sleep(0.001)
        await send_json(self, payload, **kwargs)

    monkeypatch.setattr(WebSocketTransport, "send_json", slow_send_json)
    avatar.hold_rendering()
    count = 3 * _MAX_CONTROL_RESPONSE_QUEUE_SIZE
    for index in range(count):
        avatar.ws.send_json({"type": "session.input.clear", "event_id": f"c{index}"})
    assert [avatar.reply()["event_id"] for _ in range(count)] == [f"c{index}" for index in range(count)]
    avatar.render()
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)


def test_a_client_that_takes_no_replies_is_ended_by_the_stall_timeout(monkeypatch):
    engine = _Engine("avatar")
    client_reads = asyncio.Event()
    send_json = WebSocketTransport.send_json

    async def blocked_send_json(self, payload, **kwargs):
        if payload["type"] == "session.input.cleared":
            await client_reads.wait()
        await send_json(self, payload, **kwargs)

    monkeypatch.setattr(WebSocketTransport, "send_json", blocked_send_json)
    with (
        TestClient(_app(engine, ViduS3AvatarInput, stall_timeout=0.5)) as client,
        _connect(client) as ws,
    ):
        assert _start(ws, _image(1))["type"] == "video.start"
        for _ in range(3 * _MAX_CONTROL_RESPONSE_QUEUE_SIZE):
            ws.send_json({"type": "session.input.clear"})
        deadline = time.monotonic() + 5
        while engine.running or not engine.aborted:
            assert time.monotonic() < deadline, "the stalled session still holds the engine"
            time.sleep(0.02)
        ws.portal.call(client_reads.set)


def test_finish_without_input_ends_the_session(avatar):
    avatar.send("finish")
    assert avatar.reply()["type"] == "session.done"
    assert not avatar.chunks and not avatar.engine.running


def test_stop_ends_the_session_without_rendering_the_rest(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.hold_rendering()
    avatar.send("append", _pcm(1, 5 * UNIT))
    avatar.ws.send_json({"type": "session.stop"})
    done = avatar.reply()
    assert done["type"] == "session.done" and done["stopped"]
    assert len(avatar.chunks) == 1 and not avatar.engine.running


def test_cancel_drops_unfinished_chunks_and_reopens_from_the_latest_conditions(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.hold_rendering()
    avatar.send("append", _pcm(1, 5 * UNIT))
    avatar.prompt("p1", "wave")
    avatar.send("reference", _image(7), event_id="r1")
    cancelled = avatar.send("cancel", event_id="x")
    assert cancelled["type"] == "session.input.cancelled"
    assert cancelled["discarded_samples"] == 3 * UNIT and cancelled["next_chunk_index"] == 1

    avatar.send("append", _pcm(2))
    avatar.render()
    avatar.wait_for_chunks(2)
    assert avatar.chunks[1]["generation_chunk_index"] == cancelled["next_chunk_index"]
    assert avatar.chunks[1]["completed_event_ids"] == ["p1", "r1"]
    first, second = avatar.engine.openings
    assert first["prompt"] == "talk" and second["prompt"] == "wave"
    assert _level(second["reference_images"][0]) == 7
    assert round(avatar.engine.media[-1]["audio"][0] * 32768) == 2


def test_cancel_twice_before_any_speech_keeps_the_session_usable(avatar):
    avatar.send("cancel")
    assert avatar.send("cancel")["next_chunk_index"] == 0
    avatar.send("append", _pcm(3))
    avatar.wait_for_chunks(1)
    avatar.send("finish")
    assert avatar.reply()["type"] == "session.done"


@pytest.mark.parametrize(
    ("kind", "data", "fields", "message"),
    [
        ("append", [b"\x00"], {}, "16-bit"),
        ("append", [_pcm(0, MAX_BUFFERED_SPEECH_SECONDS * 48_000 + UNIT)], {}, "can be buffered"),
        ("append", [_pcm(9)], {"event_id": ""}, "event_id"),
        ("reset", [], {}, "requires an event_id"),
        ("reference", [_image(1)], {}, "requires an event_id"),
        ("reference", [b"not an image"], {"event_id": "r"}, "Invalid reference image"),
        ("reference", [_image(1), _image(2)], {"event_id": "r", "images": 2}, "at most 1 reference"),
        ("rewind", [], {}, "Unknown message type"),
    ],
    ids=["odd-bytes", "full", "bad-id", "reset-id", "reference-id", "bad-image", "two-portraits", "unknown"],
)
def test_a_rejected_input_leaves_the_session_running(avatar, kind, data, fields, message):
    error = avatar.send(kind, *data, **fields)
    assert error["type"] == "error" and error["code"] == "input_rejected" and message in error["message"]
    avatar.send("append", _pcm(3))
    avatar.wait_for_chunks(1)
    assert [round(unit["audio"][0] * 32768) for unit in avatar.engine.media] == [3]


def test_a_unit_the_engine_rejects_ends_the_session(avatar):
    avatar.engine.reject_units = True
    avatar.send("append", _pcm(1))
    error = avatar.reply()
    assert error["type"] == "error" and "rejected the session input" in error["message"]
    assert not avatar.engine.running


@pytest.mark.parametrize(
    ("live_input", "fields", "message"),
    [
        (None, {}, "does not support live_input"),
        (ViduS3AvatarInput, {"num_frames": 49}, "num_frames"),
        (ViduS3AvatarInput, {"fps": 12}, "24 FPS"),
        (ViduS3AvatarInput, {"streaming_buffer_seconds": 2}, "pacing"),
        (ViduS3AvatarInput, {"extra_params": {"live_input": True, "audio_base64": "AA=="}}, "audio_base64"),
    ],
    ids=["unsupported", "num-frames", "fps", "pacing", "whole-clip"],
)
def test_start_is_refused_before_generation(live_input, fields, message):
    engine = _Engine("avatar")
    with TestClient(_app(engine, live_input)) as client, _connect(client) as ws:
        error = _start(ws, **fields)
    assert error["type"] == "error" and message in error["message"]
    assert not engine.openings


# ---- Avatar conditions ----


def test_avatar_updates_overtake_buffered_speech_and_are_reported_on_their_chunk(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.hold_rendering()
    avatar.send("append", _pcm(1, 5 * UNIT))
    queued = avatar.send("reset", event_id="k1")
    assert queued["type"] == "session.input.reset.queued" and queued["next_chunk_index"] == 3
    avatar.prompt("p1", "wave")
    assert avatar.send("reference", _image(7), event_id="r1")["type"] == "session.input.reference.queued"
    avatar.render()
    avatar.wait_for_chunks(6)
    assert [sorted(chunk["completed_event_ids"]) for chunk in avatar.chunks] == [[], [], [], ["k1", "p1", "r1"], [], []]
    reset, prompt, portrait = avatar.engine.controls
    assert reset["prepare"] == "" and prompt["prepare"] == "wave" and "reference_images" not in prompt
    assert _level(portrait["reference_images"][0]) == 7


def test_a_new_portrait_is_cropped_to_the_aspect_ratio_of_the_video(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.send("reference", _image(7, size=(200, 200)), event_id="r1")
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(2)
    (portrait,) = avatar.engine.controls
    assert Image.open(io.BytesIO(portrait["reference_images"][0])).size == (200, 150)


def test_a_smaller_portrait_is_not_upscaled_to_a_large_opening_portrait():
    engine = _Engine("avatar")
    with (
        TestClient(_app(engine, ViduS3AvatarInput)) as client,
        _connect(client) as ws,
    ):
        assert _start(ws, _image(1, size=(1200, 1600)))["type"] == "video.start"
        session = _Session(ws, engine)
        session.send("append", _pcm(1))
        session.wait_for_chunks(1)
        session.send("reference", _image(7, size=(512, 512)), event_id="r1")
        session.send("append", _pcm(1))
        session.wait_for_chunks(2)
    (portrait,) = engine.controls
    assert Image.open(io.BytesIO(portrait["reference_images"][0])).size == (384, 512)


def test_a_new_portrait_reaches_the_engine_upright_and_with_its_own_pixels(avatar):
    noise = np.random.default_rng(0).integers(0, 256, (120, 200, 3), dtype=np.uint8)
    stored = Image.fromarray(noise)
    exif = stored.getexif()
    exif[ExifTags.Base.Orientation] = 6
    source = io.BytesIO()
    stored.save(source, format="PNG", exif=exif)

    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.send("reference", source.getvalue(), event_id="r1")
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(2)

    upright = stored.transpose(Image.Transpose.ROTATE_270)
    expected = ImageOps.fit(upright, (120, 90), method=Image.Resampling.BICUBIC)
    (portrait,) = avatar.engine.controls
    received = Image.open(io.BytesIO(portrait["reference_images"][0]))
    assert received.size == expected.size
    assert ImageChops.difference(received, expected).getbbox() is None


def test_a_portrait_is_refused_before_it_is_prepared_while_too_many_updates_wait(avatar, monkeypatch):
    prepared = []
    prepare_references = live_input_messages.prepare_references

    def record(live, images):
        prepared.append(images)
        return prepare_references(live, images)

    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    monkeypatch.setattr(live_input_messages, "prepare_references", record)
    avatar.hold_rendering()
    for i in range(MAX_PENDING_UPDATES):
        avatar.prompt(f"p{i}", f"prompt {i}")
    refused = avatar.send("reference", _image(7), event_id="r1")
    assert refused["code"] == "input_rejected" and "too many pending updates" in refused["message"]
    assert not prepared

    avatar.render()
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(2)
    assert avatar.send("reference", _image(7), event_id="r1")["type"] == "session.input.reference.queued"
    assert len(prepared) == 1


def test_paused_avatar_stream_flushes_low_latency_fragments_before_finish(avatar):
    avatar.send("append", _pcm(1000, 2 * UNIT))
    avatar.wait_for_chunks(2)
    with av.open(io.BytesIO(avatar.media_bytes), format="mp4") as container:
        decoded_frames = sum(1 for _ in container.decode(video=0))
    with av.open(io.BytesIO(avatar.media_bytes), format="mp4") as container:
        decoded_samples = sum(frame.samples for frame in container.decode(audio=0))
    # 20 ms fragment duration keeps at most 1 video frame buffered while paused.
    assert decoded_frames >= 23
    assert decoded_samples >= 44_000


def test_concurrent_live_session_is_rejected_with_server_busy_and_cannot_hijack_cancel():
    engine = _Engine("avatar")
    with TestClient(_app(engine, ViduS3AvatarInput)) as client:
        with _connect(client) as ws1:
            assert _start(ws1, _image(1))["type"] == "video.start"
            session1 = _Session(ws1, engine)
            session1.send("append", _pcm(1))
            session1.wait_for_chunks(1)

            with _connect(client) as ws2:
                busy = _start(ws2, _image(2))
                assert busy["type"] == "error" and busy["code"] == "server_busy"

            session1.send("cancel")
            session1.send("append", _pcm(3))
            session1.wait_for_chunks(2)
            session1.send("finish")
            assert session1.reply()["type"] == "session.done"

        with _connect(client) as ws3:
            assert _start(ws3, _image(4))["type"] == "video.start"


def test_pipelined_prompt_and_cancel_preserve_wire_order_and_stop_aborts_reopened_rollout(avatar):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    # Send prompt + cancel + append back-to-back without awaiting intermediate replies.
    avatar.ws.send_json(
        {"type": "session.interaction", "interaction": {"event_id": "p-fast", "event": {"prompt": "smile"}}}
    )
    avatar.ws.send_json({"type": "session.input.cancel", "event_id": "c-fast"})
    avatar.ws.send_json({"type": "session.input.append"})
    avatar.ws.send_bytes(_pcm(2))
    assert avatar.reply()["type"] == "session.interaction.queued"
    assert avatar.reply()["type"] == "session.input.cancelled"
    assert avatar.reply()["type"] == "session.input.appended"
    avatar.wait_for_chunks(2)
    assert avatar.engine.openings[-1]["prompt"] == "smile"
    assert avatar.chunks[1]["completed_event_ids"] == ["p-fast"]

    # Stopping on the second rollout must abort the active rollout ID (-1), not the initial ID.
    avatar.hold_rendering()
    avatar.send("append", _pcm(3))
    avatar.ws.send_json({"type": "session.stop"})
    done = avatar.reply()
    assert done["type"] == "session.done" and done["stopped"]
    assert avatar.engine.aborted[-1].endswith("-1")


def test_duplicate_event_ids_and_post_finish_prompts_are_rejected(avatar):
    assert avatar.send("reset", event_id="dup")["type"] == "session.input.reset.queued"
    conflict = avatar.send("reference", _image(2), event_id="dup")
    assert conflict["code"] == "input_rejected" and "event_id_conflict" in conflict["message"]
    avatar.ws.send_json(
        {"type": "session.interaction", "interaction": {"event_id": "dup", "event": {"prompt": "wave"}}}
    )
    assert avatar.reply()["code"] == "event_id_conflict"

    avatar.send("finish")
    assert avatar.reply()["type"] == "session.done"


def test_idle_consecutive_updates_are_coalesced_before_next_chunk(avatar):
    avatar.send("reference", _image(5), event_id="r1")
    avatar.send("reference", _image(6), event_id="r2")
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    assert avatar.chunks[0]["completed_event_ids"] == ["r2"]
    assert avatar.chunks[0]["coalesced_event_ids"] == ["r1"]


@pytest.mark.parametrize("kind", ["prompt", "reference"])
def test_a_failed_avatar_update_is_reported_and_not_used_after_a_cancel(avatar, kind):
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(1)
    avatar.engine.fail_updates = True
    if kind == "prompt":
        avatar.prompt("bad", "wave")
    else:
        avatar.send("reference", _image(7), event_id="bad")
    avatar.send("append", _pcm(1))
    error = avatar.reply()
    assert error["code"] == "interaction_failed" and error["event_id"] == "bad"
    avatar.wait_for_chunks(2)
    avatar.send("cancel")
    avatar.send("append", _pcm(1))
    avatar.wait_for_chunks(3)
    assert [(opening["prompt"], _level(opening["reference_images"][0])) for opening in avatar.engine.openings] == [
        ("talk", 1),
        ("talk", 1),
    ]


# ---- Editing ----


def _append_frames(session: _Session, levels) -> None:
    for level in levels:
        assert session.send("append", _image(level))["type"] == "session.input.appended"


def _frame_levels(engine: _Engine) -> list[list[int]]:
    units = [*engine.openings, *engine.media]
    return [[_level(frame) for frame in unit["video_frames"]] for unit in units]


def test_camera_frames_render_as_one_then_fours_and_finish_pads_the_tail(editing):
    _append_frames(editing, range(10, 21))
    editing.wait_for_chunks(3)
    editing.send("finish")
    assert editing.reply()["type"] == "session.done"
    assert [chunk["num_frames"] for chunk in editing.chunks] == [1, 4, 4, 4]
    assert _frame_levels(editing.engine) == [[10], [11, 12, 13, 14], [15, 16, 17, 18], [19, 20, 20, 20]]
    assert _level(editing.engine.openings[0]["reference_images"][0]) == 1


def test_editing_conditions_switch_on_one_frame_once_they_are_ready(editing):
    _append_frames(editing, range(10, 15))
    editing.wait_for_chunks(2)
    editing.prompt("p1", "snow")
    editing.send("reference", _image(7), _image(8), event_id="r1", images=2)
    _append_frames(editing, range(20, 25))
    editing.wait_for_chunks(4)

    assert _frame_levels(editing.engine)[2:] == [[20], [21, 22, 23, 24]]
    # The second update carries the prompt of the first one, which it replaces at the model.
    assert editing.engine.controls[-1]["prepare"] == "snow"
    assert [_level(image) for image in editing.engine.controls[-1]["reference_images"]] == [7, 8]
    reported = [event_id for chunk in editing.chunks for event_id in chunk["completed_event_ids"]]
    assert sorted(reported) == ["p1", "r1"]


def test_editing_reset_opens_a_new_history_on_the_next_frame(editing):
    _append_frames(editing, range(10, 15))
    editing.wait_for_chunks(2)
    editing.send("reset", event_id="k1")
    _append_frames(editing, range(20, 25))
    editing.wait_for_chunks(4)
    assert _frame_levels(editing.engine)[2:] == [[20], [21, 22, 23, 24]]
    assert [chunk["completed_event_ids"] for chunk in editing.chunks] == [[], [], ["k1"], []]


def test_a_failed_editing_update_keeps_the_running_conditions(editing):
    _append_frames(editing, [10])
    editing.wait_for_chunks(1)
    editing.engine.fail_updates = True
    editing.send("reference", _image(7), event_id="bad")
    error = editing.reply()
    assert error["code"] == "interaction_failed" and error["event_id"] == "bad"
    _append_frames(editing, range(11, 15))
    editing.wait_for_chunks(2)
    editing.send("cancel")
    _append_frames(editing, [30])
    editing.wait_for_chunks(3)
    assert [_level(opening["reference_images"][0]) for opening in editing.engine.openings] == [1, 1]
    assert _frame_levels(editing.engine)[1] == [30]


def test_editing_waits_for_a_reference_sent_after_the_start():
    engine = _Engine("editing")
    with (
        TestClient(_app(engine, ViduS3EditingInput)) as client,
        _connect(client) as ws,
    ):
        _start(ws)
        session = _Session(ws, engine)
        _append_frames(session, [10])
        assert "needs a reference image" in session.send("finish")["message"]
        assert not engine.openings
        session.send("reference", _image(7), event_id="r1")
        assert session.wait_for_chunks(1)[0]["completed_event_ids"] == ["r1"]
        session.send("finish")
        assert session.reply()["type"] == "session.done"


def test_editing_accepts_two_references_in_session_start_and_pipelines_on_lifecycle():
    engine = _Engine("editing")
    refs = [
        {"image_url": "data:image/png;base64," + base64.b64encode(_image(11)).decode()},
        {"image_url": "data:image/png;base64," + base64.b64encode(_image(22)).decode()},
    ]
    with (
        TestClient(_app(engine, ViduS3EditingInput)) as client,
        _connect(client) as ws,
    ):
        ws.send_json(
            {
                "type": "session.start",
                "prompt": "edit scene",
                "image_reference": refs,
                "extra_params": {"live_input": True},
            }
        )
        assert ws.receive_json()["type"] == "video.start"
        session = _Session(ws, engine)
        session.hold_rendering()
        _append_frames(session, range(10, 15))
        # While chunk 0 is still blocked on render, lifecycle start has already pipelined unit 1 (4 frames).
        deadline = 0
        while not engine.units and deadline < 40:
            ws.portal.call(asyncio.sleep, 0.005)
            deadline += 1
        assert len(engine.units) == 1 and len(engine.units[0]["video_frames"]) == 4
        session.render()
        session.wait_for_chunks(2)
        session.send("finish")
        assert session.reply()["type"] == "session.done"

    assert [_level(img) for img in engine.openings[0]["reference_images"]] == [11, 22]


def test_unusable_camera_frames_are_refused(editing):
    _append_frames(editing, [10])
    assert "keep the size" in editing.send("append", _image(1, size=(80, 48)))["message"]
    assert "Invalid Vidu S3 image" in editing.send("append", b"\xff\xd8 broken")["message"]
    editing.wait_for_chunks(1)
    editing.hold_rendering()
    _append_frames(editing, [1] * (MAX_BUFFERED_FRAMES + 8))
    assert "can be buffered" in editing.send("append", _image(1))["message"]


# ---- deployments ----


class _ODConfig:
    model_class_name = "ViduS3Pipeline"
    streaming_output = True
    step_execution = True

    def __init__(self, variant):
        self.model_config = {"model_variant": variant}


class _ODEngine:
    stage_configs = ()

    def __init__(self, od_config):
        self._od_config = od_config

    def get_diffusion_od_config(self):
        return self._od_config


def test_only_realtime_deployments_take_live_input():
    avatar = _ODConfig("avatar-mini")
    assert live_input_class(_ODEngine(avatar), None) is ViduS3AvatarInput
    assert live_input_class(_ODEngine(_ODConfig("editing-pro")), None) is ViduS3EditingInput
    avatar.step_execution = False
    assert live_input_class(_ODEngine(avatar), None) is None
