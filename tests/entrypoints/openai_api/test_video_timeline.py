# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import importlib
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi import FastAPI, WebSocket
from starlette.testclient import TestClient
from starlette.types import Message
from websockets.exceptions import ConnectionClosedError

from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.entrypoints.openai.video.generation.timeline import TimelineSession
from vllm_omni.experimental.ar_diffusion.engine import AR_DIFFUSION_MODEL_RUNNER_CLS
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionChunkMetadata, ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_PROTOCOL = "vllm.video.timeline.v1"
_AR_ENGINE = "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"
_START = {"type": "session.start", "prompt": "A", "num_frames": 49, "fps": 24}


class Engine:
    """Return distinct segments at stable, nonuniform decoded-frame boundaries."""

    def __init__(self):
        self.stage_configs = [
            SimpleNamespace(
                stage_type="diffusion",
                final_output=True,
                final_output_type="video",
                diffusion_config=SimpleNamespace(
                    model_class_name="HyNomasPipeline",
                    engine_backend=_AR_ENGINE,
                    step_execution=False,
                    streaming_output=False,
                    custom_pipeline_args={
                        "ar_enable_undo": True,
                        "ar_history_mode": "recent",
                        "ar_history_archive_max_bytes": 10000,
                    },
                ),
            )
        ]
        self.engine = SimpleNamespace(stage_pools=[SimpleNamespace(num_replicas=1)])
        self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
        self.frames = 0
        self.last_start = None
        self.expired = False
        self.closed = False
        self.calls = []

    async def generate(self, prompt, *, request_id, sampling_params_list, **_):
        assert sampling_params_list[0].seed == 42
        tick = ARDiffusionTickRequest.from_extra_args(sampling_params_list[0].extra_args)
        name = tick.prompt or prompt["prompt"]
        self.calls.append((name, tick.chunk_index, [dict(ctrl.data) for ctrl in tick.controls]))
        count, gray = {"A": (3, 30), "B": (2, 105), "C": (4, 195), "withheld": (0, 0)}[name]
        metadata = {
            "ar_diffusion": ARDiffusionChunkMetadata.from_tick(tick).to_dict(),
            "stream": {"frame_start": self.frames},
        }
        result = OmniRequestOutput.from_diffusion(
            request_id=request_id,
            images=[],
            final_output_type="video",
            multimodal_output={"video": np.full((count, 32, 32, 3), gray, dtype=np.uint8), "metadata": metadata},
        )
        result.stage_id = 0
        self.last_start = self.frames
        self.frames += count
        yield result

    async def collective_rpc(self, method, *, args, stage_ids, **_):
        assert stage_ids == [0]
        if method == "undo_last_ar_diffusion_segment":
            assert args[1] == self.calls[-1][1]
            frame = None if self.expired else self.last_start
            if frame is not None:
                self.frames = frame
                self.last_start = None
            return [{"result": [{"frame_start": frame}]}]
        assert method == "close_ar_diffusion_session"
        self.closed = True
        return [{"result": [True]}]


def app_for(engine):
    handler = OmniStreamingVideoOutputHandler(engine_client=engine)
    app = FastAPI()

    @app.websocket("/v1/realtime/video")
    async def video(ws: WebSocket):
        await handler.handle_session(ws)

    return app


@pytest.mark.asyncio
async def test_timeline_bounds_an_invalid_command_reply():
    inbox: asyncio.Queue[Message] = asyncio.Queue()
    inbox.put_nowait({"type": "websocket.receive", "text": "["})

    async def send_json(payload):
        if payload.get("code") == "invalid_command":
            await asyncio.Event().wait()

    timeline = TimelineSession(
        SimpleNamespace(receive=inbox.get, send_json=send_json),
        SimpleNamespace(session_id="timeline"),
        lambda _: (0, 0, b""),
        max_command_size=128,
        timeout=0.01,
    )
    task = asyncio.create_task(timeline.run({}))
    try:
        done, _ = await asyncio.wait({task}, timeout=1)
        assert task in done
        with pytest.raises(asyncio.TimeoutError):
            task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_disconnect_aborts_inflight_timeline_tick_before_closing_session():
    tick_started = asyncio.Event()
    release_tick = asyncio.Event()
    cleanup = []

    class BlockedEngine(Engine):
        async def generate(self, prompt, *, request_id, **kwargs):
            tick_started.set()
            try:
                await release_tick.wait()
            except asyncio.CancelledError:
                cleanup.append(("abort", request_id))
                raise
            async for output in super().generate(prompt, request_id=request_id, **kwargs):
                yield output

        async def collective_rpc(self, method, *, args, stage_ids, **kwargs):
            cleanup.append(("close", args[0]))
            return await super().collective_rpc(method, args=args, stage_ids=stage_ids, **kwargs)

    inbox: asyncio.Queue[Message] = asyncio.Queue()
    outbox: asyncio.Queue[Message] = asyncio.Queue()
    scope = {
        "type": "websocket",
        "scheme": "ws",
        "path": "/v1/realtime/video",
        "query_string": b"",
        "headers": [],
        "subprotocols": [_PROTOCOL],
    }
    app = app_for(BlockedEngine())
    task = asyncio.create_task(app(scope, inbox.get, outbox.put))
    try:
        inbox.put_nowait({"type": "websocket.connect"})
        inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(_START)})
        assert (await asyncio.wait_for(outbox.get(), timeout=2))["subprotocol"] == _PROTOCOL
        start = json.loads((await asyncio.wait_for(outbox.get(), timeout=2))["text"])
        inbox.put_nowait({"type": "websocket.receive", "text": '{"type":"session.next"}'})
        await asyncio.wait_for(tick_started.wait(), timeout=2)
        inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})
        done, _ = await asyncio.wait({task}, timeout=2)
        assert task in done, "The handler waited for generation after its client disconnected"
        task.result()
        (abort, request_id), *closes = cleanup
        assert abort == "abort"
        assert request_id.startswith(f"ar-{start['request_id']}-0-")
        assert closes and all(item == ("close", start["request_id"]) for item in closes)
        assert outbox.empty()
    finally:
        release_tick.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("model_class", ["HyNomasPipeline", "HyNomasModularPipeline"])
@pytest.mark.parametrize(
    ("backend", "runner"),
    [(_AR_ENGINE, None), ("default", AR_DIFFUSION_MODEL_RUNNER_CLS)],
    ids=["legacy-backend", "explicit-runner"],
)
def test_timeline_client_replaces_received_segment_and_preserves_every_pts(
    monkeypatch, tmp_path, model_class, backend, runner
):
    examples = Path(__file__).resolve().parents[3] / "examples/online_serving/streaming_video_generation"
    monkeypatch.syspath_prepend(str(examples))
    client = importlib.import_module("streaming_video_client")
    engine = Engine()
    stage_config = engine.stage_configs[0].diffusion_config
    stage_config.model_class_name = model_class
    stage_config.engine_backend = backend
    stage_config.diffusion_model_runner_cls = runner
    target = tmp_path / "timeline.mp4"
    commands = [
        {"type": "session.next", "camera_trajectory": "pan_left"},
        {"type": "session.next", "prompt": "B", "camera_trajectory": "pan_right"},
        {"type": "session.undo", "timeline_revision": 1},
        {"type": "session.undo"},
        {"type": "session.undo"},
        {"type": "session.next", "prompt": "C"},
    ]
    with TestClient(app_for(engine)).websocket_connect("/v1/realtime/video", subprotocols=[_PROTOCOL]) as ws:

        class ClientSocket:
            subprotocol = ws.accepted_subprotocol

            async def send(self, text):
                ws.send_text(text)

            async def recv(self):
                frame = ws.receive()
                return frame.get("text", frame.get("bytes"))

        asyncio.run(client.receive_timeline(ClientSocket(), _START, commands, target))
    assert engine.closed
    assert engine.calls == [
        ("A", 0, [{"camera_trajectory": "pan_left"}]),
        ("B", 1, [{"camera_trajectory": "pan_right"}]),
        ("C", 1, [{"camera_trajectory": "pan_left"}]),
    ]
    with av.open(str(target)) as media:
        frames = list(media.decode(video=0))
    assert [f.pts * f.time_base for f in frames] == [Fraction(i, 24) for i in range(7)]
    grays = [float(f.to_ndarray(format="rgb24").mean()) for f in frames]
    assert grays == pytest.approx([30] * 3 + [195] * 4, abs=4)


def test_timeline_client_saves_only_complete_segments_after_disconnect(monkeypatch, tmp_path):
    examples = Path(__file__).resolve().parents[3] / "examples/online_serving/streaming_video_generation"
    monkeypatch.syspath_prepend(str(examples))
    client = importlib.import_module("streaming_video_client")
    target = tmp_path / "timeline.mp4"
    target.write_bytes(b"previous output")
    engine = Engine()
    commands = [{"type": "session.next"}, {"type": "session.next", "prompt": "B"}]
    with TestClient(app_for(engine)).websocket_connect("/v1/realtime/video", subprotocols=[_PROTOCOL]) as ws:

        class ClientSocket:
            subprotocol = ws.accepted_subprotocol
            received_second_metadata = False

            async def send(self, text):
                ws.send_text(text)

            async def recv(self):
                if self.received_second_metadata:
                    raise ConnectionClosedError(None, None)
                frame = ws.receive()
                if text := frame.get("text"):
                    reply = json.loads(text)
                    self.received_second_metadata = (
                        reply["type"] == "video.chunk_metadata" and reply["timeline_revision"] == 2
                    )
                return frame.get("text", frame.get("bytes"))

        with pytest.raises(ConnectionClosedError):
            asyncio.run(client.receive_timeline(ClientSocket(), _START, commands, target))

    assert target.read_bytes() == b"previous output"
    with av.open(str(tmp_path / "timeline.partial.mp4")) as media:
        frames = list(media.decode(video=0))
    assert [frame.pts * frame.time_base for frame in frames] == [Fraction(i, 24) for i in range(3)]


def test_expired_undo_keeps_media_and_accepts_new_ticks():
    engine = Engine()
    engine.expired = True
    with TestClient(app_for(engine)).websocket_connect("/v1/realtime/video", subprotocols=[_PROTOCOL]) as ws:
        ws.send_json(_START)
        assert ws.receive_json()["timeline_revision"] == 0
        ws.send_json({"type": "session.next"})
        assert ws.receive_json()["num_frames"] == 3
        assert ws.receive_bytes()
        for rev, error in [(True, "stale_revision"), (None, "stale_revision"), (1, "undo_unavailable")]:
            ws.send_json({"type": "session.undo", "timeline_revision": rev})
            reply = ws.receive_json()
            assert (reply["type"], reply["code"], reply["timeline_revision"]) == ("error", error, 1)
        ws.send_json({"type": "session.next", "prompt": "C", "camera_trajectory": None})
        meta = ws.receive_json()
        assert (meta["frame_start"], meta["num_frames"], meta["timeline_revision"]) == (3, 4, 2)
        assert ws.receive_bytes()
    assert engine.closed
    assert engine.calls[-1] == ("C", 1, [{"camera_trajectory": None}])


def test_undo_before_first_stable_frame_keeps_metadata_and_binary_paired():
    engine = Engine()
    with TestClient(app_for(engine)).websocket_connect("/v1/realtime/video", subprotocols=[_PROTOCOL]) as ws:
        ws.send_json(_START)
        ws.receive_json()
        ws.send_json({"type": "session.next", "prompt": "withheld"})
        meta = ws.receive_json()
        assert (meta["timeline_revision"], meta["frame_start"], meta["num_frames"], meta["byte_length"]) == (1, 0, 0, 0)
        assert ws.receive_bytes() == b""
        ws.send_json({"type": "session.undo", "timeline_revision": 1})
        replacement = ws.receive_json()
        assert (replacement["type"], replacement["frame_start"], replacement["timeline_revision"]) == (
            "video.timeline_replace",
            0,
            2,
        )
        ws.send_json({"type": "session.next"})
        meta = ws.receive_json()
        assert (meta["generation_chunk_index"], meta["frame_start"], meta["num_frames"]) == (0, 0, 3)
        assert ws.receive_bytes()


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"prompt": "A ||| B"}, "one Hy-Nomas prompt"),
        ({"num_frames": 121}, "one Hy-Nomas tick"),
        ({"width": 2048, "height": 704}, "resolution"),
        ({"streaming_buffer_seconds": 2}, "pacing"),
        ({"extra_params": {"close_session": True}}, "lifecycle"),
        ({"extra_params": {"video_codec_options": {"preset": "medium", "bf": "2"}}}, "fixed H.264"),
    ],
)
def test_timeline_rejects_invalid_start_before_generation(overrides, reason):
    engine = Engine()
    with TestClient(app_for(engine)).websocket_connect("/v1/realtime/video", subprotocols=[_PROTOCOL]) as ws:
        ws.send_json({**_START, **overrides})
        response = ws.receive_json()
        assert response["type"] == "error" and reason in response["message"]
    assert not engine.calls


@pytest.mark.parametrize(
    "option",
    ["wrong_model", "wrong_backend", "wrong_runner", "step_execution", "streaming_output", "disabled", "replicated"],
)
def test_timeline_rejects_unsupported_deployment_before_generation(option):
    engine = Engine()
    config = engine.stage_configs[0].diffusion_config
    if option == "wrong_model":
        config.model_class_name = "OtherPipeline"
    elif option == "wrong_backend":
        config.engine_backend = "default"
    elif option == "wrong_runner":
        config.diffusion_model_runner_cls = "vllm_omni.diffusion.worker.diffusion_model_runner.DiffusionModelRunner"
    elif option == "step_execution":
        config.step_execution = True
    elif option == "streaming_output":
        config.streaming_output = True
    elif option == "disabled":
        config.custom_pipeline_args.clear()
    else:
        engine.engine.stage_pools[0].num_replicas = 2
    with TestClient(app_for(engine)).websocket_connect("/v1/realtime/video", subprotocols=[_PROTOCOL]) as ws:
        ws.send_json(_START)
        assert ws.receive_json()["type"] == "error"
    assert not engine.calls
