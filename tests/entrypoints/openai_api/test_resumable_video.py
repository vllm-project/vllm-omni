# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
import json
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import AsyncMock

import av
import numpy as np
import pytest
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.testclient import TestClient
from starlette.types import Message

from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.entrypoints.openai.video.generation.resumable import RESUME_SUBPROTOCOL, run_resumable_video
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionChunkMetadata, ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakeEngine:
    def __init__(self, *, ttl=30, enabled=True, step_execution=False, empty_first_tick=False):
        self.default_sampling_params_list = [OmniDiffusionSamplingParams(num_inference_steps=4)]
        self.stage_configs = [
            SimpleNamespace(
                stage_type="diffusion",
                final_output=True,
                final_output_type="video",
                engine_args={
                    "model_class_name": "HyNomasPipeline",
                    "engine_backend": "ar_diffusion",
                    "step_execution": step_execution,
                    "custom_pipeline_args": {
                        "ar_history_mode": "recent",
                        "ar_pause_max_sessions": int(enabled),
                        "ar_pause_max_bytes": 1024 * 1024,
                        "ar_pause_ttl_seconds": ttl,
                    },
                },
            )
        ]
        self.engine = SimpleNamespace(stage_pools=[SimpleNamespace(num_replicas=1)])
        self.ticks = []
        self.rpc = []
        self.empty_first_tick = empty_first_tick
        self.fail_reserve = False
        self.refuse_resume = False
        self.fail_resume = False
        self.fail_close = False
        self.closed = asyncio.Event()
        self.abort = AsyncMock()

    async def collective_rpc(self, method, *, stage_ids, args, **kwargs):
        assert stage_ids == [0]
        self.rpc.append((method, args[0]))
        if method == "reserve_ar_diffusion_session" and self.fail_reserve:
            raise RuntimeError(f"Lost acknowledgement for {args[0]}")
        if method == "resume_ar_diffusion_session" and self.fail_resume:
            raise RuntimeError(f"Worker error for {args[0]}")
        if method == "close_ar_diffusion_session":
            if self.fail_close:
                raise RuntimeError("Worker temporarily unavailable")
            self.closed.set()
        return [[not (self.refuse_resume and method == "resume_ar_diffusion_session")]]

    async def generate(self, prompt, *, request_id, sampling_params_list, output_modalities):
        assert output_modalities == ["video"]
        tick = ARDiffusionTickRequest.from_extra_args(sampling_params_list[0].extra_args)
        assert tick.request_id == request_id
        assert ("reserve_ar_diffusion_session", tick.session_id) in self.rpc
        self.ticks.append(tick)
        start = max(0, tick.chunk_index - int(self.empty_first_tick)) * 2
        count = 0 if self.empty_first_tick and tick.chunk_index == 0 else 2
        result = OmniRequestOutput.from_diffusion(
            request_id=request_id,
            images=[],
            multimodal_output={
                "video": np.full((count, 32, 32, 3), 32 + start, dtype=np.uint8),
                "metadata": {
                    "stream": {"frame_start": start},
                    "ar_diffusion": ARDiffusionChunkMetadata.from_tick(tick).to_dict(),
                },
            },
            final_output_type="video",
        )
        result.stage_id = 0
        yield result


def build_app(engine):
    handler = OmniStreamingVideoOutputHandler(engine_client=engine, model_name="hy-nomas")
    app = FastAPI()

    @app.websocket("/v1/realtime/video")
    async def stream(websocket: WebSocket):
        await handler.handle_session(websocket)

    return app


def build_client(**options):
    engine = FakeEngine(**options)
    return TestClient(build_app(engine)), engine


def connect(client):
    return client.websocket_connect("/v1/realtime/video", subprotocols=[RESUME_SUBPROTOCOL])


def start(websocket, **fields):
    websocket.send_json({"type": "session.start", "prompt": "garden", "height": 32, "width": 32, **fields})
    return websocket.receive_json()


def read_segment(websocket, *, frame_start, **fields):
    websocket.send_json({"type": "session.next", **fields})
    info = websocket.receive_json()
    assert info["type"] == "video.chunk_metadata" and info["frame_start"] == frame_start
    data = websocket.receive_bytes()
    assert len(data) == info["byte_length"] and data[4:8] == b"ftyp"
    with av.open(io.BytesIO(data)) as container:
        pictures = list(container.decode(video=0))
    assert info["num_frames"] == len(pictures) == 2
    assert [(picture.pts * picture.time_base) for picture in pictures] == [0, Fraction(1, 24)]
    return [Fraction(info["frame_start"], 24) + picture.pts * picture.time_base for picture in pictures]


def pause(websocket):
    websocket.send_json({"type": "session.pause"})
    response = websocket.receive_json()
    assert response["type"] == "session.paused"
    return response["resume_token"]


async def wait_for_worker_close(engine):
    await asyncio.wait_for(engine.closed.wait(), timeout=4)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["session.next", "session.finish"])
async def test_disconnect_cancels_inflight_generation_before_worker_close(command):
    tick_started = asyncio.Event()
    release_tick = asyncio.Event()
    lifecycle = []

    class BlockedEngine(FakeEngine):
        async def generate(self, prompt, *, request_id, **kwargs):
            tick_started.set()
            try:
                await release_tick.wait()
            except asyncio.CancelledError:
                lifecycle.append("abort")
                raise
            async for result in super().generate(prompt, request_id=request_id, **kwargs):
                yield result

        async def collective_rpc(self, method, **kwargs):
            lifecycle.append(method)
            return await super().collective_rpc(method, **kwargs)

    engine = BlockedEngine()
    inbox: asyncio.Queue[Message] = asyncio.Queue()
    outbox: asyncio.Queue[Message] = asyncio.Queue()
    scope = {
        "type": "websocket",
        "scheme": "ws",
        "path": "/v1/realtime/video",
        "query_string": b"",
        "headers": [],
        "subprotocols": [RESUME_SUBPROTOCOL],
    }
    task = asyncio.create_task(build_app(engine)(scope, inbox.get, outbox.put))
    try:
        inbox.put_nowait({"type": "websocket.connect"})
        inbox.put_nowait({"type": "websocket.receive", "text": '{"type":"session.start","prompt":"garden"}'})
        assert (await asyncio.wait_for(outbox.get(), timeout=3))["subprotocol"] == RESUME_SUBPROTOCOL
        assert json.loads((await asyncio.wait_for(outbox.get(), timeout=3))["text"])["type"] == "video.start"
        inbox.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": command})})
        await asyncio.wait_for(tick_started.wait(), timeout=3)
        inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})
        done, _ = await asyncio.wait({task}, timeout=3)
        assert task in done
        task.result()
        reserve, abort, *closes = lifecycle
        assert (reserve, abort) == ("reserve_ar_diffusion_session", "abort")
        assert closes and set(closes) == {"close_ar_diffusion_session"}
        assert outbox.empty()
    finally:
        release_tick.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_disconnect_drops_buffered_command_at_tick_boundary():
    inbox: asyncio.Queue[Message] = asyncio.Queue()
    tick_started = asyncio.Event()
    tick_completed = asyncio.get_running_loop().create_future()
    lifecycle = []

    async def next_segment(*args):
        lifecycle.append("tick")
        tick_started.set()
        await tick_completed

    async def close_active(state):
        lifecycle.append("close")

    socket = SimpleNamespace(receive=inbox.get)
    state = SimpleNamespace(start=AsyncMock(), next_segment=next_segment)
    registry = SimpleNamespace(close_active=close_active)
    command: Message = {"type": "websocket.receive", "text": '{"type":"session.next"}'}
    inbox.put_nowait(command)
    task = asyncio.create_task(
        run_resumable_video(socket, registry, state, resumed=False, timeout=300, max_command_size=1024)
    )
    try:
        await asyncio.wait_for(tick_started.wait(), timeout=3)
        inbox.put_nowait(command)
        inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})
        await asyncio.sleep(0)
        tick_completed.set_result(None)
        with pytest.raises(WebSocketDisconnect):
            await asyncio.wait_for(task, timeout=3)
        assert lifecycle == ["tick", "close"]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_pause_reconnect_preserves_controls_and_media_timeline():
    client, engine = build_client()
    with client:
        with connect(client) as first:
            assert first.accepted_subprotocol == RESUME_SUBPROTOCOL
            opened = start(first)
            first.send_json({"type": "session.pause"})
            assert first.receive_json()["code"] == "pause_unavailable"
            assert [name for name, _ in engine.rpc] == ["reserve_ar_diffusion_session"]
            times = read_segment(first, frame_start=0, prompt="bridge", camera_trajectory="pan_left")
            token = pause(first)
        with connect(client) as second:
            second.send_json({"type": "session.resume", "resume_token": token})
            resumed = second.receive_json()
            assert resumed["resumed"] and resumed["frame_start"] == 2 and resumed["generation_chunk_index"] == 1
            assert resumed["request_id"] == opened["request_id"]
            with connect(client) as replay:
                replay.send_json({"type": "session.resume", "resume_token": token})
                assert replay.receive_json()["code"] == "invalid_resume_token"
            times += read_segment(second, frame_start=2)
            second.send_json({"type": "session.stop"})
            assert second.receive_json()["num_frames"] == 4
    assert times == [Fraction(i, 24) for i in range(4)]
    initial, restored = engine.ticks
    assert initial.session_id == restored.session_id and initial.session_id.startswith("video_resume-")
    assert initial.session_id not in json.dumps([opened, resumed])
    assert initial.prompt == restored.prompt == "bridge" and initial.controls == restored.controls
    assert engine.rpc == [
        ("reserve_ar_diffusion_session", initial.session_id),
        ("pause_ar_diffusion_session", initial.session_id),
        ("resume_ar_diffusion_session", initial.session_id),
        ("close_ar_diffusion_session", initial.session_id),
    ]
    engine.abort.assert_not_awaited()


def test_resume_refusal_keeps_token_until_success():
    client, engine = build_client()
    with client:
        with connect(client) as first:
            start(first)
            read_segment(first, frame_start=0)
            token = pause(first)
        engine.refuse_resume = True
        with connect(client) as refused:
            refused.send_json({"type": "session.resume", "resume_token": token})
            assert refused.receive_json()["code"] == "resume_unavailable"
        engine.refuse_resume = False
        with connect(client) as retry:
            retry.send_json({"type": "session.resume", "resume_token": token})
            assert retry.receive_json()["resumed"]
    assert [name for name, _ in engine.rpc].count("close_ar_diffusion_session") == 1


def test_paused_session_expires_without_an_active_socket():
    client, engine = build_client(ttl=1)
    with client:
        with connect(client) as socket:
            start(socket)
            read_segment(socket, frame_start=0)
            token = pause(socket)

        client.portal.call(wait_for_worker_close, engine)
        with connect(client) as expired:
            expired.send_json({"type": "session.resume", "resume_token": token})
            assert expired.receive_json()["code"] == "invalid_resume_token"


def test_token_can_cancel_paused_session():
    client, engine = build_client()
    with client:
        with connect(client) as first:
            start(first)
            read_segment(first, frame_start=0)
            token = pause(first)
        with connect(client) as cancel:
            cancel.send_json({"type": "session.cancel", "resume_token": token})
            assert cancel.receive_json() == {"type": "session.done", "stopped": True}
        with connect(client) as retry:
            retry.send_json({"type": "session.resume", "resume_token": token})
            assert retry.receive_json()["code"] == "invalid_resume_token"
    assert [name for name, _ in engine.rpc].count("close_ar_diffusion_session") == 1


def test_failed_resume_revokes_token_and_does_not_disclose_worker_identity():
    client, engine = build_client()
    with client:
        with connect(client) as first:
            start(first)
            read_segment(first, frame_start=0)
            token = pause(first)
        engine.fail_resume = True
        engine.fail_close = True
        with connect(client) as failed:
            failed.send_json({"type": "session.resume", "resume_token": token})
            assert failed.receive_json() == {
                "type": "error",
                "code": "session_failed",
                "message": "Resumable video session failed.",
            }
        with connect(client) as retry:
            retry.send_json({"type": "session.resume", "resume_token": token})
            assert retry.receive_json()["code"] == "invalid_resume_token"
        with connect(client) as full:
            assert start(full)["code"] == "session_capacity"
        engine.fail_close = False
        client.portal.call(wait_for_worker_close, engine)


def test_reservation_with_lost_acknowledgement_is_released_before_new_admission():
    client, engine = build_client()
    with client:
        engine.fail_reserve = True
        engine.fail_close = True
        with connect(client) as failed:
            assert start(failed)["code"] == "session_failed"
        with connect(client) as full:
            assert start(full)["code"] == "session_capacity"
        engine.fail_reserve = False
        engine.fail_close = False
        client.portal.call(wait_for_worker_close, engine)
        with connect(client) as available:
            assert start(available)["type"] == "video.start"
    failed_reservation = engine.rpc[0][1]
    assert engine.rpc[:2] == [
        ("reserve_ar_diffusion_session", failed_reservation),
        ("close_ar_diffusion_session", failed_reservation),
    ]


def test_stop_retries_failed_cleanup_and_keeps_active_capacity_reserved():
    client, engine = build_client()
    with client:
        with connect(client) as first:
            start(first)
            read_segment(first, frame_start=0)
            engine.fail_close = True
            first.send_json({"type": "session.stop"})
            assert first.receive_json()["code"] == "session_failed"
        with connect(client) as full:
            assert start(full)["code"] == "session_capacity"
        engine.fail_close = False
        client.portal.call(wait_for_worker_close, engine)
        with connect(client) as available:
            assert start(available)["type"] == "video.start"
    assert [name for name, _ in engine.rpc].count("close_ar_diffusion_session") >= 3


def test_failed_cancel_keeps_paused_capacity_reserved_until_worker_cleanup():
    client, engine = build_client()
    with client:
        with connect(client) as first:
            start(first)
            read_segment(first, frame_start=0)
            token = pause(first)
        engine.fail_close = True
        with connect(client) as cancel:
            cancel.send_json({"type": "session.cancel", "resume_token": token})
            assert cancel.receive_json()["code"] == "session_failed"
        with connect(client) as replay:
            replay.send_json({"type": "session.resume", "resume_token": token})
            assert replay.receive_json()["code"] == "invalid_resume_token"
        with connect(client) as next_socket:
            start(next_socket)
            read_segment(next_socket, frame_start=0)
            next_socket.send_json({"type": "session.pause"})
            assert next_socket.receive_json()["code"] == "pause_unavailable"
            engine.fail_close = False
            client.portal.call(wait_for_worker_close, engine)
            new_token = pause(next_socket)
            assert new_token != token
        with connect(client) as cancel:
            cancel.send_json({"type": "session.cancel", "resume_token": new_token})
            assert cancel.receive_json()["type"] == "session.done"


def test_empty_stable_output_keeps_absolute_frame_position():
    client, engine = build_client(empty_first_tick=True)
    with client:
        with connect(client) as first:
            opened = start(first)
            first.send_json({"type": "session.next"})
            assert first.receive_json() == {
                "type": "video.chunk_metadata",
                "request_id": opened["request_id"],
                "kind": "pending",
                "frame_start": 0,
                "num_frames": 0,
                "byte_length": 0,
                "generation_chunk_index": 0,
            }
            token = pause(first)
        with connect(client) as second:
            second.send_json({"type": "session.resume", "resume_token": token})
            resumed = second.receive_json()
            assert resumed["resumed"] and resumed["frame_start"] == 0 and resumed["generation_chunk_index"] == 1
            read_segment(second, frame_start=0)
    assert len(engine.ticks) == 2


def test_finish_sends_final_tick_and_media_before_done():
    client, engine = build_client()
    with client, connect(client) as socket:
        start(socket)
        read_segment(socket, frame_start=0)
        socket.send_json({"type": "session.finish"})
        info = socket.receive_json()
        assert info["frame_start"] == 2 and info["num_frames"] == 2
        assert len(socket.receive_bytes()) == info["byte_length"]
        assert socket.receive_json() == {
            "type": "session.done",
            "request_id": info["request_id"],
            "stopped": False,
            "num_frames": 4,
        }
    assert [tick.close_session for tick in engine.ticks] == [False, True]
    assert engine.rpc == [("reserve_ar_diffusion_session", engine.ticks[0].session_id)]


@pytest.mark.parametrize("options", [{"enabled": False}, {"step_execution": True}])
def test_resume_protocol_requires_supported_opt_in_deployment(options):
    client, engine = build_client(**options)
    with client, connect(client) as socket:
        assert start(socket)["code"] == "pause_unsupported"
    assert not engine.ticks and not engine.rpc


@pytest.mark.parametrize("fields", [{"session_id": "some-id"}, {"extra_params": {"session_id": "some-id"}}])
def test_resume_rejects_client_session_identity(fields):
    client, engine = build_client()
    with client, connect(client) as socket:
        assert start(socket, **fields)["code"] == "invalid_start"
    assert not engine.ticks and not engine.rpc


@pytest.mark.parametrize("frames, expected", [(89, "video.start"), (93, "error"), (401, "error")])
def test_resume_admits_at_most_one_tick(frames, expected):
    client, engine = build_client()
    with client, connect(client) as socket:
        response = start(socket, num_frames=frames)
        assert response["type"] == expected
        if expected == "error":
            assert response["code"] == "invalid_start"
    assert not engine.ticks
    if expected == "error":
        assert not engine.rpc


def test_resume_uses_fixed_codec_settings():
    client, engine = build_client()
    with client, connect(client) as socket:
        response = start(socket, extra_params={"video_codec_options": {"preset": "medium"}})
        assert response["code"] == "invalid_start"
    assert not engine.ticks and not engine.rpc


def test_resume_rejects_server_camera_paths_at_start_and_next():
    client, engine = build_client()
    with client:
        with connect(client) as socket:
            response = start(socket, extra_params={"camera_trajectory": "trajectory.json"})
            assert response["code"] == "invalid_start"
        assert not engine.rpc
        with connect(client) as socket:
            assert start(socket)["type"] == "video.start"
            socket.send_json({"type": "session.next", "camera_trajectory": "trajectory.json"})
            assert socket.receive_json()["code"] == "invalid_command"
            read_segment(socket, frame_start=0, camera_trajectory="pan_left")
    assert len(engine.ticks) == 1
