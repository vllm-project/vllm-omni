# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import io
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import av
import numpy as np
import pytest
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.testclient import TestClient

from vllm_omni.diffusion.models.invoker_render.codec import DecodeState
from vllm_omni.diffusion.models.invoker_render.interaction import ProxyQueue
from vllm_omni.diffusion.models.invoker_render.pipeline import InvokerRenderPipeline, _Session
from vllm_omni.diffusion.models.invoker_render.proxy import (
    BOOTSTRAP_KEY,
    PAIRED_PACKETS_KEY,
    PROXY_MODALITY,
    invoker_render_proxy_spec,
)
from vllm_omni.diffusion.models.invoker_render.schedule import Window, WindowPlanner
from vllm_omni.diffusion.worker.utils import StepRequestState, StepWait
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.entrypoints.openai.video.proxy_ingress import ProxyIngress
from vllm_omni.entrypoints.websocket import WebSocketTransport
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def header(seq: int, *, eos: bool = False) -> dict:
    start = seq * 17
    count = 5 if eos else 17
    return {
        "type": "session.proxy.append",
        "input_seq": seq,
        "frame_start": start,
        "num_frames": count,
        "eos": eos,
        "capture_ms": [index * 1000 / 24 + (index % 3) * 4 for index in range(start, start + count)],
    }


@pytest.mark.asyncio
async def test_binary_disconnect_stops_proxy_writes():
    socket = AsyncMock(spec=WebSocket)
    socket.receive_bytes.side_effect = WebSocketDisconnect(code=1001)
    transport = WebSocketTransport(socket)
    with pytest.raises(WebSocketDisconnect) as exc:
        await transport.receive_bytes()
    assert exc.value.code == 1001
    with pytest.raises(WebSocketDisconnect):
        await transport.send_json({})
    with pytest.raises(WebSocketDisconnect):
        await transport.send_bytes(b"chunk")
    socket.send_json.assert_not_awaited()
    socket.send_bytes.assert_not_awaited()


def test_credit_wait_and_unknown_length():
    proxy = ProxyIngress(invoker_render_proxy_spec((32, 32)))
    rgb = bytes(17 * 32 * 32 * 3)
    assert proxy.receive(header(0), rgb) is None
    assert not proxy.bootstrap_ready.is_set()
    with pytest.raises(ValueError, match="out of sequence"):
        proxy.receive(header(2), rgb)
    assert proxy.receive(header(1), rgb) is None
    assert proxy.bootstrap_ready.is_set()
    assert proxy.receive(header(2), rgb).input_seq == 2
    with pytest.raises(ValueError, match="queue is full"):
        proxy.receive(header(3), rgb)
    assert proxy.sequence.consume(34)
    assert proxy.receive(header(3, eos=True), bytes(5 * 32 * 32 * 3)).eos
    with pytest.raises(ValueError, match="follows EOS"):
        proxy.receive(header(4), rgb)
    state = StepRequestState(request_id="live", sampling=OmniDiffusionSamplingParams(), total_chunks=None)
    state.chunk_num_steps, state.chunk_index = 4, 500
    assert not state.request_denoise_completed
    state.total_chunks = state.chunk_index
    assert state.request_denoise_completed


@dataclass
class _FakeEngine:
    abort: Callable[..., object]
    submit_interaction_async: Callable[..., object] | None = field(default=None)


def test_short_proxy_packets_reuse_the_source_credit():
    proxy = ProxyIngress(invoker_render_proxy_spec((32, 32), paired_packets=True))
    rgb = bytes(17 * 32 * 32 * 3)
    proxy.receive(header(0), rgb)
    proxy.receive(header(1), rgb)
    assert proxy.bootstrap_ready.is_set()
    with pytest.raises(ValueError, match="requires 5 frames"):
        proxy.receive(header(2), rgb)

    def short(seq, start, count, eos=False):
        return proxy.receive(
            {
                **header(seq),
                "frame_start": start,
                "num_frames": count,
                "capture_ms": list(range(10000 + start, 10000 + start + count)),
                "eos": eos,
            },
            bytes(count * 32 * 32 * 3),
        )

    assert short(2, 34, 5).frame_count == 5
    assert short(3, 39, 8).frame_count == 8
    assert short(4, 47, 5).frame_count == 5
    with pytest.raises(ValueError, match="queue is full"):
        short(5, 52, 8)
    proxy.sequence.consume(34)
    assert short(5, 52, 8).frame_count == 8
    assert short(6, 60, 8, eos=True).eos
    assert proxy.sequence.accepted == 68


@pytest.mark.parametrize(("value", "error"), [(True, "unavailable"), ("true", "must be a boolean")])
def test_short_proxy_packets_require_bundle_support(value, error):
    spec = replace(invoker_render_proxy_spec((32, 32)), continuation_option=PAIRED_PACKETS_KEY)
    with pytest.raises(ValueError, match=error):
        spec.for_session({PAIRED_PACKETS_KEY: value})


def test_resume_starts_each_window_at_first_timestep(monkeypatch):
    pipeline = object.__new__(InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    cache = object()
    window = Window(9, 14, False)
    latents = torch.ones(1, 5, 2, 2)

    def prepare(active_cache, active_window):
        assert torch.is_inference_mode_enabled()
        assert active_cache is cache and active_window is window
        return latents

    monkeypatch.setattr(pipeline, "_cache", lambda: cache)
    monkeypatch.setattr(pipeline, "apply_interaction_at_chunk_boundary", lambda state: None)
    state = StepRequestState(
        request_id="live",
        sampling=OmniDiffusionSamplingParams(),
        timesteps=torch.arange(4),
        step_index=4,
        step_in_chunk=4,
        chunk_num_steps=4,
    )
    state.extra[PROXY_MODALITY] = ProxyQueue((32, 32))
    state.extra["invoker_session"] = _Session(
        SimpleNamespace(prepare=prepare), DecodeState([], []), windows=deque([window])
    )

    pipeline.ar_diffusion_resume_step(state, "interaction")

    assert state.current_timestep.item() == 0
    assert state.step_index == state.step_in_chunk == 0
    assert state.latents is latents


@pytest.mark.parametrize("input_ready", [False, True])
def test_paired_history_commit_precedes_delivery_and_next_window(mocker, input_ready):
    pipeline = object.__new__(InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    cache = object()
    window = Window(10, 12, False)
    next_window = Window(12, 14, False)
    latents = torch.ones((1, 2, 2, 2))
    video = torch.zeros((5, 1, 1, 3), dtype=torch.uint8)
    causal = mocker.Mock()
    causal.prepare.return_value = latents
    pipeline._cache = mocker.Mock(return_value=cache)
    pipeline.decoder = mocker.Mock()
    pipeline.decoder.decode.return_value = video
    pipeline.apply_interaction_at_chunk_boundary = mocker.Mock()
    session = _Session(causal, DecodeState([], []), delivered=34, active=window)
    state = StepRequestState(
        request_id="live",
        sampling=OmniDiffusionSamplingParams(),
        latents=latents,
        chunk_index=2,
        step_index=4,
        step_in_chunk=4,
        chunk_num_steps=4,
        total_chunks=None,
        extra={"invoker_session": session, PROXY_MODALITY: ProxyQueue((32, 32), paired_packets=True)},
    )

    result = pipeline.post_decode(state)
    assert result.output["payload"]["video"] is video and session.delivered == 39
    assert result.total_chunks is None and not state.request_denoise_completed
    causal.commit.assert_called_once_with(cache, window, latents)
    if input_ready:
        session.windows.append(next_window)
    pipeline.prepare_next_chunk(state)
    if input_ready:
        assert pipeline.ar_diffusion_step_wait(state) is None
    else:
        assert session.active is None and pipeline.ar_diffusion_step_wait(state) == StepWait()
        causal.prepare.assert_not_called()
        session.windows.append(next_window)
        pipeline.ar_diffusion_resume_step(state, "interaction")

    assert session.active is next_window and state.step_index == state.step_in_chunk == 0
    assert causal.method_calls == [mocker.call.commit(cache, window, latents), mocker.call.prepare(cache, next_window)]


def test_live_eos_sets_the_final_chunk_count(mocker):
    pipeline = object.__new__(InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._cache = mocker.Mock()
    pipeline.decoder = mocker.Mock()
    pipeline.decoder.decode.return_value = torch.zeros((13, 1, 1, 3), dtype=torch.uint8)
    queue = ProxyQueue((32, 32))
    for seq, count in enumerate((17, 17, 5)):
        queue.append(queue.packet({**header(seq, eos=seq == 2), "rgb": bytes(count * 32 * 32 * 3)}))
        queue.take()
    session = _Session(mocker.Mock(), DecodeState([], []), delivered=26, active=Window(9, 12, True))
    state = StepRequestState(
        request_id="live",
        sampling=OmniDiffusionSamplingParams(),
        latents=torch.ones(1, 3, 1, 1),
        chunk_index=1,
        chunk_num_steps=4,
        total_chunks=None,
        extra={"invoker_session": session, PROXY_MODALITY: queue},
    )
    assert not state.request_denoise_completed
    result = pipeline.post_decode(state)
    assert result.finished and state.request_denoise_completed
    assert result.total_chunks == state.total_chunks == 2
    assert result.output["metadata"]["stream"]["source_frames_consumed"] == 39


def test_paired_windows_preserve_bootstrap_and_flush_every_latent():
    planner = WindowPlanner(paired_windows=True)
    assert not planner.append()
    assert planner.append() == (Window(0, 9, False), Window(9, 10, False))
    assert planner.append() == (Window(10, 12, False), Window(12, 14, False))
    assert planner.append(eos=True) == (Window(14, 16, False), Window(16, 17, True))


def test_paired_continuation_preserves_the_four_step_schedule(mocker):
    pipeline = object.__new__(InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._cache = mocker.Mock()
    sigmas = torch.tensor([1, 36 / 37, 12 / 13, 0.8, 0], dtype=torch.float64)
    causal = SimpleNamespace(sigmas=sigmas, prepare=mocker.Mock(return_value=torch.ones(1, 2, 2, 2)))
    windows = deque([Window(0, 9, False), Window(9, 10, False), Window(10, 12, False), Window(12, 14, False)])
    state = StepRequestState(
        request_id="live",
        sampling=OmniDiffusionSamplingParams(),
        chunk_num_steps=4,
        timesteps=(1 - sigmas[:-1]).float(),
        extra={
            "invoker_session": _Session(causal, DecodeState([], []), windows=windows),
            PROXY_MODALITY: ProxyQueue((32, 32), paired_packets=True),
        },
    )
    for window in tuple(windows):
        pipeline.prepare_next_chunk(state)
        assert state.extra["invoker_session"].active == window
        assert state.chunk_num_steps == 4
        torch.testing.assert_close(causal.sigmas, sigmas, rtol=0, atol=0)
        torch.testing.assert_close(state.timesteps, (1 - sigmas[:-1]).float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("window", "pending", "frames"), [(Window(0, 9, False), None, 26), (Window(9, 10, False), object(), 8)]
)
def test_paired_window_media_counts_decoder_carry(window, pending, frames):
    pipeline = object.__new__(InvokerRenderPipeline)
    torch.nn.Module.__init__(pipeline)
    state = StepRequestState(request_id="live", sampling=OmniDiffusionSamplingParams())
    state.extra["invoker_session"] = SimpleNamespace(
        active=window,
        decoder=SimpleNamespace(pending=pending),
        causal=SimpleNamespace(planner=WindowPlanner(paired_windows=True)),
    )
    assert pipeline.peek_chunk_media(state).num_media_frames == frames


@pytest.mark.parametrize("paired_packets", [False, True])
def test_websocket_uses_bootstrap_and_muxes_eos(monkeypatch, paired_packets):
    tail_received = asyncio.Event()

    async def submit(request_id, *, interaction, on_error):
        assert interaction["event_id"] == "proxy-2"
        assert interaction["event"]["multi_modal_data"][PROXY_MODALITY]["eos"]
        tail_received.set()

    async def abort(request_id, *, timeout):
        return None

    handler = OmniStreamingVideoOutputHandler(
        _FakeEngine(submit_interaction_async=submit, abort=abort),
        proxy_spec=replace(
            invoker_render_proxy_spec((32, 32), paired_packets=True), continuation_option=PAIRED_PACKETS_KEY
        ),
        stall_timeout=4,
    )

    async def generate(prompt, gen_params, request_id, progress):
        assert [item["input_seq"] for item in prompt["multi_modal_data"][BOOTSTRAP_KEY]] == [0, 1]
        assert gen_params.fps == 24
        for chunk, (start, count, consumed) in enumerate(((0, 26, 34), (26, 0, 39), (26, 13, 39))):
            if chunk == 1:
                await asyncio.wait_for(tail_received.wait(), 2)
            yield OmniRequestOutput.from_diffusion(
                request_id=request_id,
                images=[np.full((count, 32, 32, 3), 30 + chunk * 80, dtype=np.uint8)],
                multimodal_output={
                    "metadata": {
                        "stream": {
                            "generation_chunk_index": chunk,
                            "source_frame_start": start,
                            "source_frame_count": count,
                            "source_frames_consumed": consumed,
                        }
                    }
                },
                finished=chunk == 2,
            )

    monkeypatch.setattr(handler, "_iter_generation_outputs", generate)
    app = FastAPI()
    app.add_api_websocket_route("/v1/realtime/video", handler.handle_session)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "prompt": "road",
                "seed": 42,
                "extra_params": {PAIRED_PACKETS_KEY: paired_packets},
            }
        )
        profile = ws.receive_json()["proxy"]
        assert profile["credit_frames"] == 56
        assert profile.get("continuation_packet_frames") == ([5, 8, 5, 8, 8] if paired_packets else None)
        for seq in range(3):
            packet = header(seq, eos=seq == 2)
            ws.send_json(packet)
            ws.send_bytes(bytes(packet["num_frames"] * 32 * 32 * 3))
        output = bytearray()
        source = []
        last_credit = None
        while True:
            message = ws.receive_json()
            assert message["type"] != "error", message
            if message["type"] == "session.done":
                assert not message["stopped"]
                break
            if message["type"] == "session.proxy.credit":
                last_credit = message
            if message["type"] == "video.chunk_metadata":
                output.extend(ws.receive_bytes())
                if message["kind"] == "media":
                    source.append((message["source_frame_start"], message["source_frame_count"]))
        assert source == [(0, 26), (26, 0), (26, 13)]
        assert last_credit is not None
        assert last_credit["consumed_frames"] == 39
    with av.open(io.BytesIO(output)) as clip:
        assert len(list(clip.decode(video=0))) == 39


def test_headerless_binary_aborts_active_proxy_session(monkeypatch):
    aborted = asyncio.Event()
    aborted_ids = []

    async def abort(request_id, *, timeout):
        aborted_ids.append(request_id)
        aborted.set()

    async def generate(prompt, gen_params, request_id, progress):
        assert len(prompt["multi_modal_data"][BOOTSTRAP_KEY]) == 2
        yield OmniRequestOutput.from_diffusion(
            request_id=request_id, images=[np.zeros((26, 32, 32, 3), dtype=np.uint8)], finished=False
        )
        await asyncio.wait_for(aborted.wait(), timeout=5)

    handler = OmniStreamingVideoOutputHandler(_FakeEngine(abort=abort), proxy_spec=invoker_render_proxy_spec((32, 32)))
    monkeypatch.setattr(handler, "_iter_generation_outputs", generate)
    app = FastAPI()
    app.add_api_websocket_route("/v1/realtime/video", handler.handle_session)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "road"})
        started = ws.receive_json()
        rgb = bytes(17 * 32 * 32 * 3)
        for seq in range(2):
            ws.send_json(header(seq))
            ws.send_bytes(rgb)

        def receive_control():
            while (message := ws.receive_json())["type"] == "session.proxy.credit":
                continue
            return message

        assert receive_control()["type"] == "video.chunk_metadata"
        ws.receive_bytes()
        ws.send_bytes(rgb)
        error = receive_control()
        assert error["type"] == "error" and "JSON" in error["message"]
        done = receive_control()
        assert done["type"] == "session.done" and done["stopped"]
        assert aborted_ids == [started["request_id"]]


def test_websocket_can_stop_during_bootstrap():
    aborted = []

    async def abort(request_id, *, timeout):
        aborted.append(request_id)

    handler = OmniStreamingVideoOutputHandler(
        _FakeEngine(abort=abort),
        proxy_spec=invoker_render_proxy_spec((32, 32)),
        stall_timeout=4,
    )
    app = FastAPI()
    app.add_api_websocket_route("/v1/realtime/video", handler.handle_session)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "prompt": "road"})
        started = ws.receive_json()
        ws.send_json({"type": "session.stop"})
        stopped = ws.receive_json()
        assert stopped["type"] == "session.done" and stopped["stopped"]
        assert stopped["request_id"] == started["request_id"]
    assert aborted and set(aborted) == {started["request_id"]}
