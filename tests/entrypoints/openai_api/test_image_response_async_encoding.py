# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests verifying OpenAI image response encoding runs off the asyncio event loop."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from PIL import Image
from starlette.requests import Request

from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.protocol.images import ImageGenerationRequest, ResponseFormat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_encode_image_generation_json_response_payload():
    img = Image.new("RGB", (16, 16), color=(12, 34, 56))
    req = ImageGenerationRequest(prompt="test", output_format="png", output_compression=100)

    resp = api_server._encode_image_generation_json_response(
        images=[img],
        request=req,
        stage_durations={"vae": 0.1},
        peak_memory_mb=128.0,
    )
    if hasattr(resp, "body"):
        payload = json.loads(resp.body)
    else:
        payload = resp.model_dump(mode="json")
    assert payload["output_format"] == "png"
    assert payload["size"] == "16x16"
    assert len(payload["data"]) == 1
    assert payload["data"][0]["b64_json"]


def test_encode_image_generation_file_response_passthrough():
    img = Image.new("RGB", (8, 8), color=(90, 80, 70))
    req = ImageGenerationRequest(
        prompt="test",
        output_format="png",
        output_compression=100,
        response_format=ResponseFormat.FILE,
    )
    resp = api_server._encode_image_generation_json_response(
        images=[img],
        request=req,
        stage_durations=None,
        peak_memory_mb=None,
    )
    assert getattr(resp, "media_type", None) == "image/png"


def test_encode_image_edit_json_response_payload():
    img = Image.new("RGB", (16, 16), color=(100, 110, 120))
    resp = api_server._encode_image_edit_json_response(
        images=[img],
        output_format="png",
        output_compression=100,
        size_str="16x16",
        cot_output=None,
        stage_durations=None,
        peak_memory_mb=None,
    )
    if hasattr(resp, "body"):
        payload = json.loads(resp.body)
    else:
        payload = resp.model_dump(mode="json")
    assert payload["output_format"] == "png"
    assert payload["size"] == "16x16"
    assert len(payload["data"]) == 1
    assert payload["data"][0]["b64_json"]


class _FakeSingleStageEngine:
    def __init__(self, images: list[Image.Image]):
        self._images = images
        self.stage_configs = [{"stage_type": "diffusion"}]
        self.default_sampling_params_list: list = []

    async def generate(self, **kwargs):
        yield SimpleNamespace(
            images=self._images,
            stage_durations={"dit": 0.1},
            peak_memory_mb=128.0,
            metrics=None,
        )


class _FakeMultiStageChatHandler:
    def __init__(self, images: list[Image.Image]):
        self._images = images

    async def generate_diffusion_images(self, **kwargs):
        return self._images, {"dit": 0.2}, 256.0, None, {"stage_count": 2}


def _make_raw_request(
    *,
    engine_client: object,
    chat_handler: _FakeMultiStageChatHandler | None = None,
) -> Request:
    app = FastAPI()
    app.state.engine_client = engine_client
    app.state.stage_configs = engine_client.stage_configs
    app.state.openai_serving_models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="demo-model")])
    if chat_handler is not None:
        app.state.openai_serving_chat = chat_handler
    app.state.args = SimpleNamespace(max_generated_image_size=None)
    app.state.supported_tasks = ("x2i",)

    async def _receive() -> dict[str, str]:
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/images/generations",
            "headers": [],
            "app": app,
            "state": {},
        },
        receive=_receive,
    )


def _install_encode_thread_tracker(
    monkeypatch,
    *,
    started: threading.Event | None = None,
    release: threading.Event | None = None,
) -> list[int]:
    encode_threads: list[int] = []
    orig_encode = api_server.encode_image_base64_with_compression

    def _track_encode(*args, **kwargs):
        encode_threads.append(threading.get_ident())
        if started is not None:
            started.set()
        if release is not None:
            assert release.wait(timeout=5.0)
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(api_server, "encode_image_base64_with_compression", _track_encode)
    return encode_threads


def _decode_first_b64_image(payload: dict) -> Image.Image:
    raw_bytes = base64.b64decode(payload["data"][0]["b64_json"])
    with Image.open(io.BytesIO(raw_bytes)) as decoded:
        return decoded.convert("RGB")


@pytest.mark.asyncio
async def test_image_encoding_offload_does_not_block_event_loop(monkeypatch):
    """Single-stage /v1/images/generations must offload encoding without blocking the event loop."""
    started = threading.Event()
    release = threading.Event()
    main_thread_id = threading.get_ident()
    encode_threads = _install_encode_thread_tracker(monkeypatch, started=started, release=release)

    img = Image.new("RGB", (16, 16), color=(11, 22, 33))
    raw_request = _make_raw_request(engine_client=_FakeSingleStageEngine([img]))
    req = ImageGenerationRequest(prompt="test", model="demo-model", output_format="png", output_compression=100)

    encode_task = asyncio.create_task(api_server.generate_images(req, raw_request))

    try:
        # Wait until the worker thread enters encoding, then verify the event loop
        # stays responsive before releasing the encoder.
        deadline = time.monotonic() + 5.0
        while not started.is_set():
            if encode_task.done():
                await encode_task
            assert time.monotonic() < deadline
            await asyncio.sleep(0.005)

        loop_ticks = 0
        for _ in range(5):
            await asyncio.sleep(0)
            loop_ticks += 1
        assert loop_ticks == 5
        assert not encode_task.done()
    finally:
        release.set()

    resp = await encode_task
    assert len(encode_threads) >= 1
    assert all(tid != main_thread_id for tid in encode_threads)
    payload = json.loads(resp.body) if hasattr(resp, "body") else resp.model_dump(mode="json")
    assert payload["output_format"] == "png"
    assert payload["size"] == "16x16"
    assert len(payload["data"]) == 1
    decoded = _decode_first_b64_image(payload)
    assert decoded.size == (16, 16)
    assert decoded.getpixel((0, 0)) == (11, 22, 33)


@pytest.mark.asyncio
async def test_multistage_generate_images_returns_prebuilt_json_response_off_event_loop(monkeypatch):
    """Multi-stage /v1/images/generations must serialize Base64 JSON off the event loop."""
    pytest.importorskip("orjson")
    img = Image.new("RGB", (16, 16), color=(11, 22, 33))
    engine = SimpleNamespace(stage_configs=[{"stage_type": "llm"}, {"stage_type": "diffusion"}])
    raw_request = _make_raw_request(engine_client=engine, chat_handler=_FakeMultiStageChatHandler([img]))

    main_thread_id = threading.get_ident()
    encode_threads = _install_encode_thread_tracker(monkeypatch)

    req = ImageGenerationRequest(prompt="test", model="demo-model", output_format="png", output_compression=100)
    resp = await api_server.generate_images(req, raw_request)

    assert type(resp) is Response
    assert resp.media_type == "application/json"
    assert len(encode_threads) >= 1
    assert all(tid != main_thread_id for tid in encode_threads)
    payload = json.loads(resp.body)
    assert payload["output_format"] == "png"
    assert payload["size"] == "16x16"
    assert len(payload["data"]) == 1
    decoded = _decode_first_b64_image(payload)
    assert decoded.size == (16, 16)
    assert decoded.getpixel((0, 0)) == (11, 22, 33)
    assert payload["metrics"]["stage_durations"] == {"dit": 0.2}


@pytest.mark.asyncio
async def test_multistage_generate_images_file_response_passthrough():
    """Multi-stage /v1/images/generations must still pass through StreamingResponse for file output."""
    img = Image.new("RGB", (8, 8), color=(44, 55, 66))
    engine = SimpleNamespace(stage_configs=[{"stage_type": "llm"}, {"stage_type": "diffusion"}])
    raw_request = _make_raw_request(engine_client=engine, chat_handler=_FakeMultiStageChatHandler([img]))

    req = ImageGenerationRequest(
        prompt="test",
        model="demo-model",
        output_format="png",
        output_compression=100,
        response_format=ResponseFormat.FILE,
    )
    resp = await api_server.generate_images(req, raw_request)

    assert isinstance(resp, StreamingResponse)
    assert resp.media_type == "image/png"
