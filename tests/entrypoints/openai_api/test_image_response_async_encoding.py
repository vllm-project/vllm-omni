# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests verifying OpenAI image response encoding runs off the asyncio event loop."""

from __future__ import annotations

import asyncio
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


@pytest.mark.asyncio
async def test_image_encoding_offload_does_not_block_event_loop(monkeypatch):
    """Concurrent coroutines must make progress while PNG/Base64 encoding runs."""
    started = threading.Event()
    release = threading.Event()
    worker_thread_ids: list[int] = []
    main_thread_id = threading.get_ident()

    def slow_encode(image, *, format="png", output_compression=None):
        worker_thread_ids.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=5.0)
        return "ZmFrZQ=="

    monkeypatch.setattr(api_server, "encode_image_base64_with_compression", slow_encode)

    img = Image.new("RGB", (16, 16), color=(1, 2, 3))
    req = ImageGenerationRequest(prompt="test", output_format="png", output_compression=100)

    encode_task = asyncio.create_task(
        asyncio.to_thread(
            api_server._encode_image_generation_json_response,
            images=[img],
            request=req,
            stage_durations=None,
            peak_memory_mb=None,
        )
    )

    # Wait until the worker thread enters encoding, then verify the event loop
    # stays responsive before releasing the encoder.
    deadline = time.monotonic() + 5.0
    while not started.is_set():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.005)

    loop_ticks = 0
    for _ in range(5):
        await asyncio.sleep(0)
        loop_ticks += 1
    assert loop_ticks == 5
    assert not encode_task.done()

    release.set()
    resp = await encode_task
    assert worker_thread_ids == [worker_thread_ids[0]]
    assert worker_thread_ids[0] != main_thread_id
    payload = json.loads(resp.body) if hasattr(resp, "body") else resp.model_dump(mode="json")
    assert payload["data"][0]["b64_json"] == "ZmFrZQ=="


class _FakeMultiStageChatHandler:
    def __init__(self, images: list[Image.Image]):
        self._images = images

    async def generate_diffusion_images(self, **kwargs):
        return self._images, {"dit": 0.2}, 256.0, None, {"stage_count": 2}


def _make_multistage_raw_request(chat_handler: _FakeMultiStageChatHandler) -> Request:
    app = FastAPI()
    app.state.engine_client = SimpleNamespace(stage_configs=[{"stage_type": "llm"}, {"stage_type": "diffusion"}])
    app.state.stage_configs = app.state.engine_client.stage_configs
    app.state.openai_serving_models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="demo-model")])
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


@pytest.mark.asyncio
async def test_multistage_generate_images_returns_prebuilt_json_response_off_event_loop(monkeypatch):
    """Multi-stage /v1/images/generations must serialize Base64 JSON off the event loop."""
    pytest.importorskip("orjson")
    img = Image.new("RGB", (16, 16), color=(11, 22, 33))
    raw_request = _make_multistage_raw_request(_FakeMultiStageChatHandler([img]))

    main_thread_id = threading.get_ident()
    encode_threads: list[int] = []
    orig_encode = api_server.encode_image_base64_with_compression

    def _track_encode(*args, **kwargs):
        encode_threads.append(threading.get_ident())
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(api_server, "encode_image_base64_with_compression", _track_encode)

    req = ImageGenerationRequest(prompt="test", model="demo-model", output_format="png", output_compression=100)
    resp = await api_server.generate_images(req, raw_request)

    assert type(resp) is Response
    assert resp.media_type == "application/json"
    assert encode_threads and encode_threads[0] != main_thread_id
    payload = json.loads(resp.body)
    assert payload["output_format"] == "png"
    assert payload["size"] == "16x16"
    assert len(payload["data"]) == 1
    assert payload["data"][0]["b64_json"]
    assert payload["metrics"]["stage_durations"] == {"dit": 0.2}


@pytest.mark.asyncio
async def test_multistage_generate_images_file_response_passthrough():
    """Multi-stage /v1/images/generations must still pass through StreamingResponse for file output."""
    img = Image.new("RGB", (8, 8), color=(44, 55, 66))
    raw_request = _make_multistage_raw_request(_FakeMultiStageChatHandler([img]))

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
