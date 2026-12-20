# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests verifying OpenAI image response encoding runs off the asyncio event loop."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from PIL import Image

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
