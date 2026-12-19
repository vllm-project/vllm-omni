# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for framed 4 MiB streaming of Base64 image JSON responses."""

import asyncio
import base64
import json

import pytest
from PIL import Image

from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64_bytes_with_compression,
    encode_image_base64_with_compression,
)
from vllm_omni.entrypoints.openai.protocol.images import ImageData, ImageGenerationResponse

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def _collect_asgi_response(response, *, method: str = "POST") -> tuple[int, dict[bytes, bytes], list[bytes]]:
    status = 0
    headers: dict[bytes, bytes] = {}
    chunks: list[bytes] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status, headers
        if message["type"] == "http.response.start":
            status = message["status"]
            headers = {k.lower(): v for k, v in message["headers"]}
        elif message["type"] == "http.response.body":
            chunks.append(bytes(message.get("body", b"")))

    await response({"type": "http", "method": method}, receive, send)
    return status, headers, chunks


def test_encode_image_base64_bytes_matches_str():
    img = Image.new("RGB", (32, 24), color=(12, 34, 56))
    raw = encode_image_base64_bytes_with_compression(img, format="png", output_compression=100)
    text = encode_image_base64_with_compression(img, format="png", output_compression=100)
    assert isinstance(raw, bytes)
    assert raw.decode("ascii") == text


def test_framed_image_json_response_streams_chunks_and_matches_orjson():
    orjson = pytest.importorskip("orjson")
    b64_a = base64.b64encode(b"A" * 6000)
    b64_b = base64.b64encode(b"B" * 5000)
    m_a, m_b = "__vllm_omni_b64_0_test__", "__vllm_omni_b64_1_test__"

    framed_model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=m_a, revised_prompt=None), ImageData(b64_json=m_b, revised_prompt="demo")],
        output_format="png",
        size="64x64",
        metrics={"stage_durations": {"dit": 1.25}, "peak_memory_mb": 1024.0},
    )
    plain_model = ImageGenerationResponse(
        created=1700000000,
        data=[
            ImageData(b64_json=b64_a.decode("ascii"), revised_prompt=None),
            ImageData(b64_json=b64_b.decode("ascii"), revised_prompt="demo"),
        ],
        output_format="png",
        size="64x64",
        metrics={"stage_durations": {"dit": 1.25}, "peak_memory_mb": 1024.0},
    )
    expected = orjson.dumps(plain_model.model_dump(mode="json"))

    resp = api_server._image_json_response(
        framed_model,
        b64_payloads={m_a: b64_a, m_b: b64_b},
        chunk_bytes=1024,
    )
    status, headers, chunks = asyncio.run(_collect_asgi_response(resp))
    body = b"".join(chunks)

    assert status == 200
    assert headers[b"content-type"] == b"application/json"
    assert int(headers[b"content-length"]) == len(expected)
    assert body == expected
    assert len(chunks) > 10
    assert max(len(chunk) for chunk in chunks) <= 1024
    parsed = json.loads(body)
    assert base64.b64decode(parsed["data"][0]["b64_json"]) == b"A" * 6000
    assert base64.b64decode(parsed["data"][1]["b64_json"]) == b"B" * 5000


def test_framed_image_json_response_falls_back_on_duplicate_marker():
    orjson = pytest.importorskip("orjson")
    b64 = base64.b64encode(b"payload")
    marker = "__dup_marker__"
    model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=f"contains {marker}")],
        output_format="png",
        size="16x16",
    )
    resp = api_server._image_json_response(model, b64_payloads={marker: b64}, chunk_bytes=16)
    status, _, chunks = asyncio.run(_collect_asgi_response(resp))
    assert status == 200
    parsed = orjson.loads(b"".join(chunks))
    assert parsed["data"][0]["b64_json"] == b64.decode("ascii")
    assert parsed["data"][0]["revised_prompt"] == f"contains {marker}"


def test_framed_image_json_response_head_request_sends_empty_body():
    pytest.importorskip("orjson")
    b64 = base64.b64encode(b"Z" * 4096)
    marker = "__vllm_omni_b64_head__"
    model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=None)],
        output_format="png",
        size="16x16",
    )
    resp = api_server._image_json_response(model, b64_payloads={marker: b64}, chunk_bytes=512)
    status, headers, chunks = asyncio.run(_collect_asgi_response(resp, method="HEAD"))
    assert status == 200
    assert int(headers[b"content-length"]) > len(b64)
    assert b"".join(chunks) == b""
