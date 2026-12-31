# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for framed 4 MiB streaming of Base64 image JSON responses."""

import asyncio
import base64
import json
import sys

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
    from starlette.responses import Response

    b64 = base64.b64encode(b"payload")
    marker = "__dup_marker__"
    model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=marker)],
        output_format="png",
        size="16x16",
    )
    plain_model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=b64.decode("ascii"), revised_prompt=marker)],
        output_format="png",
        size="16x16",
    )
    expected = orjson.dumps(plain_model.model_dump(mode="json"))

    assert orjson.dumps(model.model_dump(mode="json")).count(b'"' + marker.encode("ascii") + b'"') == 2
    resp = api_server._image_json_response(model, b64_payloads={marker: b64}, chunk_bytes=16)
    assert isinstance(resp, Response)
    assert not isinstance(resp, api_server._FramedImageJsonResponse)
    assert model.data[0].b64_json == b64.decode("ascii")

    status, _, chunks = asyncio.run(_collect_asgi_response(resp))
    body = b"".join(chunks)
    assert status == 200
    assert body == expected
    parsed = orjson.loads(body)
    assert parsed["data"][0]["b64_json"] == b64.decode("ascii")
    assert parsed["data"][0]["revised_prompt"] == marker


def test_framed_image_json_response_head_request_sends_empty_body():
    pytest.importorskip("orjson")
    from starlette.background import BackgroundTask

    b64 = base64.b64encode(b"Z" * 4096)
    marker = "__vllm_omni_b64_head__"
    model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=None)],
        output_format="png",
        size="16x16",
    )
    called: list[str] = []
    resp = api_server._image_json_response(model, b64_payloads={marker: b64}, chunk_bytes=512)
    resp.background = BackgroundTask(lambda: called.append("ran"))
    status, headers, chunks = asyncio.run(_collect_asgi_response(resp, method="HEAD"))
    assert status == 200
    assert int(headers[b"content-length"]) > len(b64)
    assert b"".join(chunks) == b""
    assert resp.parts == []
    assert called == ["ran"]


@pytest.mark.parametrize("exc_cls", [OSError, asyncio.CancelledError])
def test_framed_image_json_response_releases_buffers_on_send_abort(exc_cls):
    pytest.importorskip("orjson")
    import gc

    payload = bytearray(base64.b64encode(b"X" * 4096))
    resp = api_server._FramedImageJsonResponse(
        [b'{"data":[{"b64_json":"', memoryview(payload), b'"}]}'], chunk_bytes=256
    )
    views = [p for p in resp.parts if isinstance(p, memoryview)]
    body_calls = 0

    async def _run():
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            nonlocal body_calls
            if message["type"] == "http.response.body":
                body_calls += 1
                if body_calls == 2:
                    raise exc_cls("client disconnected")

        await resp({"type": "http", "method": "POST"}, receive, send)

    with pytest.raises(exc_cls):
        asyncio.run(_run())

    assert body_calls == 2
    assert resp.parts == []
    gc.collect()
    for view in views:
        with pytest.raises(ValueError):
            len(view)
    # Releasing every memoryview allows resizing the underlying bytearray without BufferError.
    payload.clear()


def test_framed_image_json_response_unicode_escaped_and_large_metadata_chunking():
    orjson = pytest.importorskip("orjson")
    b64 = base64.b64encode(b"U" * 2048)
    marker = "__vllm_omni_b64_unicode__"
    prompt = 'café "quoted" \\ line1\nline2 ' + ("a" * 800)
    framed = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=prompt)],
        output_format="png",
        size="32x32",
    )
    plain = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=b64.decode("ascii"), revised_prompt=prompt)],
        output_format="png",
        size="32x32",
    )
    expected = orjson.dumps(plain.model_dump(mode="json"))
    resp = api_server._image_json_response(framed, b64_payloads={marker: b64}, chunk_bytes=256)
    status, headers, chunks = asyncio.run(_collect_asgi_response(resp))
    assert status == 200
    assert b"".join(chunks) == expected
    assert int(headers[b"content-length"]) == len(expected)
    assert max(len(chunk) for chunk in chunks) <= 256


def test_framed_image_json_response_empty_data():
    orjson = pytest.importorskip("orjson")
    model = ImageGenerationResponse(created=1700000000, data=[], output_format="png", size="16x16")
    resp = api_server._image_json_response(model, b64_payloads={}, chunk_bytes=256)
    status, _, chunks = asyncio.run(_collect_asgi_response(resp))
    assert status == 200
    assert b"".join(chunks) == orjson.dumps(model.model_dump(mode="json"))


def test_framed_image_json_response_falls_back_when_orjson_missing(monkeypatch):
    b64 = base64.b64encode(b"fallback-payload")
    marker = "__vllm_omni_b64_no_orjson__"
    model = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=None)],
        output_format="png",
        size="16x16",
    )
    monkeypatch.setitem(sys.modules, "orjson", None)
    resp = api_server._image_json_response(model, b64_payloads={marker: b64}, chunk_bytes=16)
    assert resp is model
    assert model.data[0].b64_json == b64.decode("ascii")


def test_framed_image_json_response_supports_streaming_response_body_iterator():
    orjson = pytest.importorskip("orjson")
    import gc

    from starlette.responses import StreamingResponse

    b64 = base64.b64encode(b"S" * 4096)
    marker = "__vllm_omni_b64_stream_iter__"
    framed = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=marker, revised_prompt=None)],
        output_format="png",
        size="32x32",
    )
    plain = ImageGenerationResponse(
        created=1700000000,
        data=[ImageData(b64_json=b64.decode("ascii"), revised_prompt=None)],
        output_format="png",
        size="32x32",
    )
    expected = orjson.dumps(plain.model_dump(mode="json"))

    resp = api_server._image_json_response(framed, b64_payloads={marker: b64}, chunk_bytes=512)
    assert isinstance(resp, StreamingResponse)
    assert resp.media_type == "application/json"
    assert int(resp.headers["content-length"]) == len(expected)

    async def _consume(response: StreamingResponse) -> list[bytes]:
        return [chunk async for chunk in response.body_iterator]

    chunks = asyncio.run(_consume(resp))
    assert b"".join(chunks) == expected
    assert max(len(chunk) for chunk in chunks) <= 512
    assert resp.parts == []

    # Closing body_iterator early must also release every memoryview.
    payload = bytearray(base64.b64encode(b"T" * 4096))
    early = api_server._FramedImageJsonResponse(
        [b'{"data":[{"b64_json":"', memoryview(payload), b'"}]}'], chunk_bytes=256
    )
    views = [p for p in early.parts if isinstance(p, memoryview)]

    async def _consume_one_and_close() -> bytes:
        first = await anext(early.body_iterator)
        await early.body_iterator.aclose()
        return first

    first_chunk = asyncio.run(_consume_one_and_close())
    assert first_chunk == b'{"data":[{"b64_json":"'
    assert early.parts == []
    gc.collect()
    for view in views:
        with pytest.raises(ValueError):
            len(view)
    payload.clear()
