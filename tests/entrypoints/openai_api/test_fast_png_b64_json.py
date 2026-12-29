# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for parallel Stored PNG + Base64 JSON streaming."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import multiprocessing
import threading
import zlib
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from PIL import Image

from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.image_api_utils import _PNG_THREADS, _png_pool
from vllm_omni.entrypoints.openai.images import fast_png_b64_json as fast_png
from vllm_omni.entrypoints.openai.protocol.images import ImageData, ImageGenerationRequest, ImageGenerationResponse

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _decode_and_check(
    chunks: list[bytes],
    total_len: int,
    expected_imgs: list[tuple[np.ndarray, str]],
    expected_meta: dict[str, Any],
) -> dict[str, Any]:
    raw = b"".join(chunks)
    assert len(raw) == total_len
    obj = json.loads(raw)
    assert obj["created"] == expected_meta["created"]
    assert obj["output_format"] == "png"
    assert obj["size"] == expected_meta["size"]
    if "metrics" in expected_meta:
        assert obj["metrics"] == expected_meta["metrics"]
    assert len(obj["data"]) == len(expected_imgs)
    for i, (arr, mode) in enumerate(expected_imgs):
        item = obj["data"][i]
        assert "url" in item and item["url"] is None
        assert "revised_prompt" in item
        png_bytes = base64.b64decode(item["b64_json"], validate=True)
        with Image.open(io.BytesIO(png_bytes)) as verified:
            verified.verify()
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            assert im.mode == mode
            expected_h, expected_w = arr.shape[0], arr.shape[1]
            assert im.size == (expected_w, expected_h)
            assert hashlib.sha256(im.tobytes()).hexdigest() == hashlib.sha256(arr.tobytes()).hexdigest()
    return obj


@pytest.mark.parametrize(
    ("len1", "len2"),
    [
        (0, 0),
        (1, 0),
        (0, 17),
        (65521, 65521),
        (131073, 200003),
    ],
)
def test_adler32_combine_matches_zlib(len1: int, len2: int):
    rng = np.random.default_rng(len1 + len2 + 7)
    b1 = rng.integers(0, 256, size=len1, dtype=np.uint8).tobytes()
    b2 = rng.integers(0, 256, size=len2, dtype=np.uint8).tobytes()
    a1 = zlib.adler32(b1) & 0xFFFFFFFF
    a2 = zlib.adler32(b2) & 0xFFFFFFFF
    expected = zlib.adler32(b1 + b2) & 0xFFFFFFFF
    assert fast_png._adler32_combine(a1, a2, len(b2)) == expected


@pytest.mark.parametrize(
    ("h", "w", "ch", "mode"),
    [
        (17, 19, 3, "RGB"),
        (128, 128, 1, "L"),
        (128, 128, 4, "RGBA"),
        (513, 517, 3, "RGB"),
        (4096, 4096, 3, "RGB"),
    ],
)
def test_single_image_bit_exact_roundtrip(h: int, w: int, ch: int, mode: str):
    rng = np.random.default_rng(1234 + h + w + ch)
    arr = rng.integers(0, 256, size=(h, w) if ch == 1 else (h, w, ch), dtype=np.uint8)
    img = Image.fromarray(arr, mode=mode)
    metrics: dict[str, Any] = {"stage_durations": {"stage_0_gen_ms": 5123.4}, "peak_memory_mb": 48123.0}
    meta: dict[str, Any] = {
        "created": 1765123456,
        "size": f"{w}x{h}",
        "metrics": metrics,
    }
    chunks, total_len = fast_png.build_image_json_response_chunks(
        [img],
        created=1765123456,
        size=f"{w}x{h}",
        metrics=metrics,
        n_threads=4,
    )
    obj = _decode_and_check(chunks, total_len, [(arr, mode)], meta)

    ref = ImageGenerationResponse(
        created=1765123456,
        data=[ImageData(b64_json="placeholder", revised_prompt=None)],
        output_format="png",
        size=f"{w}x{h}",
        metrics=metrics,
    ).model_dump(mode="json")
    assert set(obj.keys()) == set(ref.keys())
    assert set(obj["data"][0].keys()) == set(ref["data"][0].keys())


def test_multi_image_and_nonce_sentinel_uniqueness():
    rng = np.random.default_rng(77)
    a1 = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    a2 = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    im1 = Image.fromarray(a1, mode="RGB")
    im2 = Image.fromarray(a2, mode="RGB")
    metrics: dict[str, Any] = {"tag": "__VLLM_OMNI_B64_00000000000000000000000000000000_0__"}
    chunks, total_len = fast_png.build_image_json_response_chunks(
        [im1, im2],
        created=1765000000,
        size="256x256",
        metrics=metrics,
        n_threads=4,
    )
    obj = _decode_and_check(
        chunks,
        total_len,
        [(a1, "RGB"), (a2, "RGB")],
        {"created": 1765000000, "size": "256x256", "metrics": metrics},
    )
    assert obj["metrics"] == metrics


def test_stdlib_json_fallback_without_orjson(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fast_png, "_orjson", None)
    rng = np.random.default_rng(19)
    arr = rng.integers(0, 256, size=(129, 131, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    chunks, total_len = fast_png.build_image_json_response_chunks([img], created=1765000001, n_threads=4)
    _decode_and_check(chunks, total_len, [(arr, "RGB")], {"created": 1765000001, "size": None})


def test_guards_and_min_raw_bytes_threshold():
    small = Image.new("RGB", (64, 64))
    assert fast_png.can_use_fast_png_b64([small]) is True
    assert fast_png.can_use_fast_png_b64([small], output_compression=None) is False
    assert fast_png.can_use_fast_png_b64([small], output_format="png", output_compression=100) is True
    assert fast_png.can_use_fast_png_b64([small], output_format="png", output_compression=99) is True
    assert fast_png.can_use_fast_png_b64([small], output_format="png", output_compression=80) is False
    assert fast_png.can_use_fast_png_b64([small], output_format="jpeg", output_compression=100) is False
    assert fast_png.can_use_fast_png_b64([], output_format="png", output_compression=100) is False

    with_info = Image.new("RGB", (64, 64))
    with_info.info["transparency"] = (0, 0, 0)
    assert fast_png.can_use_fast_png_b64([with_info], output_format="png", output_compression=100) is False

    too_wide = Image.new("RGB", (21845, 1))
    assert fast_png.can_use_fast_png_b64([too_wide], output_format="png", output_compression=100) is False

    large = Image.new("RGB", (2048, 2048))
    assert fast_png.can_use_fast_png_b64([small], min_raw_bytes=fast_png.DEFAULT_STREAM_MIN_RAW_BYTES) is False
    assert fast_png.can_use_fast_png_b64([large], min_raw_bytes=fast_png.DEFAULT_STREAM_MIN_RAW_BYTES) is True

    with pytest.raises(ValueError, match="non-empty"):
        fast_png.build_image_json_response_chunks([], created=1)


def test_concurrent_encode_with_varying_thread_counts():
    rng = np.random.default_rng(314)
    arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    expected_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    errors: list[Exception] = []

    def worker(threads: int) -> None:
        try:
            chunks, total_len = fast_png.build_image_json_response_chunks([img], created=1, n_threads=threads)
            raw = b"".join(chunks)
            assert len(raw) == total_len
            obj = json.loads(raw)
            decoded = Image.open(io.BytesIO(base64.b64decode(obj["data"][0]["b64_json"])))
            assert hashlib.sha256(decoded.tobytes()).hexdigest() == expected_sha
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(count,)) for count in (1, 2, 4, 8, 16, 4, 8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []


@pytest.mark.asyncio
async def test_build_image_generation_response_threshold_and_route(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(2026)
    small_img = Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8), mode="RGB")
    large_arr = rng.integers(0, 256, size=(2048, 2048, 3), dtype=np.uint8)
    large_img = Image.fromarray(large_arr, mode="RGB")
    req = ImageGenerationRequest(prompt="test")

    small_resp = await api_server._build_image_generation_response(
        images=[small_img], request=req, stage_durations={"s0": 1.0}, peak_memory_mb=100.0
    )
    assert isinstance(small_resp, ImageGenerationResponse)
    assert small_resp.size == "128x128"

    stream_resp = await api_server._build_image_generation_response(
        images=[large_img], request=req, stage_durations={"s0": 1.0}, peak_memory_mb=100.0
    )
    assert isinstance(stream_resp, StreamingResponse)
    assert api_server._image_json_response(stream_resp) is stream_resp

    class _FakeStageConfig:
        stage_type = "diffusion"

    class _FakeResult:
        def __init__(self, images: list[Image.Image]) -> None:
            self.images = images
            self.stage_durations = {"stage_0": 12.5}
            self.peak_memory_mb = 256.0
            self.metrics = None

    class _FakeEngine:
        stage_configs = [_FakeStageConfig()]

    class _FakeSamplingParams:
        num_outputs_per_prompt = 1
        extra_args: dict[str, Any] = {}
        width = None
        height = None
        num_inference_steps = None
        guidance_scale = None
        true_cfg_scale = None
        sigmas = None
        num_frames = None
        seed = 1
        generator_device = None
        layers = None
        lora_request = None
        lora_scale = None

    app = FastAPI()
    app.include_router(api_server.router)
    app.state.engine_client = _FakeEngine()
    app.state.supported_tasks = {"x2i"}
    app.state.openai_serving_chat = None

    async def _fake_generate(**kwargs: Any) -> _FakeResult:
        return _FakeResult([large_img])

    monkeypatch.setattr(
        api_server,
        "_get_engine_and_model",
        lambda request: (
            request.app.state.engine_client,
            "m",
            request.app.state.engine_client.stage_configs,
        ),
    )
    monkeypatch.setattr(api_server, "get_default_sampling_params_list", lambda engine: [])
    monkeypatch.setattr(api_server, "resolve_diffusion_sampling_params", lambda params: _FakeSamplingParams())
    monkeypatch.setattr(api_server, "absorb_attention_schedule_extra_args", lambda params, override=True: None)
    monkeypatch.setattr(api_server, "_generate_with_async_omni", _fake_generate)
    monkeypatch.setattr(api_server, "_extract_images_from_result", lambda res: res.images)

    client = TestClient(app)
    http_resp = client.post(
        "/v1/images/generations",
        json={"prompt": "a large canvas"},
    )
    assert http_resp.status_code == 200
    assert http_resp.headers["content-type"] == "application/json"
    assert int(http_resp.headers["content-length"]) == len(http_resp.content)
    obj = http_resp.json()
    assert obj["output_format"] == "png"
    assert obj["size"] == "2048x2048"
    png_bytes = base64.b64decode(obj["data"][0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(png_bytes)) as decoded:
        assert hashlib.sha256(decoded.tobytes()).hexdigest() == hashlib.sha256(large_arr.tobytes()).hexdigest()

    class _FakeChatHandler:
        async def generate_diffusion_images(self, **kwargs: Any):
            return ([large_img], {"stage_0": 12.5}, 256.0, None, None)

    app.state.engine_client.stage_configs = [_FakeStageConfig(), _FakeStageConfig()]
    app.state.openai_serving_chat = _FakeChatHandler()
    multi_resp = client.post(
        "/v1/images/generations",
        json={"prompt": "a large multi-stage canvas", "output_format": "png", "output_compression": 100},
    )
    assert multi_resp.status_code == 200
    assert multi_resp.headers["content-type"] == "application/json"
    assert int(multi_resp.headers["content-length"]) == len(multi_resp.content)
    multi_obj = multi_resp.json()
    assert multi_obj["size"] == "2048x2048"
    multi_png = base64.b64decode(multi_obj["data"][0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(multi_png)) as decoded:
        assert hashlib.sha256(decoded.tobytes()).hexdigest() == hashlib.sha256(large_arr.tobytes()).hexdigest()


def _encode_in_child() -> None:
    img = Image.new("RGB", (128, 128), color=(12, 34, 56))
    chunks, total_len = fast_png.build_image_json_response_chunks([img], created=1, n_threads=4)
    raw = b"".join(chunks)
    assert len(raw) == total_len
    obj = json.loads(raw)
    decoded = Image.open(io.BytesIO(base64.b64decode(obj["data"][0]["b64_json"])))
    assert decoded.tobytes() == img.tobytes()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_fast_png_pool_is_fork_safe():
    pool = _png_pool()
    barrier = threading.Barrier(_PNG_THREADS)
    list(pool.map(lambda _: barrier.wait(timeout=10), range(_PNG_THREADS)))

    child = multiprocessing.get_context("fork").Process(target=_encode_in_child)
    child.start()
    try:
        child.join(timeout=30)
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        exitcode = child.exitcode
        child.close()
    assert exitcode == 0
    _encode_in_child()
