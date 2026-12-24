# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for lock-free SHM uint8 image transport and streaming PNG+Base64 response."""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from fastapi.responses import StreamingResponse
from PIL import Image

from vllm_omni.diffusion import shm_ring
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.ipc import pack_diffusion_output_shm, unpack_diffusion_output_shm
from vllm_omni.diffusion.shm_ring import (
    SHM_RING_IMAGE_KEY,
    ShmImageRing,
    get_consumer_image_ring,
    release_shm_ring_array,
    unpack_uint8_array_from_ring,
)
from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64_with_compression,
    encode_png_uncompressed,
)
from vllm_omni.entrypoints.openai.images import streaming_png
from vllm_omni.entrypoints.openai.images.helpers import (
    _extract_images_from_result,
    _normalize_image,
    try_build_streaming_png_response,
)
from vllm_omni.entrypoints.openai.images.streaming_png import (
    async_iter_png_b64_chunks,
    encode_png_b64_fast,
    encode_png_uncompressed_fast,
    iter_png_b64_chunks,
    load_native_png_lib,
    png_b64_encoded_size,
)
from vllm_omni.entrypoints.openai.protocol.images import (
    ImageData,
    ImageGenerationResponse,
    ResponseFormat,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_pattern(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=shape, dtype=np.uint8)


def _decode_png_b64(b64_payload: bytes | str) -> np.ndarray:
    raw_png = base64.b64decode(b64_payload, validate=True)
    with Image.open(io.BytesIO(raw_png)) as png:
        png.verify()
    with Image.open(io.BytesIO(raw_png)) as decoded:
        decoded.load()
        return np.asarray(decoded)


async def _collect_streaming_response(response: StreamingResponse) -> bytes:
    chunks: list[bytes] = []
    async for chunk in response.body_iterator:
        chunks.append(bytes(chunk))
    return b"".join(chunks)


# -----------------------------------------------------------------------------
# 1. Bit-Exact PNG + Base64 Encoding & Streaming (Pure Python & Native C++17)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("shape", "mode"),
    [
        ((1, 1, 3), "RGB"),
        ((3, 5, 3), "RGB"),
        ((137, 251, 3), "RGB"),
        ((251, 137, 4), "RGBA"),
        ((129, 257), "L"),
        ((771, 28, 3), "RGB"),
        ((1, 21845, 3), "RGB"),
        ((1024, 1024, 3), "RGB"),
        ((1024, 1024, 4), "RGBA"),
    ],
)
@pytest.mark.parametrize("use_native", [False, True])
def test_streaming_png_b64_bit_exact_decode(shape: tuple[int, ...], mode: str, use_native: bool) -> None:
    if use_native and load_native_png_lib(allow_compile=True) is None:
        pytest.skip("Native C++17 PNG+Base64 compiler unavailable on this host")

    arr = _make_pattern(shape, seed=sum(shape))
    prefix = b'{"data":[{"b64_json":"'
    suffix = b'"}]}'

    chunks = list(
        iter_png_b64_chunks(
            arr,
            prefix=prefix,
            suffix=suffix,
            first_chunk_bytes=65536,
            chunk_bytes=262144,
            use_native=use_native,
            copy_chunks=True,
        )
    )
    payload = b"".join(bytes(c) for c in chunks)
    parsed = json.loads(payload)
    b64_str = parsed["data"][0]["b64_json"]

    h, w = shape[0], shape[1]
    c = 1 if len(shape) == 2 else shape[2]
    assert len(b64_str) == png_b64_encoded_size(w, h, c)

    decoded = _decode_png_b64(b64_str)
    assert decoded.shape == arr.shape
    assert np.array_equal(decoded, arr)
    assert float(np.mean(np.abs(decoded.astype(np.float64) - arr.astype(np.float64)))) == 0.0

    # PIL Image input path matches raw PNG bytes identically.
    pil_img = Image.fromarray(arr, mode=mode)
    raw_png = bytes(encode_png_uncompressed_fast(pil_img, use_native=use_native))
    assert base64.b64decode(b64_str) == raw_png
    assert encode_png_b64_fast(pil_img, use_native=use_native) == b64_str


@pytest.mark.parametrize("channels", [3, 4])
def test_4k_streaming_png_bit_exact_python_and_native(channels: int) -> None:
    """Verify 4096x4096 RGB and RGBA bit-exactness across native and pure-Python paths."""
    # Synthesize a deterministic non-trivial 4K gradient+checkerboard quickly.
    y = np.arange(4096, dtype=np.uint16)[:, None]
    x = np.arange(4096, dtype=np.uint16)[None, :]
    arr = np.empty((4096, 4096, channels), dtype=np.uint8)
    arr[:, :, 0] = (x * 3 + y) & 0xFF
    arr[:, :, 1] = (x + y * 5) & 0xFF
    arr[:, :, 2] = ((x ^ y) * 7) & 0xFF
    if channels == 4:
        arr[:, :, 3] = ((x + y) & 0x7F) | 0x80

    with ThreadPoolExecutor(max_workers=8) as pool:
        py_b64 = b"".join(
            bytes(c)
            for c in iter_png_b64_chunks(
                arr, use_native=False, pool=pool, chunk_bytes=4 * 1024 * 1024, copy_chunks=True
            )
        )
    decoded_py = _decode_png_b64(py_b64)
    assert np.array_equal(decoded_py, arr)

    if load_native_png_lib(allow_compile=True) is not None:
        native_chunks = list(
            iter_png_b64_chunks(
                arr,
                first_chunk_bytes=524288,
                chunk_bytes=4 * 1024 * 1024,
                use_native=True,
                copy_chunks=True,
            )
        )
        assert len(native_chunks) >= 2
        native_b64 = b"".join(bytes(c) for c in native_chunks)
        # Native C++17 NEON and pure-Python streaming emit byte-for-byte identical output.
        assert native_b64 == py_b64

        native_raw = bytes(encode_png_uncompressed_fast(arr, use_native=True))
        assert base64.b64decode(native_b64) == native_raw


def test_native_and_python_exact_byte_parity() -> None:
    if load_native_png_lib(allow_compile=True) is None:
        pytest.skip("Native C++17 PNG+Base64 compiler unavailable on this host")

    arr = _make_pattern((513, 777, 3), seed=42)
    pil_img = Image.fromarray(arr, mode="RGB")

    py_raw = bytes(encode_png_uncompressed_fast(arr, use_native=False))
    native_raw = bytes(encode_png_uncompressed_fast(arr, use_native=True))
    api_raw = bytes(encode_png_uncompressed(pil_img))
    assert py_raw == native_raw == api_raw

    py_b64 = encode_png_b64_fast(arr, use_native=False)
    native_b64 = encode_png_b64_fast(arr, use_native=True)
    api_b64 = encode_image_base64_with_compression(pil_img, format="png", output_compression=100)
    assert py_b64 == native_b64 == api_b64
    assert base64.b64decode(api_b64) == api_raw


@pytest.mark.asyncio
async def test_async_iter_png_b64_chunks_matches_sync() -> None:
    arr = _make_pattern((320, 480, 3), seed=7)
    for use_native in (False, True):
        if use_native and load_native_png_lib(allow_compile=True) is None:
            continue
        sync_bytes = b"".join(bytes(c) for c in iter_png_b64_chunks(arr, use_native=use_native, copy_chunks=True))
        async_chunks = [bytes(c) async for c in async_iter_png_b64_chunks(arr, use_native=use_native, copy_chunks=True)]
        assert b"".join(async_chunks) == sync_bytes


# -----------------------------------------------------------------------------
# 2. Lock-Free SHM Image Ring & IPC Integration Tests
# -----------------------------------------------------------------------------
def test_shm_image_ring_lifecycle_and_stale_gen_protection() -> None:
    ring_name = f"test_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=2, slot_bytes=256 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    try:
        assert producer.free_slot_count() == 2
        img = _make_pattern((64, 96, 3), seed=11)

        slot = producer.acquire_slot(64, 96, 3, timeout=1.0)
        assert producer.free_slot_count() == 1
        slot.copy_from_array(img)
        ref = producer.commit(slot)

        mapped = consumer.map_slot(ref.slot_id, ref.gen)
        assert np.array_equal(mapped, img)

        # Mapping an already-READING slot must fail.
        with pytest.raises(RuntimeError, match="not READY"):
            consumer.map_slot(ref.slot_id, ref.gen)

        assert consumer.release(ref.slot_id, ref.gen) is True
        # Duplicate release is an idempotent no-op.
        assert consumer.release(ref.slot_id, ref.gen) is False
        assert producer.free_slot_count() == 2

        # Re-acquire increments generation; stale release must not clobber the new slot.
        slot2 = producer.acquire_slot(64, 96, 3, timeout=1.0)
        assert slot2.gen > ref.gen or slot2.slot_id != ref.slot_id
        if slot2.slot_id == ref.slot_id:
            assert consumer.release(ref.slot_id, ref.gen) is False
        producer.release(slot2.slot_id, slot2.gen)
        assert producer.free_slot_count() == 2
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_shm_image_ring_concurrent_acquire_release_no_leaks() -> None:
    ring_name = f"conc_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=4, slot_bytes=128 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    work_q: queue.Queue[tuple[int, int, int] | None] = queue.Queue()
    errors: list[BaseException] = []
    num_producers = 4
    num_consumers = 4
    items_per_producer = 25

    def _producer_worker(tid: int) -> None:
        try:
            for step in range(items_per_producer):
                val = (tid * 37 + step) & 0xFF
                slot = producer.acquire_slot(48, 64, 3, timeout=5.0)
                slot.view.fill(val)
                ref = producer.commit(slot)
                work_q.put((ref.slot_id, ref.gen, val))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _consumer_worker() -> None:
        try:
            while True:
                item = work_q.get()
                if item is None:
                    return
                slot_id, gen, expected_val = item
                view = consumer.map_slot(slot_id, gen)
                try:
                    assert int(view[0, 0, 0]) == expected_val
                    assert int(view[-1, -1, -1]) == expected_val
                finally:
                    assert consumer.release(slot_id, gen) is True
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    try:
        p_threads = [threading.Thread(target=_producer_worker, args=(i,)) for i in range(num_producers)]
        c_threads = [threading.Thread(target=_consumer_worker) for _ in range(num_consumers)]
        for t in c_threads:
            t.start()
        for t in p_threads:
            t.start()
        for t in p_threads:
            t.join(timeout=15.0)
            assert not t.is_alive()
        for _ in c_threads:
            work_q.put(None)
        for t in c_threads:
            t.join(timeout=15.0)
            assert not t.is_alive()

        assert not errors
        assert producer.free_slot_count() == 4
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_ipc_pack_unpack_uint8_hwc_uses_shm_ring_and_falls_back_when_full() -> None:
    # 768x768x3 = 1.77 MiB (> _SHM_TENSOR_THRESHOLD = 1 MB).
    img = _make_pattern((768, 768, 3), seed=99)
    output = DiffusionOutput(output=img)
    pack_diffusion_output_shm(output)

    assert isinstance(output.output, dict)
    assert output.output.get(SHM_RING_IMAGE_KEY) is True

    unpack_diffusion_output_shm(output)
    restored = output.output
    assert isinstance(restored, np.ndarray)
    assert np.array_equal(restored, img)
    assert release_shm_ring_array(restored) is True
    # Subsequent release is a safe no-op.
    assert release_shm_ring_array(restored) is False

    # Also test uint8 torch.Tensor HWC round-trip via ring.
    tensor_img = torch.from_numpy(img.copy())
    t_out = DiffusionOutput(output=tensor_img)
    pack_diffusion_output_shm(t_out)
    assert isinstance(t_out.output, dict)
    assert t_out.output.get(SHM_RING_IMAGE_KEY) is True
    unpack_diffusion_output_shm(t_out)
    assert isinstance(t_out.output, torch.Tensor)
    assert torch.equal(t_out.output, tensor_img)
    del t_out
    gc.collect()

    # Over-subscribe more images than ring slots (default 4) -> overflow falls back cleanly to one-off SHM.
    many = [img.copy() for _ in range(6)]
    batch_out = DiffusionOutput(output=many)
    pack_diffusion_output_shm(batch_out)
    ring_count = sum(1 for h in batch_out.output if isinstance(h, dict) and h.get(SHM_RING_IMAGE_KEY))
    fallback_count = sum(1 for h in batch_out.output if isinstance(h, dict) and h.get("__ndarray_shm__"))
    assert ring_count >= 1
    assert ring_count + fallback_count == 6

    unpack_diffusion_output_shm(batch_out)
    for restored_item in batch_out.output:
        assert np.array_equal(restored_item, img)
        release_shm_ring_array(restored_item)


def test_ipc_packing_failure_releases_ring_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_omni.diffusion.ipc as diffusion_ipc
    from vllm_omni.diffusion.shm_ring import get_producer_image_ring

    img = _make_pattern((768, 768, 3), seed=123)
    bad_tensor = np.arange(300_000, dtype=np.float32)
    output = DiffusionOutput(output=[img, bad_tensor])

    # Warm ring so we can verify free_slot_count before & after failed pack.
    ring = get_producer_image_ring(min_slot_bytes=img.nbytes)
    assert ring is not None
    free_before = ring.free_slot_count()

    def _boom(*args, **kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(diffusion_ipc, "_array_to_shm", _boom)
    with pytest.raises(RuntimeError, match="injected failure"):
        pack_diffusion_output_shm(output)

    assert ring.free_slot_count() == free_before


# -----------------------------------------------------------------------------
# 3. StreamingResponse JSON Schema Parity & Zero-Copy SHM Release Tests
# -----------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("n_images", [1, 2])
@pytest.mark.parametrize("use_native", [False, True])
async def test_streaming_response_matches_openai_image_generation_response(
    n_images: int,
    use_native: bool,
) -> None:
    if use_native and load_native_png_lib(allow_compile=True) is None:
        pytest.skip("Native C++17 PNG+Base64 compiler unavailable on this host")

    arrays = [_make_pattern((128, 160, 3), seed=10 + i) for i in range(n_images)]
    created = 1735689600
    metrics = {"stage_durations": {"diffusion": 0.42}, "peak_memory_mb": 1234.5}
    cot_output = "thinking step"

    resp = try_build_streaming_png_response(
        images=arrays,
        output_format="png",
        output_compression=100,
        response_format=ResponseFormat.B64_JSON,
        created=created,
        size="160x128",
        cot_output=cot_output,
        metrics=metrics,
        use_native=use_native,
    )
    assert isinstance(resp, StreamingResponse)
    assert resp.media_type == "application/json"

    body = await _collect_streaming_response(resp)
    assert int(resp.headers["Content-Length"]) == len(body)

    streamed_json = json.loads(body)

    expected_model = ImageGenerationResponse(
        created=created,
        data=[
            ImageData(
                b64_json=encode_image_base64_with_compression(
                    Image.fromarray(arr, mode="RGB"), format="png", output_compression=100
                ),
                revised_prompt=None,
            )
            for arr in arrays
        ],
        output_format="png",
        size="160x128",
        cot_output=cot_output,
        metrics=metrics,
    )
    expected_json = expected_model.model_dump(mode="json")

    assert streamed_json.keys() == expected_json.keys()
    assert streamed_json == expected_json
    for idx, arr in enumerate(arrays):
        decoded = _decode_png_b64(streamed_json["data"][idx]["b64_json"])
        assert np.array_equal(decoded, arr)


@pytest.mark.asyncio
async def test_streaming_response_releases_shm_ring_slot_on_complete_and_abort() -> None:
    ring_name = f"stream_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=2, slot_bytes=4 * 1024 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    try:
        arr = _make_pattern((512, 512, 3), seed=55)

        # Case 1: Normal completion releases the slot deterministically.
        slot = producer.acquire_slot(512, 512, 3)
        slot.copy_from_array(arr)
        ref = producer.commit(slot)
        borrowed = consumer.map_slot_borrowed(ref.slot_id, ref.gen)
        assert producer.free_slot_count() == 1

        resp = try_build_streaming_png_response(
            images=[borrowed],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            created=1735689600,
            size="512x512",
        )
        assert resp is not None
        body = await _collect_streaming_response(resp)
        assert producer.free_slot_count() == 2
        parsed = json.loads(body)
        assert np.array_equal(_decode_png_b64(parsed["data"][0]["b64_json"]), arr)

        # Case 2: Client disconnects after first chunk -> slot is still released in finally.
        slot2 = producer.acquire_slot(512, 512, 3)
        slot2.copy_from_array(arr)
        ref2 = producer.commit(slot2)
        borrowed2 = consumer.map_slot_borrowed(ref2.slot_id, ref2.gen)
        assert producer.free_slot_count() == 1

        resp2 = try_build_streaming_png_response(
            images=[borrowed2],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            created=1735689600,
            size="512x512",
            use_native=False,
        )
        assert resp2 is not None
        gen = resp2.body_iterator
        first = await gen.__anext__()
        assert len(first) > 0
        await gen.aclose()
        assert producer.free_slot_count() == 2
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_streaming_response_fallback_cases() -> None:
    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    pal_img = img.convert("P")
    common = dict(created=1735689600, size="64x64")

    # Non-PNG formats fall back.
    for fmt in ("jpeg", "jpg", "webp"):
        assert (
            try_build_streaming_png_response(
                images=[img],
                output_format=fmt,
                output_compression=100,
                response_format=ResponseFormat.B64_JSON,
                **common,
            )
            is None
        )

    # Compressed PNG falls back.
    assert (
        try_build_streaming_png_response(
            images=[img],
            output_format="png",
            output_compression=50,
            response_format=ResponseFormat.B64_JSON,
            **common,
        )
        is None
    )

    # response_format=file falls back.
    assert (
        try_build_streaming_png_response(
            images=[img],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.FILE,
            **common,
        )
        is None
    )

    # Empty images and palette mode fall back.
    assert (
        try_build_streaming_png_response(
            images=[],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            **common,
        )
        is None
    )
    assert (
        try_build_streaming_png_response(
            images=[pal_img],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            **common,
        )
        is None
    )


def test_normalize_and_extract_preserves_uint8_pixels() -> None:
    arr = _make_pattern((64, 96, 3), seed=77)
    pil_out = _normalize_image(arr)
    assert isinstance(pil_out, Image.Image)
    assert np.array_equal(np.asarray(pil_out), arr)

    class _DummyResult:
        def __init__(self, images):
            self.images = images

    zero_copy = _extract_images_from_result(_DummyResult([arr]), allow_uint8_array=True)
    assert len(zero_copy) == 1
    assert isinstance(zero_copy[0], np.ndarray)
    assert np.shares_memory(zero_copy[0], arr)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_native", [True, False])
async def test_streaming_cancel_waits_for_blocked_worker_before_cleanup(
    use_native: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    ring_name = f"cancel_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=1, slot_bytes=128 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    started = threading.Event()
    allow_finish = threading.Event()
    events: list[str] = []

    if use_native:

        class _BlockingNativeStream:
            active = True

            def __init__(self, *_args) -> None:
                self._done = False

            def next_chunk(self, _want: int, *, copy: bool) -> bytes | None:
                if self._done:
                    return None
                self._done = True
                events.append("worker_enter")
                started.set()
                assert allow_finish.wait(timeout=5.0)
                events.append("worker_exit")
                return b"AAAA"

            def close(self) -> None:
                events.append("stream_close")

        monkeypatch.setattr(streaming_png, "load_native_png_lib", lambda **_kw: object())
        monkeypatch.setattr(streaming_png, "_NativePngStream", _BlockingNativeStream)
    else:

        def _blocking_batch(*_args):
            events.append("worker_enter")
            started.set()
            assert allow_finish.wait(timeout=5.0)
            events.append("worker_exit")
            return [(b"AAAA", (0, 0))]

        monkeypatch.setattr(streaming_png, "_encode_stripe_batch_py", _blocking_batch)

    try:
        arr = _make_pattern((64, 64, 3), seed=19)
        slot = producer.acquire_slot(64, 64, 3)
        slot.copy_from_array(arr)
        ref = producer.commit(slot)
        borrowed = consumer.map_slot_borrowed(ref.slot_id, ref.gen)
        assert producer.free_slot_count() == 0

        resp = try_build_streaming_png_response(
            images=[borrowed],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            created=1735689600,
            size="64x64",
            use_native=use_native,
        )
        assert resp is not None

        async def _consume() -> None:
            async for _ in resp.body_iterator:
                pass

        task = asyncio.create_task(_consume())
        assert await asyncio.to_thread(started.wait, 5.0)
        task.cancel()
        await asyncio.sleep(0.05)

        assert not task.done()
        assert producer.free_slot_count() == 0
        if use_native:
            assert "stream_close" not in events

        allow_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert producer.free_slot_count() == 1
        assert events == (
            ["worker_enter", "worker_exit", "stream_close"] if use_native else ["worker_enter", "worker_exit"]
        )
    finally:
        allow_finish.set()
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_normalize_image_rgba_fallback_survives_same_slot_reuse() -> None:
    ring_name = f"rgba_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=1, slot_bytes=64 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    try:
        img1 = _make_pattern((32, 48, 4), seed=31)
        slot1 = producer.acquire_slot(32, 48, 4)
        slot1.copy_from_array(img1)
        ref1 = producer.commit(slot1)

        pil_img = _normalize_image(consumer.map_slot_borrowed(ref1.slot_id, ref1.gen))
        assert producer.free_slot_count() == 1

        slot2 = producer.acquire_slot(32, 48, 4)
        assert slot2.slot_id == ref1.slot_id
        slot2.copy_from_array(255 - img1)
        producer.commit(slot2)

        assert np.array_equal(np.asarray(pil_img), img1)
        producer.release(slot2.slot_id, slot2.gen)
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_consumer_ring_eviction_defers_close_until_borrow_released(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: dict[str, ShmImageRing] = {}
    monkeypatch.setattr(shm_ring, "_CONSUMER_RINGS", cache)
    monkeypatch.setattr(shm_ring, "_CONSUMER_RING_LIMIT", 1)

    p1 = ShmImageRing(f"evict1_{uuid.uuid4().hex[:10]}", num_slots=1, slot_bytes=64 * 1024, create=True)
    p2 = ShmImageRing(f"evict2_{uuid.uuid4().hex[:10]}", num_slots=1, slot_bytes=64 * 1024, create=True)
    try:
        img1 = _make_pattern((32, 48, 3), seed=41)
        slot1 = p1.acquire_slot(32, 48, 3)
        slot1.copy_from_array(img1)
        ref1 = p1.commit(slot1)

        borrowed = unpack_uint8_array_from_ring(ref1.to_wire_dict())
        evicted_ring = cache[p1.name]

        get_consumer_image_ring(p2.name)
        assert p1.name not in cache
        assert evicted_ring._mm is not None
        assert evicted_ring._close_deferred is True
        assert p1.free_slot_count() == 0
        assert np.array_equal(borrowed, img1)

        assert release_shm_ring_array(borrowed) is True
        assert p1.free_slot_count() == 1
        assert evicted_ring._mm is not None
        assert int(borrowed[0, 0, 0]) == int(img1[0, 0, 0])
        assert release_shm_ring_array(borrowed) is False

        del borrowed
        gc.collect()
        assert evicted_ring._mm is None
    finally:
        for ring in cache.values():
            ring.close(unlink=False)
        cache.clear()
        p1.close(unlink=True)
        p2.close(unlink=True)


@pytest.mark.asyncio
async def test_stripe_batch_failure_drains_running_sibling_before_slot_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ring_name = f"drain_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=1, slot_bytes=512 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    sibling_entered = threading.Event()
    stripe0_raised = threading.Event()
    allow_sibling_exit = threading.Event()
    events: list[str] = []

    def _mock_encode_stripe(_plan, stripe_idx: int, pixels: np.ndarray):
        if stripe_idx == 0:
            assert sibling_entered.wait(timeout=5.0)
            stripe0_raised.set()
            raise RuntimeError("stripe 0 failure")
        if stripe_idx == 1:
            events.append("sibling_enter")
            sibling_entered.set()
            assert allow_sibling_exit.wait(timeout=5.0)
            _ = int(pixels[0, 0, 0])
            events.append("sibling_exit")
            return b"AAAA", (0, 0)
        return b"BBBB", (0, 0)

    monkeypatch.setattr(streaming_png, "_encode_stripe_b64_py", _mock_encode_stripe)

    try:
        arr = _make_pattern((384, 384, 3), seed=61)
        slot = producer.acquire_slot(384, 384, 3)
        slot.copy_from_array(arr)
        ref = producer.commit(slot)
        borrowed = consumer.map_slot_borrowed(ref.slot_id, ref.gen)
        assert producer.free_slot_count() == 0

        resp = try_build_streaming_png_response(
            images=[borrowed],
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            created=1735689600,
            size="384x384",
            use_native=False,
        )
        assert resp is not None

        async def _consume() -> None:
            async for _ in resp.body_iterator:
                pass

        task = asyncio.create_task(_consume())
        assert await asyncio.to_thread(stripe0_raised.wait, 5.0)
        await asyncio.sleep(0.05)

        assert not task.done()
        assert producer.free_slot_count() == 0
        assert producer.try_acquire_slot(384, 384, 3) is None

        allow_sibling_exit.set()
        with pytest.raises(RuntimeError, match="stripe 0 failure"):
            await task

        assert events == ["sibling_enter", "sibling_exit"]
        assert producer.free_slot_count() == 1
        reacquired = producer.try_acquire_slot(384, 384, 3)
        assert reacquired is not None
        producer.release(reacquired.slot_id, reacquired.gen)
    finally:
        sibling_entered.set()
        allow_sibling_exit.set()
        consumer.close(unlink=False)
        producer.close(unlink=True)


@pytest.mark.asyncio
async def test_native_compile_runs_off_event_loop_and_caches_failure(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    compile_started = threading.Event()
    allow_compile_exit = threading.Event()
    compile_calls = 0

    def _blocked_failing_compile(_src, _dst, _arch) -> bool:
        nonlocal compile_calls
        compile_calls += 1
        compile_started.set()
        assert allow_compile_exit.wait(timeout=5.0)
        return False

    monkeypatch.setenv("VLLM_OMNI_NATIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_OMNI_NATIVE_PNG_B64", "1")
    monkeypatch.setattr(streaming_png, "_compile_native_lib", _blocked_failing_compile)
    streaming_png._reset_native_png_lib_cache()

    arr = _make_pattern((64, 96, 3), seed=71)

    async def _encode_once() -> bytes:
        return b"".join([bytes(c) async for c in async_iter_png_b64_chunks(arr, copy_chunks=True)])

    try:
        encode_task = asyncio.create_task(_encode_once())
        assert await asyncio.to_thread(compile_started.wait, 5.0)

        async def _lightweight_request() -> str:
            await asyncio.sleep(0)
            return "ok"

        assert await asyncio.wait_for(_lightweight_request(), timeout=0.5) == "ok"
        assert not encode_task.done()

        allow_compile_exit.set()
        b64_first = await encode_task
        assert np.array_equal(_decode_png_b64(b64_first), arr)
        assert compile_calls == 1

        b64_second = await _encode_once()
        assert b64_second == b64_first
        assert compile_calls == 1

        assert load_native_png_lib(allow_compile=True, force_retry=True) is None
        assert compile_calls == 2
    finally:
        allow_compile_exit.set()
        streaming_png._reset_native_png_lib_cache()


@pytest.mark.asyncio
async def test_streaming_response_disconnect_releases_all_batch_slots() -> None:
    ring_name = f"disc_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=3, slot_bytes=256 * 1024, create=True)
    consumer = ShmImageRing(ring_name, create=False)
    try:
        borrowed = []
        for seed in (1, 2, 3):
            arr = _make_pattern((128, 128, 3), seed=seed)
            slot = producer.acquire_slot(128, 128, 3)
            slot.copy_from_array(arr)
            ref = producer.commit(slot)
            borrowed.append(consumer.map_slot_borrowed(ref.slot_id, ref.gen))
        assert producer.free_slot_count() == 0

        resp = try_build_streaming_png_response(
            images=borrowed,
            output_format="png",
            output_compression=100,
            response_format=ResponseFormat.B64_JSON,
            created=1735689600,
            size="128x128",
        )
        assert resp is not None

        chunks_sent = 0

        async def _disconnecting_send(message: dict) -> None:
            nonlocal chunks_sent
            if message["type"] == "http.response.body":
                chunks_sent += 1
                if chunks_sent >= 1:
                    raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await resp.stream_response(_disconnecting_send)

        assert producer.free_slot_count() == 3
    finally:
        consumer.close(unlink=False)
        producer.close(unlink=True)


def test_normalize_image_grayscale_hw1_and_torch_ring_release() -> None:
    gray = _make_pattern((32, 48, 1), seed=81)
    pil = _normalize_image(gray, allow_uint8_array=False)
    assert pil.mode == "L"
    assert np.array_equal(np.asarray(pil), gray[:, :, 0])

    ring_name = f"torch_{uuid.uuid4().hex[:10]}"
    producer = ShmImageRing(ring_name, num_slots=1, slot_bytes=64 * 1024, create=True)
    try:
        t_in = torch.from_numpy(_make_pattern((32, 48, 3), seed=82))
        slot = producer.acquire_slot(32, 48, 3)
        slot.copy_from_array(t_in.numpy())
        wire = producer.commit(slot).to_wire_dict()
        wire["is_torch"] = True
        out = unpack_diffusion_output_shm(DiffusionOutput(output=wire))
        assert isinstance(out.output, torch.Tensor)
        assert producer.free_slot_count() == 0
        assert release_shm_ring_array(out.output.numpy()) is True
        assert producer.free_slot_count() == 1
    finally:
        producer.close(unlink=True)


def test_png_b64_rejects_empty_dims_and_yields_owned_bytes() -> None:
    with pytest.raises(ValueError):
        encode_png_uncompressed_fast(np.empty((0, 16, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        encode_png_b64_fast(np.empty((16, 0, 3), dtype=np.uint8))

    arr = _make_pattern((32, 48, 3), seed=83)
    chunks = list(iter_png_b64_chunks(arr))
    assert chunks and all(isinstance(c, bytes) for c in chunks)
    assert np.array_equal(_decode_png_b64(b"".join(chunks)), arr)


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("gcc") is None or (os.cpu_count() or 1) < 2,
    reason="Linux with gcc and >=2 CPUs required",
)
def test_native_pool_partial_thread_failure_falls_back_cleanly(tmp_path) -> None:
    if load_native_png_lib(allow_compile=True) is None:
        pytest.skip("Native PNG library unavailable")

    hook_c = tmp_path / "fail_second_thread.c"
    hook_so = tmp_path / "libfail_second_thread.so"
    hook_c.write_text(
        "#define _GNU_SOURCE\n"
        "#include <dlfcn.h>\n"
        "#include <errno.h>\n"
        "#include <pthread.h>\n"
        "#include <stdatomic.h>\n"
        "#include <stdlib.h>\n"
        "static atomic_int g_armed = 0, g_track_slabs = 0, g_in_attempt = 0, g_fails = 0, g_joins = 0, g_slabs = 0;\n"
        "void test_arm_fail(int v) { atomic_store(&g_in_attempt, 0); atomic_store(&g_armed, v); }\n"
        "void test_track_slabs(int v) { atomic_store(&g_track_slabs, v); }\n"
        "int test_fail_count(void) { return atomic_load(&g_fails); }\n"
        "int test_join_count(void) { return atomic_load(&g_joins); }\n"
        "int test_slab_allocs(void) { return atomic_load(&g_slabs); }\n"
        "int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {\n"
        "    static int (*real_create)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *) = NULL;\n"
        '    if (!real_create) real_create = dlsym(RTLD_NEXT, "pthread_create");\n'
        "    if (atomic_load(&g_armed) && atomic_fetch_add(&g_in_attempt, 1) == 1) {\n"
        "        atomic_fetch_add(&g_fails, 1);\n"
        "        return EAGAIN;\n"
        "    }\n"
        "    return real_create(t, a, fn, arg);\n"
        "}\n"
        "int pthread_join(pthread_t t, void **ret) {\n"
        "    static int (*real_join)(pthread_t, void **) = NULL;\n"
        '    if (!real_join) real_join = dlsym(RTLD_NEXT, "pthread_join");\n'
        "    if (atomic_load(&g_armed)) atomic_fetch_add(&g_joins, 1);\n"
        "    return real_join(t, ret);\n"
        "}\n"
        "int posix_memalign(void **memptr, size_t alignment, size_t size) {\n"
        "    static int (*real_pm)(void **, size_t, size_t) = NULL;\n"
        '    if (!real_pm) real_pm = dlsym(RTLD_NEXT, "posix_memalign");\n'
        "    if (alignment == 4096 && atomic_load(&g_track_slabs)) atomic_fetch_add(&g_slabs, 1);\n"
        "    return real_pm(memptr, alignment, size);\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.check_call(["gcc", "-shared", "-fPIC", "-O2", str(hook_c), "-o", str(hook_so), "-ldl", "-pthread"])

    script = (
        "import base64, ctypes, io, numpy as np\n"
        "from PIL import Image\n"
        "from vllm_omni.entrypoints.openai.images.streaming_png import iter_png_b64_chunks, load_native_png_lib\n"
        "assert load_native_png_lib(allow_compile=True) is not None\n"
        "proc = ctypes.CDLL(None)\n"
        "rng = np.random.default_rng(91)\n"
        "arr = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)\n"
        "def _threads():\n"
        "    with open('/proc/self/status') as f:\n"
        "        for line in f:\n"
        "            if line.startswith('Threads:'): return int(line.split()[1])\n"
        "    return -1\n"
        "base_threads = _threads()\n"
        "proc.test_track_slabs(1)\n"
        "for _ in range(5):\n"
        "    proc.test_arm_fail(1)\n"
        "    out = b''.join(iter_png_b64_chunks(arr, use_native=True))\n"
        "    decoded = np.asarray(Image.open(io.BytesIO(base64.b64decode(out))))\n"
        "    assert np.array_equal(decoded, arr)\n"
        "    assert _threads() == base_threads\n"
        "proc.test_arm_fail(0)\n"
        "out_ok = b''.join(iter_png_b64_chunks(arr, use_native=True))\n"
        "assert np.array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(out_ok)))), arr)\n"
        "proc.test_track_slabs(0)\n"
        "assert proc.test_fail_count() == 5\n"
        "assert proc.test_join_count() == 5\n"
        "assert proc.test_slab_allocs() == 1\n"
    )
    env = os.environ.copy()
    env["LD_PRELOAD"] = f"{hook_so}:{env['LD_PRELOAD']}" if env.get("LD_PRELOAD") else str(hook_so)
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"rc={res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"
