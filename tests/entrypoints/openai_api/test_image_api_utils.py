# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""L1 tests for the image response encoder's compression contract."""

import base64
import io
import multiprocessing
import threading

import pytest
from PIL import Image

from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64_with_compression,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def image():
    # Photographic-content proxy: noise-plus-gradient content compresses very
    # differently across PNG compress levels, which is what the mapping under
    # test controls.
    import numpy as np

    rng = np.random.default_rng(0)
    grad = np.linspace(0, 255, 256, dtype=np.float32)
    arr = np.clip(grad[None, :, None] + rng.integers(-24, 25, (256, 256, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_png_output_compression_maps_to_compress_level(image):
    """output_compression 100 -> compress_level 0, 1 -> compress_level 9."""

    def encode(compression):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=max(0, min(9, 9 - compression // 11)))
        return len(base64.b64encode(buffer.getvalue()))

    fast = encode_image_base64_with_compression(image, format="png", output_compression=100)
    small = encode_image_base64_with_compression(image, format="png", output_compression=1)

    # Level-0 PNG barely compresses; the mapped level-9 encode is smaller.
    assert len(small) < len(fast)
    # The mapping must produce the same sizes as the equivalent compress_level.
    # Level 0 is stored uncompressed (by a faster encoder than PIL's, with the
    # same pixels), so its size is the raw scanline bytes plus framing.
    raw = image.height * (1 + image.width * 3)
    assert raw <= len(base64.b64decode(fast)) <= raw * 1.01
    with io.BytesIO(base64.b64decode(fast)) as buffer:
        assert Image.open(buffer).tobytes() == image.tobytes()
    assert len(small) == encode(1)


def test_jpeg_output_compression_maps_to_quality(image):
    high = base64.b64decode(encode_image_base64_with_compression(image, format="jpeg", output_compression=100))
    low = base64.b64decode(encode_image_base64_with_compression(image, format="jpeg", output_compression=10))

    assert len(high) > len(low)


@pytest.mark.parametrize(
    ("mode", "shape"),
    [
        ("RGB", (256, 256, 3)),
        ("RGBA", (40, 1500, 4)),
        ("L", (300, 200)),
        ("RGB", (1500, 3000, 3)),
        ("RGB", (1, 1, 3)),
        ("RGB", (771, 28, 3)),  # Exactly one 65,535-byte stored block.
        ("RGB", (1, 21845, 3)),  # The last pixel straddles two stored blocks.
    ],
)
def test_uncompressed_png_decodes_to_the_same_pixels(mode, shape):
    import numpy as np

    from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed

    array = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    image = Image.fromarray(array, mode=mode)
    data = bytes(encode_png_uncompressed(image))
    with Image.open(io.BytesIO(data)) as png:
        png.verify()  # Validate chunk CRCs, including IDAT.
    decoded = Image.open(io.BytesIO(data))
    decoded.load()
    assert decoded.mode == mode and decoded.size == image.size
    assert np.array_equal(np.asarray(decoded), array)
    encoded = encode_image_base64_with_compression(image, format="png", output_compression=100)
    assert base64.b64decode(encoded) == data


def test_compressed_png_still_uses_pil(image):
    encoded = encode_image_base64_with_compression(image, format="png", output_compression=50)
    with io.BytesIO(base64.b64decode(encoded)) as buffer:
        assert Image.open(buffer).tobytes() == image.tobytes()


def _encode_uncompressed_png() -> None:
    from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed

    image = Image.new("RGBA", (64, 64), color=(12, 34, 56, 255))
    with Image.open(io.BytesIO(encode_png_uncompressed(image))) as decoded:
        assert decoded.size == image.size and decoded.mode == image.mode
        assert decoded.tobytes() == image.tobytes()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires fork")
def test_uncompressed_png_encodes_in_a_forked_child():
    from vllm_omni.entrypoints.openai import image_api_utils

    # Start every pool worker in this process, then encode in a forked child.
    workers = image_api_utils._PNG_THREADS
    barrier = threading.Barrier(workers)
    pool = image_api_utils._png_pool()
    list(pool.map(lambda _: barrier.wait(timeout=10), range(workers)))

    child = multiprocessing.get_context("fork").Process(target=_encode_uncompressed_png)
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
    assert image_api_utils._png_pool() is pool
    _encode_uncompressed_png()


@pytest.mark.parametrize(
    ("mode", "shape"),
    [
        ("RGB", (1, 1, 3)),
        ("RGB", (17, 13, 3)),
        ("RGB", (256, 256, 3)),
        ("RGBA", (100, 128, 4)),
        ("L", (131, 97)),
    ],
)
@pytest.mark.parametrize("strategy", ["huffman", "rle", "default", "filtered"])
def test_fast_zlib_png_is_lossless_across_modes_shapes_and_strategies(mode, shape, strategy):
    import zlib

    import numpy as np

    from vllm_omni.entrypoints.openai.image_api_utils import encode_png_fast_zlib

    strategy_const = {
        "huffman": zlib.Z_HUFFMAN_ONLY,
        "rle": zlib.Z_RLE,
        "default": zlib.Z_DEFAULT_STRATEGY,
        "filtered": zlib.Z_FILTERED,
    }[strategy]
    array = np.random.default_rng(2).integers(0, 256, shape, dtype=np.uint8)
    img = Image.fromarray(array, mode=mode)
    data = bytes(encode_png_fast_zlib(img, compress_level=1, strategy=strategy_const))
    with Image.open(io.BytesIO(data)) as png:
        png.verify()
    with Image.open(io.BytesIO(data)) as decoded:
        decoded.load()
        assert decoded.mode == mode and decoded.size == img.size
        assert np.array_equal(np.asarray(decoded), array)


def test_fast_png_compression_env_var_and_metadata_guard(monkeypatch):
    import numpy as np

    from vllm_omni.entrypoints.openai import image_api_utils

    rng = np.random.default_rng(3)
    grad = np.linspace(0, 255, 256, dtype=np.float32)
    arr = np.clip(grad[None, :, None] + rng.integers(-10, 11, (256, 256, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    monkeypatch.delenv("VLLM_OMNI_PNG_FAST_COMPRESSION", raising=False)
    uncomp_bytes = bytes(image_api_utils.encode_image_with_compression(img, "png", output_compression=100))
    raw_len = img.height * (1 + img.width * 3)
    assert len(uncomp_bytes) >= raw_len

    monkeypatch.setenv("VLLM_OMNI_PNG_FAST_COMPRESSION", "huffman")
    huff_bytes = bytes(image_api_utils.encode_image_with_compression(img, "png", output_compression=100))
    assert len(huff_bytes) < len(uncomp_bytes)
    with Image.open(io.BytesIO(huff_bytes)) as decoded:
        assert np.array_equal(np.asarray(decoded), arr)

    # Invalid value logs once and falls back to uncompressed.
    image_api_utils._WARNED_FAST_PNG_VALUES.discard("bogus_mode")
    monkeypatch.setenv("VLLM_OMNI_PNG_FAST_COMPRESSION", "bogus_mode")
    fallback_bytes = bytes(image_api_utils.encode_image_with_compression(img, "png", output_compression=100))
    assert len(fallback_bytes) == len(uncomp_bytes)

    # Metadata/transparency images bypass fast zlib to preserve ancillary chunks.
    meta_img = Image.new("RGB", (4, 2), color=(10, 20, 30))
    meta_img.info["transparency"] = (10, 20, 30)
    monkeypatch.setenv("VLLM_OMNI_PNG_FAST_COMPRESSION", "huffman")
    encoded = image_api_utils.encode_image_base64(meta_img, output_compression=100)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
        assert decoded.info["transparency"] == (10, 20, 30)


def test_uncompressed_png_multi_idat_scratch_reuse_is_lossless():
    import numpy as np

    from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed

    # > 8 MiB scanlines forces the multi-IDAT path and scratch cache.
    arr1 = np.random.default_rng(10).integers(0, 256, (1536, 2048, 3), dtype=np.uint8)
    arr2 = np.random.default_rng(11).integers(0, 256, (1536, 2048, 3), dtype=np.uint8)
    out1 = encode_png_uncompressed(Image.fromarray(arr1, mode="RGB"))
    out2 = encode_png_uncompressed(Image.fromarray(arr2, mode="RGB"))
    for out, expected in ((out1, arr1), (out2, arr2)):
        with Image.open(io.BytesIO(out)) as png:
            png.verify()
        with Image.open(io.BytesIO(out)) as decoded:
            decoded.load()
            assert np.array_equal(np.asarray(decoded), expected)


@pytest.mark.parametrize("size", [0, 1, 2, 3, 1025, (1 << 20) + 1, (1 << 20) + 5])
def test_parallel_b64_helpers_match_stdlib(size):
    from vllm_omni.entrypoints.openai.image_api_utils import (
        b64encode_bytes_parallel,
        b64encode_into,
    )

    payload = bytes(range(256)) * (size // 256) + bytes(range(size % 256))
    expected = base64.b64encode(payload)
    assert b64encode_bytes_parallel(payload) == expected
    out = bytearray(((len(payload) + 2) // 3) * 4)
    written = b64encode_into(payload, memoryview(out))
    assert written == len(expected)
    assert bytes(out[:written]) == expected


def _reset_png_pool(monkeypatch, image_api_utils, threads: int = 2) -> None:
    old_pool = image_api_utils._PNG_POOL
    monkeypatch.setattr(image_api_utils, "_PNG_THREADS", threads)
    monkeypatch.setattr(image_api_utils, "_PNG_POOL", None)
    if old_pool is not None:
        old_pool.shutdown(wait=True)


def _run_two_request_barrier_regression(
    monkeypatch,
    image_api_utils,
    *,
    encode_fn,
    lock,
    cache_attr: str,
    shape: tuple[int, int, int],
    seed: int,
    error_msg: str,
    verify_png: bool,
    extra_setup=None,
) -> None:
    import numpy as np

    _reset_png_pool(monkeypatch, image_api_utils, threads=2)
    monkeypatch.setattr(image_api_utils, cache_attr, {})
    if extra_setup is not None:
        extra_setup()

    orig_adler32 = image_api_utils.zlib.adler32
    orig_pool_map_all = image_api_utils._pool_map_all
    arr_fail = np.full(shape, 7, dtype=np.uint8)
    arr_ok = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    img_fail = Image.fromarray(arr_fail, mode="RGB")
    img_ok = Image.fromarray(arr_ok, mode="RGB")

    # Request 1 spawns 2 strips on a 2-worker pool. Strip 0 raises after the barrier;
    # strip 1 stays blocked behind release_worker while Request 2 runs concurrently.
    both_started = threading.Barrier(2, timeout=5.0)
    worker_holding = threading.Event()
    release_worker = threading.Event()
    call_counter = 0
    counter_lock = threading.Lock()
    req1_threads: set[int] = set()
    req1_lock = threading.Lock()
    req1_error: list[BaseException] = []

    def tagged_pool_map_all(fn, items):
        def wrapped(item):
            with req1_lock:
                if len(req1_threads) < 2 and not worker_holding.is_set():
                    req1_threads.add(threading.get_ident())
            return fn(item)

        return orig_pool_map_all(wrapped, items)

    def gated_adler32(data, value=1):
        nonlocal call_counter
        tid = threading.get_ident()
        is_req1 = False
        with counter_lock:
            if tid in req1_threads and call_counter < 2:
                idx = call_counter
                call_counter += 1
                is_req1 = True
        if is_req1:
            both_started.wait()
            if idx == 0:
                raise RuntimeError(error_msg)
            worker_holding.set()
            assert release_worker.wait(timeout=5.0)
        return orig_adler32(data, value)

    def run_req1() -> None:
        try:
            encode_fn(img_fail)
        except BaseException as exc:
            req1_error.append(exc)

    def assert_decodes_exact(payload: bytes) -> None:
        if verify_png:
            with Image.open(io.BytesIO(payload)) as png:
                png.verify()
        with Image.open(io.BytesIO(payload)) as decoded:
            decoded.load()
            assert np.array_equal(np.asarray(decoded), arr_ok)

    monkeypatch.setattr(image_api_utils, "_pool_map_all", tagged_pool_map_all)
    monkeypatch.setattr(image_api_utils.zlib, "adler32", gated_adler32)

    t1 = threading.Thread(target=run_req1)
    t1.start()
    try:
        assert worker_holding.wait(timeout=5.0)
        # Lock must remain held until the blocked strip finishes, so Request 2 cannot
        # reuse Request 1's shared scratch buffers while worker 1 is still active.
        assert lock.locked()
        monkeypatch.setattr(image_api_utils, "_pool_map_all", lambda fn, items: [fn(x) for x in items])
        out2 = bytes(encode_fn(img_ok))
        assert_decodes_exact(out2)
    finally:
        release_worker.set()
        t1.join(timeout=5.0)

    assert not t1.is_alive()
    assert len(req1_error) == 1 and isinstance(req1_error[0], RuntimeError)
    assert error_msg in str(req1_error[0])
    assert not lock.locked()
    assert (shape[0], shape[1], shape[2]) not in getattr(image_api_utils, cache_attr)

    # Restore pool helper and confirm a subsequent request also decodes pixel-exactly.
    monkeypatch.setattr(image_api_utils, "_pool_map_all", orig_pool_map_all)
    assert_decodes_exact(bytes(encode_fn(img_ok)))


def test_fast_zlib_scratch_not_reused_while_worker_running_after_failure(monkeypatch):
    from vllm_omni.entrypoints.openai import image_api_utils

    _run_two_request_barrier_regression(
        monkeypatch,
        image_api_utils,
        encode_fn=image_api_utils.encode_png_fast_zlib,
        lock=image_api_utils._FAST_ZLIB_SCRATCH_LOCK,
        cache_attr="_FAST_ZLIB_SCRATCH_CACHE",
        shape=(128, 128, 3),
        seed=21,
        error_msg="injected strip failure",
        verify_png=False,
    )


def test_uncompressed_multi_idat_scratch_not_reused_while_worker_running_after_failure(monkeypatch):
    from vllm_omni.entrypoints.openai import image_api_utils

    _run_two_request_barrier_regression(
        monkeypatch,
        image_api_utils,
        encode_fn=image_api_utils.encode_png_uncompressed,
        lock=image_api_utils._UNCOMPRESSED_SCRATCH_LOCK,
        cache_attr="_UNCOMPRESSED_SCRATCH_CACHE",
        shape=(256, 256, 3),
        seed=22,
        error_msg="injected fill_rows failure",
        verify_png=True,
        extra_setup=lambda: monkeypatch.setattr(image_api_utils, "_IDAT_CHUNK", 64 * 1024),
    )
