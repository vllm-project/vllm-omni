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
