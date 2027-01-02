# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""L1 tests for the image response encoder's compression contract."""

import base64
import io
import math
import multiprocessing
import threading
import zlib

import pytest
from PIL import Image

from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64_with_compression,
    encode_image_with_compression,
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


def test_encode_image_with_compression_preserves_png_ancillary_info():
    from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed

    img = Image.new("RGB", (16, 16), color=(10, 20, 30))
    img.info["icc_profile"] = b"test-icc-profile"
    img.info["transparency"] = (10, 20, 30)

    raw_bytes = bytes(encode_image_with_compression(img, format="png", output_compression=100))
    with Image.open(io.BytesIO(raw_bytes)) as decoded:
        assert decoded.tobytes() == img.tobytes()
        assert decoded.info.get("icc_profile") == b"test-icc-profile"
        assert decoded.info.get("transparency") == (10, 20, 30)

    b64_bytes = base64.b64decode(encode_image_base64_with_compression(img, format="png", output_compression=100))
    with Image.open(io.BytesIO(b64_bytes)) as decoded:
        assert decoded.info.get("icc_profile") == b"test-icc-profile"
        assert decoded.info.get("transparency") == (10, 20, 30)

    # Images without ancillary metadata still use the uncompressed PNG fast path.
    plain = Image.new("RGB", (16, 16), color=(10, 20, 30))
    fast = encode_image_with_compression(plain, format="PNG", output_compression=100)
    assert isinstance(fast, memoryview)
    assert bytes(fast) == bytes(encode_png_uncompressed(plain))


@pytest.mark.parametrize(
    ("variant_fmt", "lower_fmt"),
    [("JPG", "jpg"), ("Jpg", "jpg"), ("JPEG", "jpeg"), ("WebP", "webp"), ("PNG", "png")],
)
@pytest.mark.parametrize("compression", [100, 10])
def test_encode_image_with_compression_normalizes_format_case(image, variant_fmt, lower_fmt, compression):
    expected = bytes(encode_image_with_compression(image, format=lower_fmt, output_compression=compression))
    actual = bytes(encode_image_with_compression(image, format=variant_fmt, output_compression=compression))
    assert actual == expected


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
    ("first", "second_len"),
    [
        (b"", 0),
        (b"", 1),
        (b"abc", 0),
        (b"abc", 1),
        (b"hello world", 65520),
        (b"hello world", 65521),
        (b"hello world", 65522),
        (b"prefix-data", 100_000),
        pytest.param(bytes([255] * 256 + [240]), 65521, id="s1_wrap_zero-65521"),
        (b"multi-mib-prefix", 2 * 1024 * 1024 + 13),
    ],
)
def test_adler32_combine_matches_zlib(first, second_len):
    import numpy as np

    from vllm_omni.entrypoints.openai.image_api_utils import _adler32_combine

    second = np.random.default_rng(second_len).bytes(second_len)
    combined = _adler32_combine(zlib.adler32(first), zlib.adler32(second), len(second))
    assert combined == zlib.adler32(first + second)


def test_adler32_combine_chains_multiple_chunks():
    import numpy as np

    from vllm_omni.entrypoints.openai.image_api_utils import _adler32_combine

    rng = np.random.default_rng(42)
    parts = [rng.bytes(length) for length in (17, 65521, 65535, 131072, 1, 500_003)]
    running = zlib.adler32(parts[0])
    for part in parts[1:]:
        running = _adler32_combine(running, zlib.adler32(part), len(part))
    assert running == zlib.adler32(b"".join(parts))


@pytest.mark.parametrize(
    ("mode", "shape"),
    [
        ("RGB", (1024, 1024, 3)),
        ("RGBA", (1024, 1024, 4)),
        ("RGB", (2048, 2048, 3)),
        ("RGBA", (2048, 2048, 4)),
        ("RGB", (4096, 4096, 3)),
        ("RGBA", (4096, 4096, 4)),
        ("RGB", (1027, 2049, 3)),
        ("RGB", (1537, 2049, 3)),
        ("RGBA", (1027, 2049, 4)),
        ("RGBA", (6, 4096, 4)),
        ("L", (2, 65534)),
        ("RGBA", (2, 16384, 4)),
    ],
)
def test_uncompressed_png_large_odd_and_fallback_shapes(mode, shape):
    import numpy as np

    from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed

    raw_bytes = np.random.default_rng(7).bytes(math.prod(shape))
    array = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape)
    image = Image.fromarray(array, mode=mode)
    data = bytes(encode_png_uncompressed(image))
    with Image.open(io.BytesIO(data)) as png:
        png.verify()
    decoded = Image.open(io.BytesIO(data))
    decoded.load()
    assert decoded.mode == mode and decoded.size == image.size
    assert np.array_equal(np.asarray(decoded), array)
