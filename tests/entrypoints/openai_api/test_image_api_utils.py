# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""L1 tests for the image response encoder's compression contract."""

import base64
import io
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64,
    encode_image_base64_with_compression,
    encode_png_uncompressed,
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
        ("RGB", (2048, 2048, 3)),
        ("RGBA", (1536, 1536, 4)),
        ("L", (2900, 3000)),
    ],
)
def test_multi_idat_uncompressed_png_and_base64_roundtrip(mode: str, shape: tuple[int, ...]) -> None:
    """Verify lossless multi-IDAT uncompressed PNG and Base64 parity across modes."""
    import numpy as np

    array = np.random.default_rng(7).integers(0, 256, shape, dtype=np.uint8)
    img = Image.fromarray(array, mode=mode)

    png_bytes = bytes(encode_png_uncompressed(img))
    assert png_bytes.count(b"IDAT") >= 2
    with Image.open(io.BytesIO(png_bytes)) as verified:
        verified.verify()
    with Image.open(io.BytesIO(png_bytes)) as decoded:
        decoded.load()
        assert decoded.mode == mode and decoded.size == img.size
        assert np.array_equal(np.asarray(decoded), array)

    b64_images_api = encode_image_base64_with_compression(img, format="png", output_compression=100)
    b64_chat_api = encode_image_base64(img, output_compression=100)
    assert isinstance(b64_images_api, str) and b64_images_api == b64_chat_api
    assert base64.b64decode(b64_images_api, validate=True) == png_bytes


def test_encode_image_base64_pillow_fallback_preserves_ancillary_chunks(image: Image.Image) -> None:
    """Verify images carrying ancillary metadata stay on the Pillow PNG path."""
    tagged = image.copy()
    tagged.info["transparency"] = (0, 0, 0)
    b64_default = encode_image_base64(tagged)
    b64_uncompressed_with_info = encode_image_base64(tagged, output_compression=100)
    for payload in (b64_default, b64_uncompressed_with_info):
        raw_png = base64.b64decode(payload, validate=True)
        assert b"tRNS" in raw_png
        with Image.open(io.BytesIO(raw_png)) as decoded:
            assert decoded.tobytes() == image.tobytes()


def test_multi_idat_uncompressed_png_peak_allocation_is_bounded() -> None:
    """Measure incremental multi-IDAT PNG and native Base64 peak allocations in a child process."""
    parent_was_tracing = tracemalloc.is_tracing()
    child_code = """
import base64, gc, importlib.util, io, json, pathlib, sys, tracemalloc
import numpy as np
import pybase64
from PIL import Image

repo_root = pathlib.Path(sys.argv[1])
module_path = repo_root / "vllm_omni" / "entrypoints" / "openai" / "image_api_utils.py"
spec = importlib.util.spec_from_file_location("_isolated_image_api_utils", module_path)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

assert not tracemalloc.is_tracing()
height, width = 2048, 2048
array = np.random.default_rng(42).integers(0, 256, (height, width, 3), dtype=np.uint8)
img = Image.fromarray(array, mode="RGB")
scanline_bytes = height * (1 + width * 3)

warmup = mod.encode_image_base64_with_compression(img, format="png", output_compression=100)
assert base64.b64decode(warmup, validate=True).count(b"IDAT") >= 2
del warmup
gc.collect()

tracemalloc.start()
try:
    png_view = mod.encode_png_uncompressed(img)
    assert bytes(png_view[:8]) == b"\\x89PNG\\r\\n\\x1a\\n"
    _, png_peak_bytes = tracemalloc.get_traced_memory()
    del png_view
finally:
    tracemalloc.stop()

gc.collect()
tracemalloc.start()
try:
    encoded = mod.encode_image_base64_with_compression(img, format="png", output_compression=100)
    _, b64_peak_bytes = tracemalloc.get_traced_memory()
finally:
    tracemalloc.stop()

with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as decoded:
    assert np.array_equal(np.asarray(decoded), array)
c_ext_active = "C extension active" in pybase64.get_version()
print(
    json.dumps(
        {
            "png_peak_bytes": png_peak_bytes,
            "b64_peak_bytes": b64_peak_bytes,
            "c_ext_active": c_ext_active,
            "scanline_bytes": scanline_bytes,
        }
    )
)
"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONTRACEMALLOC"}
    existing_py_path = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = os.pathsep.join([p for p in [repo_root, *sys.path, existing_py_path] if p])
    completed = subprocess.run(
        [sys.executable, "-B", "-c", child_code, repo_root],
        check=True,
        capture_output=True,
        text=True,
        env=child_env,
        timeout=60,
    )
    assert tracemalloc.is_tracing() == parent_was_tracing
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    png_peak_bytes = int(payload["png_peak_bytes"])
    b64_peak_bytes = int(payload["b64_peak_bytes"])
    scanline_bytes = int(payload["scanline_bytes"])
    limit_bytes = int(scanline_bytes * 2.6)
    assert png_peak_bytes < limit_bytes, (
        f"Expected bounded PNG peak allocation < {limit_bytes} B, got {png_peak_bytes} B"
    )
    if payload["c_ext_active"]:
        assert b64_peak_bytes < limit_bytes, (
            f"Expected bounded PNG+Base64 peak allocation < {limit_bytes} B, got {b64_peak_bytes} B"
        )


def test_concurrent_multi_idat_base64_encoding() -> None:
    """Verify concurrent multi-IDAT Base64 encodes match serial outputs."""
    import numpy as np

    rng = np.random.default_rng(19)
    images = [Image.fromarray(rng.integers(0, 256, (1600, 1800, 3), dtype=np.uint8), mode="RGB") for _ in range(4)]
    expected = [encode_image_base64_with_compression(img, format="png", output_compression=100) for img in images]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda img: encode_image_base64_with_compression(img, format="png", output_compression=100),
                images,
            )
        )
    assert results == expected
