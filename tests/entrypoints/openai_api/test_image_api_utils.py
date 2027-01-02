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
    encode_image_base64,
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


def test_common_requirements_pin_pybase64_floor() -> None:
    from pathlib import Path

    from packaging.requirements import Requirement

    requirements_path = Path(__file__).resolve().parents[3] / "requirements" / "common.txt"
    requirements = [
        Requirement(line)
        for raw_line in requirements_path.read_text(encoding="utf-8").splitlines()
        if (line := raw_line.partition("#")[0].strip())
    ]
    matches = [req for req in requirements if req.name.lower() == "pybase64"]
    assert len(matches) == 1
    assert matches[0].marker is None
    assert str(matches[0].specifier) == ">=1.1.0"


def test_image_base64_helpers_match_stdlib_across_backends(image: Image.Image, monkeypatch: pytest.MonkeyPatch) -> None:
    import pybase64 as pybase64_native
    import pybase64._fallback as pybase64_fallback

    from vllm_omni.entrypoints.openai import image_api_utils

    tagged = image.copy()
    tagged.info["transparency"] = (0, 0, 0)

    outputs_by_backend: list[tuple[str, ...]] = []
    for backend in (pybase64_native, pybase64_fallback):
        monkeypatch.setattr(image_api_utils, "base64", backend)
        chat_fast = encode_image_base64(image, output_compression=100)
        chat_default = encode_image_base64(tagged)
        chat_trns_uncompressed = encode_image_base64(tagged, output_compression=100)
        images_fast = encode_image_base64_with_compression(image, format="png", output_compression=100)
        images_compressed = encode_image_base64_with_compression(image, format="png", output_compression=50)
        images_jpeg = encode_image_base64_with_compression(image, format="jpeg", output_compression=85)

        batch = (
            chat_fast,
            chat_default,
            chat_trns_uncompressed,
            images_fast,
            images_compressed,
            images_jpeg,
        )
        assert chat_fast == images_fast
        for encoded in batch:
            assert isinstance(encoded, str)
            raw = base64.b64decode(encoded, validate=True)
            assert base64.b64encode(raw).decode("ascii") == encoded
        for trns_encoded in (chat_default, chat_trns_uncompressed):
            raw_png = base64.b64decode(trns_encoded, validate=True)
            assert b"tRNS" in raw_png
            with Image.open(io.BytesIO(raw_png)) as decoded:
                assert decoded.tobytes() == image.tobytes()
        outputs_by_backend.append(batch)

    assert outputs_by_backend[0] == outputs_by_backend[1]


def test_image_base64_helpers_avoid_intermediate_bytes_copy() -> None:
    import json
    import os
    import subprocess
    import sys
    import tracemalloc
    from pathlib import Path

    parent_was_tracing = tracemalloc.is_tracing()
    child_code = """
import base64, gc, importlib.util, json, pathlib, sys, tracemalloc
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
array = np.random.default_rng(42).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
img = Image.fromarray(array, mode="RGB")
tagged = img.copy()
tagged.info["transparency"] = (0, 0, 0)

_ = mod.encode_image_base64(img, output_compression=100)
_ = mod.encode_image_base64(tagged, output_compression=100)
_ = mod.encode_image_base64_with_compression(img, format="png", output_compression=100)

cases = {
    "chat_uncompressed": lambda: mod.encode_image_base64(img, output_compression=100),
    "chat_pillow_buffer": lambda: mod.encode_image_base64(tagged, output_compression=100),
    "images_uncompressed": lambda: mod.encode_image_base64_with_compression(
        img, format="png", output_compression=100
    ),
}
metrics = {}
for name, fn in cases.items():
    gc.collect()
    tracemalloc.start()
    try:
        encoded = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    png_bytes = base64.b64decode(encoded, validate=True)
    assert base64.b64encode(png_bytes).decode("ascii") == encoded
    metrics[name] = {"peak_bytes": peak_bytes, "png_bytes": len(png_bytes)}
    del encoded, png_bytes

print(
    json.dumps(
        {
            "c_ext_active": "C extension active" in pybase64.get_version(),
            "metrics": metrics,
        }
    )
)
"""
    env = os.environ.copy()
    env.pop("PYTHONTRACEMALLOC", None)
    repo_root = str(Path(__file__).resolve().parents[3])
    completed = subprocess.run(
        [sys.executable, "-c", child_code, repo_root],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert tracemalloc.is_tracing() == parent_was_tracing
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    if payload["c_ext_active"]:
        for name, item in payload["metrics"].items():
            factor = 3.0 if name == "chat_pillow_buffer" else 2.5
            limit_bytes = int(item["png_bytes"] * factor)
            assert item["peak_bytes"] < limit_bytes, (
                f"{name}: expected peak allocation < {limit_bytes} B, got {item['peak_bytes']} B"
            )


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
