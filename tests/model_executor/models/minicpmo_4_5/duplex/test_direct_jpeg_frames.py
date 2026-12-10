# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Direct camera JPEG decode matches the PIL path and falls back safely."""

import base64
import io

import pytest
from PIL import Image

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _payload(*frames: str) -> dict[str, object]:
    return {"video_frames": list(frames)}


def _rgb_bytes(image: Image.Image) -> bytes:
    return image.convert("RGB").tobytes()


def test_direct_jpeg_matches_pil_path():
    source = Image.new("RGB", (48, 32))
    pixels = source.load()
    for x in range(48):
        for y in range(32):
            pixels[x, y] = (x * 5 % 256, y * 7 % 256, (x + y) * 3 % 256)
    frame = _b64(source)

    expected = MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload(_payload(frame))
    actual = MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload_direct(_payload(frame))

    assert actual is not None
    assert len(actual) == len(expected) == 1
    assert _rgb_bytes(actual[0]) == _rgb_bytes(expected[0])


def test_direct_jpeg_declines_png_so_the_caller_falls_back():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buffer, format="PNG")
    png = base64.b64encode(buffer.getvalue()).decode("ascii")

    assert MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload_direct(_payload(png)) is None
    # The fallback path still decodes it.
    fallback = MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload(_payload(png))
    assert len(fallback) == 1
    assert fallback[0].mode == "RGB"


def test_direct_jpeg_declines_rotated_exif():
    source = Image.new("RGB", (24, 24), (1, 2, 3))
    exif = source.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    source.save(buffer, format="JPEG", exif=exif)
    rotated = base64.b64encode(buffer.getvalue()).decode("ascii")

    assert MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload_direct(_payload(rotated)) is None


def test_direct_jpeg_handles_empty_payload():
    assert MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload_direct({"video_frames": []}) == []
    assert MiniCPMO45Stage0DuplexRuntime._decode_video_frames_payload_direct({}) == []
