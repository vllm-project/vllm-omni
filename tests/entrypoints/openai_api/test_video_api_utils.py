# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for OpenAI-compatible video API encoding helpers."""

import base64
import shutil
import threading
from io import BytesIO
from typing import Any

import av
import httpx
import numpy as np
import pytest
import torch
from PIL import Image
from vllm import envs

from vllm_omni.diffusion.postprocess import rife_interpolator
from vllm_omni.diffusion.utils import media_utils
from vllm_omni.entrypoints.openai import media_input, video_api_utils
from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _png_bytes(size: tuple[int, int] = (2, 1)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color=(12, 34, 56)).save(buffer, format="PNG")
    return buffer.getvalue()


class _ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.started = False

    async def __aiter__(self):
        self.started = True
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        pass


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.parametrize("enable_borrowed_frames", [False, True])
def test_encode_video_bytes_selects_portable_ffmpeg_default(enable_borrowed_frames) -> None:
    encoded = video_api_utils._encode_video_bytes(
        np.zeros((2, 16, 16, 3), dtype=np.uint8),
        fps=12,
        backend="ffmpeg",
        enable_borrowed_frames=enable_borrowed_frames,
        video_codec_options={"preset": "ultrafast", "threads": "1"},
    )

    with av.open(BytesIO(encoded)) as container:
        assert len(list(container.decode(video=0))) == 2


def _install_http_transport(monkeypatch, handler, client_kwargs):
    async_client = httpx.AsyncClient

    def _client_factory(*args, **kwargs):
        client_kwargs.append(kwargs.copy())
        return async_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(video_api_utils.httpx, "AsyncClient", _client_factory)


def test_media_input_limits_follow_vllm_configuration():
    general_limit = media_input._general_limit_bytes(envs.VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB)

    assert media_input.MAX_IMAGE_INPUT_BYTES == general_limit
    assert media_input.MAX_VIDEO_INPUT_BYTES == general_limit
    assert media_input.MAX_AUDIO_INPUT_BYTES == media_input._audio_limit_bytes(
        envs.VLLM_MAX_AUDIO_CLIP_FILESIZE_MB, general_limit
    )


@pytest.mark.parametrize("megabytes", [0, -1])
def test_non_positive_media_limit_disables_the_limit(megabytes):
    assert media_input._general_limit_bytes(megabytes) is None


def test_audio_uses_the_stricter_limit_when_the_general_limit_is_enabled():
    mebibyte = 1024 * 1024
    assert media_input._audio_limit_bytes(25, mebibyte) == mebibyte
    assert media_input._audio_limit_bytes(1, 25 * mebibyte) == mebibyte
    assert media_input._audio_limit_bytes(25, None) == 25 * mebibyte
    assert media_input._audio_limit_bytes(-1, None) == 0


@pytest.mark.asyncio
async def test_decode_image_url_follows_redirects_when_allowed(monkeypatch):
    requested_paths = []
    client_kwargs: list[dict[str, object]] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/redirect.png":
            return httpx.Response(302, headers={"location": "/image.png"})
        return httpx.Response(200, content=_png_bytes(), headers={"content-type": "image/png"})

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    _install_http_transport(monkeypatch, _handler, client_kwargs)

    image = await video_api_utils.decode_image_url("https://93.184.216.34/redirect.png")

    assert image.size == (2, 1)
    assert image.mode == "RGB"
    assert requested_paths == ["/redirect.png", "/image.png"]
    assert len(client_kwargs) == 1
    assert client_kwargs[0]["timeout"] == 60
    assert client_kwargs[0]["follow_redirects"] is False
    assert client_kwargs[0]["trust_env"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_enabled", [True, False], ids=["bounded", "unbounded"])
async def test_decode_image_url_does_not_read_redirect_response_body(monkeypatch, limit_enabled):
    image_bytes = _png_bytes()
    redirect_stream = _ChunkedStream([b"not-a-gzip-body"])

    def _handler(request):
        if request.url.path == "/redirect.png":
            return httpx.Response(
                302,
                headers={
                    "location": "/image.png",
                    "content-encoding": "gzip",
                    "content-length": str(len(image_bytes) + 1),
                },
                stream=redirect_stream,
            )
        return httpx.Response(200, content=image_bytes, headers={"content-type": "image/png"})

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", len(image_bytes) if limit_enabled else None)
    _install_http_transport(monkeypatch, _handler, [])

    image = await video_api_utils.decode_image_url("https://93.184.216.34/redirect.png")

    assert image.size == (2, 1)
    assert not redirect_stream.started


@pytest.mark.asyncio
async def test_decode_image_url_rejects_redirects_when_disabled(monkeypatch):
    requested_paths = []
    client_kwargs: list[dict[str, object]] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        return httpx.Response(302, headers={"location": "/image.png"})

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", False)
    _install_http_transport(monkeypatch, _handler, client_kwargs)

    with pytest.raises(InvalidInputReferenceError, match="redirect.*VLLM_MEDIA_URL_ALLOW_REDIRECTS"):
        await video_api_utils.decode_image_url("https://93.184.216.34/redirect.png")

    assert requested_paths == ["/redirect.png"]
    assert len(client_kwargs) == 1
    assert client_kwargs[0]["timeout"] == 60
    assert client_kwargs[0]["follow_redirects"] is False
    assert client_kwargs[0]["trust_env"] is False


@pytest.mark.asyncio
async def test_decode_image_url_reports_http_status(monkeypatch):
    client_kwargs: list[dict[str, object]] = []

    def _handler(request):
        return httpx.Response(404)

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    _install_http_transport(monkeypatch, _handler, client_kwargs)

    with pytest.raises(InvalidInputReferenceError, match="server returned HTTP 404"):
        await video_api_utils.decode_image_url("https://93.184.216.34/missing.png")


@pytest.mark.asyncio
async def test_decode_image_url_reports_connection_failure(monkeypatch):
    client_kwargs: list[dict[str, object]] = []

    def _handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    _install_http_transport(monkeypatch, _handler, client_kwargs)

    with pytest.raises(InvalidInputReferenceError, match="failed to download image"):
        await video_api_utils.decode_image_url("https://93.184.216.34/unreachable.png")


@pytest.mark.asyncio
async def test_decode_image_url_rejects_declared_response_size_before_read(monkeypatch):
    stream = _ChunkedStream([b"too large"])

    def _handler(request):
        return httpx.Response(200, headers={"content-length": "5"}, stream=stream)

    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", 4)
    _install_http_transport(monkeypatch, _handler, [])

    with pytest.raises(InvalidInputReferenceError, match="exceeds"):
        await video_api_utils.decode_image_url("https://93.184.216.34/large.png")

    assert not stream.started


@pytest.mark.asyncio
async def test_decode_image_url_rejects_chunked_response_after_limit(monkeypatch):
    stream = _ChunkedStream([b"1234", b"5"])

    def _handler(request):
        return httpx.Response(200, stream=stream)

    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", 4)
    _install_http_transport(monkeypatch, _handler, [])

    with pytest.raises(InvalidInputReferenceError, match="exceeds"):
        await video_api_utils.decode_image_url("https://93.184.216.34/stream.png")

    assert stream.started


@pytest.mark.asyncio
async def test_decode_image_url_reads_bounded_chunked_image(monkeypatch):
    image_bytes = _png_bytes()
    stream = _ChunkedStream([image_bytes[:3], image_bytes[3:]])

    def _handler(request):
        return httpx.Response(200, stream=stream)

    _install_http_transport(monkeypatch, _handler, [])

    image = await video_api_utils.decode_image_url("https://93.184.216.34/stream.png")

    assert image.size == (2, 1)
    assert stream.started


@pytest.mark.asyncio
async def test_decode_image_url_allows_disabled_size_limit(monkeypatch):
    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", None)
    _install_http_transport(
        monkeypatch,
        lambda request: httpx.Response(200, content=_png_bytes(), headers={"content-type": "image/png"}),
        [],
    )

    image = await video_api_utils.decode_image_url("https://93.184.216.34/unlimited.png")

    assert image.size == (2, 1)


@pytest.mark.asyncio
async def test_decode_image_url_rejects_compressed_response_before_read(monkeypatch):
    stream = _ChunkedStream([_png_bytes()])

    def _handler(request):
        return httpx.Response(200, headers={"content-encoding": "gzip"}, stream=stream)

    _install_http_transport(monkeypatch, _handler, [])

    with pytest.raises(InvalidInputReferenceError, match="compressed responses"):
        await video_api_utils.decode_image_url("https://93.184.216.34/compressed.png")

    assert not stream.started


@pytest.mark.asyncio
async def test_decode_video_url_rejects_declared_response_size_before_tempfile(monkeypatch):
    stream = _ChunkedStream([b"too large"])

    def _handler(request):
        return httpx.Response(200, headers={"content-length": "5"}, stream=stream)

    monkeypatch.setattr(video_api_utils, "MAX_VIDEO_INPUT_BYTES", 4)
    _install_http_transport(monkeypatch, _handler, [])

    with pytest.raises(InvalidInputReferenceError, match="exceeds"):
        await video_api_utils.decode_video_url("https://93.184.216.34/large.mp4")

    assert not stream.started


@pytest.mark.asyncio
async def test_decode_image_url_keeps_data_urls_local(monkeypatch):
    def _unexpected_http_client(*args, **kwargs):
        pytest.fail("data URLs must not create an HTTP client")

    monkeypatch.setattr(video_api_utils.httpx, "AsyncClient", _unexpected_http_client)
    encoded_image = base64.b64encode(_png_bytes()).decode()

    image = await video_api_utils.decode_image_url(f"data:image/png;base64,{encoded_image}")

    assert image.size == (2, 1)
    assert image.mode == "RGB"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decode", "mime"),
    [
        (video_api_utils.decode_image_url, "image/png"),
        (video_api_utils.decode_video_url, "video/mp4"),
        (video_api_utils.decode_audio_url, "audio/wav"),
    ],
    ids=["image", "video", "audio"],
)
@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        ("", "missing ',' separator"),
        (",", "data is empty"),
        (",not-base64!", "not valid base64"),
    ],
    ids=["missing-separator", "empty-payload", "invalid-base64"],
)
async def test_rejects_malformed_media_data_url(decode, mime, suffix, message):
    with pytest.raises(InvalidInputReferenceError, match=message):
        await decode(f"data:{mime};base64{suffix}")


@pytest.mark.asyncio
@pytest.mark.parametrize("mime", ["image/png", "image"])
async def test_decode_image_url_accepts_image_media_types(mime):
    encoded_image = base64.b64encode(_png_bytes()).decode()

    image = await video_api_utils.decode_image_url(f"data:{mime};base64,{encoded_image}")

    assert image.size == (2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decode", "mime", "field", "media_type"),
    [
        (video_api_utils.decode_image_url, "imagex/png", "image_reference.image_url", "image"),
        (video_api_utils.decode_image_url, "image/", "image_reference.image_url", "image"),
        (video_api_utils.decode_video_url, "videox/mp4", "video_reference.video_url", "video"),
        (video_api_utils.decode_audio_url, "audiox/wav", "audio_reference.audio_url", "audio"),
    ],
)
async def test_rejects_media_data_url_with_other_media_type(decode, mime, field, media_type):
    encoded_image = base64.b64encode(_png_bytes()).decode()

    with pytest.raises(InvalidInputReferenceError) as exc_info:
        await decode(f"data:{mime};base64,{encoded_image}")

    assert str(exc_info.value) == f"Invalid {field}: data URL media type must be {media_type}/*."


def test_decode_base64_image_rejects_oversized_data_url_before_decode(monkeypatch):
    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", 4)
    encoded = base64.b64encode(b"12345").decode()

    with pytest.raises(InvalidInputReferenceError, match="exceeds"):
        video_api_utils._decode_base64_image(
            f"data:image/png;base64,{encoded}",
            source="image_reference.image_url",
        )


def test_decode_base64_image_allows_disabled_size_limit(monkeypatch):
    monkeypatch.setattr(video_api_utils, "MAX_IMAGE_INPUT_BYTES", None)
    encoded = base64.b64encode(_png_bytes()).decode()

    image = video_api_utils._decode_base64_image(
        f"data:image/png;base64,{encoded}",
        source="image_reference.image_url",
    )
    assert image.size == (2, 1)


def test_decode_base64_image_accepts_raw_base64():
    encoded = base64.b64encode(_png_bytes()).decode()

    image = video_api_utils._decode_base64_image(encoded, source="image_reference.image_url")

    assert image.size == (2, 1)


def test_decode_base64_image_rejects_empty_reference():
    with pytest.raises(InvalidInputReferenceError, match="image data is empty"):
        video_api_utils._decode_base64_image("", source="image_reference.image_url")


def test_decode_base64_video_rejects_oversized_data_url_before_decode(monkeypatch):
    monkeypatch.setattr(video_api_utils, "MAX_VIDEO_INPUT_BYTES", 4)
    encoded = base64.b64encode(b"12345").decode()

    with pytest.raises(InvalidInputReferenceError, match="exceeds"):
        video_api_utils._decode_base64_video(
            f"data:video/mp4;base64,{encoded}",
            source="video_reference.video_url",
        )


def test_decode_base64_video_rejects_oversized_raw_base64_before_decode(monkeypatch):
    monkeypatch.setattr(video_api_utils, "MAX_VIDEO_INPUT_BYTES", 4)
    encoded = base64.b64encode(b"12345").decode()

    with pytest.raises(InvalidInputReferenceError, match="exceeds"):
        video_api_utils._decode_base64_video(encoded, source="video_reference.video_url")


def test_decode_image_bytes_rejects_image_over_pixel_limit_before_conversion(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 100)

    def _unexpected_convert(*args, **kwargs):
        pytest.fail("over-limit images must be rejected before conversion")

    monkeypatch.setattr(Image.Image, "convert", _unexpected_convert)

    with pytest.raises(
        InvalidInputReferenceError,
        match=r"Image dimensions 20x20 \(400 pixels\) exceed the maximum of 100 pixels",
    ):
        video_api_utils._decode_image_bytes(_png_bytes((20, 20)), source="image reference")


def test_decode_image_bytes_maps_pillow_pixel_limit_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)

    with pytest.raises(InvalidInputReferenceError, match="decoder pixel limit") as exc_info:
        video_api_utils._decode_image_bytes(_png_bytes((20, 20)), source="image reference")

    assert isinstance(exc_info.value.__cause__, Image.DecompressionBombError)


@pytest.mark.parametrize("max_pixels", [0, 400])
def test_decode_image_bytes_allows_disabled_or_inclusive_pixel_limit(monkeypatch, max_pixels):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", max_pixels)

    image = video_api_utils._decode_image_bytes(_png_bytes((20, 20)), source="image reference")

    assert image.size == (20, 20)
    assert image.mode == "RGB"


@pytest.mark.asyncio
async def test_decode_input_reference_preserves_image_pixel_limit_error(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 100)

    with pytest.raises(InvalidInputReferenceError, match="VLLM_MAX_IMAGE_PIXELS"):
        await video_api_utils.decode_input_reference(
            image_reference=None,
            video_reference=None,
            input_reference_bytes=_png_bytes((20, 20)),
        )


def _install_fake_video_mux(monkeypatch, mux_calls):
    def _fake_mux_video_audio_bytes(frames, audio, fps, audio_sample_rate, video_codec_options=None, backend="pyav"):
        mux_calls.append(
            {
                "frames": frames,
                "audio": audio,
                "fps": fps,
                "audio_sample_rate": audio_sample_rate,
                "video_codec_options": video_codec_options,
                "backend": backend,
            }
        )
        return b"fake-video"

    monkeypatch.setattr(
        "vllm_omni.diffusion.utils.media_utils.mux_video_audio_bytes",
        _fake_mux_video_audio_bytes,
    )


def test_encode_video_bytes_exports_frames_without_interpolation(monkeypatch):
    mux_calls: list[dict[str, Any]] = []
    _install_fake_video_mux(monkeypatch, mux_calls)

    frames = [np.full((2, 2, 3), fill_value=i / 5, dtype=np.float32) for i in range(5)]
    video_bytes = video_api_utils._encode_video_bytes(
        frames,
        fps=8,
    )

    assert video_bytes == b"fake-video"
    assert mux_calls[0]["frames"].shape == (5, 2, 2, 3)
    assert mux_calls[0]["frames"].dtype == np.uint8
    assert mux_calls[0]["fps"] == 8.0
    assert mux_calls[0]["audio"] is None
    assert mux_calls[0]["backend"] == "pyav"


def test_float_frames_are_converted_without_stacking_full_video(monkeypatch):
    frame = np.array(
        [
            [[0.0, 0.5, 1.0, 0.2], [1.5, -0.5, 0.5, 0.8]],
        ],
        dtype=np.float32,
    )
    original = frame.copy()

    def fail_stack(*args, **kwargs):
        raise AssertionError("float video conversion must not stack all frames")

    monkeypatch.setattr(video_api_utils.np, "stack", fail_stack)

    frames = video_api_utils._coerce_video_to_uint8_frames([frame, frame])

    expected = np.array([[[128, 191, 255], [255, 64, 191]]], dtype=np.uint8)
    assert frames.flags.c_contiguous
    np.testing.assert_array_equal(frames, np.array([expected, expected]))
    np.testing.assert_array_equal(frame, original)


def test_two_dimensional_width_four_frames_are_not_treated_as_rgba():
    frame = np.arange(8, dtype=np.float32).reshape(2, 4) / 8

    frames = video_api_utils._coerce_video_to_uint8_frames([frame, frame])

    expected = np.rint(frame * 255).astype(np.uint8)
    assert frames.shape == (2, 2, 4)
    np.testing.assert_array_equal(frames, np.stack([expected, expected]))


def test_mixed_float_dtypes_preserve_stacked_rounding_semantics():
    frames = [
        np.full((1, 1, 3), 0.1, dtype=np.float16),
        np.full((1, 1, 3), 0.2, dtype=np.float32),
    ]
    stacked = np.stack(frames)
    expected = np.rint(np.clip(stacked, 0.0, 1.0) * 255.0).astype(np.uint8)

    actual = video_api_utils._coerce_video_to_uint8_frames(frames)

    assert expected[0, 0, 0, 0] == 25
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("frame_count", [3, 4])
def test_channel_last_video_tensor_preserves_channel_sized_frame_count(frame_count):
    video = torch.arange(frame_count * 2 * 5 * 3, dtype=torch.uint8).reshape(frame_count, 2, 5, 3)

    frames = video_api_utils._coerce_video_to_uint8_frames(video)

    assert frames.shape == (frame_count, 2, 5, 3)
    np.testing.assert_array_equal(frames, video.numpy())


def test_channel_first_video_tensor_is_converted_to_channel_last():
    video = torch.arange(3 * 5 * 2 * 6, dtype=torch.uint8).reshape(3, 5, 2, 6)

    frames = video_api_utils._coerce_video_to_uint8_frames(video)

    assert frames.shape == (5, 2, 6, 3)
    np.testing.assert_array_equal(frames, video.permute(1, 2, 3, 0).numpy())


@pytest.mark.parametrize("as_torch", [False, True], ids=["numpy", "torch"])
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("layout", ["chw", "hwc", "ambiguous"])
def test_single_frame_encoder_input(as_torch, channels, layout):
    height = 4 if layout == "ambiguous" else 12
    hwc = np.arange(height * 16 * channels).astype(np.uint8).reshape(height, 16, channels)
    frame = hwc.transpose(2, 0, 1).copy() if layout == "chw" else hwc
    video = torch.from_numpy(frame) if as_torch else frame

    frames = video_api_utils._coerce_video_to_uint8_frames(video)

    assert frames.shape == (1, height, 16, 3)
    np.testing.assert_array_equal(frames[0], hwc[..., :3])


def test_bfloat16_frame_list_coerces_and_matches_float32():
    bf16_frames = [
        torch.zeros((8, 8, 3), dtype=torch.bfloat16),
        torch.ones((8, 8, 3), dtype=torch.bfloat16),
    ]

    coerced = video_api_utils._coerce_video_to_frames(bf16_frames)
    assert len(coerced) == 2
    assert all(frame.dtype == np.float32 and frame.shape == (8, 8, 3) for frame in coerced)
    np.testing.assert_array_equal(coerced[0], np.zeros((8, 8, 3), dtype=np.float32))
    np.testing.assert_array_equal(coerced[1], np.ones((8, 8, 3), dtype=np.float32))

    uint8_frames = video_api_utils._coerce_video_to_uint8_frames(bf16_frames)
    assert uint8_frames.dtype == np.uint8
    assert uint8_frames.shape == (2, 8, 8, 3)
    np.testing.assert_array_equal(uint8_frames[0], np.zeros((8, 8, 3), dtype=np.uint8))
    np.testing.assert_array_equal(uint8_frames[1], np.full((8, 8, 3), 255, dtype=np.uint8))


def test_bfloat16_signed_channel_first_frame_list_matches_float32():
    signed_frame = torch.tensor(
        [[[-1.0, 0.0], [0.5, 1.0]]] * 3,
        dtype=torch.bfloat16,
    )
    bf16_frames = [signed_frame]
    fp32_frames = [signed_frame.float()]

    coerced_bf16 = video_api_utils._coerce_video_to_frames(bf16_frames)
    coerced_fp32 = video_api_utils._coerce_video_to_frames(fp32_frames)

    assert coerced_bf16[0].dtype == np.float32
    assert coerced_bf16[0].shape == (2, 2, 3)
    np.testing.assert_allclose(coerced_bf16[0], coerced_fp32[0])

    uint8_frame = torch.full((4, 4, 3), 128, dtype=torch.uint8)
    coerced_uint8 = video_api_utils._coerce_video_to_frames([uint8_frame])
    assert coerced_uint8[0].dtype == np.uint8
    np.testing.assert_array_equal(coerced_uint8[0], uint8_frame.numpy())

    for torch_dtype, np_dtype in ((torch.float16, np.float16), (torch.float64, np.float64)):
        native_frame = torch.zeros((4, 4, 3), dtype=torch_dtype)
        coerced_native = video_api_utils._coerce_video_to_frames([native_frame])
        assert coerced_native[0].dtype == np_dtype
        assert np.shares_memory(coerced_native[0], native_frame.numpy())


def test_contiguous_uint8_video_reaches_mux_without_conversion(monkeypatch):
    video = np.arange(2 * 4 * 5 * 3, dtype=np.uint8).reshape(2, 4, 5, 3)

    def fail_prepare(*args, **kwargs):
        raise AssertionError("ready-to-encode uint8 video must not be normalized")

    monkeypatch.setattr(video_api_utils, "_prepare_video_frames", fail_prepare)

    frames = video_api_utils._coerce_video_to_uint8_frames(video)

    assert frames is video


def test_channel_first_video_tensor_uses_direct_planar_mux(monkeypatch):
    calls = []

    def fake_planar_mux(frames, width, height, audio_waveform, **kwargs):
        calls.append((list(frames), width, height, audio_waveform, kwargs))
        return b"planar-video"

    def fail_compat_mux(*args, **kwargs):
        raise AssertionError("CFHW-backed FHWC frames should use the planar path")

    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", fake_planar_mux)
    monkeypatch.setattr(media_utils, "mux_video_audio_bytes", fail_compat_mux)

    video = torch.linspace(-1, 1, 3 * 2 * 4 * 6, dtype=torch.float32).reshape(3, 2, 4, 6)
    encoded = video_api_utils._encode_video_bytes(
        video,
        fps=12,
    )

    assert encoded == b"planar-video"
    assert len(calls) == 1
    frames, width, height, audio, options = calls[0]
    assert (len(frames), width, height) == (2, 6, 4)
    assert all(frame.format.name == "gbrp" for frame in frames)
    assert audio is None
    assert options["fps"] == 12.0


def test_planar_converter_serial_and_parallel_outputs_match():
    frames = [np.full((2, 3, 3), fill_value=value / 10, dtype=np.float32) for value in (1, 4, 7)]

    serial_converter = video_api_utils._PlanarFrameConverter(max_workers=1)
    parallel_converter = video_api_utils._PlanarFrameConverter(max_workers=2)
    try:
        serial = [
            frame.to_ndarray(format="rgb24") for frame in serial_converter.iter_frames(frames, np.dtype(np.float32))
        ]
        parallel = [
            frame.to_ndarray(format="rgb24") for frame in parallel_converter.iter_frames(frames, np.dtype(np.float32))
        ]
    finally:
        serial_converter.shutdown()
        parallel_converter.shutdown()

    np.testing.assert_array_equal(np.stack(serial), np.stack(parallel))


def test_planar_converter_preserves_fifo_order_and_bounds_pending_futures(monkeypatch):
    converter = video_api_utils._PlanarFrameConverter(max_workers=2)
    started = threading.Event()
    release = threading.Event()
    four_submitted = threading.Event()
    outstanding = 0
    peak_outstanding = 0
    lock = threading.Lock()
    real_submit = converter._executor.submit

    def fake_build(frame, _common_dtype):
        started.set()
        release.wait(timeout=2)
        return int(frame[0, 0, 0])

    def submit(*args, **kwargs):
        nonlocal outstanding, peak_outstanding
        with lock:
            outstanding += 1
            peak_outstanding = max(peak_outstanding, outstanding)
            if peak_outstanding >= 4:
                four_submitted.set()
        future = real_submit(*args, **kwargs)

        def done(_future):
            nonlocal outstanding
            with lock:
                outstanding -= 1

        future.add_done_callback(done)
        return future

    monkeypatch.setattr(converter, "_build_frame", fake_build)
    monkeypatch.setattr(converter._executor, "submit", submit)
    frames = [np.full((1, 1, 3), value, dtype=np.uint8) for value in range(8)]
    result: list[int] = []
    iterator = converter.iter_frames(frames, np.dtype(np.uint8))
    consumer = threading.Thread(target=lambda: result.extend(iterator))
    consumer.start()
    try:
        assert started.wait(timeout=2)
        assert four_submitted.wait(timeout=2)
        release.set()
        consumer.join(timeout=2)
        assert not consumer.is_alive()
    finally:
        release.set()
        iterator.close()
        converter.shutdown()

    assert result == list(range(8))
    assert peak_outstanding <= 4


def test_planar_converter_reuses_executor_and_shutdowns_after_cancel():
    converter = video_api_utils._PlanarFrameConverter(max_workers=2)
    executor = converter._executor
    frames = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(4)]
    try:
        list(converter.iter_frames(frames, np.dtype(np.uint8)))
        iterator = converter.iter_frames(frames, np.dtype(np.uint8))
        next(iterator)
        iterator.close()
        assert converter._executor is executor
    finally:
        converter.shutdown()

    assert executor._shutdown


@pytest.mark.parametrize(
    ("video", "expected_path", "expected_reason", "expected_mux"),
    [
        (
            np.transpose(np.zeros((3, 2, 4, 4), dtype=np.float32), (1, 2, 3, 0)),
            "direct_planar",
            None,
            "direct",
        ),
        (
            np.zeros((2, 4, 6, 3), dtype=np.float32),
            "legacy_fallback",
            "non_contiguous_rgb_planes",
            "legacy",
        ),
    ],
    ids=["automatic-direct", "interleaved-legacy-fallback"],
)
def test_audio_sample_rate_defaults_and_path_log(monkeypatch, video, expected_path, expected_reason, expected_mux):
    mux_calls = []
    path_logs = []
    default_rate_logs = []
    monkeypatch.setattr(
        video_api_utils.logger,
        "info",
        lambda message, *args, **kwargs: path_logs.append(message % args),
    )
    monkeypatch.setattr(
        video_api_utils.logger,
        "info_once",
        lambda message, *args, **kwargs: default_rate_logs.append(message % args),
    )

    def fake_planar_mux(frames, width, height, audio_waveform, **kwargs):
        mux_calls.append({"kind": "direct", "audio_sample_rate": kwargs["audio_sample_rate"]})
        return b"planar-video"

    def fake_compat_mux(frames, audio, **kwargs):
        mux_calls.append({"kind": "legacy", "audio_sample_rate": kwargs["audio_sample_rate"]})
        return b"legacy-video"

    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", fake_planar_mux)
    monkeypatch.setattr(media_utils, "mux_video_audio_bytes", fake_compat_mux)

    encoded = video_api_utils._encode_video_bytes(
        video,
        fps=12,
        audio=np.zeros((1, 8), dtype=np.float32),
    )

    assert encoded == (b"planar-video" if expected_mux == "direct" else b"legacy-video")
    assert mux_calls == [{"kind": expected_mux, "audio_sample_rate": 24000}]
    assert len(default_rate_logs) == 1
    assert "default sample rate of 24000 Hz" in default_rate_logs[0]
    assert len(path_logs) == 1
    assert f"selected_path={expected_path}" in path_logs[0]
    if expected_reason is not None:
        assert f"reason={expected_reason}" in path_logs[0]
    assert "frames=2" in path_logs[0]
    expected_shape = "(4, 4, 3)" if expected_mux == "direct" else "(4, 6, 3)"
    assert f"frame_shape={expected_shape}" in path_logs[0]
    assert "dtype=float32" in path_logs[0]
    assert "fps=12" in path_logs[0]
    assert "audio_present=True" in path_logs[0]
    assert "effective_audio_sample_rate=24000" in path_logs[0]


def test_explicit_audio_sample_rate_bypasses_default_log(monkeypatch):
    log_messages = []
    monkeypatch.setattr(
        video_api_utils.logger,
        "info_once",
        lambda message, *args, **kwargs: log_messages.append(message % args),
    )

    audio = [[0.0, 1.0], [1.0, 0.0]]
    assert video_api_utils._resolve_audio_sample_rate(audio, 32000) == 32000
    assert log_messages == []


def test_video_only_does_not_log_default_audio_sample_rate(monkeypatch):
    log_messages = []
    monkeypatch.setattr(
        video_api_utils.logger,
        "info_once",
        lambda message, *args, **kwargs: log_messages.append(message % args),
    )
    monkeypatch.setattr(
        media_utils,
        "mux_video_audio_bytes",
        lambda frames, audio, **kwargs: b"legacy-video",
    )

    video_api_utils._encode_video_bytes(np.zeros((1, 2, 2, 3), dtype=np.uint8), fps=12)

    assert log_messages == []


def test_planar_mux_accepts_none_rate_and_defaults_audio_to_44100():
    def make_frame():
        return next(
            video_api_utils._iter_planar_video_frames(
                [np.zeros((2, 2, 3), dtype=np.uint8)],
                np.dtype(np.uint8),
            )
        )

    video_only = media_utils.mux_av_video_audio_bytes(
        [make_frame()],
        width=2,
        height=2,
        audio_sample_rate=None,
    )
    with av.open(BytesIO(video_only), mode="r", format="mp4") as container:
        assert not container.streams.audio

    with_audio = media_utils.mux_av_video_audio_bytes(
        [make_frame()],
        width=2,
        height=2,
        audio_waveform=np.zeros((1, 1024), dtype=np.float32),
        audio_sample_rate=None,
    )
    with av.open(BytesIO(with_audio), mode="r", format="mp4") as container:
        assert container.streams.audio[0].rate == 44100


def test_interleaved_video_uses_legacy_fallback_automatically(monkeypatch):
    calls = []
    path_logs = []
    coerce_calls = []

    real_coerce_video_to_frames = video_api_utils._coerce_video_to_frames

    def count_coerce_video_to_frames(video):
        coerce_calls.append(video)
        return real_coerce_video_to_frames(video)

    def fail_planar_mux(*args, **kwargs):
        raise AssertionError("interleaved FHWC frames must use the legacy path")

    def fake_compat_mux(frames, audio, **kwargs):
        calls.append((frames, audio, kwargs))
        return b"legacy-video"

    monkeypatch.setattr(
        video_api_utils.logger, "info", lambda message, *args, **kwargs: path_logs.append(message % args)
    )
    monkeypatch.setattr(video_api_utils, "_coerce_video_to_frames", count_coerce_video_to_frames)
    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", fail_planar_mux)
    monkeypatch.setattr(media_utils, "mux_video_audio_bytes", fake_compat_mux)

    video = np.zeros((2, 4, 6, 3), dtype=np.float32)
    encoded = video_api_utils._encode_video_bytes(video, fps=12)

    assert encoded == b"legacy-video"
    assert calls[0][0].shape == (2, 4, 6, 3)
    assert calls[0][0].dtype == np.uint8
    assert len(path_logs) == 1
    assert "selected_path=legacy_fallback" in path_logs[0]
    assert "reason=non_contiguous_rgb_planes" in path_logs[0]
    assert "audio_present=False" in path_logs[0]
    assert "effective_audio_sample_rate=None" in path_logs[0]
    assert "effective_frame_conversion_workers=0" in path_logs[0]
    assert len(coerce_calls) == 1


def test_uint8_frames_reach_the_muxer_without_a_float_round_trip():
    """uint8 is the muxer's own dtype, so normalisation must leave it alone.

    MiniMax-H3 quantises on the accelerator to keep the response small across
    its two process hops. Re-normalising to float here would undo that at the
    last step and cost a full-size conversion in each direction.
    """
    video = np.arange(2 * 4 * 5 * 3, dtype=np.uint8).reshape(2, 4, 5, 3)

    frames, frame_shape, common_dtype = video_api_utils._prepare_video_frames(video)

    assert common_dtype == np.dtype(np.uint8)
    assert frame_shape == (4, 5, 3)
    np.testing.assert_array_equal(np.stack(frames), video)


def test_non_uint8_integer_frames_are_still_normalised():
    """Only uint8 is the muxer's dtype; other integer payloads still scale."""
    video = np.full((2, 4, 5, 3), 255, dtype=np.int32)

    frames, _, common_dtype = video_api_utils._prepare_video_frames(video)

    assert np.issubdtype(common_dtype, np.floating)
    np.testing.assert_allclose(frames[0], 1.0)


@pytest.mark.parametrize(
    "video",
    [
        np.array(
            [[[[0, 1, 127], [128, 254, 255]], [[255, 127, 1], [2, 3, 4]]]],
            dtype=np.uint8,
        ),
        np.array(
            [[[[-1.0, -0.5, 0.0], [0.5, 1.0, 2.0]], [[1.5, -2.0, 0.25], [0.75, 0.125, 0.875]]]],
            dtype=np.float32,
        ),
        np.array(
            [[[[-512, -1, 0], [128, 255, 512]], [[1024, -256, 64], [127, 300, -300]]]],
            dtype=np.int16,
        ),
    ],
    ids=["uint8", "float-bounded-and-out-of-range", "signed-int-out-of-range"],
)
def test_prepared_automatic_fallback_preserves_legacy_quantization(monkeypatch, video):
    mux_inputs = []

    def fail_planar_mux(*args, **kwargs):
        raise AssertionError("interleaved frames must use the legacy mux")

    def fake_compat_mux(frames, audio, **kwargs):
        mux_inputs.append(frames.copy())
        return b"legacy-video"

    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", fail_planar_mux)
    monkeypatch.setattr(media_utils, "mux_video_audio_bytes", fake_compat_mux)

    prepared_frames, frame_shape, _ = video_api_utils._prepare_video_frames(video)
    stacked = np.stack([frame[..., :3] for frame in prepared_frames])
    # uint8 frames are the muxer's own dtype and reach it unchanged; everything
    # else is still quantised out of the normalised [0, 1] range.
    reference = stacked if stacked.dtype == np.uint8 else np.rint(np.clip(stacked, 0.0, 1.0) * 255.0).astype(np.uint8)

    assert video_api_utils._encode_video_bytes(video, fps=12) == b"legacy-video"
    assert len(mux_inputs) == 1
    assert mux_inputs[0].dtype == np.uint8
    assert mux_inputs[0].shape == (len(prepared_frames), *frame_shape[:-1], 3)
    np.testing.assert_array_equal(mux_inputs[0], reference)


@pytest.mark.parametrize(
    ("worker_count", "expected_path", "expected_reason"),
    [
        (None, "legacy_fallback", "non_contiguous_rgb_planes"),
        (1, "legacy_fallback", "non_contiguous_rgb_planes"),
        (8, "direct_planar", None),
    ],
)
def test_interleaved_video_routing(monkeypatch, worker_count, expected_path, expected_reason):
    routes = []

    def fake_planar_mux(*args, **kwargs):
        return b"planar-video"

    def fake_compat_mux(frames, audio, **kwargs):
        return b"legacy-video"

    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", fake_planar_mux)
    monkeypatch.setattr(media_utils, "mux_video_audio_bytes", fake_compat_mux)
    monkeypatch.setattr(video_api_utils, "_log_video_encoding_path", lambda **kwargs: routes.append(kwargs))

    converter = None if worker_count is None else video_api_utils._PlanarFrameConverter(max_workers=worker_count)
    try:
        encoded = video_api_utils._encode_video_bytes(
            np.zeros((2, 4, 6, 3), dtype=np.float32),
            fps=12,
            frame_converter=converter,
        )
    finally:
        if converter is not None:
            converter.shutdown()

    assert encoded == (b"planar-video" if expected_path == "direct_planar" else b"legacy-video")
    assert len(routes) == 1
    assert routes[0]["selected_path"] == expected_path
    assert routes[0].get("reason") == expected_reason


@pytest.mark.parametrize(
    ("video", "reason"),
    [
        (np.zeros((2, 4, 6), dtype=np.float32), "unsupported_shape"),
        (np.empty((2, 0, 6, 3), dtype=np.float32), "unsupported_shape"),
        (np.empty((2, 4, 0, 3), dtype=np.float32), "unsupported_shape"),
        (np.zeros((2, 2, 2, 3), dtype=np.complex64), "unsupported_dtype"),
        (np.zeros((2, 2, 2, 3), dtype=object), "unsupported_dtype"),
        (np.zeros((2, 2, 2, 3), dtype="U1"), "unsupported_dtype"),
        (np.zeros((2, 2, 2, 3), dtype="datetime64[D]"), "unsupported_dtype"),
    ],
)
def test_unsupported_direct_capability_uses_legacy_with_reason(monkeypatch, video, reason):
    events = []

    def fake_legacy(*args, **kwargs):
        events.append("legacy")
        return b"legacy-video"

    monkeypatch.setattr(video_api_utils, "_encode_prepared_video_bytes_legacy", fake_legacy)
    monkeypatch.setattr(
        video_api_utils.logger,
        "info",
        lambda message, *args, **kwargs: events.append(message % args),
    )

    assert video_api_utils._encode_video_bytes(video, fps=12) == b"legacy-video"
    assert events[-1] == "legacy"
    assert f"selected_path=legacy_fallback reason={reason}" in events[0]
    assert "frames=" in events[0]
    assert "fps=12" in events[0]
    assert "audio_present=False" in events[0]
    assert "effective_audio_sample_rate=None" in events[0]


def test_non_contiguous_fallback_is_logged_before_legacy_mux(monkeypatch):
    events = []
    video = np.zeros((2, 4, 6, 3), dtype=np.float32)

    def fake_legacy(*args, **kwargs):
        events.append("legacy")
        return b"legacy-video"

    monkeypatch.setattr(video_api_utils, "_encode_prepared_video_bytes_legacy", fake_legacy)
    monkeypatch.setattr(
        video_api_utils.logger,
        "info",
        lambda message, *args, **kwargs: events.append(message % args),
    )

    assert video_api_utils._encode_video_bytes(video, fps=12) == b"legacy-video"
    assert events[0].startswith("Video response encoding route selected: selected_path=legacy_fallback")
    assert events[1] == "legacy"


def test_direct_mux_error_is_propagated_without_legacy_retry(monkeypatch):
    legacy_calls = []

    def fail_direct(*args, **kwargs):
        raise RuntimeError("direct mux failed")

    def fail_legacy(*args, **kwargs):
        legacy_calls.append((args, kwargs))
        raise AssertionError("direct failures must not retry through legacy")

    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", fail_direct)
    monkeypatch.setattr(video_api_utils, "_encode_prepared_video_bytes_legacy", fail_legacy)
    planar = np.transpose(np.zeros((3, 2, 4, 4), dtype=np.float32), (1, 2, 3, 0))

    with pytest.raises(RuntimeError, match="direct mux failed"):
        video_api_utils._encode_video_bytes(planar, fps=12)

    assert legacy_calls == []


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("channels", [3, 4])
def test_planar_frames_decode_with_bounded_rgb_quantization(dtype, channels):
    channel_values = np.array(
        [
            [[-0.1, 0.0, 0.1, 0.5, 0.9, 1.0, 1.1]],
            [[1.0, 0.9, 0.5, 0.1, 0.0, -0.1, 1.1]],
            [[0.25, 0.75, 0.501, 0.499, 0.125, 0.875, 0.5]],
            [[0.2, 0.4, 0.6, 0.8, 1.0, 0.0, 0.5]],
        ],
        dtype=dtype,
    )[:channels]
    fhwc = np.transpose(channel_values[:, None, :, :], (1, 2, 3, 0))
    frames = list(video_api_utils._iter_planar_video_frames(list(fhwc), np.dtype(dtype)))

    decoded = frames[0].to_ndarray(format="rgb24")
    expected = np.rint(np.clip(fhwc[0, ..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    np.testing.assert_array_equal(decoded, expected)


def test_planar_frame_writes_gbr_planes_and_clears_padding():
    width = 17
    planar = np.stack(
        [
            np.full((2, width), 11, dtype=np.uint8),
            np.full((2, width), 22, dtype=np.uint8),
            np.full((2, width), 33, dtype=np.uint8),
        ]
    )
    fhwc = np.transpose(planar[:, None, :, :], (1, 2, 3, 0))

    frame = next(video_api_utils._iter_planar_video_frames(list(fhwc), np.dtype(np.uint8)))

    for plane, expected in zip(frame.planes, (22, 33, 11)):
        plane_data = np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)
        np.testing.assert_array_equal(plane_data[:2, :width], expected)
        np.testing.assert_array_equal(plane_data[:2, width:], 0)
        np.testing.assert_array_equal(plane_data[2:], 0)


def test_planar_bool_frames_match_bounded_compatible_output():
    planar = np.array(
        [
            [[[False, True], [True, False]]],
            [[[True, False], [True, False]]],
            [[[False, False], [True, True]]],
        ],
        dtype=np.bool_,
    )
    direct_video = np.transpose(planar, (1, 2, 3, 0))
    compatible_video = np.ascontiguousarray(direct_video)

    prepared_frames, _, common_dtype = video_api_utils._prepare_video_frames(direct_video)
    direct_frames = list(video_api_utils._iter_planar_video_frames(prepared_frames, common_dtype))
    decoded_direct = np.stack([frame.to_ndarray(format="rgb24") for frame in direct_frames])
    bounded_compatible = video_api_utils._coerce_video_to_uint8_frames(compatible_video)

    np.testing.assert_array_equal(decoded_direct, bounded_compatible)


@pytest.mark.parametrize(
    ("plane_height", "line_size"),
    [(1, 2), (2, 1)],
)
def test_planar_frame_rejects_undersized_plane(monkeypatch, plane_height, line_size):
    class FakePlane:
        height: int
        line_size: int

    plane = FakePlane()
    plane.height = plane_height
    plane.line_size = line_size

    class FakeFrame:
        planes = [plane]

    monkeypatch.setattr(av, "VideoFrame", lambda *args, **kwargs: FakeFrame())
    planar = np.zeros((3, 1, 2, 2), dtype=np.uint8)
    fhwc = np.transpose(planar, (1, 2, 3, 0))

    with pytest.raises(ValueError, match="smaller than"):
        next(video_api_utils._iter_planar_video_frames(list(fhwc), np.dtype(np.uint8)))


def test_unequal_frame_shapes_fail_before_output_allocation(monkeypatch):
    def fail_empty(*args, **kwargs):
        raise AssertionError("output allocation must happen after shape validation")

    monkeypatch.setattr(video_api_utils.np, "empty", fail_empty)

    with pytest.raises(ValueError, match="same shape"):
        video_api_utils._encode_video_bytes(
            [np.zeros((2, 3, 3), dtype=np.float32), np.zeros((3, 3, 3), dtype=np.float32)],
            fps=12,
        )


@pytest.mark.parametrize("with_audio", [False, True])
def test_direct_and_compatible_paths_produce_equivalent_mp4(with_audio):
    rng = np.random.default_rng(7)
    planar = rng.random((3, 3, 32, 32), dtype=np.float32)
    direct_video = np.transpose(planar, (1, 2, 3, 0))
    compatible_video = np.ascontiguousarray(direct_video)
    audio = np.zeros((2, 2400), dtype=np.float32) if with_audio else None

    direct_bytes = video_api_utils._encode_video_bytes(
        direct_video,
        fps=12,
        audio=audio,
        audio_sample_rate=24000,
        video_codec_options={"preset": "ultrafast", "threads": "1"},
    )
    compatible_bytes = video_api_utils._encode_video_bytes(
        compatible_video,
        fps=12,
        audio=audio,
        audio_sample_rate=24000,
        video_codec_options={"preset": "ultrafast", "threads": "1"},
    )

    def decode(mp4_bytes):
        with av.open(BytesIO(mp4_bytes), mode="r", format="mp4") as container:
            stream_types = [stream.type for stream in container.streams]
            video_stream = container.streams.video[0]
            frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video_stream)])
        return stream_types, frames

    direct_streams, direct_frames = decode(direct_bytes)
    compatible_streams, compatible_frames = decode(compatible_bytes)
    assert direct_bytes == compatible_bytes
    assert direct_streams == compatible_streams
    assert ("audio" in direct_streams) is with_audio
    np.testing.assert_array_equal(direct_frames, compatible_frames)


@pytest.mark.parametrize("with_audio", [False, True])
def test_parallel_interleaved_and_legacy_paths_produce_equivalent_mp4(with_audio):
    rng = np.random.default_rng(7)
    video = rng.random((3, 32, 32, 3), dtype=np.float32)
    audio = np.zeros((2, 2400), dtype=np.float32) if with_audio else None
    kwargs = {
        "fps": 12,
        "audio": audio,
        "audio_sample_rate": 24000,
        "video_codec_options": {"preset": "ultrafast", "threads": "1"},
    }

    converter = video_api_utils._PlanarFrameConverter(max_workers=8)
    try:
        parallel_bytes = video_api_utils._encode_video_bytes(
            video,
            **kwargs,
            frame_converter=converter,
        )
    finally:
        converter.shutdown()
    legacy_bytes = video_api_utils._encode_video_bytes_legacy(video, **kwargs)

    assert parallel_bytes == legacy_bytes


def test_mux_closes_container_and_preserves_generator_error(monkeypatch):
    class GeneratorError(RuntimeError):
        pass

    class FakeStream:
        options = None

        def encode(self, frame=None):
            return []

    class FakeContainer:
        def __init__(self):
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self.closed = True
            return False

        def add_stream(self, codec, rate):
            return FakeStream()

        def mux(self, packet):
            pass

    container = FakeContainer()
    monkeypatch.setattr(media_utils.av, "open", lambda *args, **kwargs: container)

    def failing_frames():
        yield object()
        raise GeneratorError("frame generation failed")

    with pytest.raises(GeneratorError, match="frame generation failed"):
        media_utils.mux_av_video_audio_bytes(failing_frames(), width=2, height=2)
    assert container.closed


def test_fragmented_mp4_video_encoder_reuses_single_muxer():
    encoder = video_api_utils.FragmentedMP4VideoEncoder(
        fps=12,
        video_codec_options={"preset": "ultrafast"},
    )
    streamed = encoder.encode([np.zeros((4, 6, 3), dtype=np.float32)])
    muxer = encoder._muxer
    streamed += encoder.encode([np.ones((4, 6, 3), dtype=np.float32)])
    assert encoder._muxer is muxer
    streamed += encoder.close()
    with av.open(BytesIO(streamed)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == (6, 4)
        assert float(stream.average_rate) == 12.0
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(decoded) == 2
    assert decoded[0].mean() < decoded[1].mean()


def test_create_streaming_video_encoder_selects_requested_format():
    assert isinstance(
        video_api_utils.create_streaming_video_encoder(output_format="m4s", fps=12),
        video_api_utils.FragmentedMP4VideoEncoder,
    )


def test_finalize_streaming_mp4_bytes_produces_progressive_mp4():
    """Fragment MP4 chunks are remuxed into decodable progressive MP4 bytes."""
    import numpy as np

    from vllm_omni.diffusion.utils.media_utils import FragmentedMP4Muxer, finalize_streaming_video_bytes

    def _read_mp4_video_info(mp4_bytes: bytes) -> tuple[int, float, float | None, int, int]:
        import io

        import av

        with av.open(io.BytesIO(mp4_bytes), mode="r", format="mp4") as container:
            stream = container.streams.video[0]
            frame_count = sum(1 for _ in container.decode(stream))
            assert stream.average_rate is not None
            fps = float(stream.average_rate)
            duration_sec = None
            if stream.duration is not None:
                assert stream.time_base is not None
                duration_sec = float(stream.duration * stream.time_base)
            return frame_count, fps, duration_sec, stream.width, stream.height

    width = 32
    height = 32
    fps = 16.0
    input_frame_count = 2

    muxer = FragmentedMP4Muxer(width=width, height=height, fps=fps)
    frames = np.zeros((input_frame_count, height, width, 3), dtype=np.uint8)
    streamed = muxer.mux_video_frames(frames) + muxer.close()

    finalized = finalize_streaming_video_bytes(streamed, input_format="m4s", fps=fps)
    assert finalized
    assert finalized != streamed

    streamed_info = _read_mp4_video_info(streamed)
    final_info = _read_mp4_video_info(finalized)
    expected_duration = input_frame_count / fps

    assert streamed_info[0] == input_frame_count
    assert final_info[0] == input_frame_count
    assert streamed_info[1] == pytest.approx(fps)
    assert final_info[1] == pytest.approx(fps)
    assert streamed_info[3:] == (width, height)
    assert final_info[3:] == (width, height)

    assert final_info[2] == pytest.approx(expected_duration, rel=0.05)
    assert streamed_info[2] == pytest.approx(expected_duration, rel=0.05)


@pytest.mark.parametrize(
    ("height", "width", "scale"),
    [
        (32, 32, 1.0),
        (32, 32, 0.5),
        (63, 95, 0.5),  # Padded to 64x96, only the width needs correction.
        (32, 64, 0.75),
        (32, 32, 0.125),  # The coarsest scale would round down to zero.
    ],
)
def test_rife_model_inference_runs_on_dummy_tensors(height, width, scale):
    model = rife_interpolator.Model().eval()
    img0 = torch.rand(1, 3, height, width)
    img1 = torch.rand_like(img0)

    output = model.inference(img0, img1, scale=scale)

    assert output.shape == img0.shape
    assert torch.isfinite(output).all()


def test_frame_interpolator_runs_actual_torch_tensor_path(monkeypatch):
    model = rife_interpolator.Model().eval()
    interpolator = rife_interpolator.FrameInterpolator()
    monkeypatch.setattr(interpolator, "_ensure_model_loaded", lambda preferred_device=None: model)

    video = torch.zeros(1, 3, 2, 32, 32)
    output_video, multiplier = interpolator.interpolate_tensor(video, exp=1, scale=1.0)

    assert multiplier == 2
    assert output_video.shape == (1, 3, 3, 32, 32)
    assert torch.isfinite(output_video).all()


def test_frame_interpolator_uses_platform_device_when_tensor_is_cpu(monkeypatch):
    chosen_devices = []
    model = rife_interpolator.Model().eval()

    def _fake_ensure_model_loaded(*, preferred_device=None):
        chosen_devices.append(preferred_device)
        return model

    interpolator = rife_interpolator.FrameInterpolator()
    monkeypatch.setattr(interpolator, "_ensure_model_loaded", _fake_ensure_model_loaded)
    monkeypatch.setattr(model.flownet, "to", lambda device: model.flownet)
    monkeypatch.setattr(rife_interpolator, "_select_torch_device", lambda: torch.device("cuda"))

    video = torch.zeros(1, 3, 2, 32, 32)
    output_video, multiplier = interpolator.interpolate_tensor(video, exp=1, scale=1.0)

    assert chosen_devices == [torch.device("cuda")]
    assert multiplier == 2
    assert output_video.shape == (1, 3, 3, 32, 32)
