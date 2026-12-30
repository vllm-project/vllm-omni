# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests verifying VLLM_MEDIA_URL_ALLOW_REDIRECTS across media URL loaders."""

import os
import sys
import types
from io import BytesIO

import httpx
import pytest
from PIL import Image
from vllm import envs

from vllm_omni.entrypoints.openai import media_input, video_api_utils
from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _import_load_input_images(monkeypatch):
    if "vllm_omni.entrypoints.openai.app_state" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "vllm_omni.entrypoints.openai.app_state",
            types.SimpleNamespace(_get_diffusion_od_config=lambda *args, **kwargs: None),
        )
    from vllm_omni.entrypoints.openai.images.helpers import _load_input_images

    return _load_input_images


def _png_bytes(size: tuple[int, int] = (2, 1)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color=(12, 34, 56)).save(buffer, format="PNG")
    return buffer.getvalue()


def _install_http_transport(monkeypatch, handler):
    async_client = httpx.AsyncClient

    def _client_factory(*args, **kwargs):
        return async_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(media_input.httpx, "AsyncClient", _client_factory)


@pytest.mark.asyncio
async def test_decode_audio_url_follows_redirect_when_enabled(monkeypatch):
    requested_paths: list[str] = []
    audio_bytes = b"RIFF" + b"\x00" * 32

    def _handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/redirect.wav":
            return httpx.Response(302, headers={"location": "/audio.wav"})
        return httpx.Response(200, content=audio_bytes, headers={"content-type": "audio/wav"})

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    _install_http_transport(monkeypatch, _handler)

    path = await video_api_utils.decode_audio_url("https://93.184.216.34/redirect.wav")
    try:
        assert requested_paths == ["/redirect.wav", "/audio.wav"]
        with open(path, "rb") as f:
            assert f.read() == audio_bytes
    finally:
        if os.path.exists(path):
            os.unlink(path)


@pytest.mark.asyncio
async def test_decode_audio_url_rejects_redirect_when_disabled(monkeypatch):
    requested_paths: list[str] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        return httpx.Response(302, headers={"location": "/audio.wav"})

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", False)
    _install_http_transport(monkeypatch, _handler)

    with pytest.raises(InvalidInputReferenceError, match="redirect.*VLLM_MEDIA_URL_ALLOW_REDIRECTS"):
        await video_api_utils.decode_audio_url("https://93.184.216.34/redirect.wav")

    assert requested_paths == ["/redirect.wav"]


@pytest.mark.asyncio
async def test_decode_video_url_follows_redirect_when_enabled(monkeypatch):
    requested_paths: list[str] = []
    video_bytes = b"fake-mp4-bytes"
    seen_bytes: list[bytes] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/redirect.mp4":
            return httpx.Response(302, headers={"location": "/video.mp4"})
        return httpx.Response(200, content=video_bytes, headers={"content-type": "video/mp4"})

    def _fake_decode_video_bytes(data, *, source, max_frames=None, keep="first", source_path=None):
        seen_bytes.append(data)
        if source_path and os.path.exists(source_path):
            os.unlink(source_path)
        return "decoded-video"

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    monkeypatch.setattr(video_api_utils, "_decode_video_bytes", _fake_decode_video_bytes)
    _install_http_transport(monkeypatch, _handler)

    result = await video_api_utils.decode_video_url("https://93.184.216.34/redirect.mp4")

    assert result == "decoded-video"
    assert requested_paths == ["/redirect.mp4", "/video.mp4"]
    assert seen_bytes == [video_bytes]


@pytest.mark.asyncio
async def test_decode_video_url_rejects_redirect_when_disabled(monkeypatch):
    requested_paths: list[str] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        return httpx.Response(302, headers={"location": "/video.mp4"})

    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", False)
    _install_http_transport(monkeypatch, _handler)

    with pytest.raises(InvalidInputReferenceError, match="redirect.*VLLM_MEDIA_URL_ALLOW_REDIRECTS"):
        await video_api_utils.decode_video_url("https://93.184.216.34/redirect.mp4")

    assert requested_paths == ["/redirect.mp4"]


@pytest.mark.asyncio
async def test_load_input_images_follows_redirect_when_enabled(monkeypatch):
    requested_paths: list[str] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/redirect.png":
            return httpx.Response(302, headers={"location": "/image.png"})
        return httpx.Response(200, content=_png_bytes(), headers={"content-type": "image/png"})

    _load_input_images = _import_load_input_images(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", True)
    _install_http_transport(monkeypatch, _handler)

    images = await _load_input_images(["https://93.184.216.34/redirect.png"])

    assert len(images) == 1
    assert images[0].size == (2, 1)
    assert images[0].mode == "RGB"
    assert requested_paths == ["/redirect.png", "/image.png"]


@pytest.mark.asyncio
async def test_load_input_images_rejects_redirect_when_disabled(monkeypatch):
    requested_paths: list[str] = []

    def _handler(request):
        requested_paths.append(request.url.path)
        return httpx.Response(302, headers={"location": "/image.png"})

    _load_input_images = _import_load_input_images(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_MEDIA_URL_ALLOW_REDIRECTS", False)
    _install_http_transport(monkeypatch, _handler)

    with pytest.raises(ValueError, match="Failed to download image from URL"):
        await _load_input_images(["https://93.184.216.34/redirect.png"])

    assert requested_paths == ["/redirect.png"]
