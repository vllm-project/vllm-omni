# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Tests for async image generation API endpoints.

This module contains unit tests and integration tests (with mocking) for the
OpenAI-compatible async text-to-image generation API endpoints in api_server.py.
"""

import base64
import copy
import io
import json
import socket
from argparse import Namespace
from functools import partial
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from pytest_mock import MockerFixture
from starlette.datastructures import State
from vllm import SamplingParams
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.sampling_params import RequestOutputKind

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.config.stage_config import StageConfig, StageType
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.engine.omni_engine_base import _derive_supported_tasks
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai import media_input
from vllm_omni.entrypoints.openai.api_server import router
from vllm_omni.entrypoints.openai.image_api_utils import (
    encode_image_base64,
    parse_size,
)
from vllm_omni.entrypoints.openai.images import helpers as image_helpers
from vllm_omni.entrypoints.openai.images.helpers import _check_max_generated_image_size
from vllm_omni.entrypoints.openai.models.serving import _DiffusionServingModels
from vllm_omni.entrypoints.openai.serving_capabilities import OmniServingCapabilities
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
from vllm_omni.errors import GuardrailViolationError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.cosmos3.pipeline import COSMOS3_OMNI_DEPLOY_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/images/edits"])
@pytest.mark.parametrize(
    "output_format,expected_format",
    [
        (None, "png"),
        ("png", "png"),
        ("jpeg", "jpeg"),
        ("webp", "webp"),
        ("PNG", "png"),
        ("JPEG", "jpeg"),
        ("WEBP", "webp"),
        ("jpg", "jpg"),
        ("unrecognized", "jpeg"),
    ],
)
def test_image_format_discovery_preserves_actual_route_inputs(test_client, path, output_format, expected_format):
    """Discovery must accept the strings normalized by the existing image routes."""
    state = test_client.app.state
    engine = state.engine_client
    engine.engine = State(
        {"serving_capabilities": get_diffusion_model_metadata("Flux2KleinPipeline").serving_capabilities}
    )
    state.omni_serving_capabilities = OmniServingCapabilities(test_client.app, engine)
    discovery = test_client.get("/v1/omni/capabilities")
    assert discovery.status_code == 200
    assert engine.generate_calls == 0
    operation = "image_edit" if path.endswith("/edits") else "image_generation"
    profile = discovery.json()["models"][0]["operations"][operation]["profiles"][0]
    route = next(route for route in profile["routes"] if route["path"] == path)
    assert route["exposure"] == "enabled"
    fields = {"prompt": "blue square", "size": "64x64"}
    if output_format is not None:
        fields["output_format"] = output_format
    response = (
        test_client.post(path, data=fields, files={"image": make_test_image_bytes()})
        if operation == "image_edit"
        else test_client.post(path, json=fields)
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["output_format"] == expected_format
    with Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))) as decoded:
        decoded.load()
        assert decoded.size == (64, 64)
        assert decoded.format == ("JPEG" if expected_format == "jpg" else expected_format.upper())
    assert engine.generate_calls == 1
    constraint = route["request"]["parameters"]["output_format"]
    assert constraint["support"] == "supported" and constraint["type"] == "string"
    if output_format is not None and "enum" in constraint:
        assert output_format in constraint["enum"]


@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/images/edits"])
@pytest.mark.parametrize(
    "fixture,condition,error",
    [
        ("test_client", "ready", None),
        ("test_client", "no_engine", "Multi-stage engine not initialized"),
        ("test_client", "no_stages", "Stage configs not found"),
        ("test_client", "text_stages", "No image generation stage found"),
        ("async_omni_test_client", "ready", None),
        ("async_omni_test_client", "missing_chat", "openai_serving_chat is not initialized"),
        ("async_omni_test_client", "engine_only", None),
        ("async_omni_test_client", "text_stages", "No image generation stage found"),
    ],
)
def test_image_exposure_matches_real_route_guards(request, fixture, condition, error, path):
    client = request.getfixturevalue(fixture)
    state = client.app.state
    engine = state.engine_client
    if condition == "no_engine":
        state.engine_client = None
    elif condition in {"no_stages", "engine_only"}:
        state.stage_configs = []
    elif condition == "text_stages":
        state.stage_configs = [StageConfig(0, "text", stage_type=StageType.LLM).to_omegaconf()]
    elif condition == "missing_chat":
        state.openai_serving_chat = None
    state.omni_serving_capabilities = OmniServingCapabilities(client.app, engine)
    body = client.get("/v1/omni/capabilities").json()
    route = next(r for r in body["routes"] if r["path"] == path and r["method"] == "POST")
    if path.endswith("/edits"):
        response = client.post(path, data={"prompt": "edit", "size": "64x64"}, files={"image": make_test_image_bytes()})
    else:
        response = client.post(path, json={"prompt": "draw", "size": "64x64"})
    if error is not None:
        assert route["exposure"] == "disabled"
        assert response.status_code == 503, response.text
        assert error in response.json()["detail"]
        assert engine.captured_prompt is None
    else:
        assert route["exposure"] == "enabled"
        assert response.status_code == 200, response.text
        output = Image.open(io.BytesIO(base64.b64decode(response.json()["data"][0]["b64_json"])))
        assert output.size == (64, 64)
        assert engine.captured_prompt is not None


@pytest.fixture
def edit_image_transport(monkeypatch):
    """Control DNS and HTTP responses while retaining the production downloader."""
    requests = []
    image = Image.new("RGBA", (64, 64), (12, 34, 56, 0))
    image.putpixel((1, 2), (200, 100, 50, 255))
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", exif=exif)
    payload = buffer.getvalue()

    async def chunks():
        yield payload[:10]
        yield payload[10:]

    def respond(request):
        requests.append((request.headers["host"], request.url.path))
        assert request.url.host == "93.184.216.34"
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/target"}, content=payload)
        if request.url.path == "/stream":
            return httpx.Response(200, content=chunks())
        return httpx.Response(200, headers={"Content-Type": "image/png"}, content=payload)

    resolve = socket.getaddrinfo

    def getaddrinfo(host, port, *args, **kwargs):
        addresses = {"media.example.com": "93.184.216.34", "private.example.com": "10.0.0.1"}
        return resolve(addresses.get(host, host), port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(
        media_input.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond))
    )
    return requests, payload


@pytest.mark.parametrize("field", ["url", "url[]", "mask_image", "reference_image"])
@pytest.mark.parametrize("domains", [None, [], ["media.example.com"], ["other.example.com"]])
def test_image_edit_urls_follow_deployment_domains(test_client, edit_image_transport, field, domains):
    client = test_client
    requests, payload = edit_image_transport
    client.app.state.args.allowed_media_domains = domains
    data = {"prompt": "edit", "size": "64x64", field: "https://media.example.com/image.png"}
    files = [] if field in ("url", "url[]") else [("image", payload)]
    response = client.post("/v1/images/edits", data=data, files=files)
    allowed = not domains or "media.example.com" in domains
    assert response.status_code == (200 if allowed else 400), response.text
    assert len(requests) == int(allowed)
    assert client.app.state.engine_client.generate_calls == int(allowed)
    if not allowed:
        assert "allowed domains" in response.json()["detail"]
        assert client.app.state.engine_client.captured_prompt is None


@pytest.mark.parametrize("field", ["url", "mask_image", "reference_image"])
@pytest.mark.parametrize("authority", ["media.example.com@127.0.0.1", "media.example.com.invalid"])
def test_image_edit_domains_match_hostname(test_client, edit_image_transport, field, authority):
    client = test_client
    requests, payload = edit_image_transport
    client.app.state.args.allowed_media_domains = ["media.example.com"]
    data = {"prompt": "edit", field: f"https://{authority}/image.png"}
    files = [] if field == "url" else [("image", payload)]
    response = client.post("/v1/images/edits", data=data, files=files)
    assert response.status_code == 400, response.text
    assert "allowed domains" in response.json()["detail"]
    assert requests == []
    assert client.app.state.engine_client.generate_calls == 0


@pytest.mark.parametrize("field", ["url", "mask_image", "reference_image"])
def test_image_edit_does_not_enable_local_file_urls(test_client, edit_image_transport, tmp_path, field):
    client = test_client
    requests, payload = edit_image_transport
    source = tmp_path / "local.png"
    source.write_bytes(payload)
    client.app.state.args.allowed_local_media_path = str(tmp_path)
    data = {"prompt": "edit", field: source.as_uri()}
    files = [] if field == "url" else [("image", payload)]
    response = client.post("/v1/images/edits", data=data, files=files)
    assert response.status_code == 400, response.text
    assert "Unsupported input" in response.json()["detail"]
    assert requests == []
    assert client.app.state.engine_client.generate_calls == 0


@pytest.mark.parametrize("field", ["url", "url[]", "mask_image", "reference_image"])
@pytest.mark.parametrize("domains", [None, ["media.example.com"]])
def test_image_edit_urls_do_not_follow_redirects(test_client, edit_image_transport, monkeypatch, field, domains):
    client = test_client
    requests, payload = edit_image_transport
    client.app.state.args.allowed_media_domains = domains
    monkeypatch.setenv("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1")
    data = {"prompt": "edit", "size": "64x64", field: "https://media.example.com/redirect"}
    files = [] if field in ("url", "url[]") else [("image", payload)]
    response = client.post("/v1/images/edits", data=data, files=files)
    assert response.status_code == 400, response.text
    assert requests == [("media.example.com", "/redirect")]
    assert client.app.state.engine_client.generate_calls == 0


@pytest.mark.parametrize("wire", ["url", "data", "upload"])
@pytest.mark.parametrize("normalize_rgb", [False, True])
def test_image_edit_transports_preserve_pixels(test_client, edit_image_transport, wire, normalize_rgb):
    client = test_client
    requests, payload = edit_image_transport
    client.app.state.args.allowed_media_domains = ["media.example.com"] if wire == "url" else ["other.example.com"]
    data = {"prompt": "edit", "size": "64x64"}
    if normalize_rgb:
        data["sys_type"] = "default"
    files = []
    for field in ("image", "mask_image", "reference_image"):
        if wire == "upload":
            files.append((field, payload))
        else:
            name = "url" if field == "image" else field
            data[name] = (
                "https://media.example.com/image.png"
                if wire == "url"
                else "data:image/png;base64," + base64.b64encode(payload).decode()
            )
    response = client.post("/v1/images/edits", data=data, files=files)
    assert response.status_code == 200, response.text
    assert len(requests) == (3 if wire == "url" else 0)
    media = client.app.state.engine_client.captured_prompt["multi_modal_data"]
    original = Image.open(io.BytesIO(payload))
    for field in ("image", "mask_image", "reference_image"):
        actual = media[field][0] if field == "image" else media[field]
        expected = original.convert("RGB") if normalize_rgb and field != "mask_image" else original
        assert isinstance(actual, Image.Image)
        assert actual.mode == expected.mode
        assert actual.size == expected.size
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("field", ["url", "url[]", "mask_image", "reference_image"])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1", "10.0.0.1", "private.example.com"])
def test_image_edit_rejects_private_addresses_before_download(test_client, edit_image_transport, field, host):
    client = test_client
    requests, payload = edit_image_transport
    client.app.state.args.allowed_media_domains = [host]
    authority = f"[{host}]" if ":" in host else host
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "edit", "size": "64x64", field: f"http://{authority}/image.png"},
        files=[] if field in ("url", "url[]") else [("image", payload)],
    )
    assert response.status_code == 400, response.text
    assert "public IP address" in response.json()["detail"]
    assert requests == []
    assert client.app.state.engine_client.generate_calls == 0


@pytest.mark.parametrize("field", ["url", "url[]", "mask_image", "reference_image"])
@pytest.mark.parametrize("path", ["/image.png", "/stream"])
def test_image_edit_bounds_every_remote_role_before_decode(
    test_client, edit_image_transport, monkeypatch, mocker, field, path
):
    requests, payload = edit_image_transport
    monkeypatch.setattr(image_helpers, "MAX_IMAGE_INPUT_BYTES", len(payload) - 1)
    decode = mocker.spy(image_helpers, "open_image")
    response = test_client.post(
        "/v1/images/edits",
        data={"prompt": "edit", "size": "64x64", field: f"https://media.example.com{path}"},
        files=[] if field in ("url", "url[]") else [("image", payload)],
    )
    assert response.status_code == 400
    assert "exceeds" in response.json()["detail"]
    assert requests == [("media.example.com", path)]
    assert decode.call_count == (0 if field in ("url", "url[]") else 1)
    assert test_client.app.state.engine_client.generate_calls == 0


@pytest.mark.parametrize("field", ["mask_image", "reference_image"])
def test_image_edit_rejects_unsupported_native_fields_before_loading(async_omni_test_client, monkeypatch, field):
    import vllm_omni.entrypoints.openai.api_server as api_server_module

    engine = async_omni_test_client.app.state.engine_client
    async_omni_test_client.app.state.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    engine.get_diffusion_od_config = lambda: SimpleNamespace(model_class_name="ZImagePipeline")
    monkeypatch.setattr(
        api_server_module, "_load_input_images", lambda *a, **kw: pytest.fail("must reject before decoding")
    )
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((64, 64))), (field, make_test_image_bytes((64, 64)))],
        data={"prompt": "edit the selection"},
    )
    assert response.status_code == 400
    assert field in response.json()["detail"]
    assert engine.captured_prompt is None


@pytest.mark.parametrize("wire", ["upload", "data_uri"])
def test_native_klein_mask_and_independent_reference_reach_engine(test_client, wire):
    engine = test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(
        model_class_name="Flux2KleinPipeline", supports_multimodal_inputs=True, max_multimodal_image_inputs=4
    )
    mask = Image.new("L", (64, 64), color=255)
    mask.putpixel((0, 0), 0)
    buffer = io.BytesIO()
    mask.save(buffer, format="PNG")
    files = [("image", make_test_image_bytes((64, 64))), ("reference_image", make_test_image_bytes((32, 32)))]
    data = {"prompt": "edit selection", "size": "64x64"}
    if wire == "upload":
        files.append(("mask_image", buffer.getvalue()))
    else:
        data["mask_image"] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    response = test_client.post("/v1/images/edits", files=files, data=data)
    assert response.status_code == 200, response.text
    media = engine.captured_prompt["multi_modal_data"]
    assert media["mask_image"].getpixel((0, 0)) == 0
    assert media["mask_image"].getpixel((1, 1)) == 255
    assert len(media["image"]) == 1
    assert media["reference_image"].size == (32, 32)


@pytest.mark.parametrize("source_count,mask_size", [(2, (64, 64)), (1, (32, 64))])
def test_native_klein_rejects_ambiguous_mask_canvas(test_client, source_count, mask_size):
    engine = test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(
        model_class_name="Flux2KleinPipeline", supports_multimodal_inputs=True, max_multimodal_image_inputs=4
    )
    response = test_client.post(
        "/v1/images/edits",
        files=[
            *[("image", make_test_image_bytes((64, 64))) for _ in range(source_count)],
            ("mask_image", make_test_image_bytes(mask_size)),
        ],
        data={"prompt": "edit selection", "size": "64x64"},
    )
    assert response.status_code == 400
    assert engine.captured_prompt is None


@pytest.mark.parametrize(
    "architecture,maximum", [("Flux2KleinPipeline", 4), ("ZImagePipeline", 1), ("Flux3Pipeline", 10)]
)
@pytest.mark.parametrize("over_limit", [False, True])
def test_image_edit_source_count_matches_real_handler_limit(test_client, architecture, maximum, over_limit):
    engine = test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(
        model_class_name=architecture,
        supports_multimodal_inputs=maximum > 1,
        max_multimodal_image_inputs=maximum,
    )
    count = maximum + int(over_limit)
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((64, 64))) for _ in range(count)],
        data={"prompt": "edit", "size": "64x64"},
    )
    assert response.status_code == (400 if over_limit else 200), response.text
    if over_limit:
        assert engine.captured_prompt is None
    else:
        media = engine.captured_prompt["multi_modal_data"]["image"]
        assert len(media) == count if isinstance(media, list) else count == 1


@pytest.mark.parametrize("field", ["mask_image", "reference_image"])
def test_multi_stage_edit_rejects_native_fields_instead_of_dropping_them(async_omni_test_client, field):
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[
            ("image", make_test_image_bytes((64, 64))),
            (field, make_test_image_bytes((64, 64))),
        ],
        data={"prompt": "edit selection"},
    )
    assert response.status_code == 400
    assert "multi-stage" in response.json()["detail"]
    assert async_omni_test_client.app.state.engine_client.captured_prompt is None


# Unit Tests


def test_parse_size_valid():
    """Test size parsing with valid inputs"""
    assert parse_size("1024x1024") == (1024, 1024)
    assert parse_size("512x768") == (512, 768)
    assert parse_size("256x256") == (256, 256)
    assert parse_size("1792x1024") == (1792, 1024)
    assert parse_size("1024x1792") == (1024, 1792)


def test_parse_size_invalid():
    """Test size parsing with invalid inputs"""
    with pytest.raises(ValueError, match="Invalid size format"):
        parse_size("invalid")

    with pytest.raises(ValueError, match="Invalid size format"):
        parse_size("1024")

    with pytest.raises(ValueError, match="Invalid size format"):
        parse_size("1024x")

    with pytest.raises(ValueError, match="Invalid size format"):
        parse_size("x1024")


def test_parse_size_negative():
    """Test size parsing with negative or zero dimensions"""
    with pytest.raises(ValueError, match="positive integers"):
        parse_size("0x1024")

    with pytest.raises(ValueError, match="positive integers"):
        parse_size("1024x0")

    with pytest.raises(ValueError):
        parse_size("-1024x1024")


def test_parse_size_edge_cases():
    """Test size parsing with edge cases like empty strings and non-integers"""
    # Empty string
    with pytest.raises(ValueError, match="non-empty string"):
        parse_size("")

    # Non-integer dimensions
    with pytest.raises(ValueError, match="must be integers"):
        parse_size("abc x def")

    with pytest.raises(ValueError, match="must be integers"):
        parse_size("1024.5x768.5")

    # Missing separator (user might forget 'x')
    with pytest.raises(ValueError, match="separator"):
        parse_size("1024 1024")


def test_encode_image_base64():
    """Test image encoding to base64"""
    # Create a simple test image
    img = Image.new("RGB", (64, 64), color="red")
    b64_str = encode_image_base64(img)

    # Should be valid base64
    assert isinstance(b64_str, str)
    assert len(b64_str) > 0

    # Should decode back to PNG
    decoded = base64.b64decode(b64_str)
    decoded_img = Image.open(io.BytesIO(decoded))

    # Verify properties
    assert decoded_img.size == (64, 64)
    assert decoded_img.format == "PNG"


@pytest.mark.parametrize("mode", ["RGB", "P"])
def test_encode_image_base64_preserves_png_transparency(mode):
    img = Image.new(mode, (2, 1))
    if mode == "P":
        img.putpalette([255, 0, 0, 0, 255, 0])
        img.putdata([0, 1])
        img.info["transparency"] = 0
    else:
        img.putdata([(255, 0, 0), (0, 255, 0)])
        img.info["transparency"] = (255, 0, 0)

    payload = base64.b64decode(encode_image_base64(img, output_compression=100), validate=True)
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.mode == mode
        assert decoded.info["transparency"] == img.info["transparency"]
        assert decoded.convert("RGBA").tobytes() == img.convert("RGBA").tobytes()


# Integration Tests (with mocking)


class MockGenerationResult:
    """Mock result object compatible with current diffusion output shape."""

    def __init__(self, images, stage_durations=None, peak_memory_mb=0.0):
        self.images = images
        self.stage_durations = {} if stage_durations is None else stage_durations
        self.peak_memory_mb = peak_memory_mb


def _stub_engine_generate_with_metrics(engine, *, stage_durations, peak_memory_mb):
    """Stub engine.generate to return profiler metrics."""

    async def generate(*args, **kwargs):
        yield MockGenerationResult(
            [Image.new("RGB", (16, 16), color="blue")],
            stage_durations=stage_durations,
            peak_memory_mb=peak_memory_mb,
        )

    engine.generate = generate


class MockStageResult:
    """Mock multi-stage output for streaming image edit tests."""

    def __init__(self, *, stage_id, final_output_type, text="", texts=None, images=None):
        self.stage_id = stage_id
        self.final_output_type = final_output_type
        self.images = images or []
        if texts is not None:
            outputs = [SimpleNamespace(text=item, index=index) for index, item in enumerate(texts)]
        elif text:
            outputs = [SimpleNamespace(text=text, index=0)]
        else:
            outputs = []
        self.outputs = outputs
        self.stage_durations = {}
        self.peak_memory_mb = 0.0


class FakeAsyncOmni:
    """Fake AsyncOmni that yields a single diffusion output."""

    def __init__(self, images=None):
        self.stage_configs = [
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ]
        self.default_sampling_params_list = [SamplingParams(temperature=0.1), OmniDiffusionSamplingParams()]
        self.captured_sampling_params_list = None
        self.captured_prompt = None
        self._images = images or [Image.new("RGB", (64, 64), color="green")]

    async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
        if sampling_params_list is not None:
            self.captured_sampling_params_list = sampling_params_list
        else:
            self.captured_sampling_params_list = [sampling_params]
        self.captured_prompt = prompt
        images = [img.copy() for img in self._images]
        yield MockGenerationResult(images)

    def __class_getitem__(cls, item):
        return cls


@pytest.fixture
def mock_async_diffusion(mocker: MockerFixture):
    """Mock diffusion engine that matches the current async-generator API."""

    class MockAsyncDiffusion:
        def __init__(self) -> None:
            self.is_running = True
            self.check_health = mocker.AsyncMock()
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self.generate_calls = 0

        async def generate(self, **kwargs):
            self.generate_calls += 1
            n = kwargs["sampling_params_list"][0].num_outputs_per_prompt
            self.captured_sampling_params_list = kwargs["sampling_params_list"]
            self.captured_prompt = kwargs["prompt"]
            images = [Image.new("RGB", (64, 64), color="blue") for _ in range(n)]
            yield MockGenerationResult(images)

    return MockAsyncDiffusion()


@pytest.fixture
def test_client(mock_async_diffusion):
    """Create test client with mocked async diffusion engine"""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    # Set up app state with diffusion engine
    app.state.engine_client = mock_async_diffusion
    mock_async_diffusion.default_sampling_params_list = [
        OmniDiffusionSamplingParams(num_inference_steps=4, guidance_scale=7.5, generator_device="cpu")
    ]
    app.state.diffusion_engine = mock_async_diffusion  # Also set for health endpoint
    app.state.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    from vllm.entrypoints.openai.models.protocol import BaseModelPath

    from vllm_omni.entrypoints.openai.models.serving import _DiffusionServingModels

    app.state.openai_serving_models = _DiffusionServingModels(
        [BaseModelPath(name="Qwen/Qwen-Image", model_path="Qwen/Qwen-Image")]
    )
    app.state.args = Namespace(
        max_generated_image_size=1024 * 1792,
    )

    return TestClient(app)


@pytest.fixture
def lingbot_test_client(test_client):
    test_client.app.state.stage_configs = [
        SimpleNamespace(
            stage_type="diffusion",
            engine_args={"model_class_name": "LingBotVideoPipeline"},
        )
    ]
    return test_client


@pytest.fixture
def async_omni_test_client():
    """Create test client with mocked AsyncOmni engine."""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeAsyncOmniClass(AsyncOmni):
        def __init__(self):
            stage_configs = [
                SimpleNamespace(stage_type="llm", is_comprehension=True),
                SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            ]
            default_sampling_params_list = [
                SamplingParams(temperature=0.1),
                OmniDiffusionSamplingParams(
                    num_inference_steps=4,
                    guidance_scale=7.5,
                    generator_device="cpu",
                ),
            ]
            self.engine = SimpleNamespace(
                stage_configs=stage_configs,
                default_sampling_params_list=default_sampling_params_list,
            )
            self.default_sampling_params_list = default_sampling_params_list
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self._images = [Image.new("RGB", (64, 64), color="green")]
            self.od_config = SimpleNamespace(supports_multimodal_inputs=True)

        async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
            if sampling_params_list is not None:
                self.captured_sampling_params_list = sampling_params_list
            else:
                self.captured_sampling_params_list = [sampling_params]
            self.captured_prompt = prompt
            images = [img.copy() for img in self._images]
            yield MockGenerationResult(images)

        def __class_getitem__(cls, item):
            return cls

        def get_diffusion_od_config(self):
            return self.od_config

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    engine = FakeAsyncOmniClass()
    chat_handler = object.__new__(OmniOpenAIServingChat)
    chat_handler.engine_client = engine
    chat_handler._diffusion_engine = None
    app.state.openai_serving_chat = chat_handler
    app.state.engine_client = engine
    app.state.stage_configs = [
        SimpleNamespace(stage_type="llm"),
        SimpleNamespace(stage_type="diffusion"),
    ]
    app.state.args = Namespace(
        default_sampling_params='{"1": {"num_inference_steps":4, "guidance_scale":7.5, "generator_device":"cpu"}}',
        max_generated_image_size=1048576,  # 1024*1024 to support resolution tests
    )
    return TestClient(app)


@pytest.fixture
def async_omni_rgba_test_client():
    """Create test client with mocked AsyncOmni engine returning RGBA output."""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeAsyncOmniClass(AsyncOmni):
        def __init__(self):
            stage_configs = [
                SimpleNamespace(stage_type="llm", is_comprehension=True),
                SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            ]
            default_sampling_params_list = [
                SamplingParams(temperature=0.1),
                OmniDiffusionSamplingParams(),
            ]
            self.engine = SimpleNamespace(
                stage_configs=stage_configs,
                default_sampling_params_list=default_sampling_params_list,
            )
            self.default_sampling_params_list = default_sampling_params_list
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self._images = [Image.new("RGBA", (64, 64), color=(0, 255, 0, 128))]
            self.od_config = SimpleNamespace(supports_multimodal_inputs=True)

        async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
            if sampling_params_list is not None:
                self.captured_sampling_params_list = sampling_params_list
            else:
                self.captured_sampling_params_list = [sampling_params]
            self.captured_prompt = prompt
            images = [img.copy() for img in self._images]
            yield MockGenerationResult(images)

        def __class_getitem__(cls, item):
            return cls

        def get_diffusion_od_config(self):
            return self.od_config

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    engine = FakeAsyncOmniClass()
    chat_handler = object.__new__(OmniOpenAIServingChat)
    chat_handler.engine_client = engine
    chat_handler._diffusion_engine = None
    app.state.openai_serving_chat = chat_handler
    app.state.engine_client = engine
    app.state.stage_configs = [
        SimpleNamespace(stage_type="llm"),
        SimpleNamespace(stage_type="diffusion"),
    ]
    app.state.args = Namespace(
        default_sampling_params='{"1": {"num_inference_steps":4, "guidance_scale":7.5, "generator_device":"cpu"}}',
        max_generated_image_size=1048576,
    )
    return TestClient(app)


@pytest.fixture
def async_omni_stage_configs_only_client():
    """Create test client with refactored AsyncOmni compatibility surface only."""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeAsyncOmniClass(AsyncOmni):
        def __init__(self):
            stage_configs = [
                SimpleNamespace(stage_type="llm", is_comprehension=True),
                SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            ]
            default_sampling_params_list = [
                SamplingParams(temperature=0.1),
                OmniDiffusionSamplingParams(),
            ]
            self.engine = SimpleNamespace(
                stage_configs=stage_configs,
                default_sampling_params_list=default_sampling_params_list,
            )
            self.default_sampling_params_list = default_sampling_params_list
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self._images = [Image.new("RGB", (64, 64), color="green")]
            self.od_config = SimpleNamespace(supports_multimodal_inputs=True)

        async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
            if sampling_params_list is not None:
                self.captured_sampling_params_list = sampling_params_list
            else:
                self.captured_sampling_params_list = [sampling_params]
            self.captured_prompt = prompt
            images = [img.copy() for img in self._images]
            yield MockGenerationResult(images)

        def __class_getitem__(cls, item):
            return cls

        def get_diffusion_od_config(self):
            return self.od_config

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    engine = FakeAsyncOmniClass()
    assert not hasattr(engine, "stage_list")
    app.state.engine_client = engine
    chat_handler = object.__new__(OmniOpenAIServingChat)
    chat_handler.engine_client = engine
    chat_handler._diffusion_engine = None
    app.state.openai_serving_chat = chat_handler
    app.state.args = Namespace(
        default_sampling_params='{"1": {"num_inference_steps":4, "guidance_scale":7.5, "generator_device":"cpu"}}',
        max_generated_image_size=1024 * 1792,
    )
    return TestClient(app)


@pytest.fixture
def mammoth_moda2_test_client():
    """MammothModa2-style pipeline: AR (llm) + generation-LLM DiT stage.

    The DiT stage is ``stage_type == "llm"`` with ``final_output_type ==
    "image"`` (no classical diffusion stage) — the legacy topology
    MammothModa2 served before #7134 migrated it to the shared diffusion
    runtime. Regression guard for the 503 (stage discovery) and the T2I
    envelope / max_tokens wiring on that compat path.
    """
    from fastapi import FastAPI

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeAsyncOmniClass(AsyncOmni):
        def __init__(self):
            stage_configs = [
                SimpleNamespace(
                    stage_type="llm",
                    is_comprehension=False,
                    engine_args=SimpleNamespace(model_arch="MammothModa2ForConditionalGeneration"),
                ),
                SimpleNamespace(
                    stage_type="llm",
                    is_comprehension=False,
                    final_output=True,
                    final_output_type="image",
                    engine_args=SimpleNamespace(model_arch="MammothModa2ForConditionalGeneration"),
                ),
            ]
            default_sampling_params_list = [
                SamplingParams(temperature=1.0, max_tokens=16),
                OmniDiffusionSamplingParams(),
            ]
            self.engine = SimpleNamespace(
                stage_configs=stage_configs,
                default_sampling_params_list=default_sampling_params_list,
                # Real AsyncOmni engines always carry stage_clients (read by
                # get_diffusion_od_config); edits-endpoint tests walk through
                # helpers that touch it before any stage-type gate.
                stage_clients=[],
            )
            self.default_sampling_params_list = default_sampling_params_list
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self._images = [Image.new("RGB", (64, 64), color="green")]

        async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
            if sampling_params_list is not None:
                self.captured_sampling_params_list = sampling_params_list
            else:
                self.captured_sampling_params_list = [sampling_params]
            self.captured_prompt = prompt
            images = [img.copy() for img in self._images]
            yield MockGenerationResult(images)

        def __class_getitem__(cls, item):
            return cls

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    engine = FakeAsyncOmniClass()
    chat_handler = object.__new__(OmniOpenAIServingChat)
    chat_handler.engine_client = engine
    chat_handler._diffusion_engine = None
    app.state.openai_serving_chat = chat_handler
    app.state.engine_client = engine
    app.state.stage_configs = [
        SimpleNamespace(stage_type="llm"),
        SimpleNamespace(stage_type="llm", final_output=True, final_output_type="image"),
    ]
    app.state.openai_serving_models = _DiffusionServingModels(
        [BaseModelPath(name="Mammoth/MammothModa2-Preview", model_path="Mammoth/MammothModa2-Preview")]
    )
    app.state.args = Namespace(
        default_sampling_params='{"1": {"num_inference_steps":50, "generator_device":"cpu"}}',
        max_generated_image_size=1024 * 1024,
    )
    return TestClient(app)


@pytest.fixture
def streaming_image_edit_client():
    """Create a multi-stage client whose engine yields AR text before image output."""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.entrypoints.openai.api_server import router
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeAsyncOmniClass(AsyncOmni):
        def __init__(self):
            stage_configs = [
                SimpleNamespace(stage_type="llm", is_comprehension=True),
                SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            ]
            default_sampling_params_list = [
                SamplingParams(temperature=0.1),
                OmniDiffusionSamplingParams(),
            ]
            self.engine = SimpleNamespace(
                stage_configs=stage_configs,
                default_sampling_params_list=default_sampling_params_list,
            )
            self.default_sampling_params_list = default_sampling_params_list
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self.od_config = SimpleNamespace(supports_multimodal_inputs=True)

        async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
            self.captured_prompt = prompt
            self.captured_sampling_params_list = sampling_params_list or [sampling_params]
            assert self.captured_sampling_params_list[0].output_kind == RequestOutputKind.DELTA
            yield MockStageResult(stage_id=0, final_output_type="text", text="recap")
            yield MockStageResult(stage_id=0, final_output_type="text", text=" done")
            yield MockStageResult(
                stage_id=1,
                final_output_type="image",
                images=[Image.new("RGB", (32, 24), color="purple")],
            )

        def __class_getitem__(cls, item):
            return cls

        def get_diffusion_od_config(self):
            return self.od_config

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    engine = FakeAsyncOmniClass()
    chat_handler = object.__new__(OmniOpenAIServingChat)
    chat_handler.engine_client = engine
    chat_handler._diffusion_engine = None
    app.state.openai_serving_chat = chat_handler
    app.state.engine_client = engine
    app.state.stage_configs = [
        SimpleNamespace(stage_type="llm"),
        SimpleNamespace(stage_type="diffusion"),
    ]
    app.state.args = Namespace(
        default_sampling_params='{"1": {"num_inference_steps":4, "guidance_scale":7.5, "generator_device":"cpu"}}',
        max_generated_image_size=1024 * 1792,
    )
    return TestClient(app)


def test_health_endpoint(test_client):
    """Test health check endpoint for diffusion mode"""
    response = test_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_health_endpoint_no_engine():
    """Test health check endpoint when no engine is initialized"""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)
    # Don't set any engine

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "unhealthy"


def test_health_endpoint_dead_engine():
    """Health returns 503 when the engine raises EngineDeadError."""
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from vllm.v1.engine.exceptions import EngineDeadError

    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)

    dead_engine = AsyncMock()
    dead_engine.check_health = AsyncMock(side_effect=EngineDeadError())
    app.state.engine_client = dead_engine

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "unhealthy"


def test_models_endpoint(test_client):
    """Test /v1/models endpoint for diffusion mode"""
    response = test_client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 1
    assert data["data"][0]["id"] == "Qwen/Qwen-Image"
    assert data["data"][0]["object"] == "model"


def test_models_endpoint_no_engine():
    """Test /v1/models endpoint when no engine is initialized"""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)
    # Don't set any engine

    client = TestClient(app)
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 0


def test_generate_single_image(test_client):
    """Test generating a single image"""
    # Single-stage path should not require openai_serving_chat.
    assert not hasattr(test_client.app.state, "openai_serving_chat")

    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "n": 1,
            "size": "1024x1024",
        },
    )
    assert response.status_code == 200
    data = response.json()

    # Check response structure
    assert "created" in data
    assert isinstance(data["created"], int)
    assert "data" in data
    assert len(data["data"]) == 1
    assert "b64_json" in data["data"][0]

    # Verify image can be decoded
    img_bytes = base64.b64decode(data["data"][0]["b64_json"])
    img = Image.open(io.BytesIO(img_bytes))
    assert img.size == (64, 64)  # Our mock returns 64x64 images
    assert test_client.app.state.engine_client.captured_prompt["modalities"] == ["image"]


@pytest.mark.parametrize("deploy_overlay", [False, True])
def test_cosmos3_images_api_keeps_image_and_video_tasks(test_client, deploy_overlay):
    if deploy_overlay:
        config = VllmOmniConfig.from_pipeline_config(COSMOS3_OMNI_DEPLOY_PIPELINE)
    else:
        config = StageConfigFactory.create_typed_default_diffusion(
            "nvidia/Cosmos3-Super", {"model_class_name": "Cosmos3OmniDiffusersPipeline"}
        )
    assert config.stage_configs[0].final_output_type == "video"
    test_client.app.state.stage_configs = config.stage_configs
    test_client.app.state.supported_tasks = _derive_supported_tasks(config.stage_configs)
    assert set(test_client.app.state.supported_tasks) == {"x2i", "x2v"}

    response = test_client.post("/v1/images/generations", json={"prompt": "A cat", "size": "1024x1024"})

    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["b64_json"]


@pytest.mark.parametrize(
    "model",
    ["robbyant/lingbot-video-dense-1.3b", "robbyant/lingbot-video-moe-30b-a3b"],
)
def test_lingbot_images_api_accepts_single_frame_with_video_defaults(test_client, mock_async_diffusion, model):
    config = StageConfigFactory.create_typed_default_diffusion(model, {"model_class_name": "LingBotVideoPipeline"})
    assert config.stage_configs[0].final_output_type == "video"
    test_client.app.state.stage_configs = config.stage_configs
    test_client.app.state.supported_tasks = _derive_supported_tasks(config.stage_configs)
    test_client.app.state.openai_serving_models = _DiffusionServingModels([BaseModelPath(name=model, model_path=model)])
    mock_async_diffusion.default_sampling_params_list[0].num_frames = 81

    response = test_client.post(
        "/v1/images/generations",
        json={
            "model": model,
            "prompt": "a robotic arm picks up a red block",
            "size": "320x192",
            "n": 1,
            "response_format": "b64_json",
            "num_frames": 1,
            "num_inference_steps": 2,
            "guidance_scale": 3.0,
            "flow_shift": 3.0,
            "seed": 42,
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["b64_json"]
    assert test_client.app.state.supported_tasks == ("x2i", "x2v")
    assert mock_async_diffusion.captured_prompt["modalities"] == ["image"]
    assert mock_async_diffusion.captured_sampling_params_list[0].num_frames == 1
    assert mock_async_diffusion.default_sampling_params_list[0].num_frames == 81


@pytest.mark.parametrize("model_class", ["LingBotWorldCausalDMDPipeline", "WanPipeline"])
def test_video_only_pipeline_rejects_image_generation(test_client, mock_async_diffusion, model_class):
    config = StageConfigFactory.create_typed_default_diffusion("test-model", {"model_class_name": model_class})
    test_client.app.state.stage_configs = config.stage_configs
    test_client.app.state.supported_tasks = _derive_supported_tasks(config.stage_configs)

    response = test_client.post(
        "/v1/images/generations", json={"prompt": "a robotic arm picks up a red block", "num_frames": 1}
    )

    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "The model does not support image generation"
    assert test_client.app.state.supported_tasks == ("x2v",)
    assert mock_async_diffusion.generate_calls == 0


def test_generate_images_guardrail_error_returns_400(test_client, mock_async_diffusion):
    async def blocked_generate(**kwargs):
        raise GuardrailViolationError("Input was blocked by Cosmos3 guardrails.")
        yield MockGenerationResult([])  # pragma: no cover

    mock_async_diffusion.generate = blocked_generate
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "blocked prompt",
            "n": 1,
            "size": "1024x1024",
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Input was blocked by Cosmos3 guardrails."


def test_generate_images_async_omni_sampling_params(async_omni_test_client):
    """Test AsyncOmni path uses per-stage sampling params."""
    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "n": 2,
            "size": "256x256",
            "seed": 7,
        },
    )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2
    assert captured[0].temperature == 0.1
    assert captured[1].num_outputs_per_prompt == 2
    assert captured[1].height == 256
    assert captured[1].width == 256
    assert captured[1].seed == 7


def test_generate_images_async_omni_stage_configs_only(async_omni_stage_configs_only_client):
    """Regression: image generation accepts refactored AsyncOmni without stage_list."""
    response = async_omni_stage_configs_only_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a castle",
            "n": 1,
            "size": "256x256",
            "seed": 11,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["data"]) == 1
    engine = async_omni_stage_configs_only_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2
    assert captured[1].seed == 11


def test_multistage_images_async_omni_construction(async_omni_test_client):
    """Regression: multistage image generation builds the expected chat-style payload."""
    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "n": 2,
            "size": "128x256",
            "seed": 7,
            "num_inference_steps": 12,
            "guidance_scale": 6.5,
        },
    )
    assert response.status_code == 200

    engine = async_omni_test_client.app.state.engine_client
    captured_prompt = engine.captured_prompt
    assert captured_prompt["prompt"] == "a cat"
    assert captured_prompt["modalities"] == ["image"]
    assert captured_prompt["mm_processor_kwargs"] == {
        "target_h": 256,
        "target_w": 128,
        "modalities": ["image"],
    }

    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2
    assert captured[0].temperature == 0.1
    assert captured[0].seed == 7
    assert captured[1].num_outputs_per_prompt == 2
    assert captured[1].width == 128
    assert captured[1].height == 256
    assert captured[1].seed == 7
    assert captured[1].num_inference_steps == 12
    assert captured[1].guidance_scale == 6.5


def test_multistage_generate_forwards_layers(async_omni_test_client):
    """Regression: multi-stage /v1/images/generations must forward ``layers``.

    The multi-stage generations path builds ``extra_body`` by hand and used to
    drop the requested layer count, so layered models kept their default layer
    count. The single-stage generations path and the multi-stage edits path
    both forward it.
    """
    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "layers": 7,
        },
    )
    assert response.status_code == 200

    engine = async_omni_test_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert captured[1].layers == 7


def test_multistage_generate_without_layers_keeps_default(async_omni_test_client):
    """Omitting ``layers`` must leave the stage default layer count untouched."""
    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={"prompt": "a cat"},
    )
    assert response.status_code == 200

    engine = async_omni_test_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert captured[1].layers == OmniDiffusionSamplingParams().layers


def test_single_stage_generate_forwards_layers(test_client, mock_async_diffusion):
    """The single-stage path also has to carry the requested layer count.

    Sibling of ``test_multistage_generate_forwards_layers``: the two
    ``/v1/images/generations`` branches build their sampling params
    differently, so each one needs its own guard.
    """
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "layers": 7,
        },
    )
    assert response.status_code == 200

    captured = mock_async_diffusion.captured_sampling_params_list
    assert captured is not None
    assert captured[0].layers == 7


def test_single_stage_generate_forwards_num_frames(test_client, mock_async_diffusion):
    """Single-stage /v1/images/generations must honor model_extra num_frames.

    ``ImageGenerationRequest`` has no first-class ``num_frames`` field (extras
    are allowed). Video-backed T2I smokes (e.g. LingBot) post ``num_frames=1``
    to override a shared video default of 81; without forwarding model_extra,
    the request keeps 81 and returns HTTP 400.
    """
    mock_async_diffusion.default_sampling_params_list = [
        OmniDiffusionSamplingParams(
            num_inference_steps=4,
            guidance_scale=7.5,
            generator_device="cpu",
            num_frames=81,
        )
    ]
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a robotic arm picks up a red block",
            "num_frames": 1,
        },
    )
    assert response.status_code == 200

    captured = mock_async_diffusion.captured_sampling_params_list
    assert captured is not None
    assert captured[0].num_frames == 1


def test_single_stage_generate_without_num_frames_keeps_default(test_client, mock_async_diffusion):
    """Omitting num_frames must leave the inherited server default untouched."""
    mock_async_diffusion.default_sampling_params_list = [
        OmniDiffusionSamplingParams(
            num_inference_steps=4,
            guidance_scale=7.5,
            generator_device="cpu",
            num_frames=81,
        )
    ]
    response = test_client.post(
        "/v1/images/generations",
        json={"prompt": "a robotic arm picks up a red block"},
    )
    assert response.status_code == 200

    captured = mock_async_diffusion.captured_sampling_params_list
    assert captured is not None
    assert captured[0].num_frames == 81


def test_generate_images_async_omni_glm_image_sets_stage0_max_tokens():
    """GLM-Image multistage: stage-0 gets target_h/w from requested size.

    max_tokens is capped at the model's grid-token budget for the
    requested size (1024x1024 t2i: 1281), not left at the deploy-YAML
    ceiling (4353, the 2048x2048 upper bound).
    """

    class FakeAsyncOmniClass(AsyncOmni):
        def __init__(self):
            stage_configs = [
                SimpleNamespace(stage_type="llm", is_comprehension=True, model_arch="GlmImageForConditionalGeneration"),
                SimpleNamespace(stage_type="diffusion", is_comprehension=False, model_arch="GlmImagePipeline"),
            ]
            # YAML default: 2048x2048 t2i ceiling; the AR cap must replace this with 1281
            default_sampling_params_list = [
                SamplingParams(temperature=0.1, seed=42, max_tokens=4353),
                OmniDiffusionSamplingParams(height=1024, width=1024),
            ]
            self.engine = SimpleNamespace(
                stage_configs=stage_configs,
                default_sampling_params_list=default_sampling_params_list,
            )
            self.default_sampling_params_list = default_sampling_params_list
            self.captured_sampling_params_list = None
            self.captured_prompt = None
            self._images = [Image.new("RGB", (64, 64), color="green")]
            self.od_config = SimpleNamespace(supports_multimodal_inputs=True)

        async def generate(self, prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
            self.captured_sampling_params_list = (
                sampling_params_list if sampling_params_list is not None else [sampling_params]
            )
            self.captured_prompt = prompt
            yield MockGenerationResult([img.copy() for img in self._images])

        def __class_getitem__(cls, item):
            return cls

        def get_diffusion_od_config(self):
            return self.od_config

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)
    engine = FakeAsyncOmniClass()
    chat_handler = object.__new__(OmniOpenAIServingChat)
    chat_handler.engine_client = engine
    chat_handler._diffusion_engine = None
    app.state.openai_serving_chat = chat_handler
    app.state.engine_client = engine
    app.state.stage_configs = [
        SimpleNamespace(stage_type="llm", model_arch="GlmImageForConditionalGeneration"),
        SimpleNamespace(stage_type="diffusion", model_arch="GlmImagePipeline"),
    ]
    app.state.openai_serving_models = _DiffusionServingModels(
        [BaseModelPath(name="THUDM/GLM-4.5V", model_path="THUDM/GLM-4.5V")]
    )
    app.state.args = Namespace(
        default_sampling_params='{"1": {"num_inference_steps":4, "guidance_scale":7.5, "generator_device":"cpu"}}',
        max_generated_image_size=1048576,
    )
    client = TestClient(app)

    response = client.post(
        "/v1/images/generations",
        json={
            "prompt": "a coral reef",
            "n": 1,
            "size": "1024x1024",
            "seed": 7,
        },
    )
    assert response.status_code == 200

    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2
    # AR cap writes the 1024x1024 t2i grid budget, not the YAML ceiling.
    assert captured[0].max_tokens == 1281
    assert captured[0].extra_args["target_h"] == 1024
    assert captured[0].extra_args["target_w"] == 1024
    assert captured[1].height == 1024
    assert captured[1].width == 1024


def test_image_edits_async_omni_stage_configs_only(async_omni_stage_configs_only_client):
    """Regression: image edits accepts refactored AsyncOmni without stage_list."""
    img_bytes = make_test_image_bytes((16, 16))
    response = async_omni_stage_configs_only_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "size": "auto",
        },
    )
    assert response.status_code == 200
    engine = async_omni_stage_configs_only_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2


def _parse_sse_payloads(body: str):
    payloads = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: ") :]
        payloads.append(data if data == "[DONE]" else json.loads(data))
    return payloads


def test_image_edits_streaming_returns_ar_delta_then_image(streaming_image_edit_client):
    img_bytes = make_test_image_bytes((16, 16))
    response = streaming_image_edit_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "size": "auto",
            "stream": "true",
            "output_format": "png",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    payloads = _parse_sse_payloads(response.text)
    assert [p["type"] if isinstance(p, dict) and "type" in p else p for p in payloads] == [
        "ar_delta",
        "ar_delta",
        "image",
        "[DONE]",
    ]
    assert payloads[0]["delta"] == "recap"
    assert payloads[0]["index"] == 0
    assert payloads[1]["delta"] == " done"
    assert payloads[2]["output_format"] == "png"
    assert payloads[2]["size"] == "32x24"

    image_payload = payloads[2]["data"][0]
    img = Image.open(io.BytesIO(base64.b64decode(image_payload["b64_json"])))
    assert img.size == (32, 24)


def test_image_edits_streaming_ar_delta_chunks_include_index(streaming_image_edit_client):
    async def generate_multi_output_delta(
        prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs
    ):
        yield MockStageResult(stage_id=0, final_output_type="text", texts=["first", "second"])
        yield MockStageResult(
            stage_id=1,
            final_output_type="image",
            images=[Image.new("RGB", (32, 24), color="purple")],
        )

    streaming_image_edit_client.app.state.engine_client.generate = generate_multi_output_delta
    img_bytes = make_test_image_bytes((16, 16))
    response = streaming_image_edit_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "stream": "true",
        },
    )

    assert response.status_code == 200
    payloads = _parse_sse_payloads(response.text)
    assert [(payloads[0]["index"], payloads[0]["delta"]), (payloads[1]["index"], payloads[1]["delta"])] == [
        (0, "first"),
        (1, "second"),
    ]


def test_image_edits_streaming_errors_without_final_image(streaming_image_edit_client):
    async def generate_without_image(prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
        yield MockStageResult(stage_id=0, final_output_type="text", text="recap")

    streaming_image_edit_client.app.state.engine_client.generate = generate_without_image
    img_bytes = make_test_image_bytes((16, 16))
    response = streaming_image_edit_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "stream": "true",
        },
    )

    assert response.status_code == 200
    payloads = _parse_sse_payloads(response.text)
    assert payloads[0]["type"] == "ar_delta"
    assert payloads[1]["object"] == "error"
    assert "without a final image" in payloads[1]["error"]["message"]
    assert payloads[2] == "[DONE]"


def test_image_edits_streaming_errors_on_empty_final_image(streaming_image_edit_client):
    async def generate_empty_image(prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
        yield MockStageResult(stage_id=0, final_output_type="text", text="recap")
        yield MockStageResult(stage_id=1, final_output_type="image", images=[])

    streaming_image_edit_client.app.state.engine_client.generate = generate_empty_image
    img_bytes = make_test_image_bytes((16, 16))
    response = streaming_image_edit_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "stream": "true",
        },
    )

    assert response.status_code == 200
    payloads = _parse_sse_payloads(response.text)
    assert payloads[0]["type"] == "ar_delta"
    assert payloads[1]["object"] == "error"
    assert "empty final image" in payloads[1]["error"]["message"]
    assert payloads[2] == "[DONE]"


def test_image_edits_streaming_guardrail_error_uses_400(streaming_image_edit_client):
    async def generate_guardrail_error(prompt, request_id, sampling_params=None, sampling_params_list=None, **kwargs):
        raise GuardrailViolationError("Input was blocked by Cosmos3 guardrails.")
        yield MockStageResult(stage_id=1, final_output_type="image", images=[])  # pragma: no cover

    streaming_image_edit_client.app.state.engine_client.generate = generate_guardrail_error
    img_bytes = make_test_image_bytes((16, 16))
    response = streaming_image_edit_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "blocked prompt",
            "stream": "true",
        },
    )

    assert response.status_code == 200
    payloads = _parse_sse_payloads(response.text)
    assert payloads[0]["object"] == "error"
    assert payloads[0]["error"]["message"] == "Input was blocked by Cosmos3 guardrails."
    assert payloads[0]["error"]["type"] == "BadRequestError"
    assert payloads[0]["error"]["code"] == 400
    assert payloads[1] == "[DONE]"


def test_image_edits_streaming_rejects_single_stage(test_client):
    img_bytes = make_test_image_bytes((16, 16))
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "stream": "true",
        },
    )

    assert response.status_code == 400
    assert "multi-stage" in response.json()["detail"]


def test_image_edits_streaming_rejects_single_stage_before_loading_url(test_client):
    response = test_client.post(
        "/v1/images/edits",
        data={
            "prompt": "edit me",
            "url": "https://example.invalid/not-fetched.png",
            "stream": "true",
        },
    )

    assert response.status_code == 400
    assert "multi-stage" in response.json()["detail"]


def test_generate_images_returns_metrics_single_stage(test_client):
    """Single-stage /v1/images/generations copies getattr metrics onto the response."""
    stage_durations = {"queue_wait_ms": 1.0, "stage_0_gen_ms": 2.0}
    peak_memory_mb = 1024.0
    _stub_engine_generate_with_metrics(
        test_client.app.state.engine_client,
        stage_durations=stage_durations,
        peak_memory_mb=peak_memory_mb,
    )

    response = test_client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "n": 1, "size": "256x256"},
    )
    assert response.status_code == 200
    assert response.json()["metrics"] == {
        "stage_durations": stage_durations,
        "peak_memory_mb": peak_memory_mb,
    }


def test_generate_images_returns_metrics_multistage(async_omni_test_client):
    """Multi-stage /v1/images/generations unpacks generate_diffusion_images metrics."""
    stage_durations = {
        "queue_wait_ms": 1.0,
        "preprocess_ms": 2.0,
        "stage_0_gen_ms": 3.0,
        "stage_1_gen_ms": 4.0,
    }
    peak_memory_mb = 2048.0
    _stub_engine_generate_with_metrics(
        async_omni_test_client.app.state.engine_client,
        stage_durations=stage_durations,
        peak_memory_mb=peak_memory_mb,
    )

    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "n": 1, "size": "256x256"},
    )
    assert response.status_code == 200
    assert response.json()["metrics"] == {
        "stage_durations": stage_durations,
        "peak_memory_mb": peak_memory_mb,
    }


def test_generate_images_max_size_rejected(async_omni_test_client):
    """Test that a size exceeding max_generated_image_size returns 400."""
    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "size": "2048x2048",  # 4,194,304 pixels > max_generated_image_size (1,048,576)
        },
    )
    assert response.status_code == 400


def test_generate_multiple_images(test_client):
    """Test generating multiple images"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a dog",
            "n": 3,
            "size": "512x512",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["data"]) == 3

    # All images should be valid
    for img_data in data["data"]:
        assert "b64_json" in img_data
        img_bytes = base64.b64decode(img_data["b64_json"])
        img = Image.open(io.BytesIO(img_bytes))
        assert img.format == "PNG"


def test_with_negative_prompt(test_client):
    """Test with negative prompt"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "beautiful landscape",
            "negative_prompt": "blurry, low quality",
            "size": "1024x1024",
        },
    )
    assert response.status_code == 200


def test_with_seed(test_client):
    """Test with seed for reproducibility"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a tree",
            "seed": 42,
            "size": "1024x1024",
        },
    )
    assert response.status_code == 200


def test_with_seed_zero(test_client):
    """Test with seed=0 for reproducibility"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a tree",
            "seed": 0,
            "size": "1024x1024",
        },
    )
    assert response.status_code == 200
    engine = test_client.app.state.engine_client
    captured = engine.captured_sampling_params_list[0]
    # Verify that seed=0 is correctly passed
    assert captured.seed == 0, (
        f"Expected seed=0, but got seed={captured.seed}. This indicates the bug where seed=0 is treated as falsy."
    )


def test_with_custom_parameters(test_client):
    """Test with custom diffusion parameters"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a mountain",
            "size": "1024x1024",
            "num_inference_steps": 100,
            "true_cfg_scale": 5.5,
            "seed": 123,
        },
    )
    assert response.status_code == 200


def test_flow_shift_forwarded_to_extra_args(test_client):
    """flow_shift must reach the diffusion sampling params via extra_args.

    Regression: ``ImageGenerationRequest`` had no ``flow_shift`` field and the
    single-stage handler never forwarded it, so a request like
    ``{"flow_shift": 10.0}`` was silently dropped and Cosmos3 T2I always ran at
    its hardcoded per-mode default shift. The pipeline reads
    ``extra_args["flow_shift"]`` (via ``_get_sp_param``), so it must land there.
    """
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a robot in a lab",
            "size": "960x960",
            "num_inference_steps": 50,
            "guidance_scale": 4.0,
            "flow_shift": 10.0,
        },
    )
    assert response.status_code == 200
    captured = test_client.app.state.engine_client.captured_sampling_params_list[0]
    assert captured.extra_args["flow_shift"] == 10.0


def test_flow_shift_absent_when_not_requested(test_client):
    """Omitting flow_shift must not inject an override, so the pipeline keeps
    its per-mode default (e.g. Cosmos3 T2I shift=3.0)."""
    response = test_client.post(
        "/v1/images/generations",
        json={"prompt": "a tree", "size": "1024x1024"},
    )
    assert response.status_code == 200
    captured = test_client.app.state.engine_client.captured_sampling_params_list[0]
    assert "flow_shift" not in (captured.extra_args or {})


def test_invalid_size(test_client):
    """Test with invalid size parameter - rejected by Pydantic"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "size": "invalid",
        },
    )
    # Pydantic validation errors return 422 (Unprocessable Entity)
    # "invalid" has no "x" so Pydantic rejects it
    assert response.status_code == 422
    # Check error detail contains size validation message
    detail = str(response.json()["detail"])
    assert "size" in detail.lower() or "invalid" in detail.lower()


def test_invalid_size_parse_error(test_client):
    """Test with malformed size - passes Pydantic but fails parse_size()"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "size": "1024x",  # Has "x" so Pydantic accepts, but parse_size() rejects
        },
    )
    # parse_size() raises ValueError → endpoint converts to 400 (Bad Request)
    assert response.status_code == 400
    detail = str(response.json()["detail"])
    assert "size" in detail.lower() or "invalid" in detail.lower()


def test_missing_prompt(test_client):
    """Test with missing required prompt field"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "size": "1024x1024",
        },
    )
    # Pydantic validation error
    assert response.status_code == 422


def test_invalid_n_parameter(test_client):
    """Test with invalid n parameter (out of range)"""
    # n < 1
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "n": 0,
        },
    )
    assert response.status_code == 422

    # n > 10
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "n": 11,
        },
    )
    assert response.status_code == 422


def test_url_response_format_not_supported(test_client):
    """Test that URL format returns error"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
            "response_format": "url",
        },
    )
    # Pydantic validation errors return 422 (Unprocessable Entity)
    assert response.status_code == 422
    # Check error mentions response_format or b64_json
    detail = str(response.json()["detail"])
    assert "b64_json" in detail.lower() or "response" in detail.lower()


def test_model_not_loaded():
    """Test error when diffusion engine is not initialized"""
    from fastapi import FastAPI

    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)
    # Don't set diffusion_engine to simulate uninitialized state
    app.state.diffusion_engine = None

    client = TestClient(app)
    response = client.post(
        "/v1/images/generations",
        json={
            "prompt": "a cat",
        },
    )
    assert response.status_code == 503
    assert "not initialized" in response.json()["detail"].lower()


def test_different_image_sizes(test_client):
    """Test various valid image sizes"""
    sizes = ["256x256", "512x512", "1024x1024", "1792x1024", "1024x1792"]

    for size in sizes:
        response = test_client.post(
            "/v1/images/generations",
            json={
                "prompt": "a test image",
                "size": size,
            },
        )
        assert response.status_code == 200, f"Failed for size {size}"


def test_parameter_validation():
    """Test Pydantic model validation"""
    from vllm_omni.entrypoints.openai.protocol.images import ImageGenerationRequest

    # Valid request - optional parameters default to None
    req = ImageGenerationRequest(prompt="test")
    assert req.prompt == "test"
    assert req.n == 1
    assert req.model is None
    assert req.size is None  # Engine will use model defaults
    assert req.num_inference_steps is None  # Engine will use model defaults
    assert req.true_cfg_scale is None  # Engine will use model defaults

    # Invalid num_inference_steps (out of range)
    with pytest.raises(ValueError):
        ImageGenerationRequest(prompt="test", num_inference_steps=0)

    with pytest.raises(ValueError):
        ImageGenerationRequest(prompt="test", num_inference_steps=201)

    # Invalid guidance_scale (out of range)
    with pytest.raises(ValueError):
        ImageGenerationRequest(prompt="test", guidance_scale=-1.0)

    with pytest.raises(ValueError):
        ImageGenerationRequest(prompt="test", guidance_scale=21.0)

    for flow_shift in [float("nan"), float("inf"), float("-inf"), 0.0, -2.0]:
        with pytest.raises(ValueError):
            ImageGenerationRequest(prompt="test", flow_shift=flow_shift)

    # Invalid layers for layered models (must stay within the backend-supported range)
    with pytest.raises(ValueError):
        ImageGenerationRequest(prompt="test", layers=1)

    with pytest.raises(ValueError):
        ImageGenerationRequest(prompt="test", layers=11)


# Pass-Through Tests


def test_parameters_passed_through(test_client, mock_async_diffusion):
    """Verify all parameters passed through without modification"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "test",
            "num_inference_steps": 100,
            "guidance_scale": 7.5,
            "true_cfg_scale": 3.0,
            "seed": 42,
        },
    )
    assert response.status_code == 200

    assert mock_async_diffusion.generate_calls == 1
    captured = mock_async_diffusion.captured_sampling_params_list[0]
    assert captured.num_inference_steps == 100
    assert captured.guidance_scale == 7.5
    assert captured.true_cfg_scale == 3.0
    assert captured.seed == 42


def test_model_field_omitted_works(test_client):
    """Test that omitting model field works"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "test",
            "size": "1024x1024",
            # model field omitted
        },
    )
    assert response.status_code == 200


def test_generate_images_rejects_model_mismatch(test_client):
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "test",
            "model": "Qwen/Qwen-Image-2512",
            "size": "1024x1024",
        },
    )
    assert response.status_code == 400
    assert "model mismatch" in response.json()["detail"].lower()


@pytest.mark.parametrize("endpoint", ["generations", "edits"])
@pytest.mark.parametrize("model", [None, "auto", "Qwen/Qwen-Image", "image-alias", "missing-model"])
def test_image_endpoints_check_all_served_model_names(test_client, mock_async_diffusion, endpoint, model):
    from vllm.entrypoints.openai.models.protocol import BaseModelPath

    test_client.app.state.openai_serving_models.base_model_paths.append(
        BaseModelPath(name="image-alias", model_path="Qwen/Qwen-Image")
    )
    listed = test_client.get("/v1/models").json()
    assert {entry["id"] for entry in listed["data"]} == {"Qwen/Qwen-Image", "image-alias"}
    payload = {"prompt": "a blue square"}
    if model is not None:
        payload["model"] = model
    if endpoint == "edits":
        response = test_client.post(
            "/v1/images/edits", data=payload, files={"image": ("image.png", make_test_image_bytes(), "image/png")}
        )
    else:
        response = test_client.post("/v1/images/generations", json=payload)
    assert response.status_code == (400 if model == "missing-model" else 200)
    assert mock_async_diffusion.generate_calls == (0 if model == "missing-model" else 1)


@pytest.mark.parametrize(
    ("output_format", "expected_pil_format"),
    [("png", "PNG"), ("jpeg", "JPEG"), ("webp", "WEBP")],
)
def test_image_file_response_format_multiple(test_client, output_format, expected_pil_format):
    """Test response_format=file with n>1 returns ZIP archive"""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a dog",
            "n": 3,
            "response_format": "file",
            "output_format": output_format,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers.get("content-disposition", "")
    assert ".zip" in response.headers.get("content-disposition", "")

    # Verify it's a valid ZIP with 3 correctly labelled image files
    import zipfile

    zip_buffer = io.BytesIO(response.content)
    with zipfile.ZipFile(zip_buffer, "r") as zf:
        files = zf.namelist()
        assert len(files) == 3
        assert all(f.endswith(f".{output_format}") for f in files)

        # Verify each file's bytes match its advertised format
        for filename in files:
            img_bytes = zf.read(filename)
            img = Image.open(io.BytesIO(img_bytes))
            assert img.format == expected_pil_format


@pytest.mark.parametrize(
    ("output_format", "expected_media_type", "expected_pil_format"),
    [
        ("png", "image/png", "PNG"),
        ("jpg", "image/jpeg", "JPEG"),
        ("jpeg", "image/jpeg", "JPEG"),
        ("webp", "image/webp", "WEBP"),
    ],
)
def test_image_file_response_format_single(test_client, output_format, expected_media_type, expected_pil_format):
    """Test response_format=file with n=1 returns a single image file."""
    response = test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a dog",
            "n": 1,
            "response_format": "file",
            "output_format": output_format,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == expected_media_type
    assert "attachment" in response.headers.get("content-disposition", "")
    assert f".{output_format}" in response.headers.get("content-disposition", "")

    img = Image.open(io.BytesIO(response.content))
    assert img.format == expected_pil_format


@pytest.mark.parametrize("image_count", [1, 2])
def test_image_file_response_preserves_encoded_png_without_base64(async_omni_test_client, monkeypatch, image_count):
    import base64
    import zipfile

    images = [Image.new("RGBA", (256, 256), (40, 90, 170, 80 + index)) for index in range(image_count)]
    async_omni_test_client.app.state.engine_client._images = images
    request = {"prompt": "a dog", "n": image_count, "output_format": "png", "output_compression": 100}
    json_response = async_omni_test_client.post("/v1/images/generations", json=request)
    assert json_response.status_code == 200
    expected = [base64.b64decode(image["b64_json"]) for image in json_response.json()["data"]]
    assert len(expected) == image_count

    def reject_base64(*args, **kwargs):
        pytest.fail("File responses should not encode image bytes as base64")

    monkeypatch.setattr("vllm_omni.entrypoints.openai.api_server.encode_image_base64_with_compression", reject_base64)
    file_response = async_omni_test_client.post("/v1/images/generations", json={**request, "response_format": "file"})
    assert file_response.status_code == 200
    assert int(file_response.headers["content-length"]) == len(file_response.content)
    if image_count == 1:
        assert file_response.headers["content-type"] == "image/png"
        assert file_response.content == expected[0]
    else:
        assert file_response.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(file_response.content)) as archive:
            assert archive.namelist() == ["image_0.png", "image_1.png"]
            assert [archive.read(name) for name in archive.namelist()] == expected
    with Image.open(io.BytesIO(expected[0])) as image:
        assert image.mode == "RGBA"
        assert image.tobytes() == images[0].tobytes()


@pytest.mark.parametrize(
    ("output_format", "image_count", "expected_media_type", "expected_pil_format"),
    [
        ("jpeg", 1, "image/jpeg", "JPEG"),
        ("webp", 2, "application/zip", "WEBP"),
    ],
)
def test_multistage_image_file_response_uses_requested_format(
    async_omni_test_client,
    output_format,
    image_count,
    expected_media_type,
    expected_pil_format,
):
    engine = async_omni_test_client.app.state.engine_client
    engine._images = [Image.new("RGB", (16, 16), color="green") for _ in range(image_count)]

    response = async_omni_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a dog",
            "n": image_count,
            "response_format": "file",
            "output_format": output_format,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == expected_media_type
    if image_count == 1:
        assert f".{output_format}" in response.headers["content-disposition"]
        assert Image.open(io.BytesIO(response.content)).format == expected_pil_format
        return

    import zipfile

    with zipfile.ZipFile(io.BytesIO(response.content), "r") as archive:
        filenames = archive.namelist()
        assert len(filenames) == image_count
        assert all(filename.endswith(f".{output_format}") for filename in filenames)
        for filename in filenames:
            assert Image.open(io.BytesIO(archive.read(filename))).format == expected_pil_format


def make_test_image_bytes(size=(64, 64)) -> bytes:
    img = Image.new(
        "RGB",
        size,
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_image_edit_images_processing(async_omni_test_client, monkeypatch):
    img_bytes_1 = make_test_image_bytes((16, 16))
    img_bytes_2 = make_test_image_bytes((32, 32))

    # Only the generated 64x64 image should need encoding.
    save = Image.Image.save

    def save_output(image, *args, **kwargs):
        assert image.size == (64, 64)
        return save(image, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", save_output)
        response = async_omni_test_client.post(
            "/v1/images/edits",
            files=[
                ("image", img_bytes_1),
                ("image", img_bytes_2),
            ],
            data={"prompt": "hello world."},
        )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_prompt = engine.captured_prompt
    processed_images = captured_prompt["multi_modal_data"]["image"]
    assert len(processed_images) == 2
    assert isinstance(processed_images[0], Image.Image)
    assert isinstance(processed_images[1], Image.Image)
    assert processed_images[0].size == (16, 16)
    assert processed_images[1].size == (32, 32)

    # uploadfile with image[] key
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[
            ("image[]", img_bytes_2),
            ("image[]", img_bytes_1),
        ],
        data={"prompt": "hello world."},
    )

    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_prompt = engine.captured_prompt
    processed_images = captured_prompt["multi_modal_data"]["image"]
    assert len(processed_images) == 2
    assert isinstance(processed_images[0], Image.Image)
    assert isinstance(processed_images[1], Image.Image)
    assert processed_images[0].size == (32, 32)
    assert processed_images[1].size == (16, 16)

    # base64 url
    buf1 = io.BytesIO()
    img1 = Image.new("RGB", (16, 16))
    img1.save(buf1, format="PNG")
    b64_1 = "data:image/png;base64," + base64.b64encode(buf1.getvalue()).decode()

    buf2 = io.BytesIO()
    img2 = Image.new("RGB", (24, 24))
    img2.save(buf2, format="PNG")
    b64_2 = "data:image/png;base64," + base64.b64encode(buf2.getvalue()).decode()

    response = async_omni_test_client.post(
        "/v1/images/edits",
        data={
            "prompt": "hello from base64",
            "url": [b64_1, b64_2],
        },
    )
    assert response.status_code == 200
    processed_images = engine.captured_prompt["multi_modal_data"]["image"]
    assert len(processed_images) == 2
    assert isinstance(processed_images[0], Image.Image)
    assert isinstance(processed_images[1], Image.Image)
    assert processed_images[0].size == (16, 16)
    assert processed_images[1].size == (24, 24)


def test_image_edit_rejects_oversized_http_url_before_decode(async_omni_test_client, monkeypatch):
    async_client = media_input.httpx.AsyncClient

    def _client_factory(*args, **kwargs):
        return async_client(
            *args,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    headers={"content-length": "5"},
                    content=b"12345",
                )
            ),
            **kwargs,
        )

    monkeypatch.setattr(image_helpers, "MAX_IMAGE_INPUT_BYTES", 4)
    monkeypatch.setattr(media_input.httpx, "AsyncClient", _client_factory)

    response = async_omni_test_client.post(
        "/v1/images/edits",
        data={"prompt": "reject oversized input", "url": "https://93.184.216.34/large.png"},
    )

    assert response.status_code == 400
    assert "exceeds" in response.json()["detail"]
    assert async_omni_test_client.app.state.engine_client.captured_prompt is None


def test_image_edit_rejects_multiple_images_when_model_does_not_support_them(async_omni_test_client):
    img_bytes_1 = make_test_image_bytes((16, 16))
    img_bytes_2 = make_test_image_bytes((32, 32))

    engine = async_omni_test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(supports_multimodal_inputs=False)

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[
            ("image", img_bytes_1),
            ("image", img_bytes_2),
        ],
        data={"prompt": "hello world."},
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"] == "Received multiple input images. Only a single image is supported by this model."
    )
    assert engine.captured_prompt is None


def test_image_edit_rejects_model_mismatch(test_client):
    img_bytes = make_test_image_bytes((16, 16))
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "edit me",
            "model": "Qwen/Qwen-Image-Edit",
        },
    )
    assert response.status_code == 400
    assert "model mismatch" in response.json()["detail"].lower()


@pytest.mark.parametrize("num_images", [4, 5, 10])
def test_image_edit_accepts_qwen_image_21_references(async_omni_test_client, num_images):
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    engine = async_omni_test_client.app.state.engine_client
    engine.od_config = get_diffusion_model_metadata("QwenImage21Pipeline")
    sizes = [(16 + i, 16 + i) for i in range(num_images)]

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes(size)) for size in sizes],
        data={"prompt": "Combine all reference images into one scene."},
    )

    assert response.status_code == 200
    images = engine.captured_prompt["multi_modal_data"]["image"]
    assert [image.size for image in images] == sizes


def test_image_edit_rejects_eleven_qwen_image_21_references_before_loading(async_omni_test_client, monkeypatch):
    from unittest.mock import AsyncMock

    import vllm_omni.entrypoints.openai.api_server as api_server_module
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    engine = async_omni_test_client.app.state.engine_client
    engine.od_config = get_diffusion_model_metadata("QwenImage21Pipeline")
    load = AsyncMock(side_effect=AssertionError("Over-limit images must not be loaded"))
    monkeypatch.setattr(api_server_module, "_load_input_images", load)

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((16, 16))) for _ in range(11)],
        data={"prompt": "Combine all reference images into one scene."},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Received 11 input images. At most 10 images are supported by this model."
    assert engine.captured_prompt is None
    load.assert_not_called()


def test_image_edit_rejects_too_many_images_for_qwen_image_edit_2511(async_omni_test_client):
    engine = async_omni_test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=4,
    )

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
        ],
        data={"prompt": "hello world."},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Received 5 input images. At most 4 images are supported by this model."
    assert engine.captured_prompt is None


def test_image_edit_rejects_too_many_images_for_qwen_image_edit_2511_before_loading(
    async_omni_test_client, monkeypatch: pytest.MonkeyPatch
):
    import vllm_omni.entrypoints.openai.api_server as api_server_module

    engine = async_omni_test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=4,
    )

    def _fail_load(*args, **kwargs):
        raise AssertionError("_load_input_images should not run for over-limit requests")

    monkeypatch.setattr(api_server_module, "_load_input_images", _fail_load)

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
            ("image", make_test_image_bytes((16, 16))),
        ],
        data={"prompt": "hello world."},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Received 5 input images. At most 4 images are supported by this model."
    assert engine.captured_prompt is None


def test_image_edit_ignores_mock_like_multimodal_limit(async_omni_test_client):
    engine = async_omni_test_client.app.state.engine_client
    engine.get_diffusion_od_config = lambda: SimpleNamespace(
        supports_multimodal_inputs=SimpleNamespace(),
        max_multimodal_image_inputs=SimpleNamespace(),
    )

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((16, 16)))],
        data={"prompt": "hello world."},
    )

    assert response.status_code == 200
    captured_prompt = engine.captured_prompt
    assert captured_prompt is not None
    # Multi-stage path uses "img2img" key for single reference image
    processed_images = captured_prompt["multi_modal_data"]["img2img"]
    assert isinstance(processed_images, Image.Image)
    assert processed_images.size == (16, 16)


def test_image_edit_parameter_pass(async_omni_test_client):
    img_bytes_1 = make_test_image_bytes((16, 16))

    # uploadfile with image key
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "size": "16x24",
            "output_format": "jpeg",
            "num_inference_steps": 20,
            "guidance_scale": 8.0,
            "guidance_scale_2": 2.0,
            "seed": 1234,
            "negative_prompt": "negative",
            "n": 2,
        },
    )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_prompt = engine.captured_prompt
    captured_sampling_params = engine.captured_sampling_params_list[-1]

    assert captured_prompt["prompt"] == "hello world."
    assert captured_prompt["negative_prompt"] == "negative"
    assert captured_sampling_params.num_inference_steps == 20
    assert captured_sampling_params.guidance_scale == 8.0
    assert captured_sampling_params.guidance_scale_2 == 2.0
    assert captured_sampling_params.seed == 1234
    assert captured_sampling_params.num_outputs_per_prompt == 2
    assert captured_sampling_params.width == 16
    assert captured_sampling_params.height == 24

    data = response.json()
    # All images should be valid
    for img_data in data["data"]:
        assert "b64_json" in img_data
        img_bytes = base64.b64decode(img_data["b64_json"])
        img = Image.open(io.BytesIO(img_bytes))
        assert img.format.lower() == "jpeg"
        assert data["output_format"] == "jpeg"
        assert data["size"] == "64x64"


def test_image_edit_layers_and_resolution(async_omni_test_client):
    """Test layers and resolution parameters for layered models."""
    img_bytes = make_test_image_bytes((16, 16))

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "decompose into layers",
            "layers": 4,
            "resolution": 1024,
        },
    )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_sampling_params = engine.captured_sampling_params_list[-1]
    assert captured_sampling_params.layers == 4
    assert captured_sampling_params.resolution == 1024


def test_image_edit_resolution_auto_size(async_omni_test_client):
    """Test that size='auto' with resolution lets pipeline calculate dimensions."""
    img_bytes = make_test_image_bytes((16, 16))

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "test",
            "size": "auto",
            "resolution": 640,
        },
    )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_sampling_params = engine.captured_sampling_params_list[-1]
    # When resolution is set with size=auto, width/height should be None
    # to let pipeline calculate based on resolution
    assert captured_sampling_params.width is None
    assert captured_sampling_params.height is None
    assert captured_sampling_params.resolution == 640


def test_image_edit_invalid_resolution(async_omni_test_client):
    """Test that invalid resolution values are rejected with 400."""
    img_bytes = make_test_image_bytes((16, 16))

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "test",
            "resolution": 512,  # Invalid, only 640 or 1024 are supported
        },
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Invalid resolution" in detail
    assert "512" in detail


def test_image_edit_invalid_layers(async_omni_test_client):
    """Test that layered image edits reject out-of-range layers with 400."""
    img_bytes = make_test_image_bytes((16, 16))

    # Test layers below the supported range
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "test",
            "layers": 1,
        },
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Invalid layers" in detail
    assert "layers must be between 2 and 10 inclusive" in detail

    # Test layers above the supported range
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "test",
            "layers": 11,
        },
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Invalid layers" in detail
    assert "layers must be between 2 and 10 inclusive" in detail


def test_image_edit_resolution_and_size_conflict(async_omni_test_client):
    """Test that providing both resolution and explicit size raises 400."""
    img_bytes = make_test_image_bytes((16, 16))

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes)],
        data={
            "prompt": "test",
            "resolution": 1024,
            "size": "512x512",  # Conflict: both resolution and explicit size
        },
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Cannot specify both" in detail
    assert "resolution" in detail
    assert "size" in detail


def test_image_edit_parameter_default(async_omni_test_client):
    img_bytes_1 = make_test_image_bytes((24, 16))

    # uploadfile with image key
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "size": "auto",
        },
    )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_sampling_params = engine.captured_sampling_params_list[-1]

    # size="auto" on multi-stage pipelines deliberately leaves the diffusion
    # stages sampling_params width/height unset so AR-driven pipelines (e.g.
    # HunyuanImage-3.0) can let ar2diffusion override the final bucket from
    # the AR-predicted ratio token; see
    # test_image_edits_size_auto_preserves_bridge_size for the contract.
    # Single-stage diffusion (test_image_edit_parameter_default_single_stage)
    # still pins width/height to the input image size via api_servers
    # gen_params, which is unchanged.
    assert captured_sampling_params.width is None
    assert captured_sampling_params.height is None
    assert captured_sampling_params.num_outputs_per_prompt == 1
    assert captured_sampling_params.num_inference_steps == 4
    assert captured_sampling_params.guidance_scale == 7.5
    assert captured_sampling_params.generator_device == "cpu"

    # Test that a size exceeding max_generated_image_size returns 400
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "size": "2048x2048",  # 4,194,304 pixels > max_generated_image_size (1,048,576)
        },
    )
    assert response.status_code == 400


def test_image_edit_parameter_default_single_stage(test_client):
    img_bytes_1 = make_test_image_bytes((24, 16))

    # uploadfile with image key
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
        },
    )
    assert response.status_code == 200
    engine = test_client.app.state.engine_client
    captured_sampling_params = engine.captured_sampling_params_list[0]

    assert captured_sampling_params.width == 24
    assert captured_sampling_params.height == 16
    assert (captured_sampling_params.height_not_provided, captured_sampling_params.width_not_provided) == (True, True)
    assert captured_sampling_params.num_outputs_per_prompt == 1
    assert captured_sampling_params.num_inference_steps == 4
    assert captured_sampling_params.guidance_scale == 7.5
    assert captured_sampling_params.generator_device == "cpu"

    # Size exceeding max_generated_image_size (1024*1792) returns 400
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "size": "2048x2048",
        },
    )
    assert response.status_code == 400


def test_image_edit_explicit_size_marks_canvas_provided_single_stage(test_client):
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((24, 16)))],
        data={"prompt": "hello world.", "size": "16x24"},
    )

    assert response.status_code == 200
    sampling = test_client.app.state.engine_client.captured_sampling_params_list[0]
    assert (sampling.height, sampling.width) == (24, 16)
    assert (sampling.height_not_provided, sampling.width_not_provided) == (False, False)


def test_image_edit_response_size_reports_generated_image_single_stage(test_client):
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((24, 16)))],
        data={"prompt": "hello world.", "size": "16x24"},
    )

    assert response.status_code == 200
    assert response.json()["size"] == "64x64"


def test_generate_images_response_size_reports_generated_image(test_client):
    response = test_client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "n": 1, "size": "1024x1024"},
    )

    assert response.status_code == 200
    assert response.json()["size"] == "64x64"


def test_image_edit_compression_jpeg(test_client):
    img_bytes_1 = make_test_image_bytes((16, 16))
    # uploadfile with image key
    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={"prompt": "hello world.", "output_format": "jpeg", "output_compression": 100},
    )
    assert response.status_code == 200
    data = response.json()
    img_bytes_100 = base64.b64decode(data["data"][0]["b64_json"])
    img = Image.open(io.BytesIO(img_bytes_100))
    assert img.format.lower() == "jpeg"

    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "output_format": "jpeg",
            "output_compression": 50,
        },
    )
    assert response.status_code == 200
    data = response.json()
    img_bytes_50 = base64.b64decode(data["data"][0]["b64_json"])

    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "output_format": "jpeg",
            "output_compression": 10,
        },
    )
    assert response.status_code == 200
    data = response.json()
    img_bytes_10 = base64.b64decode(data["data"][0]["b64_json"])

    assert len(img_bytes_10) < len(img_bytes_50)
    assert len(img_bytes_50) < len(img_bytes_100)


def test_image_edit_rgba_output_converts_to_jpeg(async_omni_rgba_test_client):
    img_bytes_1 = make_test_image_bytes((16, 16))

    response = async_omni_rgba_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "output_format": "jpeg",
        },
    )
    assert response.status_code == 200

    data = response.json()
    img_bytes = base64.b64decode(data["data"][0]["b64_json"])
    img = Image.open(io.BytesIO(img_bytes))
    assert img.format.lower() == "jpeg"
    assert img.mode == "RGB"
    assert data["output_format"] == "jpeg"


def test_image_edit_compression_png(async_omni_test_client):
    img_bytes_1 = make_test_image_bytes((16, 16))
    # uploadfile with image key
    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={"prompt": "hello world.", "output_format": "PNG", "output_compression": 100},
    )
    assert response.status_code == 200
    data = response.json()
    img_bytes_100 = base64.b64decode(data["data"][0]["b64_json"])
    img = Image.open(io.BytesIO(img_bytes_100))
    assert img.format.lower() == "png"

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "output_format": "PNG",
            "output_compression": 50,
        },
    )
    assert response.status_code == 200
    data = response.json()
    img_bytes_50 = base64.b64decode(data["data"][0]["b64_json"])

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "hello world.",
            "output_format": "PNG",
            "output_compression": 10,
        },
    )
    assert response.status_code == 200
    data = response.json()
    img_bytes_10 = base64.b64decode(data["data"][0]["b64_json"])

    assert len(img_bytes_10) < len(img_bytes_50)
    assert len(img_bytes_50) < len(img_bytes_100)


def test_image_edit_with_seed_zero(async_omni_test_client):
    """Test that seed=0 is correctly handled in image editing.

    Previously, seed=0 was incorrectly replaced by a random seed due to the
    falsy value check using `or` operator. This test ensures seed=0 is
    properly passed through to the sampling parameters in image editing.
    """
    img_bytes_1 = make_test_image_bytes((16, 16))

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "edit this image",
            "seed": 0,
        },
    )
    assert response.status_code == 200
    engine = async_omni_test_client.app.state.engine_client
    captured_sampling_params = engine.captured_sampling_params_list[-1]
    # Verify that seed=0 is correctly passed
    assert captured_sampling_params.seed == 0, (
        f"Expected seed=0, but got seed={captured_sampling_params.seed}. "
        "This indicates the bug where seed=0 is treated as falsy."
    )


def test_image_edits_returns_metrics_single_stage(test_client):
    """Single-stage /v1/images/edits copies getattr metrics onto the response."""
    stage_durations = {"queue_wait_ms": 1.0, "stage_0_gen_ms": 2.0}
    peak_memory_mb = 1024.0
    _stub_engine_generate_with_metrics(
        test_client.app.state.engine_client,
        stage_durations=stage_durations,
        peak_memory_mb=peak_memory_mb,
    )

    response = test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((16, 16)))],
        data={"prompt": "edit me"},
    )
    assert response.status_code == 200
    assert response.json()["metrics"] == {
        "stage_durations": stage_durations,
        "peak_memory_mb": peak_memory_mb,
    }


def test_image_edits_returns_metrics_multistage(async_omni_test_client):
    """Multi-stage /v1/images/edits unpacks generate_diffusion_images metrics."""
    stage_durations = {
        "queue_wait_ms": 1.0,
        "preprocess_ms": 2.0,
        "ar2diffusion_ms": 3.0,
        "stage_0_gen_ms": 4.0,
        "stage_1_gen_ms": 5.0,
    }
    peak_memory_mb = 2048.0
    _stub_engine_generate_with_metrics(
        async_omni_test_client.app.state.engine_client,
        stage_durations=stage_durations,
        peak_memory_mb=peak_memory_mb,
    )

    response = async_omni_test_client.post(
        "/v1/images/edits",
        files=[("image", make_test_image_bytes((16, 16)))],
        data={"prompt": "edit me"},
    )
    assert response.status_code == 200
    assert response.json()["metrics"] == {
        "stage_durations": stage_durations,
        "peak_memory_mb": peak_memory_mb,
    }


def test_image_edit_with_seed_zero_single_stage(test_client):
    """Test that seed=0 is correctly handled in image editing (single stage).

    Test seed=0 handling in image editing with single stage path.
    """
    img_bytes_1 = make_test_image_bytes((16, 16))

    response = test_client.post(
        "/v1/images/edits",
        files=[("image", img_bytes_1)],
        data={
            "prompt": "edit this image",
            "seed": 0,
        },
    )
    assert response.status_code == 200
    engine = test_client.app.state.engine_client
    captured_sampling_params = engine.captured_sampling_params_list[0]
    # Verify that seed=0 is correctly passed
    assert captured_sampling_params.seed == 0, (
        f"Expected seed=0, but got seed={captured_sampling_params.seed}. "
        "This indicates the bug where seed=0 is treated as falsy."
    )


def test_normalize_image():
    """Test _normalize_image with various input types"""
    import numpy as np

    from vllm_omni.entrypoints.openai.images.helpers import _normalize_image

    # Test PIL Image input
    img = Image.new("RGB", (64, 64), color="red")
    result = _normalize_image(img)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)

    # Test uint8 numpy array
    arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    result = _normalize_image(arr)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)

    # Test float [0, 1] numpy array
    arr = np.random.rand(64, 64, 3).astype(np.float32)
    result = _normalize_image(arr)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)

    # Test float [-1, 1] numpy array
    arr = np.random.rand(64, 64, 3).astype(np.float32) * 2 - 1
    result = _normalize_image(arr)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)

    # Test batch dimensions (1, 1, H, W, C)
    arr = np.random.randint(0, 255, (1, 1, 64, 64, 3), dtype=np.uint8)
    result = _normalize_image(arr)
    assert isinstance(result, Image.Image)
    assert result.size == (64, 64)


def test_extract_images_from_result():
    """Test _extract_images_from_result with various result formats"""
    import numpy as np

    from vllm_omni.entrypoints.openai.images.helpers import _extract_images_from_result

    # Test empty result
    class EmptyResult:
        pass

    empty_result = EmptyResult()
    images = _extract_images_from_result(empty_result)
    assert images == []

    # Test nested batch: [np.array(shape=(3, 64, 64, 3))]
    batch = np.random.randint(0, 255, (3, 1, 64, 64, 3), dtype=np.uint8)

    class BatchResult:
        def __init__(self):
            self.images = [batch]

    batch_result = BatchResult()
    images = _extract_images_from_result(batch_result)
    assert len(images) == 3
    assert all(isinstance(img, Image.Image) for img in images)
    assert all(img.size == (64, 64) for img in images)

    # Test result with "images" attribute set in __init__
    class DictRequestOutput:
        def __init__(self):
            self.images = [np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)]

    dict_result = DictRequestOutput()
    images = _extract_images_from_result(dict_result)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)

    # Test result with "images" attribute from an inner object
    class AttrRequestOutput:
        def __init__(self):
            self.images = [np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)]

    attr_result = AttrRequestOutput()
    images = _extract_images_from_result(attr_result)
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    assert images[0].size == (32, 32)


# ---------------------------------------------------------------------------
# _check_max_generated_image_size unit tests
# ---------------------------------------------------------------------------


def test_width_height_within_limit_passes():
    args = SimpleNamespace(max_generated_image_size=1024 * 1024)
    # Exactly at limit is allowed (> not >=)
    _check_max_generated_image_size(args, 1024, 1024)
    # Below limit
    _check_max_generated_image_size(args, 512, 512)


def test_width_height_exceeds_limit_raises_400():
    limit = 1024 * 1024
    args = SimpleNamespace(max_generated_image_size=limit)
    with pytest.raises(HTTPException) as exc_info:
        _check_max_generated_image_size(args, 1025, 1024)
    assert exc_info.value.status_code == HTTPStatus.BAD_REQUEST.value
    assert "1025x1024" in exc_info.value.detail
    assert str(limit) in exc_info.value.detail


def test_width_height_error_message_contains_size_hint():
    args = SimpleNamespace(max_generated_image_size=512 * 512)
    with pytest.raises(HTTPException) as exc_info:
        _check_max_generated_image_size(args, 1024, 512)
    assert "--max-generated-image-size" in exc_info.value.detail


def test_resolution_within_limit_passes():
    args = SimpleNamespace(max_generated_image_size=1024 * 1024)
    # Exactly at limit is allowed (> not >=): 1024*1024 == limit
    _check_max_generated_image_size(args, None, None, resolution=1024)
    # Below limit
    _check_max_generated_image_size(args, None, None, resolution=512)


def test_resolution_exceeds_limit_raises_400():
    limit = 1024 * 1024
    args = SimpleNamespace(max_generated_image_size=limit)
    with pytest.raises(HTTPException) as exc_info:
        _check_max_generated_image_size(args, None, None, resolution=1025)
    assert exc_info.value.status_code == HTTPStatus.BAD_REQUEST.value
    detail = exc_info.value.detail
    assert "1025" in detail
    assert "1025x1025" in detail
    assert str(limit) in detail


def test_image_edits_size_auto_preserves_bridge_size(async_omni_stage_configs_only_client):
    """size=auto must NOT pin the diffusion stage sampling_params.height/width.

    Regression: prior to the fix, edit_images resolved size=auto to the
    first input image dimensions and forwarded them through gen_params +
    extra_body to the diffusion stages sampling_params. AR-driven
    pipelines (e.g. HunyuanImage-3.0) rely on ar2diffusions
    bridge to override the final bucket via the AR-predicted ratio token,
    and the DiT pre_process_func only fills sampling_params from the
    bridge value when sampling_params.width is None (see
    pipeline_hunyuan_image3.py:290). Non-None width from the input image
    silently suppressed the AR decision, producing the wrong bucket
    (e.g. 1024x1024 square instead of the AR-decided 1280x720 landscape
    for multi-image fusion).

    Cross-pins the multi-image fix at the API level: 2 reference images
    with bot_task=think must produce 2 <img> placeholders in the captured
    AR prompt (build_prompt called with num_images=2).
    """
    img_a = make_test_image_bytes((32, 32))
    img_b = make_test_image_bytes((128, 64))
    response = async_omni_stage_configs_only_client.post(
        "/v1/images/edits",
        files=[("image", img_a), ("image", img_b)],
        data={
            "prompt": "fuse",
            "size": "auto",
            "bot_task": "think",
        },
    )
    assert response.status_code == 200, response.text

    engine = async_omni_stage_configs_only_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2

    diffusion_params = captured[1]
    assert diffusion_params.height is None, (
        f"size=auto leaked into diffusion sampling_params.height={diffusion_params.height}; "
        "must stay None so AR-driven pipelines can apply the bridges decision."
    )
    assert diffusion_params.width is None, (
        f"size=auto leaked into diffusion sampling_params.width={diffusion_params.width}; "
        "must stay None so AR-driven pipelines can apply the bridges decision."
    )

    KEY = "prompt"
    IMG = "<img>"
    captured_prompt = engine.captured_prompt
    if isinstance(captured_prompt, dict) and isinstance(captured_prompt.get("prompt"), str):
        assert captured_prompt["prompt"].count("<img>") == 2, (
            f"N=2 reference images must emit 2 <img> placeholders in AR prompt; got {captured_prompt[KEY].count(IMG)} -- prompt: {captured_prompt[KEY]!r}"
        )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Pre-existing gap, not introduced by this change: the /v1/images/edits route in "
        "api_server.py never calls resolve_stop_token_ids at all (grep: api_server.py has "
        "no stop_token_ids reference), so the AR stage keeps SamplingParams' default empty "
        "list. The omitted-bot_task fix landed in serving_chat.py, which is the only "
        "production caller; that path is covered by "
        "test_serving_chat_multistage_generation.py::"
        "test_build_multistage_generation_inputs_omitted_bot_task_matches_prompt_default. "
        "Wiring the images/edits route through the same seam needs a tokenizer in that "
        "scope and a decision on whether HunyuanImage3 it2i should resolve AR stop tokens "
        "unconditionally (today the whole AR block is gated on an explicit bot_task / "
        "use_system_prompt / system_prompt), so it is tracked separately."
    ),
)
def test_image_edits_omitted_bot_task_stop_tokens_match_prompt_default(
    async_omni_stage_configs_only_client,
):
    """Regression: an omitted bot_task must resolve identically for the AR
    prompt and its stop_token_ids.

    build_prompt/build_prompt_tokens default an omitted bot_task per-task
    (e.g. "think" for the base "it2i" task, since it isn't itself a key in
    _TASK_PRESETS). resolve_stop_token_ids must land on that same default
    to compute the matching stop set. Passing the raw (still-None) outer
    bot_task variable to resolve_stop_token_ids -- instead of mirroring
    build_kwargs's own omitted-or-not "bot_task" entry -- made it normalize
    bot_task=None instead of "think", so it fell through to the full
    <img_ratio_*> stop range instead of the think/recaption-only pair.

    An explicit (non-"auto") size is required to reach this: with
    need_ratio=True (size="auto"), resolve_stop_token_ids returns the full
    ratio range regardless of bot_task, so the two code paths only visibly
    disagree once a concrete size selects the narrower think/recaption stop
    set.
    """
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS,
    )

    img = make_test_image_bytes((64, 64))
    response = async_omni_stage_configs_only_client.post(
        "/v1/images/edits",
        files=[("image", img)],
        data={
            "prompt": "make it neon",
            "size": "512x512",
        },
    )
    assert response.status_code == 200, response.text

    engine = async_omni_stage_configs_only_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None

    ar_params = captured[0]
    expected_stop_token_ids = [
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["</think>"],
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["</recaption>"],
    ]
    assert ar_params.stop_token_ids == expected_stop_token_ids, (
        f"omitted bot_task with an explicit size must resolve stop_token_ids "
        f"for the default 'think' bot_task ({expected_stop_token_ids}); got "
        f"{ar_params.stop_token_ids} -- this is the full ratio range, meaning "
        "resolve_stop_token_ids disagreed with build_prompt_tokens's default."
    )


def test_generate_images_mammoth_moda2_llm_dit_pipeline_accepted(mammoth_moda2_test_client):
    """Regression: /v1/images/generations must not 503 on generation-LLM DiT stages.

    A generation-LLM DiT stage (``stage_type == "llm"`` with
    ``final_output_type == "image"``, MammothModa2's topology before #7134):
    stage discovery previously required a classical diffusion stage and
    returned 503 (issue #7199).
    """
    response = mammoth_moda2_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a mammoth in the snow",
            "n": 1,
            "size": "1024x1024",
            "seed": 7,
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert len(data["data"]) == 1


def test_generate_images_mammoth_moda2_llm_dit_rejects_multiple_outputs(mammoth_moda2_test_client):
    """Regression: n > 1 must be rejected on the LLM-typed DiT path.

    The LLM engine path for generation-LLM DiT stages produces exactly one
    image per request; accepting ``n > 1`` used to silently drop the extra
    outputs (review on PR #7293). The request must fail fast with 400 instead.
    """
    response = mammoth_moda2_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a mammoth in the snow",
            "n": 4,
            "size": "1024x1024",
            "seed": 7,
        },
    )
    assert response.status_code == 400, response.text
    assert "exactly one image" in response.text


def test_generate_images_mammoth_moda2_t2i_envelope_and_max_tokens(mammoth_moda2_test_client):
    """Regression: the registry T2I builder drives the AR prompt + max_tokens.

    The AR stage must receive the <|image start|>W*H<|image token|> envelope,
    the structural additional_information, and max_tokens sized from the AR
    grid (ar_height * (ar_width + 1) + 1) instead of SamplingParams' default.
    """
    response = mammoth_moda2_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a mammoth in the snow",
            "n": 1,
            "size": "1024x1024",
            "seed": 7,
        },
    )
    assert response.status_code == 200, response.text

    engine = mammoth_moda2_test_client.app.state.engine_client
    captured_prompt = engine.captured_prompt
    assert captured_prompt["prompt"].endswith("<|image start|>64*64<|image token|>")
    addi = captured_prompt["additional_information"]
    assert addi["omni_task"] == ["t2i"]
    assert addi["ar_width"] == [64]
    assert addi["ar_height"] == [64]

    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2
    assert captured[0].max_tokens == 64 * 65 + 1
    assert captured[0].seed == 7


def test_generate_images_mammoth_moda2_extra_args_routed_to_both_stages(mammoth_moda2_test_client):
    """Regression: declared extra_body params reach AR and DiT extra_args.

    text_guidance_scale / cfg_range / num_inference_steps are declared by the
    MammothModa2 registry spec; the DiT stage (llm-typed) reads them from
    sampling_params.extra_args, so the serving layer must route them there.
    """
    response = mammoth_moda2_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a mammoth in the snow",
            "n": 1,
            "size": "1024x1024",
            "seed": 7,
            "text_guidance_scale": 4.5,
            "cfg_range": [0.0, 0.8],
            "num_inference_steps": 30,
        },
    )
    assert response.status_code == 200, response.text

    engine = mammoth_moda2_test_client.app.state.engine_client
    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert len(captured) == 2
    for stage_params in captured:
        extra_args = getattr(stage_params, "extra_args", None) or {}
        assert extra_args.get("text_guidance_scale") == 4.5
        assert extra_args.get("cfg_range") == [0.0, 0.8]
        assert extra_args.get("num_inference_steps") == 30


def test_generate_images_mammoth_moda2_migrated_topology_keeps_t2i_builder(mammoth_moda2_test_client):
    """Regression: the T2I builder must stay active after #7134's migration.

    Once MammothModa2's DiT stage is migrated to the shared diffusion runtime
    (``stage_type == "diffusion"``, see #7134), the pipeline contains a
    classical diffusion stage while stage 0 still needs the AR envelope/grid
    metadata. An earlier guard skipped the registry T2I builder whenever any
    diffusion stage was present, which would silently drop the
    <|image start|>W*H<|image token|> envelope and additional_information
    after the migration. Dispatch must be by resolved model class, not by
    pipeline topology.
    """
    engine = mammoth_moda2_test_client.app.state.engine_client
    # Simulate the post-#7134 topology in place: stage 1 becomes a classical
    # diffusion stage (final_output metadata moves onto it unchanged).
    engine.engine.stage_configs[1] = SimpleNamespace(
        stage_type="diffusion",
        is_comprehension=False,
        final_output=True,
        final_output_type="image",
        engine_args=SimpleNamespace(model_arch="MammothModa2ForConditionalGeneration"),
    )
    mammoth_moda2_test_client.app.state.stage_configs = list(engine.engine.stage_configs)

    response = mammoth_moda2_test_client.post(
        "/v1/images/generations",
        json={
            "prompt": "a mammoth in the snow",
            "n": 1,
            "size": "1024x1024",
            "seed": 7,
        },
    )
    assert response.status_code == 200, response.text

    captured_prompt = engine.captured_prompt
    assert captured_prompt["prompt"].endswith("<|image start|>64*64<|image token|>"), (
        "the registry T2I builder must still wrap the AR prompt when the "
        "pipeline contains a classical diffusion stage (post-#7134 topology)"
    )
    addi = captured_prompt["additional_information"]
    assert addi["omni_task"] == ["t2i"]
    assert addi["ar_width"] == [64]
    assert addi["ar_height"] == [64]

    captured = engine.captured_sampling_params_list
    assert captured is not None
    assert captured[0].max_tokens == 64 * 65 + 1


def test_image_edits_mammoth_moda2_llm_dit_pipeline_rejected(mammoth_moda2_test_client):
    """Regression: /v1/images/edits stays diffusion-only for now.

    MammothModa2 is admitted to /v1/images/generations via the LLM-typed DiT
    stage, but image edits (img2img) were never validated for it. Keep the
    pre-existing diffusion-stage gate on the edits endpoint so the widened
    generations acceptance does not silently admit it here.
    """
    img = make_test_image_bytes((64, 64))
    response = mammoth_moda2_test_client.post(
        "/v1/images/edits",
        files=[("image", img)],
        data={"prompt": "make it neon", "size": "512x512"},
    )
    assert response.status_code == 503, response.text
    assert "No diffusion stage found" in response.json()["detail"]


def test_is_image_generation_stage_matrix():
    """Unit-test the stage classifier used by the image serving endpoints."""
    from vllm_omni.entrypoints.openai.utils import is_image_generation_stage

    assert is_image_generation_stage(SimpleNamespace(stage_type="diffusion"))
    assert is_image_generation_stage(SimpleNamespace(stage_type="llm", final_output=True, final_output_type="image"))
    assert is_image_generation_stage({"stage_type": "llm", "final_output": True, "final_output_type": "images"})
    assert not is_image_generation_stage(SimpleNamespace(stage_type="llm", final_output=True, final_output_type="text"))
    assert not is_image_generation_stage(SimpleNamespace(stage_type="llm", final_output=False))
    assert not is_image_generation_stage(SimpleNamespace(stage_type="llm", final_output=True, final_output_type=None))


@pytest.fixture
def image_client_with_cli_defaults(test_client: TestClient) -> TestClient:
    config = StageConfigFactory.create_typed_default_diffusion(
        "test-model",
        {
            "default_sampling_params": {
                "0": {
                    "num_inference_steps": 50,
                    "num_outputs_per_prompt": 2,
                    "guidance_scale": 3.0,
                    "seed": 42,
                    "generator_device": "cpu",
                    "extra_args": {"flow_shift": 5.0, "use_system_prompt": "dynamic"},
                }
            }
        },
    )
    test_client.app.state.engine_client.default_sampling_params_list = [
        OmniDiffusionSamplingParams(**config.stage_by_id(0).model_config.default_sampling_params)
    ]
    return test_client


def test_image_sampling_omitted_fields_use_cli_defaults(image_client_with_cli_defaults: TestClient) -> None:
    client = image_client_with_cli_defaults
    response = client.post("/v1/images/generations", json={"prompt": "a cat"})
    assert response.status_code == 200
    params = client.app.state.engine_client.captured_sampling_params_list[0]
    assert params.num_inference_steps == 50
    assert params.guidance_scale == 3.0
    assert params.seed == 42
    assert params.num_outputs_per_prompt == 2
    assert params.generator_device == "cpu"
    assert params.extra_args == {"flow_shift": 5.0, "use_system_prompt": "dynamic"}


def test_image_sampling_explicit_overrides(image_client_with_cli_defaults: TestClient) -> None:
    client = image_client_with_cli_defaults
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "a cat", "guidance_scale": 0.0, "num_inference_steps": 7, "seed": 0, "flow_shift": 2.0, "n": 1},
    )
    assert response.status_code == 200
    params = client.app.state.engine_client.captured_sampling_params_list[0]
    assert params.num_inference_steps == 7
    assert params.guidance_scale == 0.0
    assert params.seed == 0
    assert params.num_outputs_per_prompt == 1
    assert params.generator_device == "cpu"
    assert params.extra_args == {"flow_shift": 2.0, "use_system_prompt": "dynamic"}


def test_image_sampling_defaults_are_request_isolated(image_client_with_cli_defaults: TestClient) -> None:
    client = image_client_with_cli_defaults
    response = client.post("/v1/images/generations", json={"prompt": "a cat", "flow_shift": 2.0})
    assert response.status_code == 200
    assert client.app.state.engine_client.captured_sampling_params_list[0].extra_args["flow_shift"] == 2.0
    response = client.post("/v1/images/generations", json={"prompt": "another cat"})
    assert response.status_code == 200
    assert client.app.state.engine_client.captured_sampling_params_list[0].extra_args["flow_shift"] == 5.0


@pytest.mark.parametrize("override", ["none", "cli-cfg", "request-cfg", "cli-extra-args", "request-extra-args"])
def test_image_sampling_yaml_defaults_reach_generation(
    test_client: TestClient,
    mocker: MockerFixture,
    override: str,
) -> None:
    mocker.patch("vllm_omni.config.config_factory.StageConfigFactory.get_hf_config", return_value=None)
    mocker.patch(
        "vllm_omni.config.config_factory.get_hf_file_to_dict",
        side_effect=lambda filename, *args, **kwargs: (
            {"_class_name": "MOSSImagePipeline"} if filename == "model_index.json" else None
        ),
    )
    cli_defaults: dict[str, float | dict[str, str]] = {}
    request: dict[str, str | int | float | bool] = {"prompt": "a cat", "seed": 42}
    expected_cfg = 3.0
    expected_extra_args: dict[str, float | str] = {"flow_shift": 5.0}
    if override == "cli-cfg":
        cli_defaults = {"guidance_scale": 4.0}
        expected_cfg = 4.0
    elif override == "request-cfg":
        cli_defaults = {"guidance_scale": 4.0}
        request["guidance_scale"] = 0.0
        expected_cfg = 0.0
    elif override == "cli-extra-args":
        cli_defaults = {"extra_args": {"use_system_prompt": "dynamic"}}
        expected_extra_args["use_system_prompt"] = "dynamic"
    elif override == "request-extra-args":
        cli_defaults = {"extra_args": {"use_system_prompt": "dynamic"}}
        request["use_system_prompt"] = "en_vanilla"
        expected_extra_args["use_system_prompt"] = "en_vanilla"
    config = resolve_omni_config(
        model="OpenMOSS-Team/MOSS-Image-Base",
        trust_remote_code=None,
        deploy_config_path=None,
        cli_overrides={"default_sampling_params": json.dumps({"0": cli_defaults})},
        stage_overrides=None,
        strategy_config_path=None,
    )
    assert Path(config.config_path).name == "moss_image.yaml"
    defaults = config.stage_by_id(0).model_config.default_sampling_params
    defaults_before_requests = copy.deepcopy(defaults)
    test_client.app.state.engine_client.default_sampling_params_list = [OmniDiffusionSamplingParams(**defaults)]
    for _ in range(2):
        response = test_client.post("/v1/images/generations", json=request)
        assert response.status_code == 200
        params = test_client.app.state.engine_client.captured_sampling_params_list[0]
        assert params.height is None
        assert params.width is None
        assert params.num_inference_steps == 50
        assert params.guidance_scale == expected_cfg
        assert params.extra_args == expected_extra_args
    assert defaults["guidance_scale"] == cli_defaults.get("guidance_scale", 3.0)
    assert defaults == defaults_before_requests


@pytest.mark.parametrize("route", ["generations", "edits"])
@pytest.mark.parametrize("explicit", [False, True], ids=["inherit", "override-zero"])
def test_image_routes_inherit_engine_defaults(test_client: TestClient, route: str, explicit: bool) -> None:
    defaults = OmniDiffusionSamplingParams(
        num_inference_steps=50,
        guidance_scale=3.0,
        seed=42,
        num_outputs_per_prompt=2,
        extra_args={"flow_shift": 5.0},
    )
    test_client.app.state.engine_client.default_sampling_params_list = [defaults]
    for override in (explicit, False):
        payload: dict[str, str | int | float] = {"prompt": "a cat"}
        if override:
            payload.update(guidance_scale=0.0, seed=0, n=1)
        if route == "generations":
            response = test_client.post("/v1/images/generations", json=payload)
        else:
            image = io.BytesIO()
            Image.new("RGB", (64, 64)).save(image, format="PNG")
            response = test_client.post(
                "/v1/images/edits",
                data=payload,
                files={"image": ("input.png", image.getvalue(), "image/png")},
            )
        assert response.status_code == 200, response.text
        params = test_client.app.state.engine_client.captured_sampling_params_list[0]
        assert params.num_inference_steps == 50
        assert params.guidance_scale == (0.0 if override else 3.0)
        assert params.seed == (0 if override else 42)
        assert params.num_outputs_per_prompt == (1 if override else 2)
        assert params.extra_args["flow_shift"] == 5.0
        params.extra_args["flow_shift"] = 9.0
    assert defaults.extra_args == {"flow_shift": 5.0}
