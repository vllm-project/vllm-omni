# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""L1 regression tests for image JSON serialization fallbacks."""

import json
import sys
from types import SimpleNamespace

import pytest
from fastapi.responses import Response, StreamingResponse

from vllm_omni.entrypoints.openai.api_server import _image_json_response
from vllm_omni.entrypoints.openai.protocol.images import ImageData, ImageGenerationResponse

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _image_response() -> ImageGenerationResponse:
    return ImageGenerationResponse(
        created=123,
        data=[ImageData(b64_json="QUJDRA==", url=None, revised_prompt=None)],
        output_format="png",
        size="8x8",
    )


def _fake_encoder(name: str, payload_marker: bytes) -> SimpleNamespace:
    def dumps(payload):
        assert payload["data"][0]["b64_json"] == "QUJDRA=="
        return payload_marker + name.encode()

    return SimpleNamespace(dumps=dumps)


def test_image_json_response_prefers_orjson(monkeypatch):
    monkeypatch.setitem(sys.modules, "orjson", _fake_encoder("orjson", b"encoder:"))
    monkeypatch.setitem(sys.modules, "meteorjson", _fake_encoder("meteorjson", b"encoder:"))

    result = _image_json_response(_image_response())

    assert isinstance(result, Response)
    assert result.media_type == "application/json"
    assert result.body == b"encoder:orjson"


def test_image_json_response_falls_back_to_meteorjson(monkeypatch):
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "meteorjson", _fake_encoder("meteorjson", b"encoder:"))

    result = _image_json_response(_image_response())

    assert isinstance(result, Response)
    assert result.media_type == "application/json"
    assert result.body == b"encoder:meteorjson"


def test_image_json_response_keeps_default_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "meteorjson", None)
    response = _image_response()

    assert _image_json_response(response) is response


def test_image_json_response_passthrough_non_image_response():
    streaming = StreamingResponse(iter([b"png"]), media_type="image/png")

    assert _image_json_response(streaming) is streaming


@pytest.mark.parametrize("encoder_name", ["orjson", "meteorjson"])
def test_image_json_response_content_matches_model_dump(monkeypatch, encoder_name):
    encoder = pytest.importorskip(encoder_name)
    other = "meteorjson" if encoder_name == "orjson" else "orjson"
    monkeypatch.setitem(sys.modules, encoder_name, encoder)
    if encoder_name == "meteorjson":
        monkeypatch.setitem(sys.modules, "orjson", None)
    else:
        monkeypatch.setitem(sys.modules, other, _fake_encoder(other, b"unused:"))

    response = _image_response()
    result = _image_json_response(response)

    assert isinstance(result, Response)
    assert json.loads(result.body) == response.model_dump(mode="json")
    assert result.body == encoder.dumps(response.model_dump(mode="json"))


def test_orjson_and_meteorjson_image_payloads_are_identical():
    orjson = pytest.importorskip("orjson")
    meteorjson = pytest.importorskip("meteorjson")
    payload = _image_response().model_dump(mode="json")

    assert orjson.dumps(payload) == meteorjson.dumps(payload)
