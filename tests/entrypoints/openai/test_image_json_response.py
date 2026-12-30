# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for image response JSON serialization."""

import json
import sys
import types

import pytest
from fastapi.responses import Response

from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.protocol.images import ImageData, ImageGenerationResponse

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _response() -> ImageGenerationResponse:
    return ImageGenerationResponse(
        created=0,
        data=[ImageData(b64_json="eA==")],
        output_format="png",
        size="1024x1024",
    )


def _assert_serialized(response: ImageGenerationResponse, result: Response) -> None:
    assert isinstance(result, Response)
    assert result.media_type == "application/json"
    decoded = json.loads(result.body)
    assert decoded == response.model_dump(mode="json")
    assert decoded["data"][0]["b64_json"] == "eA=="


def _serializer(calls: list[str], name: str) -> types.ModuleType:
    module = types.ModuleType(name)

    def dumps(payload):
        calls.append(name)
        return json.dumps(payload).encode()

    module.dumps = dumps
    return module


def test_image_json_response_prefers_orjson(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setitem(sys.modules, "orjson", _serializer(calls, "orjson"))
    monkeypatch.setitem(sys.modules, "meteorjson", _serializer(calls, "meteorjson"))
    response = _response()

    result = api_server._image_json_response(response)

    _assert_serialized(response, result)
    assert calls == ["orjson"]


def test_image_json_response_falls_back_to_meteorjson(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "meteorjson", _serializer(calls, "meteorjson"))
    response = _response()

    result = api_server._image_json_response(response)

    _assert_serialized(response, result)
    assert calls == ["meteorjson"]


def test_image_json_response_uses_real_meteorjson(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meteorjson = pytest.importorskip("meteorjson")
    assert hasattr(meteorjson, "dumps")
    monkeypatch.setitem(sys.modules, "orjson", None)
    response = _response()

    result = api_server._image_json_response(response)

    _assert_serialized(response, result)


def test_image_json_response_returns_response_without_fast_json(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(api_server.logger, "warning_once", warnings.append)
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "meteorjson", None)
    response = _response()

    assert api_server._image_json_response(response) is response
    assert len(warnings) == 1
    assert "image responses" in warnings[0]
