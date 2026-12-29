# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for image response JSON serialization."""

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


def test_image_json_response_prefers_orjson(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = types.ModuleType("orjson")
    primary.dumps = lambda payload: b'{"serializer": "orjson"}'
    fallback = types.ModuleType("meteorjson")
    fallback.dumps = lambda payload: b'{"serializer": "meteorjson"}'
    monkeypatch.setitem(sys.modules, "orjson", primary)
    monkeypatch.setitem(sys.modules, "meteorjson", fallback)

    result = api_server._image_json_response(_response())

    assert isinstance(result, Response)
    assert result.body == b'{"serializer": "orjson"}'
    assert result.media_type == "application/json"


def test_image_json_response_falls_back_to_meteorjson(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = types.ModuleType("meteorjson")
    fallback.dumps = lambda payload: b'{"serializer": "meteorjson"}'
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "meteorjson", fallback)

    result = api_server._image_json_response(_response())

    assert isinstance(result, Response)
    assert result.body == b'{"serializer": "meteorjson"}'
    assert result.media_type == "application/json"


def test_image_json_response_returns_response_without_fast_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "meteorjson", None)
    response = _response()

    assert api_server._image_json_response(response) is response
