# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm_omni.entrypoints.serve.weight_transfer_api import router

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(params=[("init_weight_transfer_engine", "init_info"), ("update_weights", "update_info")])
def endpoint(request):
    method, field = request.param
    call = AsyncMock()
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = SimpleNamespace(**{method: call})
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, f"/{method}", field, call


@pytest.mark.parametrize("body", ["[]", "null", '"hello"', "42", "true"])
def test_non_object_json_returns_bad_request(endpoint, body):
    client, path, _, call = endpoint
    response = client.post(path, content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Request body must be a JSON object"
    call.assert_not_awaited()


@pytest.mark.parametrize("body", ["{", "{}"])
def test_invalid_json_or_missing_field_returns_bad_request(endpoint, body):
    client, path, _, call = endpoint
    response = client.post(path, content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 400
    call.assert_not_awaited()


def test_valid_object_forwards_backend_payload(endpoint):
    client, path, field, call = endpoint
    payload: dict[str, object] = (
        {"packed": False} if field == "init_info" else {"names": ["transformer.weight"], "shapes": [[2, 2]]}
    )
    response = client.post(path, json={field: payload})

    assert response.status_code == 200
    call.assert_awaited_once_with(payload)


@pytest.mark.parametrize(
    "body",
    [b"", b"{}", b'{"weight_version":null}', b'{"weight_version":"v2"}', b'{"weight_version":"v2","update_id":"B"}'],
)
def test_finish_weight_version(body):
    finish = AsyncMock()
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = SimpleNamespace(finish_weight_update=finish)
    with TestClient(app) as client:
        response = client.post("/finish_weight_update", content=body)
        assert response.status_code == 200
        expected = {"message": "Weight update finished"}
        if b"update_id" in body:
            finish.assert_awaited_once_with(weight_version="v2", update_id="B")
            expected["weight_version"] = "v2"
        elif b"v2" in body:
            finish.assert_awaited_once_with(weight_version="v2")
        else:
            finish.assert_awaited_once_with()
        assert response.json() == expected


@pytest.mark.parametrize(
    "body",
    [
        b"{",
        b"[]",
        b'{"weight_version":42}',
        b'{"weight_version":" "}',
        b'{"weight_version":"v2","update_id":" "}',
        b'{"update_id":"B"}',
    ],
)
def test_invalid_finish_never_reaches_engine(body):
    finish = AsyncMock()
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = SimpleNamespace(finish_weight_update=finish)
    with TestClient(app) as client:
        assert client.post("/finish_weight_update", content=body).status_code == 400
    finish.assert_not_awaited()


@pytest.mark.parametrize(
    "body", [b"", b"{", b"\xff", b"[]", b"{}", b'{"update_id":null}', b'{"update_id":" "}', b'{"update_id":1}']
)
def test_abort_requires_update_id(body):
    app = FastAPI()
    app.include_router(router)
    abort = AsyncMock()
    app.state.engine_client = SimpleNamespace(abort_weight_update=abort)
    with TestClient(app) as client:
        response = client.post("/abort_weight_update", content=body)
    assert response.status_code == 400
    abort.assert_not_awaited()
