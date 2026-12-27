# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm_omni.entrypoints.serve.weight_transfer_api import register_routes, router
from vllm_omni.errors import WeightUpdateConflictError, WeightUpdateUnavailableError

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


def test_weight_transfer_serves_trainer_pause_routes():
    engine = AsyncMock()
    engine.is_paused.return_value = True
    with _weight_transfer_api_client(engine) as client:
        assert client.post("/pause", params={"mode": "keep", "clear_cache": "true"}).status_code == 200
        assert client.get("/is_paused").json() == {"is_paused": True}
        assert client.post("/resume").status_code == 200
    engine.pause_generation.assert_awaited_once_with(mode="keep", clear_cache=True)
    engine.resume_generation.assert_awaited_once_with()


def test_weight_transfer_rejects_multiple_api_servers():
    app = FastAPI()
    with pytest.raises(ValueError, match="single API server"):
        register_routes(app, api_server_count=2)
    assert "/start_weight_update" not in app.openapi()["paths"]


def _weight_transfer_api_client(engine):
    app = FastAPI()
    register_routes(app, api_server_count=1)
    app.state.engine_client = engine
    return TestClient(app)


def test_weight_transfer_api_hides_internal_error_details():
    """Exception text may carry IPC handles, so it must stay in the server log."""
    engine = SimpleNamespace(abort_weight_update=AsyncMock(side_effect=RuntimeError("CUDA IPC handle 0xdeadbeef")))
    client = _weight_transfer_api_client(engine)

    resp = client.post("/abort_weight_update")

    assert resp.status_code == 500
    assert resp.json() == {"error": "Failed to abort weight update"}
    assert "0xdeadbeef" not in resp.text


@pytest.mark.parametrize(
    "error, status_code", [(WeightUpdateConflictError, 409), (WeightUpdateUnavailableError, 503), (TimeoutError, 503)]
)
def test_weight_transfer_api_maps_session_errors(error, status_code):
    engine = SimpleNamespace(start_weight_update=AsyncMock(side_effect=error("private path /tmp/model")))
    with _weight_transfer_api_client(engine) as client:
        resp = client.post("/start_weight_update", json={"update_id": "A"})

    assert resp.status_code == status_code
    assert "/tmp/model" not in resp.text


@pytest.mark.parametrize("update_id", [["A"], {"id": "A"}, 7, True])
def test_weight_transfer_api_rejects_non_string_update_id(update_id):
    """Arrays and objects used to be coerced into an ID no caller could abort."""
    engine = SimpleNamespace(start_weight_update=AsyncMock())
    client = _weight_transfer_api_client(engine)

    resp = client.post("/start_weight_update", json={"update_id": update_id})

    assert resp.status_code == 400
    engine.start_weight_update.assert_not_awaited()


@pytest.mark.parametrize("weight_version", [["18"], {"v": 18}, True, "  "])
def test_weight_transfer_api_rejects_invalid_weight_version(weight_version):
    engine = SimpleNamespace(finish_weight_update=AsyncMock())
    client = _weight_transfer_api_client(engine)

    resp = client.post("/finish_weight_update", json={"weight_version": weight_version})

    assert resp.status_code == 400
    engine.finish_weight_update.assert_not_awaited()


def test_weight_transfer_api_rejects_non_object_body():
    engine = SimpleNamespace(update_weights=AsyncMock())
    client = _weight_transfer_api_client(engine)

    resp = client.post("/update_weights", json=["not", "an", "object"])

    assert resp.status_code == 400
    engine.update_weights.assert_not_awaited()


def test_weight_transfer_api_get_weight_version_reports_serving_state():
    engine = SimpleNamespace(
        weight_transfer_status=lambda: {
            "weight_version": "18",
            "active_update_id": None,
            "inference_ready": True,
            "requires_recovery": False,
        }
    )
    client = _weight_transfer_api_client(engine)

    resp = client.get("/get_weight_version")

    assert resp.status_code == 200
    assert resp.json() == {
        "weight_version": "18",
        "active_update_id": None,
        "inference_ready": True,
        "requires_recovery": False,
    }


def test_weight_transfer_api_start_weight_update_optional_update_id():
    """Omni's /start_weight_update route accepts both empty bodies and {"update_id": ...}."""
    engine = SimpleNamespace(start_weight_update=AsyncMock())
    client = _weight_transfer_api_client(engine)

    resp_empty = client.post("/start_weight_update")
    assert resp_empty.status_code == 200
    engine.start_weight_update.assert_awaited_once_with()

    engine.start_weight_update.reset_mock()
    resp_tagged = client.post("/start_weight_update", json={"update_id": "tok-abc"})
    assert resp_tagged.status_code == 200
    engine.start_weight_update.assert_awaited_once_with(update_id="tok-abc")

    engine.start_weight_update.reset_mock()
    resp_bad = client.post("/start_weight_update", json={"update_id": "   "})
    assert resp_bad.status_code == 400
    engine.start_weight_update.assert_not_awaited()


@pytest.mark.parametrize("reason, status", [("bad init_info", 500), ("RPC timed out", 503)])
def test_diffusion_worker_error_through_stage_pool(reason, status):
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    worker = SimpleNamespace(stage_type="diffusion", collective_rpc_async=AsyncMock())
    worker.collective_rpc_async.return_value = {"error": True, "reason": reason}
    cfg = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    pool = StagePool(stage_id=0, clients=[worker], stage_vllm_config=cfg)

    async def dispatch(method, timeout, args, stage_ids):
        return [await pool.collective_rpc(0, method, timeout, args)]

    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(stage_pools=[pool])
    omni.collective_rpc = dispatch
    with _weight_transfer_api_client(omni) as client:
        response = client.post("/init_weight_transfer_engine", json={"init_info": {}})
        assert response.status_code == status
        assert reason not in response.text


def test_dev_routes_use_omni_lifecycle_and_upstream_weight_info():
    from vllm.entrypoints.rl.online.api_router import router as upstream_router

    from vllm_omni.entrypoints.async_omni import AsyncOmni

    app = FastAPI()
    app.include_router(upstream_router)
    register_routes(app, api_server_count=1)
    omni = object.__new__(AsyncOmni)
    cfg = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni.engine = SimpleNamespace(stage_pools=[SimpleNamespace(stage_vllm_config=cfg, clients=[object()])])
    omni.collective_rpc = AsyncMock(return_value=[[True]])
    app.state.engine_client = omni
    with TestClient(app) as client:
        for route in (
            "weight_checker",
            "stage_weights",
            "start_draft_weight_update",
            "update_weight_version",
            "shutdown_weight_transfer_engine",
        ):
            assert client.post(f"/{route}", json={"action": "reset"}).status_code == 404
        omni.collective_rpc.assert_not_awaited()
        assert client.post("/init_weight_transfer_engine", json={"init_info": {}}).status_code == 200
        assert client.post("/start_weight_update", json={"update_id": "A"}).json()["update_id"] == "A"
        assert client.post("/update_weights", json={"update_info": {"names": ["w"]}}).status_code == 409
        chunk = {"update_id": "A", "names": ["w"]}
        assert client.post("/update_weights", json={"update_info": chunk}).status_code == 200
        receipt = client.post("/finish_weight_update", json={"update_id": "A", "weight_version": "18"})
        assert receipt.json()["outcome"] == "COMMITTED"
        assert client.get("/weight_info").json() == {"weight_version": "18"}
        assert client.get("/get_weight_version").json()["inference_ready"]


def test_named_session_abort_retry_and_commit():
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    omni = object.__new__(AsyncOmni)
    cfg = SimpleNamespace(weight_transfer_config={"backend": "ipc"})
    omni.engine = SimpleNamespace(stage_pools=[SimpleNamespace(stage_vllm_config=cfg, clients=[object()])])
    omni.collective_rpc = AsyncMock(return_value=[[True]])
    omni._weight_version = "17"
    with _weight_transfer_api_client(omni) as client:
        assert client.post("/start_weight_update", json={"update_id": "A"}).status_code == 200
        assert client.post("/abort_weight_update", json={"update_id": "A"}).json()["inference_ready"]
        assert client.post("/start_weight_update", json={"update_id": "B"}).status_code == 200
        for path in ("/finish_weight_update", "/abort_weight_update"):
            assert client.post(path, json={"update_id": "A"}).status_code == 409
            assert client.post(path).status_code == 409
        for chunk in ({"names": ["w"]}, {"names": ["w"], "update_id": "A"}):
            assert client.post("/update_weights", json={"update_info": chunk}).status_code == 409
        body = {"update_id": "B", "weight_version": "18"}
        assert client.post("/finish_weight_update", json=body).status_code == 409
        for name in ("weight", "bias"):
            chunk = {"names": [name], "update_id": "B"}
            assert client.post("/update_weights", json={"update_info": chunk}).status_code == 200
        assert client.get("/get_weight_version").json()["weight_version"] == "17"
        for _ in range(2):
            assert client.post("/finish_weight_update", json=body).json()["weight_version"] == "18"
        assert client.post("/finish_weight_update", json={**body, "weight_version": "19"}).status_code == 409
        assert client.get("/get_weight_version").json()["inference_ready"]

        committed = client.post("/abort_weight_update", json={"update_id": "B"}).json()
        assert committed["outcome"] == "COMMITTED"
        assert not committed["aborted"]
        assert committed["committed_weight_version"] == "18"
        assert client.post("/start_weight_update", json={"update_id": "A"}).status_code == 409
        assert client.post("/start_weight_update", json={"update_id": "C"}).status_code == 200
        chunk = {"names": ["weight"], "update_id": "C"}
        assert client.post("/update_weights", json={"update_info": chunk}).status_code == 200
        assert client.post("/finish_weight_update", json={**body, "update_id": "C"}).status_code == 409
        assert not client.get("/get_weight_version").json()["inference_ready"]


def test_http_client_can_abort_after_lost_start_response(monkeypatch):
    import requests

    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.lora.weight_transfer import OmniHTTPWeightSyncClient

    omni = object.__new__(AsyncOmni)
    cfg = SimpleNamespace(weight_transfer_config={"backend": "omni_lora_ipc"})
    omni.engine = SimpleNamespace(stage_pools=[SimpleNamespace(stage_vllm_config=cfg, clients=[object()])])
    omni.collective_rpc = AsyncMock(return_value=[[True, True]])
    trainer = OmniHTTPWeightSyncClient("http://testserver")
    with _weight_transfer_api_client(omni) as server:

        def post(url, json, params, timeout):
            response = server.post(url, json=json)
            if url.endswith("/start_weight_update") and json["update_id"] == "A":
                assert response.status_code == 200
                raise requests.exceptions.ReadTimeout("lost start reply")
            return response

        monkeypatch.setattr(requests, "post", post)
        with pytest.raises(requests.exceptions.ReadTimeout):
            trainer.start_weight_update("A")
        assert trainer.abort_weight_update("A")
        omni.collective_rpc.assert_awaited_with(method="abort_weight_update", args=("A",), timeout=30.0, stage_ids=[0])
        assert omni.weight_transfer_status()["inference_ready"]
        trainer.start_weight_update("B")
        trainer.update_weights({"names": ["weight"], "update_id": "B"})
        trainer.finish_weight_update("18", update_id="B")
        assert omni.weight_transfer_status()["weight_version"] == "18"
