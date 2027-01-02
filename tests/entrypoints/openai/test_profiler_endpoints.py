# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm_omni.entrypoints.openai import api_server

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("path", "engine_method"),
    [
        ("/start_profile", "start_profile"),
        ("/stop_profile", "stop_profile"),
    ],
)
def test_profiler_endpoint_forwards_selected_stages(path: str, engine_method: str) -> None:
    engine_client = SimpleNamespace(
        start_profile=AsyncMock(),
        stop_profile=AsyncMock(),
    )

    app = FastAPI()
    app.include_router(api_server.profiler_router)
    app.state.engine_client = engine_client

    response = TestClient(app).post(path, json={"stages": [1]})

    assert response.status_code == 200
    assert response.json() == {"status": "SUCCESS"}
    getattr(engine_client, engine_method).assert_awaited_once_with(stages=[1])


@pytest.mark.parametrize(
    "controls", [{"profile_prefix": "../outside"}, {"delay_iterations": -1}, {"max_iterations": -1}]
)
def test_start_profile_endpoint_rejects_invalid_controls_with_400(controls) -> None:
    engine_client = SimpleNamespace(start_profile=AsyncMock())

    app = FastAPI()
    app.include_router(api_server.profiler_router)
    app.state.engine_client = engine_client

    response = TestClient(app).post("/start_profile", json=controls)

    assert response.status_code == 400
    assert next(iter(controls)) in response.json()["detail"]
    engine_client.start_profile.assert_not_awaited()


def test_start_profile_endpoint_reports_engine_value_error_with_500() -> None:
    engine_client = SimpleNamespace(start_profile=AsyncMock(side_effect=ValueError("stage failed")))

    app = FastAPI()
    app.include_router(api_server.profiler_router)
    app.state.engine_client = engine_client

    response = TestClient(app).post("/start_profile", json={"profile_prefix": "trace"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to start profiler: stage failed"}


@pytest.mark.parametrize("endpoint", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("fail", [False, True])
def test_profiler_endpoint_reports_replica_failure_for_configured_stages(endpoint, fail):
    """Only configured stages receive default requests, and replica failures reach HTTP."""
    worker_results = [None, {"supported": False, "error": "injected replica failure"}] if fail else [None]
    rpc = AsyncMock(return_value=[worker_results])
    app = FastAPI()
    app.include_router(api_server.profiler_router)
    app.state.engine_client = SimpleNamespace(
        stage_configs=[
            {"stage_id": 0},
            SimpleNamespace(stage_id=1, profiler_config=SimpleNamespace(profiler="torch")),
            {"stage_id": 2, "engine_args": {"profiler_config": {"profiler": None}}},
        ],
        **{endpoint: rpc},
    )

    response = TestClient(app).post(f"/{endpoint}")

    assert response.status_code == (500 if fail else 200)
    if fail:
        assert "injected replica failure" in response.json()["detail"]
    rpc.assert_awaited_once_with(stages=[1])
