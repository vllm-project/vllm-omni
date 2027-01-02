# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm_omni.engine.messages import ReplicaDrainStatus
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _client(engine_client, api_server_count: int = 1) -> TestClient:
    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.state.api_server_count = api_server_count
    app.state.engine_client = engine_client
    app.include_router(router)
    return TestClient(app)


@pytest.fixture
def engine(mocker):
    drained = ReplicaDrainStatus(stage_id=1, replica_id=1, draining=True, in_flight_requests=0, bound_sessions=0)
    engine = mocker.MagicMock()
    engine.set_replica_draining = mocker.AsyncMock(return_value=drained)
    engine.get_replica_drain_statuses = mocker.AsyncMock(return_value=[drained])
    return engine


def test_drain_undrain_and_status_routes(engine, mocker):
    client = _client(engine)
    target = {"stage_id": 1, "replica_id": 1}
    expected = {
        **target,
        "draining": True,
        "in_flight_requests": 0,
        "bound_sessions": 0,
        "safe_to_remove": True,
    }

    assert client.post("/v1/omni/replicas/drain", json=target).json() == expected
    assert client.post("/v1/omni/replicas/undrain", json=target).status_code == 200
    assert engine.set_replica_draining.await_args_list == [mocker.call(1, 1, True), mocker.call(1, 1, False)]
    assert client.get("/v1/omni/replicas", params={"stage_id": 1}).json() == {"replicas": [expected]}
    engine.get_replica_drain_statuses.assert_awaited_once_with(1)


@pytest.mark.parametrize(
    "error, status_code",
    [(OmniClientError("last replica", status_code=409), 409), (TimeoutError("busy"), 503), (RuntimeError("dead"), 503)],
)
def test_drain_failures_keep_a_useful_status(engine, error, status_code):
    engine.set_replica_draining.side_effect = error

    response = _client(engine).post("/v1/omni/replicas/drain", json={"stage_id": 1, "replica_id": 1})

    assert response.status_code == status_code
    assert str(error) in response.json()["detail"]


def test_multiple_api_servers_are_refused(engine):
    """Each API process routes on its own, so draining one would leave the others sending work."""
    client = _client(engine, api_server_count=2)

    assert client.post("/v1/omni/replicas/drain", json={"stage_id": 1, "replica_id": 1}).status_code == 409
    assert client.get("/v1/omni/replicas").status_code == 409
    engine.set_replica_draining.assert_not_awaited()
