# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""API key checks on ``/v1/realtime``, through the app that ``vllm serve --omni`` builds."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient
from pytest_mock import MockerFixture
from starlette.datastructures import State
from starlette.types import ASGIApp
from starlette.websockets import WebSocket, WebSocketDisconnect
from vllm import envs

from tests.entrypoints.openai_api.test_api_server_guards import (
    _FakeEngineClient,
    _FakeParallelConfig,
    _FakeSocket,
    _FakeVllmConfig,
)
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_KEY = "test-key"
_PATHS = ["/v1/realtime", "/v1/realtime?duplex=1"]


class _RecordingHandler:
    """Stands in for ``OmniDuplexSessionHandler`` and counts the sessions that reach it."""

    def __init__(self) -> None:
        self.sessions = 0

    async def handle_realtime_session(self, websocket: WebSocket) -> None:
        self.sessions += 1
        await websocket.accept()
        await websocket.send_json({"type": "session.created"})
        await websocket.close()


@pytest.fixture(autouse=True)
def isolate_process_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start with no API key in the environment, and leave root logging as it was.

    Creating an engine makes vLLM cache the environment for the rest of the process.
    Building the real app imports SageMaker standards, which changes root logging.
    """
    envs.disable_envs_cache()
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    root_logger = logging.getLogger()
    original_level = root_logger.level
    yield
    root_logger.setLevel(original_level)


async def _serve(mocker: MockerFixture, *cli_options: str) -> tuple[ASGIApp, _RecordingHandler]:
    """Run the real CLI parser and server worker on a fake engine. Return the app they would serve and its handler."""
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["serve", "dummy", "--omni", *cli_options])
    engine_client = _FakeEngineClient(vllm_config=_FakeVllmConfig(_FakeParallelConfig(_api_process_rank=0)))
    handler = _RecordingHandler()

    async def init_app_state(_engine_client: _FakeEngineClient, state: State, _args: TrackingNamespace) -> None:
        state.openai_serving_duplex = handler

    mocker.patch.object(api_server, "build_async_omni", return_value=nullcontext(engine_client))
    mocker.patch.object(api_server, "omni_init_app_state", init_app_state)
    mocker.patch.object(api_server.STORAGE_MANAGER, "start")
    listener = mocker.patch.object(api_server, "serve_http", return_value=asyncio.create_task(asyncio.sleep(0)))
    await api_server.omni_run_server_worker("127.0.0.1:8091", _FakeSocket(), args)
    return listener.await_args.args[0], handler


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-header"),
        pytest.param({"Authorization": "Bearer wrong-key"}, id="wrong-key"),
        pytest.param({"Authorization": f"Basic {_KEY}"}, id="wrong-scheme"),
        pytest.param({"Authorization": _KEY}, id="no-scheme"),
    ],
)
async def test_client_without_a_valid_key_never_starts_a_session(
    mocker: MockerFixture, path: str, headers: dict[str, str]
) -> None:
    """The handshake fails, whether vLLM answers with HTTP 401 or closes before accept."""
    app, handler = await _serve(mocker, "--api-key", _KEY)

    with pytest.raises(WebSocketDisconnect), TestClient(app).websocket_connect(path, headers=headers):
        pytest.fail("The server accepted a client without a valid key")
    assert handler.sessions == 0


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("key_source", ["cli", "env"])
async def test_valid_key_reaches_the_handler(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, path: str, key_source: str
) -> None:
    if key_source == "cli":
        app, handler = await _serve(mocker, "--api-key", _KEY)
    else:
        monkeypatch.setenv("VLLM_API_KEY", _KEY)
        app, handler = await _serve(mocker)

    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(path):
        pytest.fail("The server does not require its key")
    with client.websocket_connect(path, headers={"Authorization": f"Bearer {_KEY}"}) as websocket:
        assert websocket.receive_json()["type"] == "session.created"
    assert handler.sessions == 1


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-header"),
        pytest.param({"Authorization": "Bearer EMPTY"}, id="placeholder-key"),
    ],
)
async def test_server_without_a_key_accepts_any_client(
    mocker: MockerFixture, path: str, headers: dict[str, str]
) -> None:
    app, handler = await _serve(mocker)

    with TestClient(app).websocket_connect(path, headers=headers) as websocket:
        assert websocket.receive_json()["type"] == "session.created"
    assert handler.sessions == 1
