# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The startup warmup sends the server's API key, and only to that server."""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import AsyncIterator, Awaitable, Iterator
from contextlib import asynccontextmanager, nullcontext
from urllib.parse import urlsplit

import anyio
import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket
from pytest_mock import MockerFixture
from starlette.datastructures import State
from vllm import envs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware
from vllm.utils.argparse_utils import FlexibleArgumentParser

from tests.entrypoints.openai_api.test_duplex_api_server import _FakeDuplexOmni
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.entrypoints.cli.serve import OmniServeCommand
from vllm_omni.entrypoints.duplex import warmup
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEAD_PROXY = {"http_proxy": "http://127.0.0.1:1", "https_proxy": "http://127.0.0.1:1", "no_proxy": ""}
_SERVER_REPLIES = {
    "session.update": "session.created",
    "input_audio_buffer.append": "response.output_audio.delta",
    "session.close": "session.closed",
}


class _WarmupHandler:
    """Plays the server's half of a warmup session and records what reaches it."""

    def __init__(self) -> None:
        self.host: str | None = None
        self.received: list[str | None] = []

    async def handle_realtime_session(self, websocket: WebSocket) -> None:
        self.host = websocket.url.hostname
        self.received.append(websocket.headers.get("authorization"))
        await websocket.accept()
        async for event in websocket.iter_json():
            self.received.append(event["type"])
            await websocket.send_json({"type": _SERVER_REPLIES[event["type"]]})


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


@asynccontextmanager
async def _serving(app: FastAPI, listener: socket.socket) -> AsyncIterator[None]:
    """Serve ``app`` on ``listener`` while the block runs, for at most 10 seconds."""
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", timeout_graceful_shutdown=1))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        with anyio.fail_after(10):
            while not server.started:
                await asyncio.sleep(0.01)
            yield
    finally:
        server.should_exit = True
        await serving


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "env", "authorization"),
    [
        pytest.param(["--api-key", "cli-key"], {"VLLM_API_KEY": "unused-key"}, "Bearer cli-key", id="cli"),
        pytest.param([], {"VLLM_API_KEY": "env-key"}, "Bearer env-key", id="env"),
        pytest.param([], {}, None, id="no-key"),
        pytest.param(["--api-key", "cli-key"], _DEAD_PROXY, "Bearer cli-key", id="unreachable-proxy"),
    ],
)
async def test_warmup_completes_behind_the_api_key_check(
    monkeypatch: pytest.MonkeyPatch, cli_args: list[str], env: dict[str, str], authorization: str | None
) -> None:
    """The warmup connects directly, with the key the server requires.

    It only logs its failures, so here that log call fails the test.
    """
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(warmup.logger, "exception", pytest.fail)
    app = FastAPI()
    handler = _WarmupHandler()
    app.add_api_websocket_route("/v1/realtime", handler.handle_realtime_session)

    @app.get("/health")
    async def health() -> None: ...

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(cli_args)
    init_entrypoints_middleware(args, app, ())

    with socket.create_server(("127.0.0.1", 0)) as listener:
        async with _serving(app, listener):
            await warmup._warmup_duplex_realtime(app, args, 1, listener.getsockname())

    assert handler.received == [authorization, *_SERVER_REPLIES]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bound_address", "address"),
    [
        pytest.param(("127.0.0.1", 8000), "127.0.0.1:8000", id="ipv4-loopback"),
        pytest.param(("0.0.0.0", 8000), "127.0.0.1:8000", id="any-ipv4"),
        pytest.param(("::", 8000, 0, 0), "[::1]:8000", id="any-ipv6"),
        pytest.param(("192.0.2.1", 8000), "192.0.2.1:8000", id="ipv4"),
        pytest.param(("2001:db8::1", 8000, 0, 0), "[2001:db8::1]:8000", id="ipv6"),
        pytest.param("/tmp/omni.sock", None, id="unix-socket"),
    ],
)
async def test_warmup_probes_only_the_address_the_server_is_bound_to(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    bound_address: tuple[str, int] | tuple[str, int, int, int] | str,
    address: str | None,
) -> None:
    """Both probes ignore ``--host`` and ``--port``. A Unix socket gets a warning instead."""
    probed: list[str] = []

    def answer_health(request: httpx.Request) -> httpx.Response:
        probed.append(str(request.url))
        return httpx.Response(200)

    def refuse_session(url: str, **kwargs: object) -> None:
        probed.append(url)
        raise ConnectionRefusedError

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer_health))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(websockets, "connect", refuse_session)
    warning = mocker.patch.object(warmup.logger, "warning")
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--host", "198.51.100.1", "--port", "1"])

    await warmup._warmup_duplex_realtime(FastAPI(), args, 1, bound_address)

    assert [urlsplit(url).netloc for url in probed] == ([address, address] if address else [])
    assert warning.called is (address is None)


async def _start_until_warm(mocker: MockerFixture, *cli_options: str) -> _WarmupHandler:
    """Start the real server worker on a fake engine and stop it once it has warmed itself up.

    The warmup is scheduled before ``serve_http``, so the socket must accept connections by then.
    """
    engine = _FakeDuplexOmni()
    engine._duplex_session_config = DuplexSessionRuntimeConfig(warmup_frames=1)
    mocker.patch.object(engine, "check_health")
    mocker.patch.object(engine, "get_diffusion_od_config", return_value=None)
    handler = _WarmupHandler()

    async def init_app_state(engine_client: _FakeDuplexOmni, state: State, _args: TrackingNamespace) -> None:
        state.engine_client = engine_client
        state.openai_serving_duplex = handler

    async def serve_until_warm(app: FastAPI, sock: socket.socket, **kwargs: object) -> Awaitable[None]:
        socket.create_connection(sock.getsockname()[:2], timeout=1).close()
        async with _serving(app, sock):
            await app.state.duplex_warmup_done.wait()
        return asyncio.sleep(0)

    mocker.patch.object(api_server, "build_async_omni", return_value=nullcontext(engine))
    mocker.patch.object(api_server, "omni_init_app_state", init_app_state)
    mocker.patch.object(api_server.STORAGE_MANAGER, "start")
    mocker.patch.object(api_server, "serve_http", serve_until_warm)
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["serve", "dummy", "--omni", "--api-key", "test-key", *cli_options])
    listen_address, sock = api_server.setup_openai_server(args, reuse_port=False)
    await api_server.omni_run_server_worker(listen_address, sock, args)
    return handler


@pytest.mark.asyncio
async def test_server_warms_itself_up_at_its_bound_address(mocker: MockerFixture) -> None:
    """Only the socket knows the port behind ``--port 0`` and the address behind ``--host localhost``."""
    handler = await _start_until_warm(mocker, "--host", "localhost", "--port", "0")

    assert handler.host == "127.0.0.1"
    assert handler.received == ["Bearer test-key", *_SERVER_REPLIES]


@pytest.mark.asyncio
async def test_warmup_key_never_reaches_another_listener_on_the_same_port(mocker: MockerFixture) -> None:
    """``--host localhost`` binds IPv4 only, but the name can also mean ``::1``."""
    try:
        decoy = socket.create_server(("::1", 0), family=socket.AF_INET6)
    except OSError:
        pytest.skip("This machine has no IPv6 loopback address")
    decoy_received: list[bytes] = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        decoy_received.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
        writer.close()

    async with await asyncio.start_server(answer, sock=decoy):
        handler = await _start_until_warm(mocker, "--host", "localhost", "--port", str(decoy.getsockname()[1]))

    assert decoy_received == []
    assert handler.received == ["Bearer test-key", *_SERVER_REPLIES]
