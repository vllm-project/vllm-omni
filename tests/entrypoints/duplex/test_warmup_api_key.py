# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The startup warmup sends the server's API key, and only to that server."""

from __future__ import annotations

import asyncio
import socket
from urllib.parse import urlsplit

import anyio
import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket
from vllm import envs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware
from vllm.utils.argparse_utils import FlexibleArgumentParser

from vllm_omni.entrypoints.duplex import warmup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEAD_PROXY = {"http_proxy": "http://127.0.0.1:1", "https_proxy": "http://127.0.0.1:1", "no_proxy": ""}
_SERVER_REPLIES = {
    "session.update": "session.created",
    "input_audio_buffer.append": "response.output_audio.delta",
    "session.close": "session.closed",
}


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
    envs.disable_envs_cache()
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(warmup.logger, "exception", pytest.fail)

    app = FastAPI()
    received: list[str | None] = []

    @app.get("/health")
    async def health() -> None: ...

    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        received.append(websocket.headers.get("authorization"))
        await websocket.accept()
        async for event in websocket.iter_json():
            received.append(event["type"])
            await websocket.send_json({"type": _SERVER_REPLIES[event["type"]]})

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--port", str(port), *cli_args])
        init_entrypoints_middleware(args, app, ())
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=1))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            with anyio.fail_after(10):
                while not server.started:
                    await asyncio.sleep(0.01)
                await warmup._warmup_duplex_realtime(app, args, 1)
        finally:
            server.should_exit = True
            await serving

    assert received == [authorization, "session.update", "input_audio_buffer.append", "session.close"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "address"),
    [
        pytest.param([], "127.0.0.1:8000", id="default"),
        pytest.param(["--host", "0.0.0.0"], "127.0.0.1:8000", id="any-ipv4"),
        pytest.param(["--host", "::"], "127.0.0.1:8000", id="any-ipv6"),
        pytest.param(["--host", "localhost"], "127.0.0.1:8000", id="localhost"),
        pytest.param(["--host", "192.0.2.1"], "192.0.2.1:8000", id="ipv4"),
        pytest.param(["--host", "2001:db8::1"], "[2001:db8::1]:8000", id="ipv6"),
        pytest.param(["--uds", "/tmp/omni.sock"], None, id="uds"),
    ],
)
async def test_warmup_probes_only_the_address_the_server_listens_on(
    monkeypatch: pytest.MonkeyPatch, cli_args: list[str], address: str | None
) -> None:
    """Both probes go to the listening address, and a Unix socket gets none."""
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
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(cli_args)

    await warmup._warmup_duplex_realtime(FastAPI(), args, 1)

    assert [urlsplit(url).netloc for url in probed] == ([address, address] if address else [])
