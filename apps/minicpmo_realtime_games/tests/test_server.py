# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from yarl import URL

from apps.minicpmo_realtime_games.server import create_app

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def test_games_and_shared_worklet() -> None:
    async with TestClient(TestServer(create_app())) as client:
        home = await (await client.get("/")).text()
        for game, module in (("2048", "game.mjs"), ("fruit_slice", "app.mjs")):
            assert f'href="{game}/"' in home
            page = await client.get(f"/{game}?replay=voice")
            assert page.url.path_qs == f"/{game}/?replay=voice"
            assert f'src="{module}"' in await page.text()
            script = await client.get(f"/{game}/{module}")
            assert script.status == 200 and "javascript" in script.content_type
        assert "registerProcessor('mono-pcm'" in await (await client.get("/mic.js")).text()
        assert (await client.get("/server.py")).status == 404


async def test_redirect_keeps_query_on_the_game_path() -> None:
    async with TestClient(TestServer(create_app())) as client:
        for game in ("2048", "fruit_slice"):
            params = [("model", "//example.org/path?x=1&y=2#anchor"), ("replay", "voice"), ("replay", "1")]
            for query in ([], params):
                response = await client.get(f"/{game}", params=query, allow_redirects=False)
                assert response.status == 302
                assert URL(response.headers["Location"]) == URL(f"/{game}/").with_query(query)
        assert (await client.get("/unknown", allow_redirects=False)).status == 404


async def test_proxy_rejects_cross_origin() -> None:
    async with TestClient(TestServer(create_app())) as client:
        for headers in ({}, {"Origin": "http://example.org"}):
            response = await client.get("/v1/realtime", headers=headers)
            assert response.status == 403


@pytest.mark.parametrize("speech", [False, True])
@pytest.mark.parametrize("modalities", [["text"], ["text", "audio"]])
async def test_realtime_proxy(tmp_path: Path, speech: bool, modalities: list[str]) -> None:
    async def health(request: web.Request) -> web.Response:
        return web.Response()

    async def echo(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json(dict(request.query))
        async for message in ws:
            await ws.send_str(message.data)
        return ws

    backend = web.Application()
    backend.router.add_get("/health", health)
    backend.router.add_get("/v1/realtime", echo)
    voice = tmp_path / "ref.wav"
    voice.write_bytes(b"wav")
    async with TestServer(backend) as model:
        app = create_app(model.port, voice=voice if speech else None)
        async with TestClient(TestServer(app)) as client:
            status = await client.get("/api/model-status")
            assert await status.json() == {"state": "ready", "speech": speech}
            origin = str(client.make_url("/").origin())
            async with client.ws_connect("/v1/realtime?model=test&duplex=0&extra=1", origin=origin) as ws:
                assert await ws.receive_json() == {"model": "test", "duplex": "1", "autostart": "0"}
                update = {"type": "session.update", "session": {"modalities": modalities}}
                await ws.send_json(update)
                first = await ws.receive_json()
                expected: dict[str, object] = {"modalities": modalities}
                if speech and "audio" in modalities:
                    expected["ref_audio"] = "data:audio/wav;base64,d2F2"
                assert first["session"] == expected
                await ws.send_json(update)
                assert await ws.receive_json() == update


async def test_model_unavailable_during_launch(tmp_path: Path) -> None:
    state = tmp_path / "state"
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        app = create_app(reserved.getsockname()[1], state_file=state)
        async with TestClient(TestServer(app)) as client:
            for phase in ("queued", "loading", "offline"):
                state.write_text(phase)
                response = await client.get("/api/model-status")
                assert await response.json() == {"state": phase, "speech": False}
            origin = str(client.make_url("/").origin())
            async with client.ws_connect("/v1/realtime", origin=origin) as ws:
                assert (await ws.receive_json())["type"] == "error"
