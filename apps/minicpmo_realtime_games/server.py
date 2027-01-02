# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serve both games and proxy their Realtime connections to a local vLLM-Omni server."""

import argparse
import asyncio
import base64
import json
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, ClientWebSocketResponse, WSMsgType, web

WEB = Path(__file__).resolve().parent / "web"
Socket = ClientWebSocketResponse | web.WebSocketResponse


async def relay(source: Socket, target: Socket, reference: str | None = None) -> None:
    async for message in source:
        if message.type != WSMsgType.TEXT:
            break
        data = message.data
        if reference:
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                event = None
            if isinstance(event, dict) and event.get("type") == "session.update":
                if isinstance(event.get("session"), dict):
                    modalities = event["session"].get("modalities")
                    if isinstance(modalities, list) and "audio" in modalities:
                        event["session"]["ref_audio"] = reference
                        data = json.dumps(event)
                    reference = None
        await target.send_str(data)


def launch_state(state_file: Path) -> str:
    try:
        state = state_file.read_text().strip()
    except OSError:
        return "offline"
    return state if state in {"queued", "loading"} else "offline"


def create_app(model_port: int = 18755, state_file: Path | None = None, voice: Path | None = None) -> web.Application:
    reference = "data:audio/wav;base64," + base64.b64encode(voice.read_bytes()).decode("ascii") if voice else None

    async def model_status(request: web.Request) -> web.Response:
        try:
            async with ClientSession(timeout=ClientTimeout(total=2)) as client:
                async with client.get(f"http://127.0.0.1:{model_port}/health", allow_redirects=False) as response:
                    state = "ready" if response.status == 200 else "unavailable"
        except (ClientError, asyncio.TimeoutError):
            state = await asyncio.to_thread(launch_state, state_file) if state_file else "offline"
        return web.json_response({"state": state, "speech": bool(reference)}, headers={"Cache-Control": "no-store"})

    async def realtime(request: web.Request) -> web.WebSocketResponse:
        if request.headers.get("Origin") != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden(text="Same-origin WebSocket required")
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        url = f"ws://127.0.0.1:{model_port}/v1/realtime"
        params = {"duplex": "1", "autostart": "0", "model": request.query.get("model", "minicpmo-5.5")}
        try:
            async with ClientSession() as client, client.ws_connect(url, params=params, heartbeat=30) as upstream:
                tasks = [asyncio.create_task(relay(ws, upstream, reference)), asyncio.create_task(relay(upstream, ws))]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (ClientError, asyncio.TimeoutError):
            if not ws.closed:
                await ws.send_json({"type": "error", "error": {"message": "模型尚未就绪，请先启动本地推理服务。"}})
        finally:
            await ws.close()
        return ws

    def add_page(path: str, directory: Path) -> None:
        async def index(request: web.Request) -> web.FileResponse:
            return web.FileResponse(directory / "index.html", headers={"Cache-Control": "no-cache"})

        async def redirect(request: web.Request) -> web.Response:
            query = request.rel_url.raw_query_string
            raise web.HTTPFound(location=path + "?" + query if query else path)

        app.router.add_get(path, index)
        if path != "/":
            app.router.add_get(path.rstrip("/"), redirect)

    app = web.Application()
    app.router.add_get("/api/model-status", model_status)
    app.router.add_get("/v1/realtime", realtime)
    add_page("/", WEB)
    add_page("/fruit_slice/", WEB / "fruit_slice")
    add_page("/2048/", WEB / "2048")
    app.router.add_static("/", WEB)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--model-port", type=int, default=18755)
    parser.add_argument("--model-state", type=Path, help="Launcher status file")
    parser.add_argument("--ref-audio", type=Path, help="Checkpoint reference WAV for the audio deployment")
    args = parser.parse_args()
    web.run_app(create_app(args.model_port, args.model_state, args.ref_audio), host="127.0.0.1", port=args.port)
