# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import asyncio
import json
import secrets
from pathlib import Path
from typing import Protocol

from aiohttp import WSMsgType, web

from .demo.executor import Executor


class Provider(Protocol):
    @property
    def revoked(self) -> bool: ...
    def call(self, method: str, arg: object = None) -> dict: ...
    def stop(self) -> None: ...
    def revoke(self) -> None: ...
    def advance_turn(self) -> int: ...


async def serve_requests(ws: web.WebSocketResponse, provider: Provider) -> None:
    """One reader. Bound outstanding native work to one look and one act.

    Only the owned AppKit form needs main-thread calls. Cross-process providers
    have a fast stop barrier separate from potentially slow native teardown.
    """
    main_thread = isinstance(provider, Executor)
    running = {}
    last_id = 0

    async def watch_control():
        while not ws.closed and not provider.revoked:
            await asyncio.sleep(0.02)
        if not ws.closed:
            await ws.close()

    async def respond(method, arg, request_id):
        try:
            try:
                if main_thread or method == "open":
                    result = provider.call(method, arg)
                else:
                    result = await asyncio.to_thread(provider.call, method, arg)
            except ValueError as exc:
                result = {"error": str(exc)}
            if not ws.closed and (not provider.revoked or method == "act" or "error" in result):
                await ws.send_json([request_id, result] if request_id else result)
            if provider.revoked:
                await ws.close()
        except Exception:
            provider.stop()
            await ws.close(code=1011)
            raise

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(watch_control())
            try:
                async for msg in ws:
                    if msg.type != WSMsgType.TEXT or provider.revoked:
                        break
                    data = json.loads(msg.data)
                    if not isinstance(data, list) or len(data) not in (2, 3):
                        break
                    method, arg = data[:2]
                    request_id = data[2] if len(data) == 3 else None
                    if len(data) == 3:
                        if type(request_id) is not int or request_id <= last_id:
                            break
                        last_id = request_id
                    elif last_id or not main_thread:
                        break
                    if method == "close":
                        provider.stop()
                        await ws.send_json([request_id, {}] if request_id else {})
                        break
                    if method == "interrupt" and request_id:
                        revision = provider.advance_turn()
                        await ws.send_json([request_id, {"task_revision": revision}])
                    elif method not in ("open", "look", "act"):
                        break
                    elif main_thread or method == "open":
                        await respond(method, arg, request_id)
                    elif method in running and not running[method].done():
                        await ws.send_json([request_id, {"error": "request already in progress"}])
                    else:
                        running[method] = group.create_task(respond(method, arg, request_id))
            except (ValueError, ConnectionError):
                pass
            finally:
                provider.stop()
                await ws.close()
    finally:
        if main_thread:
            provider.revoke()
        else:
            await asyncio.to_thread(provider.revoke)


def application(root: Path, executor: Provider, token: str) -> web.Application:
    index = (root / "index.html").read_text(encoding="utf-8")
    script = Path(__file__).with_name("bridge.js").read_text(encoding="utf-8")
    if "<head>" not in index or not (root / "tasks/job/task.mjs").is_file():
        raise ValueError("Expected a vLive Web checkout with JobScreen")
    index = index.replace("<head>", f"<head><script>{script}</script>", 1)

    async def home(request: web.Request) -> web.Response:
        return web.Response(text=index, content_type="text/html", headers={"X-Frame-Options": "DENY"})

    claimed = False

    async def bridge(request: web.Request) -> web.WebSocketResponse:
        nonlocal claimed
        if request.transport is None:
            raise web.HTTPForbidden()
        port = request.transport.get_extra_info("sockname")[1]
        if request.host != f"127.0.0.1:{port}" or request.headers.get("Origin") != f"http://127.0.0.1:{port}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=16384, heartbeat=15)
        await ws.prepare(request)
        try:
            auth = await ws.receive(timeout=5)
        except asyncio.TimeoutError:
            return await close_unpaired(ws)
        if claimed or auth.type != WSMsgType.TEXT or not secrets.compare_digest(auth.data.encode(), token.encode()):
            return await close_unpaired(ws)
        claimed = True
        await serve_requests(ws, executor)
        return ws

    async def close_unpaired(ws: web.WebSocketResponse) -> web.WebSocketResponse:
        await ws.close(code=1008)
        return ws

    async def asset(request: web.Request) -> web.FileResponse:
        path = (root / request.match_info["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix not in {".js", ".mjs"} or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    app = web.Application()
    app.router.add_get("/", home)
    app.router.add_get("/_desktop", bridge)
    app.router.add_get("/{path:.*}", asset)
    return app


async def run(root: Path, port: int) -> None:
    from .demo.form import OrderForm

    form = OrderForm()
    executor = Executor(form)
    token = secrets.token_urlsafe(32)
    runner = web.AppRunner(application(root, executor, token), access_log=None, shutdown_timeout=1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        print(f"http://127.0.0.1:{runner.addresses[0][1]}/#{token}", flush=True)
        notified = False
        while form.window.isVisible():
            executor.poll()
            if executor.revoked and not notified:
                notified = True
                form.window.setTitle_("vLive · Control revoked · Close to quit")
            await asyncio.sleep(0.01)
    finally:
        executor.revoke()
        await runner.cleanup()
        form.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve a trusted vLive Web checkout with one local tabCall binding.")
    parser.add_argument("--web-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(run(args.web_root, args.port))
