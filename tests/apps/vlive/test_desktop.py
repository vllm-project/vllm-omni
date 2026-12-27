# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import os
import secrets
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.skipif(
        sys.platform != "darwin" or os.getenv("VLIVE_TEST_APPKIT") != "1",
        reason="Requires a graphical macOS session with VLIVE_TEST_APPKIT=1",
    ),
]


@pytest.fixture
def form():
    from apps.vlive.desktop.demo.form import OrderForm

    window = OrderForm()
    try:
        yield window
    finally:
        window.close()


def edit(view, text):
    return {k: view[k] for k in ("observation_id", "window_id", "window_generation", "task_revision")} | {
        "do": "type",
        "on": 1,
        "text": text,
    }


def test_appkit_refresh_and_revocation(form):
    from apps.vlive.desktop.demo.executor import Executor

    client = Executor(form)
    client.call("open")
    first = client.call("look")
    refreshed = client.call("look")
    assert refreshed["observation_id"] != first["observation_id"]
    assert client.call("act", edit(first, "Ada"))["result"] == "updated Name"
    assert "look again" in client.call("act", edit(refreshed, "Grace"))["result"]
    assert form.fields()[0].value == "Ada"
    pending = edit(client.call("look"), "Grace")
    form.window.close()
    assert client.call("act", pending)["over"]
    assert form.fields()[0].value == "Ada"


@pytest.mark.skipif(not os.getenv("VLIVE_WEB_ROOT"), reason="Requires the vLive Web checkout")
def test_appkit_loopback(form):
    from aiohttp import WSMsgType, WSServerHandshakeError, test_utils

    from apps.vlive.desktop.demo.executor import Executor
    from apps.vlive.desktop.serve import application

    client = Executor(form)
    root = Path(os.environ["VLIVE_WEB_ROOT"])

    async def exercise():
        async with test_utils.TestClient(test_utils.TestServer(application(root, client, "key"))) as web:
            origin = str(web.make_url("/").origin())
            assert "globalThis.tabCall" in await (await web.get("/")).text()
            assert (await web.get("/tasks/job/task.mjs")).status == 200
            with pytest.raises(WSServerHandshakeError) as denied:
                await web.ws_connect("/_desktop", origin="https://example.org")
            assert denied.value.status == 403

            async def refused_connection(token):
                other = await web.ws_connect("/_desktop", origin=origin)
                await other.send_str(token)
                assert (await other.receive(timeout=5)).type == WSMsgType.CLOSE
                assert other.close_code == 1008

            await refused_connection("wrong")
            socket = await web.ws_connect("/_desktop", origin=origin)
            await socket.send_str("key")

            async def call(number, method, arg=None):
                await socket.send_json([method, arg, number])
                ident, reply = await socket.receive_json(timeout=5)
                assert ident == number and "error" not in reply
                return reply

            await call(1, "open")
            await refused_connection("key")
            first = await call(2, "look")
            assert first["picture"].startswith("data:image/png;base64,")
            assert await call(3, "interrupt") == {"task_revision": first["task_revision"] + 1}
            current = await call(4, "look")
            assert current["task_revision"] == first["task_revision"] + 1
            assert "look again" in (await call(5, "act", edit(first, "Grace")))["result"]
            assert "look again" in (await call(6, "act", {"do": "type", "on": 1, "text": "Grace"}))["result"]
            assert form.fields()[0].value == ""
            assert (await call(7, "act", edit(current, "Ada")))["result"] == "updated Name"
            assert form.fields()[0].value == "Ada"
            await socket.close()
        assert client.revoked

    asyncio.run(exercise())


@pytest.mark.skipif(not os.getenv("VLIVE_WEB_ROOT"), reason="Requires the vLive Web checkout")
def test_appkit_browser_edit(request):
    from aiohttp import test_utils

    from apps.vlive.desktop.demo.executor import Executor
    from apps.vlive.desktop.serve import application

    playwright = pytest.importorskip("playwright.async_api")
    form = request.getfixturevalue("form")
    client = Executor(form)
    token = secrets.token_urlsafe(32)
    app = application(Path(os.environ["VLIVE_WEB_ROOT"]), client, token)
    actions = []

    def record_action(payload):
        if isinstance(payload, str) and payload.startswith("["):
            method, arg, _ = json.loads(payload)
            if method == "act":
                actions.append(arg)

    async def exercise():
        async with test_utils.TestServer(app) as server, playwright.async_playwright() as pw:
            async with await pw.chromium.launch(
                headless=True, executable_path=os.getenv("CHROMIUM_EXECUTABLE_PATH")
            ) as browser:
                page = await browser.new_page()
                page.on("websocket", lambda socket: socket.on("framesent", record_action))
                await page.goto(f"{server.make_url('/')}#{token}")
                assert "#" not in page.url
                await page.select_option("#task", "job")
                screen = await page.evaluate_handle("""async () => {
                    const { JobScreen } = await import('./tasks/job/task.mjs');
                    const screen = new JobScreen();
                    await screen.attach();
                    return screen;
                }""")

                async def look():
                    await screen.evaluate("s => s.look()")
                    return await screen.evaluate("s => s.source")

                async def write(field, text, source):
                    return await screen.evaluate(
                        "(s, [on, text, source]) => s.take({do: 'type', on, text}, source)",
                        [field, text, source],
                    )

                controls = await screen.evaluate("s => s.controls")
                name, city = controls
                assert [c["name"] for c in controls] == ["Name", "City"]
                assert [c["value"] for c in controls] == ["", ""]
                await screen.evaluate("(s, {x, y}) => s.take({do: 'click', x, y}, s.source)", city)
                planned = await look()
                assert form.fields()[1].focused
                before = await screen.evaluate("s => s.shown()")
                refreshed = await look()
                assert planned["observationId"] != refreshed["observationId"]
                await write(city["n"], "Rome", planned)
                held = await look()
                assert actions[-1]["observation_id"] == planned["observationId"]
                assert form.fields()[1].value == "Rome"
                assert await screen.evaluate("s => s.shown()") != before

                await screen.evaluate("s => s.interrupt()")
                current = await look()
                assert current["taskRevision"] == held["taskRevision"] + 1
                late = await write(city["n"], "Paris", held)
                assert late["result"] == "nothing was done: look again before acting"
                assert form.fields()[1].value == "Rome"

                await write(city["n"], "", await look())
                await write(name["n"], "Ada", await look())
                await look()
                assert await screen.evaluate("s => s.controls.map(c => c.value)") == ["Ada", ""]
                await page.evaluate("() => globalThis.tabCall('close')")

    async def run():
        await asyncio.wait_for(exercise(), timeout=60)

    asyncio.run(run())
    assert client.revoked
    assert [(field.name, field.value) for field in form.fields()] == [("Name", "Ada"), ("City", "")]
