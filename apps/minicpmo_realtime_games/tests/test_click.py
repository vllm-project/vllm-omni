# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from apps.minicpmo_realtime_games.server import create_app

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
playwright = pytest.importorskip("playwright.async_api")

REALTIME = """
Math.random = () => location.pathname.startsWith('/2048/') ? .99 : .5;
window.clicks = [];
const fillText = CanvasRenderingContext2D.prototype.fillText;
CanvasRenderingContext2D.prototype.fillText = function(text, ...args) {
  if (/^[0-9]+,[0-9]+$/.test(text)) window.aim = text.split(',').map(Number);
  fillText.call(this, text, ...args);
};
document.addEventListener('click', e => {
  if (!e.isTrusted) clicks.push([e.clientX, e.clientY]);
}, true);
window.WebSocket = class {
  static OPEN = 1;
  readyState = 1;
  bufferedAmount = 0;
  constructor() { window.socket = this; queueMicrotask(() => this.onopen()); }
  close() { this.readyState = 3; }
  deliver(event) { this.onmessage?.({data:JSON.stringify(event)}); }
  send(data) {
    const e = JSON.parse(data);
    if (e.type === 'session.update') {
      if (e.session.tools) this.tools = e.session.tools.map(tool => tool.name);
      this.deliver({type:'session.updated'});
    }
    if (e.type === 'input_audio_buffer.append') {
      this.frame = e.audio_end_ms / 1000;
      this.input = e;
    }
    if (e.item) this.result = JSON.parse(e.item.output);
  }
  click(x, y, call_id) {
    this.result = null;
    this.deliver({type:'response.function_call_arguments.done', name:'click',
      arguments:JSON.stringify({x,y}), call_id});
    return this.result;
  }
  finish() { this.deliver({type:'input_audio_buffer.processed', input_index:this.frame}); }
};
"""


async def launch_browser(driver):
    executable = os.environ.get("CHROME_BIN", driver.chromium.executable_path)
    if not Path(executable).is_file():
        pytest.skip("Install Chromium or set CHROME_BIN")
    return await driver.chromium.launch(executable_path=executable)


@pytest.mark.parametrize(("width", "height", "scale"), [(1230, 810, 1), (390, 844, 2)])
async def test_mouse_control(width: int, height: int, scale: int) -> None:
    async with TestServer(create_app()) as server, playwright.async_playwright() as driver:
        browser = await launch_browser(driver)
        page = await browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
        await page.add_init_script(REALTIME)
        await page.goto(str(server.make_url("/2048/")))
        await page.click("#auto")
        await page.wait_for_function("socket.frame === 1")
        await page.evaluate("""() => {
          const overlay = document.createElement('button');
          overlay.style.cssText = 'position:fixed;inset:0;z-index:10';
          document.body.append(overlay);
          socket.click(110, 950, 'covered');
          overlay.remove();
        }""")
        assert await page.evaluate("socket.result.error") == "miss"
        await page.evaluate("socket.finish()")
        await page.wait_for_function("socket.frame === 2")
        assert await page.is_disabled('[data-dir="right"]')
        assert await page.evaluate("socket.click(880, 950, 'disabled').error") == "miss"
        assert await page.inner_text("#turns") == "0"
        await page.evaluate("socket.finish()")
        await page.wait_for_function("socket.frame === 3")
        assert not await page.evaluate("socket.click(1001, 950, 'outside').ok")
        assert await page.evaluate("socket.click(110, 950, 'left').ok")
        assert not await page.evaluate("socket.click(880, 950, 'duplicate').ok")
        assert await page.inner_text("#turns") == "1"
        await page.evaluate("socket.finish()")
        await page.wait_for_function("socket.frame === 4")
        assert await page.is_enabled('[data-dir="right"]')
        await page.click('[data-dir="right"]')
        await page.evaluate("socket.click(110, 950, 'late')")
        assert await page.inner_text("#turns") == "2"
        assert await page.evaluate("clicks.length") == 1

        await page.route("**/api/model-status", lambda route: route.fulfill(json={"state": "ready"}))
        await page.clock.install()
        await page.goto(str(server.make_url("/fruit_slice/")))
        await page.click("#ai")
        await page.select_option("#target", label="西瓜")
        await page.wait_for_function("!document.getElementById('connect').disabled")
        await page.clock.pause_at(await page.evaluate("new Date(Date.now() + 2000).toISOString()"))
        await page.evaluate("document.getElementById('connect').click()")
        await page.clock.run_for(840)
        x, y = await page.evaluate("window.aim")
        assert x == 500
        assert await page.evaluate("socket.click(...aim, 'forecast').ok")
        assert await page.evaluate("socket.click(...aim, 'again').error") == "stale_frame"
        await page.clock.run_for(50)
        assert await page.inner_text("#score") == "10"
        assert await page.evaluate("clicks.at(-1)") == [round(width / 2), int((height - 1) * y / 1000 + 0.5)]
        await browser.close()


async def test_spoken_commands_and_automatic_clicks_use_separate_sessions() -> None:
    async with TestServer(create_app(model_port=0)) as server, playwright.async_playwright() as driver:
        browser = await launch_browser(driver)
        page = await browser.new_page()
        await page.add_init_script(REALTIME)
        await page.route("**/api/model-status", lambda route: route.fulfill(json={"state": "ready", "speech": False}))
        await page.route(
            "**/microphone.mjs",
            lambda route: route.fulfill(
                content_type="text/javascript",
                body="""
                export {hasVoice} from './microphone.mjs?original';
                export class Microphone {
                  async open(push) {
                    window.speak = () => {
                      push(new Int16Array(3200));
                      push(new Int16Array(12800).fill(1200));
                      push(new Int16Array(4800));
                    };
                  }
                  close() {}
                }
                """,
            ),
        )
        await page.goto(str(server.make_url("/2048/")))
        await page.click("#voice")
        await page.wait_for_function("window.socket?.tools")

        async def say(words: str, action: str, x: int | None = None) -> None:
            point = {"x": x, "y": 950} if x is not None else {}
            await page.evaluate("speak()")
            await page.wait_for_function("socket.frame === 1 && socket.tools[0] === 'command'")
            assert await page.evaluate("socket.tools") == ["command"]
            assert await page.evaluate("!socket.input.video_frames")
            await page.evaluate("socket.finish()")
            assert await page.evaluate("socket.frame") == 2
            assert await page.evaluate("socket.input.video_frames.length === 1")
            assert (
                await page.evaluate(
                    "new Int16Array(Uint8Array.from(atob(socket.input.audio), c => c.charCodeAt(0)).buffer).at(-1)"
                )
                == 1200
            )
            await page.evaluate(
                """args => {
                  socket.deliver({type:'response.function_call_arguments.done', name:'command',
                    arguments: JSON.stringify(args), call_id:'one'});
                  socket.finish();
                }""",
                {"words": words, "action": action, **point},
            )

        for action, words in [("auto", "你自己玩吧"), ("pause", "暂停游戏")]:
            await say(words, action)
            if action == "auto":
                await page.wait_for_function("socket.frame === 1 && socket.tools[0] === 'click'")
                assert await page.evaluate("socket.tools") == ["click"]
                assert await page.evaluate("socket.click(110, 950, 'one').ok")
                await page.evaluate("window.previous = socket")
        assert await page.get_attribute("#auto", "aria-pressed") == "false"
        assert await page.get_attribute("#voice", "aria-pressed") == "true"
        await page.evaluate("previous.click(880, 950, 'stale')")
        assert await page.inner_text("#turns") == "1"

        assert await page.is_disabled('[data-dir="down"]')
        await say("向下", "click", x=630)
        assert await page.evaluate("socket.result.error") == "no_change"
        assert "向下无法移动" in await page.inner_text("#status")
        assert await page.evaluate("clicks.length") == 1
        await say("向上", "click", x=630)
        assert await page.evaluate("socket.result.error") == "miss"
        assert await page.inner_text("#turns") == "1"
        await say("向上", "click", x=370)
        assert await page.evaluate("socket.result.ok")
        assert await page.inner_text("#turns") == "2"
        assert "按口令向上移动" in await page.inner_text("#status")
        await browser.close()


async def test_controller_drives_a_separate_page_and_rejects_old_inputs() -> None:
    from apps.minicpmo_realtime_games.browser_use import VIEWPORT, connect

    async def controls(request):
        return web.Response(
            content_type="text/html",
            text="""
            <button style="position:fixed;inset:40%" onclick="this.textContent=event.isTrusted">Click</button>
            <script>
              document.onkeydown = e => document.title = e.key;
              document.onpointermove = e => {
                if (e.buttons) document.title = 'drag ' + e.clientX;
              };
            </script>
            """,
        )

    app = web.Application()
    app.router.add_get("/", controls)
    async with TestServer(app) as site, TestServer(create_app()) as server, playwright.async_playwright() as driver:
        browser = await launch_browser(driver)
        target = await browser.new_page(viewport=VIEWPORT)
        panel = await browser.new_page(viewport={"width": 980, "height": 760})
        await panel.add_init_script(REALTIME)
        await connect(panel, target, str(server.make_url("/computer.html")), str(site.make_url("/")))
        assert not await target.evaluate("!!window.browserDriver")
        await panel.fill("#task", "点击按钮")
        await panel.check("#single")
        await panel.click("#start")
        await panel.wait_for_function("window.socket?.frame === 1")
        assert await panel.evaluate("socket.tools") == ["click"]
        await panel.evaluate("socket.click(500,500,'one')")
        await panel.wait_for_function("socket.result?.ok && socket.readyState === 3")
        assert await target.inner_text("button") == "true"

        await panel.evaluate("async () => window.rev = (await browserDriver('capture')).revision")
        for name, args in [
            ("click", {"x": 0, "y": 1001}),
            ("move", {"x": True, "y": 500}),
            ("click", {"x": 500, "y": 500, "selector": "button"}),
            ("key_press", {"key": "Control+p"}),
            ("evaluate", {}),
        ]:
            assert not await panel.evaluate("a => browserDriver('input',rev,...a)", [name, args])
        assert await panel.evaluate("browserDriver('input',rev,'key_press',{key:'ArrowLeft'})")
        assert await target.title() == "ArrowLeft"
        assert await panel.evaluate("browserDriver('input',rev,'drag',{x:0,y:0,to_x:1000,to_y:0})")
        assert await target.title() == f"drag {VIEWPORT['width'] - 1}"

        await panel.click("#start")
        await panel.wait_for_function("socket.readyState === 1 && socket.frame === 1")
        await panel.click("#screen")
        assert await panel.evaluate("socket.readyState") == 3
        await target.reload()
        assert not await panel.evaluate("browserDriver('input',rev,'click',{x:500,y:500})")
        assert await target.inner_text("button") == "Click"
        with pytest.raises(playwright.Error):
            await target.goto(str(server.make_url("/2048/")))
        await browser.close()
