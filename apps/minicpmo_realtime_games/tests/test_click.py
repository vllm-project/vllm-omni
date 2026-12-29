# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer

from apps.minicpmo_realtime_games.server import create_app

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
playwright = pytest.importorskip("playwright.async_api")

REALTIME = """
Math.random = () => .5;
window.clicks = [];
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
    if (e.type === 'session.update') this.deliver({type:'session.updated'});
    if (e.type === 'input_audio_buffer.append') this.frame = e.audio_end_ms / 1000;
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


@pytest.mark.parametrize(("width", "height", "scale"), [(1230, 810, 1), (390, 844, 2)])
async def test_mouse_control(width: int, height: int, scale: int) -> None:
    async with TestServer(create_app()) as server, playwright.async_playwright() as driver:
        executable = os.environ.get("CHROME_BIN", driver.chromium.executable_path)
        if not Path(executable).is_file():
            pytest.skip("Install Chromium or set CHROME_BIN")
        browser = await driver.chromium.launch(executable_path=executable)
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
        assert not await page.evaluate("socket.click(1001, 950, 'outside').ok")
        assert await page.evaluate("socket.click(110, 950, 'left').ok")
        assert not await page.evaluate("socket.click(880, 950, 'duplicate').ok")
        assert await page.inner_text("#turns") == "1"
        await page.evaluate("socket.finish()")
        await page.wait_for_function("socket.frame === 3")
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
        await page.clock.run_for(2200)
        assert await page.evaluate("socket.click(500, 410, 'center').ok")
        assert await page.evaluate("socket.click(500, 410, 'again').error") == "stale_frame"
        await page.clock.run_for(50)
        assert await page.inner_text("#score") == "10"
        assert await page.evaluate("clicks.at(-1)") == [round(width / 2), int((height - 1) * 0.41 + 0.5)]
        await browser.close()
