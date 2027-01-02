# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Open an isolated Chromium viewport and a separate local MiniCPM-o control window."""

import argparse
import asyncio
import base64
import os

from playwright.async_api import Frame, Page, Route, async_playwright
from yarl import URL

VIEWPORT = {"width": 1080, "height": 810}
COMPACT = {"width": 720, "height": 810}
KEYS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Enter", "Space", "Tab", "Escape")


def point(x: object, y: object, width: int, height: int) -> tuple[int, int]:
    if type(x) is not int or type(y) is not int or not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError("Expected integer coordinates in [0, 1000]")
    return round(x * (width - 1) / 1000), round(y * (height - 1) / 1000)


class Viewport:
    def __init__(self, page: Page, origin: URL):
        self.page = page
        self.origin = origin
        if page.viewport_size is None:
            raise ValueError("A fixed browser viewport is required")
        self.size = page.viewport_size
        self.revision = 0
        self.busy = False
        page.on("framenavigated", self.navigated)

    def navigated(self, frame: Frame) -> None:
        if frame == self.page.main_frame:
            self.revision += 1

    def allowed(self, url: str) -> bool:
        parsed = URL(url)
        return parsed.scheme in ("http", "https") and parsed.is_absolute() and parsed.origin() == self.origin

    async def restrict(self, route: Route) -> None:
        request = route.request
        if request.is_navigation_request() and not self.allowed(request.url):
            await route.abort()
        else:
            await route.continue_()

    def current(self, revision: int) -> bool:
        return revision == self.revision and self.allowed(self.page.url)

    async def capture(self) -> dict[str, str | int] | None:
        revision = self.revision
        if not self.current(revision):
            raise ValueError("Target left the selected origin")
        jpeg = await self.page.screenshot(type="jpeg", quality=85, scale="css", timeout=5000)
        if not self.current(revision):
            return None
        return {"image": base64.b64encode(jpeg).decode("ascii"), "revision": revision}

    async def act(self, revision: int, name: str, args: dict[str, object]) -> bool:
        if self.busy or not self.current(revision) or not isinstance(args, dict):
            return False
        self.busy = True
        try:
            if name == "key_press" and args.keys() == {"key"}:
                key = args["key"]
                if not isinstance(key, str) or key not in KEYS:
                    return False
                await self.page.keyboard.press(key)
                return True
            mouse = self.page.mouse
            start = point(args.get("x"), args.get("y"), **self.size)
            if name == "drag" and args.keys() == {"x", "y", "to_x", "to_y"}:
                end = point(args["to_x"], args["to_y"], **self.size)
                await mouse.move(*start)
                if not self.current(revision):
                    return False
                await mouse.down()
                try:
                    await mouse.move(*end, steps=12)
                finally:
                    await mouse.up()
            elif name in ("click", "move") and args.keys() == {"x", "y"}:
                if name == "click":
                    await mouse.click(*start)
                else:
                    await mouse.move(*start)
            else:
                return False
            return True
        except ValueError:
            return False
        finally:
            self.busy = False


async def connect(panel: Page, page: Page, panel_url: str, url: str) -> None:
    origin = URL(url).origin()
    if origin.scheme not in ("http", "https"):
        raise ValueError("Choose an HTTP or HTTPS page")
    target = Viewport(page, origin)
    await page.context.route("**/*", target.restrict)
    page.on("popup", Page.close)
    await page.goto(url, wait_until="domcontentloaded")

    async def bridge(source: dict[str, object], command: str, *args):
        if source["frame"] != panel.main_frame or panel.url != panel_url:
            raise PermissionError("Only the local control window can use the browser")
        if command == "capture":
            return await target.capture()
        if command == "input":
            return await target.act(*args)
        if command == "config":
            return {"keys": KEYS, "origin": str(origin)}
        raise ValueError("Unknown command")

    await panel.expose_binding("browserDriver", bridge)
    await panel.goto(panel_url)


async def run(port: int, url: str | None, compact: bool) -> None:
    server = f"http://127.0.0.1:{port}"
    async with async_playwright() as driver:
        executable = os.environ.get("CHROME_BIN")
        target = await driver.chromium.launch(executable_path=executable)
        console = await driver.chromium.launch(executable_path=executable, headless=False)
        try:
            page = await target.new_page(
                viewport=COMPACT if compact else VIEWPORT, accept_downloads=False, service_workers="block"
            )
            panel = await console.new_page(no_viewport=True)
            await connect(panel, page, f"{server}/computer.html", url or f"{server}/2048/")
            await panel.wait_for_event("close", timeout=0)
        finally:
            await target.close()
            await console.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7865, help="Local games server port")
    parser.add_argument("--url", help="Trusted test page to open in a fresh browser (default: local 2048)")
    parser.add_argument("--compact", action="store_true", help="Use a 720x810 viewport instead of 1080x810")
    args = parser.parse_args()
    asyncio.run(run(args.port, args.url, args.compact))
