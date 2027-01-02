# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import subprocess
import sys
import time

import pytest


@pytest.fixture
def documents(tmp_path, request):
    """Use a separate TextEdit instance and close only our uniquely identified documents."""
    if sys.platform != "darwin" or os.getenv("VLIVE_TEST_TEXTEDIT") != "1":
        pytest.skip("Requires a graphical macOS session with VLIVE_TEST_TEXTEDIT=1")
    import AppKit
    import ApplicationServices

    from apps.vlive.desktop.macos.observe import Document, UnavailableError, attr

    a, b = tmp_path / "vLive-A.txt", tmp_path / "vLive-B.txt"
    if getattr(request, "param", None) == "same-title":
        b = tmp_path / "other" / a.name
        b.parent.mkdir()
    a.write_text("Ada Paris")
    b.write_text("Banana London")
    documents = []
    try:
        for path in (a, b):
            subprocess.run(
                ["open", "-g", "-n", "-a", "TextEdit", str(path), "--args", "-ApplePersistenceIgnoreState", "YES"],
                check=True,
            )
            limit = time.monotonic() + 6
            while True:
                try:
                    documents.append(Document(path))
                    break
                except UnavailableError:
                    if time.monotonic() > limit:
                        raise
                    AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(0.02))
        yield a, b, *documents
    finally:
        for doc in documents:
            if attr(doc.window, "Document") == doc.url:
                close = attr(doc.window, "CloseButton")
                if close:
                    ApplicationServices.AXUIElementPerformAction(close, "AXPress")
        time.sleep(0.2)
        for doc in documents:
            running = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(doc.pid)
            if running and not attr(doc.app, "Windows") and not attr(doc.app, "MainWindow"):
                running.terminate()


@pytest.fixture
def web_root():
    from pathlib import Path

    if not os.getenv("VLIVE_WEB_ROOT"):
        pytest.skip("Requires the local bridge and vLive Web checkout")
    return Path(os.environ["VLIVE_WEB_ROOT"])


@pytest.fixture
def connect(web_root):
    """Real loopback on an ephemeral port, using the same pairing as the CLI."""
    import secrets
    from contextlib import asynccontextmanager

    from aiohttp import ClientSession, web
    from apps.vlive.desktop.serve import application

    @asynccontextmanager
    async def paired(provider):
        key = secrets.token_urlsafe(32)
        runner = web.AppRunner(application(web_root, provider, key), access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            origin = f"http://127.0.0.1:{runner.addresses[0][1]}"
            async with ClientSession() as client, client.ws_connect(origin + "/_desktop", origin=origin) as socket:
                await socket.send_str(key)
                await socket.send_json(["open", [], 1])
                assert (await socket.receive_json(timeout=3))[0] == 1
                yield socket
        finally:
            await runner.cleanup()

    return paired
