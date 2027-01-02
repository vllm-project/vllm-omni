# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in real TextEdit, Chromium, JobScreen and local vision inference."""

import asyncio
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from conftest import grant_when_idle

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.skipif(
        os.getenv("VLIVE_TEST_AGENT") != "1",
        reason="Requires a dedicated Mac and local vision model",
    ),
]


def focus(doc):
    import AppKit
    import ApplicationServices

    from apps.vlive.desktop.macos.observe import UnavailableError

    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(doc.pid)
    assert app
    if not doc.focused():
        app.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
        ApplicationServices.AXUIElementPerformAction(doc.window, "AXRaise")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(0.1))
        if not doc.focused():
            continue
        try:
            layout = doc.layout()
            time.sleep(0.4)
            if doc.focused() and doc.layout() == layout:
                return
        except UnavailableError:
            time.sleep(0.05)
    pytest.fail("TextEdit did not settle in the foreground")


@asynccontextmanager
async def paired(page, web_root, trial, path, port=0):
    from aiohttp import web

    from apps.vlive.desktop import serve

    key = secrets.token_urlsafe(32)
    runner = web.AppRunner(serve.application(web_root, trial, key), access_log=None, shutdown_timeout=1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        if port:
            # Re-pair the existing JS realm without losing the pending Agent confirmation.
            await page.evaluate("key => history.replaceState(null, '', '/#' + key)", key)
            await page.add_script_tag(path=str(Path(serve.__file__).with_name("bridge.js")))
            await page.evaluate("() => tabCall('open', [])")
        else:
            port = runner.addresses[0][1]
            await page.goto(f"http://127.0.0.1:{port}/#{key}")
            await page.evaluate("""async () => {
                const {JobScreen, job} = await import('./tasks/job/task.mjs');
                const view = globalThis.view = new JobScreen();
                await view.attach();
                globalThis.agent = new job.loop.Agent({
                    screen: view, task: {...job, fixes: {asks: true}},
                    ask: localVision, note: (kind, data) => console.log(kind, JSON.stringify(data)),
                    end: message => { throw Error(message); },
                });
            }""")
        assert trial.observer.target.focused()
        grant_when_idle(trial, path, require_focus=True)
        yield port
        assert not trial.revoked, (trial.stop_reason, trial.takeover_kind)
        await page.evaluate("() => tabCall('close')")
    finally:
        await runner.cleanup()
        await asyncio.to_thread(trial.revoke)


@pytest.mark.parametrize("switch", [True, False], ids=["confirm-after-switch", "correct-active-job"])
def test_agent(documents, web_root, switch):
    import AppKit

    from apps.vlive.desktop.macos.observe import attr

    previous = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    try:
        asyncio.run(asyncio.wait_for(exercise(documents, web_root, switch), timeout=55))
    finally:
        if previous and any(d.focused() for d in documents[2:]):
            previous.activateWithOptions_(0)
    assert [attr(d.editor, "Value") for d in documents[2:]] == [
        "Ada Paris",
        "Banana London",
    ]


async def exercise(documents, web_root, switch):
    from aiohttp import ClientSession
    from playwright.async_api import async_playwright

    from apps.vlive.desktop.macos.edit import EditTrial

    a, b, first, second = documents
    frames, plans = [], []
    async with async_playwright() as pw, ClientSession() as client:

        async def infer(q):
            parts = q.get("before", []) + q.get("after", [])
            assert any(p["type"] == "image_url" for p in parts)
            messages = [
                {"role": "system", "content": q["instructions"]},
                {"role": "user", "content": parts},
            ]
            payload = {
                "model": os.environ["VLIVE_MODEL"],
                "messages": messages,
                "temperature": 0,
                "max_tokens": q["maxTokens"],
            }
            url = f"http://127.0.0.1:{int(os.environ['VLIVE_MODEL_PORT'])}/v1/chat/completions"
            async with client.post(url, json=payload, allow_redirects=False) as reply:
                reply.raise_for_status()
                answer = (await reply.json())["choices"][0]["message"]["content"]
                plans.append(answer)
                print("Plan:", answer)
                return answer

        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.expose_function("localVision", infer)
        page.on("console", lambda m: print(m.text[:250]))

        def track(data):
            if data.startswith('["'):
                frames.append(json.loads(data)[0])

        page.on("websocket", lambda ws: ws.on("framesent", track))

        async def turn(words):
            return await page.evaluate(
                """async words => {
                await agent.typed(words);
                return {question: agent.standing.question, ...view.source, controls: view.controls};
            }""",
                words,
            )

        focus(first)
        trials = [EditTrial(a)]
        async with paired(page, web_root, trials[0], a) as port:
            held = await turn("Type Rome into the Document field.")
            assert "Say yes" in held["question"] and "Rome" in held["question"], held
            assert held["windowId"] == trials[0].observer.window_id
            assert "act" not in frames and "interrupt" not in frames
            assert held["controls"][0]["isFocused"] and held["controls"][0]["asks"]
            print("Held revision", held["taskRevision"])
            count = len(plans)
            assert count > 0 and frames.count("look") >= 2
            if not switch:
                corrected = await turn("No, type Berlin into the Document field instead.")
                print("Corrected revision", corrected["taskRevision"])
                assert corrected["taskRevision"] == held["taskRevision"] + 1
                assert corrected["windowId"] == held["windowId"]
                assert "Berlin" in corrected["question"], corrected
                assert frames.count("interrupt") == 1
                assert frames[frames.index("interrupt") + 1] == "look"
                await page.evaluate("() => agent.stop()")
        if switch:
            focus(second)
            trials.append(EditTrial(b))
            async with paired(page, web_root, trials[1], b, port):
                fresh = await turn("yes")
                assert fresh["windowId"] == trials[1].observer.window_id != held["windowId"]
                assert fresh["controls"] == held["controls"]
                assert fresh["taskRevision"] == held["taskRevision"]
                assert "Say yes" in fresh["question"], fresh
        await browser.close()
        print("Bridge:", frames, "native dispatches:", [len(t.dispatches) for t in trials])
        assert frames.count("interrupt") == (0 if switch else 1)
        assert len(plans) > count
        assert "act" not in frames
        assert all(not t.dispatches for t in trials)
