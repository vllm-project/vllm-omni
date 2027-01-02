# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import time

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def recognize(snapshot):
    import Foundation
    import Quartz
    import Vision

    data = Foundation.NSData.alloc().initWithBase64EncodedString_options_(snapshot["picture"].split(",")[1], 0)
    image = Quartz.CGImageSourceCreateImageAtIndex(Quartz.CGImageSourceCreateWithData(data, None), 0, None)
    assert Quartz.CGImageGetWidth(image) == snapshot["part"]["width"] * snapshot["scale"]
    assert Quartz.CGImageGetHeight(image) == snapshot["part"]["height"] * snapshot["scale"]
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
    request.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, Foundation.NSDictionary.dictionary())
    ok, _ = handler.performRequests_error_([request], None)
    assert ok
    return " ".join(str(r.topCandidates_(1)[0].string()) for r in request.results()).lower()


def settle(doc):
    from apps.vlive.desktop.macos.observe import UnavailableError

    deadline = time.monotonic() + 3
    stable = None
    start = time.monotonic()
    while time.monotonic() < deadline:
        try:
            layout = doc.layout()
        except UnavailableError:
            layout = None
        if stable != layout:
            stable, start = layout, time.monotonic()
        if stable and time.monotonic() - start > 0.4:
            return stable
        time.sleep(0.05)
    pytest.fail("Window geometry failed to stabilize")


def test_observe(documents):
    import ApplicationServices

    from apps.vlive.desktop.macos.observe import Observer, attr

    path, _, a, b = documents
    settle(a)
    obs = Observer(path)
    obs.call("open")
    try:
        first = obs.call("look")
        assert obs.call("act", {"do": "type", "on": 1, "text": "Rome"})["result"].endswith("read-only session")
        assert attr(a.editor, "Value") == "Ada Paris"
        x, y, width, height = obs.layout[0]
        for key, kind, pair in [
            ("AXPosition", ApplicationServices.kAXValueTypeCGPoint, (x + 30, y + 18)),
            ("AXSize", ApplicationServices.kAXValueTypeCGSize, (width + 48, height + 36)),
        ]:
            value = ApplicationServices.AXValueCreate(kind, pair)
            assert ApplicationServices.AXUIElementSetAttributeValue(a.window, key, value) == 0
        position = ApplicationServices.AXValueCreate(ApplicationServices.kAXValueTypeCGPoint, (x + 30, y + 18))
        assert ApplicationServices.AXUIElementSetAttributeValue(b.window, "AXPosition", position) == 0
        assert settle(a)[0][:2] == settle(b)[0][:2]
        second = obs.call("look")
        assert second["part"]["width"] == width + 48
        assert obs.layout[0][:2] == (x + 30, y + 18)
        assert second["window_generation"] > first["window_generation"]
        assert second["window_id"] == first["window_id"]
        assert int(second["captured_at_ns"]) > int(first["captured_at_ns"])
        time.sleep(0.12)
        covered = obs.call("look")
        assert covered["window_generation"] == second["window_generation"]
        assert covered["observation_id"] != second["observation_id"]
        (field,) = covered["controls"]
        assert not field["isFocused"]
        assert field["value"] == field["now"] == ""
        (wx, wy, ww, wh), (ex, ey, ew, eh) = a.layout()
        assert field["x"] - field["w"] / 2 == max(0, ex - wx)
        assert field["y"] - field["h"] / 2 == max(0, ey - wy)
        assert field["x"] + field["w"] / 2 == min(ww, ex + ew - wx)
        assert field["y"] + field["h"] / 2 == min(wh, ey + eh - wy)
        assert attr(b.editor, "Value") == "Banana London"
        assert ApplicationServices.AXUIElementPerformAction(attr(a.window, "CloseButton"), "AXPress") == 0
        time.sleep(0.12)
        with pytest.raises(ValueError):
            obs.call("look")
        assert obs.revoked and obs.capture is None
        for sample in [first, second, covered]:
            text = recognize(sample)
            assert "paris" in text and "london" not in text
    finally:
        obs.call("close")
        obs.call("close")


@pytest.mark.skipif(not os.getenv("VLIVE_WEB_ROOT"), reason="Optional #13125 integration")
def test_preview(documents):
    import subprocess
    import sys
    from pathlib import Path

    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    settle(a)
    web_root = os.environ["VLIVE_WEB_ROOT"]
    subprocess.run(
        ["node", str(Path(__file__).with_name("preview.cjs")), str(path), web_root],
        env={**os.environ, "PYTHON": sys.executable},
        check=True,
        timeout=35,
    )
    assert attr(a.editor, "Value") == "Ada Paris"
    assert attr(b.editor, "Value") == "Banana London"


def test_static_window_after_barrier(documents):
    from apps.vlive.desktop.macos.observe import Observer

    path, _, a, _ = documents
    settle(a)
    observer = Observer(path)
    try:
        observer.call("open")
        initial = observer.call("look")
        barrier = time.monotonic_ns()
        view = observer.look(after_ns=barrier)
        assert int(initial["captured_at_ns"]) < barrier < int(view["captured_at_ns"])
        assert view["window_generation"] == initial["window_generation"]
        following = observer.call("look")
        assert int(following["captured_at_ns"]) >= int(view["captured_at_ns"])
        assert "paris" in recognize(view)
    finally:
        observer.revoke()


@pytest.mark.parametrize("control", ["close", "disconnect", "interrupt"])
def test_loopback_control(documents, connect, control):
    import asyncio

    from apps.vlive.desktop.macos.observe import Observer

    settle(documents[2])
    observer = Observer(documents[0])

    async def exercise():
        async with connect(observer) as socket:
            await socket.send_json(["look", None, 2])
            ident, before = await socket.receive_json(timeout=8)
            assert ident == 2 and before["picture"]
            if control == "disconnect":
                await socket.close()
            else:
                await socket.send_json([control, None, 3])
                ident, reply = await socket.receive_json(timeout=2)
                assert ident == 3
                if control == "interrupt":
                    assert reply == {"task_revision": before["task_revision"] + 1}
                    await socket.send_json(["look", None, 4])
                    ident, after = await socket.receive_json(timeout=8)
                    assert ident == 4 and after["task_revision"] == reply["task_revision"]
                    assert int(after["captured_at_ns"]) > int(before["captured_at_ns"])
                    assert after["window_id"] == before["window_id"]
                else:
                    assert reply == {} and observer.revoked
        assert observer.revoked and observer.capture is None and observer._encoded is None

    asyncio.run(exercise())


@pytest.mark.parametrize("documents", ["same-title"], indirect=True)
def test_same_title_requires_new_grant(documents):
    import ApplicationServices

    from apps.vlive.desktop.macos.observe import Observer, attr

    path, other_path, a, b = documents
    settle(a)
    settle(b)
    assert attr(a.window, "Title") == attr(b.window, "Title")
    first = Observer(path)
    second = Observer(other_path)
    try:
        first.call("open")
        sample = first.call("look")
        assert ApplicationServices.AXUIElementPerformAction(attr(a.window, "CloseButton"), "AXPress") == 0
        time.sleep(0.2)
        with pytest.raises(ValueError):
            first.call("look")
        assert first.revoked and first.capture is None
        second.call("open")
        replacement = second.call("look")
        assert sample["window_id"] != replacement["window_id"]
        assert "paris" in recognize(sample) and "london" in recognize(replacement)
    finally:
        first.revoke()
        second.revoke()
