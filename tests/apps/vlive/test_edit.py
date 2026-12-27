# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import time

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def trial(documents):
    from apps.vlive.desktop.macos.edit import EditTrial

    session = EditTrial(documents[0])
    try:
        session.call("open")
        yield session
    finally:
        session.revoke()


def proposal(view, key, text="Ada Rome"):
    return {k: view[k] for k in ("observation_id", "window_id", "window_generation", "task_revision")} | {
        "do": "type",
        "on": 1,
        "action_id": key,
        "text": text,
    }


def grant_when_idle(trial, path, *, require_focus=False):
    """Wait before the grant only. Never repeat a write or ignore an interruption."""
    from apps.vlive.desktop.macos.edit import input_counts
    from apps.vlive.desktop.macos.observe import UnavailableError

    if trial.observer.capture is None:
        trial.call("look")
    deadline = time.monotonic() + 15
    target = trial.observer.target
    while time.monotonic() < deadline:
        try:
            layout = target.layout()
            before = input_counts()
            time.sleep(0.8)
            if before != input_counts() or layout != target.layout():
                continue
            if require_focus and not target.focused():
                pytest.fail("Selected window lost focus before grant")
            trial.grant(path)
            return
        except UnavailableError:
            time.sleep(0.1)
    pytest.fail("No quiet interval for a real TextEdit trial")


def test_real_rejections(documents, trial):
    from apps.vlive.desktop.macos.observe import UnavailableError, attr

    path, other, a, b = documents
    first = trial.call("look")
    assert trial.call("act", proposal(first, "1"))["reason"] == "read_only"
    with pytest.raises(UnavailableError):
        trial.grant(other)
    grant_when_idle(trial, path)
    old = proposal(trial.call("look"), "2", "Ada Paris")
    trial.advance_turn()
    current = trial.call("look")
    assert trial.call("act", old)["reason"] == "stale_task"
    assert trial.call("act", old)["reason"] == "duplicate"
    assert trial.call("act", dict(proposal(current, "3"), window_id="wrong"))["reason"] == "stale_source"
    assert (
        trial.call("act", dict(proposal(current, "4"), observation_id=first["observation_id"]))["reason"]
        == "stale_source"
    )
    assert trial.call("act", dict(proposal(current, "5"), do="submit"))["reason"] == "unsupported"
    invalid = proposal(trial.call("look"), "newline", "Ada Rome\n")
    assert trial.call("act", invalid)["reason"] == "unsupported"
    assert trial.call("act", proposal(trial.call("look"), "6"))["reason"] == "focus_lost"
    assert not trial.dispatches
    assert attr(a.editor, "Value") == "Ada Paris" and attr(b.editor, "Value") == "Banana London"


@pytest.mark.parametrize("documents", ["trailing-newline"], indirect=True)
def test_unrestorable_original(documents, trial):
    from apps.vlive.desktop.macos.observe import attr

    path, _, a, _ = documents
    assert attr(a.editor, "Value") == "Ada Paris\n"
    grant_when_idle(trial, path)
    with pytest.raises(ValueError, match="Unsupported original text"):
        trial.call("look")
    assert not trial.dispatches
    assert attr(a.editor, "Value") == "Ada Paris\n"


def test_geometry_change(documents, trial):
    import ApplicationServices

    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    grant_when_idle(trial, path)
    pending = proposal(trial.call("look"), "old-layout")
    x, y, _, _ = a.layout()[0]
    moved = ApplicationServices.AXValueCreate(ApplicationServices.kAXValueTypeCGPoint, (x + 22, y + 10))
    assert ApplicationServices.AXUIElementSetAttributeValue(a.window, "AXPosition", moved) == 0
    time.sleep(0.1)
    assert trial.call("act", pending)["reason"] == "target_changed"
    assert trial.revoked and not trial.dispatches
    assert attr(a.editor, "Value") == "Ada Paris" and attr(b.editor, "Value") == "Banana London"


def test_local_stop(documents, trial):
    path = documents[0]
    grant_when_idle(trial, path)
    pending = proposal(trial.call("look"), "queued")
    trial.call("close")
    trial.call("close")
    assert trial.call("act", pending)["over"]
    assert not trial.dispatches
    assert trial.observer.capture is None


@pytest.mark.skipif(os.getenv("VLIVE_TEST_TAKEOVER") != "1", reason="Physical input required")
def test_takeover(documents, trial):
    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    grant_when_idle(trial, path)
    pending = proposal(trial.call("look"), "pending")
    print("Waiting for keyboard, click or scroll", flush=True)
    assert trial.wait_stopped(60)
    assert trial.stop_reason == "takeover"
    assert trial.call("act", pending)["reason"] == "takeover"
    assert not trial.dispatches
    assert attr(a.editor, "Value") == "Ada Paris" and attr(b.editor, "Value") == "Banana London"
    print("HID count changed, revoked at", trial.revoked_ns, "dispatches", len(trial.dispatches))


@pytest.fixture
def foreground(documents):
    import AppKit
    import ApplicationServices

    a = documents[2]
    previous = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    running = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(a.pid)
    try:
        assert running.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
        assert ApplicationServices.AXUIElementPerformAction(a.window, "AXRaise") == 0
        deadline = time.monotonic() + 5
        while not a.focused() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert a.focused()
        yield
    finally:
        if previous and a.focused():
            previous.activateWithOptions_(0)


@pytest.mark.skipif(os.getenv("VLIVE_TEST_WRITE") != "1", reason="Foreground input requires opt-in")
def test_reversible_edit(documents, trial, request):
    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    try:
        trial.call("look")
        request.getfixturevalue("foreground")
        grant_when_idle(trial, path, require_focus=True)
        old = proposal(trial.call("look"), "old", "Ada Paris")
        trial.advance_turn()
        change = proposal(trial.call("look"), "correct")
        assert trial.call("act", old)["reason"] == "stale_task"
        result = trial.call("act", change)
        assert result["status"] == "applied", result
        assert attr(a.editor, "Value") == "Ada Rome"
        assert attr(b.editor, "Value") == "Banana London"
        assert trial.call("act", change)["reason"] == "duplicate"
        deadline = time.monotonic() + 2
        view = trial.call("look")
        while int(view["captured_at_ns"]) <= trial.dispatches[-1] and time.monotonic() < deadline:
            time.sleep(0.03)
            view = trial.call("look")
        restore = proposal(view, "restore", "Ada Paris")
        result = trial.call("act", restore)
        assert result["status"] == "applied", result
        assert attr(a.editor, "Value") == "Ada Paris"
        assert attr(b.editor, "Value") == "Banana London"
        assert len(trial.dispatches) == 2
    finally:
        trial.revoke()


def test_external_edit_invalidates_source(documents, trial):
    """Change a real document independently of the agent and check dispatch is blocked."""
    import ApplicationServices

    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    grant_when_idle(trial, path)
    old = proposal(trial.call("look"), "late", "Ada Paris")
    assert attr(a.editor, "Value") == "Ada Paris"
    try:
        assert ApplicationServices.AXUIElementSetAttributeValue(a.editor, "AXValue", "Ada Rome") == 0
        assert attr(a.editor, "Value") == "Ada Rome"
        rejected = trial.call("act", old)
        assert rejected["reason"] == "target_changed", rejected
        assert attr(a.editor, "Value") == "Ada Rome"
        assert not trial.dispatches
    finally:
        if attr(a.editor, "Value") == "Ada Rome" and trial.stop_reason != "takeover":
            assert ApplicationServices.AXUIElementSetAttributeValue(a.editor, "AXValue", "Ada Paris") == 0
    assert attr(a.editor, "Value") == "Ada Paris"
    assert attr(b.editor, "Value") == "Banana London"


def test_static_refresh_before_grant(trial):
    first = trial.call("look")
    barrier = time.monotonic_ns()
    revision = trial.advance_turn()
    current = trial.call("look")
    assert current["task_revision"] == revision
    assert int(first["captured_at_ns"]) <= barrier < int(current["captured_at_ns"])


def test_loopback_correction(documents, connect):
    import asyncio

    from apps.vlive.desktop.macos.edit import EditTrial
    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    trial = EditTrial(path)

    async def exercise():
        async with connect(trial) as socket:
            await asyncio.to_thread(grant_when_idle, trial, path)

            async def call(number, method, argument=None):
                await socket.send_json([method, argument, number])
                try:
                    ident, result = await socket.receive_json(timeout=8)
                except Exception as exc:
                    raise AssertionError((trial.stop_reason, trial.takeover_kind)) from exc
                assert ident == number and "error" not in result, result.get("error")
                return result

            first = await call(2, "look")
            old = proposal(first, "old", "Ada Paris")
            assert await call(3, "interrupt") == {"task_revision": 1}
            current = await call(4, "look")
            await socket.send_json(["look", None, 5])
            await socket.send_json(["act", old, 6])
            replies = dict([await socket.receive_json(timeout=8) for _ in range(2)])
            assert replies[6]["reason"] == "stale_task"
            assert replies[5]["observation_id"] != current["observation_id"]
            assert (await call(7, "act", old))["reason"] == "duplicate"
            rejected = await call(8, "act", proposal(current, "current"))
            assert rejected["action_id"] == "current" and rejected["reason"] == "focus_lost"

    asyncio.run(exercise())
    assert trial.revoked and not trial.dispatches
    assert attr(a.editor, "Value") == "Ada Paris" and attr(b.editor, "Value") == "Banana London"


@pytest.mark.skipif(
    os.getenv("VLIVE_TEST_WRITE") != "1" or os.getenv("VLIVE_TEST_TAKEOVER") != "1",
    reason="Dedicated foreground session and physical Shift press required",
)
def test_foreground_takeover(documents, connect, request):
    """Release an actual pending proposal only after a physical modifier change."""
    import asyncio

    import AppKit
    import Quartz

    from apps.vlive.desktop.macos.edit import EditTrial
    from apps.vlive.desktop.macos.observe import attr

    path, _, a, b = documents
    trial = EditTrial(path)

    async def exercise():
        async with connect(trial) as socket:
            await socket.send_json(["look", None, 2])
            await socket.receive_json(timeout=8)
            request.getfixturevalue("foreground")
            await asyncio.to_thread(grant_when_idle, trial, path, require_focus=True)
            await socket.send_json(["look", None, 3])
            try:
                _, view = await socket.receive_json(timeout=8)
            except Exception as exc:
                raise AssertionError((trial.stop_reason, trial.takeover_kind)) from exc
            assert view["controls"][0]["isFocused"] and a.focused()
            step = proposal(view, "held")
            release = asyncio.Event()

            async def pending():
                await release.wait()
                return await asyncio.to_thread(trial.call, "act", step)

            action = asyncio.create_task(pending())
            await asyncio.sleep(0)
            assert not action.done() and not trial.revoked
            print("Press Shift now", flush=True)
            AppKit.NSBeep()
            assert await asyncio.to_thread(trial.wait_stopped, 15)
            seconds = Quartz.CGEventSourceSecondsSinceLastEventType(
                Quartz.kCGEventSourceStateHIDSystemState, Quartz.kCGEventFlagsChanged
            )
            estimate_ms = (trial.revoked_ns - time.monotonic_ns()) / 1e6 + seconds * 1000
            print("HID last modifier to revocation estimate (ms)", round(estimate_ms, 2))
            release.set()
            result = await action
            assert result["reason"] == "takeover" and not trial.dispatches
            assert trial.takeover_kind == Quartz.kCGEventFlagsChanged
            age = (trial.revoked_ns - int(view["captured_at_ns"])) / 1e6
            print("modifier takeover, source age at revoke (ms)", round(age, 2), "dispatches", len(trial.dispatches))
            assert 0 < age < 3000, "Repeat with a prompt Shift press before frame expiry"
            assert attr(a.editor, "Value") == "Ada Paris" and attr(b.editor, "Value") == "Banana London"

    asyncio.run(exercise())
