# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Mac device preflight tests. Never launch applications or post system events."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("AppKit")
pytest.importorskip("sounddevice")

from apps.vlive.core.desktop.actions import Action
from apps.vlive.core.device import UnavailableError
from apps.vlive.platforms.macos import desktop

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def panel(monkeypatch):
    target = (os.getpid(), None, 1, 1710, 1112, None)
    monkeypatch.setattr(desktop, "focus", lambda: target)
    monkeypatch.setattr(desktop, "authorized", lambda control: control)
    monkeypatch.setattr(desktop, "_secure", lambda: False)
    return target


@pytest.mark.parametrize("name", ["QQ", "WPS"])
def test_external_app_from_panel(monkeypatch, panel, name):
    activate = AsyncMock(return_value="app_frontmost")
    monkeypatch.setattr(desktop, "activate", activate)
    assert asyncio.run(desktop.execute(Action("open_app", name), panel, True, lambda: True)) == "app_frontmost"
    activate.assert_awaited_once()


@pytest.mark.parametrize("name", ["vLive", desktop.SELF_ID])
def test_no_self_activation(panel, name):
    with pytest.raises(UnavailableError, match="self_activation"):
        asyncio.run(desktop.execute(Action("open_app", name), panel, True, lambda: True))


@pytest.mark.parametrize("reason", ["revoked", "permission_denied", "secure_input", "focus_changed", "self_target"])
def test_panel_guards(monkeypatch, panel, reason):
    monkeypatch.setattr(desktop, "activate", AsyncMock(side_effect=AssertionError))
    monkeypatch.setattr(desktop, "_secure", lambda: reason == "secure_input")
    monkeypatch.setattr(desktop, "authorized", lambda _: reason != "permission_denied")
    if reason == "focus_changed":
        monkeypatch.setattr(desktop, "focus", lambda: ())
    if reason == "self_target":
        monkeypatch.setattr(desktop.Quartz, "CGEventCreateKeyboardEvent", lambda *_: pytest.fail("input attempted"))
    action = Action("key", "TAB") if reason == "self_target" else Action("open_app", "QQ")
    with pytest.raises(UnavailableError, match=reason) as err:
        asyncio.run(desktop.execute(action, panel, True, lambda: reason != "revoked"))
    assert err.value.failure == "blocked"


def test_unique_localized_initialism(monkeypatch, tmp_path):
    bundle = SimpleNamespace(
        bundleIdentifier=lambda: "org.example.office", objectForInfoDictionaryKey_=lambda key: "WPS Office"
    )
    fake = SimpleNamespace(bundleWithPath_=lambda path: bundle)
    monkeypatch.setattr(desktop.AppKit, "NSBundle", fake)
    paths = [tmp_path / "wpsoffice.app"]
    monkeypatch.setattr(desktop.Path, "glob", lambda folder, pattern: paths if str(folder) == "/Applications" else [])
    assert desktop.installed_app("wps") == paths[0].resolve()
    assert desktop.installed_app("wp") is None
    paths.append(tmp_path / "other.app")
    with pytest.raises(UnavailableError, match="ambiguous_app"):
        desktop.installed_app("wps")


@pytest.mark.parametrize("result", ["observed", "wrong_foreground", "failed"])
def test_background_reopens_running_application(monkeypatch, result):
    """An accepted launch request is not evidence of a foreground change."""
    app = SimpleNamespace(
        localizedName=lambda: "Example",
        bundleIdentifier=lambda: "org.example.app",
        bundleURL=lambda: "test-url",
        processIdentifier=lambda: os.getpid() + 1,
        isTerminated=lambda: False,
    )
    events = []

    def reopen(url, config, done):
        assert url == "test-url" and config.activates()
        events.append("reopen")
        done(app if result != "failed" else None, None)

    workspace = SimpleNamespace(
        runningApplications=lambda: [app],
        openApplicationAtURL_configuration_completionHandler_=reopen,
        frontmostApplication=lambda: app if result == "observed" else SimpleNamespace(processIdentifier=os.getpid),
    )
    monkeypatch.setattr(desktop.AppKit, "NSWorkspace", SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setattr(desktop.AppKit, "NSBundle", SimpleNamespace(bundleWithURL_=lambda url: app))

    async def run():
        call = desktop.activate("Example", lambda: events.append("checked"))
        if result == "observed":
            assert await call == "app_frontmost"
        else:
            with pytest.raises(
                desktop.ActivationError, match="foreground_timeout" if result == "wrong_foreground" else "launch_failed"
            ):
                await call
        assert events == ["checked", "reopen"]

    asyncio.run(run())


def test_stream_keeps_latest_complete_frame_and_preserves_capture_time(monkeypatch):
    import threading

    from apps.vlive.platforms.macos import capture

    async def run():
        out = capture.StreamOutput.alloc().init()
        out.lock = threading.Lock()
        out.loop = asyncio.get_running_loop()
        out.ready = asyncio.Event()
        out.active = True
        out.last = 0
        out.notified = False
        out.latest = out.error = None
        kit = capture.ScreenCaptureKit
        cm = capture.CoreMedia
        monkeypatch.setattr(
            cm, "CMSampleBufferGetSampleAttachmentsArray", lambda sample, _: [{kit.SCStreamFrameInfoStatus: sample[0]}]
        )
        monkeypatch.setattr(cm, "CMSampleBufferGetImageBuffer", lambda sample: sample[1])
        monkeypatch.setattr(
            cm, "CMSampleBufferGetPresentationTimeStamp", lambda sample: cm.CMTimeMake(sample[1], 1_000_000_000)
        )
        for status, stamp in [(0, 10), (0, 20), (0, 15), (1, 30)]:
            out.stream_didOutputSampleBuffer_ofType_(None, (status, stamp), kit.SCStreamOutputTypeScreen)
        await asyncio.wait_for(out.ready.wait(), 1)
        assert out.latest == (20, 20)
        out.active = False
        out.stream_didOutputSampleBuffer_ofType_(None, (0, 40), kit.SCStreamOutputTypeScreen)
        assert out.latest == (20, 20)

    asyncio.run(run())


@pytest.mark.parametrize("role", ["AXTextField", "AXTextArea"])
@pytest.mark.parametrize("span", [(1, 2), (5, 0), (-1, 0), (3, 4), None])
def test_snapshot_real_ax_range(monkeypatch, role, span):
    from apps.vlive.platforms.macos import observation as obs

    ax = obs.ApplicationServices
    root = ax.AXUIElementCreateApplication(os.getpid())
    box = (10, 20, 100, 80)
    target = obs.Target(os.getpid(), box, 1, 800, 600, obs.CFHash(root))
    monkeypatch.setattr(obs, "os", SimpleNamespace(getpid=lambda: -1))
    running = SimpleNamespace(
        runningApplicationWithProcessIdentifier_=lambda _: SimpleNamespace(localizedName=lambda: "Fixture")
    )
    monkeypatch.setattr(obs, "AppKit", SimpleNamespace(NSRunningApplication=running))
    monkeypatch.setattr(ax, "AXUIElementCopyAttributeValues", lambda *_: (0, []))
    attrs = {
        "FocusedWindow": root,
        "FocusedUIElement": root,
        "Role": role,
        "Position": ax.AXValueCreate(ax.kAXValueTypeCGPoint, box[:2]),
        "Size": ax.AXValueCreate(ax.kAXValueTypeCGSize, box[2:]),
        "NumberOfCharacters": 5,
        "SelectedTextRange": ax.AXValueCreate(ax.kAXValueTypeCFRange, span)
        if span
        else ax.AXValueCreate(ax.kAXValueTypeCGPoint, (0, 1)),
    }
    monkeypatch.setattr(obs, "attr", lambda _, key: attrs.get(key))
    state = obs.snapshot(target)
    assert state["controls"] == []
    if span in ((1, 2), (5, 0)):
        assert (state["length"], state["selection"]) == (5, span[1])
    else:
        assert "selection" not in state and "length" not in state
    attrs["Subrole"] = "AXSecureTextField"
    assert "length" not in obs.snapshot(target)


@pytest.mark.parametrize(
    "name,key",
    [
        ("activate_element", "AXPress"),
        ("select_element", "AXSelected"),
        ("focus_element", "AXFocused"),
        ("expand_element", "AXExpanded"),
        ("scroll_to_element", "AXScrollToVisible"),
    ],
)
def test_ax_post_once_after_revalidation(monkeypatch, name, key):
    from apps.vlive.core.desktop.accessibility import Element

    target = (987654, None, 1, 800, 600, None)
    node = object()
    posted = []
    monkeypatch.setattr(desktop, "focus", lambda: target)
    monkeypatch.setattr(desktop, "authorized", lambda _: True)
    monkeypatch.setattr(desktop, "_secure", lambda: False)
    monkeypatch.setattr(desktop, "resolve_element", lambda *_: node)

    def post(*args):
        posted.append(args)
        return 0 if len(posted) == 1 else -25204

    monkeypatch.setattr(desktop.ApplicationServices, "AXUIElementPerformAction", post)
    monkeypatch.setattr(desktop.ApplicationServices, "AXUIElementSetAttributeValue", post)
    action = Action(name, Element(dict(x=20, y=20), node))
    assert asyncio.run(desktop.execute(action, target, True, lambda: True)) == "posted"
    assert len(posted) == 1 and posted[0][:2] == (node, key)
    checks = iter([True, False])
    with pytest.raises(UnavailableError):
        asyncio.run(desktop.execute(action, target, True, lambda: next(checks)))
    assert len(posted) == 1
    monkeypatch.setattr(desktop.Quartz, "CGEventPost", lambda *_: pytest.fail("unexpected fallback click"))
    with pytest.raises(ValueError):
        asyncio.run(desktop.execute(action, target, True, lambda: True))
    assert len(posted) == 2


def test_ax_tree_handles_are_local_and_replacements_fail_closed(monkeypatch):
    import json

    from apps.vlive.core.desktop.accessibility import Element, Snapshot
    from apps.vlive.core.desktop.state import DesktopState
    from apps.vlive.platforms.macos import observation as obs

    ax = obs.ApplicationServices
    win, table, row, secure, replacement = [object() for _ in range(5)]
    children = {win: [table, secure], table: [row]}
    data: dict[object, dict] = {
        win: dict(Role="AXWindow", FocusedWindow=win),
        table: dict(Role="AXTable"),
        secure: dict(Role="AXTextField", Subrole="AXSecureTextField", Title="Secret"),
        row: dict(Role="AXRow", Title="Article", Selected=False),
    }
    data[replacement] = data[row]
    monkeypatch.setattr(obs, "CFHash", lambda _: 1)
    monkeypatch.setattr(obs, "geometry", lambda _: (10, 20, 100, 40))
    monkeypatch.setattr(obs, "attr", lambda node, key: data[node].get(key))
    monkeypatch.setattr(ax, "AXUIElementCreateApplication", lambda _: win)
    monkeypatch.setattr(ax, "AXUIElementSetMessagingTimeout", lambda *_: 0)
    monkeypatch.setattr(ax, "AXUIElementCopyActionNames", lambda *_: (0, ["AXPress"]))
    monkeypatch.setattr(ax, "AXUIElementIsAttributeSettable", lambda *_: (0, True))
    monkeypatch.setattr(
        ax, "AXUIElementCopyAttributeValues", lambda node, key, i, n, out: (0, children.get(node, [])[i : i + n])
    )
    state = Snapshot(app="Fixture", controls=[])
    obs.collect(state, win, 800, 600)
    encoded = json.dumps(state)
    assert "Secret" not in encoded and "handles" not in encoded
    (control,) = DesktopState.read(json.loads(encoded), frame="v2").controls
    assert control["group"] == "Table" and control["operations"] == ("activate_element", "select_element")
    element = Element(control, state.handles[control["path"]])
    target = obs.Target(1, (0, 0, 800, 600), 1, 800, 600, 1)
    assert obs.resolve_element(target, element, "select_element") is row
    children[table] = [replacement]
    with pytest.raises(ValueError):
        obs.resolve_element(target, element, "select_element")
    children[table] = [row]
    data[row]["Selected"] = True
    with pytest.raises(ValueError):
        obs.resolve_element(target, element, "select_element")


@pytest.mark.parametrize("key", ["CMD+RETURN", "COMMAND+SHIFT+BACKSPACE", "⌘+DELETE"])
def test_sensitive_shortcut_never_posts(monkeypatch, panel, key):
    from apps.vlive.platforms.macos.observation import Target

    target = Target(123456, (1, 1, 200, 200), 1, 800, 600, 4, object())
    monkeypatch.setattr(desktop, "focus", lambda: target)
    monkeypatch.setattr(desktop.Quartz, "CGEventCreateKeyboardEvent", lambda *_: pytest.fail("input attempted"))
    with pytest.raises(desktop.ManualActionError):
        asyncio.run(desktop.execute(Action("key", key), target, True, lambda: True))


@pytest.mark.parametrize("missing", [True, False])
def test_keyboard_requires_original_control(monkeypatch, panel, missing):
    from apps.vlive.platforms.macos.observation import Target

    target = Target(123456, (1, 1, 200, 200), 1, 800, 600, 4, None if missing else object())
    monkeypatch.setattr(desktop, "focus", lambda: target if missing else target._replace(focused=object()))
    monkeypatch.setattr(desktop.Quartz, "CGEventCreateKeyboardEvent", lambda *_: pytest.fail("input attempted"))
    with pytest.raises(UnavailableError, match="unknown_focus" if missing else "focus_changed"):
        asyncio.run(desktop.execute(Action("type_text", "abc"), target, True, lambda: True))


def test_mouse_and_escape_takeover(monkeypatch):
    events = []
    hooks = SimpleNamespace(addGlobalMonitorForEventsMatchingMask_handler_=lambda mask, hook: (mask, hook))
    monkeypatch.setattr(desktop.AppKit, "NSEvent", hooks)
    monkeypatch.setattr(hooks, "removeMonitor_", lambda token: events.append(token), raising=False)
    remove = desktop.monitor(lambda: events.append("pause"), lambda: events.append("stop"))
    remove()
    mask, handler = events.pop()
    move = desktop.AppKit.NSEventTypeMouseMoved
    assert mask & (1 << move)
    handler(SimpleNamespace(CGEvent=lambda: None, type=lambda: move))
    for stamp in (1.0, 3.0, 3.4):
        handler(
            SimpleNamespace(
                CGEvent=lambda: None,
                type=lambda: desktop.AppKit.NSEventTypeKeyDown,
                isARepeat=lambda: False,
                keyCode=lambda: 53,
                timestamp=lambda: stamp,
            )
        )
    assert events == ["pause", "pause", "pause", "stop"]


def test_manual_stop_for_sensitive_click(monkeypatch, panel):
    from apps.vlive.platforms.macos import app

    target = (123456, (1, 1, 200, 200), 1, 800, 600, 4)
    monkeypatch.setattr(desktop, "focus", lambda: target)
    monkeypatch.setattr(desktop, "attr", lambda node, key: {"Role": "AXButton", "Title": "\u53d1\u9001"}.get(key))
    monkeypatch.setattr(desktop.ApplicationServices, "AXUIElementCopyElementAtPosition", lambda *_: (0, object()))
    monkeypatch.setattr(desktop.Quartz, "CGEventCreateMouseEvent", lambda *_: pytest.fail("input attempted"))
    stops: list[object] = []
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app.Mac(stops.append).execute(Action("click", (400, 450)), target, True, lambda: True))
    assert len(stops) == 1


def test_takeover_with_quartz_events(monkeypatch):
    # Construct real macOS event objects without sending input to other applications.
    appkit = desktop.AppKit
    quartz = desktop.Quartz
    make_event = appkit.NSEvent.eventWithCGEvent_
    hooks = SimpleNamespace(addGlobalMonitorForEventsMatchingMask_handler_=lambda mask, hook: hook)
    monkeypatch.setattr(appkit, "NSEvent", hooks)
    events = []
    monkeypatch.setattr(hooks, "removeMonitor_", lambda token: events.append(token), raising=False)
    remove = desktop.monitor(lambda: events.append("pause"), lambda: events.append("stop"))
    remove()
    handler = events.pop()
    for stamp, marker in enumerate([desktop.MARKER, 0, 0], 1):
        raw = quartz.CGEventCreateKeyboardEvent(None, 53, True)
        quartz.CGEventSetTimestamp(raw, stamp * 250_000_000)
        quartz.CGEventSetIntegerValueField(raw, quartz.kCGEventSourceUserData, marker)
        handler(make_event(raw))
    assert events == ["pause", "stop"]


def test_typing_stops_after_revocation(monkeypatch, panel):
    from apps.vlive.platforms.macos.observation import Target

    target = Target(123456, (1, 1, 200, 200), 1, 800, 600, 4, object())
    monkeypatch.setattr(desktop, "focus", lambda: target)
    posts = []
    monkeypatch.setattr(desktop.Quartz, "CGEventPostToPid", lambda pid, event: posts.append(event))
    monkeypatch.setattr(desktop.Quartz, "CGEventPost", lambda *_: pytest.fail("unexpected global post"))
    with pytest.raises(RuntimeError, match="revoked"):
        asyncio.run(desktop.execute(Action("type_text", "abc"), target, True, lambda: not posts))
    assert [desktop.Quartz.CGEventGetType(e) for e in posts] == [
        desktop.Quartz.kCGEventKeyDown,
        desktop.Quartz.kCGEventKeyUp,
    ]


def test_preflight_rejects_moved_caret_and_secure_input(monkeypatch):
    from apps.vlive.core.device import UnavailableError
    from apps.vlive.platforms.macos import observation as obs

    ui = dict(role="field", focus_known=True, length=10, selection=0, selection_start=4)
    frame = SimpleNamespace(ui=ui, target=SimpleNamespace(focused=object()))
    monkeypatch.setattr(obs, "attr", lambda *_: None)
    monkeypatch.setattr(obs, "editor_state", lambda _: dict(ui, selection_start=5))
    with pytest.raises(UnavailableError, match="selection_changed"):
        obs.validate_edit(frame)
    monkeypatch.setattr(obs, "attr", lambda *_: "AXSecureTextField")
    with pytest.raises(UnavailableError, match="secure_input"):
        obs.validate_edit(frame)


@pytest.mark.parametrize("name,value", [("key", "CMD+W"), ("key", "CMD+Q"), ("show_desktop", None)])
def test_window_and_desktop_actions_without_focused_child(monkeypatch, panel, name, value):
    from apps.vlive.core.desktop.actions import decode
    from apps.vlive.platforms.macos.observation import Target

    target = Target(123456, (1, 1, 200, 200), 1, 800, 600, 4, None)
    monkeypatch.setattr(desktop, "focus", lambda: target)
    posted = []
    monkeypatch.setattr(desktop.Quartz, "CGEventPost", lambda _, event: posted.append(event))
    monkeypatch.setattr(desktop.Quartz, "CGEventPostToPid", lambda *_: pytest.fail("local key"))
    action = decode(name, "{}") if not value else Action(name, value)
    assert asyncio.run(desktop.execute(action, target, True, lambda: True)) == "posted"
    assert len(posted) == 2
    monkeypatch.setattr(desktop, "focus", lambda: target._replace(window_hash=5))
    with pytest.raises(UnavailableError, match="focus_changed"):
        asyncio.run(desktop.execute(action, target, True, lambda: True))
    assert len(posted) == 2
