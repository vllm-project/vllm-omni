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

from apps.vlive.core.actions import Action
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
