# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""All permission and target checks run on the application thread immediately before posting."""

import asyncio
import ctypes
import os
from pathlib import Path

import AppKit
import ApplicationServices
import objc
import Quartz

from apps.vlive.core.desktop.accessibility import OPERATIONS
from apps.vlive.core.desktop.actions import require, window_shortcut
from apps.vlive.core.device import ActivationError, PartialInputError, UnavailableError

from .capture import authorized
from .observation import ACTIONS, ATTRIBUTES, attr, focus, resolve_element

MARKER = 0x764C697665
_secure = ctypes.CDLL(str(Path("/System/Library/Frameworks/Carbon.framework") / "Carbon")).IsSecureEventInputEnabled
_secure.restype = ctypes.c_bool
KEYS = {
    "A": 0,
    "S": 1,
    "D": 2,
    "F": 3,
    "H": 4,
    "G": 5,
    "Z": 6,
    "X": 7,
    "C": 8,
    "V": 9,
    "B": 11,
    "Q": 12,
    "W": 13,
    "E": 14,
    "R": 15,
    "Y": 16,
    "T": 17,
    "1": 18,
    "2": 19,
    "3": 20,
    "4": 21,
    "6": 22,
    "5": 23,
    "=": 24,
    "9": 25,
    "7": 26,
    "-": 27,
    "8": 28,
    "0": 29,
    "]": 30,
    "O": 31,
    "U": 32,
    "[": 33,
    "I": 34,
    "P": 35,
    "RETURN": 36,
    "ENTER": 36,
    "L": 37,
    "J": 38,
    "'": 39,
    "K": 40,
    ";": 41,
    "BACKSLASH": 42,
    ",": 43,
    "/": 44,
    "N": 45,
    "M": 46,
    ".": 47,
    "TAB": 48,
    "SPACE": 49,
    "GRAVE": 50,
    "BACKSPACE": 51,
    "ESC": 53,
    "ESCAPE": 53,
    "HOME": 115,
    "PAGEUP": 116,
    "DELETE": 117,
    "END": 119,
    "PAGEDOWN": 121,
    "LEFT": 123,
    "RIGHT": 124,
    "DOWN": 125,
    "UP": 126,
    "F1": 122,
    "F2": 120,
    "F3": 99,
    "F4": 118,
    "F5": 96,
    "F6": 97,
    "F7": 98,
    "F8": 100,
    "F9": 101,
    "F10": 109,
    "F11": 103,
    "F12": 111,
}
KEYS.update(ARROWLEFT=123, ARROWRIGHT=124, ARROWDOWN=125, ARROWUP=126)
MODS = {
    alias: flag
    for group, flag in (
        ("CMD COMMAND ⌘", Quartz.kCGEventFlagMaskCommand),
        ("CTRL CONTROL ⌃", Quartz.kCGEventFlagMaskControl),
        ("SHIFT ⇧", Quartz.kCGEventFlagMaskShift),
        ("OPT ALT OPTION ⌥", Quartz.kCGEventFlagMaskAlternate),
        ("FN", Quartz.kCGEventFlagMaskSecondaryFn),
    )
    for alias in group.split()
}


class ManualActionError(Exception):
    """Stop automation and leave the operation to the user."""


def sensitive_label(label):
    if not isinstance(label, str):
        return False
    return label.strip().casefold() in {
        "send",
        "send message",
        "send email",
        "pay",
        "pay now",
        "place order",
        "delete",
        "delete permanently",
        "empty trash",
        "\u53d1\u9001",
        "\u53d1\u9001\u6d88\u606f",
        "\u53d1\u9001\u90ae\u4ef6",
        "\u652f\u4ed8",
        "\u7acb\u5373\u652f\u4ed8",
        "\u63d0\u4ea4\u8ba2\u5355",
        "\u5220\u9664",
        "\u6c38\u4e45\u5220\u9664",
        "\u6e05\u5012\u5e9f\u7eb8\u7bd3",
    }


def check_control(node):
    if node and attr(node, "Role") in ("AXButton", "AXMenuItem", "AXLink"):
        if any(sensitive_label(attr(node, key)) for key in ("Title", "Description", "Help")):
            raise ManualActionError


def monitor(takeover, stop):
    escape = None

    def on_event(event):
        nonlocal escape
        raw = event.CGEvent()
        if raw and Quartz.CGEventGetIntegerValueField(raw, Quartz.kCGEventSourceUserData) == MARKER:
            return
        if event.type() == AppKit.NSEventTypeKeyDown and not event.isARepeat() and event.keyCode() == KEYS["ESC"]:
            now = event.timestamp()
            if escape is not None and 0 < now - escape <= 1:
                escape = None
                stop()
                return
            escape = now
        elif event.type() != AppKit.NSEventTypeMouseMoved:
            escape = None
        takeover()

    mask = sum(1 << i for i in (1, 3, 5, 6, 7, 10, 22, 25, 27))
    token = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(mask, on_event)
    require(token)
    return lambda: AppKit.NSEvent.removeMonitor_(token)


SELF_ID = "org.vllm.vlive.prototype"


def installed_app(name):
    exact, short = set(), set()
    roots = (
        Path("/Applications"),
        Path("/System/Applications"),
        Path("/System/Applications/Utilities"),
        Path.home() / "Applications",
    )
    with objc.autorelease_pool():
        for folder in roots:
            for path in folder.glob("*.app"):
                bundle = AppKit.NSBundle.bundleWithPath_(str(path))
                if not bundle or not bundle.bundleIdentifier():
                    continue
                names = [path.stem, str(bundle.bundleIdentifier())]
                for key in ("CFBundleDisplayName", "CFBundleName"):
                    label = bundle.objectForInfoDictionaryKey_(key)
                    if not label:
                        continue
                    names.append(str(label))
                    first, sep, _ = str(label).partition(" ")
                    if sep and first.isalpha() and first.isupper() and len(first) >= 3 and first.casefold() == name:
                        short.add(path.resolve())
                if name in (n.casefold() for n in names):
                    exact.add(path.resolve())
    matches = exact or short
    if len(matches) > 1:
        raise UnavailableError("ambiguous_app")
    return next(iter(matches), None)


async def activate(name, check):
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    name = name.strip()
    key = name.casefold()
    if key in ("vlive", SELF_ID):
        raise UnavailableError("self_activation", failure="blocked")
    matches = [
        a
        for a in workspace.runningApplications()
        if not a.isTerminated()
        and key in (str(a.localizedName() or "").casefold(), str(a.bundleIdentifier() or "").casefold())
    ]
    if len(matches) > 1:
        raise UnavailableError("ambiguous_app")
    if matches:
        app = matches[0]
        if app.processIdentifier() == os.getpid() or app.bundleIdentifier() == SELF_ID:
            raise UnavailableError("self_activation", failure="blocked")
        url = app.bundleURL()
    else:
        path = await asyncio.to_thread(installed_app, key)
        url = (
            AppKit.NSURL.fileURLWithPath_(str(path)) if path else workspace.URLForApplicationWithBundleIdentifier_(name)
        )
    if not url:
        raise UnavailableError("app_not_found")
    bundle = AppKit.NSBundle.bundleWithURL_(url)
    if not bundle or not bundle.bundleIdentifier():
        raise UnavailableError("invalid_app")
    if bundle.bundleIdentifier() == SELF_ID:
        raise UnavailableError("self_activation", failure="blocked")

    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def launched(application, error):
        def resolve():
            if not future.done():
                future.set_result(application if error is None else None)

        loop.call_soon_threadsafe(resolve)

    config = AppKit.NSWorkspaceOpenConfiguration.configuration()
    config.setActivates_(True)
    check()
    workspace.openApplicationAtURL_configuration_completionHandler_(url, config, launched)
    try:
        app = await asyncio.wait_for(future, 5)
    except TimeoutError as exc:
        raise ActivationError("launch_timeout") from exc
    if not app or app.bundleIdentifier() != bundle.bundleIdentifier() or app.processIdentifier() == os.getpid():
        raise ActivationError("launch_failed")
    deadline = loop.time() + 3
    while True:
        active = workspace.frontmostApplication()
        if active and active.processIdentifier() == app.processIdentifier():
            break
        if loop.time() >= deadline:
            raise ActivationError("foreground_timeout")
        await asyncio.sleep(0.03)
    return "app_frontmost"


async def execute(action, target, gateway, valid):
    pid, box, _, width, height, _ = target[:6]
    name, v = action.name, action.value

    window_bound = (
        gateway and name == "key" and window_shortcut(v) and box and getattr(target, "window_hash", None) is not None
    )

    def check(point=None):
        reason = None
        if not valid():
            reason = "revoked"
        elif _secure():
            reason = "secure_input"
        elif not authorized(True):
            reason = "permission_denied"
        elif not pid or focus() != target:
            reason = "focus_changed"
        elif pid == os.getpid() and name != "open_app":
            reason = "self_target"
        elif name in ("key", "type_text") and getattr(target, "focused", None) is None and not window_bound:
            reason = "unknown_focus"
        if reason:
            if initial:
                raise UnavailableError(reason, failure="blocked")
            raise RuntimeError(reason)
        if point is None:
            return
        x, y = point
        require(0 <= x < width and 0 <= y < height)
        if not gateway or name.endswith("click"):
            system = ApplicationServices.AXUIElementCreateSystemWide()
            ApplicationServices.AXUIElementSetMessagingTimeout(system, 0.05)
            err, node = ApplicationServices.AXUIElementCopyElementAtPosition(system, x, y, None)
            if name.endswith("click") and not err:
                check_control(node)
        if not gateway:
            require(box and box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[3])
            require(not err and node and ApplicationServices.AXUIElementGetPid(node, None) == (0, pid))
            window = attr(node, "Window")
            require(window and window == attr(ApplicationServices.AXUIElementCreateApplication(pid), "FocusedWindow"))

    def point(xy):
        return min(width - 1, width * xy[0] / 1000), min(height - 1, height * xy[1] / 1000)

    def post(event, flags=0, local=False):
        require(event)
        Quartz.CGEventSetFlags(event, flags)
        Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, MARKER)
        if local:
            Quartz.CGEventPostToPid(pid, event)
        else:
            Quartz.CGEventPost(Quartz.kCGSessionEventTap, event)

    def key(code, flags=0, text=""):
        check()
        require(box or name in ("switch_desktop", "show_desktop"))
        down, up = [Quartz.CGEventCreateKeyboardEvent(None, code, b) for b in (True, False)]
        if text:
            for event in (down, up):
                Quartz.CGEventKeyboardSetUnicodeString(event, len(text.encode("utf-16-le")) // 2, text)
        local = name != "show_desktop" and not flags & (Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskCommand)
        try:
            post(down, flags, local)
        finally:
            post(up, flags, local)

    def mouse(kind, pos, button=0, count=1):
        e = Quartz.CGEventCreateMouseEvent(None, kind, pos, button)
        Quartz.CGEventSetIntegerValueField(e, Quartz.kCGMouseEventClickState, count)
        return e

    initial = True
    check()
    if name in OPERATIONS:
        node = await asyncio.to_thread(resolve_element, target, v, name)
        check(point((v.control["x"], v.control["y"])))
        check()
        if name == "activate_element":
            check_control(node)
        if name in ACTIONS:
            err = ApplicationServices.AXUIElementPerformAction(node, ACTIONS[name])
        else:
            err = ApplicationServices.AXUIElementSetAttributeValue(node, ATTRIBUTES[name], True)
        require(not err)
        return "posted"
    initial = False
    if name == "open_app":
        return await activate(v, check)
    if name == "show_desktop":
        key(KEYS["F11"], Quartz.kCGEventFlagMaskSecondaryFn)
        return "posted"
    if name == "switch_desktop":
        changed = asyncio.Event()
        center = AppKit.NSWorkspace.sharedWorkspace().notificationCenter()
        token = center.addObserverForName_object_queue_usingBlock_(
            AppKit.NSWorkspaceActiveSpaceDidChangeNotification,
            None,
            AppKit.NSOperationQueue.mainQueue(),
            lambda _: changed.set(),
        )
        try:
            key(
                123 if v == "left" else 124,
                Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskNumericPad | Quartz.kCGEventFlagMaskSecondaryFn,
            )
            await asyncio.wait_for(changed.wait(), 1.5)
            return "space_changed"
        finally:
            center.removeObserver_(token)
    if name == "key":
        *mods, base = [p.strip().upper() for p in v.split("+")]
        flags = 0
        for mod in mods:
            flags |= MODS[mod]
        if flags & Quartz.kCGEventFlagMaskCommand and base in ("DELETE", "BACKSPACE", "RETURN", "ENTER"):
            raise ManualActionError
        if base in ("RETURN", "ENTER", "SPACE"):
            check_control(target.focused)
        key(KEYS[base], flags)
    elif name == "type_text":
        posted = 0
        try:
            for char in v:
                key(0, text=char)
                posted += 1
                await asyncio.sleep(0.001)
        except Exception as exc:
            if posted:
                raise PartialInputError(str(exc)) from exc
            raise
    elif name in ("scroll", "scroll_pixels", "hscroll_pixels", "swipe"):
        center = (box[0] + box[2] / 2, box[1] + box[3] / 2) if box else (width / 2, height / 2)
        check(center)
        if name == "swipe":
            dx, dy = {"left": (-240, 0), "right": (240, 0), "up": (0, -240), "down": (0, 240)}[v]
        else:
            dx, dy = (v, 0) if name == "hscroll_pixels" else (0, -v if name == "scroll" else v)
        event = Quartz.CGEventCreateScrollWheelEvent2(
            None, Quartz.kCGScrollEventUnitLine if name == "scroll" else Quartz.kCGScrollEventUnitPixel, 2, dy, dx, 0
        )
        Quartz.CGEventSetLocation(event, center)
        post(event)
    elif name in ("drag", "drag_to"):
        if name == "drag":
            start, end = point(v[:2]), point(v[2:])
        else:
            p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            start, end = (p.x, p.y), point(v)
        check(start)
        check(end)
        pos = start
        try:
            post(mouse(1, pos))
            for i in range(1, 9):
                await asyncio.sleep(0.012)
                nxt = tuple(a + (b - a) * i / 8 for a, b in zip(start, end, strict=True))
                check(nxt)
                pos = nxt
                post(mouse(6, pos))
        finally:
            post(mouse(2, pos))
    elif name == "move":
        check(point(v))
        post(mouse(5, point(v), count=0))
    else:
        down, up, b, n = {
            "click": (1, 2, 0, 1),
            "double_click": (1, 2, 0, 2),
            "triple_click": (1, 2, 0, 3),
            "right_click": (3, 4, 1, 1),
            "middle_click": (25, 26, 2, 1),
        }[name]
        for count in range(1, n + 1):
            pos = point(v)
            check(pos)
            try:
                post(mouse(down, pos, b, count))
            finally:
                post(mouse(up, pos, b, count))
            if count < n:
                await asyncio.sleep(0.045)
    return "posted"
