# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read bounded, non-editable Accessibility metadata for one display observation."""

import math
import os
import re
import time
from typing import NamedTuple

import AppKit
import ApplicationServices
import objc
import Quartz
from CoreFoundation import CFGetTypeID, CFHash


class Target(NamedTuple):
    pid: int
    bounds: tuple[float, float, float, float] | None
    display: int
    width: float
    height: float
    window_hash: int | None


def attr(node, key):
    if node is not None:
        err, value = ApplicationServices.AXUIElementCopyAttributeValue(node, "AX" + key, None)
        if not err:
            return value
    return None


def ax_pair(value, kind):
    """Normalize PyObjC CFRange tuples and CGPoint/CGSize structs at the AX boundary."""
    if value is None or CFGetTypeID(value) != ApplicationServices.AXValueGetTypeID():
        return None
    if ApplicationServices.AXValueGetType(value) != kind:
        return None
    ok, pair = ApplicationServices.AXValueGetValue(value, kind, None)
    if ok:
        first, second = pair
        return first, second
    return None


def geometry(node):
    position = ax_pair(attr(node, "Position"), ApplicationServices.kAXValueTypeCGPoint)
    size = ax_pair(attr(node, "Size"), ApplicationServices.kAXValueTypeCGSize)
    if position is None or size is None:
        return None
    rect = (*position, *size)
    if all(map(math.isfinite, rect)) and min(size) > 0:
        return rect
    return None


def editor_state(focused):
    """Only expose a consistent UTF-16 range. AX reads can race edits."""
    role = attr(focused, "Role")
    if role not in ("AXTextArea", "AXTextField") or attr(focused, "Subrole") == "AXSecureTextField":
        return {}
    length = attr(focused, "NumberOfCharacters")
    if not isinstance(length, int) or isinstance(length, bool) or not 0 <= length <= 10**8:
        return {}
    span = ax_pair(attr(focused, "SelectedTextRange"), ApplicationServices.kAXValueTypeCFRange)
    if span is None:
        return {}
    start, count = span
    if not 0 <= start <= start + count <= length:
        return {}
    return dict(role="field" if role == "AXTextField" else "editor", length=int(length), selection=count)


def focus() -> Target:
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    pid = app.processIdentifier() if app else 0
    display = Quartz.CGMainDisplayID()
    bounds = Quartz.CGDisplayBounds(display)
    window = None
    if pid and ApplicationServices.AXIsProcessTrusted():
        root = ApplicationServices.AXUIElementCreateApplication(pid)
        ApplicationServices.AXUIElementSetMessagingTimeout(root, 0.025)
        window = attr(root, "FocusedWindow")
    box = geometry(window) if window else None
    return Target(pid, box, display, bounds.size.width, bounds.size.height, CFHash(window) if window else None)


def snapshot(target: Target) -> dict | None:
    with objc.autorelease_pool():
        pid, box, _, w, h, _ = target
        if not box or pid == os.getpid():
            return None
        root = ApplicationServices.AXUIElementCreateApplication(pid)
        ApplicationServices.AXUIElementSetMessagingTimeout(root, 0.025)
        win = attr(root, "FocusedWindow")
        if not win or geometry(win) != box or CFHash(win) != target.window_hash:
            return None
        app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if not app:
            return None
        controls = []
        state = dict(app=str(app.localizedName()), controls=controls)
        state.update(editor_state(attr(root, "FocusedUIElement")))
        deadline = time.monotonic() + 0.08
        nodes = [(win, ())]
        roles = {"AXButton": "button", "AXRadioButton": "radio", "AXCheckBox": "checkbox", "AXSlider": "slider"}
        for node, path in nodes:
            if len(controls) >= 32 or time.monotonic() > deadline:
                break
            ApplicationServices.AXUIElementSetMessagingTimeout(node, 0.025)
            role = attr(node, "Role")
            if role in roles:
                label = attr(node, "Title") or attr(node, "Description") or attr(node, "Help")
                rect = geometry(node)
                if not rect or not isinstance(label, str) or not 0 < len(label) <= 48 or attr(node, "Enabled") is False:
                    continue
                x, y, width, height = rect
                if not (0 <= x < x + width <= w and 0 <= y < y + height <= h):
                    continue
                item = dict(
                    role=roles[role],
                    label=str(label),
                    path=list(path),
                    x=round((x + width / 2) * 1000 / w),
                    y=round((y + height / 2) * 1000 / h),
                )
                if role == "AXSlider":
                    times = re.findall(r"(?:\d+:)?\d+:\d\d", str(attr(node, "ValueDescription")))
                    if len(times) < 2 or width <= 3 * height:
                        continue
                    total = sum(int(n) * 60**i for i, n in enumerate(reversed(times[-1].split(":"))))
                    item.update(
                        left=round(x * 1000 / w), right=round((x + width) * 1000 / w), maximum=total, unit="seconds"
                    )
                controls.append(item)
            elif len(nodes) < 160 and role not in ("AXTextField", "AXStaticText", "AXTextArea"):
                err, children = ApplicationServices.AXUIElementCopyAttributeValues(
                    node, "AXChildren", 0, min(32, 160 - len(nodes)), None
                )
                if not err and children:
                    nodes.extend((child, (*path, i)) for i, child in enumerate(children))
        return state
