# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read bounded, non-editable Accessibility metadata for one display observation."""

import hashlib
import math
import os
import re
import secrets
import time
from collections import deque
from threading import Lock
from typing import NamedTuple

import AppKit
import ApplicationServices
import objc
import Quartz
from CoreFoundation import CFGetTypeID, CFHash

from apps.vlive.core.desktop.accessibility import MAX_PAGES, PAGE_SIZE, Snapshot
from apps.vlive.core.desktop.actions import require
from apps.vlive.core.device import UnavailableError

_WINDOW_KEY = os.urandom(16)


# AX hashes alone need not distinguish two fields in the same process.
_recent_nodes = deque(maxlen=64)
_node_lock = Lock()


def node_token(node):
    with _node_lock:
        for handle, token in _recent_nodes:
            if handle == node:
                return token
        token = secrets.token_hex(12)
        _recent_nodes.append((node, token))
        return token


class Target(NamedTuple):
    pid: int
    bounds: tuple[float, float, float, float] | None
    display: int
    width: float
    height: float
    window_hash: int | None
    focused: object | None = None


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
    return dict(
        role="field" if role == "AXTextField" else "editor", length=int(length), selection=count, selection_start=start
    )


def validate_edit(frame):
    """Fail before the first character if the source selection has gone stale."""
    node = frame.target.focused
    if node is None:
        raise UnavailableError("unknown_focus", failure="blocked")
    if attr(node, "Subrole") == "AXSecureTextField" or attr(node, "Role") == "AXSecureTextField":
        raise UnavailableError("secure_input", failure="blocked")
    ui = frame.ui or {}
    if ui.get("focus_known") is False:
        raise UnavailableError("unknown_focus", failure="blocked")
    if "selection_start" in ui:
        current = editor_state(node)
        if any(current.get(k) != ui[k] for k in ("role", "length", "selection", "selection_start")):
            raise UnavailableError("selection_changed", failure="blocked")


def focus() -> Target:
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    pid = app.processIdentifier() if app else 0
    display = Quartz.CGMainDisplayID()
    bounds = Quartz.CGDisplayBounds(display)
    window = focused = None
    if pid and ApplicationServices.AXIsProcessTrusted():
        root = ApplicationServices.AXUIElementCreateApplication(pid)
        ApplicationServices.AXUIElementSetMessagingTimeout(root, 0.025)
        window = attr(root, "FocusedWindow")
        focused = attr(root, "FocusedUIElement")
    box = geometry(window) if window else None
    return Target(pid, box, display, bounds.size.width, bounds.size.height, CFHash(window) if window else None, focused)


def snapshot(target: Target) -> dict | None:
    with objc.autorelease_pool():
        pid, box, _, w, h, _ = target[:6]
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
        state = Snapshot(app=str(app.localizedName()), controls=[])
        # A window can be readable while the focused element is still transitioning.
        # Do not export native handles or reuse an identifier across app restarts.
        current = attr(root, "FocusedUIElement")
        identity = f"{pid}/{node_token(win)}".encode()
        state["window_token"] = hashlib.blake2s(identity, key=_WINDOW_KEY, digest_size=12).hexdigest()
        state["focus_known"] = target.focused is not None and target.focused == current
        if state["focus_known"]:
            state["focus_token"] = node_token(current)
        state.update(editor_state(current))
        collect(state, win, w, h)
        return state


ROLES = {
    "AXButton": "button",
    "AXRadioButton": "radio",
    "AXCheckBox": "checkbox",
    "AXSlider": "slider",
    "AXRow": "row",
    "AXCell": "cell",
    "AXLink": "link",
    "AXMenuItem": "menu_item",
    "AXMenuButton": "menu",
    "AXPopUpButton": "popup",
    "AXDisclosureTriangle": "disclosure",
    "AXTextField": "field",
    "AXTextArea": "editor",
    "AXTab": "tab",
}
GROUPS = {"AXList", "AXTable", "AXOutline", "AXTabGroup", "AXMenu", "AXToolbar", "AXGroup"}
ACTIONS = {"activate_element": "AXPress", "scroll_to_element": "AXScrollToVisible"}
ATTRIBUTES = {"select_element": "AXSelected", "expand_element": "AXExpanded", "focus_element": "AXFocused"}
MAX_NODES = 512


def operations(node, item):
    err, names = ApplicationServices.AXUIElementCopyActionNames(node, None)
    ops = [op for op, name in ACTIONS.items() if not err and name in (names or [])]
    for op, key in ATTRIBUTES.items():
        if item.get(key[2:].lower()) is False:
            err, writable = ApplicationServices.AXUIElementIsAttributeSettable(node, key, None)
            if not err and writable:
                ops.append(op)
    return ops


def describe(node, role, w, h):
    label = attr(node, "Title") or attr(node, "Description") or attr(node, "Help")
    rect = geometry(node)
    if (
        not rect
        or not isinstance(label, str)
        or not label.strip()
        or len(label) > 48
        or attr(node, "Enabled") in (False, 0)
    ):
        return None
    x, y, width, height = rect
    if not (0 <= x < x + width <= w and 0 <= y < y + height <= h):
        return None
    item = dict(role=role, label=str(label), x=round((x + width / 2) * 1000 / w), y=round((y + height / 2) * 1000 / h))
    if role == "slider":
        times = re.findall(r"(?:\d+:)?\d+:\d\d", str(attr(node, "ValueDescription")))
        if len(times) < 2 or width <= 3 * height:
            return None
        total = sum(int(n) * 60**i for i, n in enumerate(reversed(times[-1].split(":"))))
        item.update(left=round(x * 1000 / w), right=round((x + width) * 1000 / w), maximum=total, unit="seconds")
    for key, roles in (
        ("Selected", ("row", "cell", "tab", "radio")),
        ("Expanded", ("row", "disclosure")),
        ("Focused", ("field", "editor")),
    ):
        if role in roles:
            value = attr(node, key)
            if value is not None:
                item[key.lower()] = bool(value)
    item["operations"] = operations(node, item)
    return item


def collect(state, win, w, h):
    deadline = time.monotonic() + 0.08
    nodes = [(win, (), "")]
    for node, path, group in nodes:
        if len(state.handles) >= PAGE_SIZE * MAX_PAGES or time.monotonic() >= deadline:
            state["truncated"] = True
            break
        ApplicationServices.AXUIElementSetMessagingTimeout(node, 0.025)
        role = attr(node, "Role")
        if role in ("AXStaticText", "AXSecureTextField") or attr(node, "Subrole") == "AXSecureTextField":
            continue
        kind = ROLES.get(role)
        if role == "AXRadioButton" and group == "TabGroup":
            kind = "tab"
        if kind:
            item = describe(node, kind, w, h)
            if item:
                item.update(path=list(path), group=group)
                state.handles[path] = node
                key = "controls" if len(state["controls"]) < PAGE_SIZE else "additional_controls"
                state.setdefault(key, []).append(item)
            if kind not in ("row", "cell", "menu", "popup"):
                continue
        if len(nodes) >= MAX_NODES or len(path) >= 16:
            state["truncated"] = True
            continue
        if role in GROUPS:
            group = role[2:]
        limit = min(128, MAX_NODES - len(nodes))
        err, children = ApplicationServices.AXUIElementCopyAttributeValues(node, "AXChildren", 0, limit, None)
        if err or (children and len(children) == limit):
            state["truncated"] = True
        if not err and children:
            nodes.extend((child, (*path, i), group) for i, child in enumerate(children))


def resolve_element(target, element, operation):
    """Re-walk the same path. A replacement with the same title is not the source."""
    root = ApplicationServices.AXUIElementCreateApplication(target.pid)
    ApplicationServices.AXUIElementSetMessagingTimeout(root, 0.025)
    node = attr(root, "FocusedWindow")
    require(node and CFHash(node) == target.window_hash)
    control = element.control
    group = ""
    for i in control["path"]:
        role = attr(node, "Role")
        if role in GROUPS:
            group = role[2:]
        err, children = ApplicationServices.AXUIElementCopyAttributeValues(node, "AXChildren", i, 1, None)
        require(not err and children and len(children) == 1)
        node = children[0]
        ApplicationServices.AXUIElementSetMessagingTimeout(node, 0.025)
    require(node == element.handle and attr(node, "Subrole") != "AXSecureTextField")
    role = attr(node, "Role")
    kind = "tab" if role == "AXRadioButton" and group == "TabGroup" else ROLES.get(role)
    require(kind == control["role"] and group == control["group"])
    item = describe(node, kind, target.width, target.height)
    require(item and operation in item["operations"])
    item["operations"] = tuple(item["operations"])
    require(dict(item, path=control["path"], group=group) == control)
    return node
