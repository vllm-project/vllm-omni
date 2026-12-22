# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Derive edit preconditions and expected UTF-16 ranges from a single AX observation."""

import json
from dataclasses import dataclass

from apps.vlive.core.desktop.state import DesktopState
from apps.vlive.core.tool_protocol import parse_object


def edit_mode(ui: DesktopState | None) -> str | None:
    if not ui or not ui.focus_token or not ui.window_token or ui.selection_start is None:
        return None
    if not ui.selection:
        return "insert"
    return "replace_field" if ui.selection == ui.length else "replace_selection"


@dataclass(frozen=True)
class ActionContract:
    window: str
    focus: str
    mode: str
    length: int
    start: int
    selection: int

    @classmethod
    def bind(cls, call: dict, ui: DesktopState | None):
        fn = call["function"]
        mode = edit_mode(ui)
        if not mode or fn["name"] not in ("key", "type_text"):
            return call, None
        args = parse_object(fn["arguments"])
        if fn["name"] == "key":
            if str(args.get("key")).upper().replace(" ", "") not in ("CMD+A", "COMMAND+A", "⌘+A"):
                return call, None
            if not ui.length or ui.length == ui.selection:
                raise ValueError("redundant selection")
            return call, cls(ui.window_token, ui.focus_token, "select_all", ui.length, 0, ui.length)
        if args.pop("mode", None) != mode or not isinstance(args.get("text"), str) or not args["text"]:
            raise ValueError("edit mode mismatch")
        size = len(args["text"].encode("utf-16-le")) // 2
        # The device only accepts its original, strictly declared wire arguments.
        bound = dict(call, function=dict(fn, arguments=json.dumps(args)))
        return bound, cls(
            ui.window_token, ui.focus_token, mode, ui.length - ui.selection + size, ui.selection_start + size, 0
        )

    def satisfied(self, ui: DesktopState | None) -> bool:
        return bool(
            ui
            and ui.window_token == self.window
            and ui.focus_token == self.focus
            and ui.length == self.length
            and ui.selection_start == self.start
            and ui.selection == self.selection
        )
