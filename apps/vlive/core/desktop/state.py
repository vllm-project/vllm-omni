# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind named controls to an unchanged, unambiguous source observation."""

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from apps.vlive.core.desktop.accessibility import MAX_PAGES, OPERATIONS, PAGE_SIZE, ROLES
from apps.vlive.core.tool_protocol import check_call, parse_object


@dataclass(frozen=True)
class DesktopState:
    app: str
    role: str
    controls: tuple[dict, ...]
    length: int | None = None
    selection: int | None = None

    frame: str = field(default="", compare=False)

    page: int = 0
    truncated: bool = False
    window_token: str = ""
    focus_token: str = ""
    focus_known: bool | None = None
    selection_start: int | None = None

    @classmethod
    def read(cls, raw: Any, *, frame: str = "") -> "DesktopState | None":
        if not isinstance(raw, dict) or not isinstance(raw.get("app"), str) or not raw["app"]:
            return None
        items = raw.get("controls", [])
        if not isinstance(items, list) or len(items) > PAGE_SIZE:
            return None
        extra = raw.get("additional_controls", [])
        if not isinstance(extra, list) or len(extra) > (MAX_PAGES - 1) * PAGE_SIZE:
            return None
        controls = []
        targets = set()
        for item in items + extra:
            if not isinstance(item, dict) or not isinstance(item.get("role"), str) or item["role"] not in ROLES:
                continue
            if not isinstance(item.get("label"), str) or not item["label"].strip() or len(item["label"]) > 48:
                continue
            if not all(type(item.get(k)) is int and 0 <= item[k] <= 1000 for k in ("x", "y")):
                continue
            control = {k: item[k] for k in ("role", "label", "x", "y")}
            if item["role"] == "slider":
                if not all(type(item.get(k)) is int for k in ("left", "right", "maximum")):
                    continue
                if not (0 <= item["left"] < item["right"] <= 1000 and 0 < item["maximum"] <= 86400):
                    continue
                if item.get("unit") not in ("seconds", "percent", "steps"):
                    continue
                control["unit"] = item["unit"]
                control.update({k: item[k] for k in ("left", "right", "maximum")})

            identity = tuple(control.items())
            if identity in targets:
                continue
            targets.add(identity)
            path = item.get("path")
            if isinstance(path, list) and 0 < len(path) <= 16 and all(type(i) is int and 0 <= i < 160 for i in path):
                control["path"] = tuple(path)
            for key in ("selected", "expanded", "focused"):
                if type(item.get(key)) is bool:
                    control[key] = item[key]
            if isinstance(item.get("group"), str):
                control["group"] = item["group"][:48]
            ops = item.get("operations")
            if isinstance(ops, list) and len(ops) <= len(OPERATIONS):
                control["operations"] = tuple(op for op in OPERATIONS if op in ops)
            controls.append(control)
        role = raw.get("role")
        if not isinstance(role, str):
            role = ""
        length, selected = raw.get("length"), raw.get("selection")
        if role not in ("editor", "field") or not (
            type(length) is int and type(selected) is int and 0 <= selected <= length <= 10**8
        ):
            length = selected = None
        token = raw.get("window_token")
        focus = raw.get("focus_token")
        known = raw.get("focus_known")
        start = raw.get("selection_start")
        if length is None or type(start) is not int or not 0 <= start <= length - selected:
            start = None
        return cls(
            raw["app"][:48],
            role[:32],
            tuple(controls),
            length,
            selected,
            frame,
            truncated=raw.get("truncated") is True,
            window_token=token if isinstance(token, str) and len(token) == 24 else "",
            focus_token=focus if isinstance(focus, str) and len(focus) == 24 and known is True else "",
            focus_known=known if type(known) is bool else None,
            selection_start=start,
        )

    def page_items(self):
        start = self.page * PAGE_SIZE
        return enumerate(self.controls[start : start + PAGE_SIZE], start)

    def describe(self) -> dict:
        return dict(
            app=self.app,
            **({"truncated": True} if self.truncated else {}),
            focus=self.role,
            length=self.length,
            selection=self.selection,
            **({"focus_known": self.focus_known} if self.focus_known is not None else {}),
            **({"selection_start": self.selection_start} if self.selection_start is not None else {}),
            controls=[dict(c, control_id=self.identifier(i)) if self.frame else dict(c) for i, c in self.page_items()],
            **(
                {"page": self.page, "pages": (len(self.controls) + PAGE_SIZE - 1) // PAGE_SIZE}
                if len(self.controls) > PAGE_SIZE
                else {}
            ),
            **({"frame": self.frame} if self.frame else {}),
        )

    def identifier(self, index: int) -> str:
        return f"{self.frame}:{index}"

    def target(self, args: dict) -> dict:
        if "control_id" in args:
            if self.frame:
                for i, control in enumerate(self.controls):
                    if self.identifier(i) == args["control_id"]:
                        return control
            raise ValueError("stale control")
        return self.unique_control(args.get("label", ""))

    def unique_control(self, label: str) -> dict:
        matches = [c for c in self.controls if c["label"] == label]
        if len(matches) != 1:
            raise ValueError("unknown or ambiguous control")
        return matches[0]

    def resolve(self, name: str, args: dict) -> dict:
        """Compile a model-selected control on the source frame to a declared click."""
        key = "control_id" if "control_id" in args else "label"
        c = self.target(args)
        if name == "set_position" and c["role"] == "slider" and args.keys() == {key, "value"}:
            value = args["value"]
            if type(value) is int and 0 <= value <= c["maximum"]:
                x = c["left"] + round((c["right"] - c["left"]) * value / c["maximum"])
                return dict(x=x, y=c["y"])
        if name == "click_control" and c["role"] != "slider" and args.keys() == {key}:
            return dict(x=c["x"], y=c["y"])
        raise ValueError("invalid control operation")

    def bind(self, call: dict, declarations: dict, latest: "DesktopState | None") -> dict:
        fn = call["function"]
        name = fn["name"]
        if name in OPERATIONS and name in declarations:
            target = self.target(parse_object(fn["arguments"]))
            if (
                not latest
                or latest.app != self.app
                or latest.controls.count(target) != 1
                or name not in target.get("operations", ())
            ):
                raise ValueError("stale control")
            return call
        if "click" not in declarations or name not in ("click", "click_control", "set_position"):
            return call
        params = parse_object(fn["arguments"])
        if name == "click" and not ({"label", "control_id"} & params.keys()):
            return call
        if name != "click" and name in declarations:
            return call
        operation = "click_control" if name == "click" else name
        target = self.target(params)
        if latest is None or latest.app != self.app:
            raise ValueError("stale control")
        if "control_id" in params:
            if latest.controls.count(target) != 1:
                raise ValueError("stale control")
        elif latest.target(params) != target:
            raise ValueError("stale control")
        args = self.resolve(operation, params)
        bound = dict(call, function=dict(name="click", arguments=json.dumps(args)))
        check_call(bound, declarations)
        return bound

    def tools(self) -> list:
        counts = Counter(c["label"] for c in self.controls)
        tools = []
        for name, scale in (("click_control", False), ("set_position", True)):
            targets = [
                self.identifier(i) if self.frame else c["label"]
                for i, c in self.page_items()
                if (c["role"] == "slider") == scale and (self.frame or counts[c["label"]] == 1)
            ]
            if not targets:
                continue
            key = "control_id" if self.frame else "label"
            description = f"Use {key}. Resolve duplicates by position and hierarchy. Ask if unsure. "
            properties = {key: dict(type="string", enum=targets)}
            if scale:
                properties["value"] = dict(type="integer")
                description += "Set the horizontal slider using an integer value in the displayed units."
            schema = dict(type="object", properties=properties, required=list(properties), additionalProperties=False)
            tools.append(dict(type="function", function=dict(name=name, description=description, parameters=schema)))
        return tools
