# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass
from secrets import token_urlsafe
from time import monotonic
from typing import Protocol


@dataclass(frozen=True)
class Field:
    name: str
    value: str
    focused: bool
    x: float
    y: float
    w: float
    h: float


class Window(Protocol):
    def poll_control(self) -> bool: ...
    def fields(self) -> tuple[Field, ...]: ...
    def capture(self) -> tuple[str, int, int, float]: ...
    def apply(self, index: int, text: str | None) -> None: ...


def refused(reason: str) -> dict:
    return {"result": f"nothing was done: {reason}", "over": False}


class Executor:
    def __init__(self, window: Window):
        self.window = window
        self.opened = False
        self.revoked = False
        self.sources: dict[str, tuple[float, tuple[Field, ...]]] = {}
        self.revision = 0
        self.window_id = token_urlsafe(16)

    def advance_turn(self) -> int:
        self.revision += 1
        self.sources.clear()
        return self.revision

    def stop(self) -> None:
        self.revoke()

    def revoke(self) -> None:
        self.revoked = True
        self.sources.clear()

    def poll(self) -> None:
        if not self.window.poll_control():
            self.revoke()

    def call(self, method: str, arg: object = None) -> dict:
        if method == "close":
            self.revoke()
            return {}
        self.poll()
        if self.revoked:
            if method == "act":
                return {"result": "nothing was done: control revoked", "over": True}
            raise ValueError("control revoked")
        if method == "open" and not self.opened:
            self.opened = True
            return {}
        if self.opened and method == "look":
            return self.look()
        if self.opened and method == "act":
            return self.act(arg)
        raise ValueError("invalid tabCall or session state")

    def look(self) -> dict:
        captured = monotonic()
        picture, width, height, scale = self.window.capture()
        source = self.window.fields()
        controls = [
            dict(
                n=i,
                tag=chr(64 + i),
                kind="text field",
                name=f.name,
                value=f.value,
                now=f.value,
                isFocused=f.focused,
                x=f.x,
                y=f.y,
                w=f.w,
                h=f.h,
                of="",
                place="",
                out="",
            )
            for i, f in enumerate(source, 1)
        ]
        token = token_urlsafe(20)
        if self.sources and next(reversed(self.sources.values()))[1] != source:
            self.sources.clear()
        self.sources[token] = (captured, source)
        if len(self.sources) > 48:
            del self.sources[next(iter(self.sources))]
        return dict(
            picture=picture,
            scale=scale,
            part=dict(x=0, y=0, width=width, height=height),
            controls=controls,
            observation_id=token,
            task_revision=self.revision,
            window_id=self.window_id,
            window_generation=1,
            captured_at_ns=str(int(captured * 1_000_000_000)),
        )

    def act(self, step: object) -> dict:
        if not isinstance(step, dict):
            self.sources.clear()
            return refused("expected an action")
        token = step.get("observation_id")
        if (
            not isinstance(token, str)
            or token not in self.sources
            or type(step.get("task_revision")) is not int
            or step["task_revision"] != self.revision
            or step.get("window_id") != self.window_id
            or type(step.get("window_generation")) is not int
            or step["window_generation"] != 1
        ):
            return refused("look again before acting")
        captured, source = self.sources[token]
        self.sources.clear()
        if not source or monotonic() - captured > 15 or source != self.window.fields():
            return refused("look again before acting")
        op, number = step.get("do"), step.get("on")
        if op not in ("click", "type"):
            return refused("only click and type are supported")
        if op == "click" and number is None:
            x, y = step.get("x"), step.get("y")
            if type(x) in (int, float) and type(y) in (int, float):
                number = next(
                    (
                        i
                        for i, f in enumerate(source, 1)
                        if f.x - f.w / 2 < x < f.x + f.w / 2 and f.y - f.h / 2 < y < f.y + f.h / 2
                    ),
                    None,
                )
        if type(number) is not int or not 1 <= number <= len(source):
            return refused("choose a visible form field")
        idx = number - 1
        text = step.get("text") if op == "type" else None
        if op == "type" and (not isinstance(text, str) or len(text) > 80 or not text.isprintable()):
            return refused("expected up to 80 printable characters")
        self.window.apply(idx, text)
        fields = self.window.fields()
        current = fields[idx] if len(fields) == len(source) else None
        if (
            current is None
            or current.name != source[idx].name
            or not current.focused
            or (text is not None and current.value != text)
        ):
            self.revoke()
            return {"result": "could not verify the edit", "over": True}
        return {"result": f"{'focused' if text is None else 'updated'} {current.name}", "over": False}
