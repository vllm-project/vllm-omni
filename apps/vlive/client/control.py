# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ephemeral authority. A reconnect creates a new Gate, never a restored grant."""

from dataclasses import dataclass
from time import monotonic_ns

from apps.vlive.core.desktop.accessibility import Element, Snapshot
from apps.vlive.core.desktop.actions import Action, require
from apps.vlive.core.desktop.evidence import stable
from apps.vlive.core.desktop.state import DesktopState


@dataclass(frozen=True)
class Frame:
    id: str
    captured: int
    jpeg: bytes
    target: tuple
    ui: dict | None = None
    after_action: str | None = None


class Gate:
    def __init__(self, control):
        self.enabled = control
        self.active = True
        self.epoch = 0
        self.barrier = 0
        self.latest = None
        self.sent = {}
        self.issued = set()
        self.post_count = 0
        self.anchor = None
        self.voice = 0
        self.ready = False

    def interrupt(self, stop=False):
        self.epoch += 1
        self.barrier = monotonic_ns()
        self.sent.clear()
        self.latest = self.anchor = None
        self.voice = 0
        self.ready = False
        if stop:
            self.active = False

    def submitted(self, frame):
        if frame.captured <= self.barrier:
            return
        self.sent[frame.id] = frame
        if len(self.sent) > 48:
            del self.sent[next(iter(self.sent))]

    def require_source(self, epoch: int, frame: Frame) -> None:
        require(self.active and self.enabled and self.ready and epoch == self.epoch)
        require(frame and self.sent.get(frame.id) is frame and self.latest and self.latest.target == frame.target)
        require(
            self.barrier < frame.captured <= self.latest.captured
            and 0 <= monotonic_ns() - frame.captured <= 15_000_000_000
        )

    def element_action(self, action, frame):
        source = self.sent.get(action.value.partition(":")[0])
        self.require_source(self.epoch, source)
        require(source.target == frame.target and source.captured <= frame.captured)
        state = DesktopState.read(source.ui, frame=source.id)
        require(state)
        control = state.target({"control_id": action.value})
        require(action.name in control.get("operations", ()))
        require(isinstance(source.ui, Snapshot) and "path" in control)
        handle = source.ui.handles[control["path"]]
        for current in (frame, self.latest):
            fresh = DesktopState.read(current.ui, frame=current.id)
            require(fresh and fresh.controls.count(control) == 1)
            require(isinstance(current.ui, Snapshot))
            require(current.ui.handles.get(control["path"]) == handle)
        bound = Action(action.name, Element(control, handle))
        require(stable(source.jpeg, frame.jpeg, bound.points))
        return bound

    def reserve(self, key: str, epoch: int, frame: Frame, action: Action) -> None:
        self.require_source(epoch, frame)
        require(key not in self.issued)
        require(stable(frame.jpeg, self.latest.jpeg, action.points))
        self.issued.add(key)
        self.anchor = None
        self.barrier = monotonic_ns()

    def posted(self, key, frame, evidence):
        self.barrier = monotonic_ns()
        self.post_count += 1
        self.anchor = (key, frame.id, self.barrier, evidence)

    def review(self, meta, frame):
        state = meta.get("task_state")
        if state != "matched":
            return (
                state
                if state
                in ("blocked", "unconfirmed", "repeated", "rejected", "step_limit", "missing_frame", "no_change")
                else "unconfirmed"
            )
        if not self.anchor or not frame:
            return "unconfirmed"
        action, before, posted, evidence = self.anchor
        expected = "changed" if evidence == "posted" else evidence
        valid = (
            frame.captured > posted
            and frame.id != before
            and meta.get("action_response") == action
            and meta.get("before_frame") == before
            and meta.get("review_frame") == frame.id
            and meta.get("effect") == expected
        )
        return "matched" if valid else "unconfirmed"


class Pacer:
    def __init__(self):
        self.submitted = self.progress = self.last = 0

    def allow(self, now):
        pending = self.submitted - self.progress
        gap = 150 if pending <= 2 else 300 if pending <= 4 else 600 if pending <= 8 else 1200
        return not self.last or now - self.last >= gap * 1_000_000

    def advance(self, through=None):
        n = self.progress + 1 if through is None else through
        if self.progress < n <= self.submitted:
            self.progress = n
