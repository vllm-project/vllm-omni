# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ephemeral authority. A reconnect creates a new Gate, never a restored grant."""

from dataclasses import dataclass
from io import BytesIO
from time import monotonic_ns

from PIL import Image, ImageChops, ImageStat

from .actions import Action, require


@dataclass(frozen=True)
class Frame:
    id: str
    captured: int
    jpeg: bytes
    target: tuple
    ui: dict | None = None


def stable(before, after, points):
    if not points or before == after:
        return True
    with Image.open(BytesIO(before)) as a, Image.open(BytesIO(after)) as b:
        if a.size != b.size:
            return False
        for x, y in points:
            u, v = int(a.width * x / 1000), int(a.height * y / 1000)
            box = (max(0, u - 22), max(0, v - 22), min(a.width, u + 22), min(a.height, v + 22))
            diff = ImageChops.difference(a.crop(box).convert("L"), b.crop(box).convert("L"))
            if ImageStat.Stat(diff).mean[0] > 8:
                return False
    return True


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
        self.voiced = 0
        self.quiet = 100
        self.voice = 0
        self.ready = False

    def interrupt(self, stop=False):
        self.epoch += 1
        self.barrier = monotonic_ns()
        self.sent.clear()
        self.latest = self.anchor = None
        self.voiced = self.voice = 0
        self.ready = False
        self.quiet = 100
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
