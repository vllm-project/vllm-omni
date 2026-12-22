# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-local task facts. No pixels, callable arguments or grants survive a turn."""

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Review:
    state: str
    text: str
    completed: tuple[str, ...] = ()
    remaining: tuple[str, ...] = ()
    next_action_plan: str = ""


@dataclass(frozen=True)
class TaskState:
    """The original words and ordered amendments are authoritative over model notes."""

    origin: int
    packet: int
    goal: str
    revision: int = 1
    amendments: tuple[str, ...] = ()
    completed: tuple[str, ...] = ()
    remaining: tuple[str, ...] = ()
    evidence: str = ""
    next_action_plan: str = ""
    last_device_result: str = ""
    paused: bool = False
    late_results: tuple[str, ...] = ()

    def updated(self, packet: int, text: str, intent: str) -> "TaskState":
        if packet == self.packet:
            return self
        if intent == "revise":
            return replace(
                self,
                packet=packet,
                revision=self.revision + 1,
                amendments=(*self.amendments, text),
                next_action_plan="",
                remaining=(),
                paused=False,
            )
        return replace(self, packet=packet, revision=self.revision + 1, paused=False)

    def reviewed(self, result: Review) -> "TaskState":
        return replace(
            self,
            evidence=result.text,
            completed=result.completed or self.completed,
            remaining=result.remaining,
            next_action_plan=result.next_action_plan or result.text,
        )

    def describe(self) -> dict:
        return asdict(self)


def task_for_turn(previous: TaskState | None, packet: int, text: str, intent: str) -> TaskState | None:
    """Pure projection for speculative inference. Commit only final, live ASR."""
    if intent == "stop":
        return None
    if previous and previous.packet == packet:
        return previous
    if intent in ("revise", "resume"):
        return previous.updated(packet, text, intent) if previous else None
    if intent == "action" and text.strip():
        return TaskState(packet, packet, text)
    return None
