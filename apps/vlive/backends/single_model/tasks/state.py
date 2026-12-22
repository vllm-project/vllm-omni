# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session-local task facts. No pixels, callable arguments or grants survive a turn."""

from dataclasses import asdict, dataclass, replace

from .plan import Plan


@dataclass(frozen=True)
class Review:
    state: str
    text: str
    completed: tuple[str, ...] = ()
    remaining: tuple[str, ...] = ()
    next_action_plan: str = ""


@dataclass(frozen=True)
class Observation:
    """Historical observation, never a tool grant or proof for a later revision."""

    revision: int
    frame: str
    device_result: str
    evidence: str
    completed: tuple[str, ...]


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
    observations: tuple[Observation, ...] = ()
    plan: Plan | None = None
    plan_required: bool = False

    @property
    def needs_revision(self) -> bool:
        return self.plan_required if not self.plan else self.plan.amendment_count != len(self.amendments)

    def updated(self, packet: int, text: str, intent: str) -> "TaskState":
        if packet == self.packet:
            return self
        if intent in ("revise", "resume"):
            return replace(
                self,
                packet=packet,
                revision=self.revision + 1,
                amendments=(*self.amendments, text) if intent == "revise" else self.amendments,
                completed=(),
                evidence="",
                next_action_plan="",
                remaining=(),
                paused=False,
            )
        raise ValueError("unexpected task update")

    def reviewed(self, result: Review, frame: str) -> "TaskState":
        fact = Observation(self.revision, frame, self.last_device_result, result.text, result.completed)
        # A review is a fresh snapshot. An empty list explicitly withdraws old claims.
        return replace(
            self,
            evidence=result.text,
            completed=result.completed,
            observations=(*self.observations[-7:], fact),
            remaining=result.remaining,
            next_action_plan=result.next_action_plan or result.text,
        )

    def describe(self) -> dict:
        return asdict(self)


def task_for_turn(
    previous: TaskState | None, packet: int, text: str, intent: str, needs_plan: bool = False
) -> TaskState | None:
    """Pure projection for speculative inference. Commit only final, live ASR."""
    if intent == "stop":
        return None
    if previous and previous.packet == packet:
        return previous
    if intent in ("revise", "resume"):
        return previous.updated(packet, text, intent) if previous else None
    if intent == "action" and text.strip():
        return TaskState(packet, packet, text, plan_required=needs_plan)
    return None
