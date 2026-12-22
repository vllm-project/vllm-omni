# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Separate the life of an instruction from the authority of one attempt."""

import asyncio
from dataclasses import dataclass, field, replace

from apps.vlive.core.desktop.contract import ActionContract
from apps.vlive.core.desktop.effects import InterruptedEffects, Step, effect_key
from apps.vlive.core.desktop.evidence import ActionEvidence, Effect
from apps.vlive.core.tool_protocol import AwaitFrame, AwaitReceipt

from ..tasks.state import Review, TaskState, task_for_turn


@dataclass
class Execution:
    """Revocable state of one attempt. No reference survives in task memory."""

    history: list[Step] = field(default_factory=list)
    action: ActionEvidence | None = None
    contract: ActionContract | None = None
    focus_waited: bool = False
    effect: Effect | None = None
    exchange: AwaitFrame | AwaitReceipt | None = None
    call: dict = field(default_factory=dict)
    identity: bytes | None = None
    steps: int = 0
    consumed: int = 0
    replan_after: str | None = None
    correction_used: bool = False
    validation_error: str = ""
    intent: str = ""
    waits: int = 0
    progress: Review | None = None
    reclassified: bool = False
    interrupted_before_action: bool = False
    refreshes: int = 0
    decisions: int = 0
    deadline: float | None = None


@dataclass
class TaskOwner:
    current: TaskState | None = None
    epoch: int = 0
    effects: InterruptedEffects = field(default_factory=InterruptedEffects)
    pending_words: tuple[asyncio.Task, ...] = ()

    def remember_effects(self, attempt: Execution) -> None:
        if self.current is None:
            return
        pending = attempt.exchange if isinstance(attempt.exchange, AwaitReceipt) else None
        identity = attempt.identity
        if pending and not identity:
            identity = effect_key(attempt.call["function"])
        self.effects.remember(self.current.origin, attempt.history, pending, identity)

    def settle_late(self, item: dict) -> str | None:
        task = self.current
        if not task or not (late := self.effects.settle(task.origin, item)):
            return None
        name, receipt = late
        fact = f"{name}: {receipt.phase.value} {receipt.evidence or ''}"
        self.current = replace(task, late_results=(*task.late_results[-7:], fact))
        return fact

    async def recover_words(self, intent: str) -> None:
        """Only explicit revisions wait for an interrupted, already committed utterance."""
        if intent not in ("revise", "resume") or not self.pending_words:
            return
        epoch, pending = self.epoch, self.pending_words
        base = self.current
        for request in pending:
            event = await asyncio.shield(request)
            if self.epoch != epoch or self.pending_words is not pending:
                return
            if event.get("input_kind") == "request" and event["intent"] in ("action", "revise", "resume", "stop"):
                base = task_for_turn(
                    base, event["voice_packet"], event["transcript"], event["intent"], event.get("needs_plan", False)
                )
        self.current = replace(base, paused=True, next_action_plan="") if base else None
        self.pending_words = ()

    def interrupt(self, *, discard: bool = False, pending: bool = False) -> None:
        self.epoch += 1
        if discard:
            self.effects = InterruptedEffects()
            self.pending_words = ()
            self.current = None
        elif self.current:
            result = "interrupted: outcome unknown" if pending else self.current.last_device_result
            self.current = replace(self.current, paused=True, next_action_plan="", last_device_result=result)

    def commit(self, epoch: int, packet: int, text: str, intent: str, needs_plan: bool = False) -> None:
        if epoch != self.epoch:
            return
        if intent in ("action", "revise", "resume", "stop"):
            self.pending_words = ()
            self.current = task_for_turn(self.current, packet, text, intent, needs_plan)

    def active(self, packet: int) -> TaskState | None:
        task = self.current
        return task if task and not task.paused and task.packet == packet else None
