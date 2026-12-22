# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Separate the life of an instruction from the authority of one attempt."""

import asyncio
from dataclasses import dataclass, field, replace

from apps.vlive.core.tool_protocol import AwaitFrame, AwaitReceipt, Dispatch, decode_receipt

from .task_context import Step, effect_key
from .task_state import Review, TaskState, task_for_turn
from .verification import Action, Effect


@dataclass
class Execution:
    """Revocable state of one attempt. No reference survives in task memory."""

    history: list[Step] = field(default_factory=list)
    action: Action | None = None
    effect: Effect | None = None
    exchange: AwaitFrame | AwaitReceipt | None = None
    call: dict = field(default_factory=dict)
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
class InterruptedEffects:
    """Keep only inert, task-scoped duplicate guards across attempts."""

    origin: int | None = None
    keys: set[bytes] = field(default_factory=set)
    pending: dict[str, tuple[AwaitReceipt, bytes]] = field(default_factory=dict)

    def remember(self, task: TaskState, attempt: Execution) -> None:
        if not attempt.call:
            return
        if self.origin != task.origin:
            self.origin = task.origin
            self.keys.clear()
            self.pending.clear()
        key = effect_key(attempt.call["function"])
        if isinstance(attempt.exchange, AwaitReceipt):
            pending = attempt.exchange
            self.pending[pending.call_id] = (replace(pending, point=None), key)
            self.keys.add(key)
        elif attempt.history and attempt.history[-1].receipt.phase in (Dispatch.UNKNOWN, Dispatch.POSTED):
            self.keys.add(key)

    def blocks(self, task: TaskState | None, fn: dict) -> bool:
        return bool(task and self.origin == task.origin and (len(self.keys) >= 32 or effect_key(fn) in self.keys))

    def settle(self, task: TaskState | None, item: dict) -> TaskState | None:
        cid = item.get("call_id")
        if not task or task.origin != self.origin or not isinstance(cid, str) or cid not in self.pending:
            return None
        pending, key = self.pending[cid]
        try:
            receipt = decode_receipt(item.get("output"), pending)
        except (ValueError, TypeError, RecursionError):
            return None
        del self.pending[cid]
        if receipt.phase is Dispatch.NOT_STARTED:
            self.keys.discard(key)
        fact = f"{pending.name}: {receipt.phase.value} {receipt.evidence or ''}"
        return replace(task, late_results=(*task.late_results[-7:], fact))


@dataclass
class TaskOwner:
    current: TaskState | None = None
    epoch: int = 0
    effects: InterruptedEffects = field(default_factory=InterruptedEffects)
    pending_words: tuple[asyncio.Task, ...] = ()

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
                base = task_for_turn(base, event["voice_packet"], event["transcript"], event["intent"])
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

    def commit(self, epoch: int, packet: int, text: str, intent: str) -> None:
        if epoch != self.epoch:
            return
        if intent in ("action", "revise", "resume", "stop"):
            self.pending_words = ()
            self.current = task_for_turn(self.current, packet, text, intent)

    def active(self, packet: int) -> TaskState | None:
        task = self.current
        return task if task and not task.paused and task.packet == packet else None
