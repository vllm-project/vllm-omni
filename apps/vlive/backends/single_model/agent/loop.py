# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model turn scheduling and bounded action, clarification, waiting and completion decisions."""

import asyncio
import json
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..adapters.base import ModelError
from ..adapters.protocol import Decision, ModelInput
from ..session.audio_input import PREFIX_QUIET
from ..session.journal import model_scope
from ..tasks.state import task_for_turn
from . import dispatch

if TYPE_CHECKING:
    from ..session.runtime import AgentSession


@dataclass(frozen=True)
class Snapshot:
    epoch: int
    packet: int
    task: tuple[int, int] | None
    frame: str
    tools: str
    late_results: tuple[str, ...]
    receipts: tuple[str, ...]
    speculative: bool

    @classmethod
    def capture(cls, s, request, frame):
        task = request.task
        return cls(
            s.tasks.epoch,
            s.last_voice,
            (task.origin, task.revision) if task else None,
            frame,
            json.dumps(s.tools, sort_keys=True),
            task.late_results if task else (),
            tuple(step.call["id"] for step in request.steps),
            not s.utterance.ended,
        )

    def invalidation(self, s, frame):
        if self.epoch != s.tasks.epoch or self.packet != s.last_voice:
            return "turn_changed"
        task = s.tasks.active(s.last_voice)
        if self.task != ((task.origin, task.revision) if task else None):
            return "task_changed"
        if task and self.late_results != task.late_results:
            return "feedback_changed"
        if self.receipts != tuple(step.call["id"] for step in s.execution.history):
            return "feedback_changed"
        if self.tools != json.dumps(s.tools, sort_keys=True):
            return "tools_changed"
        if not s.source or self.frame != frame or s.source[0] != frame:
            return "source_changed"

        if s.source_ui != s.ui:
            return "focus_changed"
        return None


async def generate(s: "AgentSession", request: ModelInput, frame: str, recognition: asyncio.Task | None) -> None:
    try:
        non_request = False
        recovering = s.execution.intent == "backchannel" and s.tasks.active(s.last_voice) is not None
        if recovering:
            request = replace(request, current_text="", intent="backchannel")
        elif recognition:
            event = await asyncio.shield(recognition)
            if s.job is not asyncio.current_task():
                return
            non_request = event.get("input_kind") != "request"
            intent = "action" if s.execution.reclassified else event.get("intent", "")
            text = event.get("transcript", "")
            await s.tasks.recover_words(intent)
            if s.job is not asyncio.current_task():
                return
            s.execution.intent = intent
            task = task_for_turn(s.tasks.current, s.last_voice, text, intent, event.get("needs_plan", False))
            request = replace(request, current_text=text, intent=intent, task=task)
        if non_request:
            decision = Decision()
        elif request.intent in ("revise", "resume") and not request.task:
            decision = Decision(blocked="clarify")
        elif request.task and sum(map(len, (request.task.goal, *request.task.amendments))) > 4096:
            decision = Decision(
                blocked="clarify", text="Too many revisions. Please restate the full goal and constraints."
            )
        elif request.task and request.task.needs_revision:
            decision = Decision(control="plan")
        elif request.intent in ("stop", "pause", "context", "recall") or (
            request.intent == "backchannel" and not recovering
        ):
            decision = Decision()
        else:
            if request.intent in ("question", "inquiry"):
                request = replace(request, tools=[])
            attempt = s.execution

            actionable = s.utterance.quiet >= PREFIX_QUIET
            if actionable and attempt.deadline is None:
                attempt.deadline = asyncio.get_running_loop().time() + s.EXECUTION_SECONDS
            if s.exhausted:
                if attempt.action:
                    await s.finish("step_limit", "Action budget exhausted. No further steps taken.")
                else:
                    await s.blocked(frame, "Inference budget exhausted for this turn.", "step_limit")
                return
            if actionable:
                attempt.decisions += 1
            snapshot = Snapshot.capture(s, request, frame)
            s.snapshot = snapshot
            with model_scope(
                "decide",
                s.last_voice,
                frame,
                feedback=snapshot.receipts,
                epoch=snapshot.epoch,
                task=snapshot.task,
                speculative=snapshot.speculative,
            ) as span:
                async with asyncio.timeout_at(attempt.deadline):
                    decision = await s.model.decide(request)
                if s.job is asyncio.current_task():
                    s.decision_span = span
                    s.consume_feedback()
                if s.journal:
                    s.journal.record(
                        "decision",
                        intent=request.intent,
                        correction=request.validation_error,
                        call=decision.call,
                        text=decision.text,
                        blocked=decision.blocked,
                        control=decision.control,
                        superseded=s.job is not asyncio.current_task(),
                    )
        if s.job is not asyncio.current_task():
            return
        s.result = (decision, frame)
        if s.utterance.quiet < PREFIX_QUIET:
            await s.send(dict(type="solo.preview", tool=decision.call is not None))
            return
        if s.utterance.ended:
            await s.publish()
    except (ModelError, TimeoutError, KeyError, IndexError, TypeError, ValueError, ConnectionError):
        if s.job is asyncio.current_task() and s.utterance.quiet >= PREFIX_QUIET:
            if s.execution.action:
                await s.finish("unconfirmed", "Follow-up inference failed. Paused with the outcome unconfirmed.")
            else:
                s.reset()
                await s.send({"type": "error", "error": {"code": "solo_inference_failed"}})
        elif s.job is asyncio.current_task():
            s.job = None


async def publish(s: "AgentSession") -> None:
    if s.memory and s.recognition and not s.recognition.done() and not s.execution.action:
        if s.job is not asyncio.current_task():
            s.job = s.schedule(s.publish())
            return
        await asyncio.shield(s.recognition)
        if s.job is not asyncio.current_task():
            return
    decision, frame = s.result
    s.result = None
    if s.journal:
        s.journal.record(
            "publish",
            voice_packet=s.last_voice,
            frame_id=frame,
            decision_span=s.decision_span,
            intent=s.execution.intent,
            kind=s.memory.input_kind(s.last_voice) if s.memory else None,
        )
    if s.memory and not s.execution.action and s.memory.input_kind(s.last_voice) != "request":
        kind = s.memory.input_kind(s.last_voice)
        if kind == "noise" and s.execution.intent == "backchannel":
            if s.execution.interrupted_before_action and s.tasks.current and s.tasks.current.paused:
                s.tasks.current = replace(s.tasks.current, paused=False, packet=s.last_voice, next_action_plan="")
                s.trace_task("backchannel_reobserve")
                s.job = s.schedule(wait_for_change(s, frame))
                return
            if not s.tasks.active(s.last_voice):
                s.reset()
                return
        else:
            s.reset(carry_words=kind == "fragment")
        if kind == "fragment":
            await s.emit_text(
                uuid.uuid4().hex, frame, "No action taken. Please continue with the target or missing arguments."
            )
        elif not kind:
            await s.send({"type": "error", "error": {"code": "input_unconfirmed"}})
        if not s.tasks.active(s.last_voice):
            return
    attempt = s.execution
    intent = attempt.intent
    operation = intent in ("action", "revise", "resume", "backchannel")
    if intent == "pause":
        s.reset()
        await s.emit_text(uuid.uuid4().hex, frame, "Paused. Tell me when to resume.")
        return
    if intent == "stop":
        s.reset(discard=True)
        await s.emit_text(uuid.uuid4().hex, frame, "Stopped. No action taken.")
        return
    if intent == "recall":
        prior = s.memory.prior(s.last_voice) if s.memory else []
        words = next(
            (
                row["text"]
                for row in reversed(prior)
                if row.get("text")
                and (
                    row.get("intent") in ("action", "revise", "resume")
                    or ("intent" not in row and (row.get("tool") or row.get("state")))
                )
            ),
            None,
        )
        s.reset()
        reply = f"Last recorded command: “{words}”." if words else "No recent command is available to verify."
        await s.emit_text(uuid.uuid4().hex, frame, reply)
        return
    if intent == "context":
        s.reset()
        await s.emit_text(uuid.uuid4().hex, frame, "Feedback received. No desktop action taken.")
        return
    if intent == "inquiry":
        text = decision.text if not (decision.call or decision.control or decision.blocked) else ""
        s.reset()
        await s.emit_text(uuid.uuid4().hex, frame, text or "Understood. No action taken.")
        return
    if intent == "question":
        if decision.control == "action_request" and s.tools and not attempt.reclassified:
            attempt.reclassified = True
            attempt.intent = "action"
            text = s.memory.current_text(s.last_voice) if s.memory else ""
            if s.committed_asr and s.committed_asr.done():
                text = s.committed_asr.result().get("transcript", text)
            s.tasks.commit(s.tasks.epoch, s.last_voice, text, "action")
            s.trace_task("question_reconsidered")
            s.start()
            return
        if decision.call or decision.control == "action_request":
            await s.blocked(frame, "Please specify the action you want.", "clarify")
            return

    if decision.control == "plan":
        task = s.tasks.active(s.last_voice)
        if not operation or not task or attempt.steps or (task.plan and not task.needs_revision) or s.exhausted:
            await s.blocked(frame, " Please clarify the required outcomes.", "clarify")
            return
        s.job = s.schedule(plan_task(s, task, frame))
        return
    if decision.call is not None:
        if s.action_limit:
            if attempt.action:
                await s.finish("step_limit", "Action limit reached. No further steps taken.")
            else:
                await s.blocked(frame, "Action budget exhausted.", "step_limit")
            return
        if s.snapshot:
            reason = s.snapshot.invalidation(s, frame)
            if s.journal:
                s.journal.record(
                    "decision_gate",
                    decision_span=s.decision_span,
                    reason=reason,
                    speculative=s.snapshot.speculative,
                    frame_id=frame,
                    epoch=s.tasks.epoch,
                )
            if reason:
                if reason in ("focus_changed", "feedback_changed") and not attempt.refreshes and s.image:
                    attempt.refreshes += 1
                    s.start()
                else:
                    await s.blocked(
                        frame, "The instruction, screen or permissions changed. Please confirm again.", reason
                    )
                return
        await dispatch.submit(s, decision.call, frame)
        return
    if decision.control == "ask" or decision.blocked in ("confirmation", "clarify", "unavailable"):
        message = decision.text or {
            "confirmation": "Please explicitly confirm the target and action.",
            "clarify": "Please specify the target and requirements.",
            "unavailable": "The available tools cannot perform this step.",
        }.get(decision.blocked, "Please provide more details.")
        await s.blocked(frame, message, decision.blocked or "clarify")
        return
    if decision.control == "wait" and (operation or attempt.action):
        if attempt.waits >= 2:
            await s.blocked(frame, "The target state is still unconfirmed after waiting.", "wait_limit")
        else:
            attempt.waits += 1
            s.job = s.schedule(wait_for_change(s, frame))
        return
    if attempt.action:
        if s.replanning:
            await s.finish("rejected", "The device did not act and no alternative step is clear.")
        else:
            await s.verify()
        return
    if operation and (decision.control == "finish" or decision.blocked == "already_visible"):
        s.job = s.schedule(check_visible(s, frame))
        return
    if operation:
        if s.tools and s.image and not attempt.correction_used:
            attempt.correction_used = True
            attempt.validation_error = "missing_call"
            s.start()
            return
        message = "The model provided no executable tool call." if s.tools else "Desktop tools are disconnected."
        await s.blocked(frame, message, "missing_call")
        return
    text = (
        decision.text
        if not attempt.validation_error
        else "Invalid tool arguments. No action taken. Please restate the target."
    )
    s.reset()
    await s.emit_text(uuid.uuid4().hex, frame, text or "What action should I take?")


async def plan_task(s: "AgentSession", task, frame: str) -> None:
    """Plan only after the final utterance commits. A newer turn revokes the result."""
    job, epoch = asyncio.current_task(), s.tasks.epoch
    try:
        with model_scope("plan", s.last_voice, epoch=epoch):
            async with asyncio.timeout(10):
                plan = await s.model.plan(task)
    except (TimeoutError, ModelError):
        if s.job is job:
            await s.blocked(frame, " Could not identify the required results. Please clarify.", "clarify")
        return
    if s.job is not job or s.tasks.epoch != epoch:
        return
    if task != s.tasks.active(s.last_voice):
        await s.blocked(frame, " Task feedback changed during planning. Please confirm.", "clarify")
        return
    s.tasks.current = replace(task, plan=plan)
    s.trace_task("planned")
    s.start()


async def wait_for_change(s: "AgentSession", after: str) -> None:
    """Wait without occupying the websocket reader or reusing a stale observation."""
    try:
        async with asyncio.timeout(s.FRAME_TIMEOUT):
            while not s.image or s.image[0] == after:
                s.frame_ready.clear()
                await s.frame_ready.wait()
    except TimeoutError:
        if s.job is asyncio.current_task():
            await s.blocked(s.source[0], "No new frame received.", "missing_frame")
        return
    if s.job is asyncio.current_task():
        s.start()


async def check_visible(s: "AgentSession", frame: str) -> None:
    """A zero-action claim is never sufficient evidence for completion."""
    source, ui = s.source, s.source_ui
    if source:
        try:
            async with asyncio.timeout(6):
                with model_scope("check_visible", s.last_voice, frame):
                    result = await s.model.check_visible(s.model_input())
            if s.job is not asyncio.current_task():
                return
            if result.state == "matched" and s.image and s.image[1] == source[1] and s.ui == ui:
                s.reset(discard=True)
                await s.emit_text(
                    uuid.uuid4().hex,
                    frame,
                    "No action taken. The visible window alone cannot confirm completion.",
                    dict(
                        task_state="unconfirmed",
                        steps=0,
                        feedback_consumed=0,
                        device_phase="not_started",
                        effect="observation_only",
                        structured_observation=ui is not None,
                    ),
                )
                return
            if result.state == "continue" and s.tools and not s.execution.correction_used:
                s.execution.correction_used = True
                s.execution.validation_error = "missing_call"
                s.start()
                return
        except (ModelError, TimeoutError):
            pass
    if s.job is asyncio.current_task():
        await s.blocked(frame, "Unable to verify the goal from the current frame.", "unverified")
