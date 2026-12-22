# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Post-receipt observation and read-only evaluation of the complete task."""

import asyncio
from typing import TYPE_CHECKING

from apps.vlive.core.desktop.evidence import ActionEvidence, Effect
from apps.vlive.core.tool_protocol import AwaitFrame, Dispatch

from ..adapters.base import ModelError
from ..session.journal import model_scope

if TYPE_CHECKING:
    from ..session.runtime import AgentSession


async def observe(s: "AgentSession", pending: AwaitFrame, action: ActionEvidence, evidence: str | None) -> None:
    """Wait for a post-receipt image, allowing a brief delayed transition."""
    try:
        async with asyncio.timeout(s.FRAME_TIMEOUT):
            while s.frame_index <= pending.after or (not s.replanning and not s.linked(s.image[0])):
                s.frame_ready.clear()
                await s.frame_ready.wait()
    except TimeoutError:
        if s.execution.exchange is pending:
            await s.finish("missing_frame", "Paused without a new frame after the action. Outcome unconfirmed.")
        return
    if s.execution.history and s.execution.history[-1].receipt.phase is Dispatch.UNKNOWN:
        if s.execution.exchange is pending:
            s.source, s.source_ui = s.image, s.ui
            s.execution.effect = Effect.UNKNOWN
            s.job = asyncio.current_task()
            await s.verify()
        return
    if s.replanning and s.exhausted:
        await s.finish("step_limit", "Action limit reached before the last step could run.")
        return
    if s.replanning:
        if s.execution.exchange is pending:
            s.start()
        return
    deadline = asyncio.get_running_loop().time() + s.CHANGE_TIMEOUT
    await asyncio.sleep(s.SETTLE)
    while s.execution.exchange is pending:
        s.frame_ready.clear()
        frame, jpeg = s.image
        if evidence in (Effect.SPACE.value, Effect.FRONTMOST.value):
            effect = Effect(evidence)
        else:
            effect = await asyncio.to_thread(action.compare, jpeg)
        if s.execution.exchange is not pending:
            return
        if not s.linked(frame):
            await s.finish("unconfirmed", "The review frame does not belong to this action.")
            return
        contract = s.execution.contract
        if contract and not contract.satisfied(s.ui):
            try:
                async with asyncio.timeout_at(deadline):
                    await s.frame_ready.wait()
            except TimeoutError:
                if s.execution.exchange is pending:
                    await s.finish("unconfirmed", "The target or edit range could not be verified. No retry attempted.")
                return
            continue
        if s.source_ui and s.ui and s.source_ui != s.ui and effect != Effect.UNREADABLE:
            if effect == Effect.UNCHANGED and action.point is None:
                effect = Effect.CHANGED
        s.execution.effect = effect
        if effect in (Effect.CHANGED, Effect.SPACE, Effect.FRONTMOST):
            if s.image[0] != frame:
                if asyncio.get_running_loop().time() < deadline:
                    continue
                await s.finish(
                    "unconfirmed", "Paused because the screen kept changing after the action. Outcome unconfirmed."
                )
                return
            # A posted insertion is not safe to replay, even on screenshot-only clients.
            if (
                action.name == "type_text"
                or s.ui
                or s.source_ui
                or s.exhausted
                or (s.tasks.current and s.tasks.current.plan)
            ):
                s.source, s.source_ui = s.image, s.ui
                s.job = asyncio.current_task()
                await s.verify(allow_next=not s.exhausted)
            else:
                s.start()
            return
        try:
            async with asyncio.timeout_at(deadline):
                await s.frame_ready.wait()
        except TimeoutError:
            break
    if s.execution.exchange is pending:
        if (
            s.execution.effect in (Effect.UNCHANGED, Effect.UNRELATED)
            and s.source_ui
            and s.ui
            and s.image[1] != action.jpeg
        ):
            s.source, s.source_ui = s.image, s.ui
            s.job = asyncio.current_task()
            await s.verify()
            return
        text = {
            Effect.UNCHANGED: "No clear change after the action. Paused to avoid repeating it.",
            Effect.UNRELATED: (
                "No clear change near the click. The target may have been missed. Paused without clicking again."
            ),
            Effect.UNREADABLE: "Could not read the review frame. Paused with the outcome unconfirmed.",
        }[s.execution.effect]
        await s.finish("no_change" if s.execution.effect != Effect.UNREADABLE else "unconfirmed", text)


async def verify(s: "AgentSession", *, allow_next: bool = False) -> None:
    action = s.execution.action
    job = asyncio.current_task()
    task = s.tasks.current
    state, text = "unconfirmed", "Insufficient visual evidence of completion. Paused."
    if action and s.source and s.execution.effect and s.execution.effect != Effect.UNREADABLE:
        try:
            async with asyncio.timeout(6):
                with model_scope(
                    "review",
                    s.last_voice,
                    s.source[0],
                    epoch=s.tasks.epoch,
                    feedback=tuple(step.call["id"] for step in s.execution.history),
                    final_only=s.exhausted,
                ):
                    result = await s.model.review(s.model_input(), action, s.execution.effect)
                    if s.job is not job:
                        return
                    s.consume_feedback()
                    state, text = result.state, result.text
                    if s.journal:
                        s.journal.record(
                            "review",
                            action_response=action.response,
                            state=state,
                            text=text,
                            next_action_plan=result.next_action_plan,
                            completed=result.completed,
                            remaining=result.remaining,
                        )
                if s.source_ui != s.ui:
                    state, text = "unconfirmed", "The environment changed during review. Outcome unconfirmed."
                elif s.image != s.source:
                    reviewed = ActionEvidence("", s.source[0], s.source[1], action.name, action.point)
                    change = await asyncio.to_thread(reviewed.compare, s.image[1])
                    if change in (Effect.CHANGED, Effect.UNREADABLE):
                        state, text = (
                            "unconfirmed",
                            "The target view changed during review. Paused with completion unconfirmed.",
                        )
        except (ModelError, TimeoutError, ValueError, KeyError, TypeError, OSError, RecursionError):
            state, text = "unconfirmed", "Paused because review returned no valid evidence."
    if s.job is job:
        if task != s.tasks.current:
            state, text = "unconfirmed", "Paused after receiving task feedback during review."
        if state in ("matched", "continue") and (
            not s.source
            or not s.linked(s.source[0])
            or (s.execution.contract and not s.execution.contract.satisfied(s.source_ui))
        ):
            state, text = "unconfirmed", "The action could not be verified on this frame."
        if state == "matched" and (
            s.execution.effect not in (Effect.CHANGED, Effect.FRONTMOST, Effect.SPACE)
            or not s.execution.history
            or s.execution.consumed != len(s.execution.history)
            or not s.source
            or s.source[0] == action.frame
            or (s.memory and s.memory.input_kind(s.last_voice) != "request" and not s.tasks.active(s.last_voice))
            or (task is not None and not s.tasks.active(s.last_voice))
        ):
            state, text = (
                "unconfirmed",
                "Missing device receipt or target change for this task. Completion unconfirmed.",
            )
        if s.execution.effect == Effect.UNKNOWN:
            text = (
                "The latest frame looks correct but the system did not confirm the app switch. No retry attempted."
                if state == "matched"
                else "Neither the system nor the screen confirmed the app switch. Paused to avoid repeating it."
            )
            state = "unconfirmed"
        if state == "continue" and s.exhausted:
            await s.finish("step_limit", "Last step reviewed. Part of the goal remains incomplete.")
            return
        if state == "continue" and allow_next:
            s.execution.progress = result
            if task := s.tasks.active(s.last_voice):
                s.tasks.current = task.reviewed(result, s.source[0])
            s.trace_task("continue")
            s.start()
            return
        if state not in ("matched", "blocked", "unconfirmed"):
            state, text = "unconfirmed", "Insufficient evidence to continue."
        await s.finish(state, text)
