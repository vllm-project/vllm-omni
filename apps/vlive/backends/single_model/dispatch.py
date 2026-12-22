# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate, bind, submit and settle exactly one desktop action."""

import logging
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

from apps.vlive.core.tool_protocol import AwaitFrame, AwaitReceipt, Dispatch, check_call, decode_receipt

from .review import observe
from .task_context import Step
from .verification import Action

if TYPE_CHECKING:
    from .runtime import AgentSession


logger = logging.getLogger(__name__)


def validation_reason(exc: Exception) -> str:
    return {
        "invalid call": "invalid_or_undeclared_tool",
        "unknown or ambiguous control": "unknown_or_ambiguous_control",
        "stale control": "stale_control",
        "invalid control operation": "invalid_control",
        "argument type differs from declaration": "argument_type",
        "argument names differ from declaration": "argument_keys",
        "invalid pointer target": "coordinate_range",
        "duplicate field": "duplicate_argument",
    }.get(str(exc), "invalid_payload")


async def submit(s: "AgentSession", call: dict, frame: str) -> None:
    rid = uuid.uuid4().hex
    s.job = None
    try:
        if s.source_ui:
            call = s.source_ui.bind(call, s.declarations, s.ui)
        pending = check_call(call, s.declarations)
        fn = call["function"]
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        reason = validation_reason(exc)
        if s.journal:
            s.journal.record("invalid_call", decision_span=s.decision_span, reason=reason)
        logger.warning("vLive packet=%s rejected before dispatch reason=%s", s.last_voice, reason)
        if (
            not s.execution.correction_used
            and s.image
            and s.utterance.ended
            and s.utterance.confirmed
            and s.tools
            and reason != "stale_control"
        ):
            s.execution.correction_used = True
            s.execution.validation_error = reason
            s.start()
            return
        s.reset()
        await s.send(
            {
                "type": "error",
                "voice_packet": s.last_voice,
                "error": {"code": "invalid_tool_call", "reason": reason},
            }
        )
        return
    if s.tasks.effects.blocks(s.tasks.active(s.last_voice), fn):
        await s.blocked(
            frame, "The last action may have taken effect. Check before starting another task.", "uncertain_replay"
        )
        return
    if s.execution.action and s.execution.action.frame == frame:
        await s.finish("repeated", "Blocked a stale request based on the previous frame. Waiting for a new frame.")
        return
    if s.execution.history:
        same = s.execution.history[-1].matches(fn)
        if same and s.replanning:
            await s.finish("rejected", "Paused because the rejected request was not corrected.")
            return

        moved = s.execution.history[-1].receipt.evidence == "space_changed"
        if (
            same
            and not moved
            and (
                s.execution.history[-1].observed
                or (len(s.execution.history) >= 2 and s.execution.history[-2].matches(fn))
            )
        ):
            await s.finish("repeated", "Paused repeated actions on the same target. Check the result.")
            return
    source = s.source or s.image
    s.execution.action = Action(
        rid, frame, source[1] if source and source[0] == frame else "", pending.name, pending.point
    )
    if s.memory:
        s.memory.record(s.last_voice, tool=pending.name, state="proposed")
    s.execution.effect = None

    if pending.call_id in (s.desktop.ledger if s.desktop else s.direct_ids):
        pending = replace(pending, call_id=uuid.uuid4().hex)
        call = dict(call, id=pending.call_id)
    s.execution.validation_error = ""
    if s.desktop:
        if not s.desktop.register(pending.call_id, s.tasks.epoch, s.last_voice, rid):
            s.reset()
            await s.send(dict(type="error", error=dict(code="desktop_tool_failed")))
            return
    else:
        s.direct_ids.add(pending.call_id)
    s.execution.exchange = pending
    s.execution.call = call
    item = dict(
        type="function_call",
        status="completed",
        call_id=s.waiting,
        name=fn["name"],
        arguments=fn["arguments"],
    )
    await s.create_response(rid, frame)
    if s.execution.exchange is not pending:
        return
    done = dict(type="response.done", response=dict(id=rid, status="completed", output=[item]))
    if s.journal:
        s.journal.record(
            "tool_proposed",
            decision_span=s.decision_span,
            epoch=s.tasks.epoch,
            response_id=rid,
            item=item,
            voice_packet=s.last_voice,
            frame_id=frame,
        )
    if s.desktop:
        s.desktop.submit(done, s.accept)
    else:
        await s.send(done)


async def receive_result(s: "AgentSession", event: dict) -> None:
    kind = event["type"]
    if s.journal and kind in ("function_call.cancel", "conversation.item.create"):
        s.journal.record("runner_result", payload=event, waiting=s.waiting, voice_packet=s.last_voice)
    if kind == "function_call.cancel" and s.waiting and event.get("call_id") == s.waiting:
        s.reset()
        await s.send(dict(type="error", error=dict(code="desktop_tool_failed")))
        return
    if kind == "conversation.item.create":
        item = event["item"]
        pending = s.execution.exchange
        if (
            isinstance(pending, AwaitReceipt)
            and item.get("call_id") == pending.call_id
            and item.get("type") == "function_call_output"
        ):
            output = item.get("output")
            try:
                receipt = decode_receipt(output, pending)
            except (ValueError, RecursionError):
                s.reset()
                await s.send({"type": "error", "error": {"code": "invalid_desktop_receipt"}})
                return
            if s.desktop and not s.desktop.settle(pending.call_id, s.tasks.epoch):
                s.reset()
                await s.send(dict(type="error", error=dict(code="invalid_desktop_receipt")))
                return
            if s.journal:
                s.journal.record(
                    "tool_result",
                    voice_packet=s.last_voice,
                    call_id=pending.call_id,
                    response_id=s.execution.action.response,
                    output=output,
                    phase=receipt.phase.value,
                    evidence=receipt.evidence,
                    accepted=receipt.accepted,
                )
            if task := s.tasks.active(s.last_voice):
                s.tasks.current = replace(
                    task,
                    last_device_result=f"{pending.name}: {receipt.phase.value} {receipt.evidence or ''}",
                    next_action_plan="",
                )
                s.trace_task("receipt")
            s.execution.progress = None
            s.execution.steps += 1
            if s.memory:
                s.memory.record(s.last_voice, state=receipt.evidence or receipt.phase.value)
            s.execution.history.append(Step(s.execution.call, receipt, output))
            uncertain_launch = pending.name == "open_app" and receipt.phase is Dispatch.UNKNOWN
            if not receipt.accepted and not uncertain_launch:
                if not receipt.can_replan or s.execution.replan_after is not None:
                    await s.finish("rejected", "Paused because the device did not confirm the action.")
                    return
                s.execution.replan_after = s.execution.action.response

            s.execution.exchange = AwaitFrame(s.frame_index)
            s.observer = s.schedule(observe(s, s.execution.exchange, s.execution.action, receipt.evidence))
