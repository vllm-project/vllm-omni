# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate, bind, submit and settle exactly one desktop action."""

import asyncio
import logging
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING

from apps.vlive.core.desktop.actions import window_shortcut
from apps.vlive.core.desktop.contract import ActionContract
from apps.vlive.core.desktop.effects import Step, effect_key
from apps.vlive.core.desktop.evidence import ActionEvidence
from apps.vlive.core.tool_protocol import AwaitFrame, AwaitReceipt, Dispatch, check_call, decode_receipt, parse_object

from .review import observe

if TYPE_CHECKING:
    from ..session.runtime import AgentSession


logger = logging.getLogger(__name__)


def validation_reason(exc: Exception) -> str:
    return {
        "redundant selection": "empty_or_already_selected",
        "edit mode mismatch": "edit_mode_mismatch",
        "invalid call": "invalid_or_undeclared_tool",
        "unknown or ambiguous control": "unknown_or_ambiguous_control",
        "stale control": "stale_control",
        "invalid control operation": "invalid_control",
        "argument type differs from declaration": "argument_type",
        "argument names differ from declaration": "argument_keys",
        "invalid pointer target": "coordinate_range",
        "duplicate field": "duplicate_argument",
    }.get(str(exc), "invalid_payload")


async def wait_for_focus(s: "AgentSession", frame: str, window: str) -> None:
    """No call was sent. Regenerate once, never replay a stale keyboard action."""
    attempt = s.execution
    try:
        async with asyncio.timeout(s.FRAME_TIMEOUT):
            while s.execution is attempt and s.job is asyncio.current_task():
                if s.ui and s.ui.window_token != window:
                    break
                if s.ui and s.ui.focus_known and s.image and s.image[0] != frame:
                    s.start()
                    return
                s.frame_ready.clear()
                await s.frame_ready.wait()
    except TimeoutError:
        pass
    if s.execution is attempt and s.job is asyncio.current_task():
        await s.blocked(frame, " Could not confirm keyboard focus in the original window.", "unknown_focus")


async def submit(s: "AgentSession", call: dict, frame: str) -> None:
    rid = uuid.uuid4().hex
    s.job = None
    try:
        if s.source_ui:
            call = s.source_ui.bind(call, s.declarations, s.ui)
        if s.source_ui and call["function"]["name"] in ("key", "type_text") and s.source_ui.focus_known is False:
            fn = call["function"]
            window_bound = (
                fn["name"] == "key"
                and s.source_ui.window_token
                and window_shortcut(parse_object(fn["arguments"]).get("key"))
            )
            if not window_bound:
                if not s.execution.focus_waited and s.source_ui.window_token:
                    s.execution.focus_waited = True
                    s.job = s.schedule(wait_for_focus(s, frame, s.source_ui.window_token))
                else:
                    await s.blocked(frame, " Keyboard focus is still unknown.", "unknown_focus")
                return
        call, contract = ActionContract.bind(call, s.source_ui)
        pending = check_call(call, s.declarations)
        fn = call["function"]
        identity = effect_key(fn, s.source_ui)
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
    task = s.tasks.active(s.last_voice)
    if task and s.tasks.effects.blocks(task.origin, identity):
        await s.blocked(
            frame, "The last action may have taken effect. Check before starting another task.", "uncertain_replay"
        )
        return
    if s.execution.action and s.execution.action.frame == frame:
        await s.finish("repeated", "Blocked a stale request based on the previous frame. Waiting for a new frame.")
        return
    if pending.name == "type_text" and any(
        step.matches(fn, identity) and step.receipt.phase in (Dispatch.POSTED, Dispatch.UNKNOWN)
        for step in s.execution.history
    ):
        await s.finish("repeated", "Text was already sent to this target. Check the field before repeating.")
        return
    if s.execution.history:
        same = s.execution.history[-1].matches(fn, identity)
        if same and s.replanning:
            await s.finish("rejected", "Paused because the rejected request was not corrected.")
            return

        moved = s.execution.history[-1].receipt.evidence == "space_changed"
        if (
            same
            and not moved
            and (
                pending.name == "type_text"
                or s.execution.history[-1].observed
                or (len(s.execution.history) >= 2 and s.execution.history[-2].matches(fn, identity))
            )
        ):
            await s.finish("repeated", "Paused repeated actions on the same target. Check the result.")
            return
    source = s.source or s.image
    s.execution.contract = contract
    s.execution.action = ActionEvidence(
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
    s.execution.identity = identity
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
            s.execution.history.append(Step(s.execution.call, receipt, output, s.execution.identity))
            uncertain_launch = pending.name == "open_app" and receipt.phase is Dispatch.UNKNOWN
            if not receipt.accepted and not uncertain_launch:
                if not receipt.can_replan or s.execution.replan_after is not None:
                    message = (
                        {
                            "selection_changed": "The selection changed before input. No edit was sent.",
                            "unknown_focus": "Keyboard focus could not be established. No input was sent.",
                            "secure_input": "Secure input is active. Complete this step manually.",
                            "permission_denied": "The device denied permission. No action was sent.",
                        }.get(receipt.detail)
                        if receipt.phase is Dispatch.NOT_STARTED
                        else None
                    )
                    if receipt.detail == "partial_input":
                        message = "Typing stopped mid-edit. Check the field before proceeding. No retry attempted."
                    await s.finish("rejected", message or "Paused because the device did not confirm the action.")
                    return
                s.execution.replan_after = s.execution.action.response

            s.execution.exchange = AwaitFrame(s.frame_index)
            s.observer = s.schedule(observe(s, s.execution.exchange, s.execution.action, receipt.evidence))
