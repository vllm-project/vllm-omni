# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Static host and same-origin proxy for the shared realtime browser UI."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)
APP_DIR = Path(__file__).parent / "app"
STATIC_DIR = APP_DIR / "static"


def _join_ws_url(base: str, path: str, query: str) -> str:
    return base.rstrip("/") + path + (("?" + query) if query else "")


class ToolExecutor(Protocol):
    """Runs the client side of function calling on the browser's behalf.

    An executor that sets ``uses_latest_frame`` also receives the camera frame
    bound to the response that made the call (frames from
    ``input_audio_buffer.append`` since the previous client or server-admitted
    commit, copied when that response is created). It gets an empty string when
    that response had none.
    Executors that do not set it keep the
    two-argument ``run`` and never see the frame.
    """

    @property
    def realtime_tools(self) -> list[dict[str, Any]]: ...

    async def run(self, name: str, arguments: str, frame_b64: str = "") -> str: ...


def _json_event(text: str) -> dict[str, Any] | None:
    try:
        event = json.loads(text)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def _session_update_with_tools(event: dict[str, Any], tools: ToolExecutor) -> str | None:
    """Return a ``session.update`` that gained tools, or None when it already has them."""
    if event.get("type") != "session.update" or not isinstance(event.get("session"), dict):
        return None
    if "tools" in event["session"]:
        return None
    session = {**event["session"], "tools": tools.realtime_tools}
    return json.dumps({**event, "session": session})


def _with_session_tools(text: str, tools: ToolExecutor) -> str:
    """Add the executor's tools to a ``session.update`` that has none."""
    event = _json_event(text)
    if event is None:
        return text
    updated = _session_update_with_tools(event, tools)
    return text if updated is None else updated


def _rotate_committed_frame(state: dict[str, Any], *, frame: str) -> None:
    """Bind ``frame`` to the next admitted response and start a new tool turn."""
    state["turn_frame"] = frame
    state["last_frame"] = ""
    state["gen"] += 1
    state["count"] = 0
    state["awaiting_done"] = False
    state["ready"] = False
    state["final_answer"] = False


def _admitted_frame_queue(state: dict[str, Any]) -> list[str]:
    queued = state.get("admitted_frames")
    if isinstance(queued, list):
        return queued
    queued = []
    state["admitted_frames"] = queued
    return queued


def _queue_admitted_frame(state: dict[str, Any], frame: str) -> None:
    _admitted_frame_queue(state).append(frame)


def _take_admitted_frame(state: dict[str, Any]) -> str | None:
    queued = _admitted_frame_queue(state)
    if not queued:
        return None
    return str(queued.pop(0) or "")


def _pending_client_commits(state: dict[str, Any]) -> list[tuple[str, str, str]]:
    queued = state.get("client_commit_ack_ids")
    if isinstance(queued, list):
        return queued
    queued: list[tuple[str, str, str]] = []
    state["client_commit_ack_ids"] = queued
    return queued


def _set_client_commit_acks(state: dict[str, Any], pending: list[tuple[str, str, str]]) -> None:
    state["client_commit_ack_ids"] = pending


def _consume_client_commit_ack(
    state: dict[str, Any], event_id: str | None = None, *, input_id: str | None = None
) -> str | None:
    """The snapshot stored with a retired client commit, or ``None``.

    A matching ``event_id`` retires that commit only. An error without an id
    (AURA VAD vision-follow) falls back to FIFO so a rejected snapshot cannot
    occupy the next server-VAD turn. For speech, prefer the last accepted
    append reported by the runner. Older backends and observations use the
    snapshot taken at commit time.
    """
    pending = _pending_client_commits(state)
    if event_id is not None:
        for index, (commit_id, frame, cut) in enumerate(pending):
            if commit_id == event_id:
                pending.pop(index)
                _set_client_commit_acks(state, pending)
                if cut and input_id and input_id in _speech_input_frames(state):
                    accepted_frame = _retire_speech_cut(state, input_id)
                    if index == len(pending) and state.get("turn_frame") == frame:
                        state["turn_frame"] = accepted_frame
                    return accepted_frame
                _retire_speech_cut(state, cut)
                return frame
        return None
    if not pending:
        return None
    _, frame, cut = pending.pop(0)
    _set_client_commit_acks(state, pending)
    _retire_speech_cut(state, cut)
    return frame


def _speech_input_frames(state: dict[str, Any]) -> dict[str, str]:
    stored = state.get("speech_input_frames")
    if isinstance(stored, dict):
        return stored
    stored: dict[str, str] = {}
    state["speech_input_frames"] = stored
    return stored


def _last_speech_input_id(state: dict[str, Any]) -> str:
    stored = _speech_input_frames(state)
    return next(reversed(stored), "")


def _sync_speech_turn_frame(state: dict[str, Any]) -> None:
    sticky = str(state.get("speech_turn_frame") or "")
    if sticky and sticky not in _speech_input_frames(state).values():
        state["speech_turn_frame"] = ""


def _drop_discarded_speech_append(state: dict[str, Any], input_id: str) -> None:
    """Remove one runner-dropped silence append. Not a turn prefix.

    Trailing-silence ``response.listen`` is emitted before the VAD commit, and
    that id sits after the utterance's speech keys. Prefix retirement would
    delete the JPEG the following ``committed`` still owns.
    """
    if not input_id:
        return
    _speech_input_frames(state).pop(input_id, None)
    _sync_speech_turn_frame(state)


def _retire_speech_cut(state: dict[str, Any], input_id: str) -> str:
    """Drop this committed speech append and every earlier one.

    Insertion order is turn order. Keys after ``input_id`` belong to a later
    utterance that arrived before this acknowledgement and must stay.
    """
    stored = _speech_input_frames(state)
    frame = str(stored.get(input_id) or "")
    if not input_id or input_id not in stored:
        return frame
    for key in list(stored):
        stored.pop(key, None)
        if key == input_id:
            break
    _sync_speech_turn_frame(state)
    return frame


def _speech_clear_cuts(state: dict[str, Any]) -> list[str]:
    stored = state.get("speech_clear_cuts")
    if isinstance(stored, list):
        return stored
    stored = []
    state["speech_clear_cuts"] = stored
    return stored


def _mark_speech_clear_boundary(state: dict[str, Any]) -> None:
    """Remember which speech JPEGs this forwarded clear should retire."""
    _speech_clear_cuts(state).append(_last_speech_input_id(state))


def _clear_speech_input_frames(state: dict[str, Any]) -> None:
    """Drop JPEGs up to the forwarded clear; keep appends sent after it.

    A ``cleared`` with no matching forwarded clear still drains the map, which
    is the backend-only path used by tests and by a reconnecting client.
    """
    cuts = _speech_clear_cuts(state)
    if cuts:
        _retire_speech_cut(state, cuts.pop(0))
        return
    _speech_input_frames(state).clear()
    state["speech_turn_frame"] = ""


def _assign_speech_append_event_id(state: dict[str, Any], event: dict[str, Any]) -> bool:
    """Stamp a unique id on a speech append that the client omitted."""
    event_id = event.get("event_id")
    if isinstance(event_id, str) and event_id:
        return False
    counter = int(state.get("append_counter") or 0) + 1
    state["append_counter"] = counter
    event["event_id"] = f"web-append-{counter}"
    return True


def _note_client_event(state: dict[str, Any], event: dict[str, Any]) -> bool:
    """Reset a follow-up on a user commit, and keep the newest camera frame.

    Frames seen since the previous commit belong to the turn this commit closes:
    they move to ``turn_frame`` and ``last_frame`` starts empty, so a later
    audio-only turn never reuses a frame from before the camera was turned off.
    A commit the backend does not admit must not replace the frame of a
    response that is already running, so the pending frame is copied onto a
    response only when that response is created.

    Returns True when ``event`` gained an ``event_id`` the caller must forward.
    """
    if event.get("type") == "input_audio_buffer.commit":
        frame = str(state.get("last_frame") or "")
        _rotate_committed_frame(state, frame=frame)
        # Queue only after the backend admits this commit. An empty or aborted
        # commit is rejected with no ``committed`` event; pushing here would
        # leave that snapshot at the head for the next real turn.
        event_id = event.get("event_id")
        # Vision-follow (is_speech false) must not retire in-flight VAD keys.
        cut = _last_speech_input_id(state) if event.get("is_speech") is not False else ""
        pending = _pending_client_commits(state)
        pending.append((event_id if isinstance(event_id, str) and event_id else "", frame, cut))
        _set_client_commit_acks(state, pending)
        return False
    if event.get("type") == "input_audio_buffer.clear":
        _mark_speech_clear_boundary(state)
        return False
    if event.get("type") != "input_audio_buffer.append":
        return False
    frames = event.get("video_frames")
    if not isinstance(frames, list):
        return False
    mutated = False
    for frame in reversed(frames):
        if isinstance(frame, str) and frame:
            state["last_frame"] = frame
            # Vision-follow appends must not replace the JPEG of an in-flight
            # server-VAD turn that has no client commit of its own.
            if event.get("is_speech") is not False:
                mutated = _assign_speech_append_event_id(state, event)
                event_id = event.get("event_id")
                if isinstance(event_id, str) and event_id:
                    _speech_input_frames(state)[event_id] = frame
                state["speech_turn_frame"] = frame
            return mutated
    return False


def _commit_details(event: dict[str, Any]) -> dict[str, Any]:
    details = event.get("event")
    return details if isinstance(details, dict) else {}


def _commit_creates_response(event: dict[str, Any]) -> bool:
    """False for a committed item that the runner will not open a response for."""
    details = _commit_details(event)
    if details.get("no_response") is True or event.get("no_response") is True:
        return False
    return True


def _commit_client_event_id(event: dict[str, Any]) -> str | None:
    related = _commit_details(event).get("realtime_event_id")
    if isinstance(related, str) and related:
        return related
    related = event.get("realtime_event_id")
    return related if isinstance(related, str) and related else None


def _commit_input_event_id(event: dict[str, Any]) -> str | None:
    related = _commit_details(event).get("input_event_id")
    if isinstance(related, str) and related:
        return related
    related = event.get("input_event_id")
    return related if isinstance(related, str) and related else None


def _discarded_speech_append_id(event: dict[str, Any]) -> str | None:
    """Append id the runner dropped as ``silence_or_noise``, if any.

    Idle turn-mode drops emit ``response.listen``. The same silence during a
    spoken reply is ``overlap.decision`` ``drop`` — not listen, so the UI does
    not unlock vision-follow mid-playback.
    """
    kind = event.get("type")
    response = event.get("response")
    metadata = event.get("metadata")
    response_meta = response.get("metadata") if isinstance(response, dict) else None
    sources = (
        event,
        metadata if isinstance(metadata, dict) else None,
        response_meta if isinstance(response_meta, dict) else None,
    )
    reason = None
    action = None
    related: str | None = None
    for source in sources:
        if not isinstance(source, dict):
            continue
        if source.get("reason") == "silence_or_noise":
            reason = "silence_or_noise"
        if source.get("action") == "drop":
            action = "drop"
        candidate = source.get("input_event_id")
        if isinstance(candidate, str) and candidate:
            related = candidate
    if reason != "silence_or_noise":
        return None
    if kind == "response.listen":
        return related
    if kind == "overlap.decision" and action == "drop":
        return related
    return None


def _admit_server_commit(state: dict[str, Any], event: dict[str, Any] | None = None) -> None:
    """Queue a snapshot for a backend-admitted commit.

    A client commit id consumes that snapshot. Server-VAD speech turns send no
    client commit; ``speech_turn_frame`` is the sticky JPEG from mic appends,
    which a later observation must not replace. They must not FIFO-steal a
    queued client snapshot either.
    """
    related = _commit_client_event_id(event) if event else None
    input_id = _commit_input_event_id(event) if event else None
    if related is not None:
        frame = _consume_client_commit_ack(state, related, input_id=input_id)
        if frame is not None:
            _queue_admitted_frame(state, frame)
        return
    if input_id is not None:
        frame = _retire_speech_cut(state, input_id)
        if frame:
            _rotate_committed_frame(state, frame=frame)
        _queue_admitted_frame(state, frame)
        return
    last = str(state.get("speech_turn_frame") or state.get("last_frame") or "")
    if last:
        _rotate_committed_frame(state, frame=last)
    _queue_admitted_frame(state, last)


def _retire_commit_without_response(state: dict[str, Any], event: dict[str, Any]) -> None:
    """Drop a committed item that will not create a response, without enqueueing it.

    A client commit id retires that snapshot. A server-VAD short-overlap ack
    (``overlap_ack``) must not FIFO-steal a pending observation.
    """
    related = _commit_client_event_id(event)
    if related is not None:
        _reject_unadmitted_client_commit(state, related)
        return
    input_id = _commit_input_event_id(event)
    if input_id is not None:
        _retire_speech_cut(state, input_id)
        return
    if _commit_details(event).get("overlap_ack") is True:
        return
    _reject_unadmitted_client_commit(state)


_REJECTED_COMMIT_CODES = frozenset({"input_audio_buffer_empty", "commit_aborted"})


def _realtime_error_code(event: dict[str, Any]) -> str | None:
    code = event.get("code")
    if isinstance(code, str) and code:
        return code
    nested = event.get("error")
    if isinstance(nested, dict):
        nested_code = nested.get("code")
        if isinstance(nested_code, str) and nested_code:
            return nested_code
    return None


def _realtime_error_related_event_id(event: dict[str, Any]) -> str | None:
    """The client ``event_id`` this error answers, not the server event's own id."""
    nested = event.get("error")
    if isinstance(nested, dict):
        related = nested.get("event_id")
        if isinstance(related, str) and related:
            return related
    return None


def _reject_unadmitted_client_commit(state: dict[str, Any], event_id: str | None = None) -> None:
    """Forget a client commit the backend refused, so it cannot occupy the next response."""
    _consume_client_commit_ack(state, event_id)
    if event_id is not None and event_id in _speech_input_frames(state):
        _retire_speech_cut(state, event_id)


def _refuse_admitted_input(state: dict[str, Any], event_id: str | None) -> None:
    """Drop the snapshot for one append or commit refused before the runner.

    ``error.event_id`` is the refused command. An append is an exact pop: a
    prefix would delete earlier speech keys the following VAD ack still owns.
    A commit snapshot is also exact; its recorded cut must not prefix-retire
    those earlier keys.
    """
    if not event_id:
        return
    pending = _pending_client_commits(state)
    for index, (commit_id, _frame, _cut) in enumerate(pending):
        if commit_id == event_id:
            pending.pop(index)
            _set_client_commit_acks(state, pending)
            return
    _drop_discarded_speech_append(state, event_id)


def _begin_tool_call(state: dict[str, Any]) -> None:
    """Count one in-flight call for this user turn. A new turn starts from zero."""
    if state.get("inflight_gen") != state["gen"]:
        state["inflight_gen"] = state["gen"]
        state["inflight"] = 0
    state["inflight"] = int(state.get("inflight") or 0) + 1


def _executor_uses_latest_frame(tools: ToolExecutor) -> bool:
    return getattr(tools, "uses_latest_frame", False) is True


def _finished_function_call(event: dict[str, Any]) -> dict[str, Any] | None:
    """The call in a ``response.output_item.done``; the arguments event carries no name."""
    item = event.get("item")
    if event.get("type") != "response.output_item.done" or not isinstance(item, dict):
        return None
    if item.get("type") != "function_call" or not isinstance(item.get("call_id"), str) or not item["call_id"]:
        return None
    return item


# A failed search result makes the model call again. Stop opening follow-ups
# after this many, or one question can spin for the life of the session.
# Matches the native gateway MAX_TOOL_ROUNDS=5; one extra create after the
# cap lets AURA inject its silent+nudge answer turn.
_MAX_TOOL_FOLLOWUPS = 5


def _tool_followup_state(tools: ToolExecutor | None) -> dict[str, Any] | None:
    """Per-connection frame queue. Absent when the proxy is not running tools."""
    if tools is None:
        return None
    return {
        "count": 0,
        "gen": 0,
        "pending_gen": 0,
        "awaiting_done": False,
        "ready": False,
        "final_answer": False,
        "inflight": 0,
        "inflight_gen": None,
        "last_frame": "",
        "speech_turn_frame": "",
        "speech_input_frames": {},
        "speech_clear_cuts": [],
        "append_counter": 0,
        "turn_frame": "",
        "frames_by_response": {},
        "admitted_frames": [],
        "client_commit_ack_ids": [],
        "pending_response_id": None,
    }


def _is_user_commit(text: str) -> bool:
    event = _json_event(text)
    return event is not None and event.get("type") == "input_audio_buffer.commit"


def _event_response_id(event: dict[str, Any]) -> str | None:
    response_id = event.get("response_id")
    return response_id if isinstance(response_id, str) and response_id else None


def _bind_admitted_frame(state: dict[str, Any], response_id: str | None) -> None:
    """Copy the frame of the latest commit onto a response the backend admitted.

    Client commits rotate ``turn_frame`` before the backend decides whether
    to submit them. A video-only commit that stays unsubmitted therefore leaves
    the previous response's frame alone. Each pending commit stores its own
    snapshot, so a later commit cannot replace the item the model already saw.
    ``response.created`` before ``committed`` still reads that snapshot, or
    ``turn_frame`` when no client commit is outstanding.
    """
    if response_id is None:
        return
    frames = state.setdefault("frames_by_response", {})
    if response_id in frames:
        return
    queued = _take_admitted_frame(state)
    if queued is not None:
        frames[response_id] = queued
        return
    frame = _consume_client_commit_ack(state)
    frames[response_id] = frame if frame is not None else str(state.get("turn_frame") or "")


def _frame_for_response(state: dict[str, Any], response_id: str | None) -> str:
    """The frame bound when this response was admitted.

    A response that has not been created yet still reads the latest commit, so
    a caller that never sees ``response.created`` keeps the previous behavior.
    """
    frames = state.get("frames_by_response")
    if response_id is not None and isinstance(frames, dict) and response_id in frames:
        return str(frames[response_id] or "")
    return str(state.get("turn_frame") or "")


def _drop_response_frame(state: dict[str, Any], response_id: str | None) -> None:
    """Forget the frame once the response finishes.

    Each tool task already copied ``frame_b64`` when it started, so the map only
    needs to live until ``response.done``.
    """
    frames = state.get("frames_by_response")
    if response_id is not None and isinstance(frames, dict):
        frames.pop(response_id, None)


def _hold_follow_up_for_response_done(state: dict[str, Any], response_id: str | None = None) -> None:
    """The function-call item is published before ``response.done``.

    A follow-up ``response.create`` in that gap is rejected with
    ``response_already_active``. ``response_id`` names the response that owns the
    call: with overlapping turns another response can finish first, and only the
    owner's ``response.done`` frees the follow-up.
    """
    state["awaiting_done"] = True
    state["pending_gen"] = state["gen"]
    state["pending_response_id"] = response_id


def _calls_still_running(state: dict[str, Any]) -> bool:
    return state.get("inflight_gen") == state["gen"] and int(state.get("inflight") or 0) > 0


def _follow_up_ready(state: dict[str, Any], generation: int) -> bool:
    """True when this finished call may start the one follow-up for the turn.

    False while ``response.done`` has not arrived, or while another call from
    the same turn is still running. The done handler starts it in the first
    case; the last call starts it in the second.
    """
    if state.get("inflight_gen") == generation:
        state["inflight"] = max(0, int(state.get("inflight") or 0) - 1)
    if state["gen"] != generation:
        return False
    if state["awaiting_done"] or _calls_still_running(state):
        state["ready"] = True
        return False
    return True


def _take_deferred_follow_up(state: dict[str, Any], response_id: str | None = None) -> bool:
    """Call on ``response.done``. True when every tool result for this turn is in.

    A ``response.done`` for a different response than the one that owns the
    call does not release the wait. When either id is unknown the wait is
    released as before.
    """
    owner = state.get("pending_response_id")
    if owner is not None and response_id is not None and owner != response_id:
        return False
    state["awaiting_done"] = False
    if state["ready"] and state["pending_gen"] == state["gen"] and not _calls_still_running(state):
        state["ready"] = False
        return True
    return False


async def _answer_function_call(
    backend,
    tools: ToolExecutor,
    call: dict[str, Any],
    *,
    follow_up: bool = True,
    follow_state: dict[str, Any] | None = None,
    frame_b64: str = "",
) -> None:
    generation = follow_state["gen"] if follow_state is not None else None
    name = str(call.get("name") or "")
    arguments = str(call.get("arguments") or "")
    if _executor_uses_latest_frame(tools):
        output = await tools.run(name, arguments, frame_b64=frame_b64)
    else:
        output = await tools.run(name, arguments)
    item = {"type": "function_call_output", "call_id": call["call_id"], "output": output}
    await backend.send(json.dumps({"type": "conversation.item.create", "item": item}))
    if not follow_up:
        return
    if follow_state is not None and not _follow_up_ready(follow_state, generation):
        return
    await backend.send(json.dumps({"type": "response.create"}))


async def _pump_client_to_backend(
    client: WebSocket,
    backend,
    tools: ToolExecutor | None = None,
    tool_followups: dict[str, Any] | None = None,
) -> None:
    try:
        while True:
            message = await client.receive()
            if message["type"] == "websocket.disconnect":
                await backend.close()
                return
            if message.get("text") is not None:
                text = message["text"]
                event = _json_event(text)
                if event is not None and tool_followups is not None:
                    if _note_client_event(tool_followups, event):
                        text = json.dumps(event)
                if event is not None and tools is not None:
                    updated = _session_update_with_tools(event, tools)
                    if updated is not None:
                        text = updated
                await backend.send(text)
            elif message.get("bytes") is not None:
                await backend.send(message["bytes"])
    except (WebSocketDisconnect, websockets.ConnectionClosed):
        with contextlib.suppress(Exception):
            await backend.close()


async def _pump_backend_to_client(
    client: WebSocket,
    backend,
    tools: ToolExecutor | None = None,
    tool_followups: dict[str, Any] | None = None,
) -> None:
    calls: set[asyncio.Task] = set()
    try:
        async for message in backend:
            if isinstance(message, bytes):
                await client.send_bytes(message)
                continue
            await client.send_text(message)
            if tools is None:
                continue
            event = _json_event(message)
            if event is None:
                continue
            kind = event.get("type")
            if tool_followups is not None and kind == "input_audio_buffer.committed":
                if _commit_creates_response(event):
                    _admit_server_commit(tool_followups, event)
                else:
                    _retire_commit_without_response(tool_followups, event)
            if tool_followups is not None and kind == "input_audio_buffer.cleared":
                _clear_speech_input_frames(tool_followups)
            discarded = _discarded_speech_append_id(event) if tool_followups is not None else None
            if discarded is not None:
                _drop_discarded_speech_append(tool_followups, discarded)
            if tool_followups is not None:
                related = _realtime_error_related_event_id(event)
                code = _realtime_error_code(event)
                if code in _REJECTED_COMMIT_CODES:
                    _reject_unadmitted_client_commit(tool_followups, related)
                elif code == "input_backpressure":
                    _refuse_admitted_input(tool_followups, related)
            if tool_followups is not None and kind == "response.created":
                _bind_admitted_frame(tool_followups, _event_response_id(event))
            if tool_followups is not None and kind == "response.done":
                response_id = _event_response_id(event)
                release_follow_up = _take_deferred_follow_up(tool_followups, response_id)
                _drop_response_frame(tool_followups, response_id)
                if release_follow_up:
                    await backend.send(json.dumps({"type": "response.create"}))
            call = _finished_function_call(event) if event is not None else None
            if call is not None:
                count = tool_followups["count"] if tool_followups is not None else 0
                follow_up = count < _MAX_TOOL_FOLLOWUPS
                final_answer = tool_followups is not None and not follow_up and not tool_followups.get("final_answer")
                if tool_followups is not None and (follow_up or final_answer):
                    if follow_up:
                        tool_followups["count"] = count + 1
                    else:
                        tool_followups["final_answer"] = True
                    _hold_follow_up_for_response_done(tool_followups, _event_response_id(event))
                    _begin_tool_call(tool_followups)
                task = asyncio.create_task(
                    _answer_function_call(
                        backend,
                        tools,
                        call,
                        follow_up=follow_up or final_answer,
                        follow_state=tool_followups,
                        # The frame bound to this response. A later commit that the
                        # backend has not admitted must not replace it.
                        frame_b64=(
                            _frame_for_response(tool_followups, _event_response_id(event))
                            if tool_followups is not None
                            else ""
                        ),
                    )
                )
                calls.add(task)
                task.add_done_callback(calls.discard)
    except (WebSocketDisconnect, websockets.ConnectionClosed):
        return
    except RuntimeError as exc:
        if "websocket.send" in str(exc) and "websocket.close" in str(exc):
            return
        raise
    finally:
        for task in calls:
            task.cancel()
        if calls:
            await asyncio.gather(*calls, return_exceptions=True)


def _expected_proxy_close(exc: BaseException) -> bool:
    if isinstance(exc, (WebSocketDisconnect, websockets.ConnectionClosed, asyncio.CancelledError)):
        return True
    return isinstance(exc, RuntimeError) and "websocket.send" in str(exc) and "websocket.close" in str(exc)


def build_app(
    *,
    ws_backend: str | None = None,
    model: str | None = None,
    public_realtime_url: str | None = None,
    ref_audio: str | None = None,
    profile: str = "minicpm-native",
    turn_mode: str = "manual",
    server_camera_history: bool = False,
    speech_input: bool = False,
    tool_executor: ToolExecutor | None = None,
) -> FastAPI:
    if profile not in {"minicpm-native", "qwen3-turn", "aura-ptt", "joyai-turn", "fish-realtime", "personaplex-native"}:
        raise ValueError(f"Unknown profile: {profile}")
    if turn_mode not in {"manual", "vad", "semantic_vad"}:
        raise ValueError(f"Unknown turn mode: {turn_mode}")
    if turn_mode == "semantic_vad" and profile not in {"qwen3-turn", "aura-ptt"}:
        raise ValueError("--semantic-vad requires --profile qwen3-turn or aura-ptt")
    if profile == "qwen3-turn" and ref_audio:
        raise ValueError("Qwen3 profile does not accept --ref-audio")
    if profile == "aura-ptt" and ref_audio:
        raise ValueError("AURA profile does not accept --ref-audio")
    if profile == "joyai-turn" and ref_audio:
        raise ValueError("JoyAI profile does not accept --ref-audio")
    if profile == "fish-realtime" and ref_audio:
        raise ValueError("Fish Realtime profile does not accept --ref-audio")
    if profile == "personaplex-native" and ref_audio:
        raise ValueError("PersonaPlex uses its bundled voice prompt")
    ws_backend = ws_backend or (
        "ws://127.0.0.1:8091"
        if profile in {"qwen3-turn", "fish-realtime", "personaplex-native"}
        else "ws://127.0.0.1:8099"
    )
    model = (
        model
        or {
            "minicpm-native": "openbmb/MiniCPM-o-4_5",
            "aura-ptt": "aurateam/AURA",
            "joyai-turn": "jdopensource/JoyAI-VL-Interaction-Preview",
            "qwen3-turn": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "fish-realtime": "fishaudio/realtime1-mini-thinker",
            "personaplex-native": "nvidia/personaplex-7b-v1",
        }[profile]
    )
    app = FastAPI(title="Omni Realtime Web UI")
    index_path = APP_DIR / "index.html"
    app_version_hash = hashlib.sha256()
    for asset_path in (
        STATIC_DIR / "app.js",
        STATIC_DIR / "pcm_worklet.js",
        STATIC_DIR / "playback_worklet.js",
        *sorted((STATIC_DIR / "profiles").glob("*.js")),
    ):
        app_version_hash.update(asset_path.read_bytes())
    app_version = app_version_hash.hexdigest()[:12]

    ref_audio_uri: str | None = None
    if ref_audio:
        ref_path = Path(ref_audio)
        if not ref_path.is_file():
            raise SystemExit(f"--ref-audio not found: {ref_audio}")
        encoded = base64.b64encode(ref_path.read_bytes()).decode("ascii")
        ref_audio_uri = f"data:audio/wav;base64,{encoded}"

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        config = json.dumps(
            {
                "model": model,
                "profile": profile,
                "turnMode": turn_mode,
                "serverCameraHistory": server_camera_history,
                "speechInput": speech_input,
                "realtimePath": public_realtime_url or "v1/realtime",
                "refAudio": ref_audio_uri,
                "appVersion": app_version,
            },
            ensure_ascii=True,
        ).replace("<", "\\u003c")
        html = (
            index_path.read_text(encoding="utf-8")
            .replace("__FULL_DUPLEX_CONFIG__", config)
            .replace("__FULL_DUPLEX_APP_VERSION__", app_version)
        )
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/healthz")
    def healthz() -> Response:
        return Response(content="ok", media_type="text/plain")

    @app.websocket("/v1/realtime")
    async def realtime_proxy(websocket: WebSocket) -> None:
        await websocket.accept()
        query = urlencode(websocket.query_params.multi_items())
        backend_url = _join_ws_url(ws_backend, "/v1/realtime", query)
        logger.info("Proxying Realtime WebSocket to %s", backend_url)
        try:
            async with websockets.connect(
                backend_url,
                max_size=64 * 1024 * 1024,
                proxy=None,
            ) as backend:
                tool_followups = _tool_followup_state(tool_executor)
                tasks = {
                    asyncio.create_task(_pump_client_to_backend(websocket, backend, tool_executor, tool_followups)),
                    asyncio.create_task(_pump_backend_to_client(websocket, backend, tool_executor, tool_followups)),
                }
                done, pending = await asyncio.wait(
                    tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for result in await asyncio.gather(*done, return_exceptions=True):
                    if isinstance(result, BaseException) and not _expected_proxy_close(result):
                        raise result
        except (WebSocketDisconnect, websockets.ConnectionClosed):
            return
        except (OSError, TimeoutError) as exc:
            message = (
                f"Cannot connect to realtime backend {ws_backend}. "
                "Check that vllm serve is running and --backend matches its --port. "
                "For containers or remote hosts, use the backend address reachable from the UI server."
            )
            logger.warning("%s (%s)", message, exc)
            with contextlib.suppress(Exception):
                await websocket.send_json({"type": "error", "code": "backend_unavailable", "error": message})
                await websocket.close(code=1011)
        except Exception:
            logger.exception("Realtime WebSocket proxy failed")
            with contextlib.suppress(Exception):
                await websocket.close(code=1011)
        finally:
            with contextlib.suppress(Exception):
                await websocket.close()

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def main(default_profile: str = "minicpm-native", tool_executor: ToolExecutor | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument(
        "--profile",
        choices=("minicpm-native", "qwen3-turn", "aura-ptt", "joyai-turn", "fish-realtime", "personaplex-native"),
        default=default_profile,
    )
    parser.add_argument("--ws-backend", "--backend", dest="ws_backend")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manual", dest="turn_mode", action="store_const", const="manual")
    mode.add_argument("--vad", dest="turn_mode", action="store_const", const="vad")
    mode.add_argument(
        "--semantic-vad",
        dest="turn_mode",
        action="store_const",
        const="semantic_vad",
        help="Semantic turn detection for Qwen3 or AURA (requires the Smart Turn artifact).",
    )
    parser.set_defaults(turn_mode="manual")
    parser.add_argument(
        "--server-camera-history",
        action="store_true",
        help="Keep Qwen camera items on the server. Configure server-side image count and byte capacity first.",
    )
    parser.add_argument("--speech-input", action="store_true", help="Enable JoyAI microphone input (ASR deployment).")
    parser.add_argument(
        "--public-realtime-url",
        help="Browser-visible ws:// or wss:// Realtime URL; defaults to the same-origin proxy.",
    )
    parser.add_argument("--model")
    parser.add_argument(
        "--ref-audio",
        help=(
            "Optional MiniCPM assistant voice override; when omitted, the server "
            "uses the model-bundled assets/HT_ref_audio.wav"
        ),
    )
    args = parser.parse_args()
    if args.profile != "minicpm-native" and args.ref_audio:
        parser.error("--ref-audio is only supported by minicpm-native")

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        build_app(
            ws_backend=args.ws_backend,
            model=args.model,
            public_realtime_url=args.public_realtime_url,
            ref_audio=args.ref_audio,
            profile=args.profile,
            turn_mode=args.turn_mode,
            server_camera_history=args.server_camera_history,
            speech_input=args.speech_input,
            tool_executor=tool_executor,
        ),
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
