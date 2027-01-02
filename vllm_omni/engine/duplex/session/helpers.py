# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Small reads and payload builders over one duplex session.

None of these hold state or decide anything: they answer a question about the
session, or shape one of the wire payloads its events carry. They were methods
on the runner only because that is where the session reference lived, which
made every component that needed one a reason to reach back into the runner.

Functions, not a component, because there is nothing here to own.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from vllm_omni.engine.duplex.config import DuplexPlaybackCommitPolicy
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.duplex.events import ErrorEvent, OverlapDecision, error_event
from vllm_omni.engine.duplex.plugin import payload_turn_id
from vllm_omni.protocol.duplex import base64_decoded_size

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm_omni.engine.duplex.session.context import DuplexSessionTasks
    from vllm_omni.engine.duplex.session.engine_session import DuplexCommittedInput, DuplexEngineSession


def task_is_cancelling(task: asyncio.Task[object] | None) -> bool:
    """True when *task* has a pending cancellation (Python 3.11+ ``Task.cancelling``)."""
    if task is None:
        return False
    cancelling = getattr(task, "cancelling", None)
    return bool(cancelling()) if callable(cancelling) else False


# --------------------------------------------------------------------------- #
# Questions about the session                                                 #
# --------------------------------------------------------------------------- #


def append_fence(session: DuplexEngineSession, payload: object, *, epoch: int | None = None) -> DuplexFence:
    """The fence one append is submitted under.

    A model without a resumable core request gets one stage request per turn,
    so the turn this resolves to is part of the request id. The runner names
    that id when it queues the append and the model channel names it again
    when it submits, and the two must not disagree --- otherwise the session
    binds a request id it never submitted.
    """
    turn_id = payload_turn_id(payload)
    if turn_id is None:
        turn_id = session.active_response_turn_id
    if turn_id is None:
        turn_id = session.turn_id
    epoch = session.epoch if epoch is None else epoch
    # The reply to an earlier turn can still own the response slot after the
    # user has opened a newer one (they talked over it). New input belongs to
    # the newer turn: an append fenced at the older turn would be rejected as
    # stale, and every later append with it.
    accepted = session.accepted_fence
    if accepted.session_id == session.session_id and accepted.epoch == epoch:
        turn_id = max(turn_id, accepted.turn_id)
    return DuplexFence(session.session_id, epoch=epoch, turn_id=turn_id)


def response_in_progress(session: DuplexEngineSession, tasks: DuplexSessionTasks) -> bool:
    """Whether the model still owns the turn.

    Broader than ``active_response_id``: audio already sent but not yet played
    back, and an append still in flight, both mean the turn is not free.
    """
    if session.active_response_id is not None:
        return True
    if assistant_playback_active(session):
        return True
    active_task = tasks.active_response_task
    if active_task is not None and not active_task.done():
        return True
    return tasks.has_response_bound_append_tasks()


def next_commit_allowed(
    session: DuplexEngineSession,
    tasks: DuplexSessionTasks,
    *,
    concurrent_turn_requests_released: bool,
) -> bool:
    """Whether a new commit may flush/submit now.

    Idle sessions always allow it. When ``supports_concurrent_turn_requests`` is on and
    the plugin has released the commit gate, a commit is allowed even though
    prior assistant TTS/playback still counts as ``response_in_progress``.
    Barge-in remains the abort path; this gate does not cancel anything.
    """
    if not response_in_progress(session, tasks):
        return True
    return session.capabilities.supports_concurrent_turn_requests and concurrent_turn_requests_released


def assistant_playback_active(session: DuplexEngineSession) -> bool:
    """Whether the client is still playing audio the session has sent."""
    return (
        session.config.playback_commit_policy == DuplexPlaybackCommitPolicy.ACK_ONLY.value
        and session.playback.sent_ms > session.playback.committed_ms
    )


def audio_payload_size_bytes(payload: Mapping[str, object]) -> int:
    audio = payload.get("audio") or payload.get("data")
    if isinstance(audio, memoryview):
        return audio.nbytes
    if isinstance(audio, (bytes, bytearray)):
        return len(audio)
    if not isinstance(audio, str):
        return 0
    # Measured, not decoded: by here the audio is base64 this process encoded.
    return base64_decoded_size(audio) or 0


def pcm_bytes_per_sample(fmt: object) -> int:
    """Bytes per mono sample of an engine-side PCM payload format."""
    if isinstance(fmt, str) and fmt.lower() in {"pcm16", "pcm_s16le", "s16le"}:
        return 2
    return 4  # pcm_f32le, the engine's decoded format


def pcm_sample_count(audio: object, fmt: object) -> int:
    """Mono samples in an engine-side PCM payload: the decoded bytes of a client append, or base64 text.

    The input clock counts the client's audio from this. A client append
    arrives as decoded bytes (``payload(encode_audio=False)``) and stays that
    way through the converter; internal payloads carry base64 text. Anything
    else would count nothing, so that is an error here rather than a silently
    stalled ``audio_end_ms``.
    """
    if isinstance(audio, bytes):
        return len(audio) // pcm_bytes_per_sample(fmt)
    if not isinstance(audio, str):
        raise TypeError(f"engine-side PCM payload must be bytes or base64 text, got {type(audio).__name__}")
    return audio_payload_size_bytes({"audio": audio}) // pcm_bytes_per_sample(fmt)


# --------------------------------------------------------------------------- #
# Turn transitions                                                            #
# --------------------------------------------------------------------------- #


def advance_barge_in_epoch(session: DuplexEngineSession) -> tuple[int, dict[str, int]]:
    """Start a new epoch for a barge-in, returning it with the playback it cut off."""
    old_playback = session.playback.as_dict()
    new_epoch = session.barge_in()
    session.clear_playback_cursor()
    return new_epoch, old_playback


def commit_played_response_history(
    session: DuplexEngineSession,
    response_id: str | None,
    committed_ms: int,
) -> None:
    """Truncate an interrupted response in history to what the client actually heard."""
    if not response_id or committed_ms < 0:
        return
    session.truncate_history_item(
        f"item_{response_id}",
        audio_end_ms=committed_ms,
        playback=session.playback_for_response(response_id),
    )


def commit_audio_input(
    session: DuplexEngineSession,
    *,
    realtime_item_id: object | None = None,
    transcript: object | None = None,
    turn_id: int | None = None,
) -> DuplexCommittedInput:
    clean_transcript = transcript.strip() if isinstance(transcript, str) else None
    committed = session.commit_audio_input(
        transcript=clean_transcript or None,
        turn_id=turn_id,
    )
    if isinstance(realtime_item_id, str) and realtime_item_id:
        session.register_history_item(realtime_item_id, committed.message)
    return committed


# --------------------------------------------------------------------------- #
# Payloads                                                                    #
# --------------------------------------------------------------------------- #


def barge_in_unsupported_error() -> ErrorEvent:
    return error_event("barge_in_unsupported", "Barge-in is not supported by this duplex model")


def overlap_decision_event(session: DuplexEngineSession, decision: dict[str, object]) -> OverlapDecision:
    details: dict[str, object] = {
        "type": "overlap.decision",
        "session_id": session.session_id,
        "epoch": session.epoch,
        "policy": session.config.overlap_policy,
        **decision,
    }
    action = decision.get("action")
    reason = decision.get("reason")
    return OverlapDecision(
        policy=session.config.overlap_policy,
        action=action if isinstance(action, str) else None,
        reason=reason if isinstance(reason, str) else None,
        details=details,
    )


def audio_committed_payload(
    session: DuplexEngineSession,
    *,
    committed: DuplexCommittedInput | None = None,
    realtime_item_id: object | None = None,
    transcript: object | None = None,
    submitted_payload: Mapping[str, object] | None = None,
    realtime_event_id: object | None = None,
    input_event_id: object | None = None,
) -> dict[str, object]:
    message = committed.message if committed is not None else None
    if not isinstance(message, dict):
        input_audio_part: dict[str, object] = {
            "type": "audio_url",
            "audio_url": {"url": "native-duplex:input-audio"},
        }
        if isinstance(transcript, str) and transcript:
            input_audio_part["transcript"] = transcript
        message = {"role": "user", "content": [input_audio_part]}
    payload: dict[str, object] = {
        "type": "input.committed",
        "session_id": session.session_id,
        "turn_id": committed.turn_id if committed is not None else session.turn_id,
        "epoch": committed.epoch if committed is not None else session.epoch,
        "history_len": len(session.history),
        "native_audio": True,
        "message": message,
    }
    if isinstance(transcript, str) and transcript:
        payload["transcript"] = transcript
    if isinstance(realtime_item_id, str) and realtime_item_id:
        payload["realtime_item_id"] = realtime_item_id
        if (
            session.capabilities.supports_input_processing_ack
            and submitted_payload is not None
            and submitted_payload.get("realtime_item_id") == realtime_item_id
        ):
            payload["processing_required"] = True
    if isinstance(realtime_event_id, str) and realtime_event_id:
        payload["realtime_event_id"] = realtime_event_id
    if isinstance(input_event_id, str) and input_event_id:
        payload["input_event_id"] = input_event_id
    return payload
