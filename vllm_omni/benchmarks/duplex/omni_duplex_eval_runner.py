# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Single-sample duplex generation.

Model-native duplex models (MiniCPM-o) hear the whole clip and are committed
once at the end. Turn-based models (Qwen3-Omni) run with ``server_vad`` turn
detection: the server cuts the question audio into turns, and the runner waits
for observed speech/responses to settle instead of committing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import anyio
import pybase64 as base64
from vllm.logger import init_logger
from websockets.exceptions import ConnectionClosed

from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DuplexSample
from vllm_omni.benchmarks.duplex_session_inputs import (
    FRAME_TRANSPORT_IMAGE_ITEMS,
    SERVER_VAD_FRAME_MS,
    SERVER_VAD_TAIL_S,
    TURN_DETECTION_MODES,
    TURN_DETECTION_NONE,
    TURN_DETECTION_SERVER_VAD,
    ImageItemWindow,
    select_frame_transport,
    server_turns_pending,
    session_turn_detection,
    turn_activity_count,
)

if TYPE_CHECKING:
    from vllm_omni.benchmarks.duplex_session_metrics import ReplayEvents
    from vllm_omni.clients.realtime import RealtimeDuplexClient, RealtimeEventCollector

from .omni_duplex_eval_clock import extract_timed_chunks, extract_timed_sentences, has_response_chunks
from .omni_duplex_eval_media import (
    iter_av_units,
    iter_jpegs,
    materialize_media,
    mix_pcm16,
    read_audio_pcm16,
    read_soundtrack_pcm16,
    video_duration,
)
from .playout import Playout

#: MiniCPM-o's native duplex system prompt, the historical default.
DEFAULT_INSTRUCTIONS = "Streaming Omni Conversation."
#: Session audio: the instruction alone, or the instruction over the clip's own audio track.
MIX_QUESTION = "question"
MIX_SOUNDTRACK = "soundtrack"
MIX_MODES = (MIX_QUESTION, MIX_SOUNDTRACK)
logger = init_logger(__name__)

#: Session endpoints: ``/v1/realtime`` duplex, or OpenAI Live ``/v1/live/sessions``.
BACKEND_REALTIME = "openai-realtime-duplex"
BACKEND_LIVE = "openai-live"
BACKENDS = (BACKEND_REALTIME, BACKEND_LIVE)

_SERVER_TURN_SETTLE_S = 2.0
_COMPLETION_SETTLE_S = 2.0
# A Live session has no end-of-response event and MiniCPM-o emits nothing while
# it listens, so output counts as drained after this much server silence.
_LIVE_SETTLE_S = 5.0
# One-shot capability probe: a hung server must not stall the run before its
# per-request timeout applies.
_LIVE_MODELS_TIMEOUT_S = 10.0
#: Slack over the input duration when bounding a drain: the reply can
#: legitimately outlast the clip (a 37 s soundtrack can answer for close to a minute).
_DRAIN_SLACK_S = 120.0
# Bound the closing playback ack: it rides the session socket, so a stuck write
# must not hold the sample open until the benchmark's per-request timeout.
_FINAL_ACK_TIMEOUT_S = 20.0
# Same bound for the closing write path: the send itself has no deadline, so
# this one has to cover the send too (see ``_close_duplex_session``).
_FINAL_CLOSE_TIMEOUT_S = 20.0
_ADMISSION_RETRY_WINDOW_S = 120.0
# Optional session.stats fetch: the deadline covers the send as well as the reply.
_SESSION_STATS_TIMEOUT_S = 5.0
# After the first snapshot confirms queued audio, allow accepted input to finish
# behind playback. A silent stats endpoint gets only the ordinary first read.
_QUEUED_AUDIO_STATS_TIMEOUT_S = 45.0
# How long a cancelled close may take to unwind before the transport goes down.
_FORCE_CLOSE_GRACE_S = 5.0
# Bound the commit write: it rides the session socket like the close, so a
# server that stopped reading must not hold the sample open until the
# benchmark's per-request timeout — the padding then still starts.
_FINAL_COMMIT_TIMEOUT_S = 20.0
_RECEIPT_STALL_S = 2.0
# Slack over the clip's own duration when bounding the input: paced realtime
# streaming and the encode of every frame must fit; anything longer is a
# stalled write on the session socket.
_INPUT_SLACK_S = 120.0
# Events that can still open or extend a response after the commit. Playback
# acknowledgements are omitted: the runner sends one every 250 ms for any
# response that produced audio, and the server echoes each one, so counting
# them would keep this window from ever elapsing.
_COMPLETION_ACTIVITY = frozenset(
    {
        "input_audio_buffer.committed",
        "duplex.input.processed",
        "response.created",
        "response.done",
        "response.listen",
        "response.output_audio.delta",
        "response.output_audio_transcript.delta",
        "response.output_text.delta",
        "response.text.delta",
    }
)
# Padding produces one listen per unit, so counting every listen would keep
# resetting the quiet window. A delayed listen may also belong to pre-commit
# input: it cannot identify consumption of the committed unit. Servers that
# advertise processing_required provide an item-correlated input.processed
# event instead; that event does reset the quiet window.
_DRAIN_ACTIVITY = _COMPLETION_ACTIVITY - {"response.listen"}


@dataclass(frozen=True)
class GenerateSampleResult:
    """Timed-sentence path plus duplex metrics for one generate sample."""

    output: Path
    request_metrics: list[dict[str, object]] = field(default_factory=list)
    session_metrics: dict[str, object] = field(default_factory=dict)
    timed_sentences: list[dict[str, object]] = field(default_factory=list)
    timed_chunks: list[dict[str, object]] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
    diagnostics: dict[str, object] = field(default_factory=dict)
    output_tokens: int = 0
    audio_bytes: int = 0
    audio_sample_rate: int = 24_000
    error: str = ""
    generated: bool = True
    playout: Playout | None = field(default=None, repr=False)


@dataclass(frozen=True)
class PreparedReferenceAudio:
    data_url: str = field(repr=False)
    sha256: str

    @classmethod
    def from_path(cls, path: str | Path) -> PreparedReferenceAudio:
        value = Path(path).expanduser().read_bytes()
        return cls(
            "data:audio/wav;base64," + base64.b64encode(value).decode("ascii"), hashlib.sha256(value).hexdigest()
        )


@dataclass(frozen=True)
class PreparedSample:
    """Decoded input, reusable across readiness, warmup and measured sessions."""

    pcm: bytes = field(repr=False)
    frames: tuple[tuple[float, bytes], ...] = field(repr=False)
    duration: float
    ref_audio: str | None = field(repr=False)
    ref_audio_sha256: str | None
    mix: str = MIX_QUESTION
    capture_playout: bool = False


def prepare_sample(
    sample: DuplexSample,
    *,
    media_dir: Path,
    ref_audio: str | Path | PreparedReferenceAudio | None,
    fps: float,
    mix: str = MIX_QUESTION,
) -> PreparedSample:
    if mix not in MIX_MODES:
        raise ValueError(f"mix must be one of {MIX_MODES}")
    audio_path = materialize_media(sample.question_audio, media_dir, f"{sample.id}_question", ".wav")
    video_path = materialize_media(sample.video, media_dir, sample.id, ".mp4")
    duration = sample.video_duration or video_duration(video_path)
    reference = ref_audio
    if isinstance(reference, str | Path):
        reference = PreparedReferenceAudio.from_path(reference)
    pcm = read_audio_pcm16(audio_path)
    if mix == MIX_SOUNDTRACK:
        # The dataset's question audio is padded to the clip length so it can
        # be overlaid on the clip's own audio at the original timestamps.
        pcm = mix_pcm16(pcm, read_soundtrack_pcm16(video_path))
    return PreparedSample(
        pcm=pcm,
        frames=tuple(iter_jpegs(video_path, fps=fps, duration=duration)),
        duration=duration,
        ref_audio=reference.data_url if reference is not None else None,
        ref_audio_sha256=reference.sha256 if reference is not None else None,
        mix=mix,
    )


def _cached_response_mix(output: Path) -> str:
    """Return the mix recorded for an existing sample; missing metadata is ``question``."""
    meta_path = output.with_name(output.stem + ".meta.json")
    if not meta_path.exists():
        return MIX_QUESTION
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read mix from {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"cannot read mix from {meta_path}: metadata must be a JSON object")
    mix = meta.get("mix", MIX_QUESTION)
    if mix not in MIX_MODES:
        raise ValueError(f"{meta_path} records unsupported mix={mix!r}")
    return str(mix)


def _cached_response_backend(output: Path) -> str:
    """Return the backend recorded for an existing sample; missing metadata is Realtime."""
    meta_path = output.with_name(output.stem + ".meta.json")
    if not meta_path.exists():
        return BACKEND_REALTIME
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read backend from {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"cannot read backend from {meta_path}: metadata must be a JSON object")
    backend = meta.get("backend", BACKEND_REALTIME)
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError(f"{meta_path} records unsupported backend={backend!r}")
    return str(backend)


def _cached_response_has_chunks(output: Path) -> bool:
    """Whether a cached response can be scored by chunk time.

    A bare sentence list has no per-chunk ``current_time``. Reusing it for a
    proactive-reminder sample would score it by sentence start while newly
    written files in the same directory are scored by chunk time.
    """
    try:
        raw = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read response {output}: {exc}") from exc
    return has_response_chunks(raw)


def write_sample_result(result: GenerateSampleResult) -> None:
    """Publish the judge input (RTD reads sentences, PR reads chunks); serving calls this after timing."""
    output = result.output
    output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = output.with_name(output.stem + ".meta.json")
    # Publish the judge-visible JSON last. A failed write cannot leave a partial
    # response that the evaluator would mistake for a complete sample.
    metadata = dict(result.metadata)
    if result.diagnostics:
        metadata["diagnostics"] = result.diagnostics
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary = output.with_suffix(".json.part")
    try:
        response = {"sentences": result.timed_sentences, "chunks": result.timed_chunks}
        temporary.write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def write_failed_sample_diagnostics(result: GenerateSampleResult) -> Path:
    """Publish a failed session's control-state trace outside judge input paths."""
    output = result.output
    diagnostics = output.parent.parent / "failed_sessions" / output.parent.name / f"{output.stem}.json"
    diagnostics.parent.mkdir(parents=True, exist_ok=True)
    temporary = diagnostics.with_suffix(".json.part")
    try:
        payload = {
            "error": result.error,
            "metadata": result.metadata,
            "diagnostics": result.diagnostics,
            "timed_sentence_count": len(result.timed_sentences),
            "timed_chunk_count": len(result.timed_chunks),
        }
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(diagnostics)
    finally:
        temporary.unlink(missing_ok=True)
    return diagnostics


def _with_sample_identity(payload: dict[str, object], sample: DuplexSample) -> dict[str, object]:
    return {"sample_id": sample.id, "split": sample.split, **payload}


def _session_stats_diagnostics(stats: object) -> dict[str, object]:
    """Keep timing evidence from the existing snapshot, excluding content/configuration."""
    if not isinstance(stats, dict):
        return {}
    result: dict[str, object] = {
        key: stats[key] for key in ("dropped_turns", "dropped_spans") if type(stats.get(key)) is int
    }
    stages = stats.get("stages")
    if isinstance(stages, list):
        result["stages"] = [
            {"stage_id": stage["stage_id"]}
            for stage in stages
            if isinstance(stage, dict) and type(stage.get("stage_id")) is int
        ]
    turns = stats.get("turns")
    if not isinstance(turns, list):
        return result
    retained_turns = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        retained: dict[str, object] = {
            key: turn[key] for key in ("epoch", "turn_id", "late_spans") if type(turn.get(key)) is int
        }
        if type(turn.get("final")) is bool:
            retained["final"] = turn["final"]
        status = turn.get("status")
        if isinstance(status, str) and status in {"open", "done", "cancelled", "listen"}:
            retained["status"] = status
        response_ids = turn.get("response_ids")
        if isinstance(response_ids, list):
            retained["response_ids"] = [value for value in response_ids if isinstance(value, str)]
        chunks = turn.get("chunks")
        retained_chunks = []
        for chunk in chunks if isinstance(chunks, list) else ():
            if not isinstance(chunk, dict):
                continue
            item: dict[str, object] = {
                key: chunk[key] for key in ("seq", "turn_seq", "submitted_ns") if type(chunk.get(key)) is int
            }
            if chunk.get("done_ns") is None or type(chunk.get("done_ns")) is int:
                item["done_ns"] = chunk.get("done_ns")
            item.update({key: chunk[key] for key in ("complete", "truncated") if type(chunk.get(key)) is bool})
            work = chunk.get("stage_work")
            retained_work = []
            for stage in work if isinstance(work, list) else ():
                if not isinstance(stage, dict) or type(stage.get("stage_id")) is not int:
                    continue
                spans = stage.get("spans")
                retained_work.append(
                    {
                        "stage_id": stage["stage_id"],
                        "spans": [
                            list(span)
                            for span in spans
                            if isinstance(span, list) and len(span) == 2 and all(type(value) is int for value in span)
                        ]
                        if isinstance(spans, list)
                        else [],
                    }
                )
            item["stage_work"] = retained_work
            retained_chunks.append(item)
        retained["chunks"] = retained_chunks
        audio = turn.get("audio")
        retained_audio = []
        for piece in audio if isinstance(audio, list) else ():
            if not isinstance(piece, dict):
                continue
            emitted = piece.get("emitted_ns")
            duration = piece.get("duration_ms")
            response_id = piece.get("response_id")
            if type(emitted) is int and (type(duration) is int or type(duration) is float and math.isfinite(duration)):
                item = {"emitted_ns": emitted, "duration_ms": duration}
                if response_id is None or isinstance(response_id, str):
                    item["response_id"] = response_id
                retained_audio.append(item)
        retained["audio"] = retained_audio
        retained_turns.append(retained)
    result["turns"] = retained_turns
    return result


def _event_error_code(event: dict[str, object]) -> str | None:
    error = event.get("error")
    code = error.get("code") if isinstance(error, dict) else event.get("code")
    return code if isinstance(code, str) else None


def _event_related_ids(event: dict[str, object]) -> tuple[str, ...]:
    ids: list[str] = []
    for key in ("related_event_id", "event_id"):
        value = event.get(key)
        if isinstance(value, str) and value:
            ids.append(value)
    error = event.get("error")
    if isinstance(error, dict):
        for key in ("event_id", "related_event_id"):
            value = error.get(key)
            if isinstance(value, str) and value:
                ids.append(value)
    return tuple(ids)


def _correlates_to_request(event: dict[str, object], request_event_id: str | None) -> bool:
    return bool(request_event_id) and request_event_id in _event_related_ids(event)


def _session_capabilities(client: RealtimeDuplexClient) -> dict[str, object]:
    for event in client.events.events:
        session = event.get("session") if event.get("type") == "session.created" else None
        if isinstance(session, dict) and isinstance(session.get("capabilities"), dict):
            return session["capabilities"]
    return {}


def _response_metadata(event: dict[str, object]) -> dict[str, object]:
    response = event.get("response")
    metadata = response.get("metadata") if isinstance(response, dict) else event.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _is_model_listen_decision(event: dict[str, object]) -> bool:
    metadata = _response_metadata(event)
    return metadata.get("buffering") is not True and metadata.get("model_listen") is True


def _event_response_id(event: dict[str, object]) -> str | None:
    response_id = event.get("response_id")
    if isinstance(response_id, str):
        return response_id
    response = event.get("response")
    if isinstance(response, dict):
        nested = response.get("id")
        if isinstance(nested, str):
            return nested
    return None


def _response_status(event: dict[str, object]) -> str | None:
    response = event.get("response")
    if isinstance(response, dict) and isinstance(response.get("status"), str):
        return str(response["status"])
    status = event.get("status")
    return status if isinstance(status, str) else None


def _completion_activity(
    events: list[dict[str, object]],
    start: int,
    activity_types: frozenset[str] = _COMPLETION_ACTIVITY,
) -> int:
    return sum(event.get("type") in activity_types for event in events[start:])


def _completion_trace(
    collector: RealtimeEventCollector,
    start: int,
    *,
    server_turns: bool,
    timeout_decisions: dict[str, object] | None = None,
) -> dict[str, object]:
    """Return a compact state trace for a drain timeout."""
    events = collector.events
    committed_at = next(
        (index for index in range(start, len(events)) if events[index].get("type") == "input_audio_buffer.committed"),
        None,
    )
    created_before: set[str] = set()
    finished_before: set[str] = set()
    finished: set[str] = set()
    created_after: set[str] = set()
    state_events: list[dict[str, object]] = []
    event_type_counts: dict[str, int] = {}
    for index, event in enumerate(events):
        event_type = event.get("type")
        response_id = _event_response_id(event)
        if event_type == "response.done" and response_id is not None:
            finished.add(response_id)
        if committed_at is not None and index < committed_at:
            if event_type == "response.created" and response_id is not None:
                created_before.add(response_id)
            elif event_type == "response.done" and response_id is not None:
                finished_before.add(response_id)
        elif (
            committed_at is not None
            and index > committed_at
            and event_type == "response.created"
            and response_id is not None
        ):
            created_after.add(response_id)
        if index < start or not isinstance(event_type, str):
            continue
        if (
            event_type == "error"
            or event_type in _COMPLETION_ACTIVITY
            or (server_turns and event_type.startswith(("input_audio_buffer.", "response.")))
        ):
            event_type_counts[event_type] = event_type_counts.get(event_type, 0) + 1
        if event_type not in {
            "error",
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "duplex.input.processed",
            "response.created",
            "response.done",
            "response.listen",
        }:
            continue
        row: dict[str, object] = {"type": event_type}
        if event_type == "error":
            row["error_code"] = _event_error_code(event)
        if event_type in {"input_audio_buffer.committed", "duplex.input.processed"}:
            details = event.get("event")
            if isinstance(details, dict):
                for key in ("epoch", "item_id", "processing_required", "model_listen", "model_turn_id", "response_id"):
                    if key in details:
                        row[key] = details[key]
        if (
            event_type.startswith("input_audio_buffer.") or event_type == "duplex.input.processed"
        ) and "item_id" in event:
            row["item_id"] = event["item_id"]
        if response_id is not None:
            row["response_id"] = response_id
        status = _response_status(event)
        if status is not None:
            row["response_status"] = status
        if event_type == "response.listen":
            metadata = _response_metadata(event)
            if metadata:
                row["model_listen"] = metadata.get("model_listen")
                row["buffering"] = metadata.get("buffering")
        state_events.append(row)
    known_response_ids = sorted(set(collector.response_ids))
    unfinished = sorted(set(known_response_ids) - finished)
    if timeout_decisions is not None:
        last_error = next((row["error_code"] for row in reversed(state_events) if row["type"] == "error"), None)
        model_error_index = collector.last_unanswered_model_error
        model_error = _event_error_code(events[model_error_index]) if model_error_index >= 0 else None
        logger.warning(
            "duplex drain timeout state: %s",
            json.dumps(
                {
                    **timeout_decisions,
                    "unfinished_response_count": len(unfinished),
                    "unfinished_response_ids": [item[:48] for item in unfinished[:3]],
                    "last_error_code": last_error[:80] if isinstance(last_error, str) else None,
                    "last_unanswered_model_error_code": model_error[:80] if model_error else None,
                    "recent_event_types": [row["type"] for row in state_events[-5:]],
                }
            ),
        )
    return {
        **(timeout_decisions or {}),
        "committed_observed": committed_at is not None,
        "open_response_ids_at_commit": sorted(created_before - finished_before),
        "created_response_ids_after_commit": sorted(created_after),
        "response_ids": known_response_ids,
        "unfinished_response_ids": unfinished,
        "completion_event_type_counts": event_type_counts,
        "completion_state_events": state_events,
    }


def _processed_commit_finished(
    events: list[dict[str, object]],
    committed_at: int,
    item_id: object,
    epoch: object,
    *,
    last_unanswered_error: int,
    settled_silence_is_terminal: bool,
) -> bool:
    """Wait for the committed unit and, if it spoke, its downstream response."""
    if not isinstance(item_id, str) or not item_id:
        raise ValueError("processing_required commit is missing its item_id")
    created: dict[str, object] = {}
    open_responses: set[str] = set()
    created_after: set[str] = set()
    processed = None
    decision_from = committed_at
    failed_response = False
    reply_finished = False
    for index, event in enumerate(events):
        kind = event.get("type")
        if kind == "response.created":
            response_id = _event_response_id(event)
            if response_id is not None:
                open_responses.add(response_id)
                native = _response_metadata(event).get("duplex_event")
                if isinstance(native, dict) and native.get("epoch") == epoch:
                    created[response_id] = native.get("model_turn_id")
                if index > committed_at:
                    created_after.add(response_id)
        elif kind == "duplex.input.processed" and index > committed_at and processed is None:
            details = event.get("event")
            if isinstance(details, dict) and details.get("item_id") == item_id and details.get("epoch") == epoch:
                processed = details
                decision_from = index
        elif kind == "response.listen" and processed is not None and processed.get("response_id") is None:
            metadata = _response_metadata(event)
            runtime = metadata.get("vllm_omni")
            if (
                metadata.get("reason") in ("model_turn_completed_without_output", "continuation_limit")
                and _event_response_id(event) is None
                and metadata.get("epoch") == epoch
                and isinstance(runtime, dict)
                and processed.get("model_turn_id") is not None
                and runtime.get("model_turn_id") == processed["model_turn_id"]
            ):
                reply_finished = True
        elif kind == "response.done":
            response_id = _event_response_id(event)
            status = _response_status(event)
            if status == "failed" and index > committed_at:
                failed_response = True
            if response_id is None:
                continue
            open_responses.discard(response_id)
            if processed is not None and status != "cancelled":
                turn = processed.get("model_turn_id")
                bound_id = processed.get("response_id")
                if bound_id is not None:
                    reply_finished |= response_id == bound_id
                elif turn is not None:
                    reply_finished |= created.get(response_id) == turn
                else:
                    # Older processing acknowledgements do not identify a model turn.
                    reply_finished |= response_id in created_after
    if open_responses:
        return False
    if settled_silence_is_terminal and last_unanswered_error > decision_from:
        return True
    if processed is None:
        return settled_silence_is_terminal and failed_response
    return processed.get("model_listen") is True or reply_finished


def _residual_unit_decided(
    events: list[dict[str, object]],
    start: int,
    *,
    settled_silence_is_terminal: bool = False,
    last_unanswered_error: int = -1,
) -> bool:
    """Whether the unit flushed by the commit has decided.

    A processing_required commit must receive an item- and epoch-matched
    input.processed event. Earlier listens or replies can belong to queued
    input, even when they reach the client after the commit acknowledgement.
    Deferred commits and legacy servers use the event-order fallback below.

    A response created before ``input_audio_buffer.committed`` is the in-flight
    reply. Ending it normally promotes the residual unit, so that ``response.done``
    is not the decision; the residual then emits ``response.listen`` or opens a
    new response. A ``cancelled`` ending is not a decision either: MiniCPM-o
    barge-in cancels the open turn and the same input can still open the residual
    response after the quiet window. Only the full drain-timeout fallback may
    opt into treating a finished in-flight response followed by settled silence
    as terminal. A ``failed`` ending is terminal immediately. The server does
    not promote another unit after a failure, and a failed response created
    after the commit is itself the residual; the sample is already unsuccessful.
    """
    committed_at = next(
        (index for index in range(start, len(events)) if events[index].get("type") == "input_audio_buffer.committed"),
        None,
    )
    if committed_at is None:
        return False
    committed = events[committed_at]
    commit_details = committed.get("event")
    if isinstance(commit_details, dict) and commit_details.get("processing_required") is True:
        return _processed_commit_finished(
            events,
            committed_at,
            committed.get("item_id"),
            commit_details.get("epoch"),
            last_unanswered_error=last_unanswered_error,
            settled_silence_is_terminal=settled_silence_is_terminal,
        )
    created: set[str] = set()
    finished: set[str] = set()
    for event in events[:committed_at]:
        event_type = event.get("type")
        response_id = _event_response_id(event) if event_type in {"response.created", "response.done"} else None
        if response_id is None:
            continue
        if event_type == "response.created":
            created.add(response_id)
        else:
            finished.add(response_id)
    open_at_commit = created - finished
    created_after: set[str] = set()
    finished_open: set[str] = set()
    cancelled_open = False
    cancelled_after: set[str] = set()
    failed_open = False
    promotes_residual = False
    for event in events[committed_at + 1 :]:
        event_type = event.get("type")
        if event_type == "response.created":
            response_id = _event_response_id(event)
            if response_id is not None:
                created_after.add(response_id)
            continue
        if event_type == "response.done":
            response_id = _event_response_id(event)
            status = _response_status(event)
            if response_id in open_at_commit:
                finished_open.add(response_id)
                if status == "cancelled":
                    cancelled_open = True
                elif status == "failed":
                    failed_open = True
                else:
                    # A missing status is a normal completion and does promote.
                    promotes_residual = True
                continue
            # The residual response itself failed. A cancellation can still be
            # followed by the response the barge-in opens.
            if response_id in created_after:
                if status == "cancelled":
                    cancelled_after.add(response_id)
                else:
                    return True
            continue
        if event_type == "response.listen" and finished_open >= open_at_commit and _is_model_listen_decision(event):
            return True
    if settled_silence_is_terminal:
        # A data-plane error has no input ID. A deferred or legacy commit can
        # still produce a reply after another unit fails and the socket goes quiet.
        if last_unanswered_error > committed_at:
            return True
        if created_after and cancelled_after >= created_after:
            return True
        if bool(open_at_commit) and finished_open >= open_at_commit and not created_after:
            return True
    return (
        bool(open_at_commit)
        and finished_open >= open_at_commit
        and failed_open
        and not cancelled_open
        and not promotes_residual
        and not created_after
    )


def _consume_task_exception(task: asyncio.Task) -> None:
    """Retrieve a task failure nobody awaits, so asyncio does not warn about it."""
    if not task.cancelled():
        task.exception()


async def _force_close_transport(client: RealtimeDuplexClient) -> None:
    """Tear the WebSocket down underneath a session whose writes are stuck.

    A stuck write cannot answer a close handshake, and the client's own exit
    path awaits one: waiting for it would cost the sample both its result and
    its artifacts. Aborting the transport closes the connection without the
    peer's cooperation, which is what lets the (bounded) close afterwards
    return.
    """
    ws = getattr(client, "_ws", None)
    if ws is None:
        # A renamed attribute would make this a silent no-op and hand the exit
        # path its unbounded handshake wait back.
        logger.warning("DuplexEval: no realtime transport to abort on %s", type(client).__name__)
        return
    transport = getattr(ws, "transport", None)
    if transport is None:
        logger.warning("DuplexEval: realtime transport has no abortable handle on %s", type(ws).__name__)
    else:
        transport.abort()
    try:
        await asyncio.wait_for(ws.close(), timeout=_FORCE_CLOSE_GRACE_S)
    except Exception as exc:  # noqa: BLE001 - a dead socket can raise anything
        logger.warning("DuplexEval: closed the realtime transport without a handshake: %s", exc)


async def _discard_close_attempt(task: asyncio.Task, client: RealtimeDuplexClient) -> None:
    """Cancel a close that is not coming back and tear its transport down."""
    task.cancel()
    _, pending = await asyncio.wait({task}, timeout=_FORCE_CLOSE_GRACE_S)
    logger.warning(
        "DuplexEval: the session close %s; tearing the transport down",
        "ignored cancellation" if pending else "was cancelled",
    )
    # Even a close that noticed the cancellation leaves a socket whose write is
    # stuck: the client's exit path would await the handshake on it. The session
    # is over either way, so take the connection down here.
    await _force_close_transport(client)


async def _bounded_ack_join(task: asyncio.Task) -> None:
    """Join a cancelled periodic playback ack without waiting on it forever.

    A stuck playback-ack write can swallow its first cancellation, and the
    ``await ack_task`` cleanup would then park the sample on the same socket
    the close path already learned to abandon.
    """
    _, pending = await asyncio.wait({task}, timeout=_FORCE_CLOSE_GRACE_S)
    if pending:
        task.add_done_callback(_consume_task_exception)
        logger.warning("DuplexEval: the periodic playback ack ignored cancellation")
    elif not task.cancelled():
        error = task.exception()
        if error is not None:
            raise error


async def _close_duplex_session(client: RealtimeDuplexClient, *, timeout_s: float = _FINAL_CLOSE_TIMEOUT_S) -> None:
    """Close the session within one deadline, the closing write included.

    :meth:`RealtimeDuplexClient.close_session` awaits an unbounded
    ``send({"type": "session.close"})`` before its own timeout starts, so the
    write that already stalled the playback ack stalls here as well. Running it
    as a task puts the deadline over the whole path and lets a stuck write be
    torn down instead of waited on: the sample then still returns a result and
    writes its artifacts, and an outer cancellation does not wait indefinitely
    for the close to unwind either.
    """
    task = asyncio.ensure_future(client.close_session(timeout_s=timeout_s))
    task.add_done_callback(_consume_task_exception)
    try:
        # The inner deadline only starts after the close send returns, so the
        # outer bound has to leave it room: at the same value the outer timer
        # always fires first and force-aborts a close that would still have
        # received ``session.closed`` within its own deadline.
        await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s + _FORCE_CLOSE_GRACE_S)
        return
    except TimeoutError:
        pass
    except BaseException:
        # Cancelled from outside: still leave no socket the exit path would wait on.
        await _discard_close_attempt(task, client)
        raise
    await _discard_close_attempt(task, client)
    raise TimeoutError(f"Timed out closing the duplex session after {timeout_s:g}s")


def _drain_timeout_s(prepared_duration: float) -> float:
    return max(20.0, prepared_duration + _DRAIN_SLACK_S)


def _has_pending_audio(stats: dict) -> bool:
    turns = stats.get("turns")
    if not isinstance(turns, list):
        return False
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("status") != "done" or turn.get("final") is not False:
            continue
        ids = turn.get("response_ids")
        if not isinstance(ids, list) or not any(isinstance(i, str) and i for i in ids):
            continue
        chunks = turn.get("chunks", [])
        if not isinstance(chunks, list) or (chunks and not any(isinstance(chunk, dict) for chunk in chunks)):
            continue
        if not any(isinstance(chunk, dict) and chunk.get("truncated") for chunk in chunks):
            return True
    return False


async def _collect_turn_stats(
    client, request_ids: set[str], *, wait_for_work: bool, request_deadline: float | None = None
) -> dict | None:
    """Keep the last available snapshot if queued audio outlives the stats budget."""
    deadline = time.monotonic() + (_QUEUED_AUDIO_STATS_TIMEOUT_S if wait_for_work else _SESSION_STATS_TIMEOUT_S)
    if request_deadline is not None:
        # Reserve the close handshake, cancellation join and forced transport close.
        deadline = min(deadline, request_deadline - _FINAL_CLOSE_TIMEOUT_S - 3 * _FORCE_CLOSE_GRACE_S)
    snapshot = None
    delay = 0.25
    while (remaining := deadline - time.monotonic()) > 0:
        event_id = f"evt_{uuid4().hex}"
        request_ids.add(event_id)
        send_timeout = min(remaining, _SESSION_STATS_TIMEOUT_S)
        try:
            result = await client.get_session_stats(
                timeout_s=send_timeout if snapshot is None else remaining,
                send_timeout_s=send_timeout,
                event_id=event_id,
            )
        except (TimeoutError, ConnectionError) as exc:
            logger.warning("Omni-DuplexEval session stats unavailable: %s", exc)
            break
        if not isinstance(result, dict) or not result:
            break
        snapshot = result
        if not wait_for_work or not _has_pending_audio(result):
            break
        await asyncio.sleep(min(delay, max(0, deadline - time.monotonic())))
        delay = min(2.0, 2 * delay)
    return snapshot


async def _pad_silence_until_stopped(
    client, period_ms: int, stop: asyncio.Event, *, clip_units: int | None = None
) -> None:
    """Drive the server after EOF. Listen acknowledgements do not reset the drain quiet window."""
    period_ms = max(20, int(period_ms or 0))
    period_us = period_ms * 1000
    padded = 0
    last_completed_us = 0
    last_progress = time.monotonic()
    probe_after_us: int | None = None
    while not stop.is_set():
        try:
            if clip_units is not None:
                completed_us = next(
                    (
                        event["audio_end_us"]
                        for event in reversed(client.events.events)
                        if event.get("type") == "input_audio_buffer.unit_done"
                        and isinstance(event.get("audio_end_us"), int)
                        and not isinstance(event["audio_end_us"], bool)
                    ),
                    0,
                )
                completed_units = (completed_us + period_us - 1) // period_us
                now = time.monotonic()
                if completed_us > last_completed_us:
                    last_completed_us = completed_us
                    last_progress = now
                if padded >= 2 and completed_units < clip_units + padded - 1:
                    probe_advanced = probe_after_us is not None and completed_us > probe_after_us
                    if not probe_advanced and now - last_progress < _RECEIPT_STALL_S:
                        try:
                            await asyncio.wait_for(stop.wait(), timeout=0.05)
                        except TimeoutError:
                            continue
                        return
                    if probe_after_us is None:
                        logger.warning(
                            "Duplex drain stalled at %d us of receipts after %d sent periods; probing with silence",
                            completed_us,
                            clip_units + padded,
                        )
                    probe_after_us = completed_us
                    last_progress = now
                else:
                    probe_after_us = None
            await client.append_silence(period_ms)
            padded += 1
        except (ConnectionClosed, OSError):
            # A dead transport ends the padding; anything else (a coding
            # error, a cancelled write) must surface instead of ending it
            # silently the way a swallowed ``AttributeError`` did.
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=period_ms / 1000)
        except TimeoutError:
            continue


async def _commit_clip_then_pad(
    client, period_ms: int, stop: asyncio.Event, *, clip_units: int | None = None
) -> tuple[asyncio.Task[None], str | None]:
    """Commit the clip, then keep the session stepping while it drains.

    Padding must not start before the commit: an extra unit in the pre-commit
    buffer would change the residual unit the commit is shaped to flush. The
    commit write rides the session socket, so it is bounded like the close: a
    server that stopped reading costs a recorded ``commit_timeout``, not the
    whole sample. The stalled write stays queued ahead of the padding on the
    same socket, so the wire order the residual unit depends on survives; the
    padding then still starts, so a reply that only needed stepping can drain.
    """
    commit_timeout: str | None = None
    commit = asyncio.ensure_future(client.commit())
    commit.add_done_callback(_consume_task_exception)
    try:
        await asyncio.wait_for(asyncio.shield(commit), timeout=_FINAL_COMMIT_TIMEOUT_S)
    except TimeoutError as exc:
        commit_timeout = str(exc) or "input commit timed out"
    return asyncio.create_task(
        _pad_silence_until_stopped(client, period_ms, stop, clip_units=clip_units)
    ), commit_timeout


@dataclass
class ReplayDrainResult:
    """Input finalization and response completion reported by a replay session."""

    response_done: bool = False
    input_committed: bool = False
    commit_timeout: str | None = None
    drain_timeout: str | None = None
    drain_timeout_state: dict[str, object] | None = None


class DuplexReplaySession(Protocol):
    """Session operations used by the shared dataset replay and metric collector.

    Implementations expose normalized events with their original client receive
    timestamps and keep input finalization and wire-specific control local.
    The runner owns workload framing (turn mode, VAD frame size and tail
    silence) so adapters replay identical clips. Native unit receipts, input
    clock and playout capture require the default Realtime transport.
    """

    @property
    def events(self) -> ReplayEvents: ...

    @property
    def frame_transport(self) -> str: ...

    @property
    def supports_session_stats(self) -> bool: ...

    async def configure(
        self,
        model: str,
        *,
        ref_audio: str | None,
        instructions: str | None,
        extra_body: dict[str, object] | None,
        turn_detection: str,
    ) -> None: ...

    def prepare_input(self, pcm: bytes, frames: tuple[tuple[float, bytes], ...]) -> bytes: ...

    async def stream_input(
        self,
        pcm: bytes,
        frames: tuple[tuple[float, bytes], ...],
        *,
        sample_id: str,
        unit_ms: int,
        realtime: bool,
    ) -> None: ...

    async def finish_input(self, *, timeout_s: float) -> ReplayDrainResult: ...

    async def acknowledge_playback(self) -> None: ...

    async def get_session_stats(
        self, *, timeout_s: float, send_timeout_s: float, event_id: str
    ) -> dict[str, object]: ...

    async def close(self, *, timeout_s: float) -> None: ...


ReplaySessionFactory = Callable[[str, str, dict[str, str] | None], AbstractAsyncContextManager[DuplexReplaySession]]


class _VLLMReplaySession:
    def __init__(
        self,
        stack: AsyncExitStack,
        url: str,
        headers: dict[str, str] | None,
        admission: AdmissionMetrics,
        sample: DuplexSample,
        *,
        unit_ms: int,
        input_clock: bool,
        unit_receipts: bool,
        capture_playout: bool,
    ) -> None:
        self._stack = stack
        self._url = url
        self._headers = headers
        self._admission = admission
        self._sample = sample
        self._drain = ReplayDrainResult()
        self._drain_timeout_event_count = 0
        self.period_ms = 0
        self._unit_ms = unit_ms
        self._input_clock = input_clock
        self._unit_receipts = unit_receipts
        self._capture_playout = capture_playout
        self.playout: Playout | None = None

    async def configure(
        self,
        model: str,
        *,
        ref_audio: str | None,
        instructions: str | None,
        extra_body: dict[str, object] | None,
        turn_detection: str,
    ) -> None:
        self._server_turns = turn_detection == TURN_DETECTION_SERVER_VAD
        from vllm_omni.clients.realtime import build_realtime_url

        self._client = await self._stack.enter_async_context(
            _admitted_session(
                build_realtime_url(self._url, model, autostart=False),
                model,
                self._headers,
                admission=self._admission,
                modalities=None,
                ref_audio=ref_audio,
                instructions=instructions,
                extra_body=extra_body,
                auto_response=not self._server_turns,
                turn_detection=session_turn_detection(turn_detection),
            )
        )
        self.events = self._client.events
        capabilities = _session_capabilities(self._client)
        if self._capture_playout:
            Playout.require_audio(capabilities)
        self.frame_transport = select_frame_transport(capabilities)

    def prepare_input(self, pcm: bytes, frames: tuple[tuple[float, bytes], ...]) -> bytes:
        if self._server_turns:
            return pcm

        from vllm_omni.clients.duplex import (
            PCM16_BYTES_PER_SAMPLE,
            PCM16_SAMPLE_RATE,
            chunk_period_ms,
            has_residual_model_unit,
        )

        # Keep a residual model unit for the commit to flush, so the
        # model's decision on the end of the clip arrives after the commit.
        self.period_ms = chunk_period_ms(self.events.events)
        if self._input_clock:
            if self._unit_ms != self.period_ms:
                raise ValueError(f"clock=input requires unit_ms={self.period_ms}")
            pcm = _pad_pcm16_to_whole_units(
                pcm, self.period_ms, bytes_per_sample=PCM16_BYTES_PER_SAMPLE, sample_rate_hz=PCM16_SAMPLE_RATE
            )
        if self._input_clock or self._unit_receipts:
            unit_bytes = PCM16_SAMPLE_RATE * PCM16_BYTES_PER_SAMPLE * self.period_ms // 1000
            self._admission.units_expected = math.ceil(len(pcm) / unit_bytes)
        if self._input_clock:
            return pcm
        if len(pcm) >= PCM16_BYTES_PER_SAMPLE and not has_residual_model_unit(pcm, chunk_period_ms=self.period_ms):
            trimmed_end_s = (len(pcm) // PCM16_BYTES_PER_SAMPLE - 1) / PCM16_SAMPLE_RATE
            if frames and frames[-1][0] >= trimmed_end_s:
                # A real frame in the final sample must survive. Keep that
                # sample and add silence for commit's residual unit instead.
                return pcm + bytes(PCM16_BYTES_PER_SAMPLE)
            return pcm[:-PCM16_BYTES_PER_SAMPLE]
        return pcm

    async def stream_input(
        self,
        pcm: bytes,
        frames: tuple[tuple[float, bytes], ...],
        *,
        sample_id: str,
        unit_ms: int,
        realtime: bool,
    ) -> None:
        image_items = (
            ImageItemWindow(self._client.send, item_prefix=f"duplexeval_frame_{sample_id}")
            if self.frame_transport == FRAME_TRANSPORT_IMAGE_ITEMS
            else None
        )
        await self._client.stream_av_units(
            iter_av_units(pcm, iter(frames), unit_ms=unit_ms),
            realtime=realtime,
            frame_sink=image_items.push if image_items is not None else None,
        )

    async def finish_input(self, *, timeout_s: float) -> ReplayDrainResult:
        from vllm_omni.clients.duplex import wait_for_condition

        client = self._client
        server_turns = self._server_turns
        result = self._drain
        input_clock = self._input_clock
        unit_receipts = self._unit_receipts
        period_ms = self.period_ms
        expected_units = self._admission.units_expected
        commit_from = len(client.events.events)
        seen_activity = (0, -1)
        stable_since = time.monotonic()
        settle_s = _SERVER_TURN_SETTLE_S if server_turns else _COMPLETION_SETTLE_S

        def terminal_decision(*, settled_silence_is_terminal: bool = False) -> bool:
            if input_clock:
                for event in reversed(client.events.events[commit_from:]):
                    units = event.get("units")
                    if event.get("type") == "input_audio_buffer.processed" and isinstance(units, list) and units:
                        last = units[-1]
                        return last["end_ms"] > expected_units * period_ms and last["decision"] == "listen"
                return False
            if server_turns:
                return not server_turns_pending(client.events.events)
            return _residual_unit_decided(
                client.events.events,
                commit_from,
                last_unanswered_error=client.events.last_unanswered_model_error,
                settled_silence_is_terminal=settled_silence_is_terminal,
            )

        def responses_finished(*, settled_silence_is_terminal: bool = False) -> bool:
            nonlocal seen_activity, stable_since
            client.raise_if_reader_stopped()
            events = client.events.events
            activity = (
                turn_activity_count(events)
                if server_turns
                else _completion_activity(events, commit_from, activity_types=_DRAIN_ACTIVITY),
                client.events.last_unanswered_model_error,
            )
            if activity != seen_activity:
                seen_activity, stable_since = activity, time.monotonic()
            if not server_turns and not client.events.all_responses_done:
                return False
            if time.monotonic() - stable_since < settle_s:
                return False
            return terminal_decision(settled_silence_is_terminal=settled_silence_is_terminal)

        silence_stop = asyncio.Event()
        silence_task: asyncio.Task[None] | None = None

        try:
            if input_clock:
                silence_task = asyncio.create_task(_pad_silence_until_stopped(client, period_ms, silence_stop))
            elif not server_turns:
                silence_task, result.commit_timeout = await _commit_clip_then_pad(
                    client, period_ms, silence_stop, clip_units=expected_units if unit_receipts else None
                )
                result.input_committed = result.commit_timeout is None
            await wait_for_condition(
                responses_finished,
                timeout_s=timeout_s,
                label="server-detected turns to finish" if server_turns else "response.done",
            )
            result.response_done = not server_turns or client.events.count("response.done") > 0
        except TimeoutError as exc:
            # Finishing the in-flight reply can promote another response,
            # so it cannot end the normal wait. Once the entire drain
            # window has elapsed, accept settled terminal silence only when
            # every created response is done and the usual quiet window
            # still holds.
            drain_finished = responses_finished(settled_silence_is_terminal=True)
            if drain_finished and not server_turns and not input_clock:
                result.response_done = True
            else:
                result.drain_timeout = str(exc)
                quiet_for_s = max(0.0, time.monotonic() - stable_since)
                result.drain_timeout_state = _completion_trace(
                    client.events,
                    0 if server_turns else commit_from,
                    server_turns=server_turns,
                    timeout_decisions={
                        "sample_id": self._sample.id,
                        "split": self._sample.split,
                        "quiet_for_s": quiet_for_s,
                        "settle_required_s": settle_s,
                        "quiet_window_satisfied": quiet_for_s >= settle_s,
                        "normal_terminal_decision": terminal_decision(),
                        "settled_silence_terminal_decision": None
                        if server_turns
                        else terminal_decision(settled_silence_is_terminal=True),
                    },
                )
                self._drain_timeout_event_count = len(client.events.events)
        finally:
            if silence_task is not None:
                silence_stop.set()
                silence_task.cancel()
                try:
                    await silence_task
                except asyncio.CancelledError:
                    pass
                except (ConnectionClosed, OSError):
                    # A transport that is already dead is the expected way
                    # padding ends here; the sample still reports its own
                    # timeouts. Anything else is a coding error in the
                    # padding path and must surface instead of silently
                    # looking like a drain timeout.
                    pass
        # After an unanswered error, only an observed decision can mark the
        # input complete. Settled silence at the deadline just ends the wait.
        if client.events.model_failed_without_response and (
            input_clock or server_turns or not _residual_unit_decided(client.events.events, commit_from)
        ):
            result.response_done = False

        return result

    async def acknowledge_playback(self) -> None:
        if self.playout is None:
            await self._client.acknowledge_playback()
        elif _session_capabilities(self._client).get("supports_playback_ack") is True:
            await self.playout.acknowledge(self._client)

    @property
    def supports_session_stats(self) -> bool:
        return _session_capabilities(self._client).get("supports_session_stats") is True

    async def get_session_stats(self, *, timeout_s: float, send_timeout_s: float, event_id: str) -> dict[str, object]:
        return await self._client.get_session_stats(
            timeout_s=timeout_s, send_timeout_s=send_timeout_s, event_id=event_id
        )

    async def close(self, *, timeout_s: float) -> None:
        try:
            await _close_duplex_session(self._client, timeout_s=timeout_s)
        finally:
            state = self._drain.drain_timeout_state
            if state is not None:
                state["completion_state_events_after_timeout"] = _completion_trace(
                    self.events, self._drain_timeout_event_count, server_turns=self._server_turns
                )["completion_state_events"]


@dataclass
class AdmissionMetrics:
    retry_count: int = 0
    wait_ms: float = 0.0
    units_expected: int = 0


@asynccontextmanager
async def _admitted_session(
    url: str,
    model: str,
    additional_headers: dict[str, str] | None,
    *,
    admission: AdmissionMetrics | None = None,
    **session_options: Any,
) -> AsyncIterator[RealtimeDuplexClient]:
    """Wait for a released slot when the server explicitly rejects the open."""
    from vllm_omni.clients.duplex import DuplexProtocolError
    from vllm_omni.clients.realtime import RealtimeDuplexClient

    async with AsyncExitStack() as session:
        # Bound connect, configure and retry backoff together. Once admitted,
        # streaming the clip has its own deadlines.
        started = time.monotonic()
        try:
            with anyio.fail_after(_ADMISSION_RETRY_WINDOW_S):
                while True:
                    client = await session.enter_async_context(
                        RealtimeDuplexClient(url, additional_headers=additional_headers)
                    )
                    try:
                        await client.configure(model, **session_options)
                    except (ConnectionError, DuplexProtocolError, TimeoutError):
                        events = client.events.events
                        capacity_rejected = any(
                            event.get("type") == "error"
                            and isinstance(error := event.get("error"), dict)
                            and error.get("code") == "resource_exhausted"
                            and error.get("retryable") is True
                            for event in events
                        )
                        if not capacity_rejected or any(e.get("type") == "session.created" for e in events):
                            raise
                    else:
                        break
                    await session.aclose()
                    await asyncio.sleep(1.0)
                    logger.debug("DuplexEval session admission is at capacity; retrying before sending input")
                    if admission is not None:
                        admission.retry_count += 1
        finally:
            if admission is not None:
                admission.wait_ms += (time.monotonic() - started) * 1000
        yield client


def _served_model_root(url: str, model: str, additional_headers: dict[str, str] | None) -> str | None:
    """Resolve a served model id to the checkpoint path the server loaded.

    ``/v1/models`` reports the client-facing ``--served-model-name`` as ``id``
    and the loaded checkpoint as ``root`` (vLLM's ``BaseModelPath.model_path``),
    so an alias such as ``voice`` does not hide the model family from the Live
    capability checks. An empty ``model`` selects the server default, which is
    the first card.
    """
    import urllib.request

    parts = urlsplit(url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    if scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"Unsupported server URL: {url!r}")
    request = urllib.request.Request(
        urlunsplit((scheme, parts.netloc, "/v1/models", "", "")),
        headers=dict(additional_headers or {}),
    )
    try:
        with urllib.request.urlopen(request, timeout=_LIVE_MODELS_TIMEOUT_S) as response:
            payload = json.load(response)
    except (OSError, ValueError) as exc:
        # The session connect below reports a dead or non-conforming server;
        # the requested name remains the best available capability signal.
        logger.warning("DuplexEval: could not resolve served model %r via /v1/models: %s", model, exc)
        return None
    cards = payload.get("data") if isinstance(payload, dict) else None
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        if not model or card.get("id") == model:
            root = card.get("root")
            return str(root) if root else None
    return None


async def generate_sample(
    sample: DuplexSample,
    *,
    url: str,
    model: str,
    ref_audio: str | Path | PreparedReferenceAudio | None,
    output_root: str | Path,
    fps: float = 1.0,
    mix: str = MIX_QUESTION,
    pace: str = "realtime",
    clock: str = "media",
    overwrite: bool = False,
    unit_ms: int = 1000,
    collect_stage_metrics: bool = False,
    prepared: PreparedSample | None = None,
    defer_artifacts: bool = False,
    additional_headers: dict[str, str] | None = None,
    extra_body: dict[str, object] | None = None,
    instructions: str | None = DEFAULT_INSTRUCTIONS,
    turn_detection: str = TURN_DETECTION_NONE,
    admission: AdmissionMetrics | None = None,
    backend: str = BACKEND_REALTIME,
    voice: str | None = None,
    request_deadline: float | None = None,
    session_factory: ReplaySessionFactory | None = None,
) -> GenerateSampleResult:
    """Generate one sample's timed sentences and collect duplex session metrics.

    Timed sentences and ``*.meta.json`` stay the quality-eval artifacts. Duplex
    request/session metrics are returned for the CLI to write
    ``duplex_metrics.json``; they are not written into meta.
    ``server_vad`` uses one detector frame per append, overriding the native
    ``unit_ms`` setting while keeping the decoded video samples unchanged.
    A custom session factory must supply a distinct backend name for its
    artifacts, separate from both built-in transports.
    An existing sample is reused only when its metadata records the same
    ``backend`` and ``mix`` and, for proactive-reminder samples, the response
    carries ``chunks``. Metadata written before these fields were recorded
    counts as Realtime and ``question``. RTD only reads sentences, so its bare
    sentence lists are still reused.
    """
    # The CLI imports this module while composing the server. Load client
    # libraries only when a benchmark session actually runs.
    from vllm_omni.clients.duplex import PCM16_BYTES_PER_SAMPLE, PCM16_SAMPLE_RATE

    if pace not in {"realtime", "as-fast-as-possible"}:
        raise ValueError("pace must be realtime or as-fast-as-possible")
    if turn_detection not in TURN_DETECTION_MODES:
        raise ValueError(f"turn_detection must be one of {TURN_DETECTION_MODES}")
    if mix not in MIX_MODES:
        raise ValueError(f"mix must be one of {MIX_MODES}")
    if session_factory is not None:
        if not backend.strip() or backend in BACKENDS:
            raise ValueError("A custom replay session requires a distinct backend name")
    elif backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if backend == BACKEND_LIVE:
        if turn_detection != TURN_DETECTION_NONE:
            raise ValueError("Live sessions use the model's native turn-taking; turn_detection must be 'none'")
        if ref_audio is not None or (prepared is not None and prepared.ref_audio is not None):
            raise ValueError("Live sessions select a voice by name; ref_audio is not supported")
        served_root = None
        if "personaplex" not in model.lower():
            served_root = await asyncio.to_thread(_served_model_root, url, model, additional_headers)
        if any("personaplex" in identity.lower() for identity in (model, served_root or "")):
            raise ValueError(
                "PersonaPlex Live sessions return no output transcripts, so Omni-DuplexEval cannot score them; "
                "use --backend openai-realtime-duplex for PersonaPlex quality evaluation"
            )
    elif voice is not None:
        raise ValueError("voice is only supported by the Live backend")
    server_turns = turn_detection == TURN_DETECTION_SERVER_VAD
    input_clock = bool(extra_body and extra_body.get("clock") == "input")
    unit_receipts = bool(extra_body and extra_body.get("unit_receipts") is True)
    if unit_receipts and (input_clock or server_turns or pace != "realtime" or backend == BACKEND_LIVE):
        raise ValueError("unit_receipts requires native Realtime duplex with realtime pacing and the default clock")
    if input_clock and (server_turns or pace != "realtime" or backend == BACKEND_LIVE):
        raise ValueError("clock=input requires native Realtime duplex with realtime pacing")
    if server_turns and pace != "realtime":
        raise ValueError("server_vad requires pace='realtime' to preserve turn and playback timing")
    output = Path(output_root) / sample.split / f"{sample.id}.json"
    if not defer_artifacts and output.exists() and not overwrite:
        cached_backend = _cached_response_backend(output)
        if cached_backend != backend:
            raise ValueError(
                f"existing response {output} was generated with backend={cached_backend!r}, not {backend!r}; "
                "pass --overwrite or choose another response directory"
            )
        cached_mix = _cached_response_mix(output)
        if cached_mix != mix:
            raise ValueError(
                f"existing response {output} was generated with mix={cached_mix!r}, not {mix!r}; "
                "pass --overwrite or choose another response directory"
            )
        if sample.family == "pr" and not _cached_response_has_chunks(output):
            raise ValueError(
                f"existing response {output} has no chunk times; pass --overwrite or choose another response directory"
            )
        return GenerateSampleResult(output=output, generated=False)
    if prepared is not None and prepared.mix != mix:
        raise ValueError(f"prepared input uses mix={prepared.mix!r}, not {mix!r}")
    if server_turns:
        unit_ms = SERVER_VAD_FRAME_MS
    if prepared is None:
        # Standalone generation shares its loop with other live sessions;
        # decoding a whole clip must not pause their input or playback ACKs.
        prepared = await asyncio.to_thread(
            prepare_sample, sample, media_dir=output.parent / ".media", ref_audio=ref_audio, fps=fps, mix=mix
        )
    if not math.isfinite(prepared.duration) or prepared.duration < 0:
        raise ValueError("video duration must be finite and nonnegative")
    if backend == BACKEND_LIVE:
        return await _generate_live_sample(
            sample,
            output=output,
            prepared=prepared,
            url=url,
            model=model,
            voice=voice,
            instructions=instructions,
            fps=fps,
            mix=mix,
            pace=pace,
            clock=clock,
            unit_ms=unit_ms,
            defer_artifacts=defer_artifacts,
            additional_headers=additional_headers,
        )
    if session_factory is not None and (input_clock or unit_receipts or prepared.capture_playout):
        raise ValueError("Input clock, unit receipts and playout capture require the native Realtime session")
    if prepared.capture_playout:
        if pace != "realtime" or input_clock or unit_receipts:
            raise ValueError("Playout capture requires realtime pacing without input clock or unit receipts")
        if not server_turns:
            unit_ms = 20
    # Short instruction audio must not cut off the clip's remaining frames.
    # Pad before adding VAD silence or reserving a residual unit for commit.
    video_bytes = math.ceil(prepared.duration * PCM16_SAMPLE_RATE) * PCM16_BYTES_PER_SAMPLE
    pcm = prepared.pcm.ljust(video_bytes, b"\0")
    if server_turns:
        # No final commit: trailing silence lets the VAD close the last turn.
        pcm += bytes(round(SERVER_VAD_TAIL_S * PCM16_SAMPLE_RATE) * PCM16_BYTES_PER_SAMPLE)
    realtime = pace == "realtime"
    close_timeout = None
    ack_timeout = None
    input_timeout = None
    server_errors: list[str] = []
    session_stats_errors: list[str] = []
    session_stats: dict[str, object] | None = None
    stats_event_ids: set[str] = set()
    stream_start: float | None = None
    input_duration_s: float | None = None
    if collect_stage_metrics:
        extra_body = {**(extra_body or {}), "return_stage_metrics": True}
    if admission is None:
        admission = AdmissionMetrics()
    async with AsyncExitStack() as stack:
        client: DuplexReplaySession
        native = None
        if session_factory is None:
            native = _VLLMReplaySession(
                stack,
                url,
                additional_headers,
                admission,
                sample,
                unit_ms=unit_ms,
                input_clock=input_clock,
                unit_receipts=unit_receipts,
                capture_playout=prepared.capture_playout,
            )
            client = native
        else:
            client = await stack.enter_async_context(session_factory(url, model, additional_headers))
        await client.configure(
            model,
            ref_audio=prepared.ref_audio,
            instructions=instructions,
            extra_body=extra_body,
            turn_detection=turn_detection,
        )
        frame_transport = client.frame_transport
        pcm = client.prepare_input(pcm, prepared.frames)
        if not realtime:
            input_duration_s = len(pcm) / (PCM16_SAMPLE_RATE * PCM16_BYTES_PER_SAMPLE)
        stream_start = time.monotonic()
        playout = Playout(stream_start) if prepared.capture_playout else None

        if native is not None:
            native.playout = playout
        ack_task = asyncio.create_task(_ack_playback(client.acknowledge_playback))
        try:
            # The input rides the session socket: bound it over the clip's own
            # duration plus slack, so a server that stopped reading is recorded
            # as ``input_timeout`` instead of pinning the sample until the
            # benchmark's per-request timeout. The stream is cancelled, not
            # waited on: whatever landed before the stall is what the session
            # heard, and the commit below still flushes the residual unit.
            try:
                await asyncio.wait_for(
                    client.stream_input(
                        pcm,
                        prepared.frames,
                        sample_id=sample.id,
                        unit_ms=unit_ms,
                        realtime=realtime,
                    ),
                    timeout=prepared.duration + _INPUT_SLACK_S,
                )
            except TimeoutError as exc:
                input_timeout = str(exc) or "input streaming timed out"
                logger.warning("DuplexEval: input stalled for sample %s: %s", sample.id, exc)

            drain = await client.finish_input(timeout_s=_drain_timeout_s(prepared.duration))
            response_done = drain.response_done
            input_committed = drain.input_committed
            commit_timeout = drain.commit_timeout
            drain_timeout = drain.drain_timeout
            drain_timeout_state = drain.drain_timeout_state
        finally:
            ack_task.cancel()
            await _bounded_ack_join(ack_task)
        try:
            ack_probe = asyncio.ensure_future(client.acknowledge_playback())
            ack_probe.add_done_callback(_consume_task_exception)
            await asyncio.wait_for(asyncio.shield(ack_probe), timeout=_FINAL_ACK_TIMEOUT_S)
        except TimeoutError as exc:
            # The ack rides the session socket: a stuck write must not cost the
            # sample its artifacts, so the probe is shielded and abandoned
            # detached rather than waited on. It stays advisory: recorded for
            # diagnosis, not folded into ``error`` and not a retry reason.
            ack_timeout = str(exc) or "playback ack timed out"
            logger.warning("DuplexEval: playback ack not delivered for sample %s: %s", sample.id, exc)
        if client.supports_session_stats:
            session_stats = await _collect_turn_stats(
                client,
                stats_event_ids,
                wait_for_work=response_done and not drain_timeout,
                request_deadline=request_deadline,
            )
        try:
            await client.close(timeout_s=_FINAL_CLOSE_TIMEOUT_S)
        except TimeoutError as exc:
            # Same socket, same stall: record it and tear the transport down.
            close_timeout = str(exc)
            logger.warning("DuplexEval: session close not delivered for sample %s: %s", sample.id, exc)
        events = list(client.events.events)
        collector = client.events
    timed = [sentence.as_dict() for sentence in extract_timed_sentences(events, clock=clock)]
    chunks = [chunk.as_dict() for chunk in extract_timed_chunks(events, clock=clock)]
    meta = {
        "id": sample.id,
        "split": sample.split,
        "clock": clock if realtime else "invalid",
        "pace": pace,
        "mix": mix,
        "fps": fps,
        "unit_ms": unit_ms,
        "model": model,
        "backend": backend,
        "turn_detection": turn_detection,
        "frame_transport": frame_transport,
        "admission_retry_count": admission.retry_count,
        "admission_wait_ms": admission.wait_ms,
        "instructions": instructions,
        "response_done": response_done,
        "input_committed": input_committed,
        "input_timeout": input_timeout,
        "commit_timeout": commit_timeout,
        "drain_timeout": drain_timeout,
        "close_timeout": close_timeout,
        "ack_timeout": ack_timeout,
        "server_errors": server_errors,
        "session_stats_errors": session_stats_errors,
        "ref_audio_sha256": prepared.ref_audio_sha256,
    }
    errors = []
    # Server-side failures are recorded apart from the timeouts below, which are
    # folded into ``error``: a retry policy must tell a reported failure from a stall.
    for event in client.events.errors():
        code = _event_error_code(event)
        if any(_correlates_to_request(event, request_id) for request_id in stats_event_ids):
            session_stats_errors.append(str(event))
            continue
        # As in OmniInteract, an ACK racing a later commit is harmless. All
        # other server errors still make the serving sample unsuccessful.
        if code not in {"playback_ack_too_late", "playback_item_not_found"}:
            server_errors.append(str(event))
    errors.extend(server_errors)
    # A stalled input or commit write means the session never heard the clip
    # whole, and a drain that never finished means no completed response, so
    # those timeouts cost the sample its success. A close that stalls after
    # the reply completed does not: the artifacts are already complete, so
    # ``close_timeout`` is advisory there (like ``ack_timeout``) and only
    # names the transport that died when it is the session that did not finish.
    errors.extend(str(error) for error in (input_timeout, commit_timeout, drain_timeout) if error)
    if close_timeout and not response_done:
        errors.append(close_timeout)
    finished = set()
    for event in events:
        response = event.get("response")
        if event.get("type") == "response.done" and isinstance(response, dict):
            finished.add(response.get("id"))
            # Barge-in cancels an individual turn, not the input clip. Its
            # preceding responses and already emitted text remain judge input.
            status = response.get("status", "completed")
            details = response.get("status_details")
            # A reply stopped at the continuation limit keeps the text it already emitted.
            at_limit = (
                status == "incomplete" and isinstance(details, dict) and details.get("reason") == "continuation_limit"
            )
            if at_limit and prepared.capture_playout:
                meta["continuation_limit"] = True
            if status not in {"completed", "cancelled"} and not at_limit:
                errors.append(f"Response did not complete: {response}")
    # A turn may be created while closing the continuous session. Record this
    # boundary in metadata; drain/close timeouts and server errors above still
    # fail the sample instead of silently publishing a broken session.
    meta["unfinished_response_ids"] = sorted(set(client.events.response_ids) - finished)
    from vllm_omni.benchmarks.duplex_session_metrics import collect_duplex_session_metrics

    bundle = collect_duplex_session_metrics(
        collector,
        stream_start=stream_start if stream_start is not None else 0.0,
        session_id=sample.id,
        session_stats=session_stats,
        input_duration_s=input_duration_s,
        measure_real_time_factor=server_turns,
        real_time_factor_success=response_done and not errors,
    )
    session_metrics = _with_sample_identity(bundle.session_metrics, sample)
    if native is not None and (input_clock or unit_receipts):
        from vllm_omni.benchmarks.duplex_session_metrics import collect_unit_metrics

        session_metrics.update(
            collect_unit_metrics(
                native.events,
                expected=admission.units_expected,
                period_ms=native.period_ms,
                success=response_done and not errors,
                packet_ms=unit_ms if unit_receipts else None,
                clip_end_us=len(pcm) * 1_000_000 // (PCM16_SAMPLE_RATE * PCM16_BYTES_PER_SAMPLE)
                if unit_receipts
                else None,
            )
        )
        meta["input_clock" if input_clock else "unit_receipts"] = True
    if server_stats := _session_stats_diagnostics(session_stats):
        session_metrics["server_stats"] = server_stats
    if playout is not None and native is not None and not errors:
        playout.ingest(native.events)
    result = GenerateSampleResult(
        output=output,
        playout=playout,
        request_metrics=[_with_sample_identity(metric, sample) for metric in bundle.request_metrics],
        session_metrics=session_metrics,
        timed_sentences=timed,
        timed_chunks=chunks,
        metadata=meta,
        diagnostics={"drain_timeout_state": drain_timeout_state} if drain_timeout_state is not None else {},
        output_tokens=bundle.output_tokens,
        audio_bytes=len(client.events.audio_bytes()),
        audio_sample_rate=client.events.output_sample_rate_hz,
        error="; ".join(errors),
    )
    if not defer_artifacts:
        write_sample_result(result)
    return result


def _pad_pcm16_to_whole_units(
    pcm: bytes,
    unit_ms: int,
    *,
    bytes_per_sample: int,
    sample_rate_hz: int,
) -> bytes:
    """Zero-pad the final partial input unit so the server commits it."""
    if unit_ms <= 0:
        return pcm
    unit_bytes = sample_rate_hz * bytes_per_sample * unit_ms // 1000
    remainder = len(pcm) % unit_bytes
    if not remainder:
        return pcm
    return pcm + b"\x00" * (unit_bytes - remainder)


async def _generate_live_sample(
    sample: DuplexSample,
    *,
    output: Path,
    prepared: PreparedSample,
    url: str,
    model: str,
    voice: str | None,
    instructions: str | None,
    fps: float,
    mix: str,
    pace: str,
    clock: str,
    unit_ms: int,
    defer_artifacts: bool,
    additional_headers: dict[str, str] | None,
) -> GenerateSampleResult:
    """One sample over ``/v1/live/sessions``: the clip's audio in, no commit, drain on silence.

    Live is audio-only, so the clip's video frames are not sent.
    """
    from vllm_omni.benchmarks.duplex_session_metrics import collect_duplex_session_metrics
    from vllm_omni.clients.duplex import PCM16_BYTES_PER_SAMPLE, PCM16_SAMPLE_RATE
    from vllm_omni.clients.live import LiveClient

    realtime = pace == "realtime"
    pcm = prepared.pcm
    input_duration_s = len(pcm) / (PCM16_SAMPLE_RATE * PCM16_BYTES_PER_SAMPLE)
    # A Live session advances only on whole input units. A partial final unit
    # would never reach the model before the session closes, so a short
    # question clip would be scored as if the model heard nothing.
    pcm = _pad_pcm16_to_whole_units(
        pcm,
        unit_ms,
        bytes_per_sample=PCM16_BYTES_PER_SAMPLE,
        sample_rate_hz=PCM16_SAMPLE_RATE,
    )
    client = LiveClient(url, sample_rate_hz=PCM16_SAMPLE_RATE, additional_headers=additional_headers)
    drained = False
    drain_timeout = None
    close_timeout = None
    stream_start: float | None = None
    async with client:
        await client.start(model, instructions=instructions, voice=voice)
        stream_start = time.monotonic()
        await client.stream_pcm16(pcm, chunk_ms=unit_ms, realtime=realtime)
        try:
            await client.wait_quiet(settle_s=_LIVE_SETTLE_S, timeout_s=max(20.0, prepared.duration + 20.0))
            drained = not client.closed_by_server
        except TimeoutError as exc:
            drain_timeout = str(exc)
        try:
            await client.close(timeout_s=20.0)
        except TimeoutError:
            close_timeout = "Timed out waiting for session.closed"
    events = list(client.events.events)
    timed = [sentence.as_dict() for sentence in extract_timed_sentences(events, clock=clock)]
    chunks = [chunk.as_dict() for chunk in extract_timed_chunks(events, clock=clock)]
    meta = {
        "id": sample.id,
        "split": sample.split,
        "clock": clock if realtime else "invalid",
        "pace": pace,
        "mix": mix,
        "fps": fps,
        "unit_ms": unit_ms,
        "model": model,
        "backend": BACKEND_LIVE,
        "turn_detection": TURN_DETECTION_NONE,
        "frame_transport": None,
        "instructions": instructions,
        "voice": voice,
        "live_session_id": client.session_id,
        "response_done": drained,
        "drain_timeout": drain_timeout,
        "close_timeout": close_timeout,
        "close_code": client.close_code,
        "ref_audio_sha256": None,
    }
    bundle = collect_duplex_session_metrics(
        client.events,
        stream_start=stream_start if stream_start is not None else 0.0,
        session_id=sample.id,
        stream_response_ids=[client.stream_id],
        input_duration_s=None if realtime else input_duration_s,
    )
    errors = [str(event) for event in client.errors()]
    if client.closed_by_server:
        errors.append(f"Live session closed by the server (close code {client.close_code})")
    errors.extend(str(error) for error in (drain_timeout, close_timeout) if error)
    result = GenerateSampleResult(
        output=output,
        request_metrics=[_with_sample_identity(metric, sample) for metric in bundle.request_metrics],
        session_metrics=_with_sample_identity(bundle.session_metrics, sample),
        timed_sentences=timed,
        timed_chunks=chunks,
        metadata=meta,
        output_tokens=bundle.output_tokens,
        audio_bytes=len(client.audio_bytes()),
        audio_sample_rate=client.sample_rate_hz,
        error="; ".join(errors),
    )
    if not defer_artifacts:
        write_sample_result(result)
    return result


async def _ack_playback(acknowledge: Callable[[], Awaitable[None]]) -> None:
    while True:
        await asyncio.sleep(0.25)
        await acknowledge()
