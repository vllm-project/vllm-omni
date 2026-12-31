# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The model side of one duplex session.

Everything between the session and the model runtime: planning an append with
the plugin and submitting it to the stage port, turning the stage output that
comes back into session events, and -- when the model chooses to keep listening
-- offering it another unit of silence so the turn can continue.

Those three read as separate concerns but they call each other in a cycle. An
append submits and immediately projects its own first outputs; a projected
output can schedule a continuation; a continuation is another append. Splitting
them into three modules would mean three mutual imports and no fewer edges, so
they are one component whose seam with the runner is narrow instead.

That seam is three callbacks, for the three things this component triggers but
does not own: closing the session, scheduling the continuation append as a
tracked task, and aborting a stage request in the background.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from vllm.logger import init_logger

from vllm_omni.engine.duplex.config import (
    DEFAULT_SILENCE_CONTINUATION_MAX_LEAD_UNITS,
    DuplexSessionState,
    resolve_silence_continuation_max_lead_units,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputContext,
    DuplexOutputDecision,
    DuplexStageSubmission,
    ToolCallAbandonReason,
    duplex_data_plane_request_info,
    duplex_is_auxiliary_request,
    duplex_same_turn_request_ids,
    duplex_session_id_from_request_id,
    duplex_turn_id_from_request_id,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexDataPlaneContext,
    DuplexInputCapacityError,
    DuplexRuntimeConfigError,
    coerce_int,
    payload_turn_id,
    settle_response_runtime,
)
from vllm_omni.engine.duplex.session import helpers
from vllm_omni.engine.duplex.session.action_ledger import ActionLedgerError
from vllm_omni.engine.duplex.session.context import (
    CommittedInputContinuation,
    DuplexSessionContext,
    InterruptionPlaybackSnapshot,
    StageOutput,
    SubmittedUnitAudioSpan,
)
from vllm_omni.engine.duplex.session.emitter import SessionEmitter
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession, DuplexFenceMismatchError
from vllm_omni.engine.duplex.session.lease import DuplexLeaseActivity
from vllm_omni.engine.duplex.session.perf_ledger import with_perf_chunk
from vllm_omni.engine.duplex.session.tool_calls import (
    ToolCall,
    ToolCallAbandonment,
    ToolCallOrigin,
    ToolCallRegistrationError,
)
from vllm_omni.metrics.stats import OrchestratorAggregator, StageRequestStats
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.duplex import attach_duplex_output_decision
from vllm_omni.protocol.duplex.action_records import ORIGIN_CLIENT, ORIGIN_ENGINE, ActionPayloadError

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class _PlaybackBoundary:
    turn_id: int
    seq: int
    audio_start_ms: int | None
    audio_end_ms: int | None


@dataclass(slots=True)
class _PendingTTSSegment:
    turn_id: int
    through_seq: int
    audio_start_ms: int | None = None
    audio_completed: bool = False
    audio_end_ms: int | None = None


def _response_awaits_playback_ack(session, response_id, *, should_commit: bool, committed_message) -> bool:
    """True when this response produced audio whose text a later ACK can store."""
    if committed_message is not None or not should_commit or not isinstance(response_id, str):
        return False
    playback = session.playback_for_response(response_id)
    return max(playback.sent_ms, playback.generated_ms) > 0


_INVALID_FUNCTION_CALL = object()
_MISSING_CALL_ID = "A recognized function call requires call_id and name"
_ARGUMENTS_MUST_BE_JSON = "Function call arguments must be a JSON string"


def _coerce_function_call(raw: object) -> dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    call_id = raw.get("call_id")
    name = raw.get("name")
    arguments = raw.get("arguments", "")
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        return None
    if not isinstance(arguments, str):
        try:
            arguments = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return None
    return {"call_id": call_id, "name": name, "arguments": arguments}


def _legacy_function_call(model_result: Mapping[str, object]) -> dict[str, str] | object | None:
    """The pre-parse ``function_call`` flag, or None when it is not set.

    A set flag that lacks ``call_id`` and ``name`` is invalid. There is no
    second coerce at the caller.
    """
    if model_result.get("function_call") is not True:
        return None
    call = _coerce_function_call(
        {
            "call_id": model_result.get("call_id"),
            "name": model_result.get("name"),
            "arguments": model_result.get("arguments", ""),
        }
    )
    return call if call is not None else _INVALID_FUNCTION_CALL


def _recognized_function_call(plugin: object, model_result: Mapping[str, object]) -> dict[str, str] | object | None:
    """Plugin parse first; otherwise the legacy ``function_call`` flag.

    A plugin dict that is not a call is ``_INVALID_FUNCTION_CALL``. Plugins
    without ``parse_function_call`` are no call unless the legacy flag is set.
    """
    parse = getattr(plugin, "parse_function_call", None)
    if not callable(parse):
        return _legacy_function_call(model_result)
    parsed = parse(model_result)
    if parsed is None:
        return _legacy_function_call(model_result)
    call = _coerce_function_call(parsed)
    return call if call is not None else _INVALID_FUNCTION_CALL


def _invalid_function_call_message(plugin: object, model_result: Mapping[str, object]) -> str:
    """Why a recognized call was refused, for the client error text."""
    parse = getattr(plugin, "parse_function_call", None)
    candidate = parse(model_result) if callable(parse) else model_result
    if candidate is None:
        candidate = model_result
    if not isinstance(candidate, Mapping):
        return _MISSING_CALL_ID
    call_id = candidate.get("call_id")
    name = candidate.get("name")
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        return _MISSING_CALL_ID
    return _ARGUMENTS_MUST_BE_JSON


class SilenceContinuationScheduler(Protocol):
    """Runs one continuation append as a tracked task (see ``_schedule_silence_continuation``)."""

    async def __call__(
        self,
        payload: dict[str, object],
        *,
        request_id: str,
        owner_id: str,
        response_id: str | None,
        response_owned: bool,
        expected_epoch: int | None,
        expected_model_turn_id: int | None,
        fast_path: bool = False,
        ack_revision: int | None = None,
    ) -> bool: ...


def _is_unit_rollback_control(payload: object) -> bool:
    return isinstance(payload, Mapping) and payload.get("duplex_interruption") is True


def _capture_input_modality(payload: object) -> str:
    """The capture ledger's input modality for one appended unit."""
    if not isinstance(payload, Mapping):
        return "audio"
    if str(payload.get("type", "")) == "text" or payload.get("text") is not None:
        return "text"
    if payload.get("video_frames"):
        return "vision"
    return "audio"


def capture_input_origin(payload: object) -> str:
    """Ledger origin for one append.

    Injected silence and a commit flush of audio already fed are engine.
    A paced client chunk is client.
    """
    if isinstance(payload, Mapping) and (payload.get("engine_injected_unit") or payload.get("retained_committed_unit")):
        return ORIGIN_ENGINE
    return ORIGIN_CLIENT


def _with_action_capture_envelope(
    prompt: dict[str, object], *, seed: int | None, response_index: int
) -> dict[str, object]:
    """Stamp ``duplex.action_capture`` on the append envelope (enabled flag,
    seed, scope index); mirrors ``with_perf_chunk`` for envelope-less prompts."""
    buffer = prompt.get("model_intermediate_buffer")
    if buffer is None:
        buffer = {}
    if not isinstance(buffer, Mapping):
        return prompt
    duplex = buffer.get("duplex")
    if duplex is None:
        duplex = {}
    if not isinstance(duplex, Mapping):
        return prompt
    entry = {"enabled": True, "seed": int(seed) if seed is not None else None, "response_index": int(response_index)}
    return {
        **prompt,
        "model_intermediate_buffer": {**buffer, "duplex": {**duplex, "action_capture": entry}},
    }


class ModelChannel:
    """Appends out to the model, events back from it, for one session."""

    # One MiniCPM model unit (1 s at 16 kHz) is the compatibility default.
    _RESPONSE_MAX_CONTINUATION_UNITS = 8
    _AUTO_RESPONSE_MAX_CONTINUATION_UNITS = 64

    def __init__(
        self,
        ctx: DuplexSessionContext,
        out: SessionEmitter,
        *,
        close_from_runtime: Callable[[str], Awaitable[None]],
        schedule_silence_continuation: SilenceContinuationScheduler,
        silence_continuation_enabled: Callable[[], bool] = lambda: False,
        abort_request: Callable[..., Awaitable[None]],
        rearm_playback_deferred_silence: Callable[[], None] = lambda: None,
    ) -> None:
        self._ctx = ctx
        self._out = out
        self._close_from_runtime = close_from_runtime
        self._schedule_silence_continuation = schedule_silence_continuation
        self._silence_continuation_enabled = silence_continuation_enabled
        self._abort_request = abort_request
        self._rearm_playback_deferred_silence = rearm_playback_deferred_silence
        interruption_payload = getattr(ctx.plugin, "interruption_payload", None)
        self._tracks_unit_playback = interruption_payload is not None and _is_unit_rollback_control(
            interruption_payload()
        )
        self._pending_tts: deque[_PendingTTSSegment] = deque()
        self._playback_boundaries: deque[_PlaybackBoundary] = deque()
        self._reported_compacted_seq = 0
        self._ledger_epoch: int | None = None
        self._input_transcriptions: dict[str, CommittedInputContinuation] = {}
        self._deferred_text_listen: tuple[int, dict[str, object]] | None = None

    def is_input_transcription(self, request_id: str) -> bool:
        return request_id in self._input_transcriptions

    def _draining_stage_ids(self) -> frozenset[int]:
        """Stages the plugin keeps across a concurrent turn. Empty if undeclared."""
        declare = getattr(self._ctx.plugin, "draining_stage_ids", None)
        if not callable(declare):
            return frozenset()
        stage_count = int(getattr(self._ctx.stage_port, "stage_count", 0) or 0)
        return frozenset(int(stage_id) for stage_id in declare(stage_count=stage_count))

    @staticmethod
    def should_commit_response_to_history(session: DuplexEngineSession, response_id: str | None) -> bool:
        if response_id is not None and response_id != session.active_response_id:
            return True
        mode = session.response_config.extra_body.get("realtime_response_conversation")
        return not isinstance(mode, str) or mode.strip().lower() != "none"

    def response_created_payload(
        self,
        response_id: str,
        *,
        epoch: int,
        request_id: str | None = None,
    ) -> dict[str, object]:
        session = self._ctx.session
        response_config = session.response_config
        if not session.capabilities.supports_core_resumable_request and self.should_commit_response_to_history(
            session, response_id
        ):
            # Committed-turn models can receive the next utterance before the
            # speaker drains. Reserve the response's chronological slot now;
            # an ACK fills it later without moving it past newer user input.
            session.reserve_history_item(f"item_{response_id}")
        payload: dict[str, object] = {
            "type": "response.created",
            "session_id": session.session_id,
            "response_id": response_id,
            "epoch": epoch,
            "modalities": list(response_config.resolved_modalities),
        }
        if (
            session.capabilities.supports_input_processing_ack
            and not self._ctx.run.interruption_pending
            and session.active_response_turn_id is not None
        ):
            payload["model_turn_id"] = session.active_response_turn_id
        if request_id is not None:
            payload["request_id"] = request_id
        metadata = response_config.extra_body.get("realtime_response_metadata")
        if not isinstance(metadata, dict):
            metadata = response_config.extra_body.get("realtime_metadata")
        if isinstance(metadata, dict):
            payload["metadata"] = dict(metadata)
        conversation = response_config.extra_body.get("realtime_response_conversation")
        if isinstance(conversation, str):
            payload["conversation"] = conversation
        prompt = response_config.extra_body.get("realtime_response_prompt")
        if isinstance(prompt, dict):
            payload["prompt"] = dict(prompt)
        return payload

    # ------------------------------------------------------------------ #
    # Submitting an append                                               #
    # ------------------------------------------------------------------ #

    async def append_runtime_input(
        self,
        payload: object,
        *,
        operation_id: str | None = None,
        final: bool,
        expected_epoch: int | None = None,
        input_audio_part: dict[str, object] | None = None,
        input_audio_parts: dict[str, dict[str, object] | None] | None = None,
        on_append_accepted: Callable[[float], None] | None = None,
        on_append_prepared: Callable[[], None] | None = None,
    ) -> tuple[bool, bool]:
        session = self._ctx.session
        if not session.capabilities.supports_input_append:
            return True, False
        if expected_epoch is not None and session.epoch != expected_epoch:
            return True, False
        # Anchor the submission time before the RPC; the acceptance callback
        # commits timing state only if the append actually submitted.
        submit_time = time.monotonic()
        try:
            payload, remaining_input = self._ctx.plugin.split_transcription_input(payload)
            if input_audio_parts is not None:
                item_id = payload.get("realtime_item_id") if isinstance(payload, Mapping) else None
                input_audio_part = input_audio_parts.get(item_id) if isinstance(item_id, str) else None
            result = await self._append_via_data_plane(
                payload,
                final=final,
                operation_id=operation_id,
                expected_epoch=expected_epoch,
                on_append_prepared=on_append_prepared,
                input_audio_part=input_audio_part,
                remaining_transcription_input=(
                    CommittedInputContinuation(remaining_input, input_audio_parts or {})
                    if remaining_input is not None
                    else None
                ),
            )
        except (asyncio.CancelledError, DuplexInputCapacityError):
            raise
        except Exception as exc:
            logger.exception("Failed to append duplex runtime input: %s", exc)
            self.send_runtime_error("runtime_append_failed", exc)
            return False, False
        if result is None:
            return True, False
        if expected_epoch is not None and session.epoch != expected_epoch:
            return True, False
        self._mark_accepted_append_request_start(payload)
        # Commit timing state before returned output events can clear the
        # silence-continuation chain (e.g. a terminal turn-end).
        if on_append_accepted is not None:
            on_append_accepted(submit_time)
        request_id, _ = duplex_data_plane_request_info(result)
        if request_id is not None:
            self._ctx.plugin.data_plane.begin_request(request_id)
        close_reason, emitted_response = await self._send_model_output_events(result, expected_epoch=expected_epoch)
        emitted_response = emitted_response or request_id is not None
        if close_reason is None and self._start_data_plane_stream(result):
            emitted_response = True
        if close_reason is not None:
            await self._close_from_runtime(close_reason)
            return False, emitted_response
        return True, emitted_response

    def _mark_accepted_append_request_start(self, payload: object) -> None:
        """Stamp TTFT/TTFP origin only after the data plane accepted this append."""
        session = self._ctx.session
        turn_id = payload_turn_id(payload)
        if turn_id is None:
            turn_id = (
                session.active_response_turn_id if session.active_response_turn_id is not None else session.turn_id
            )
        session.mark_model_turn_request_started(turn_id, session._clock())

    async def _append_via_data_plane(
        self,
        payload: object,
        *,
        final: bool,
        operation_id: str | None,
        expected_epoch: int | None,
        input_audio_part: dict[str, object] | None,
        remaining_transcription_input: CommittedInputContinuation | None = None,
        on_append_prepared: Callable[[], None] | None = None,
    ) -> dict[str, object] | None:
        """Submit one planned append to the stage port and bind the resulting stage request."""
        session = self._ctx.session
        # Drop the engine-injected markers before the plugin plans the append:
        # ledger bookkeeping, not a model hint.
        engine_unit = isinstance(payload, Mapping) and bool(payload.get("engine_injected_unit"))
        input_origin = capture_input_origin(payload)
        if isinstance(payload, dict):
            payload.pop("engine_injected_unit", None)
            payload.pop("retained_committed_unit", None)
        # Session stats: the chunk's in-engine interval starts when its append is taken up.
        accepted_ns = session.perf.now_ns() if session.perf is not None else 0
        if self._ctx.stage_port.stage_count == 0:
            raise RuntimeError("duplex_data_plane_has_no_stage")
        fence = helpers.append_fence(session, payload)
        lease_operation_id = f"append:{operation_id or uuid.uuid4().hex}"
        operation_started = False
        stage_id = self._ctx.plugin.input_stage_id(payload)
        resumable = session.capabilities.supports_core_resumable_request
        request_id = self._ctx.manager.stage_request_id(fence, stage_id=stage_id, resumable=resumable)
        # Ephemeral turn-commit cannot submit_update on a finished stage0 id.
        # Bump turn_id and open a fresh ephemeral request instead.
        if not resumable and session.stage_request_submitted(stage_id, request_id):
            stale_ephemeral_id = request_id
            # Keys are ``(stage_id, request_id)``; values are DuplexRequestResource.
            stale_keys = [key for key in session.request_resources if not duplex_is_auxiliary_request(key[1])]
            stale_ids = list(dict.fromkeys(rid for _, rid in stale_keys))
            concurrent_released = bool(self._ctx.run.concurrent_turn_requests_released)
            concurrent_turn = session.capabilities.supports_concurrent_turn_requests and concurrent_released
            draining_stages = self._draining_stage_ids()
            # Classify by turn. A's Talker-plus-codec drain stays up. B, which
            # has only submitted Stage0 and a prewarmed receiver, is not speech:
            # the last draining stage alone is the async-chunk placeholder.
            turns: dict[int | str, list[tuple[int, str]]] = {}
            for sid, rid in stale_keys:
                turn_key = duplex_turn_id_from_request_id(rid)
                turns.setdefault(turn_key if turn_key is not None else rid, []).append((sid, rid))
            receiver_stage = max(draining_stages) if len(draining_stages) > 1 else None

            def _turn_kind(bindings: list[tuple[int, str]]) -> str:
                if any(session.is_draining_request(rid) for _, rid in bindings):
                    return "drain"
                bound_drain = {sid for sid, _ in bindings} & draining_stages
                if not bound_drain:
                    return "input"
                if receiver_stage is not None and bound_drain == {receiver_stage}:
                    return "prewarm"
                return "drain"

            kinds = {key: _turn_kind(bindings) for key, bindings in turns.items()}
            real_drain_ids = {rid for key, bindings in turns.items() if kinds[key] == "drain" for _, rid in bindings}
            # A prewarmed receiver is cancelled only when another turn is
            # actually speaking. The turn whose Talker submit is still in
            # flight has no such neighbour and must not be aborted.
            cancel_prewarm = "drain" in kinds.values()
            superseded_ids = [
                rid
                for key, bindings in turns.items()
                if cancel_prewarm and kinds[key] == "prewarm"
                for _, rid in bindings
            ]
            has_draining_work = session.capabilities.supports_concurrent_turn_requests and (
                bool(real_drain_ids) or any(sid in draining_stages for sid, _ in stale_keys)
            )
            preserve_drain = concurrent_turn or has_draining_work
            # Prior TTS may still drain under the same response_id; acceptance
            # is gated by supports_concurrent_turn_requests, not a per-turn drain id.
            session.complete_model_turn(fence.turn_id)
            fence = DuplexFence(session.session_id, epoch=session.epoch, turn_id=session.turn_id)
            request_id = self._ctx.manager.stage_request_id(fence, stage_id=stage_id, resumable=False)
            session.request_resources.pop((stage_id, stale_ephemeral_id), None)
            if preserve_drain:
                # Non-draining stages are idle (or about to be superseded). Drop
                # their session bindings only — do not abort engine work. Stages
                # the plugin marks as draining keep running under the prior
                # response_id.
                logger.info(
                    "duplex_ephemeral_supersede mode=drain session=%s stale_ids=%s concurrent_released=%s",
                    session.session_id,
                    stale_ids,
                    concurrent_released,
                )
                prior_response_id = session.active_response_id
                superseded = list(dict.fromkeys(superseded_ids))
                for sid, rid in stale_keys:
                    if rid in superseded:
                        continue
                    if sid not in draining_stages:
                        session.request_resources.pop((sid, rid), None)
                    elif prior_response_id is not None and not session.is_draining_request(rid):
                        # Already-draining ids keep their original response_id.
                        session.bind_draining_request(rid, prior_response_id)
                if superseded:
                    logger.info(
                        "duplex_ephemeral_supersede mode=abort session=%s stale_ids=%s concurrent_released=%s",
                        session.session_id,
                        superseded,
                        concurrent_released,
                    )
                    try:
                        await self._ctx.stage_port.cleanup(superseded, abort=True)
                    except Exception:
                        logger.warning(
                            "duplex abort of stale ephemeral request failed session=%s ids=%s",
                            session.session_id,
                            superseded,
                            exc_info=True,
                        )
                    for sid, rid in stale_keys:
                        if rid in superseded:
                            session.request_resources.pop((sid, rid), None)
                self._ctx.run.concurrent_turn_requests_released = False
                if prior_response_id is not None:
                    session.snapshot_active_response_for_drain()
                    new_response_id = session.begin_response(turn_id=fence.turn_id)
                    self._out.emit(self.response_created_payload(new_response_id, epoch=session.epoch))
                else:
                    session.bind_response_turn(fence.turn_id)
            elif stale_ids:
                # Input gate not released and Talker not bound yet (e.g. commit
                # while Stage1 is still running): abort the whole prior
                # ephemeral so a later output stage is not left orphaned.
                logger.info(
                    "duplex_ephemeral_supersede mode=abort session=%s stale_ids=%s concurrent_released=%s",
                    session.session_id,
                    stale_ids,
                    concurrent_released,
                )
                try:
                    await self._ctx.stage_port.cleanup(stale_ids, abort=True)
                except Exception:
                    logger.warning(
                        "duplex abort of stale ephemeral request failed session=%s ids=%s",
                        session.session_id,
                        stale_ids,
                        exc_info=True,
                    )
        try:
            session.begin_lease_operation(fence, lease_operation_id)
            operation_started = True
            if self._ctx.history_calibration is not None:
                await self._ctx.history_calibration.before_prompt()
                if session.epoch != fence.epoch or session.state != DuplexSessionState.OPEN:
                    raise DuplexFenceMismatchError(session.fence, fence)
            # Calibration can change history and response-owned runtime together.
            # Freeze the request only after that wait and its close/epoch fence.
            reservation = session.prepare_append(fence)
            already_submitted = False if not resumable else session.stage_request_submitted(stage_id, request_id)
            request_context = self._ctx.manager.ensure_stage_request(
                session,
                stage_id=stage_id,
                fence=fence,
                final_stage_id=stage_id if remaining_transcription_input is not None else None,
            )
            if request_context is None:
                raise RuntimeError("duplex_data_plane_has_no_stage")
            if request_context.request_id != request_id:
                request_id = request_context.request_id
            if not already_submitted:
                session.request_resources[(stage_id, request_id)].input_audio_part = input_audio_part
            prompt_payload: dict[str, object] = (
                {str(key): value for key, value in payload.items()} if isinstance(payload, Mapping) else {}
            )
            # View policy is deployment-owned; request runtime config below
            # contains the plugin's per-request state (for example tool turns).
            view_policy = self._ctx.plugin.context_view_policy(
                stage_id=stage_id, runtime_config=self._ctx.manager.runtime_config
            )
            if view_policy is None and not self._ctx.plugin.uses_history_context:
                history, item_ids, source_ids = session.history_for_prompt()
                snapshot = None
            else:
                snapshot = session.history_snapshot()
                history, item_ids, source_ids = session.history, snapshot.item_ids, snapshot.source_ids
            user_item_ids = tuple(
                item_id
                for item_id, message in zip(item_ids, history)
                if item_id is not None and message.get("role") == "user"
            )
            prompt_session = {
                **request_context.session_config,
                # Keep the prompt accessor's nested content identity: Qwen
                # binds retained PCM to those containers. History and IDs
                # are captured synchronously on the owner loop.
                # Consumers must treat shared nested containers and payloads
                # as read-only; only the session writes authoritative history.
                "conversation": list(history),
                "conversation_item_ids": item_ids,
                "conversation_source_ids": source_ids,
                # Public IDs can be reused; source IDs survive transcript
                # updates but change when an item is deleted and recreated.
                "conversation_user_source_ids": dict(
                    zip(user_item_ids, session.user_source_ids_for_items(user_item_ids))
                ),
                "modalities": list(session.response_config.resolved_modalities),
            }
            prompt_session.update(self._ctx.plugin.extra_prompt_config(request_context.runtime_config))
            prompt_session["stage_sampling_params"] = request_context.sampling_params
            if view_policy is not None:
                assert snapshot is not None
                prompt_session["conversation_view"] = list(
                    session.render_history_view(view_policy, snapshot=snapshot).messages
                )
            if self._ctx.plugin.uses_history_context:
                assert snapshot is not None
                session.context_ledger.refresh(snapshot)
                self._ctx.plugin.bind_history_context(
                    state=self._ctx.model_state, snapshot=snapshot, ledger=session.context_ledger
                )
            append_plan = await self._ctx.plugin.prepare_append_plan(
                request_id=request_id,
                fence=fence,
                session_config=self._ctx.plugin.prepare_prompt_config(
                    prompt_session,
                    state=self._ctx.model_state,
                    payload=prompt_payload,
                ),
                runtime_config=dict(request_context.runtime_config),
                seq=reservation.update.seq,
                turn_seq=reservation.update.turn_seq,
                payload=payload,
                final=final,
                sampling_params=request_context.stage_sampling_params,
            )
            # Preparation may yield while cancellation or session teardown runs.
            # Never submit the worker's stale result to the model.
            if session.epoch != fence.epoch or session.state != DuplexSessionState.OPEN:
                raise DuplexFenceMismatchError(session.fence, fence)
            if not isinstance(append_plan, DuplexAppendPlan):
                raise TypeError("duplex plugin plan_append() must return DuplexAppendPlan")
            if on_append_prepared is not None:
                on_append_prepared()
            prompt = dict(append_plan.prompt)
            is_silence_continuation = engine_unit and not (
                isinstance(payload, Mapping) and payload.get("fast_path") is True
            )
            if is_silence_continuation:
                mib = prompt.get("model_intermediate_buffer")
                if isinstance(mib, dict) and isinstance(mib.get("duplex"), dict):
                    mib = {**mib, "duplex": {**mib["duplex"], "silence_continuation": True}}
                    prompt["model_intermediate_buffer"] = mib
            perf, perf_chunk = session.perf, None
            if perf is not None:
                # Before submit: a live resumable request can report spans while it awaits.
                perf_chunk = perf.open_chunk(
                    epoch=fence.epoch,
                    seq=reservation.update.seq,
                    turn_id=reservation.update.turn_id,
                    turn_seq=reservation.update.turn_seq,
                    submitted_ns=accepted_ns,
                )
                prompt = with_perf_chunk(prompt, perf_chunk)
            input_note: int | None = None
            if session.actions is not None and session.config.action_capture:
                input_note = session.actions.note_input_unit(
                    fence.epoch,
                    reservation.update.seq,
                    modality=("silence" if engine_unit else _capture_input_modality(payload)),
                    origin=input_origin,
                )
                prompt = _with_action_capture_envelope(
                    prompt,
                    seed=session.config.seed,
                    response_index=session.capture_scope_index(),
                )
            interruption = _is_unit_rollback_control(payload)
            unit = None
            if not interruption:
                unit = self._record_submitted_unit(
                    epoch=fence.epoch,
                    seq=reservation.update.seq,
                    turn_id=reservation.update.turn_id,
                    silence_continuation=is_silence_continuation,
                )
            compacted_seq = self._reported_compacted_seq
            try:
                if unit is not None:
                    mib = prompt.get("model_intermediate_buffer")
                    if isinstance(mib, dict) and isinstance(mib.get("duplex"), dict):
                        first_live_seq = self._ctx.run.submitted_unit_ledger[0].seq
                        boundaries = self._playback_boundaries
                        floor = (boundaries[0].seq if boundaries else first_live_seq) - 1
                        window_playback: dict[str, object] = {"playback_rollback_floor_seq": floor}
                        start = max(floor, self._reported_compacted_seq) + 1
                        stop = first_live_seq
                        gaps = []
                        for boundary in reversed(boundaries):
                            if boundary.seq < start:
                                break
                            if boundary.seq + 1 < stop:
                                gaps.append((boundary.seq + 1, stop))
                            stop = boundary.seq
                        if start < stop:
                            gaps.append((start, stop))
                        if gaps:
                            window_playback["playback_rollback_idle_ranges"] = gaps[::-1]
                        compacted_seq = first_live_seq - 1
                        prompt["model_intermediate_buffer"] = {
                            **mib,
                            "duplex": {**mib["duplex"], **window_playback},
                        }
                runtime_patch = self._ctx.plugin.runtime_patch_for_submitted_prompt(prompt)
                submit_context = request_context
                if append_plan.sampling_params is not None and request_context.stage_id < len(
                    request_context.sampling_params
                ):
                    sp_list = list(request_context.sampling_params)
                    sp_list[request_context.stage_id] = append_plan.sampling_params
                    submit_context = replace(request_context, sampling_params=tuple(sp_list))
                submission = DuplexStageSubmission(
                    context=submit_context,
                    prompt=prompt,
                    already_submitted=already_submitted,
                    resumable=resumable,
                    input_capacity=append_plan.input_capacity,
                )
                weight_sync = self._ctx.manager.weight_sync_fence
                weight_sync.begin_submit(session.session_id)
                submitted = False
                try:
                    if remaining_transcription_input is not None:
                        self._input_transcriptions[request_id] = remaining_transcription_input
                    submission_result = await self._ctx.stage_port.submit(submission)
                    submitted = True
                finally:
                    weight_sync.end_submit(session.session_id, submitted=submitted)
            except BaseException:
                self._discard_submitting_unit(unit)
                if input_note is not None and session.actions is not None:
                    session.actions.discard_input_annotation(fence.epoch, input_note)
                if perf is not None and perf_chunk is not None:
                    perf.drop_chunk(perf_chunk)
                raise
            try:
                if submission_result.request_id != request_id or submission_result.stage_id != stage_id:
                    raise RuntimeError("duplex stage adapter returned a mismatched submission result")
                if expected_epoch is not None and session.epoch != expected_epoch:
                    raise DuplexFenceMismatchError(session.fence, fence)
                if runtime_patch:
                    current_runtime = session.runtime_config
                    updated_runtime = dict(current_runtime)
                    updated_runtime.update(runtime_patch)
                    # Preparation ran off the loop, so an ACK may already have
                    # dropped a pair this patch still carries. The hook is
                    # optional; without it the patch is applied as before.
                    reconcile = getattr(self._ctx.plugin, "reconcile_submitted_runtime", None)
                    if callable(reconcile):
                        reconciled = reconcile(current_runtime, updated_runtime)
                        if reconciled is not None:
                            updated_runtime = reconciled
                    session.replace_runtime_config(updated_runtime)
                    bind = getattr(self._ctx.plugin, "bind_inflight_response", None)
                    if callable(bind):
                        bound = bind(session.runtime_config, response_id=session.active_response_id)
                        if bound is not None:
                            session.replace_runtime_config(bound)
                update = session.commit_append(reservation)
                self._reported_compacted_seq = compacted_seq
                session.bind_stage_request(stage_id, request_id, fence=fence)
                if not resumable:
                    session.request_resources[(stage_id, request_id)].tool_history_anchor = (
                        len(source_ids),
                        source_ids[-1] if source_ids else None,
                    )
                self._ctx.plugin.commit_append_plan(request_id)
                if interruption:
                    self._ctx.run.submitted_unit_ledger.clear()
                    self._ctx.run.submitted_unit_ledger_generation += 1
                    self._playback_boundaries.clear()
                    self._pending_tts.clear()
                else:
                    self.prune_submitted_unit_ledger()
            except BaseException:
                self._discard_submitting_unit(unit)
                if input_note is not None and session.actions is not None:
                    session.actions.discard_input_annotation(fence.epoch, input_note)
                if perf is not None and perf_chunk is not None:
                    perf.drop_chunk(perf_chunk)
                try:
                    await self._ctx.stage_port.cleanup([request_id], abort=True)
                except Exception as cleanup_exc:
                    logger.warning(
                        "duplex append compensation remains pending for session %s: %s",
                        session.session_id,
                        cleanup_exc,
                    )
                raise
            session.touch_lease(DuplexLeaseActivity.APPEND)
            session.bind_request(request_id)
            # Consuming a Stage0 bind closes the concurrent-turn gate even when
            # this turn used a fresh ephemeral id (not the reuse branch above).
            if stage_id == 0:
                self._ctx.run.concurrent_turn_requests_released = False
            return {
                "ok": True,
                "operation": "append",
                "session_id": session.session_id,
                "stage_results": [
                    {
                        "stage_id": stage_id,
                        "replica_id": submission_result.replica_id,
                        "result": {
                            "supported": True,
                            "data_plane_append": True,
                            "request_id": request_id,
                            "response_stage_id": request_context.final_stage_id,
                            "seq": update.seq,
                            "turn_id": update.turn_id,
                            "turn_seq": update.turn_seq,
                            "resumable": resumable,
                        },
                    }
                ],
            }
        except DuplexInputCapacityError:
            resource = session.request_resources.get((stage_id, request_id))
            if resource is not None and not resource.submitted:
                try:
                    await self._ctx.stage_port.cleanup([request_id])
                except Exception:
                    logger.warning("Rejected duplex input retains its resource for teardown", exc_info=True)
                else:
                    session.release_resources_for_request_ids([request_id])
                    self._ctx.manager.unregister_request(request_id)
            if not resumable:
                self._ctx.plugin.data_plane.close_stream(request_id)
            raise
        except BaseException:
            self._input_transcriptions.pop(request_id, None)
            if not resumable:
                self._ctx.plugin.data_plane.close_stream(request_id)
            raise
        finally:
            if operation_started and lease_operation_id in session.lease.active_operations:
                try:
                    session.end_lease_operation(lease_operation_id)
                except Exception:
                    session.lease.active_operations.discard(lease_operation_id)

    def _start_data_plane_stream(self, result: object) -> bool:
        """Bind the resumable stage request as the session's active data-plane stream."""
        request_id, _ = duplex_data_plane_request_info(result) if isinstance(result, dict) else (None, None)
        if request_id is None or self._data_plane_outputs_finished(result):
            return False
        session = self._ctx.session
        session.bind_request(request_id)
        if self._ctx.run.stream_request_id == request_id:
            return False
        self._ctx.run.stream_request_id = request_id
        return True

    def cancel_data_plane_stream(self) -> bool:
        had_stream = self._ctx.run.stream_request_id is not None
        self._input_transcriptions.clear()
        self._deferred_text_listen = None
        self._ctx.run.stream_request_id = None
        return had_stream

    async def signal_cancel_fence(self, cancelled_fence: DuplexFence) -> bool:
        """In-process equivalent of the old ``barge_in`` control signal."""
        session = self._ctx.session
        try:
            next_fence = session.sync_fence()
            if next_fence.epoch > cancelled_fence.epoch:
                stale_request_ids = session.prepare_cancel_fence(cancelled_fence, next_fence)
            else:
                stale_request_ids = []
            if stale_request_ids:
                await self._ctx.stage_port.cleanup(list(stale_request_ids), abort=True)
                # Keep failed aborts owned for teardown retry. Release only the
                # captured ids, not resources added while cleanup was awaiting.
                session.release_resources_for_request_ids(stale_request_ids)
            session.touch_lease(DuplexLeaseActivity.SIGNAL)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Failed to signal duplex runtime session: %s", exc)
            self.send_runtime_error("runtime_signal_failed", exc)
            return False
        return True

    def send_runtime_error(self, code: str, exc: BaseException) -> None:
        if isinstance(exc, DuplexRuntimeConfigError):
            code = exc.code
        self._out.emit_error(code, str(exc), retryable=False)

    @staticmethod
    def _data_plane_outputs_finished(result: object) -> bool:
        if not isinstance(result, dict):
            return False
        outputs = result.get("data_plane_outputs")
        if not isinstance(outputs, list) or not outputs:
            return False
        return bool(getattr(outputs[-1], "finished", False))

    def _runtime_data_plane_context(self) -> object:
        session = self._ctx.session
        response_config = session.response_config
        return self._ctx.plugin.data_plane_context(
            epoch=session.epoch,
            turn_id=session.turn_id,
            active_response_turn_id=session.active_response_turn_id,
            active_response_id=session.active_response_id,
            auto_responds=self._out.auto_responds(),
            response_format=response_config.response_format,
            speed=response_config.speed,
            modalities=tuple(response_config.resolved_modalities),
        )

    # ------------------------------------------------------------------ #
    # Stage outputs                                                      #
    # ------------------------------------------------------------------ #

    def decide_output(
        self,
        stage_id: int,
        output: RequestOutput,
        context: DuplexOutputContext,
        *,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        """Pure plugin decision (no session mutation: this runs inline on the orchestrator loop)."""
        decision = self._ctx.plugin.decide_output(
            stage_id=stage_id,
            final_stage_id=context.final_stage_id,
            segment_finished=context.segment_finished,
            segment_token_ids=context.segment_token_ids,
            segment_output_metadata=dict(context.segment_output_metadata),
            output=output,
            streaming_context=streaming_context,
        )
        if decision is not None and not isinstance(decision, DuplexOutputDecision):
            raise TypeError("duplex plugin decide_output() must return DuplexOutputDecision or None")
        return decision

    def project_intermediate_output(self, stage_id: int, output: RequestOutput, context: DuplexOutputContext) -> bool:
        """Project an intermediate stage without short-circuiting the pipeline."""
        return self._ctx.plugin.project_intermediate_output(
            stage_id=stage_id,
            output=output,
            context=context,
        )

    def release_concurrent_turn_requests(
        self,
        stage_id: int,
        output: RequestOutput,
        context: DuplexOutputContext,
        *,
        streaming_context: object | None = None,
    ) -> bool:
        """Ask the plugin whether the next commit may start while TTS drains."""
        return self._ctx.plugin.release_concurrent_turn_requests(
            stage_id=stage_id,
            segment_finished=context.segment_finished,
            output=output,
            context=context,
            streaming_context=streaming_context,
        )

    def stage_metrics_snapshot(
        self, stage_id: int, metrics: object, output: object
    ) -> dict[str, dict[str, object]] | None:
        if not isinstance(metrics, StageRequestStats):
            return None
        event = metrics
        if event.stage_id is None:
            event = replace(event, stage_id=stage_id)
        if event.final_output_type is None:
            final_output_type = getattr(output, "final_output_type", None)
            if isinstance(final_output_type, str):
                event = replace(event, final_output_type=final_output_type)
        self._ctx.session.observe_stage_request_stats(stage_id, event)
        try:
            merged = OrchestratorAggregator._merge_stage_metric_event(None, event)
        except Exception:
            return None
        return {str(stage_id): merged}

    def _build_stage_output(self, item: StageOutput) -> OmniRequestOutput:
        output = item.output
        # A streaming segment boundary is not duplex turn EOS. context.segment_finished
        # stays true for plugins; the projector object keeps the source finished flag.
        # Promoting segment_finished here undoes a segment-stop clear of RequestOutput.finished.
        source_finished = bool(getattr(output, "finished", False))
        if item.decision is not None:
            engine_output = OmniRequestOutput.from_stage_output(
                output,
                request_id=item.request_id,
                stage_id=item.stage_id,
                final_output_type=item.decision.final_output_type,
            )
            # Set after construction, not as a keyword: ``from_stage_output``
            # copies ``finished`` from the source last, and a resumable stage
            # request never finishes -- only its segment does. The decision
            # closes that segment, and the projector recognises a listen only
            # on a finished output. The orchestrator queue used to re-assert
            # ``finished`` on every direct-response message; the mailbox hands
            # the raw stage output over, so it has to happen here.
            engine_output.finished = True
            engine_output = attach_duplex_output_decision(engine_output, item.decision)
        elif isinstance(output, OmniRequestOutput):
            engine_output = copy.copy(output)
            engine_output.finished = source_finished
        else:
            final_output_type = getattr(output, "final_output_type", None)
            engine_output = OmniRequestOutput.from_stage_output(
                output,
                request_id=item.request_id,
                finished=source_finished,
                stage_id=item.stage_id,
                final_output_type=final_output_type if isinstance(final_output_type, str) else "audio",
            )
            # from_stage_output copies source.finished last. Lock the projector
            # flag to that value so a segment boundary cannot reopen turn EOS.
            engine_output.finished = source_finished
        engine_output.stage_id = item.stage_id
        if self._ctx.plugin.projects_intermediate_outputs and item.stage_id < item.context.final_stage_id:
            engine_output.finished = False
        snapshot = self.stage_metrics_snapshot(item.stage_id, item.metrics, output)
        if snapshot is not None:
            existing = engine_output.metrics if isinstance(engine_output.metrics, dict) else {}
            existing_stage_metrics = existing.get("stage_metrics")
            merged_stage_metrics = (
                {**existing_stage_metrics, **snapshot} if isinstance(existing_stage_metrics, dict) else snapshot
            )
            engine_output.metrics = {**existing, "stage_metrics": merged_stage_metrics}
        return engine_output

    async def on_stage_output_item(self, item: StageOutput) -> CommittedInputContinuation | None:
        perf = self._ctx.session.perf
        try:
            return await self._on_stage_output_item(item)
        finally:
            if perf is not None:
                # A chunk's turn cannot be final before its outputs are handled.
                perf.mark_handled(item.context.perf_chunks)

    async def _ingest_action_capture(self, item: StageOutput, expected_epoch: int) -> None:
        """Ingest one capture step's payload.

        A step the producer marked as not unit-bearing may carry no payload. A
        unit-bearing step without one lost it in transit, terminal or not. An
        invalid payload closes the session either way. A unit that lands for a
        scope already spilled is dropped with one warning; the session records on.
        """
        session = self._ctx.session
        actions = session.actions
        if actions is None or not session.config.action_capture:
            return
        if item.stage_id not in self._ctx.plugin.action_capture_stage_ids():
            return
        payload = item.context.segment_capture_payload
        if payload is None:
            if not item.context.segment_unit_bearing:
                logger.info(
                    "duplex action capture step without payload: session=%s stage=%s request=%s",
                    session.session_id,
                    item.stage_id,
                    item.request_id,
                )
                return
            await self._fail_action_capture(
                f"capture delivery without payload: stage={item.stage_id} request={item.request_id}"
            )
            return
        try:
            index = actions.ingest(
                payload,
                epoch=expected_epoch,
                turn_id=item.context.identity.fence.turn_id,
                response_id=session.active_response_id,
                stage_id=item.stage_id,
                input_modality="",
            )
        except (ActionLedgerError, ActionPayloadError) as exc:
            await self._fail_action_capture(str(exc))
        else:
            if index < 0:
                logger.warning(
                    "duplex action capture payload dropped: its sealed scope was spilled: "
                    "session=%s stage=%s request=%s",
                    session.session_id,
                    item.stage_id,
                    item.request_id,
                )

    async def _fail_action_capture(self, message: str, *, code: str | None = None) -> None:
        error_code = code if code is not None else "action_capture_invalid"
        logger.error("duplex action capture failed session=%s: %s", self._ctx.session.session_id, message)
        self._out.emit_error(error_code, f"Action capture failed: {message}", retryable=False)
        try:
            await self._close_from_runtime("action_capture_invalid")
        except Exception:
            logger.exception("closing the session after an action-capture failure failed")

    async def _on_stage_output_item(self, item: StageOutput) -> CommittedInputContinuation | None:
        session = self._ctx.session
        if session.state == DuplexSessionState.CLOSED or self._ctx.run.closing:
            return None
        expected_epoch = item.context.identity.fence.epoch
        if session.epoch != expected_epoch:
            return None
        if session.lease.terminal_reason is not None:
            # Lease already closed/expired: the output belongs to a dead session.
            return None
        session.touch_lease(DuplexLeaseActivity.MODEL_OUTPUT)
        pending_capture_error = session.capture_pending_error
        if pending_capture_error is not None:
            session.capture_pending_error = None
            pending_code = session.capture_pending_error_code
            session.capture_pending_error_code = None
            await self._fail_action_capture(pending_capture_error, code=pending_code)
            return None
        if item.capture_only:
            # After the epoch/lease guards and before any data-plane check: a
            # closed request still delivers its final unit here.
            await self._ingest_action_capture(item, expected_epoch)
            return None
        if self._ctx.plugin.data_plane.is_terminal(item.request_id):
            return None
        if self._out.auto_responds():
            active_request_id = session.active_request_id
            if active_request_id is not None and active_request_id != item.request_id:
                if not (
                    session.capabilities.supports_concurrent_turn_requests
                    and session.is_draining_request(item.request_id)
                ):
                    return None
        if item.input_transcript:
            # This runs on the same mailbox as conversation edits and cancel,
            # after the request's fence has been checked above.
            resource = session.request_resources.get((item.stage_id, item.request_id))
            if item.input_item_id is None or session.update_input_transcript(
                item.input_item_id,
                item.input_transcript,
                audio_part=resource.input_audio_part if resource is not None else None,
            ):
                transcript_event: dict[str, object] = {
                    "type": "input.transcribed",
                    "transcript": item.input_transcript,
                    "epoch": expected_epoch,
                }
                if item.input_item_id is not None:
                    transcript_event["realtime_item_id"] = item.input_item_id
                self._out.emit(transcript_event)
        pending_transcription = self._input_transcriptions.get(item.request_id)
        if pending_transcription is not None:
            if not item.context.segment_finished:
                return None
            return await self.finish_input_transcription(item)
        if not item.project_output:
            # Pass-through ASR belongs to the user, not the assistant output
            # projector. Its metrics and transcript still use this mailbox.
            return None
        runtime_config = self._ctx.plugin.runtime_config_after_model_output(
            dict(session.runtime_config),
            item.context.segment_output_metadata,
        )
        if runtime_config is not None:
            session.replace_runtime_config(runtime_config)
        fast_path = self._note_fast_path(item)
        ack_path = self._note_ack_path(item)
        engine_output = self._build_stage_output(item)
        drain_result = {"data_plane_outputs": [engine_output]}
        close_reason, emitted_response = await self._send_model_output_events(
            drain_result,
            expected_epoch=expected_epoch,
            model_turn_id=item.context.model_turn_id,
            projects_intermediate=item.stage_id < item.context.final_stage_id,
        )
        if self._ctx.run.closing:
            return None
        if close_reason is not None:
            await self._close_from_runtime(close_reason)
            return None
        finished = self._data_plane_outputs_finished(drain_result)
        # Intermediate-stage projection finishing means text is done, not the duplex turn.
        # Closing the stream here drops later Code2Wav chunks / next-turn bind.
        # Clear the stream on the real final even when the projector emitted
        # nothing (e.g. a fast tool result already cleared active_request_id).
        if finished and not self._out.auto_responds() and item.stage_id >= item.context.final_stage_id:
            self._ctx.plugin.data_plane.close_stream(item.request_id)
            if self._ctx.run.stream_request_id == item.request_id:
                self._ctx.run.stream_request_id = None
            # A silent final must not end the response. A continuation for a
            # response that has already been replaced must not close the newer one.
            response_id = session.active_response_id
            if emitted_response and response_id is not None:
                self._ctx.services.spawn(
                    self.maybe_continue_response(expected_epoch=expected_epoch, expected_response_id=response_id),
                    name="duplex-continue",
                )
        if fast_path:
            # The frame's own fence names the turn to append into: a tool call
            # can start before the model speaks, and then no response exists to
            # take the turn from.
            turn_id = item.context.model_turn_id
            if turn_id is None:
                turn_id = item.context.identity.fence.turn_id
            self._ctx.services.spawn(
                self._continue_fast_path(
                    request_id=item.request_id,
                    expected_epoch=expected_epoch,
                    model_turn_id=turn_id,
                ),
                name="duplex-fast-path",
            )
        if ack_path:
            turn_id = item.context.model_turn_id
            if turn_id is None:
                turn_id = item.context.identity.fence.turn_id
            self._ctx.services.spawn(
                self._continue_ack_path(
                    request_id=item.request_id,
                    expected_epoch=expected_epoch,
                    model_turn_id=turn_id,
                ),
                name="duplex-ack-path",
            )
        return None

    async def finish_input_transcription(
        self, item: StageOutput, *, abandon: bool = False
    ) -> CommittedInputContinuation | None:
        session = self._ctx.session
        pending = self._input_transcriptions.pop(item.request_id, None)
        self._ctx.plugin.data_plane.close_stream(item.request_id)
        # Local bindings can be pruned independently of the stage request.
        # Cleanup is idempotent, including after submission compensation.
        await self._ctx.stage_port.cleanup([item.request_id], abort=abandon and not item.context.segment_finished)
        if (
            session.epoch != item.context.identity.fence.epoch
            or session.state != DuplexSessionState.OPEN
            or self._ctx.run.closing
        ):
            return None
        session.request_resources.pop((item.stage_id, item.request_id), None)
        session.clear_request(item.request_id)
        session.complete_model_turn(item.context.identity.fence.turn_id)
        if self._ctx.run.stream_request_id == item.request_id:
            self._ctx.run.stream_request_id = None
        if abandon or pending is None:
            return None
        return replace(pending, payload={**pending.payload, "duplex_turn_id": session.turn_id})

    async def _send_model_output_events(
        self,
        result: object,
        *,
        expected_epoch: int | None = None,
        model_turn_id: int | None = None,
        projects_intermediate: bool = False,
    ) -> tuple[str | None, bool]:
        session = self._ctx.session
        if self._ctx.run.closing or (expected_epoch is not None and session.epoch != expected_epoch):
            return None, False
        close_reason: str | None = None
        emitted_response = False
        published_request_ids: set[str] = set()
        request_id, _ = duplex_data_plane_request_info(result) if isinstance(result, dict) else (None, None)
        if self._ctx.plugin.data_plane.is_terminal(request_id):
            return None, False
        if request_id is not None and session.active_request_id is None:
            session.bind_request(request_id)
        context = self._runtime_data_plane_context()
        if isinstance(context, DuplexDataPlaneContext) and (model_turn_id is not None or projects_intermediate):
            context = replace(
                context,
                model_turn_id=context.model_turn_id if model_turn_id is None else model_turn_id,
                projects_intermediate=projects_intermediate or context.projects_intermediate,
            )
        for model_result in self._ctx.plugin.data_plane.project(result, context=context):
            # Consume the projector even when discarding output: cumulative
            # token/audio cursors must not replay the cancelled reply later.
            run = self._ctx.run
            result_turn = coerce_int(model_result.get("model_turn_id"))
            if model_result.get("interruption_completed") is True and run.interruption_pending:
                run.pending_interruptions -= 1
                self._deferred_text_listen = None
                if result_turn is not None:
                    run.interrupted_through_turn = (session.epoch, result_turn)
                    # A later input can already be inside submit(). The model
                    # turn changes now; the accepted input fence changes when
                    # the ordered append commits, so it cannot invalidate an
                    # in-flight reservation and abort the resident request.
                    session.complete_model_turn(result_turn, advance_input_fence=False)
                    if run.interruption_pending:
                        continue
                    self._advance_queued_unit_turns(session.turn_id)
                    if session.active_response_id is not None:
                        # Text or an explicit commit/create can reserve the next reply
                        # while controls are pending. Keep that response and
                        # its options, but replace the cancelled turn captured
                        # at admission with the model-confirmed next turn.
                        session.bind_response_turn(session.turn_id)
                continue
            interrupted = run.interrupted_through_turn
            stale_turn = (
                interrupted is not None
                and interrupted[0] == session.epoch
                and (
                    (result_turn is not None and result_turn <= interrupted[1])
                    or (model_turn_id is not None and model_turn_id <= interrupted[1])
                )
            )
            # A cancelled unit can hit its length cap after the next response
            # has been reserved. Request-wide errors still need reporting.
            request_error = "error_code" in model_result and result_turn is None
            if (run.interruption_pending or stale_turn) and not request_error:
                continue
            close_reason_for_result, did_emit = await self._send_one_model_output_event(
                model_result,
                expected_epoch=expected_epoch,
                stage_turn_id=model_turn_id,
                published_request_ids=published_request_ids,
            )
            emitted_response = emitted_response or did_emit
            close_reason = close_reason or close_reason_for_result
            if self._ctx.run.closing or (expected_epoch is not None and session.epoch != expected_epoch):
                return None, emitted_response
        bootstrap_request_id = session.active_request_id
        if bootstrap_request_id is not None and bootstrap_request_id in published_request_ids:
            self._bootstrap_ack_path(
                request_id=bootstrap_request_id,
                expected_epoch=expected_epoch,
                model_turn_id=model_turn_id,
            )
        pending = self._deferred_text_listen
        if pending is not None and session.active_response_id is None and not self._ctx.run.interruption_pending:
            self._deferred_text_listen = None
            pending_epoch, pending_result = pending
            pending_turn = coerce_int(pending_result.get("model_turn_id"))
            if pending_epoch == session.epoch and pending_turn is not None and pending_turn >= session.turn_id:
                pending_close, pending_emitted = await self._send_one_model_output_event(
                    pending_result, expected_epoch=pending_epoch, replaying_listen=True
                )
                close_reason = close_reason or pending_close
                emitted_response = emitted_response or pending_emitted
        return close_reason, emitted_response

    def _fail_response_from_model_error(self, model_result: dict[str, object]) -> None:
        """Report a data-plane error and fail the response it interrupted."""
        session = self._ctx.session
        response_id = session.active_response_id
        # The failed request is not decoding the call any more, so its frames
        # stop replacing the client's.
        self._ctx.run.fast_path_active = False
        self._ctx.run.fast_path_dropped_frames = 0
        self._ctx.run.ack_path_active = False
        self._out.emit_error(
            str(model_result.get("error_code")),
            str(model_result.get("error") or "Duplex native data-plane error"),
        )
        if self._ctx.run.closing or response_id is None:
            return
        self._stash_text_only_stage_metrics(model_result)
        session.end_response(commit_text=False)
        session.release_zero_audio_response(response_id)
        settle_response_runtime(self._ctx.plugin, session, committed=False, response_id=response_id, release_owner=True)
        self._out.emit(
            {
                "type": "response.done",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": session.epoch,
                "committed": False,
                "status": "failed",
                "status_details": {"type": "failed", "reason": model_result.get("error_code")},
                "playback": session.playback.as_dict(),
            }
        )

    def _complete_model_turn_without_output(
        self,
        model_result: dict[str, object],
        *,
        model_turn_id: int | None,
        data_plane_request_id: object,
    ) -> bool:
        """The model ended its turn with nothing to say.

        Returns whether an event was emitted: an auto-response session reports
        the decision as a listen, a turn-based one simply releases the request.
        """
        session = self._ctx.session
        data_plane = self._ctx.plugin.data_plane
        auto_response = self._out.auto_responds()
        if isinstance(data_plane_request_id, str):
            if not auto_response and data_plane_request_id == session.active_request_id:
                session.clear_request()
            if not auto_response:
                data_plane.mark_terminal(data_plane_request_id)
        if model_turn_id is not None:
            session.complete_model_turn(model_turn_id)
        if not auto_response:
            return False
        self._ctx.model_state.clear_continuation()
        payload = {
            "type": "response.listen",
            "session_id": session.session_id,
            "epoch": session.epoch,
            "reason": "model_turn_completed_without_output",
            "model_listen": True,
        }
        self._attach_runtime_metadata(payload, model_result)
        self._out.emit(payload)
        return True

    async def _release_ephemeral_request(
        self, request_id: object, *, whole_turn: bool = False, abort_prewarmed: bool = False
    ) -> None:
        """Drop orchestrator state for a finished non-resumable stage request.

        Resident Stage0 stays bound. Intermediate text must not call this;
        only a completed turn (final stage, silent short-circuit, or a
        draining TTS request) does. ``whole_turn`` also drops the other stage
        ids of this turn. A request still marked draining is left registered.
        ``abort_prewarmed`` is for a turn that skipped its downstream stages:
        their async-chunk prewarmed requests never get a chunk. Every released
        id of the turn is aborted; for the already finished ones that is a
        no-op, and the prewarmed ones stop waiting for the input-wait deadline.
        """
        if not isinstance(request_id, str) or not request_id:
            return
        session = self._ctx.session
        if session.capabilities.supports_core_resumable_request:
            return
        if session.is_draining_request(request_id):
            # A draining request is still feeding its TTS stages, so nothing it
            # prewarmed is idle. Only sessions with concurrent turn requests drain.
            await self._ctx.stage_port.cleanup([request_id])
            return
        release_ids = [request_id]
        if whole_turn:
            candidate_ids = [rid for _stage_id, rid in session.request_resources]
            for candidate in duplex_same_turn_request_ids(request_id, candidate_ids):
                if candidate not in release_ids and not session.is_draining_request(candidate):
                    release_ids.append(candidate)
        session.release_resources_for_request_ids(release_ids)
        if self._ctx.run.stream_request_id in release_ids:
            self._ctx.run.stream_request_id = None
        try:
            if abort_prewarmed:
                await self._abort_request(release_ids, notify=False)
        finally:
            await self._ctx.stage_port.cleanup(release_ids)

    def _terminal_listen_turn_id(
        self,
        model_result: dict[str, object],
        *,
        model_turn_id: int | None,
        data_plane_request_id: object,
    ) -> int | None:
        """Resolve the turn ended by an auto-response terminal listen, or None."""
        if not self._out.auto_responds() or model_result.get("end_of_turn") is not True:
            return None
        if model_turn_id is not None:
            return model_turn_id
        return duplex_turn_id_from_request_id(data_plane_request_id if isinstance(data_plane_request_id, str) else None)

    async def _on_model_listen(
        self,
        model_result: dict[str, object],
        *,
        model_turn_id: int | None,
        data_plane_request_id: object,
        expected_epoch: int | None,
    ) -> tuple[str | None, bool]:
        """Continue a non-terminal listen or finish the listening response.

        Auto-response terminal listens complete the model turn before abort.
        """
        session = self._ctx.session
        model_state = self._ctx.model_state
        data_plane = self._ctx.plugin.data_plane
        auto_response = self._out.auto_responds()
        close_reason: str | None = None
        emitted_response = False
        if self._ctx.run.fast_path_active or self._ctx.run.ack_path_active:
            # token does not mean the model is listening, and the step is
            # already scheduled by the output handler.
            return close_reason, emitted_response
        if (
            auto_response
            and model_result.get("continue_with_partial_input") is True
            and model_turn_id is not None
            and session.active_response_turn_id is not None
            and model_turn_id > session.active_response_turn_id
        ):
            # The empty next-turn unit has no Talker output to wait for, but
            # the previous response still owns its outstanding tail audio.
            # Replay this listen after that response ends, on the same mailbox.
            self._deferred_text_listen = (session.epoch, model_result)
            return close_reason, emitted_response
        self._end_active_response_before_future_model_turn(model_turn_id=model_turn_id)
        if self._ctx.run.closing:
            return close_reason, emitted_response
        if (
            auto_response
            and session.active_response_id is None
            and model_result.get("continue_with_partial_input") is True
            and model_turn_id is not None
        ):
            # Text can start a new model turn while the previous Talker drains,
            # and its first unit can be empty. Reserve its own response before
            # scheduling that unit's continuation.
            if model_turn_id > session.turn_id:
                session.complete_model_turn(model_turn_id - 1)
            opened_response_id = session.begin_response(turn_id=model_turn_id)
            self._out.emit(self.response_created_payload(opened_response_id, epoch=session.epoch))
        if (
            session.active_response_id is not None
            and model_turn_id is not None
            and not session.active_response_accepts_model_turn(model_turn_id)
        ):
            return close_reason, emitted_response
        active_response_id = session.active_response_id
        if active_response_id is not None:
            self._stash_text_only_stage_metrics(model_result)
        auto_continuations_remaining = active_response_id is None or self.response_continuations_remaining(
            active_response_id
        )
        non_terminal_auto_listen = (
            auto_response
            and active_response_id is not None
            and session.active_request_id is not None
            and model_result.get("end_of_turn") is not True
            and auto_continuations_remaining
        )
        if non_terminal_auto_listen:
            self._ctx.services.spawn(
                self.maybe_continue_response(expected_epoch=expected_epoch), name="duplex-continue"
            )
            return close_reason, emitted_response
        # A resident request never finishes: clearing it here would leave an
        # explicit text response open forever, so continue it instead.
        if (
            not auto_response
            and not session.capabilities.emits_audio
            and session.capabilities.supports_core_resumable_request
            and active_response_id is not None
            and isinstance(data_plane_request_id, str)
            and data_plane_request_id == session.active_request_id
            and model_result.get("end_of_turn") is not True
        ):
            self._ctx.services.spawn(
                self.maybe_continue_response(
                    expected_epoch=expected_epoch,
                    expected_response_id=active_response_id,
                    finished_segment=True,
                    finished_request_id=data_plane_request_id,
                ),
                name="duplex-continue",
            )
            return close_reason, emitted_response
        if not auto_response and data_plane_request_id == session.active_request_id:
            session.clear_request()
        model_listen = model_result.get("model_listen")
        if not isinstance(model_listen, bool):
            model_listen = model_result.get("reason") in {None, "", "model_listen"}
        response_id = session.active_response_id
        if isinstance(data_plane_request_id, str) and not auto_response:
            data_plane.mark_terminal(data_plane_request_id)
        emitted_response = True
        payload = {
            "type": "response.listen",
            "session_id": session.session_id,
            "epoch": session.epoch,
            "reason": model_result.get("reason") or "model_listen",
            "model_listen": model_listen,
        }
        if response_id is not None:
            payload["response_id"] = response_id
        ended_turn_id = self._terminal_listen_turn_id(
            model_result, model_turn_id=model_turn_id, data_plane_request_id=data_plane_request_id
        )
        self._attach_runtime_metadata(payload, model_result)
        self._out.emit(payload)
        if self._ctx.run.closing:
            return close_reason, emitted_response
        if ended_turn_id is not None:
            # Complete the silent turn before abort so the next append uses a new turn.
            model_state.clear_continuation()
            session.complete_model_turn(ended_turn_id)
            bound_turn_id = session.active_response_turn_id
            if response_id is None and bound_turn_id is not None and bound_turn_id <= ended_turn_id:
                session.bind_response_turn(None)
        if model_result.get("abort_data_plane_request") is True and isinstance(data_plane_request_id, str):
            # stage_port.abort_requests expects a list of ids; a bare str is
            # iterated as characters and never matches the prewarmed binding.
            await self._abort_request([data_plane_request_id], notify=False)
            if self._ctx.run.closing:
                return close_reason, emitted_response
        if response_id is not None and session.active_response_id == response_id:
            can_continue = (
                session.active_request_id is not None or not session.capabilities.supports_core_resumable_request
            )
            if not auto_response and can_continue and self.response_continuations_remaining(response_id):
                self._ctx.services.spawn(
                    self.maybe_continue_response(expected_epoch=expected_epoch), name="duplex-continue"
                )
                # Continuation closes the response; it does not release the
                # finished non-resumable request. Do that here so this early
                # return does not leak orchestrator / manager state.
                await self._release_ephemeral_request(data_plane_request_id)
                return close_reason, emitted_response
            if auto_response:
                model_state.clear_continuation()
                if ended_turn_id is None and not auto_continuations_remaining:
                    completed_turn_id = model_turn_id
                    if completed_turn_id is None:
                        completed_turn_id = session.active_response_turn_id
                    if completed_turn_id is not None:
                        session.complete_model_turn(completed_turn_id)
            continuation_limited = auto_response and ended_turn_id is None and not auto_continuations_remaining
            should_commit = not continuation_limited and self.should_commit_response_to_history(session, response_id)
            committed_message = session.end_response(commit_text=should_commit, preserve_request=auto_response)
            committed = self._settle_finished_response(
                session,
                response_id,
                should_commit=should_commit,
                committed_message=committed_message,
            )
            done: dict[str, object] = {
                "type": "response.done",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": session.epoch,
                "committed": committed,
                "playback": session.playback.as_dict(),
            }
            if continuation_limited:
                done["status"] = "incomplete"
                done["status_details"] = {"type": "incomplete", "reason": "continuation_limit"}
            self._out.emit(done)
        await self._release_ephemeral_request(data_plane_request_id, whole_turn=True)
        return close_reason, emitted_response

    async def _finish_ephemeral_tool_call_turn(
        self,
        model_result: Mapping[str, object],
        function_call: Mapping[str, object],
        *,
        data_plane_request_id: str | None,
    ) -> None:
        """Publish and free a non-resumable turn whose only output is a function call.

        ``auto_response`` keeps ``active_request_id`` after a normal completion,
        and the function-call branch never reaches that completion. A later
        ``response.create`` then returns without starting the tool follow-up.

        The call is published inside the response it ends. A ``response.done``
        without the call reads as a finished turn, and a client may start the
        next turn before the tool follow-up.
        """
        session = self._ctx.session
        response_id = session.active_response_id
        if response_id is not None:
            session.end_response(commit_text=False, preserve_request=False)
        else:
            session.clear_request()
        model_turn_id = coerce_int(model_result.get("model_turn_id"))
        await self._expose_function_call(
            function_call,
            response_id=response_id,
            model_turn_id=model_turn_id,
            request_id=data_plane_request_id,
        )
        if response_id is not None:
            self._out.emit(
                {
                    "type": "response.done",
                    "session_id": session.session_id,
                    "response_id": response_id,
                    "epoch": session.epoch,
                    "committed": False,
                    "playback": session.playback.as_dict(),
                }
            )
        if isinstance(data_plane_request_id, str):
            data_plane = self._ctx.plugin.data_plane
            mark_terminal = getattr(data_plane, "mark_terminal", None)
            if callable(mark_terminal):
                mark_terminal(data_plane_request_id)
            await self._abort_request([data_plane_request_id], notify=False)
        if model_turn_id is not None:
            session.complete_model_turn(model_turn_id)
        await self._release_ephemeral_request(data_plane_request_id, whole_turn=True)

    def _note_function_call_decision(self) -> None:
        session = self._ctx.session
        runtime = self._ctx.plugin.note_function_call_decision(session.runtime_config)
        if runtime is not None:
            session.replace_runtime_config(runtime)

    async def _expose_function_call(
        self,
        function_call: Mapping[str, object],
        *,
        response_id: str | None = None,
        model_turn_id: int | None = None,
        request_id: str | None = None,
    ) -> None:
        """Register a recognized call before publishing it.

        Parsing stays in the model plugin. The session ledger is the admission
        book. After the origin is stored, a plugin that splices the result into
        history can record where the call sat. ``response_id`` publishes the
        call inside that response; without it the call gets its own response.
        """
        session = self._ctx.session
        self._note_function_call_decision()
        call_id, name = function_call.get("call_id"), function_call.get("name")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            self._out.emit_error("invalid_function_call", _MISSING_CALL_ID)
            return
        arguments = function_call.get("arguments", "")
        if not isinstance(arguments, str):
            self._out.emit_error("invalid_function_call", _ARGUMENTS_MUST_BE_JSON)
            return
        blocked_by = self._ctx.tool_calls.blocked_by(name, arguments)
        blocker = None
        if blocked_by is not None:
            blocker = self._emit_suppression(name, arguments, blocked_by)
            if blocker is not None and blocker.is_pending:
                return
        validate_overlap = getattr(self._ctx.plugin, "validate_tool_call_overlap", None)
        if validate_overlap is not None:
            pending = self._ctx.tool_calls.first_pending_origin()
            if pending is not None:
                try:
                    validate_overlap(session.runtime_config, pending.arguments, arguments)
                except DuplexRuntimeConfigError as exc:
                    if blocked_by is None:
                        self._out.emit_error(exc.code, str(exc))
                    await self._close_from_runtime("tool_call_lifecycle")
                    return
        if blocked_by is not None:
            await self._notify_suppressed_call(call_id, name, arguments, blocker)
            return
        item_id = f"item_{uuid.uuid4().hex}"
        response_id = response_id or f"resp_{uuid.uuid4().hex}"
        try:
            self._ctx.tool_calls.register(
                ToolCallOrigin(
                    call_id=call_id,
                    epoch=session.epoch,
                    turn_id=session.turn_id,
                    response_id=response_id,
                    item_id=item_id,
                    name=name,
                    arguments=arguments,
                )
            )
        except ToolCallRegistrationError as exc:
            self._out.emit_error(exc.code, str(exc))
            if exc.code == "resource_exhausted":
                self._ctx.tool_calls.mark_pending_overlap()
            else:
                await self._close_from_runtime("tool_call_lifecycle")
            return
        try:
            history_len, source_id = session.tool_history_anchor(request_id)
            updated_runtime = self._ctx.plugin.note_published_function_call(
                session.runtime_config,
                call_id=call_id,
                history_len=history_len,
                source_id=source_id,
                name=name,
            )
        except Exception:
            # The call is already in the ledger and the client has not seen it.
            # Leaving it pending would time out a call that was never published.
            logger.exception("Failed to record a published function call")
            self._out.emit_error(
                "tool_call_registration_failed",
                "the session could not record a published function call",
            )
            await self._close_from_runtime("tool_call_lifecycle")
            return
        if updated_runtime is not None:
            session.replace_runtime_config(updated_runtime)
        event: dict[str, object] = {
            "type": "function_call.done",
            "session_id": session.session_id,
            "epoch": session.epoch,
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "item_id": item_id,
            "response_id": response_id,
        }
        if session.capabilities.supports_input_processing_ack and model_turn_id is not None:
            event["model_turn_id"] = model_turn_id
        self._out.emit(event)

    def _emit_suppression(self, name: str, arguments: str, blocked_by: str) -> ToolCall | None:
        """Report a repeat to the client even when its model notice cannot fit."""
        session = self._ctx.session
        blocker = self._ctx.tool_calls.record(blocked_by)
        self._out.emit(
            {
                "type": "function_call.suppressed",
                "session_id": session.session_id,
                "epoch": session.epoch,
                "name": name,
                "arguments": arguments,
                "blocked_by_call_id": blocked_by,
                "blocked_by_state": blocker.state.value if blocker is not None else None,
            }
        )
        return blocker

    async def _notify_suppressed_call(self, call_id: str, name: str, arguments: str, blocker: ToolCall | None) -> None:
        """Only abandoned calls get a notice. A pending call's result may still arrive."""
        session = self._ctx.session
        origin = ToolCallOrigin(
            call_id=call_id,
            epoch=session.epoch,
            turn_id=session.turn_id,
            response_id=None,
            item_id=f"item_{uuid.uuid4().hex}",
            name=name,
            arguments=arguments,
        )
        overlaps_pending = self._ctx.tool_calls.mark_pending_overlap()
        try:
            updated_runtime = self._ctx.plugin.runtime_config_for_abandoned_tool_call(
                session.config,
                copy.deepcopy(dict(session.runtime_config)),
                ToolCallAbandonment(
                    origin,
                    ToolCallAbandonReason.SUPPRESSED,
                    overlapped=overlaps_pending or (blocker is not None and blocker.overlapped),
                ),
                history_len=len(session.history),
            )
        except Exception:
            logger.exception("Failed to tell the model a repeated function call was refused")
            self._out.emit_error(
                "tool_call_settlement_failed",
                "the session could not apply a tool-call terminal decision",
            )
            await self._close_from_runtime("tool_call_lifecycle")
            return
        if updated_runtime is not None:
            session.replace_runtime_config(copy.deepcopy(updated_runtime))

    async def _send_one_model_output_event(
        self,
        model_result: dict[str, object],
        *,
        expected_epoch: int | None = None,
        replaying_listen: bool = False,
        stage_turn_id: int | None = None,
        published_request_ids: set[str] | None = None,
    ) -> tuple[str | None, bool]:
        session = self._ctx.session
        data_plane = self._ctx.plugin.data_plane
        close_reason: str | None = None
        emitted_response = False
        if self._ctx.run.closing or (expected_epoch is not None and session.epoch != expected_epoch):
            return close_reason, emitted_response
        data_plane_request_id = model_result.get("data_plane_request_id")
        if isinstance(data_plane_request_id, str) and data_plane.is_terminal(data_plane_request_id):
            return close_reason, emitted_response
        auto_response = self._out.auto_responds()
        draining = session.is_draining_request(
            data_plane_request_id if isinstance(data_plane_request_id, str) else None
        )
        stream_request_id = getattr(self._ctx.run, "stream_request_id", None)
        active_request_matches = (
            session.active_request_id == data_plane_request_id
            or stream_request_id == data_plane_request_id
            or (auto_response and session.active_request_id is None)
        )
        if isinstance(data_plane_request_id, str) and not active_request_matches and not draining:
            return close_reason, emitted_response
        if model_result.get("function_call_rejected") is True:
            model_result = dict(model_result)
            model_result.pop("function_call_rejected", None)
            self._note_function_call_decision()
            run = self._ctx.run
            if (
                isinstance(model_result.get("error_code"), str)
                and data_plane_request_id is not None
                and data_plane_request_id == session.active_request_id
                and run.ack_path_active
                and run.ack_path_config_revision == run.ack_config_revision
            ):
                self._out.emit_error(
                    str(model_result["error_code"]), str(model_result.get("error") or "Invalid tool call")
                )
                return close_reason, True
        if isinstance(model_result.get("error_code"), str):
            self._fail_response_from_model_error(model_result)
            if model_result.get("end_of_turn") is True and not session.capabilities.supports_core_resumable_request:
                # A failed ephemeral turn owns the same stage resources as a
                # successful one. Release them before accepting another turn.
                self._complete_model_turn_without_output(
                    model_result,
                    model_turn_id=coerce_int(model_result.get("model_turn_id")),
                    data_plane_request_id=data_plane_request_id,
                )
                await self._release_ephemeral_request(
                    data_plane_request_id,
                    whole_turn=True,
                    abort_prewarmed=model_result.get("abort_data_plane_request") is True,
                )
            return close_reason, True
        function_call = _recognized_function_call(self._ctx.plugin, model_result)
        if function_call is _INVALID_FUNCTION_CALL:
            self._out.emit_error(
                "invalid_function_call",
                _invalid_function_call_message(self._ctx.plugin, model_result),
            )
            return close_reason, True
        if isinstance(function_call, dict):
            request_id = data_plane_request_id if isinstance(data_plane_request_id, str) else None
            if published_request_ids is not None and request_id is not None:
                published_request_ids.add(request_id)
            if (
                not session.capabilities.supports_core_resumable_request
                and self._ctx.plugin.function_call_releases_turn(model_result)
            ):
                # The call is the whole turn. response.create for the tool
                # result is dropped while this request id is still bound, and
                # this branch returns before the normal end-of-turn release.
                await self._finish_ephemeral_tool_call_turn(
                    model_result,
                    function_call,
                    data_plane_request_id=request_id,
                )
            else:
                # A spoken prefix already owns this response. Publishing the
                # call into a fresh response completes that response at once,
                # and the proxy's follow-up response.create then hits
                # response_already_active while speech is still playing.
                speech_response_id = session.active_response_id
                await self._expose_function_call(
                    function_call,
                    request_id=request_id,
                    response_id=speech_response_id if isinstance(speech_response_id, str) else None,
                    model_turn_id=coerce_int(model_result.get("model_turn_id")),
                )
            return close_reason, True
        model_turn_id = coerce_int(model_result.get("model_turn_id"))
        if model_result.get("continue_with_partial_input") is True and model_turn_id is not None:
            self._ctx.run.partial_input_continuation_turn = (session.epoch, model_turn_id)
        if model_result.get("observes_first_text") is True:
            text = model_result.get("text")
            origin = model_result.get("ttft_origin")
            if isinstance(text, str) and text:
                session.mark_turn_first_text(
                    coerce_int(model_result.get("model_turn_id")),
                    observed_at_s=session._clock(),
                    origin=origin if isinstance(origin, str) else None,
                )
        if model_result.get("requires_stage_handoff") is True or model_result.get("requires_tts_stage") is True:
            # Reserve the protocol response only when Stage1 emits text/audio.
            return close_reason, False
        is_listen = model_result.get("is_listen")
        if model_result.get("is_buffering") is True or model_result.get("prefill_success") is False:
            self._record_unit_buffered()
            if model_result.get("data_plane_request_id") == session.active_request_id:
                session.clear_request()
            payload = {
                "type": "response.listen",
                "session_id": session.session_id,
                "epoch": session.epoch,
                "reason": model_result.get("reason") or "buffering",
                "model_listen": False,
                "buffering": True,
            }
            self._attach_runtime_metadata(payload, model_result)
            self._out.emit(payload)
            return close_reason, emitted_response
        if is_listen is True and not replaying_listen:
            self._record_unit_listened(
                model_result, model_turn_id=stage_turn_id if model_turn_id is None else model_turn_id
            )
        if is_listen is True and not draining:
            ended_turn_id = self._terminal_listen_turn_id(
                model_result, model_turn_id=model_turn_id, data_plane_request_id=data_plane_request_id
            )
            if ended_turn_id is not None and ended_turn_id < session.turn_id:
                # Drop completed-turn listens before committing model context.
                return close_reason, emitted_response
        context_text = model_result.get("model_context_text")
        if isinstance(context_text, str) and isinstance(data_plane_request_id, str):
            self._ctx.plugin.commit_model_context(
                session_id=duplex_session_id_from_request_id(data_plane_request_id),
                assistant_text=context_text,
            )
        if is_listen is True:
            return await self._on_model_listen(
                model_result,
                model_turn_id=model_turn_id,
                data_plane_request_id=data_plane_request_id,
                expected_epoch=expected_epoch,
            )

        text = model_result.get("text")
        audio = model_result.get("audio_data", model_result.get("audio"))
        end_of_turn = bool(model_result.get("end_of_turn", False))
        has_text = isinstance(text, str) and bool(text)
        has_audio = isinstance(audio, str) and bool(audio)
        if not has_text and not has_audio and not end_of_turn:
            tts_segment_ended = (
                model_result.get("stage_role") == "tts" and model_result.get("abort_data_plane_request") is True
            )
            if tts_segment_ended and (not draining or model_turn_id is not None):
                self._record_unit_audio_progress(
                    turn_id=model_turn_id,
                    previous_sent_ms=None,
                    mark_duration_ms=None,
                    segment_ended=True,
                    exact_turn_only=draining,
                )
            text_unit_ended = model_result.get("segment_complete") is True
            auto_continues = auto_response and (model_turn_id is not None or session.active_response_id is not None)
            # Without a TTS stage, unit ends are the only thing that continues an explicit response.
            if (tts_segment_ended and auto_continues) or (
                text_unit_ended and (auto_continues or session.active_response_id is not None)
            ):
                if (
                    not draining
                    and model_turn_id is not None
                    and self._ctx.run.partial_input_continuation_turn == (session.epoch, model_turn_id)
                ):
                    # A text unit can contain only a speech decision and a
                    # chunk terminator. Its empty Talker boundary needs the
                    # same response ownership as a direct empty text unit,
                    # including waiting for the previous response's tail.
                    return await self._on_model_listen(
                        dict(model_result, is_listen=True, model_listen=False, continue_with_partial_input=True),
                        model_turn_id=model_turn_id,
                        data_plane_request_id=data_plane_request_id,
                        expected_epoch=expected_epoch,
                    )
                request_key = data_plane_request_id if isinstance(data_plane_request_id, str) else None
                draining_response_id = (
                    session.response_id_for_request(request_key) if session.is_draining_request(request_key) else None
                )
                self._ctx.services.spawn(
                    self.maybe_continue_response(
                        expected_epoch=expected_epoch,
                        expected_model_turn_id=model_turn_id,
                        expected_response_id=draining_response_id or session.active_response_id,
                        finished_segment=True,
                        finished_request_id=request_key,
                    ),
                    name="duplex-continue",
                )
            # A unit forwarded to _on_model_listen above is attributed there, once.
            # Like a listen, an empty unit with no open response is not held for the next one.
            if session.active_response_id is not None:
                self._stash_text_only_stage_metrics(model_result)
            return close_reason, emitted_response
        request_key = data_plane_request_id if isinstance(data_plane_request_id, str) else None
        draining_response_id = (
            session.response_id_for_request(request_key) if session.is_draining_request(request_key) else None
        )
        if (
            end_of_turn
            and not has_text
            and not has_audio
            and session.active_response_id is None
            and draining_response_id is None
        ):
            if model_result.get("stage_role") == "tts" and (model_turn_id is None or model_turn_id >= session.turn_id):
                self._record_unit_audio_progress(
                    turn_id=model_turn_id,
                    previous_sent_ms=None,
                    mark_duration_ms=None,
                    segment_ended=True,
                )
            emitted_response = self._complete_model_turn_without_output(
                model_result,
                model_turn_id=model_turn_id,
                data_plane_request_id=data_plane_request_id,
            )
            await self._release_ephemeral_request(
                data_plane_request_id,
                whole_turn=True,
                abort_prewarmed=model_result.get("abort_data_plane_request") is True,
            )
            return close_reason, emitted_response
        if (
            draining_response_id is None
            and session.active_response_id is None
            and model_turn_id is not None
            and model_turn_id < session.turn_id
        ):
            # Late audio of a completed model turn must not reserve a second response.
            # Draining requests are exempt: resolve ownership before this filter.
            return close_reason, emitted_response
        if draining_response_id is None:
            self._end_active_response_before_future_model_turn(model_turn_id=model_turn_id)
        if self._ctx.run.closing:
            return close_reason, emitted_response
        if (
            draining_response_id is None
            and session.active_response_id is not None
            and model_turn_id is not None
            and not session.active_response_accepts_model_turn(model_turn_id)
        ):
            return close_reason, emitted_response
        emitted_response = True
        response_created = False
        # Draining output keeps its request's existing response ownership;
        # it does not reserve a future response or advance the append fence.
        response_id = draining_response_id or session.active_response_id
        if response_id is None:
            if model_turn_id is not None and model_turn_id > session.turn_id:
                # Appends fence on the active response turn, so the session
                # turn must not trail it, even with auto_response disabled.
                # Close superseded turns' timing before binding the new one.
                session.complete_model_turn(model_turn_id - 1)
            response_id = session.begin_response(turn_id=model_turn_id)
            response_created = True
        response_request_metrics = session.mark_response_first_outputs(
            observed_at_s=session._clock(),
            has_text=has_text,
            has_audio=has_audio,
        )
        if response_created:
            created_payload = self.response_created_payload(response_id, epoch=session.epoch)
            if response_request_metrics:
                created_payload["response_request_metrics"] = response_request_metrics
            self._out.emit(created_payload)
            if self._ctx.run.closing:
                return close_reason, emitted_response
        stage_metrics = model_result.get("stage_metrics")
        session.add_response_stage_metrics(stage_metrics if isinstance(stage_metrics, Mapping) else None)
        # Only response.speak and audio deltas carry the running totals; copy them just for those.
        response_stage_metrics = (
            session.response_stage_metrics_snapshot() if response_created or session.capabilities.emits_audio else None
        )
        if response_created:
            speak_payload = {
                "type": "response.speak",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": session.epoch,
                "text": text if isinstance(text, str) else "",
                "end_of_turn": end_of_turn,
                "model_speak": True,
            }
            self._attach_runtime_metadata(
                speak_payload,
                model_result,
                stage_metrics=response_stage_metrics,
                response_request_metrics=response_request_metrics,
            )
            self._out.emit(speak_payload)
            if self._ctx.run.closing:
                return close_reason, emitted_response
        target_id = draining_response_id if draining_response_id not in (None, session.active_response_id) else None
        previous_sent_ms = session.playback_for_response(target_id).sent_ms
        # Transcript lengths only align text with audio; a text-only reply has none.
        emits_audio = session.capabilities.emits_audio
        text_chars_before_append = len(session.assistant_transcript(target_id)) if emits_audio else 0
        if isinstance(text, str) and text:
            if target_id is not None:
                session.append_draining_assistant_text(target_id, text)
            else:
                session.append_assistant_text(text)
        duration_ms = model_result.get("audio_duration_ms")
        mark_duration_ms = None
        mark_text_chars: int | None = len(session.assistant_transcript(target_id)) if emits_audio else None
        if model_result.get("audio_text_mark") is False:
            mark_text_chars = None
        if isinstance(duration_ms, int | float):
            mark_duration_ms = int(duration_ms)
            if model_result.get("audio_duration_is_cumulative") is not True:
                # Deltas accumulate on the response that owns this chunk.
                # session.playback is the active cursor and is 0 after overlap
                # opens the next response.
                mark_duration_ms += previous_sent_ms
        audio_text_marks = model_result.get("audio_text_marks")
        audio_text_marks = self._normalize_audio_text_marks(
            audio_text_marks if isinstance(audio_text_marks, list) else None,
            audio_offset_ms=(
                0
                if model_result.get("audio_text_marks_are_cumulative") is True
                or model_result.get("audio_duration_is_cumulative") is True
                else previous_sent_ms
            ),
            text_offset_chars=(
                0 if model_result.get("audio_text_marks_are_cumulative") is True else text_chars_before_append
            ),
        )
        session.mark_audio_sent(
            mark_duration_ms,
            text_chars=mark_text_chars if mark_duration_ms is not None else None,
            audio_text_marks=audio_text_marks,
            text_requires_complete_audio=model_result.get("text_requires_complete_audio") is True,
            audio_complete=model_result.get("audio_complete") is True,
            response_id=target_id,
        )
        if target_id is None or model_turn_id is not None:
            self._record_unit_audio_progress(
                turn_id=model_turn_id,
                previous_sent_ms=previous_sent_ms,
                mark_duration_ms=mark_duration_ms,
                segment_ended=bool(
                    (model_result.get("stage_role") == "tts" and model_result.get("abort_data_plane_request") is True)
                    or end_of_turn
                ),
                has_audio=has_audio,
                exact_turn_only=target_id is not None,
            )
        if self._ctx.history_calibration is not None and response_id is not None:
            self._ctx.history_calibration.record(target_id or response_id, model_result)
        if not emits_audio:
            if has_text:
                text_delta: dict[str, object] = {
                    "type": "response.text.delta",
                    "session_id": session.session_id,
                    "response_id": response_id,
                    "epoch": session.epoch,
                    "delta": text,
                }
                # The response may already be open, so created/speak carried no TTFT.
                # Stage metrics grow with the reply; response.done carries the final values.
                self._attach_runtime_metadata(
                    text_delta,
                    model_result,
                    response_request_metrics=response_request_metrics,
                    include_stage_metrics=False,
                )
                self._out.emit(text_delta)
        else:
            payload = {
                "type": "response.output_audio.delta",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": session.epoch,
                "text": text if isinstance(text, str) else "",
                "audio": audio if isinstance(audio, str) else "",
                "format": (
                    model_result.get("audio_format")
                    if isinstance(model_result.get("audio_format"), str)
                    else session.response_config.response_format
                ),
                "end_of_turn": end_of_turn,
                "model_speak": True,
            }
            if mark_duration_ms is not None:
                payload["audio_duration_ms"] = mark_duration_ms
            if audio_text_marks:
                payload["audio_text_marks"] = audio_text_marks
            elif mark_duration_ms is not None and mark_text_chars is not None:
                payload["audio_text_marks"] = [
                    {"text_chars": max(0, int(mark_text_chars)), "audio_end_ms": max(0, int(mark_duration_ms))}
                ]
            payload["playback"] = session.playback_for_response(target_id).as_dict()
            sample_rate_hz = model_result.get("sample_rate_hz") or model_result.get("audio_sample_rate_hz")
            if isinstance(sample_rate_hz, int | float) and int(sample_rate_hz) > 0:
                payload["sample_rate_hz"] = int(sample_rate_hz)
            self._attach_runtime_metadata(
                payload,
                model_result,
                stage_metrics=response_stage_metrics,
                response_request_metrics=response_request_metrics,
            )
            self._out.emit(payload)
        if session.perf is not None and mark_duration_ms is not None and isinstance(response_id, str):
            session.perf.record_audio(response_id=response_id, duration_ms=mark_duration_ms - previous_sent_ms)
        if self._ctx.run.closing:
            return close_reason, emitted_response
        if (
            not end_of_turn
            and model_result.get("stage_role") == "tts"
            and model_result.get("abort_data_plane_request") is True
            and auto_response
        ):
            self._ctx.services.spawn(
                self.maybe_continue_response(
                    expected_epoch=expected_epoch,
                    expected_response_id=response_id if isinstance(response_id, str) else None,
                    finished_segment=True,
                    finished_request_id=(data_plane_request_id if isinstance(data_plane_request_id, str) else None),
                ),
                name="duplex-continue",
            )
        if end_of_turn:
            data_plane_request_id = model_result.get("data_plane_request_id")
            # Prior TTS finished under its own draining response_id while a
            # newer turn already owns active_response_id — close that response.
            if (
                session.capabilities.supports_concurrent_turn_requests
                and isinstance(data_plane_request_id, str)
                and session.is_draining_request(data_plane_request_id)
            ):
                drained_response_id = session.pop_draining_request(data_plane_request_id)
                data_plane.close_stream(data_plane_request_id)
                data_plane.mark_terminal(data_plane_request_id)
                for stage_id in self._draining_stage_ids():
                    session.request_resources.pop((stage_id, data_plane_request_id), None)
                await self._release_ephemeral_request(data_plane_request_id, whole_turn=True)
                if drained_response_id is not None:
                    playback = session.playback_for_response(drained_response_id).as_dict()
                    committed = session.release_finished_drain_response(
                        drained_response_id, require_audio_complete=self._ctx.history_calibration is not None
                    )
                    if committed:
                        settle_response_runtime(
                            self._ctx.plugin, session, committed=True, response_id=drained_response_id
                        )
                    self._out.emit(
                        {
                            "type": "response.done",
                            "session_id": session.session_id,
                            "response_id": drained_response_id,
                            "epoch": session.epoch,
                            "committed": committed,
                            "status": "completed",
                            "playback": playback,
                        }
                    )
                    if session.perf is not None:
                        session.perf.end_response(drained_response_id)
                return close_reason, emitted_response
            if isinstance(data_plane_request_id, str) and not auto_response:
                data_plane.close_stream(data_plane_request_id)
                if self._ctx.run.stream_request_id == data_plane_request_id:
                    self._ctx.run.stream_request_id = None
            if isinstance(data_plane_request_id, str):
                if not auto_response and data_plane_request_id == session.active_request_id:
                    session.clear_request()
                if not auto_response:
                    data_plane.mark_terminal(data_plane_request_id)
            should_commit = self.should_commit_response_to_history(session, response_id)
            committed_message = session.end_response(commit_text=should_commit, preserve_request=auto_response)
            committed = self._settle_finished_response(
                session,
                response_id,
                should_commit=should_commit,
                committed_message=committed_message,
            )
            model_turn_id = coerce_int(model_result.get("model_turn_id"))
            if model_turn_id is not None:
                session.complete_model_turn(model_turn_id)
            self._out.emit(
                {
                    "type": "response.done",
                    "session_id": session.session_id,
                    "response_id": response_id,
                    "epoch": session.epoch,
                    "committed": committed,
                    "playback": session.playback.as_dict(),
                }
            )
            await self._release_ephemeral_request(
                data_plane_request_id,
                whole_turn=True,
                abort_prewarmed=model_result.get("abort_data_plane_request") is True,
            )
        return close_reason, emitted_response

    def _settle_finished_response(self, session, response_id, *, should_commit: bool, committed_message) -> bool:
        """Store the final history before reconciling an ACK received earlier."""
        committed = committed_message is not None
        # Inspect the cursor before finalization releases response-owned state.
        awaiting_playback = _response_awaits_playback_ack(
            session, response_id, should_commit=should_commit, committed_message=committed_message
        )
        if should_commit:
            session.register_history_item(f"item_{response_id}", committed_message)
            committed = (
                session.finalize_response_playback(
                    response_id, require_audio_complete=self._ctx.history_calibration is not None
                )
                or committed
            )
        session.release_zero_audio_response(response_id)
        settle_response_runtime(
            self._ctx.plugin,
            session,
            committed=committed,
            awaiting_playback=awaiting_playback and not committed,
            response_id=response_id if isinstance(response_id, str) else None,
            release_owner=should_commit and not committed and not awaiting_playback,
        )
        return committed

    def _end_active_response_before_future_model_turn(self, *, model_turn_id: int | None) -> None:
        session = self._ctx.session
        if not self._out.auto_responds():
            return
        response_id = session.active_response_id
        active_turn_id = session.active_response_turn_id
        if response_id is None or model_turn_id is None or active_turn_id is None:
            return
        if int(model_turn_id) <= int(active_turn_id):
            return
        session.complete_model_turn(int(model_turn_id) - 1)
        should_commit = self.should_commit_response_to_history(session, response_id)
        committed_message = session.end_response(commit_text=should_commit, preserve_request=True)
        committed = self._settle_finished_response(
            session,
            response_id,
            should_commit=should_commit,
            committed_message=committed_message,
        )
        self._out.emit(
            {
                "type": "response.done",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": session.epoch,
                "committed": committed,
                "playback": session.playback.as_dict(),
            }
        )

    def _stash_text_only_stage_metrics(self, model_result: Mapping[str, object]) -> None:
        if self._ctx.session.capabilities.emits_audio:
            return
        stage_metrics = model_result.get("stage_metrics")
        if isinstance(stage_metrics, Mapping):
            self._ctx.session.stash_stage_metrics(stage_metrics)

    @staticmethod
    def _normalize_audio_text_marks(
        audio_text_marks: list[object] | None,
        *,
        audio_offset_ms: int,
        text_offset_chars: int,
    ) -> list[dict[str, object]] | None:
        if not audio_text_marks:
            return None
        normalized: list[dict[str, object]] = []
        for raw_mark in audio_text_marks:
            if not isinstance(raw_mark, dict):
                continue
            raw_text_chars = raw_mark.get("text_chars")
            raw_audio_end_ms = raw_mark.get("audio_end_ms", raw_mark.get("audio_ms"))
            if not isinstance(raw_text_chars, int | float) or not isinstance(raw_audio_end_ms, int | float):
                continue
            normalized.append(
                {
                    "text_chars": max(0, int(raw_text_chars) + int(text_offset_chars)),
                    "audio_end_ms": max(0, int(raw_audio_end_ms) + int(audio_offset_ms)),
                }
            )
        return normalized or None

    @staticmethod
    def _attach_runtime_metadata(
        payload: dict[str, object],
        model_result: dict[str, object],
        *,
        stage_metrics: Mapping[str, object] | None = None,
        response_request_metrics: Mapping[str, object] | None = None,
        include_stage_metrics: bool = True,
    ) -> None:
        metadata: dict[str, object] = {}
        runtime_impl = model_result.get("runtime_impl")
        if isinstance(runtime_impl, str) and runtime_impl:
            metadata["runtime_impl"] = runtime_impl
        owned_runtime = model_result.get("owned_runtime")
        if isinstance(owned_runtime, bool):
            metadata["owned_runtime"] = owned_runtime
        model_turn_id = coerce_int(model_result.get("model_turn_id"))
        if model_turn_id is not None:
            metadata["model_turn_id"] = model_turn_id
        for name in ("uses_model_runner_scheduler", "runner_kv_backed"):
            value = model_result.get(name)
            if isinstance(value, bool):
                metadata[name] = value
        listen_source = model_result.get("listen_source")
        if isinstance(listen_source, str) and listen_source:
            metadata["listen_source"] = listen_source
        effective_stage_metrics = stage_metrics if stage_metrics is not None else model_result.get("stage_metrics")
        if include_stage_metrics and isinstance(effective_stage_metrics, Mapping):
            metadata["stage_metrics"] = {
                str(stage_id): dict(values)
                for stage_id, values in effective_stage_metrics.items()
                if isinstance(values, Mapping)
            }
        if response_request_metrics:
            metadata["response_request_metrics"] = dict(response_request_metrics)
        if metadata:
            payload["vllm_omni"] = metadata

    # ------------------------------------------------------------------ #
    # Silence continuation                                               #
    # ------------------------------------------------------------------ #

    def silence_unit_payload(self) -> dict[str, object]:
        """One silence unit in the model's own format: the plugin defines it (rate and length)."""
        return dict(self._ctx.plugin.silence_unit_payload())

    def _response_continuation_limit(self, *, auto_response: bool) -> int:
        if not auto_response:
            return self._RESPONSE_MAX_CONTINUATION_UNITS
        override = self._ctx.plugin.auto_response_max_continuation_units
        if override is None:
            return self._AUTO_RESPONSE_MAX_CONTINUATION_UNITS
        if override <= 0:
            raise ValueError("auto_response_max_continuation_units must be positive")
        return override

    def response_continuations_remaining(self, response_id: str) -> bool:
        model_state = self._ctx.model_state
        owner_id = f"response:{response_id}"
        count = model_state.continuation_units if model_state.continuation_owner_id == owner_id else 0
        return count < self._response_continuation_limit(auto_response=self._out.auto_responds())

    async def _finish_response_at_continuation_limit(
        self,
        *,
        expected_epoch: int | None,
        model_turn_id: int | None = None,
    ) -> None:
        session = self._ctx.session
        model_state = self._ctx.model_state
        response_id = session.active_response_id
        response_epoch = session.epoch
        response_turn_id = model_turn_id if model_turn_id is not None else session.active_response_turn_id
        if self._ctx.run.closing or (expected_epoch is not None and response_epoch != expected_epoch):
            return
        model_state.clear_continuation()
        payload: dict[str, object] = {
            "type": "response.listen",
            "session_id": session.session_id,
            "epoch": response_epoch,
            "reason": "continuation_limit",
            "model_listen": False,
        }
        self._attach_runtime_metadata(payload, {"model_turn_id": response_turn_id})
        if response_id is not None:
            payload["response_id"] = response_id
        self._out.emit(payload)
        if self._ctx.run.closing:
            return
        if response_id is None:
            if session.epoch == response_epoch and response_turn_id is not None:
                session.complete_model_turn(response_turn_id)
            return
        if session.epoch != response_epoch or session.active_response_id != response_id:
            return
        if response_turn_id is not None:
            session.complete_model_turn(response_turn_id)
        session.end_response(commit_text=False, preserve_request=self._out.auto_responds())
        session.release_zero_audio_response(response_id)
        settle_response_runtime(self._ctx.plugin, session, committed=False, response_id=response_id, release_owner=True)
        self._out.emit(
            {
                "type": "response.done",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": response_epoch,
                "committed": False,
                "playback": session.playback.as_dict(),
                "status": "incomplete",
                "status_details": {"type": "incomplete", "reason": "continuation_limit"},
            }
        )

    def _fast_path_output_metadata(self, item: StageOutput) -> Mapping[str, object]:
        """The metadata the plugin's data plane reads for this stage output."""
        metadata = getattr(item.decision, "metadata", None)
        if isinstance(metadata, Mapping):
            return metadata
        return item.context.segment_output_metadata

    def _note_fast_path(self, item: StageOutput) -> bool:
        """Track whether this decoded frame is a back-to-back tool-call or tool-response step.

        Only a decoded frame can start or end the fast path; a partial output
        neither carries the model's flag nor advances the plugin's step budget.
        A finished request is never a fast step either: even if the frame that
        ended it still carried the flag, the model is no longer decoding, so
        the client's frames must be appended again instead of dropped.
        """
        if item.stage_id != 0 or not item.context.segment_finished:
            return False
        finished = bool(getattr(item.output, "finished", False))
        active = not finished and bool(
            self._ctx.plugin.fast_path_active(item.request_id, self._fast_path_output_metadata(item))
        )
        session = self._ctx.session
        turn_id = item.context.model_turn_id
        if turn_id is None:
            turn_id = item.context.identity.fence.turn_id
        active = (
            active
            and self._silence_continuation_enabled()
            and session.active_request_id == item.request_id
            and (session.active_response_id is not None or (self._out.auto_responds() and session.turn_id == turn_id))
        )
        if active and not self._ctx.run.fast_path_active:
            self._ctx.run.fast_path_dropped_frames = 0
        elif self._ctx.run.fast_path_active and not active:
            model_state = self._ctx.model_state
            # Back to one token per client frame. Restart the pacing chain from
            # now: the last fast append moved the anchor, and the paced unit
            # that follows must not be rejected as stale against it.
            model_state.last_native_submit_monotonic = time.monotonic()
            model_state.silence_deadline_monotonic = None
            logger.debug(
                "Duplex session %s: fast path ended, %d client frames dropped",
                self._ctx.session.session_id,
                self._ctx.run.fast_path_dropped_frames,
            )
        self._ctx.run.fast_path_active = active
        self._ctx.run.fast_path_config_generation = self._ctx.session.config_generation if active else None
        return active

    def _note_ack_path(self, item: StageOutput) -> bool:
        """Track whether an ACK clip needs another paced silence frame.

        ACK playback is model-owned but must not drop real microphone input.
        It therefore uses the ordinary paced continuation scheduler, with a
        plugin-owned step budget, rather than the immediate tool-call fast path.
        """
        if item.stage_id != 0 or not item.context.segment_finished:
            return False
        finished = bool(getattr(item.output, "finished", False))
        active = not finished and bool(
            self._ctx.plugin.ack_path_active(item.request_id, self._fast_path_output_metadata(item))
        )
        session = self._ctx.session
        turn_id = item.context.model_turn_id
        if turn_id is None:
            turn_id = item.context.identity.fence.turn_id
        active = (
            active
            and self._silence_continuation_enabled()
            and session.active_request_id == item.request_id
            and (session.active_response_id is not None or (self._out.auto_responds() and session.turn_id == turn_id))
        )
        self._ctx.run.ack_path_active = active
        self._ctx.run.ack_path_config_revision = self._ctx.run.ack_config_revision if active else None
        return active

    def _bootstrap_ack_path(
        self,
        *,
        request_id: str,
        expected_epoch: int | None,
        model_turn_id: int | None,
    ) -> None:
        session = self._ctx.session
        has_pending_ack = getattr(self._ctx.plugin, "has_pending_tool_ack", None)
        pending = callable(has_pending_ack) and bool(has_pending_ack(session.runtime_config))
        if (
            session.state == DuplexSessionState.CLOSED
            or self._ctx.run.closing
            or (expected_epoch is not None and session.epoch != expected_epoch)
            or not pending
            or session.active_request_id != request_id
            or not self._silence_continuation_enabled()
            or self._ctx.run.ack_path_active
        ):
            return
        self._ctx.run.ack_path_active = True
        self._ctx.run.ack_path_config_revision = self._ctx.run.ack_config_revision
        turn_id = model_turn_id if model_turn_id is not None else session.turn_id
        self._ctx.services.spawn(
            self._continue_ack_path(
                request_id=request_id,
                expected_epoch=expected_epoch,
                model_turn_id=turn_id,
            ),
            name="duplex-ack-path",
        )

    async def _continue_ack_path(
        self,
        *,
        request_id: str,
        expected_epoch: int | None,
        model_turn_id: int | None,
    ) -> None:
        """Submit one paced silence frame so an ACK clip can continue speaking."""
        session = self._ctx.session
        if session.state == DuplexSessionState.CLOSED or self._ctx.run.closing:
            return
        if expected_epoch is not None and session.epoch != expected_epoch:
            return
        if session.active_request_id != request_id or not self._ctx.run.ack_path_active:
            return
        if self._ctx.run.ack_path_config_revision != self._ctx.run.ack_config_revision:
            self._ctx.run.ack_path_active = False
            return
        response_id = session.active_response_id
        if response_id is not None:
            owner_id = f"response:{response_id}"
            payload_turn_id = (
                session.active_response_turn_id if session.active_response_turn_id is not None else session.turn_id
            )
            response_owned = True
        elif self._out.auto_responds() and model_turn_id is not None and session.turn_id == model_turn_id:
            owner_id = f"model-turn:{model_turn_id}"
            payload_turn_id = model_turn_id
            response_owned = False
        else:
            return
        payload = self.silence_unit_payload()
        payload["duplex_turn_id"] = payload_turn_id
        try:
            scheduled = await self._schedule_silence_continuation(
                payload,
                request_id=request_id,
                owner_id=owner_id,
                response_id=response_id,
                response_owned=response_owned,
                expected_epoch=expected_epoch,
                ack_revision=self._ctx.run.ack_config_revision,
                expected_model_turn_id=model_turn_id,
            )
            if not scheduled:
                self._ctx.run.ack_path_active = False
        except asyncio.CancelledError:
            raise
        except Exception:
            self._ctx.run.ack_path_active = False
            logger.exception("Failed to schedule a paced ACK continuation for request %s", request_id)

    async def _continue_fast_path(
        self,
        *,
        request_id: str,
        expected_epoch: int | None,
        model_turn_id: int | None,
    ) -> None:
        """Submit the next silence frame at once instead of on the 80 ms clock.

        The fast path is the model decoding a tool call or injecting a tool
        response: its tokens come back to back, so waiting for a client frame
        between them only adds a frame period per token. These steps are not counted against the response
        continuation limits; the plugin owns the step budget.
        """
        session = self._ctx.session
        if session.state == DuplexSessionState.CLOSED or self._ctx.run.closing:
            return
        if expected_epoch is not None and session.epoch != expected_epoch:
            return
        if session.active_request_id != request_id:
            return
        response_id = session.active_response_id
        if response_id is not None:
            owner_id = f"response:{response_id}"
            payload_turn_id = (
                session.active_response_turn_id if session.active_response_turn_id is not None else session.turn_id
            )
            response_owned = True
        elif self._out.auto_responds() and model_turn_id is not None and session.turn_id == model_turn_id:
            # No response owns the call yet (the model has not spoken): the
            # session's own turn is the append owner, as for a paced listen.
            owner_id = f"model-turn:{model_turn_id}"
            payload_turn_id = model_turn_id
            response_owned = False
        else:
            return
        payload = self.silence_unit_payload()
        payload["duplex_turn_id"] = payload_turn_id
        payload["fast_path"] = True
        try:
            scheduled = await self._schedule_silence_continuation(
                payload,
                request_id=request_id,
                owner_id=owner_id,
                response_id=response_id,
                response_owned=response_owned,
                expected_epoch=expected_epoch,
                expected_model_turn_id=model_turn_id,
                fast_path=True,
            )
            if not scheduled:
                self._ctx.run.fast_path_active = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._ctx.run.fast_path_active = False
            logger.exception("Failed to schedule a duplex tool-call fast-path append: %s", exc)

    def _record_submitted_unit(
        self,
        *,
        epoch: int,
        seq: int,
        turn_id: int,
        silence_continuation: bool,
    ) -> SubmittedUnitAudioSpan | None:
        run = self._ctx.run
        if not self._tracks_unit_playback or not self._ctx.session.capabilities.emits_audio:
            return None
        ledger = run.submitted_unit_ledger
        if self._ledger_epoch != epoch:
            self._reported_compacted_seq = 0
            self._ledger_epoch = epoch
            ledger.clear()
            run.submitted_unit_ledger_generation += 1
            self._playback_boundaries.clear()
            self._pending_tts.clear()
        interrupted = run.interrupted_through_turn
        if interrupted is not None and interrupted[0] == epoch:
            turn_id = max(turn_id, interrupted[1] + 1)
        unit = SubmittedUnitAudioSpan(epoch=epoch, seq=seq, turn_id=turn_id, silence_continuation=silence_continuation)
        ledger.append(unit)
        return unit

    def _discard_submitting_unit(self, unit: SubmittedUnitAudioSpan | None) -> None:
        if unit is None or unit.epoch != self._ctx.session.epoch:
            return
        ledger = self._ctx.run.submitted_unit_ledger
        removed = unit in ledger
        if removed:
            ledger.remove(unit)
        if self._pending_tts and self._pending_tts[-1].through_seq == unit.seq:
            undecided = (u for u in ledger if u.stage0_decided is None and u.seq < unit.seq)
            candidate = next(undecided, None)
            retained: deque[_PendingTTSSegment] = deque()
            for segment in self._pending_tts:
                if segment.through_seq == unit.seq:
                    if candidate is None or candidate.turn_id > segment.turn_id:
                        continue
                    segment.through_seq = unit.seq - 1
                retained.append(segment)
                if (
                    candidate is not None
                    and candidate.seq <= segment.through_seq
                    and candidate.turn_id <= segment.turn_id
                ):
                    candidate = next(undecided, None)
            self._pending_tts = retained
        if removed:
            self._rearm_playback_deferred_silence()

    def prune_submitted_unit_ledger(self) -> None:
        """Compact settled entries, retaining rewind points for the latest playback owner."""
        ledger = self._ctx.run.submitted_unit_ledger
        session = self._ctx.session
        if self._ctx.run.interruption_pending or not ledger or self._ledger_epoch != session.epoch:
            return
        if len(ledger) <= 128 and not self._playback_boundaries:
            return
        if ledger[0].stage0_decided is None:
            return
        owner_turn = session.active_response_turn_id
        if owner_turn is None:
            owner_turn = session.last_response_turn_id
        min_turn = session.turn_id if owner_turn is None else min(session.turn_id, owner_turn)
        if ledger[0].turn_id < min_turn:
            for unit in ledger:
                if unit.epoch == session.epoch and unit.stage0_decided == "speak" and not unit.audio_completed:
                    min_turn = min(min_turn, unit.turn_id)
        boundaries = self._playback_boundaries
        while boundaries and boundaries[0].turn_id < min_turn:
            boundaries.popleft()
        count = 0
        while count < len(ledger) - 128:
            head = ledger[count]
            if head.stage0_decided is None:
                break
            if head.turn_id >= min_turn and (head.stage0_decided != "listen" or head.silence_continuation):
                if head.stage0_decided != "listen" and not head.audio_completed:
                    break
                if (
                    head.audio_start_ms is not None
                    or not boundaries
                    or boundaries[-1].turn_id != head.turn_id
                    or boundaries[-1].audio_start_ms is not None
                ):
                    boundaries.append(_PlaybackBoundary(head.turn_id, head.seq, head.audio_start_ms, head.audio_end_ms))
            count += 1
        if count:
            del ledger[:count]

    def _advance_queued_unit_turns(self, turn_id: int) -> None:
        for unit in self._ctx.run.submitted_unit_ledger:
            if unit.epoch == self._ctx.session.epoch and unit.stage0_decided is None:
                unit.turn_id = max(unit.turn_id, turn_id)

    def _pending_output_unit(
        self, turn_id: int | None, *, decision: str | None = None, exact_turn: bool = False
    ) -> SubmittedUnitAudioSpan | None:
        epoch = self._ctx.session.epoch
        oldest = None
        for unit in self._ctx.run.submitted_unit_ledger:
            if unit.epoch != epoch or unit.stage0_decided != decision or unit.audio_completed:
                continue
            if turn_id is not None and unit.turn_id > turn_id:
                continue
            if turn_id is None or unit.turn_id == turn_id:
                return unit
            if exact_turn:
                continue
            if decision is None:
                self._advance_queued_unit_turns(turn_id)
                return unit
            if oldest is None:
                oldest = unit
        if oldest is not None and turn_id is not None:
            oldest.turn_id = max(oldest.turn_id, turn_id)
        return oldest

    def record_unit_stage0_forwarded(
        self,
        *,
        epoch: int,
        model_turn_id: int | None = None,
        ledger_generation: int | None = None,
    ) -> None:
        """Mark the oldest undecided Stage-0 unit as forwarded to TTS (speaking)."""
        if epoch != self._ctx.session.epoch:
            return
        run = self._ctx.run
        if run.interruption_pending:
            return
        if ledger_generation is not None and ledger_generation != run.submitted_unit_ledger_generation:
            return
        interrupted = run.interrupted_through_turn
        if (
            interrupted is not None
            and interrupted[0] == epoch
            and model_turn_id is not None
            and model_turn_id <= interrupted[1]
        ):
            return
        target = self._pending_output_unit(model_turn_id)
        if target is not None:
            target.stage0_decided = "speak"
            if self._pending_tts:
                segment = self._pending_tts[0]
                if target.seq <= segment.through_seq and model_turn_id in (None, segment.turn_id):
                    self._pending_tts.popleft()
                    target.turn_id = segment.turn_id
                    target.audio_end_ms = segment.audio_end_ms
                    target.audio_start_ms = segment.audio_start_ms
                    target.audio_completed = segment.audio_completed
                    if target.audio_completed:
                        self.prune_submitted_unit_ledger()

    def _record_unit_buffered(self) -> None:
        epoch = self._ctx.session.epoch
        for u in self._ctx.run.submitted_unit_ledger:
            if u.epoch == epoch and u.stage0_decided is None:
                self._discard_submitting_unit(u)
                self.prune_submitted_unit_ledger()
                break

    def _record_unit_listened(
        self,
        model_result: Mapping[str, object],
        *,
        model_turn_id: int | None,
    ) -> None:
        if model_result.get("interruption_completed") is True:
            return
        source = model_result.get("listen_source")
        if model_result.get("model_listen") is False and source != "empty_input_unit":
            if source == "auto_response_segment_complete":
                self._record_unit_audio_progress(
                    turn_id=model_turn_id,
                    previous_sent_ms=None,
                    mark_duration_ms=None,
                    segment_ended=True,
                )
            return
        target = self._pending_output_unit(model_turn_id)
        if target is not None:
            target.stage0_decided = "listen"
            self.prune_submitted_unit_ledger()

    def _record_unit_audio_progress(
        self,
        *,
        turn_id: int | None,
        previous_sent_ms: int | None,
        mark_duration_ms: int | None,
        segment_ended: bool,
        has_audio: bool = False,
        exact_turn_only: bool = False,
    ) -> None:
        session = self._ctx.session
        resolved_turn = (
            turn_id
            if turn_id is not None
            else (session.active_response_turn_id if session.active_response_turn_id is not None else session.turn_id)
        )
        target: SubmittedUnitAudioSpan | _PendingTTSSegment | None = self._pending_output_unit(
            resolved_turn, decision="speak", exact_turn=exact_turn_only
        )
        if target is None:
            if exact_turn_only:
                target = next(
                    (s for s in self._pending_tts if s.turn_id == resolved_turn and not s.audio_completed),
                    None,
                )
            elif (
                self._pending_tts
                and self._pending_tts[-1].turn_id == resolved_turn
                and not self._pending_tts[-1].audio_completed
            ):
                target = self._pending_tts[-1]
            else:
                ledger = self._ctx.run.submitted_unit_ledger
                last = next(
                    (
                        u
                        for u in reversed(ledger)
                        if u.epoch == session.epoch and u.stage0_decided is None and u.turn_id <= resolved_turn
                    ),
                    None,
                )
                if last is not None:
                    target = _PendingTTSSegment(resolved_turn, last.seq)
                    self._pending_tts.append(target)
        if target is None:
            return
        prev_ms = 0 if previous_sent_ms is None else max(0, int(previous_sent_ms))
        if has_audio and mark_duration_ms is not None and mark_duration_ms > prev_ms:
            if target.audio_start_ms is None:
                target.audio_start_ms = prev_ms
            target.audio_end_ms = mark_duration_ms
        if segment_ended:
            target.audio_completed = True
            self.prune_submitted_unit_ledger()

    def silence_continuation_playback_backpressured(self) -> bool:
        """Whether silence continuation should pause until ``playback.ack`` catches up."""
        session = self._ctx.session
        if not session.capabilities.emits_audio or session.active_response_id is None:
            return False
        playback = session.playback
        audio_ms = max(playback.sent_ms, playback.generated_ms)
        if audio_ms <= 0 and "audio" not in session.response_config.resolved_modalities:
            return False
        max_lead = resolve_silence_continuation_max_lead_units(session.config.extra_body)
        if max_lead == 0:
            return False
        if max_lead is None:
            if not session.playback_ack_received:
                return False
            effective_max_lead = DEFAULT_SILENCE_CONTINUATION_MAX_LEAD_UNITS
        else:
            effective_max_lead = max_lead
        chunk_period_ms = max(1, int(session.capabilities.chunk_period_ms or 1000))
        acked_ms = max(playback.played_ms, playback.committed_ms)
        active_turn = (
            session.active_response_turn_id if session.active_response_turn_id is not None else session.turn_id
        )
        unvoiced_units = sum(
            1
            for u in self._ctx.run.submitted_unit_ledger
            if u.epoch == session.epoch
            and u.turn_id >= active_turn
            and u.silence_continuation
            and u.stage0_decided != "listen"
            and not u.audio_completed
            and u.audio_start_ms is None
        )
        if self._pending_tts:
            undecided = iter(
                u for u in self._ctx.run.submitted_unit_ledger if u.epoch == session.epoch and u.stage0_decided is None
            )
            unit = next(undecided, None)
            for segment in self._pending_tts:
                if unit is None:
                    break
                if unit.seq > segment.through_seq or unit.turn_id > segment.turn_id:
                    continue
                if (
                    unit.silence_continuation
                    and unit.turn_id >= active_turn
                    and (segment.audio_completed or segment.audio_start_ms is not None)
                ):
                    unvoiced_units -= 1
                unit = next(undecided, None)
        if max(0, audio_ms - acked_ms) + unvoiced_units * chunk_period_ms >= effective_max_lead * chunk_period_ms:
            return True
        voiced_units = sum(
            u.audio_end_ms is not None and u.audio_end_ms > acked_ms
            for u in self._ctx.run.submitted_unit_ledger
            if u.epoch == session.epoch and u.turn_id == active_turn
        ) + sum(
            s.audio_end_ms is not None and s.audio_end_ms > acked_ms
            for s in self._pending_tts
            if s.turn_id == active_turn
        )
        for boundary in reversed(self._playback_boundaries):
            if boundary.turn_id != active_turn:
                break
            if boundary.audio_end_ms is not None:
                if boundary.audio_end_ms <= acked_ms:
                    break
                voiced_units += 1
                if voiced_units + unvoiced_units >= effective_max_lead:
                    return True
        return voiced_units + unvoiced_units >= effective_max_lead

    def capture_interruption_playback_snapshot(self) -> InterruptionPlaybackSnapshot | None:
        """Capture active playback state before response cancellation clears the cursor."""
        session = self._ctx.session
        if not session.capabilities.emits_audio:
            return None
        playback = session.playback
        cutoff = session.playback_rollback_cutoff_ms
        playback_owner_turn = session.active_response_turn_id
        if playback_owner_turn is None:
            playback_owner_turn = session.last_response_turn_id
        active_turn = session.turn_id if playback_owner_turn is None else playback_owner_turn
        inflight_speak_turns = [
            u.turn_id
            for u in self._ctx.run.submitted_unit_ledger
            if u.epoch == session.epoch and u.stage0_decided == "speak" and not u.audio_completed
        ]
        inflight_speak_turns.extend(s.turn_id for s in self._pending_tts if not s.audio_completed)
        if inflight_speak_turns:
            active_turn = min(active_turn, min(inflight_speak_turns))
        acked_ms = cutoff if cutoff is not None else max(playback.played_ms, playback.committed_ms)
        return InterruptionPlaybackSnapshot(
            epoch=session.epoch,
            active_turn=active_turn,
            ack_received=session.playback_ack_received,
            acked_ms=acked_ms,
            playback_owner_turn=playback_owner_turn,
        )

    def resolve_interruption_rollback_seq(self, snapshot: InterruptionPlaybackSnapshot) -> int | None:
        """Find the unheard suffix after the last audible unit once preceding appends have settled."""
        segments = reversed(self._pending_tts)
        pending = next(segments, None)
        keep_seq = None
        for unit in reversed(self._ctx.run.submitted_unit_ledger):
            if unit.epoch != snapshot.epoch or (unit.stage0_decided == "listen" and not unit.silence_continuation):
                continue
            turn_id, audio_start_ms, audio_completed = unit.turn_id, unit.audio_start_ms, unit.audio_completed
            if (
                pending is not None
                and unit.stage0_decided is None
                and unit.seq <= pending.through_seq
                and unit.turn_id <= pending.turn_id
            ):
                turn_id, audio_start_ms, audio_completed = (
                    pending.turn_id,
                    pending.audio_start_ms,
                    pending.audio_completed,
                )
                pending = next(segments, None)
            if turn_id < snapshot.active_turn:
                continue
            if snapshot.heard(turn_id, audio_start_ms) or (
                snapshot.playback_owner_turn is not None
                and turn_id < snapshot.playback_owner_turn
                and audio_start_ms is not None
                and audio_completed
            ):
                return keep_seq
            keep_seq = max(0, unit.seq - 1)
        if self._ledger_epoch != snapshot.epoch:
            return keep_seq
        for boundary in reversed(self._playback_boundaries):
            if boundary.turn_id < snapshot.active_turn:
                continue
            if snapshot.heard(boundary.turn_id, boundary.audio_start_ms) or (
                snapshot.playback_owner_turn is not None
                and boundary.turn_id < snapshot.playback_owner_turn
                and boundary.audio_start_ms is not None
            ):
                break
            keep_seq = boundary.seq - 1
        return keep_seq

    def silence_continuation_is_stale(
        self,
        *,
        request_id: str,
        response_id: str | None,
        response_owned: bool,
        expected_epoch: int | None,
        expected_model_turn_id: int | None,
    ) -> bool:
        session = self._ctx.session
        stale_common_owner = (
            self._ctx.run.closing
            or session.state == DuplexSessionState.CLOSED
            or session.active_request_id != request_id
            or (expected_epoch is not None and session.epoch != expected_epoch)
        )
        stale_response_owner = response_owned and session.active_response_id != response_id
        stale_model_turn_owner = not response_owned and (
            session.active_response_id is not None or session.turn_id != expected_model_turn_id
        )
        return stale_common_owner or stale_response_owner or stale_model_turn_owner

    async def maybe_continue_response(
        self,
        *,
        expected_epoch: int | None,
        expected_model_turn_id: int | None = None,
        expected_response_id: str | None = None,
        finished_segment: bool = False,
        finished_request_id: str | None = None,
    ) -> None:
        if self._ctx.run.interruption_pending:
            return
        session = self._ctx.session
        model_state = self._ctx.model_state
        response_id = session.active_response_id
        if expected_response_id is not None and response_id != expected_response_id:
            return
        # This segment did not own a response. A response opened while the
        # spawned task waited belongs to someone else.
        if finished_segment and expected_response_id is None and response_id is not None:
            return
        auto_response = self._out.auto_responds()
        if session.state == DuplexSessionState.CLOSED or self._ctx.run.closing:
            model_state.clear_continuation()
            return
        if expected_epoch is not None and session.epoch != expected_epoch:
            return
        # Non-resumable stage0 cannot submit_update after the request finishes;
        # clear continuation and close the response (silent / listen final).
        # A continue for a response that still has draining TTS must not emit
        # response.done here; that finish owns the done event.
        if not session.capabilities.supports_core_resumable_request:
            # While stage0 is still producing, closing here clears
            # active_request_id and the later final cannot own the stream.
            # A finished segment may close only when that same request is still
            # the active one. expected_response_id already drops a segment whose
            # response was replaced before this spawned task ran.
            request_id = getattr(session, "active_request_id", None)
            data_plane = getattr(self._ctx.plugin, "data_plane", None)
            # A segment from another request has nothing of its own to close,
            # including when the active request is already terminal or unbound.
            if finished_segment and isinstance(finished_request_id, str) and finished_request_id != request_id:
                model_state.clear_continuation()
                return
            segment_owns_active_request = (
                finished_segment and isinstance(finished_request_id, str) and finished_request_id == request_id
            )
            if (
                not segment_owns_active_request
                and isinstance(request_id, str)
                and data_plane is not None
                and callable(getattr(data_plane, "is_terminal", None))
                and not data_plane.is_terminal(request_id)
            ):
                model_state.clear_continuation()
                return
            model_state.clear_continuation()
            if response_id is not None and not session.response_has_draining_request(response_id):
                should_commit = self.should_commit_response_to_history(session, response_id)
                committed_message = session.end_response(commit_text=should_commit, preserve_request=auto_response)
                committed = self._settle_finished_response(
                    session,
                    response_id,
                    should_commit=should_commit,
                    committed_message=committed_message,
                )
                self._out.emit(
                    {
                        "type": "response.done",
                        "session_id": session.session_id,
                        "response_id": response_id,
                        "epoch": session.epoch,
                        "committed": committed,
                        "playback": session.playback.as_dict(),
                    }
                )
            return
        request_id = session.active_request_id
        if request_id is None:
            model_state.clear_continuation()
            return
        if expected_epoch is not None and session.epoch != expected_epoch:
            return
        response_owned = response_id is not None
        if response_owned:
            owner_id = f"response:{response_id}"
            payload_turn_id_value = (
                session.active_response_turn_id if session.active_response_turn_id is not None else session.turn_id
            )
        else:
            if not auto_response or expected_model_turn_id is None or session.turn_id != expected_model_turn_id:
                model_state.clear_continuation()
                return
            owner_id = f"model-turn:{expected_model_turn_id}"
            payload_turn_id_value = expected_model_turn_id
        count = model_state.continuation_units if model_state.continuation_owner_id == owner_id else 0
        continuation_limit = self._response_continuation_limit(auto_response=auto_response)
        if count >= continuation_limit:
            if auto_response or (finished_segment and response_owned):
                await self._finish_response_at_continuation_limit(
                    expected_epoch=expected_epoch,
                    model_turn_id=payload_turn_id_value,
                )
            return
        payload = self.silence_unit_payload()
        # Engine bookkeeping for the origin annotation; stripped before the
        # plugin sees the payload.
        payload["engine_injected_unit"] = True
        if auto_response and count + 1 == continuation_limit:
            payload["force_listen"] = True
        explicit_create_id = model_state.explicit_response_create_id if response_owned else None
        if (
            response_owned
            and count == 0
            and explicit_create_id is not None
            and owner_id == f"response:{explicit_create_id}"
        ):
            # response.create opens the assistant turn. The duplex model may
            # still hold the previous turn's turn-ended latch -- left set when
            # a truncated turn was told to stop -- and that latch forces the
            # new response's silent units to keep listening before the model
            # can answer. The first unit of the response releases it, the same
            # way the seeded opening turn does in the stage prefill.
            payload["open_assistant_turn"] = True
        payload["duplex_turn_id"] = payload_turn_id_value
        try:
            scheduled = await self._schedule_silence_continuation(
                payload,
                request_id=request_id,
                owner_id=owner_id,
                response_id=response_id,
                response_owned=response_owned,
                expected_epoch=expected_epoch,
                expected_model_turn_id=expected_model_turn_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Failed to schedule duplex native response continuation: %s", exc)
            scheduled = False
        if scheduled and not self._ctx.run.closing:
            model_state.continuation_owner_id = owner_id
            model_state.continuation_units = count + 1
            return
        if not response_owned and session.active_response_id is not None:
            # The unit was planned for the model turn, and the answer opened while it
            # waited: it is stale against its old owner, and the answer's own segment
            # end only arrives after one more unit is processed. Re-aim the unit at the
            # answer instead of dropping it, which would leave the answer half spoken
            # for a client that has stopped sending audio. The re-aimed call re-checks
            # the session state, so a closed session or a newer epoch still drops it.
            await self.maybe_continue_response(expected_epoch=expected_epoch)
