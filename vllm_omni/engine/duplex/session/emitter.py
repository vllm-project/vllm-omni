# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Everything one duplex session sends to its client.

Emission is the hub of the session runner: near enough every path through the
runner ends in an event, which is why this is a collaborator rather than a
module of functions. It owns three things the rest of the runner should not
have to think about --- the Realtime projection state, the epoch filter that
drops output from a superseded turn, and the domain transitions an outbound
terminal event applies to the session before it is projected.

The one thing it cannot own is what happens *after* a terminal promotes
deferred overlap audio: that re-enters the mailbox of the runner, so the
runner injects it as ``promote_deferred_overlap``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.engine.duplex.events import (
    DOMAIN_TERMINAL_EVENTS,
    MODEL_OUTPUT_EVENTS,
    DuplexEvent,
    ResponseDone,
    error_event,
)
from vllm_omni.engine.duplex.plugin import settle_response_runtime
from vllm_omni.engine.duplex.realtime_events import (
    RealtimeProjectionState,
    discard_pending_input_audio,
    project_internal_event,
)
from vllm_omni.engine.duplex.session import helpers, overlap_policy
from vllm_omni.engine.duplex.session.context import DuplexSessionContext


def session_auto_responds(capabilities: object, extra_body: object) -> bool:
    """Whether a session with these capabilities and ``extra_body`` answers without ``response.create``.

    A model that takes no client commits (``supports_client_commit`` off, a
    lockstep model) can only auto-respond; for every other model the client
    opts in through ``extra_body.auto_response``.
    """
    if not getattr(capabilities, "supports_client_commit", True):
        return True
    return isinstance(extra_body, dict) and extra_body.get("auto_response") is True


class SessionEmitter:
    """Outbound events for one session."""

    def __init__(
        self,
        ctx: DuplexSessionContext,
        *,
        promote_deferred_overlap: Callable[[dict[str, object], bool], None],
    ) -> None:
        self._ctx = ctx
        self._promote_deferred_overlap = promote_deferred_overlap
        self._projector: RealtimeProjectionState | None = ctx.session.projector

    # ------------------------------------------------------------------ #
    # Projection state                                                   #
    # ------------------------------------------------------------------ #

    @property
    def projector(self) -> RealtimeProjectionState | None:
        """The Realtime projection state, or ``None`` before anything needs it."""
        return self._projector

    @projector.setter
    def projector(self, value: RealtimeProjectionState | None) -> None:
        self._projector = value
        self._ctx.session.projector = value

    def require_projector(self) -> RealtimeProjectionState:
        """The projection state, created on first use.

        A session torn down before ``start()`` never builds one, so the lazy
        path here is reachable rather than defensive.
        """
        projector = self._projector
        if projector is None:
            session = self._ctx.session
            projector = RealtimeProjectionState(
                session_id=session.session_id,
                model=session.config.model,
                initial_session_update=True,
                chat_fallback=session.capabilities.supports_chat_fallback,
            )
            self.projector = projector
        return projector

    # ------------------------------------------------------------------ #
    # Sending                                                            #
    # ------------------------------------------------------------------ #

    def emit_events(self, events: list[DuplexEvent]) -> None:
        self._ctx.manager.emit(self._ctx.session, events)

    def fail_output(self, message: str, *, response_id: str | None, terminal: ResponseDone | None) -> list[DuplexEvent]:
        """Fail undelivered output, returning recovery events without sending them again."""
        session = self._ctx.session
        self._ctx.manager.invalidate_output(session.session_id, response_id, through_epoch=session.epoch)
        if session.active_response_id is not None:
            # Close still needs the request binding to abort the real engine work.
            failed_response_id = session.active_response_id
            session.end_response(commit_text=False, preserve_request=True)
            settle_response_runtime(
                self._ctx.plugin, session, committed=False, response_id=failed_response_id, release_owner=True
            )
        events: list[DuplexEvent] = [error_event("output_backpressure", message)]
        if response_id is None:
            return events
        # Normal completion can commit just before its projected ending is
        # delivered. An ending converted to failure must undo that commit.
        session.delete_history_item(f"item_{response_id}")
        payload = {
            "type": "response.done",
            "session_id": session.session_id,
            "response_id": response_id,
            "epoch": session.epoch,
            "committed": False,
            "status": "failed",
            "status_details": {"type": "failed", "reason": "output_backpressure"},
            "playback": session.playback.as_dict(),
        }
        payload = self._with_ended_response_metrics(payload)
        if terminal is None:
            projected = project_internal_event(self.require_projector(), payload)
            terminal = next((event for event in projected if isinstance(event, ResponseDone)), None)
        else:
            response = dict(terminal.response)
            metadata = response.get("metadata")
            response.update(
                status="failed",
                status_details=payload["status_details"],
                metadata={**(metadata if isinstance(metadata, Mapping) else {}), **payload},
            )
            output = response.get("output")
            if isinstance(output, list):
                response["output"] = [
                    {**item, "status": "failed"} if isinstance(item, Mapping) else item for item in output
                ]
            terminal = replace(terminal, response=response)
        if terminal is not None:
            events.append(terminal)
        return events

    def emit_error(
        self,
        code: str,
        message: str,
        *,
        event_id: object | None = None,
        retryable: bool | None = None,
    ) -> None:
        """Send one typed ``error`` event (``event_id`` is the client event it answers)."""
        extra = {} if retryable is None else {"retryable": retryable}
        self.emit_events([error_event(code, message, event_id=event_id, extra=extra)])

    def emit(self, payload: dict[str, object]) -> None:
        """Apply the domain effects of an internal event, then project it to typed events and send them.

        Only events with domain effects (response / cancel / close terminals) or
        Realtime projection state (response items, content parts) still travel as
        internal dictionaries; stateless events are constructed typed at the
        emit site.
        """
        payload = self._with_ended_response_metrics(payload)
        accepted, deferred_overlap_payload = self._apply_outbound_session_event(payload)
        if not accepted:
            return
        if payload.get("type") == "audio.cancelled":
            response_id = payload.get("response_id")
            cancelled_epoch = payload.get("cancelled_epoch")
            if isinstance(response_id, str) and isinstance(cancelled_epoch, int):
                self._ctx.manager.invalidate_output(
                    self._ctx.session.session_id, response_id, through_epoch=cancelled_epoch
                )
        self.emit_events(project_internal_event(self.require_projector(), payload))
        if deferred_overlap_payload is not None and not self._ctx.run.closing:
            precreate_response = self._ctx.model_state.deferred_precreate_response
            self._ctx.model_state.deferred_precreate_response = False
            self._promote_deferred_overlap(deferred_overlap_payload, precreate_response)

    def _with_ended_response_metrics(self, payload: dict[str, object]) -> dict[str, object]:
        if payload.get("type") not in {"response.done", "audio.cancelled"}:
            return payload
        stage_metrics = self._ctx.session.pop_ended_response_stage_metrics(payload.get("response_id"))
        if not stage_metrics:
            return payload
        vllm_omni = payload.get("vllm_omni")
        return {
            **payload,
            "vllm_omni": {**(vllm_omni if isinstance(vllm_omni, Mapping) else {}), "stage_metrics": stage_metrics},
        }

    # ------------------------------------------------------------------ #
    # Filtering and domain effects                                       #
    # ------------------------------------------------------------------ #

    def auto_responds(self) -> bool:
        """Whether the session answers committed input without a ``response.create``."""
        return session_auto_responds(
            self._ctx.session.capabilities, getattr(self._ctx.session.config, "extra_body", None)
        )

    def is_stale_model_output(self, payload: dict[str, object]) -> bool:
        """Whether ``payload`` belongs to a turn the session has already moved past."""
        session = self._ctx.session
        event_type = payload.get("type")
        if event_type in DOMAIN_TERMINAL_EVENTS:
            return False
        if event_type not in MODEL_OUTPUT_EVENTS:
            return False
        if self._ctx.run.closing and event_type != "response.listen":
            return True
        if session.state == DuplexSessionState.CLOSED and event_type != "response.listen":
            return True
        epoch = payload.get("epoch")
        return isinstance(epoch, int) and epoch != session.epoch

    def _apply_outbound_session_event(self, payload: dict[str, object]) -> tuple[bool, dict[str, object] | None]:
        """Apply domain transitions before an event is projected (moved from serving)."""
        session = self._ctx.session
        model_state = self._ctx.model_state
        payload_type = payload.get("type")
        is_terminal = payload_type in DOMAIN_TERMINAL_EVENTS
        if is_terminal:
            payload_epoch = payload.get("epoch")
            if isinstance(payload_epoch, int) and payload_epoch != session.epoch:
                return False, None
            if payload_type in {"response.done", "response.listen"} and (
                self._ctx.run.closing or session.state == DuplexSessionState.CLOSED
            ):
                return False, None
        elif self.is_stale_model_output(payload):
            return False, None

        if payload_type == "session.closed":
            self._ctx.run.close_reason = self._ctx.run.close_reason or str(payload.get("reason") or "closed")
            session.mark_closing()

        if not is_terminal:
            return True, None

        terminal_status = payload.get("status")
        terminal_status_details = payload.get("status_details")
        if terminal_status is None and isinstance(terminal_status_details, dict):
            terminal_status = terminal_status_details.get("type")
        response_terminal = payload_type == "response.done" or (
            payload_type == "response.listen" and session.active_response_id is not None
        )
        can_promote_overlap = response_terminal and terminal_status not in {"cancelled", "failed"}
        deferred_overlap_payload: dict[str, object] | None = None
        realtime_input_still_open = (
            can_promote_overlap and model_state.input_since_commit and not model_state.deferred_response_create
        )
        if realtime_input_still_open:
            session.reset_overlap_speech()
            return True, None
        if (
            can_promote_overlap
            and session.overlap_speech_ms > 0
            and (not session.capabilities.supports_chat_fallback or model_state.deferred_response_create)
        ):
            has_deferred_overlap = (
                model_state.audio_buffer.has_pending() or model_state.committed_audio_payload is not None
            )
            should_promote_overlap = (
                session.state == DuplexSessionState.OPEN
                and has_deferred_overlap
                and session.overlap_speech_ms > session.config.overlap_short_ack_ms
            )
            if should_promote_overlap:
                flushed_reserved_bytes = model_state.audio_buffer.pending_byte_count
                deferred_overlap_payload = model_state.audio_buffer.flush(
                    chunk_period_ms=session.capabilities.chunk_period_ms or 1000
                )
                prior_committed = model_state.mergeable_committed_audio()
                if prior_committed is not None:
                    if deferred_overlap_payload is not None:
                        deferred_overlap_payload = overlap_policy.merge_audio_payloads(
                            prior_committed,
                            deferred_overlap_payload,
                        )
                    else:
                        deferred_overlap_payload = prior_committed
                if self.auto_responds() and deferred_overlap_payload is not None:
                    deferred_overlap_payload = dict(deferred_overlap_payload)
                    deferred_overlap_payload["force_listen"] = False
                if deferred_overlap_payload is not None:
                    model_state.retain_committed_audio(
                        deferred_overlap_payload,
                        operation_id=model_state.committed_audio_operation_id,
                        reserved_bytes=flushed_reserved_bytes,
                    )
                model_state.input_since_commit = deferred_overlap_payload is not None
                # Realtime path: defer the promoted response to the next terminal.
                model_state.deferred_response_create = True
                model_state.deferred_precreate_response = False
                deferred_overlap_payload = None
            else:
                had_pending_overlap_audio = model_state.audio_buffer.has_pending()
                model_state.audio_buffer.clear()
                model_state.input_since_commit = False
                if had_pending_overlap_audio:
                    # The pending turn is discarded wholesale, so its speech
                    # cannot be committed later.
                    model_state.speech_since_commit = False
                # Nothing pending: the overlap speech was already consumed unit by
                # unit — keep its marker so a trailing commit still closes the turn.
                if had_pending_overlap_audio and self._projector is not None:
                    self.emit_events(discard_pending_input_audio(self._projector, session.overlap_speech_ms))

        session.reset_overlap_speech()
        mergeable = model_state.mergeable_committed_audio()
        if can_promote_overlap and model_state.deferred_response_create and mergeable is not None:
            if session.capabilities.supports_chat_fallback and helpers.assistant_playback_active(session):
                # Keep the deferred marker until the final playback ACK can
                # release this turn; no other terminal event may follow.
                return True, None
            deferred_overlap_payload = mergeable
            model_state.deferred_response_create = False
            model_state.input_since_commit = False
            model_state.speech_since_commit = False
        return True, deferred_overlap_payload
