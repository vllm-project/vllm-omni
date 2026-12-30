# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-local session ownership for LingBot-VA.

The locked LingBot-VA server keeps one set of prompt, transformer and
streaming-VAE caches. A worker therefore can own at most one active session.
This module validates that ownership and the native request sequence:

    reset -> action chunk -> keyframe update -> next action chunk

It does not schedule requests and does not mutate model tensors. The pipeline
executes the native operation and reports its outcome here.

Callers must serialize operations on one worker. close records cleanup after
the pipeline has cleared the native caches. A failed operation leaves the slot
in FAILED until the owning session is reset or closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class LingBotSlotPhase(str, Enum):
    EMPTY = "empty"
    READY = "ready"
    ACTION_IN_FLIGHT = "action_in_flight"
    AWAITING_UPDATE = "awaiting_update"
    UPDATE_IN_FLIGHT = "update_in_flight"
    FAILED = "failed"


class LingBotSessionError(RuntimeError):
    """Base error for a rejected LingBot worker session operation."""


class LingBotWorkerBusyError(LingBotSessionError):
    """The worker already owns another session or has an active operation."""


class LingBotSessionStateError(LingBotSessionError):
    """A lifecycle operation does not match the current slot state."""


class LingBotRequestRejectedError(LingBotSessionError):
    """A request does not belong to the active session, generation or order."""


@dataclass(frozen=True)
class LingBotPolicyIdentity:
    """Identifies the model behavior used to create a session generation."""

    name: str
    revision: str
    config_sha256: str

    def __post_init__(self) -> None:
        for field_name in ("name", "revision", "config_sha256"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class LingBotSessionEpoch:
    """Identity of one reset generation on a worker."""

    session_id: str
    generation: int
    policy: LingBotPolicyIdentity


@dataclass(frozen=True)
class LingBotChunkRequest:
    """Action chunk identity presented before model execution."""

    session_id: str
    generation: int
    chunk_index: int
    policy: LingBotPolicyIdentity

    def __post_init__(self) -> None:
        _validate_identity(self.session_id, self.generation)
        if self.chunk_index < 0:
            raise ValueError("chunk_index must be non-negative")


@dataclass(frozen=True)
class LingBotChunkLease:
    """One admitted action chunk that must be committed or failed."""

    session_id: str
    generation: int
    chunk_index: int
    policy: LingBotPolicyIdentity


@dataclass(frozen=True)
class LingBotContextUpdateLease:
    """Permission to update caches with feedback for a committed chunk."""

    session_id: str
    generation: int
    chunk_index: int
    policy: LingBotPolicyIdentity


@dataclass(frozen=True)
class LingBotSlotSnapshot:
    phase: LingBotSlotPhase
    session_id: str | None
    generation: int | None
    policy: LingBotPolicyIdentity | None
    next_chunk_index: int | None
    inflight_chunk_index: int | None
    failure_reason: str | None


def _validate_identity(session_id: str, generation: int) -> None:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if generation < 1:
        raise ValueError("generation must be positive")


class LingBotWorkerSession:
    """Exclusive-session bookkeeping for one LingBot model worker."""

    def __init__(self) -> None:
        self._phase = LingBotSlotPhase.EMPTY
        self._session_id: str | None = None
        self._generation: int | None = None
        self._issued_generation = 0
        self._policy: LingBotPolicyIdentity | None = None
        self._next_chunk_index: int | None = None
        self._inflight_action: LingBotChunkLease | None = None
        self._inflight_update: LingBotContextUpdateLease | None = None
        self._failure_reason: str | None = None

    def reset(
        self,
        session_id: str,
        policy: LingBotPolicyIdentity,
    ) -> LingBotSessionEpoch:
        """Start a fresh generation and invalidate every older request."""
        self._require_available_owner(session_id, operation="reset")
        self._issued_generation += 1
        self._phase = LingBotSlotPhase.READY
        self._session_id = session_id
        self._generation = self._issued_generation
        self._policy = policy
        self._next_chunk_index = 0
        self._inflight_action = None
        self._inflight_update = None
        self._failure_reason = None
        return LingBotSessionEpoch(
            session_id=session_id,
            generation=self._issued_generation,
            policy=policy,
        )

    def start_chunk(self, request: LingBotChunkRequest) -> LingBotChunkLease:
        """Admit the next ordered action chunk."""
        self._require_phase_for_action()
        self._validate_request(request, expected_chunk_index=self._next_chunk_index)

        lease = LingBotChunkLease(
            session_id=request.session_id,
            generation=request.generation,
            chunk_index=request.chunk_index,
            policy=request.policy,
        )
        self._inflight_action = lease
        self._phase = LingBotSlotPhase.ACTION_IN_FLIGHT
        return lease

    def commit_chunk(self, lease: LingBotChunkLease) -> None:
        """Commit action inference and require feedback before the next chunk."""
        self._require_inflight_action(lease, operation="commit")
        if self._next_chunk_index is None:
            raise LingBotSessionStateError("session has no next chunk index")
        self._next_chunk_index = lease.chunk_index + 1
        self._inflight_action = None
        self._phase = LingBotSlotPhase.AWAITING_UPDATE

    def fail_chunk(self, lease: LingBotChunkLease, reason: str) -> None:
        """Invalidate a partially updated worker after action inference fails."""
        self._require_inflight_action(lease, operation="fail")
        self._mark_failed(reason)

    def start_context_update(self, request: LingBotChunkRequest) -> LingBotContextUpdateLease:
        """Admit feedback for the most recently committed action chunk."""
        if self._phase is LingBotSlotPhase.READY:
            raise LingBotSessionStateError("no context update is pending")
        if self._phase is LingBotSlotPhase.FAILED:
            raise LingBotSessionStateError(f"session failed and requires reset or close: {self._failure_reason}")
        if self._phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError("a LingBot operation is already in flight")
        if self._phase is LingBotSlotPhase.EMPTY:
            raise LingBotSessionStateError("session is empty; reset is required")
        if self._next_chunk_index is None:
            raise LingBotSessionStateError("session has no committed chunk")
        expected_chunk_index = self._next_chunk_index - 1
        self._validate_request(request, expected_chunk_index=expected_chunk_index)

        lease = LingBotContextUpdateLease(
            session_id=request.session_id,
            generation=request.generation,
            chunk_index=request.chunk_index,
            policy=request.policy,
        )
        self._inflight_update = lease
        self._phase = LingBotSlotPhase.UPDATE_IN_FLIGHT
        return lease

    def commit_context_update(self, lease: LingBotContextUpdateLease) -> None:
        """Commit the cache update and allow the next action chunk."""
        self._require_inflight_update(lease, operation="commit")
        self._inflight_update = None
        self._phase = LingBotSlotPhase.READY

    def fail_context_update(self, lease: LingBotContextUpdateLease, reason: str) -> None:
        """Invalidate the worker after a partial context-cache update."""
        self._require_inflight_update(lease, operation="fail")
        self._mark_failed(reason)

    def fail(self, reason: str) -> None:
        """Invalidate the slot after a failure outside a chunk or update lease.

        The pipeline uses this when a native reset or cache cleanup fails and
        the worker state can no longer be trusted. The owning session must
        reset or close the worker before another session can use it.
        """
        if self._phase is LingBotSlotPhase.EMPTY:
            raise LingBotSessionStateError("cannot fail an empty session; reset is required")
        if self._phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError("cannot fail a session with an operation in flight; fail the lease instead")
        self._mark_failed(reason)

    def close(self, session_id: str) -> bool:
        """Record completed cleanup and release the worker owner.

        Returns False when the worker is already empty. The pipeline must
        clear the native caches before calling this method. A committed final
        action chunk may be closed without sending a feedback update.
        """
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if self._phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError("cannot close a worker with an operation in flight")
        if self._phase is LingBotSlotPhase.EMPTY:
            return False
        if session_id != self._session_id:
            raise LingBotWorkerBusyError(f"worker belongs to session {self._session_id!r}, not {session_id!r}")
        self._phase = LingBotSlotPhase.EMPTY
        self._session_id = None
        self._generation = None
        self._policy = None
        self._next_chunk_index = None
        self._inflight_action = None
        self._inflight_update = None
        self._failure_reason = None
        return True

    def snapshot(self) -> LingBotSlotSnapshot:
        inflight = self._inflight_action or self._inflight_update
        return LingBotSlotSnapshot(
            phase=self._phase,
            session_id=self._session_id,
            generation=self._generation,
            policy=self._policy,
            next_chunk_index=self._next_chunk_index,
            inflight_chunk_index=inflight.chunk_index if inflight is not None else None,
            failure_reason=self._failure_reason,
        )

    def _require_available_owner(self, session_id: str, *, operation: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if self._phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError(f"cannot {operation} while an operation is in flight")
        if self._phase is not LingBotSlotPhase.EMPTY and self._session_id != session_id:
            raise LingBotWorkerBusyError(f"worker belongs to session {self._session_id!r}, not {session_id!r}")

    def _require_phase_for_action(self) -> None:
        if self._phase is LingBotSlotPhase.EMPTY:
            raise LingBotSessionStateError("session is empty; reset is required")
        if self._phase is LingBotSlotPhase.FAILED:
            raise LingBotSessionStateError(f"session failed and requires reset or close: {self._failure_reason}")
        if self._phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError("a LingBot operation is already in flight")
        if self._phase is LingBotSlotPhase.AWAITING_UPDATE:
            raise LingBotSessionStateError("context update is required before the next chunk")

    def _validate_request(self, request: LingBotChunkRequest, *, expected_chunk_index: int | None) -> None:
        if request.session_id != self._session_id:
            raise LingBotRequestRejectedError(
                f"request belongs to {request.session_id!r}, worker owns {self._session_id!r}"
            )
        if request.generation != self._generation:
            raise LingBotRequestRejectedError(
                f"stale generation {request.generation}; active generation is {self._generation}"
            )
        if request.policy != self._policy:
            raise LingBotRequestRejectedError("request policy does not match the active reset generation")
        if request.chunk_index != expected_chunk_index:
            raise LingBotRequestRejectedError(f"expected chunk {expected_chunk_index}, got {request.chunk_index}")

    def _require_inflight_action(self, lease: LingBotChunkLease, *, operation: str) -> None:
        if self._phase is not LingBotSlotPhase.ACTION_IN_FLIGHT:
            raise LingBotSessionStateError(f"cannot {operation} action when no chunk is in flight")
        if lease != self._inflight_action:
            raise LingBotSessionStateError(f"cannot {operation} a lease that does not match the action chunk")

    def _require_inflight_update(self, lease: LingBotContextUpdateLease, *, operation: str) -> None:
        if self._phase is not LingBotSlotPhase.UPDATE_IN_FLIGHT:
            raise LingBotSessionStateError(f"cannot {operation} update when no update is in flight")
        if lease != self._inflight_update:
            raise LingBotSessionStateError(f"cannot {operation} a lease that does not match the context update")

    def _mark_failed(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        self._failure_reason = reason
        self._inflight_action = None
        self._inflight_update = None
        self._phase = LingBotSlotPhase.FAILED
