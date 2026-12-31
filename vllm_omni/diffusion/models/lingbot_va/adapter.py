# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""OpenPI request adapter for one worker-resident LingBot-VA model.

OpenPI has one infer endpoint while the native LingBot-VA server expects an
explicit reset, an action chunk, and a key-frame cache update between chunks.
This adapter maps one OpenPI session onto that sequence:

    reset request  -> native reset -> action chunk 0
    next request   -> native KV update -> action chunk 1

Chunk 0 is the parity-verified unit against the native LIBERO reference.
The KV-update path for later chunks is implemented but still under
diagnosis and has not yet reached the reference tolerance.

The model worker is exclusive to one session. Request identity, chunk order
and cleanup follow :class:`LingBotWorkerSession`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from vllm_omni.diffusion.models.lingbot_va.actions import native_actions_to_openpi, validate_native_actions
from vllm_omni.diffusion.models.lingbot_va.backend import LingBotNativeBackend
from vllm_omni.diffusion.models.lingbot_va.processing import (
    expected_feedback_key_frames,
    parse_openpi_feedback,
    parse_openpi_reset,
)
from vllm_omni.diffusion.models.lingbot_va.protocol import LingBotContextFeedback, LingBotObservation
from vllm_omni.diffusion.models.lingbot_va.session import (
    LingBotChunkRequest,
    LingBotPolicyIdentity,
    LingBotRequestRejectedError,
    LingBotSessionStateError,
    LingBotSlotPhase,
    LingBotSlotSnapshot,
    LingBotWorkerBusyError,
    LingBotWorkerSession,
)


@dataclass(frozen=True)
class LingBotStepResult:
    """One OpenPI-visible action chunk plus native parity diagnostics."""

    session_id: str
    generation: int
    chunk_index: int
    wire_actions: np.ndarray
    native_actions: np.ndarray
    context_updated: bool


class LingBotOpenPIAdapter:
    """Stateful OpenPI-to-native operation mapping for one LingBot worker."""

    def __init__(self, backend: LingBotNativeBackend) -> None:
        identity = getattr(backend, "policy_identity", None)
        if not isinstance(identity, LingBotPolicyIdentity):
            raise TypeError("LingBot backend must expose a LingBotPolicyIdentity as policy_identity")
        self._backend = backend
        self._policy = identity
        self._slot = LingBotWorkerSession()
        self._session_prompt: str | None = None
        self._initial_observation: LingBotObservation | None = None
        self._last_native_actions: np.ndarray | None = None

    @property
    def policy_identity(self) -> LingBotPolicyIdentity:
        return self._policy

    def snapshot(self) -> LingBotSlotSnapshot:
        return self._slot.snapshot()

    def reset_and_infer(
        self,
        *,
        session_id: str,
        robot_obs: Mapping[str, object],
        seed: int | None = None,
    ) -> LingBotStepResult:
        """Start a new generation and return its first action chunk."""
        request = parse_openpi_reset(robot_obs, seed=seed)
        epoch = self._slot.reset(session_id, self._policy)
        try:
            self._backend.reset(prompt=request.prompt, seed=request.seed)
        except Exception as exc:
            self._slot.fail(f"native reset failed: {exc}")
            raise
        lease = self._slot.start_chunk(
            LingBotChunkRequest(
                session_id=session_id,
                generation=epoch.generation,
                chunk_index=0,
                policy=self._policy,
            )
        )
        try:
            native = self._validated_actions(self._backend.infer_actions(request.observation))
        except Exception as exc:
            self._slot.fail_chunk(lease, f"native action failed: {exc}")
            raise
        self._slot.commit_chunk(lease)
        self._session_prompt = request.prompt
        self._initial_observation = request.observation
        # Keep a private copy: the result's native_actions array is handed to
        # callers (diagnostics) and must not alias the feedback validation target.
        self._last_native_actions = np.array(native, dtype=np.float32, copy=True)
        return self._result(
            session_id=session_id,
            generation=epoch.generation,
            chunk_index=0,
            native=native,
            context_updated=False,
        )

    def update_and_infer(
        self,
        *,
        session_id: str,
        robot_obs: Mapping[str, object],
    ) -> LingBotStepResult:
        """Commit feedback for the previous chunk and return the next chunk."""
        snapshot = self._slot.snapshot()
        self._require_feedback_phase(snapshot, session_id)
        if self._session_prompt is None or self._initial_observation is None:
            raise LingBotSessionStateError("session has no stored reset context")
        generation = snapshot.generation
        policy = snapshot.policy
        next_chunk_index = snapshot.next_chunk_index
        if generation is None or policy is None or next_chunk_index is None:
            raise LingBotSessionStateError("session snapshot is missing generation or chunk state")
        # Validate all client data before mutating the native caches. The
        # feedback must belong to the chunk that was just returned: the key
        # frame count follows that chunk index and the state must equal its
        # actions, so a replayed earlier feedback cannot advance the caches.
        feedback = parse_openpi_feedback(
            robot_obs,
            expected_prompt=self._session_prompt,
            expected_key_frames=expected_feedback_key_frames(next_chunk_index - 1),
        )
        if self._last_native_actions is None or not np.array_equal(feedback.state, self._last_native_actions):
            raise LingBotRequestRejectedError(
                "LingBot feedback state must equal the most recent action chunk returned for this session"
            )

        update_lease = self._slot.start_context_update(
            LingBotChunkRequest(
                session_id=session_id,
                generation=generation,
                chunk_index=next_chunk_index - 1,
                policy=policy,
            )
        )
        try:
            self._backend.update_context(
                LingBotContextFeedback(key_frames=feedback.key_frames, state=feedback.state)
            )
        except Exception as exc:
            self._slot.fail_context_update(update_lease, f"native context update failed: {exc}")
            raise
        self._slot.commit_context_update(update_lease)

        chunk_lease = self._slot.start_chunk(
            LingBotChunkRequest(
                session_id=session_id,
                generation=generation,
                chunk_index=next_chunk_index,
                policy=policy,
            )
        )
        try:
            # After reset the native action branch ignores the observation and
            # continues from the KV cache. Replaying the reset observation
            # matches the locked M0 sequence where the follow-up action payload
            # repeats the initial observation and prompt.
            native = self._validated_actions(self._backend.infer_actions(self._initial_observation))
        except Exception as exc:
            self._slot.fail_chunk(chunk_lease, f"native action failed: {exc}")
            raise
        self._slot.commit_chunk(chunk_lease)
        self._last_native_actions = np.array(native, dtype=np.float32, copy=True)
        return self._result(
            session_id=session_id,
            generation=generation,
            chunk_index=next_chunk_index,
            native=native,
            context_updated=True,
        )

    def close_session(self, session_id: str) -> bool:
        """Clear native caches and release the worker owner."""
        snapshot = self._slot.snapshot()
        if snapshot.phase is LingBotSlotPhase.EMPTY:
            return False
        if snapshot.session_id != session_id:
            raise LingBotWorkerBusyError(
                f"worker belongs to session {snapshot.session_id!r}, not {session_id!r}"
            )
        if snapshot.phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError("cannot close a worker with an operation in flight")
        try:
            self._backend.close()
        except Exception as exc:
            self._slot.fail(f"native close failed: {exc}")
            raise
        released = self._slot.close(session_id)
        self._session_prompt = None
        self._initial_observation = None
        self._last_native_actions = None
        return released

    @staticmethod
    def _require_feedback_phase(snapshot: LingBotSlotSnapshot, session_id: str) -> None:
        if snapshot.phase is LingBotSlotPhase.EMPTY:
            raise LingBotSessionStateError("session is empty; reset is required")
        if snapshot.session_id != session_id:
            raise LingBotRequestRejectedError(
                f"request belongs to {session_id!r}, worker owns {snapshot.session_id!r}"
            )
        if snapshot.phase is LingBotSlotPhase.FAILED:
            raise LingBotSessionStateError(
                f"session failed and requires reset or close: {snapshot.failure_reason}"
            )
        if snapshot.phase in {
            LingBotSlotPhase.ACTION_IN_FLIGHT,
            LingBotSlotPhase.UPDATE_IN_FLIGHT,
        }:
            raise LingBotWorkerBusyError("a LingBot operation is already in flight")
        if snapshot.phase is not LingBotSlotPhase.AWAITING_UPDATE:
            raise LingBotSessionStateError("no context update is pending")

    @staticmethod
    def _validated_actions(actions: object) -> np.ndarray:
        native = validate_native_actions(actions)
        return np.array(native, dtype=np.float32, copy=True)

    @staticmethod
    def _result(
        *,
        session_id: str,
        generation: int,
        chunk_index: int,
        native: np.ndarray,
        context_updated: bool,
    ) -> LingBotStepResult:
        return LingBotStepResult(
            session_id=session_id,
            generation=generation,
            chunk_index=chunk_index,
            wire_actions=native_actions_to_openpi(native),
            native_actions=np.array(native, dtype=np.float32, copy=True),
            context_updated=context_updated,
        )
