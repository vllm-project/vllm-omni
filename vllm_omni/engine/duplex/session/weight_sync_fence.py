# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Which duplex sessions sampled under the weights in force, and the gate
around a weight update.

A session that has submitted input holds KV computed under the weights in
force at that submit, so a weight update under it would sample from mixed
weights. The frontend arms the fence around each weight-sync entry point and
refuses the call while such a session is open; once ``start_weight_update``
succeeds, an update session stays open until ``finish_weight_update`` succeeds.
While a fenced call is in flight, an update session is open, or a failed update
left the weights mixed, new input is refused instead: at admission like
``input_backpressure``, and at the submit site for an input admitted before
the fence armed.

The frontend loop arms and the orchestrator loop submits, so one lock covers
every field and each side's check-and-set is one critical section: a submit
that passes the gate is counted before it awaits, and the arming call sees
that count.
"""

from __future__ import annotations

import threading
from typing import Any

from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError


class DuplexWeightSyncInProgressError(DuplexInputCapacityError):
    """An input the weight-sync fence refused; the client sends it again once the update is over.

    Unlike a capacity refusal, nothing of the unit stays buffered for an
    engine-side retry: the append owner drops it.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code="weight_sync_in_progress")


class DuplexWeightSyncFence:
    """Gate between the frontend's weight-sync calls and the sessions' stage submits."""

    RECOVERY_MESSAGE = (
        "A weight update failed. Check requires_recovery in the weight transfer status. "
        "If true, recreate the rollout engine before calling start_weight_update, update_weights "
        "or finish_weight_update again."
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._armed = 0
        self._updating = False
        self._failed = False
        self._appended: set[str] = set()
        self._inflight: dict[str, int] = {}

    def arm(self) -> None:
        """Hold the gate for one call in flight: new input is refused until the matching ``disarm``."""
        with self._lock:
            self._armed += 1

    def arm_if_idle(self) -> list[str]:
        """Arm atomically or return the sessions that prevent a weight update."""
        with self._lock:
            if self._appended or self._inflight:
                return sorted(self._appended | self._inflight.keys())
            self._armed += 1
            return []

    def disarm(self) -> None:
        """Release one ``arm``; call-scoped refusal ends once every armed call has released it."""
        with self._lock:
            self._armed -= 1

    def begin_update(self) -> None:
        """Open an update session after ``start_weight_update`` succeeds; input stays refused until ``end_update``."""
        with self._lock:
            self._updating = True

    def mark_failed(self) -> None:
        """Record that ``update_weights`` or ``finish_weight_update`` raised and may have left weights mixed."""
        with self._lock:
            self._failed = True

    def end_update(self) -> None:
        """Close the update session after ``finish_weight_update`` succeeds, clearing any prior failure."""
        with self._lock:
            self._updating = False
            self._failed = False

    @property
    def updating(self) -> bool:
        """Whether a weight-update session is currently open."""
        with self._lock:
            return self._updating

    @property
    def failed(self) -> bool:
        """Whether a weight write or finish failed and has not yet been closed by a successful finish."""
        with self._lock:
            return self._failed

    def state(self) -> dict[str, Any]:
        """``{"armed": bool, "dirty": bool, "sessions": list[str]}``: the sessions are the appending ones, sorted.

        ``armed`` means input is refused: an update session is open, a fenced
        call is in flight, or a failed update left the weights mixed. ``dirty``
        means a weight write or finish failed and no subsequent finish has
        succeeded yet. A session is appending once one of its stage submits
        completed or while one is in flight, until it is forgotten.
        """
        with self._lock:
            return {
                "armed": self._updating or self._failed or self._armed > 0,
                "dirty": self._failed,
                "sessions": sorted(self._appended | self._inflight.keys()),
            }

    def refusal(self) -> DuplexWeightSyncInProgressError | None:
        """What new input is refused with right now, or ``None`` while the gate is open."""
        with self._lock:
            return self._refusal()

    def _refusal(self) -> DuplexWeightSyncInProgressError | None:
        if self._failed:
            return DuplexWeightSyncInProgressError(f"input refused: {self.RECOVERY_MESSAGE}")
        if self._updating or self._armed:
            return DuplexWeightSyncInProgressError(
                "input refused: a weight update is in progress; send the input again after finish_weight_update"
            )
        return None

    def begin_submit(self, session_id: str) -> None:
        """Pass the gate and count one stage submit in flight.

        Raises:
            DuplexWeightSyncInProgressError: while a fenced call is in flight,
                an update session is open, or a failed update left the weights
                mixed.
        """
        with self._lock:
            refusal = self._refusal()
            if refusal is not None:
                raise refusal
            self._inflight[session_id] = self._inflight.get(session_id, 0) + 1

    def end_submit(self, session_id: str, *, submitted: bool) -> None:
        """Settle one ``begin_submit``; a completed submit leaves the session appending until ``forget``.

        A session forgotten while this submit was in flight stays forgotten.
        """
        with self._lock:
            in_flight = self._inflight.get(session_id)
            if in_flight is None:
                return
            if submitted:
                self._appended.add(session_id)
            if in_flight > 1:
                self._inflight[session_id] = in_flight - 1
            else:
                self._inflight.pop(session_id)

    def forget(self, session_id: str) -> None:
        """Drop a closed session: its KV no longer constrains weight updates."""
        with self._lock:
            self._appended.discard(session_id)
            self._inflight.pop(session_id, None)


__all__ = ["DuplexWeightSyncFence", "DuplexWeightSyncInProgressError"]
