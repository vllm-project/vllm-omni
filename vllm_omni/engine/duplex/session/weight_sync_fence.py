# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Which duplex sessions sampled under the weights in force, and the gate
around a weight update.

A session that has submitted input holds KV computed under the weights in
force at that submit, so a weight update under it would sample from mixed
weights. The frontend arms the fence around each weight-sync entry point and
refuses the call while such a session is open; while the fence is armed, or
after an update left the weights mixed, new input is refused instead: at
admission like ``input_backpressure``, and at the submit site for an input
admitted before the fence armed.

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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._armed = 0
        self._dirty = False
        self._appended: set[str] = set()
        self._inflight: dict[str, int] = {}

    def arm(self) -> None:
        """Hold the gate: new input is refused until the matching ``disarm``."""
        with self._lock:
            self._armed += 1

    def disarm(self) -> None:
        """Release one ``arm``; the gate opens once every armed call has released it."""
        with self._lock:
            self._armed -= 1

    def mark_dirty(self) -> None:
        """A weight update failed midway: new input stays refused until a start succeeds."""
        with self._lock:
            self._dirty = True

    def clear_dirty(self) -> None:
        with self._lock:
            self._dirty = False

    def state(self) -> dict[str, Any]:
        """``{"armed": bool, "dirty": bool, "sessions": list[str]}``: the sessions are the appending ones, sorted.

        A session is appending once one of its stage submits completed or while
        one is in flight, until it is forgotten.
        """
        with self._lock:
            return {
                "armed": self._armed > 0,
                "dirty": self._dirty,
                "sessions": sorted(self._appended | self._inflight.keys()),
            }

    def refusal(self) -> DuplexWeightSyncInProgressError | None:
        """What new input is refused with right now, or ``None`` while the gate is open."""
        with self._lock:
            return self._refusal()

    def _refusal(self) -> DuplexWeightSyncInProgressError | None:
        if self._dirty:
            return DuplexWeightSyncInProgressError(
                "input refused: a weight update failed and the weights are mixed; "
                "run start_weight_update, update_weights and finish_weight_update to completion, "
                "then send the input again"
            )
        if self._armed:
            return DuplexWeightSyncInProgressError(
                "input refused: a weight update is in progress; send the input again after finish_weight_update"
            )
        return None

    def begin_submit(self, session_id: str) -> None:
        """Pass the gate and count one stage submit in flight.

        Raises:
            DuplexWeightSyncInProgressError: while a weight-sync call is in
                progress or one failed and left the weights mixed.
        """
        with self._lock:
            refusal = self._refusal()
            if refusal is not None:
                raise refusal
            self._inflight[session_id] = self._inflight.get(session_id, 0) + 1

    def end_submit(self, session_id: str, *, submitted: bool) -> None:
        """Settle one ``begin_submit``; a completed submit leaves the session appending until ``forget``."""
        with self._lock:
            in_flight = self._inflight.get(session_id)
            if in_flight is None:
                # Forgotten while this submit was in flight: it stays forgotten.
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
