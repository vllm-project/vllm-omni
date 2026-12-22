# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Client input framing for Vidu S3.

Avatar takes 48 kHz mono ``pcm_f32le`` cut into 0.5 s units (the PersonaPlex
pattern: :class:`FixedFramePcmAppendBuffer` validates the format and rate and
refuses anything else). Editing takes camera frames only: the first unit is one
frame, the head of the causal VAE, and every later one is four.
"""

from __future__ import annotations

import pybase64 as base64

from vllm_omni.diffusion.models.vidu_s3.rollout import (
    AUDIO_SAMPLE_RATE,
    AVATAR_CHUNK_SAMPLES,
    EDITING_FIRST_UNIT_FRAMES,
    EDITING_UNIT_FRAMES,
)
from vllm_omni.diffusion.models.vidu_s3.utils import decode_image
from vllm_omni.engine.duplex.plugin import PcmAppendBuffer, PcmAppendReservation
from vllm_omni.model_executor.common.duplex.pcm_buffer import (
    FixedFramePcmAppendBuffer,
    FixedFramePcmAppendReservation,
)
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    AVATAR_CHUNK_PERIOD_MS,
    EDITING_CHUNK_PERIOD_MS,
)


class ViduS3PcmAppendBuffer(FixedFramePcmAppendBuffer):
    """Transactionally frame 48 kHz float PCM into Vidu S3 Avatar 0.5 s units."""

    def __init__(self) -> None:
        super().__init__(
            sample_rate_hz=AUDIO_SAMPLE_RATE,
            frame_samples=AVATAR_CHUNK_SAMPLES,
            chunk_period_ms=AVATAR_CHUNK_PERIOD_MS,
            model="Vidu S3 Avatar",
            raw_bytes=True,
        )

    def prepare_backlog(self, *, operation_id: str, chunk_period_ms: int) -> FixedFramePcmAppendReservation | None:
        self._require_chunk_period(chunk_period_ms)
        if self.pending_byte_count < self.frame_bytes:
            return None
        template: dict[str, object] = {"type": "audio", "format": "pcm_f32le", "sample_rate_hz": AUDIO_SAMPLE_RATE}
        return self._reserve_frame(template, operation_id=operation_id, flush=False)


class ViduS3VideoAppendReservation(PcmAppendReservation):
    __slots__ = ("_active", "_frames", "_owner", "operation_id", "payload")

    def __init__(
        self,
        *,
        owner: ViduS3VideoAppendBuffer,
        operation_id: str,
        payload: dict[str, object] | None,
        frames: list[str],
    ) -> None:
        self._owner = owner
        self.operation_id = operation_id
        self.payload = payload
        self._frames = frames
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return sum(len(frame) for frame in self._frames)

    def commit(self) -> None:
        self._owner._commit_reservation(self)

    def rollback(self) -> None:
        self._owner._rollback_reservation(self)


class ViduS3VideoAppendBuffer(PcmAppendBuffer):
    """Transactionally cut Editing camera frames into a one-frame unit, then units of four.

    An Editing append carries ``video_frames`` and no audio; audio is refused, and so
    is an append with a frame that cannot be decoded.
    A flush pads a short tail by repeating its last frame, so every unit the
    model receives is a whole chunk.

    Each new model history starts with one frame: when the rollout opens, and
    after :meth:`open_head`. That unit says in ``head`` what it is opened for.
    Clearing uncommitted input within a running rollout must preserve its
    cadence.
    """

    model = "Vidu S3 Editing"

    def __init__(self) -> None:
        self._frames: list[str] = []
        self._unit_frames = EDITING_FIRST_UNIT_FRAMES
        self._head: dict[str, int] = {}
        self._reservations: list[ViduS3VideoAppendReservation] = []

    @property
    def pending_byte_count(self) -> int:
        return sum(len(frame) for frame in self._frames)

    def has_pending(self) -> bool:
        return bool(self._frames)

    def has_ready_unit(self, *, chunk_period_ms: int) -> bool:
        del chunk_period_ms
        return len(self._frames) >= self._unit_frames

    def has_reserved(self) -> bool:
        return any(reservation.active for reservation in self._reservations)

    def restart(self) -> None:
        self.clear()
        self._head.clear()
        self._unit_frames = EDITING_FIRST_UNIT_FRAMES

    def open_head(self, reason: str, revision: int) -> None:
        """Cut the next unit as the one-frame head of a new history, opened for ``reason``."""
        # A partially buffered group is still in camera order. Its first frame
        # opens the new history and the remaining frames feed its next unit.
        self._head[reason] = revision
        self._unit_frames = EDITING_FIRST_UNIT_FRAMES

    def cancel_head(self, reason: str) -> None:
        self._head.pop(reason, None)
        self._unit_frames = self._next_unit_frames()

    def _next_unit_frames(self) -> int:
        return EDITING_FIRST_UNIT_FRAMES if self._head else EDITING_UNIT_FRAMES

    def clear_force_listen(self) -> None:
        return

    def clear(self) -> None:
        for reservation in self._reservations:
            reservation._active = False
        self._reservations.clear()
        self._frames.clear()

    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        allow_emit: bool,
    ) -> ViduS3VideoAppendReservation | None:
        self._require_chunk_period(chunk_period_ms)
        if any(reservation.active and reservation.operation_id == operation_id for reservation in self._reservations):
            raise ValueError(f"{self.model} duplicate active operation_id: {operation_id}")
        if payload.get("audio"):
            raise ValueError(f"{self.model} takes video_frames only; send appends without audio")
        frames = payload.get("video_frames")
        if not isinstance(frames, list) or not frames or not all(isinstance(frame, str) and frame for frame in frames):
            raise ValueError(f"{self.model} append requires video_frames")
        # A frame that fails on the stage ends the session; one refused here costs only its append.
        for frame in frames:
            decode_image(base64.b64decode(frame, validate=True))
        self._frames.extend(frames)
        if not allow_emit or len(self._frames) < self._unit_frames:
            return None
        return self._reserve_unit(operation_id=operation_id, flush=False)

    def prepare_backlog(self, *, operation_id: str, chunk_period_ms: int) -> ViduS3VideoAppendReservation | None:
        self._require_chunk_period(chunk_period_ms)
        if len(self._frames) < self._unit_frames:
            return None
        return self._reserve_unit(operation_id=operation_id, flush=False)

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> ViduS3VideoAppendReservation:
        self._require_chunk_period(chunk_period_ms)
        if not self._frames:
            reservation = ViduS3VideoAppendReservation(owner=self, operation_id=operation_id, payload=None, frames=[])
            self._reservations.append(reservation)
            return reservation
        return self._reserve_unit(operation_id=operation_id, flush=True)

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        reservation = self.prepare_commit(operation_id="vidu-s3-flush", chunk_period_ms=chunk_period_ms)
        payload = reservation.payload
        reservation.commit()
        return payload

    def _require_chunk_period(self, chunk_period_ms: int) -> None:
        if chunk_period_ms != EDITING_CHUNK_PERIOD_MS:
            raise ValueError(f"{self.model} chunk_period_ms must be {EDITING_CHUNK_PERIOD_MS}")

    def _reserve_unit(self, *, operation_id: str, flush: bool) -> ViduS3VideoAppendReservation:
        size = self._unit_frames
        taken = self._frames[:size]
        del self._frames[: len(taken)]
        unit = list(taken)
        if flush:
            unit.extend([unit[-1]] * (size - len(unit)))
        payload: dict[str, object] = {"type": "video", "video_frames": unit}
        if flush:
            payload["final"] = True
        if self._head and size == EDITING_FIRST_UNIT_FRAMES:
            payload["head"], self._head = self._head, {}
        self._unit_frames = self._next_unit_frames()
        reservation = ViduS3VideoAppendReservation(owner=self, operation_id=operation_id, payload=payload, frames=taken)
        self._reservations.append(reservation)
        return reservation

    def _commit_reservation(self, reservation: ViduS3VideoAppendReservation) -> None:
        if not reservation.active:
            return
        reservation._active = False
        self._reservations.remove(reservation)

    def _rollback_reservation(self, reservation: ViduS3VideoAppendReservation) -> None:
        if not reservation.active:
            return
        try:
            index = self._reservations.index(reservation)
        except ValueError:
            reservation._active = False
            return
        # Later reservations were taken after this one: they go back too, in order.
        rolled_back = self._reservations[index:]
        restored = [frame for item in rolled_back if item.active for frame in item._frames]
        if reservation.payload is not None:
            self._unit_frames = len(reservation.payload["video_frames"])
        for item in rolled_back:
            if item.active and item.payload is not None:
                self._head = {**item.payload.get("head", {}), **self._head}
        self._frames[:0] = restored
        for item in rolled_back:
            item._active = False
        del self._reservations[index:]


__all__ = [
    "ViduS3PcmAppendBuffer",
    "ViduS3VideoAppendBuffer",
    "ViduS3VideoAppendReservation",
]
