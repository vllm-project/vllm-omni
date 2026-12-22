# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Commit-only PCM buffer for AURA duplex (emit whole utterance on commit)."""

from __future__ import annotations

import binascii

import pybase64 as base64

from vllm_omni.engine.duplex.pcm_reservation import (
    commit_ordered_reservation,
    rollback_ordered_reservation,
)
from vllm_omni.engine.duplex.plugin import PcmAppendBuffer, PcmAppendReservation

_SAMPLE_BYTES = 4
_DEFAULT_SAMPLE_RATE_HZ = 16000


class AuraPcmAppendReservation(PcmAppendReservation):
    __slots__ = ("_active", "_owner", "_raw", "_reserved_bytes", "operation_id", "payload")

    def __init__(
        self,
        *,
        owner: AuraPcmAppendBuffer,
        operation_id: str,
        payload: dict[str, object] | None,
        raw: bytes,
        reserved_bytes: int | None = None,
    ) -> None:
        self._owner = owner
        self.operation_id = operation_id
        self.payload = payload
        self._raw = raw
        self._reserved_bytes = len(raw) if reserved_bytes is None else reserved_bytes
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return self._reserved_bytes

    def commit(self) -> None:
        commit_ordered_reservation(self._owner._reservations, self, head_only=False)

    def rollback(self) -> None:
        rollback_ordered_reservation(
            self._owner._reservations,
            self,
            self._owner._buffer,
            active_only=True,
        )


class AuraPcmAppendBuffer(PcmAppendBuffer):
    """Accumulate PCM until commit; ignore 1s auto-flush unit semantics."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._sample_rate_hz: int | None = None
        self._speech_frames: list[str] = []
        self._observation_frames: list[str] = []
        self._reservations: list[AuraPcmAppendReservation] = []
        self._had_speech = False

    @property
    def pending_byte_count(self) -> int:
        # Include retained video frame wire sizes so admission/release accounting
        # stays balanced after the mailbox releases the full append reservation.
        return len(self._buffer) + sum(map(len, self._speech_frames)) + sum(map(len, self._observation_frames))

    def clear(self) -> None:
        self._buffer.clear()
        self._speech_frames.clear()
        self._observation_frames.clear()
        self._reservations.clear()
        self._had_speech = False

    def clear_force_listen(self) -> None:
        return

    def has_pending(self) -> bool:
        return bool(self._buffer or self._speech_frames or self._observation_frames)

    def has_reserved(self) -> bool:
        return any(reservation.active for reservation in self._reservations)

    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        allow_emit: bool,
    ) -> AuraPcmAppendReservation | None:
        del chunk_period_ms, allow_emit, operation_id
        fmt = payload.get("format")
        sample_rate_hz = payload.get("sample_rate_hz")
        audio = payload.get("audio")
        frames = payload.get("video_frames")
        latest = [f for f in frames if isinstance(f, str) and f][-2:] if isinstance(frames, list) else []
        if not audio and payload.get("speech_active"):
            return None
        if not audio and payload.get("independent_video", payload.get("is_speech") is False):
            if latest:
                self._observation_frames = latest
            return None
        if latest:
            self._speech_frames = latest
        if payload.get("speech_active"):
            self._observation_frames.clear()
        if fmt != "pcm_f32le" or not isinstance(sample_rate_hz, int) or not isinstance(audio, str):
            return None

        try:
            raw = base64.b64decode(audio, validate=True)
        except (binascii.Error, ValueError):
            return None
        if len(raw) % _SAMPLE_BYTES:
            return None

        if self._sample_rate_hz is not None and self._sample_rate_hz != sample_rate_hz:
            raise ValueError("AURA duplex audio append sample_rate_hz changed within a session")
        self._sample_rate_hz = sample_rate_hz
        self._buffer.extend(raw)
        self._had_speech = self._had_speech or bool(payload.get("is_speech", True))
        return None

    def can_commit_observation(self) -> bool:
        """Accept independent frames or a legacy camera turn with silent PCM."""
        return bool(self._observation_frames or (self._buffer and self._speech_frames and not self._had_speech))

    def prepare_observation(self, *, operation_id: str, chunk_period_ms: int) -> AuraPcmAppendReservation:
        if not self._observation_frames and self.can_commit_observation():
            return self.prepare_commit(operation_id=operation_id, chunk_period_ms=chunk_period_ms)
        frames, self._observation_frames = self._observation_frames, []
        return self._reserve(operation_id, b"", frames, is_speech=False, reserved_bytes=sum(map(len, frames)))

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> AuraPcmAppendReservation:
        reserved_bytes = self.pending_byte_count
        raw = bytes(self._buffer)
        frames = self._speech_frames if raw or self._speech_frames else self._observation_frames
        is_speech = self._had_speech
        self._buffer.clear()
        self._speech_frames = []
        self._observation_frames = []
        self._had_speech = False
        return self._reserve(operation_id, raw, frames, is_speech=is_speech, reserved_bytes=reserved_bytes)

    def _reserve(
        self, operation_id: str, raw: bytes, frames: list[str], *, is_speech: bool, reserved_bytes: int
    ) -> AuraPcmAppendReservation:
        payload: dict[str, object] | None = None
        if raw or frames:
            payload = {
                "type": "audio",
                "audio": base64.b64encode(raw).decode("ascii"),
                "format": "pcm_f32le",
                "sample_rate_hz": self._sample_rate_hz or _DEFAULT_SAMPLE_RATE_HZ,
                "final": True,
                "is_speech": is_speech,
                "aura_turn_commit": True,
            }
            if frames:
                payload["video_frames"] = frames
        reservation = AuraPcmAppendReservation(
            owner=self, operation_id=operation_id, payload=payload, raw=raw, reserved_bytes=reserved_bytes
        )
        self._reservations.append(reservation)
        return reservation

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        reservation = self.prepare_commit(
            operation_id="flush",
            chunk_period_ms=chunk_period_ms,
        )
        reservation.commit()
        return reservation.payload


__all__ = ["AuraPcmAppendBuffer", "AuraPcmAppendReservation"]
