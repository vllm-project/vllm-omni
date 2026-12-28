# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Transactional input for one committed Duo audio and video observation."""

from __future__ import annotations

import pybase64 as base64

from vllm_omni.engine.duplex.pcm_reservation import commit_ordered_reservation
from vllm_omni.engine.duplex.plugin import PcmAppendBuffer, PcmAppendReservation
from vllm_omni.model_executor.common.audio.pcm import PCM_F32LE_BYTES_PER_SAMPLE
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload

_SAMPLE_RATE_HZ = 16000


class _AppendReservation(PcmAppendReservation):
    """Undo an append rejected by the session's retained-byte limit."""

    payload = None
    byte_count = 0

    def __init__(self, owner: DuoInputBuffer, operation_id: str) -> None:
        self.owner = owner
        self.operation_id = operation_id
        self.audio_size = len(owner._audio)
        self.dropped_audio = b""
        self.frames = owner._frames
        self.version = owner._frame_version
        self.had_speech = owner._had_speech
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def commit(self) -> None:
        self._active = False

    def rollback(self) -> None:
        if self._active:
            owner = self.owner
            owner._audio[:0] = self.dropped_audio
            del owner._audio[self.audio_size :]
            owner._frames = self.frames
            owner._frame_version = self.version
            owner._had_speech = self.had_speech
            self.commit()


class _CommitReservation(PcmAppendReservation):
    def __init__(self, owner: DuoInputBuffer, operation_id: str) -> None:
        self.owner = owner
        self.operation_id = operation_id
        self.frames = owner._frames
        self.audio = bytes(owner._audio)
        self.had_speech = owner._had_speech
        self.version = owner._frame_version
        self.payload = {"video_frames": self.frames, "is_speech": False} if self.frames else None
        if self.audio and self.had_speech:
            self.payload = {
                **(self.payload or {}),
                "audio": base64.b64encode(self.audio).decode("ascii"),
                "format": "pcm_f32le",
                "sample_rate_hz": _SAMPLE_RATE_HZ,
                "is_speech": True,
            }
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return len(self.audio) + sum(map(len, self.frames))

    def commit(self) -> None:
        commit_ordered_reservation(self.owner._reservations, self, head_only=False)

    def rollback(self) -> None:
        if self._active:
            owner = self.owner
            owner._audio[:0] = self.audio
            owner._had_speech = owner._had_speech or self.had_speech
            if not owner._frames and owner._frame_version == self.version:
                owner._frames = self.frames
            self.commit()


class DuoInputBuffer(PcmAppendBuffer):
    """Retain the latest video block and normalized PCM until a client commit."""

    def __init__(self, *, max_frames: int) -> None:
        self._max_frames = max_frames
        self._audio = bytearray()
        self._had_speech = False
        self._frames: list[str] = []
        self._frame_version = 0
        self._reservations: list[_CommitReservation] = []

    @property
    def pending_byte_count(self) -> int:
        return len(self._audio) + sum(map(len, self._frames))

    def has_pending(self) -> bool:
        return bool(self._audio or self._frames)

    def has_reserved(self) -> bool:
        return bool(self._reservations)

    def clear_force_listen(self) -> None:
        pass

    def clear(self) -> None:
        self._frames = []
        self._audio.clear()
        self._had_speech = False
        self._frame_version += 1
        for reservation in self._reservations:
            reservation._active = False
        self._reservations.clear()

    def prepare_append(
        self, payload: dict[str, object], *, operation_id: str, chunk_period_ms: int, allow_emit: bool
    ) -> _AppendReservation:
        reservation = _AppendReservation(self, operation_id)
        if payload.get("audio"):
            raw = decode_pcm_f32le_payload(payload, sample_rate_hz=_SAMPLE_RATE_HZ, model="Duo", check_finite=False)
            self._audio.extend(raw)
            self._had_speech = self._had_speech or payload.get("is_speech") is not False
            if not self._had_speech:
                limit = _SAMPLE_RATE_HZ * PCM_F32LE_BYTES_PER_SAMPLE * chunk_period_ms // 1000
                dropped = max(0, len(self._audio) - limit)
                reservation.dropped_audio = bytes(self._audio[:dropped])
                del self._audio[:dropped]
        frames = payload.get("video_frames")
        if isinstance(frames, list) and frames:
            self._frame_version += 1
            self._frames = (self._frames + frames)[-self._max_frames :]
        return reservation

    def prepare_commit(self, *, operation_id: str, chunk_period_ms: int) -> _CommitReservation:
        reservation = _CommitReservation(self, operation_id)
        self._frames = []
        self._audio.clear()
        self._had_speech = False
        self._reservations.append(reservation)
        return reservation

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        reservation = self.prepare_commit(operation_id="flush", chunk_period_ms=chunk_period_ms)
        reservation.commit()
        return reservation.payload
