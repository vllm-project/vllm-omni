# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import binascii
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vllm_omni.engine.duplex.pcm_reservation import (
    commit_ordered_reservation,
    rollback_ordered_reservation,
)
from vllm_omni.engine.duplex.plugin import PcmAppendBuffer, PcmAppendReservation
from vllm_omni.utils import base64_utils as _fast_base64

_BASE64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_ONE_BYTE_TAIL = _BASE64_ALPHABET[::16]
_TWO_BYTE_TAIL = _BASE64_ALPHABET[::4]


def _canonical_base64(audio: str, raw_size: int) -> bool:
    """After strict decoding, check encoded length and the unused bits in the last sextet."""
    if len(audio) != 4 * ((raw_size + 2) // 3):
        return False
    tail = raw_size % 3
    if tail == 1:
        return audio.endswith("==") and audio[-3] in _ONE_BYTE_TAIL
    if tail == 2:
        return audio.endswith("=") and audio[-2] in _TWO_BYTE_TAIL
    return True


@dataclass(frozen=True, slots=True)
class _PcmSpan:
    byte_count: int
    force_listen: bool
    is_speech: bool


def _frame_group_bytes(frames: object) -> int:
    if not isinstance(frames, list):
        return 0
    return sum(len(frame) for frame in frames if isinstance(frame, str))


class _QueuedVisionHold(PcmAppendReservation):
    """Undo one frame-only append that the pending-byte limit rejected.

    The frame stays queued when the hold is committed. It is not an ordered
    PCM reservation: committing it must not block the later unit that emits it.
    """

    payload = None

    def __init__(self, owner: MiniCPMO45PcmAppendBuffer, entry: dict[str, object]) -> None:
        self._owner = owner
        self._entry = entry
        self.operation_id = "vision-hold"
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        return 0

    def commit(self) -> None:
        self._active = False

    def rollback(self) -> None:
        if not self._active:
            return
        self._active = False
        try:
            self._owner._vision_queue.remove(self._entry)
        except ValueError:
            return


class MiniCPMO45PcmAppendReservation(PcmAppendReservation):
    __slots__ = (
        "_account_image_bytes",
        "_active",
        "_owner",
        "_raw",
        "_sample_rate_hz",
        "_spans",
        "_turn_had_speech",
        "_video_frames",
        "operation_id",
        "payload",
    )

    def __init__(
        self,
        *,
        owner: MiniCPMO45PcmAppendBuffer,
        operation_id: str,
        payload: dict[str, object] | None,
        raw: bytes,
        sample_rate_hz: int | None,
        spans: list[_PcmSpan] | None = None,
        turn_had_speech: bool = False,
        video_frames: list[str] | None = None,
        account_image_bytes: bool = False,
    ) -> None:
        self._owner = owner
        self.operation_id = operation_id
        self.payload = payload
        self._raw = raw
        self._sample_rate_hz = sample_rate_hz
        self._spans = list(spans or [])
        self._turn_had_speech = turn_had_speech
        self._video_frames = list(video_frames or [])
        self._account_image_bytes = account_image_bytes
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def byte_count(self) -> int:
        # Release retained frames together with the PCM when submission succeeds.
        images = _frame_group_bytes(self._video_frames) if self._account_image_bytes else 0
        return len(self._raw) + images

    def commit(self) -> None:
        self._owner._commit_reservation(self)

    def rollback(self) -> None:
        self._owner._rollback_reservation(self)


def validate_native_ref_audio_config(session_config: dict[str, object]) -> None:
    extra_body = session_config.get("extra_body")
    if not isinstance(extra_body, dict):
        extra_body = {}
    if any(key in session_config for key in ("ref_audio_path", "tts_ref_audio_path")) or any(
        key in extra_body for key in ("ref_audio_path", "tts_ref_audio_path")
    ):
        raise ValueError("native duplex ref_audio_path is not accepted; resolve ref_audio in serving first")


def decode_native_ref_audio_from_config(session_config: dict[str, object]) -> NDArray[np.float32] | None:
    validate_native_ref_audio_config(session_config)
    extra_body = session_config.get("extra_body")
    if not isinstance(extra_body, dict):
        extra_body = {}
    audio_data = extra_body.get("ref_audio_data")
    if audio_data is None:
        return None
    if not isinstance(audio_data, str):
        raise TypeError("native duplex ref_audio_data must be base64 pcm_f32le")
    fmt = extra_body.get("ref_audio_format") or "pcm_f32le"
    if fmt != "pcm_f32le":
        raise ValueError(f"unsupported native duplex ref_audio_format: {fmt!r}")
    try:
        raw = _fast_base64.b64decode(audio_data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid native duplex ref_audio_data") from exc
    if len(raw) % 4:
        raise ValueError("invalid native duplex ref_audio_data length")
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)


class MiniCPMO45PcmAppendBuffer(PcmAppendBuffer):
    """Accumulates short native-duplex PCM chunks into model-sized appends."""

    _align_buffered_frames = False

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._spans: list[_PcmSpan] = []
        self._sample_rate_hz: int | None = None
        self._turn_had_speech = False
        self._reservation_seq = 0
        self._reservations: list[MiniCPMO45PcmAppendReservation] = []
        # Omni duplex: queued camera frames (base64 JPEG), grouped per client
        # append and consumed FIFO at one group per emitted model unit. A
        # group is the base frame plus its optional stacked composite (the
        # wire contract allows at most 2 images per append); both must ride
        # the same unit, mirroring official ``frame_list``.
        self._frame_queue: list[list[str]] = []
        # Independent VISION units must not wait for a partial microphone chunk.
        self._vision_queue: list[dict[str, object]] = []
        # The mel processor's first window is independent of how many VISION
        # units preceded it. Set once an audio payload is committed, or once a
        # silence continuation is accepted outside this buffer.
        self._audio_window_started = False
        self._audio_window_reserved = False

    def clear(self) -> None:
        for reservation in self._reservations:
            reservation._active = False
        self._reservations.clear()
        self._audio_window_reserved = False
        self._buffer.clear()
        self._spans.clear()
        self._frame_queue.clear()
        self._vision_queue.clear()
        self._sample_rate_hz = None
        self._turn_had_speech = False

    def clear_force_listen(self) -> None:
        self._spans = [_PcmSpan(span.byte_count, False, span.is_speech) for span in self._spans]

    def has_pending(self) -> bool:
        return bool(self._buffer or self._vision_queue)

    def has_ready_unit(self, *, chunk_period_ms: int) -> bool:
        if self._vision_queue:
            return True
        if self._sample_rate_hz is None:
            return False
        min_samples = max(1, int(self._sample_rate_hz * max(1, int(chunk_period_ms)) / 1000))
        return len(self._buffer) >= min_samples * 4

    def has_reserved(self) -> bool:
        return bool(self._reservations)

    def joint_frame_bytes(self, frames: object) -> int:
        return _frame_group_bytes(frames)

    @property
    def pending_byte_count(self) -> int:
        return (
            len(self._buffer)
            + sum(_frame_group_bytes(group) for group in self._frame_queue)
            + sum(_frame_group_bytes(item.get("video_frames")) for item in self._vision_queue)
        )

    def _append_span(self, span: _PcmSpan) -> None:
        if span.byte_count <= 0:
            return
        if (
            self._spans
            and self._spans[-1].force_listen == span.force_listen
            and self._spans[-1].is_speech == span.is_speech
        ):
            previous = self._spans[-1]
            self._spans[-1] = _PcmSpan(
                previous.byte_count + span.byte_count,
                span.force_listen,
                span.is_speech,
            )
            return
        self._spans.append(span)

    def _consume_spans(self, byte_count: int) -> list[_PcmSpan]:
        consumed: list[_PcmSpan] = []
        remaining = byte_count
        while remaining:
            if not self._spans:
                raise RuntimeError("MiniCPM-o PCM metadata is shorter than buffered audio")
            span = self._spans.pop(0)
            take = min(remaining, span.byte_count)
            consumed.append(_PcmSpan(take, span.force_listen, span.is_speech))
            if take < span.byte_count:
                self._spans.insert(
                    0,
                    _PcmSpan(
                        span.byte_count - take,
                        span.force_listen,
                        span.is_speech,
                    ),
                )
            remaining -= take
        return consumed

    def _prepend_spans(self, spans: list[_PcmSpan]) -> None:
        current = self._spans
        self._spans = []
        for span in [*spans, *current]:
            self._append_span(span)

    def _buffer_force_listen(self) -> bool:
        return any(span.force_listen for span in self._spans)

    def _buffer_is_speech(self) -> bool:
        return any(span.is_speech for span in self._spans)

    def _reserve_passthrough(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
    ) -> MiniCPMO45PcmAppendReservation:
        sample_rate_hz = payload.get("sample_rate_hz")
        if isinstance(payload, dict) and "video_frames" in payload:
            # Frames align to whole audio units; a passthrough payload has no
            # unit framing for Stage0 to interleave against.
            payload = {key: value for key, value in payload.items() if key != "video_frames"}
        reservation = MiniCPMO45PcmAppendReservation(
            owner=self,
            operation_id=operation_id,
            payload=payload,
            raw=b"",
            sample_rate_hz=sample_rate_hz if isinstance(sample_rate_hz, int) else None,
            turn_had_speech=bool(payload.get("is_speech", False)),
        )
        self._reservations.append(reservation)
        return reservation

    def prepare_append(
        self,
        payload: dict[str, object],
        *,
        operation_id: str,
        chunk_period_ms: int,
        flush: bool = False,
        allow_emit: bool = True,
    ) -> PcmAppendReservation | None:
        fmt = payload.get("format")
        sample_rate_hz = payload.get("sample_rate_hz")
        audio = payload.get("audio", "")
        if isinstance(audio, (bytearray, memoryview)):
            audio = bytes(audio)
            payload = {**payload, "audio": audio}
        if fmt != "pcm_f32le" or not isinstance(sample_rate_hz, int) or not isinstance(audio, (str, bytes)):
            return self._reserve_passthrough(payload, operation_id=operation_id)
        try:
            raw = audio if isinstance(audio, bytes) else _fast_base64.b64decode(audio, validate=True)
        except (binascii.Error, ValueError):
            return self._reserve_passthrough(payload, operation_id=operation_id)
        if len(raw) % 4 != 0:
            return self._reserve_passthrough(payload, operation_id=operation_id)

        if self._sample_rate_hz is not None and self._sample_rate_hz != sample_rate_hz:
            raise ValueError("MiniCPM-o native duplex audio append sample_rate_hz changed within a session")
        self._sample_rate_hz = sample_rate_hz
        force_listen = bool(payload.get("force_listen", False))
        is_speech = bool(payload.get("is_speech", False))
        span = _PcmSpan(len(raw), force_listen, is_speech)
        frames_in = payload.get("video_frames")
        frame_group = (
            [frame for frame in frames_in if isinstance(frame, str) and frame] if isinstance(frames_in, list) else []
        )
        just_queued: dict[str, object] | None = None
        if frame_group:
            if raw:
                if getattr(self, "_align_buffered_frames", False) and not allow_emit:
                    unit = max(1, sample_rate_hz * chunk_period_ms // 1000) * 4
                    offset = len(self._buffer) // unit
                    self._frame_queue.extend([] for _ in range(offset - len(self._frame_queue)))
                self._frame_queue.append(frame_group)
            else:
                just_queued = dict(payload, audio="", video_frames=frame_group)
                self._vision_queue.append(just_queued)
        self._turn_had_speech = self._turn_had_speech or is_speech
        if not allow_emit or self._vision_queue:
            self._buffer.extend(raw)
            self._append_span(span)
        if not allow_emit:
            # A rejected frame-only append has to be able to leave the queue.
            # Audio-only buffering still has no reservation of its own.
            if just_queued is not None:
                return _QueuedVisionHold(self, just_queued)
            return None

        # A frame group is a complete VISION unit; no synthetic audio is needed.
        if self._vision_queue:
            out = self._vision_queue.pop(0)
            frames = out["video_frames"]
            reservation = MiniCPMO45PcmAppendReservation(
                owner=self,
                operation_id=operation_id,
                payload=out,
                raw=b"",
                sample_rate_hz=sample_rate_hz,
                turn_had_speech=self._turn_had_speech,
                video_frames=frames if isinstance(frames, list) else [],
                # A frame popped in the same call was never charged. One that
                # waited in the queue was, and commit has to release it.
                account_image_bytes=out is not just_queued,
            )
            self._reservations.append(reservation)
            return reservation

        min_samples = max(1, int(sample_rate_hz * max(1, int(chunk_period_ms)) / 1000))
        if (
            not flush
            and not self._buffer
            and not self._spans
            and len(raw) == min_samples * 4
            and (isinstance(audio, bytes) or (type(audio) is str and _canonical_base64(audio, len(raw))))
        ):
            reserved_raw = raw
            reserved_spans = [span]
            encoded_audio: str | bytes = audio
        else:
            self._buffer.extend(raw)
            self._append_span(span)
            buffered_samples = len(self._buffer) // 4
            if not flush and buffered_samples < min_samples:
                return None

            # Only flush pads a partial unit. Rollback restores just the original PCM.
            emit_samples = buffered_samples if flush else min_samples
            pad_samples = -emit_samples % min_samples if flush else 0
            emit_bytes = emit_samples * 4
            reserved_raw = bytes(self._buffer[:emit_bytes])
            reserved_spans = self._consume_spans(emit_bytes)
            del self._buffer[:emit_bytes]
            padded = reserved_raw + b"\x00" * (pad_samples * 4) if pad_samples else reserved_raw
            encoded_audio = padded if isinstance(audio, bytes) else _fast_base64.b64encode(padded).decode("ascii")

        out = dict(payload)
        out.pop("force_speak", None)
        out.pop("video_frames", None)
        out["audio"] = encoded_audio
        out["sample_rate_hz"] = sample_rate_hz
        # Omni duplex: attach at most one queued frame *group* per emitted
        # model unit (official cadence: one ``frame_list`` per 1 s chunk). The
        # engine budgets scheduler slots for every frame in this payload.
        # The first append consumes extra samples (1035 ms first window), so
        # per-unit attachment could outrun the units Stage0 actually builds.
        # Attach ONE group per emitted payload; later groups stay queued. A
        # group is what one client append carried (base frame + optional
        # stacked composite), so the composite never lags its base frame.
        attached_frames: list[str] = []
        if reserved_raw and self._frame_queue:
            attached_frames = list(self._frame_queue.pop(0))
            out["video_frames"] = attached_frames
        out["force_listen"] = any(span.force_listen for span in reserved_spans)
        out["is_speech"] = any(span.is_speech for span in reserved_spans)
        if out.get("audio") and not self._audio_window_started and not self._audio_window_reserved:
            out["first_audio_window"] = True
            self._audio_window_reserved = True
        reservation = MiniCPMO45PcmAppendReservation(
            owner=self,
            operation_id=operation_id,
            payload=out,
            raw=reserved_raw,
            sample_rate_hz=sample_rate_hz,
            spans=reserved_spans,
            turn_had_speech=self._turn_had_speech,
            video_frames=attached_frames,
            account_image_bytes=True,
        )
        self._reservations.append(reservation)
        return reservation

    def note_audio_window_started(self) -> None:
        """The first mel window was encoded outside this buffer.

        A silence continuation is submitted directly to Stage0. Once that
        append is accepted, later speech is a normal chunk, not the 1035 ms
        first window.
        """
        self._audio_window_started = True

    def retains_separate_vision_units(self) -> bool:
        return True

    def prepare_backlog(self, *, operation_id: str, chunk_period_ms: int) -> MiniCPMO45PcmAppendReservation | None:
        """Reserve the next complete audio or vision unit, retaining partial PCM."""
        if not self.has_ready_unit(chunk_period_ms=chunk_period_ms):
            return None
        return self.prepare_append(
            {"type": "audio", "audio": "", "format": "pcm_f32le", "sample_rate_hz": self._sample_rate_hz or 16000},
            operation_id=operation_id,
            chunk_period_ms=chunk_period_ms,
        )

    def prepare_commit_prefix(
        self, *, operation_id: str, chunk_period_ms: int
    ) -> MiniCPMO45PcmAppendReservation | None:
        # Keep the final VISION unit for the terminal reservation, unless a
        # speech tail still needs to follow it. Never merge frame groups.
        if not self._vision_queue or (len(self._vision_queue) == 1 and not (self._turn_had_speech and self._buffer)):
            return None
        return self.prepare_append(
            {"type": "audio", "audio": "", "format": "pcm_f32le", "sample_rate_hz": self._sample_rate_hz or 16000},
            operation_id=operation_id,
            chunk_period_ms=chunk_period_ms,
        )

    def prepare_commit(
        self,
        *,
        operation_id: str,
        chunk_period_ms: int,
    ) -> MiniCPMO45PcmAppendReservation:
        """Reserve the terminal payload without invalidating prior appends."""
        had_speech = self._turn_had_speech
        reservation: MiniCPMO45PcmAppendReservation | None = None
        if (had_speech and self._buffer) or self._vision_queue:
            payload: dict[str, object] = {
                "type": "audio",
                "audio": "",
                "format": "pcm_f32le",
                "sample_rate_hz": self._sample_rate_hz or 16000,
                "force_listen": self._buffer_force_listen(),
                "is_speech": self._buffer_is_speech(),
            }
            reservation = self.prepare_append(
                payload,
                operation_id=operation_id,
                chunk_period_ms=chunk_period_ms,
                flush=True,
            )
            assert reservation is not None
            assert reservation.payload is not None
            reservation.payload["final"] = True
        if reservation is None:
            reservation = MiniCPMO45PcmAppendReservation(
                owner=self,
                operation_id=operation_id,
                payload=None,
                raw=b"",
                sample_rate_hz=self._sample_rate_hz,
                turn_had_speech=had_speech,
            )
            self._reservations.append(reservation)

        # Open the next physical input generation without touching already
        # reserved appends. A rollback restores this generation's metadata.
        self._sample_rate_hz = None
        self._turn_had_speech = False
        return reservation

    def append(
        self,
        payload: dict[str, object],
        *,
        chunk_period_ms: int,
        flush: bool = False,
        allow_emit: bool = True,
    ) -> dict[str, object] | None:
        self._reservation_seq += 1
        reservation = self.prepare_append(
            payload,
            operation_id=f"immediate-{self._reservation_seq}",
            chunk_period_ms=chunk_period_ms,
            flush=flush,
            allow_emit=allow_emit,
        )
        if reservation is None:
            return None
        reservation.commit()
        assert reservation.payload is not None
        return reservation.payload

    def _commit_reservation(self, reservation: MiniCPMO45PcmAppendReservation) -> None:
        if not reservation.active:
            return
        commit_ordered_reservation(self._reservations, reservation, head_only=True)
        payload = reservation.payload
        if isinstance(payload, dict) and payload.get("first_audio_window"):
            self._audio_window_started = True
            self._audio_window_reserved = False

    def _rollback_reservation(self, reservation: MiniCPMO45PcmAppendReservation) -> None:
        rolled_back = rollback_ordered_reservation(
            self._reservations,
            reservation,
            self._buffer,
            active_only=False,
        )
        if not rolled_back:
            return
        self._prepend_spans([span for item in rolled_back for span in item._spans])
        restored_vision = [
            dict(item.payload)
            for item in rolled_back
            if not item._raw and item._video_frames and item.payload is not None
        ]
        self._vision_queue[:0] = restored_vision
        restored_groups = [
            list(item._video_frames)
            for item in rolled_back
            if item._raw and (item._video_frames or (item.payload is not None and "video_frames" in item.payload))
        ]
        if restored_groups:
            self._frame_queue[:0] = restored_groups
        self._sample_rate_hz = self._sample_rate_hz or reservation._sample_rate_hz
        self._turn_had_speech = self._turn_had_speech or any(item._turn_had_speech for item in rolled_back)
        if any(isinstance(item.payload, dict) and item.payload.get("first_audio_window") for item in rolled_back):
            self._audio_window_reserved = False

    def flush(self, *, chunk_period_ms: int) -> dict[str, object] | None:
        if not self.has_pending():
            return None
        payload: dict[str, object] = {
            "type": "audio",
            "audio": "",
            "format": "pcm_f32le",
            "sample_rate_hz": self._sample_rate_hz or 16000,
            "force_listen": self._buffer_force_listen(),
            "is_speech": self._buffer_is_speech(),
        }
        return self.append(payload, chunk_period_ms=chunk_period_ms, flush=True)


__all__ = [
    "MiniCPMO45PcmAppendReservation",
    "MiniCPMO45PcmAppendBuffer",
    "decode_native_ref_audio_from_config",
    "validate_native_ref_audio_config",
]
