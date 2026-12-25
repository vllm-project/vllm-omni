# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRT3 48 kHz stereo input framing."""

from vllm_omni.model_executor.common.duplex.pcm_buffer import FixedFramePcmAppendBuffer

from ..constants import AUDIO_CHANNELS, FRAME_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME

FRAME_SAMPLES_INTERLEAVED = SAMPLES_PER_FRAME * AUDIO_CHANNELS
CHUNK_PERIOD_MS = 1000 // FRAME_RATE


class MagentaRealtime3PcmAppendBuffer(FixedFramePcmAppendBuffer):
    def __init__(self) -> None:
        super().__init__(
            sample_rate_hz=SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES_INTERLEAVED,
            chunk_period_ms=CHUNK_PERIOD_MS,
            model="Magenta RealTime 3",
            raw_bytes=True,
        )

    def has_ready_unit(self, *, chunk_period_ms: int) -> bool:
        return self.pending_byte_count >= self.frame_bytes

    def _decode_payload(self, payload: dict[str, object]) -> bytes:
        raw = super()._decode_payload(payload)
        if len(raw) % (4 * AUDIO_CHANNELS):
            raise ValueError("MRT3 input must contain whole stereo sample pairs")
        return raw

    def prepare_backlog(self, *, operation_id: str, chunk_period_ms: int):
        self._require_chunk_period(chunk_period_ms)
        if any(reservation.active and reservation.operation_id == operation_id for reservation in self._reservations):
            raise ValueError(f"Magenta RealTime 3 duplicate active operation_id: {operation_id}")
        if self.pending_byte_count < self.frame_bytes:
            return None
        return self._reserve_frame(
            {"duration_ms": CHUNK_PERIOD_MS, "channels": AUDIO_CHANNELS},
            operation_id=operation_id,
            flush=False,
        )


__all__ = ["MagentaRealtime3PcmAppendBuffer", "SAMPLE_RATE", "FRAME_SAMPLES_INTERLEAVED", "CHUNK_PERIOD_MS"]
