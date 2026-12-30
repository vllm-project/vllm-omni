# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One client clock for duplex playback acknowledgements and WAV export."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.clients.duplex import EventCollector
    from vllm_omni.clients.realtime import RealtimeDuplexClient


class Playout:
    """Queue decoded PCM by arrival, keeping only samples heard before a clear."""

    def __init__(self, start_s: float) -> None:
        self.start_s = start_s
        self.rate = 24_000
        self._segments: list[tuple[int, str, bytes]] = []
        self._cursor = 0
        self._tail = 0
        self._cleared: set[str] = set()
        self._packet_index: dict[str, int] = {}
        self._acked_ms: dict[str, int] = {}

    @staticmethod
    def require_audio(capabilities: dict[str, object]) -> None:
        for key in ("default_output_modalities", "supported_output_modalities"):
            modalities = capabilities.get(key)
            if isinstance(modalities, (list, tuple)) and "audio" not in modalities:
                raise ValueError("Playout capture requires a session with audio output")

    def _clear(self, rid: str | None, at: int) -> None:
        if rid:
            self._cleared.add(rid)
        kept = []
        tail = 0
        for offset, owner, pcm in self._segments:
            if rid is None or owner == rid:
                self._cleared.add(owner)
                pcm = pcm[: 2 * max(0, at - offset)]
            if pcm:
                if offset >= at:
                    offset = max(at, tail)
                kept.append((offset, owner, pcm))
                tail = offset + len(pcm) // 2
        self._segments = kept
        self._tail = tail

    def ingest(self, events: EventCollector) -> None:
        """Retain references to new PCM packets until post-measurement rendering."""
        from vllm_omni.clients.duplex import AUDIO_DELTA_TYPES

        if self._segments and self.rate != events.output_sample_rate_hz:
            raise ValueError("Duplex playout requires a fixed output sample rate")
        self.rate = events.output_sample_rate_hz
        for index in range(self._cursor, len(events.events)):
            raw = events.events[index]
            kind = raw.get("type")
            rid = events.response_id(raw)
            response = raw.get("response")
            cancelled = kind == "response.done" and isinstance(response, dict) and response.get("status") == "cancelled"
            at = round((events.event_received_at_s[index] - self.start_s) * self.rate)
            if kind == "output_audio_buffer.cleared" or cancelled:
                self._clear(rid, at)
            elif kind in AUDIO_DELTA_TYPES:
                if raw.get("_client_pcm_bytes") == 0 and raw.get("delta", raw.get("audio")) == "":
                    continue
                if not rid or not raw.get("_client_pcm_bytes"):
                    raise ValueError("Cannot align a duplex audio packet without PCM and a response ID")
                packet = self._packet_index.get(rid, 0)
                pcm = events.response_audio[rid][packet]
                self._packet_index[rid] = packet + 1
                if (
                    raw.get("format", "pcm16") != "pcm16"
                    or raw.get("sample_rate_hz", self.rate) != self.rate
                    or len(pcm) % 2
                ):
                    raise ValueError("Duplex playout requires fixed-rate PCM16")
                if rid in self._cleared or at < 0:
                    continue
                offset = max(at, self._tail)
                self._segments.append((offset, rid, pcm))
                self._tail = offset + len(pcm) // 2
        self._cursor = len(events.events)

    def played_ms(self, now_s: float) -> dict[str, int]:
        cursor = int((now_s - self.start_s) * self.rate)
        played: dict[str, int] = {}
        for offset, rid, pcm in self._segments:
            played[rid] = played.get(rid, 0) + min(len(pcm) // 2, max(0, cursor - offset))
        return {rid: frames * 1000 // self.rate for rid, frames in played.items()}

    async def acknowledge(self, client: RealtimeDuplexClient, *, now_s: float | None = None) -> None:
        self.ingest(client.events)
        for rid, ms in self.played_ms(time.monotonic() if now_s is None else now_s).items():
            if rid not in self._cleared and ms > self._acked_ms.get(rid, -1):
                await client.send_playback_ack(rid, ms)
                self._acked_ms[rid] = ms

    def window(self, start_ms: int, end_ms: int) -> bytes:
        """Read elapsed PCM only, padding gaps without rendering the queued tail."""
        start = start_ms * self.rate // 1000
        end = end_ms * self.rate // 1000
        frame = bytearray(2 * (end - start))
        for offset, _, pcm in reversed(self._segments):
            limit = offset + len(pcm) // 2
            if limit <= start:
                break
            left, right = max(start, offset), min(end, limit)
            if right > left:
                frame[2 * (left - start) : 2 * (right - start)] = pcm[2 * (left - offset) : 2 * (right - offset)]
        return bytes(frame)

    def render(self, duration_s: float) -> bytes:
        frames = max(round(duration_s * self.rate), self._tail)
        audio = bytearray(frames * 2)
        for at, _, pcm in self._segments:
            audio[2 * at : 2 * at + len(pcm)] = pcm
        return bytes(audio)
