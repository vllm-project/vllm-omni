# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decode gateway input and schedule utterance prefixes."""

import asyncio
import base64
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from apps.vlive.core.audio.pcm import BYTES_PER_SECOND, END_QUIET, MIN_VOICE, PACKET_BYTES, PACKET_MS, signal
from apps.vlive.core.audio.speech import LOOKBACK, Activity, Detector

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.vad import SileroStreamingVAD

PREFIX_QUIET = 5


def silero_factory(model_path: str | None = None):
    """Resolve the pinned upstream artifact at startup. Share weights, never recurrent state."""
    from vllm_omni.engine.duplex.vad import SileroStreamingVAD, SileroVADBackendProvider, SileroVADConfig

    provider = SileroVADBackendProvider(model_path=model_path)
    provider.get()  # Fail before accepting sockets if the requested backend is unavailable.
    config = SileroVADConfig(prefix_padding_ms=LOOKBACK * PACKET_MS, silence_duration_ms=END_QUIET * PACKET_MS)

    def create():
        return SileroInput(SileroStreamingVAD(config, backend_provider=provider))

    return create


class SileroInput(Detector):
    """Legacy gateway detector for clients that still authorize on local energy."""

    def __init__(self, detector: "SileroStreamingVAD"):
        super().__init__(detector)
        self.energy_packet = 0

    def reset(self):
        super().reset()
        self.energy_packet = 0

    def score(self, pcm: bytes, first: int) -> list[Activity]:
        scores = []
        for offset in range(0, len(pcm), PACKET_BYTES):
            packet = first + offset // PACKET_BYTES + 1
            chunk = pcm[offset : offset + PACKET_BYTES]
            if signal(chunk)[1]:
                self.energy_packet = packet
            mark = self.mark(chunk)
            if mark == "s" and packet - self.energy_packet > LOOKBACK:
                self.energy_packet = 0
            scores.append(Activity(mark in "sv", mark == "s", mark == "e", self.energy_packet))
            if mark == "e":
                self.energy_packet = 0
        return scores


def decode_append(event: dict, previous: int) -> tuple[int, bytes]:
    pcm = base64.b64decode(event.get("audio", ""), validate=True)
    event_id = event["event_id"]
    if not isinstance(event_id, str) or not event_id.startswith("a") or not event_id[1:].isdecimal():
        raise ValueError("bad audio id")
    count, remainder = divmod(len(pcm), PACKET_BYTES)
    if remainder or event.get("duration_ms", count * PACKET_MS) != count * PACKET_MS:
        raise ValueError("invalid PCM packet boundary")
    first = int(event_id[1:]) - count
    if pcm and first < previous:
        raise ValueError("overlapping audio packets")
    return first, pcm


@dataclass(frozen=True)
class AdjacentSpeech:
    """An inert, single-turn ASR reference. Never wait on it to hear new speech."""

    packet: int
    transcription: asyncio.Task

    def accepts_start(self, start: int) -> bool:
        return 0 < (start - self.packet) * PACKET_MS <= 1500

    def words(self, end: int) -> str:
        if not 0 < (end - self.packet) * PACKET_MS <= 5000:
            return ""
        job = self.transcription
        if not job.done() or job.cancelled() or job.exception() is not None:
            return ""
        prior = job.result()
        words = prior.get("transcript", "")
        if len(words) <= 160 and (prior.get("input_kind") == "fragment" or prior.get("intent") == "action"):
            return words
        return ""


@dataclass
class Utterance:
    audio: bytearray = field(default_factory=bytearray)
    pre: deque = field(default_factory=lambda: deque(maxlen=LOOKBACK))
    voice: int = 0
    quiet: int = 0
    prefix: int = 0
    prefix_voice: int = 0
    transcript_offset: int = 0
    asr_prefix: asyncio.Task | None = None

    # A rolling model window must never silently replace the beginning of a command.
    segments: list[bytes] = field(default_factory=list)
    tail_voice: int = 0
    overflow: bool = False

    def segment(self, active: bool, limit: int) -> None:
        if active:
            self.tail_voice = len(self.audio) - self.transcript_offset
        if len(self.audio) - self.transcript_offset == limit:
            if len(self.segments) >= 4:
                self.overflow = True
            elif self.tail_voice:
                self.segments.append(bytes(self.audio[self.transcript_offset :]))
            self.transcript_offset = len(self.audio)
            self.tail_voice = 0

    def clips(self) -> tuple[bytes, ...]:
        if self.overflow or (len(self.segments) == 4 and self.tail_voice):
            return ()
        tail = (bytes(self.audio[self.transcript_offset :]),) if self.tail_voice else ()
        return (*self.segments, *tail)

    def append(self, chunk: bytes, limit: int) -> None:
        self.audio.extend(chunk)
        overflow = len(self.audio) - limit
        if overflow > 0:
            del self.audio[:overflow]
            self.prefix = max(0, self.prefix - overflow)
            self.transcript_offset = max(0, self.transcript_offset - overflow)

    @property
    def ended(self) -> bool:
        return self.quiet >= END_QUIET

    @property
    def confirmed(self) -> bool:
        return self.voice >= MIN_VOICE

    def consume(self, chunk: bytes, active: bool, limit: int, vad: Activity | None = None) -> bool:
        """Buffer lookback and advance the turn. Ignore silence outside a turn."""
        if active:
            if not self.audio:
                self.audio.extend(b"".join(self.pre))
                self.pre.clear()
            # Silero already confirmed the onset. Do not add a second MIN_VOICE delay.
            self.voice = MIN_VOICE if vad and vad.started else self.voice + 1
            self.quiet = 0
        elif not self.audio:
            self.pre.append(chunk)
            return False
        elif self.ended:
            if vad:
                self.pre.append(chunk)
            return False
        elif vad:
            self.quiet = END_QUIET if vad.stopped else min(END_QUIET - 1, self.quiet + 1)
        else:
            self.quiet += 1
        self.append(chunk, limit)
        return True

    def needs_prefix(self, active: bool, memory: bool, running: bool, last_voice: int) -> bool:
        return (self.quiet == PREFIX_QUIET and (memory or not running or self.prefix_voice != last_voice)) or (
            active and len(self.audio) - self.prefix >= BYTES_PER_SECOND
        )
