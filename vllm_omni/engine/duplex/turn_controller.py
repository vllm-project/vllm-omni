# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Control-plane TurnController interface, Eager Draft Hold Gate, and 2 s Lookback PCM Buffer.

Unifies CPU turn detectors (Silero VAD / SmartTurn) and GPU control-plane sidecar
stages (Fish Audio Realtime1-Mini-ATD) behind one async protocol that survives
across data-plane ``DuplexFence.epoch`` resets and consumes reverse playback state
(``assistant_playing: bool``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class TurnControllerEvent(str, Enum):
    """Canonical control-plane turn events emitted per audio step."""

    SILENT = "silent"
    SPEAK = "speak"
    THIRD_PARTY = "third_party"
    TAKEN = "taken"
    BACKCHANNEL = "backchannel"
    EAGER_END = "eager_end"
    RESUMED = "resumed"
    TURN_END = "turn_end"


@dataclass(frozen=True, slots=True)
class TurnControllerOutput:
    """Single step decision emitted by a control-plane ``TurnController``."""

    event: TurnControllerEvent
    chunk_index: int = 0
    probabilities: dict[str, float] | None = None
    onset_lookback_ms: int = 0
    reset_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_barge_in(self) -> bool:
        return self.event == TurnControllerEvent.TAKEN

    @property
    def is_continue_output(self) -> bool:
        return self.event in (TurnControllerEvent.BACKCHANNEL, TurnControllerEvent.THIRD_PARTY)

    @property
    def is_eager_end(self) -> bool:
        return self.event == TurnControllerEvent.EAGER_END

    @property
    def is_resumed(self) -> bool:
        return self.event == TurnControllerEvent.RESUMED

    @property
    def is_turn_end(self) -> bool:
        return self.event == TurnControllerEvent.TURN_END


class TurnController(ABC):
    """Unified async interface for CPU VAD/SmartTurn and GPU Sidecar ATD stages."""

    @abstractmethod
    async def step(
        self,
        pcm: np.ndarray,
        *,
        assistant_playing: bool,
    ) -> list[TurnControllerOutput]:
        """Advance control-plane state with 16 kHz mono float32 PCM and playback state."""

    @abstractmethod
    async def reset(self) -> None:
        """Reset session-local control state (never invoked automatically on barge-in)."""


class LookbackPcmRingBuffer:
    """Fixed-capacity circular 16 kHz float32 PCM buffer for onset recovery on barge-in.

    Default capacity is 2.0 s (32,000 float32 samples). When a streaming turn
    detector triggers ``user_turn_taken`` 1-2 chunks (320-640 ms) after vocal
    onset, the runner slices the missed leading speech out of this ring buffer
    and prepends it to the Thinker's incremental audio stream so no opening
    syllables are clipped.
    """

    def __init__(self, *, sample_rate: int = 16000, capacity_ms: int = 2000) -> None:
        if sample_rate <= 0 or capacity_ms <= 0:
            raise ValueError(f"sample_rate and capacity_ms must be > 0, got {sample_rate}, {capacity_ms}")
        self.sample_rate = int(sample_rate)
        self.capacity_samples = int(round(self.sample_rate * capacity_ms / 1000.0))
        self._buf = np.zeros(self.capacity_samples, dtype=np.float32)
        self._write_ptr = 0
        self._valid = 0
        self.total_samples = 0

    def clear(self) -> None:
        self._write_ptr = 0
        self._valid = 0
        self.total_samples = 0

    def append(self, pcm: np.ndarray) -> int:
        """Append 1-D float32 PCM samples; return new monotonic ``total_samples``."""
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n = int(arr.size)
        if n == 0:
            return self.total_samples
        if n >= self.capacity_samples:
            self._buf[:] = arr[-self.capacity_samples :]
            self._write_ptr = 0
            self._valid = self.capacity_samples
        else:
            first = min(n, self.capacity_samples - self._write_ptr)
            self._buf[self._write_ptr : self._write_ptr + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = arr[first:]
            self._write_ptr = (self._write_ptr + n) % self.capacity_samples
            self._valid = min(self.capacity_samples, self._valid + n)
        self.total_samples += n
        return self.total_samples

    def _ordered_valid(self) -> np.ndarray:
        if self._valid == 0:
            return np.zeros(0, dtype=np.float32)
        if self._valid < self.capacity_samples:
            return self._buf[: self._valid].copy()
        if self._write_ptr == 0:
            return self._buf.copy()
        return np.concatenate((self._buf[self._write_ptr :], self._buf[: self._write_ptr]))

    def slice_lookback(self, lookback_ms: int) -> np.ndarray:
        """Return up to the most recent ``lookback_ms`` of PCM in chronological order."""
        if lookback_ms <= 0 or self._valid == 0:
            return np.zeros(0, dtype=np.float32)
        want = min(self._valid, int(round(self.sample_rate * lookback_ms / 1000.0)))
        ordered = self._ordered_valid()
        return ordered[-want:]

    def slice_since(self, sample_offset: int) -> np.ndarray:
        """Return buffered PCM from monotonic ``sample_offset`` to ``total_samples``."""
        earliest = self.total_samples - self._valid
        start = max(int(sample_offset), earliest)
        if start >= self.total_samples:
            return np.zeros(0, dtype=np.float32)
        want = self.total_samples - start
        ordered = self._ordered_valid()
        return ordered[-want:]


class EagerDraftState(str, Enum):
    IDLE = "idle"
    HOLDING = "holding"
    PROMOTED = "promoted"


@dataclass(frozen=True, slots=True)
class EagerDraftRelease:
    """Payload released instantaneously when ``turn_end`` promotes an eager draft."""

    draft_id: str
    epoch: int
    text_chunks: tuple[str, ...]
    audio_chunks: tuple[bytes, ...]
    token_ids: tuple[int, ...]
    sample_rate_hz: int = 24000
    is_complete: bool = False


class EagerDraftGate:
    """Output Hold Gate buffering speculative Thinker + TTS outputs behind ``eager_end``.

    While ``state == HOLDING``:
    - Thinker reasoning/text tokens and pre-synthesized TTS audio chunks are
      captured inside the gate (never emitted to the WebSocket client and never
      committed to conversation history).
    - On ``turn_end``: ``promote()`` instantaneously flushes all buffered outputs
      to the client, compressing post-silence TTFA below 50 ms.
    - On ``resumed`` or ``barge_in``: ``discard()`` silently drops the draft
      with zero client-visible glitch while Thinker rolls back to ``C_floor``.
    """

    def __init__(self) -> None:
        self.state: EagerDraftState = EagerDraftState.IDLE
        self.draft_id: str | None = None
        self.epoch: int = -1
        self._text: list[str] = []
        self._audio: list[bytes] = []
        self._tokens: list[int] = []
        self._sample_rate_hz: int = 24000
        self._is_complete: bool = False

    @property
    def is_holding(self) -> bool:
        return self.state == EagerDraftState.HOLDING

    @property
    def is_promoted(self) -> bool:
        return self.state == EagerDraftState.PROMOTED

    def start_draft(self, *, draft_id: str, epoch: int) -> None:
        self.state = EagerDraftState.HOLDING
        self.draft_id = draft_id
        self.epoch = int(epoch)
        self._text.clear()
        self._audio.clear()
        self._tokens.clear()
        self._sample_rate_hz = 24000
        self._is_complete = False

    def push_text(self, text: str) -> bool:
        """Buffer text if holding (returns True); caller emits live if promoted (False)."""
        if self.state == EagerDraftState.HOLDING:
            if text:
                self._text.append(text)
            return True
        return False

    def push_audio(self, audio_bytes: bytes, *, sample_rate_hz: int = 24000) -> bool:
        """Buffer synthesized audio if holding (returns True); emit live if promoted (False)."""
        if self.state == EagerDraftState.HOLDING:
            if audio_bytes:
                self._audio.append(audio_bytes)
                if sample_rate_hz > 0:
                    self._sample_rate_hz = int(sample_rate_hz)
            return True
        return False

    def push_tokens(self, token_ids: list[int] | tuple[int, ...]) -> bool:
        if self.state == EagerDraftState.HOLDING:
            self._tokens.extend(int(t) for t in token_ids)
            return True
        return False

    def mark_complete(self) -> bool:
        """Record that model/TTS generation finished while the gate is still holding."""
        if self.state == EagerDraftState.HOLDING:
            self._is_complete = True
            return True
        return False

    def promote(self) -> EagerDraftRelease:
        """Open the gate on ``turn_end`` and return all held text/audio for immediate flush."""
        if self.state != EagerDraftState.HOLDING or self.draft_id is None:
            raise RuntimeError(f"Cannot promote eager draft from state {self.state}")
        release = EagerDraftRelease(
            draft_id=self.draft_id,
            epoch=self.epoch,
            text_chunks=tuple(self._text),
            audio_chunks=tuple(self._audio),
            token_ids=tuple(self._tokens),
            sample_rate_hz=self._sample_rate_hz,
            is_complete=self._is_complete,
        )
        self._text.clear()
        self._audio.clear()
        self._tokens.clear()
        self._sample_rate_hz = 24000
        self._is_complete = False
        self.state = EagerDraftState.PROMOTED
        return release

    def discard(self) -> int:
        """Silently drop all buffered draft outputs on ``resumed`` or ``barge_in``."""
        dropped = len(self._text) + len(self._audio) + len(self._tokens)
        self._text.clear()
        self._audio.clear()
        self._tokens.clear()
        self._sample_rate_hz = 24000
        self._is_complete = False
        self.draft_id = None
        self.epoch = -1
        self.state = EagerDraftState.IDLE
        return dropped

    def finish(self) -> None:
        """Return the gate to ``IDLE`` once a promoted response completes."""
        self.discard()


__all__ = [
    "EagerDraftGate",
    "EagerDraftRelease",
    "EagerDraftState",
    "LookbackPcmRingBuffer",
    "TurnController",
    "TurnControllerEvent",
    "TurnControllerOutput",
]
