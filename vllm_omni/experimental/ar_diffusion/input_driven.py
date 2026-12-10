# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unbounded, input-driven AR-Diffusion scheduling and multimodal input clock.

Bridges full-duplex upstream media streams (continuous microphone PCM audio or
live camera video frames) to autoregressive diffusion chunk execution without
requiring a fixed ``total_chunks`` or ``MAX_REALTIME_FRAMES`` upfront.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

TOutput = TypeVar("TOutput")


class InputDrivenState(str, Enum):
    """Lifecycle states of an unbounded input-driven AR-Diffusion session."""

    INIT = "init"
    WAITING_INPUT = "waiting_input"
    READY = "ready"
    RUNNING = "running"
    CLOSING = "closing"
    CLOSED = "closed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class MediaWindowSpec:
    """Chunking and backpressure contract for one streaming input modality.

    Examples:
        * Avatar (48 kHz PCM16 stereo): ``first_audio_samples=24_000``,
          ``steady_audio_samples=24_000``, ``silence_continuation=True``.
        * Editing (24 fps camera): ``first_video_frames=1``,
          ``steady_video_frames=4``, ``max_lag_windows=2``.
    """

    modality: str  # "audio" | "video"
    sample_rate_hz: int = 48_000
    channels: int = 2
    bytes_per_sample: int = 2  # PCM16
    first_audio_samples: int = 24_000
    steady_audio_samples: int = 24_000
    silence_continuation: bool = True
    silence_timeout_s: float = 0.5
    fps: float = 24.0
    first_video_frames: int = 1
    steady_video_frames: int = 4
    max_lag_windows: int = 2

    def __post_init__(self) -> None:
        if self.modality not in ("audio", "video"):
            raise ValueError(f"Unsupported modality: {self.modality!r}")
        if self.modality == "audio":
            if self.first_audio_samples <= 0 or self.steady_audio_samples <= 0:
                raise ValueError("Audio window sample counts must be positive")
            if self.sample_rate_hz <= 0 or self.channels <= 0 or self.bytes_per_sample <= 0:
                raise ValueError("Audio format fields must be positive")
        else:
            if self.first_video_frames <= 0 or self.steady_video_frames <= 0:
                raise ValueError("Video window frame counts must be positive")
            if self.max_lag_windows < 1:
                raise ValueError("max_lag_windows must be >= 1")


@dataclass(frozen=True, slots=True)
class ReadyMediaWindow:
    """One complete input window ready to trigger an AR-Diffusion chunk step."""

    window_index: int
    modality: str
    audio_pcm: bytes | None = None
    video_frames: tuple[Any, ...] = ()
    is_silence: bool = False
    dropped_frames: int = 0
    prompt_update: str | None = None
    reference_update: tuple[Any, ...] | None = None
    applied_event_ids: tuple[str, ...] = ()


class MediaInputClock:
    """Accumulates upstream audio/video chunks and emits window-aligned triggers.

    * **Audio mode (Avatar):** buffers PCM bytes until ``first_audio_samples``
      (window 0) or ``steady_audio_samples`` (window >= 1) are available. Can
      synthesize silent windows via :meth:`make_silence_window` when
      ``silence_continuation`` is enabled.
    * **Video mode (Editing):** buffers incoming camera frames until
      ``first_video_frames`` (window 0) or ``steady_video_frames`` (window >= 1)
      are available. Applies drop-oldest backpressure when queued frames exceed
      ``max_lag_windows * steady_video_frames``.
    """

    def __init__(self, spec: MediaWindowSpec) -> None:
        self.spec = spec
        self._window_index = 0
        self._audio_buf = bytearray()
        self._video_buf: deque[Any] = deque()
        self._dropped_frames = 0
        self._pending_prompt: str | None = None
        self._pending_references: tuple[Any, ...] | None = None
        self._pending_event_ids: list[str] = []

    @property
    def window_index(self) -> int:
        return self._window_index

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def _audio_window_bytes(self) -> int:
        samples = self.spec.first_audio_samples if self._window_index == 0 else self.spec.steady_audio_samples
        return samples * self.spec.channels * self.spec.bytes_per_sample

    def _video_window_frames(self) -> int:
        return self.spec.first_video_frames if self._window_index == 0 else self.spec.steady_video_frames

    def push_audio(self, pcm_bytes: bytes | bytearray | memoryview) -> None:
        if self.spec.modality != "audio":
            raise ValueError("push_audio requires an audio MediaInputClock")
        self._audio_buf.extend(pcm_bytes)

    def push_video_frame(self, frame: Any) -> int:
        """Append one camera frame; returns number of stale frames dropped by backpressure."""
        if self.spec.modality != "video":
            raise ValueError("push_video_frame requires a video MediaInputClock")
        self._video_buf.append(frame)
        max_frames = max(self._video_window_frames(), self.spec.max_lag_windows * self.spec.steady_video_frames)
        dropped = 0
        while len(self._video_buf) > max_frames:
            self._video_buf.popleft()
            dropped += 1
        self._dropped_frames += dropped
        return dropped

    def queue_prompt_update(self, prompt: str, *, event_id: str | None = None) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt update must be a non-empty string")
        self._pending_prompt = prompt
        if event_id:
            self._pending_event_ids.append(event_id)

    def queue_reference_update(self, images: tuple[Any, ...], *, event_id: str | None = None) -> None:
        if not 1 <= len(images) <= 2:
            raise ValueError("reference update requires 1 or 2 images")
        self._pending_references = tuple(images)
        if event_id:
            self._pending_event_ids.append(event_id)

    def has_ready_window(self) -> bool:
        if self.spec.modality == "audio":
            return len(self._audio_buf) >= self._audio_window_bytes()
        return len(self._video_buf) >= self._video_window_frames()

    def _consume_pending_controls(self) -> tuple[str | None, tuple[Any, ...] | None, tuple[str, ...]]:
        prompt = self._pending_prompt
        refs = self._pending_references
        events = tuple(self._pending_event_ids)
        self._pending_prompt = None
        self._pending_references = None
        self._pending_event_ids.clear()
        return prompt, refs, events

    def pop_ready_window(self) -> ReadyMediaWindow | None:
        if not self.has_ready_window():
            return None
        prompt, refs, events = self._consume_pending_controls()
        idx = self._window_index
        if self.spec.modality == "audio":
            n_bytes = self._audio_window_bytes()
            self._window_index += 1
            chunk = bytes(self._audio_buf[:n_bytes])
            del self._audio_buf[:n_bytes]
            return ReadyMediaWindow(
                window_index=idx,
                modality="audio",
                audio_pcm=chunk,
                prompt_update=prompt,
                reference_update=refs,
                applied_event_ids=events,
            )
        n_frames = self._video_window_frames()
        self._window_index += 1
        frames = tuple(self._video_buf.popleft() for _ in range(n_frames))
        dropped = self._dropped_frames
        self._dropped_frames = 0
        return ReadyMediaWindow(
            window_index=idx,
            modality="video",
            video_frames=frames,
            dropped_frames=dropped,
            prompt_update=prompt,
            reference_update=refs,
            applied_event_ids=events,
        )

    def make_silence_window(self) -> ReadyMediaWindow:
        """Synthesize one silent audio window when ``silence_continuation`` is enabled."""
        if self.spec.modality != "audio" or not self.spec.silence_continuation:
            raise RuntimeError("Silence continuation is only valid for audio clocks with silence_continuation=True")
        prompt, refs, events = self._consume_pending_controls()
        idx = self._window_index
        n_bytes = self._audio_window_bytes()
        self._window_index += 1
        return ReadyMediaWindow(
            window_index=idx,
            modality="audio",
            audio_pcm=bytes(n_bytes),
            is_silence=True,
            prompt_update=prompt,
            reference_update=refs,
            applied_event_ids=events,
        )


@dataclass
class InputDrivenStats:
    windows_executed: int = 0
    silence_windows: int = 0
    dropped_video_frames: int = 0
    applied_control_events: int = 0
    last_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class InputDrivenARDiffusionScheduler(Generic[TOutput]):
    """Drives an unbounded AR-Diffusion session from arriving media windows.

    Transitions cleanly through ``INIT -> WAITING_INPUT -> READY -> RUNNING ->
    WAITING_INPUT`` until :meth:`close` is called, yielding each chunk output
    without imposing a fixed ``total_chunks`` limit.
    """

    def __init__(
        self,
        session_id: str,
        clock: MediaInputClock,
        *,
        execute_window: Callable[[ReadyMediaWindow], Awaitable[TOutput]],
        on_close: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.session_id = session_id
        self.clock = clock
        self._execute_window = execute_window
        self._on_close = on_close
        self.state = InputDrivenState.INIT
        self.stats = InputDrivenStats()
        self._wakeup = asyncio.Event()
        self._stop_event = asyncio.Event()

    def push_audio(self, pcm_bytes: bytes | bytearray | memoryview) -> None:
        self.clock.push_audio(pcm_bytes)
        if self.clock.has_ready_window():
            self._wakeup.set()

    def push_video_frame(self, frame: Any) -> int:
        dropped = self.clock.push_video_frame(frame)
        if self.clock.has_ready_window():
            self._wakeup.set()
        return dropped

    def submit_prompt(self, prompt: str, *, event_id: str | None = None) -> None:
        self.clock.queue_prompt_update(prompt, event_id=event_id)

    def submit_reference_images(self, images: tuple[Any, ...], *, event_id: str | None = None) -> None:
        self.clock.queue_reference_update(images, event_id=event_id)

    def request_stop(self) -> None:
        self._stop_event.set()
        self._wakeup.set()

    async def next_window(self) -> ReadyMediaWindow | None:
        """Wait until one input window is ready (or silence timeout fires), or return None on stop."""
        if self.state in (InputDrivenState.CLOSING, InputDrivenState.CLOSED, InputDrivenState.FAILED):
            return None
        while not self._stop_event.is_set():
            window = self.clock.pop_ready_window()
            if window is not None:
                self.state = InputDrivenState.READY
                return window
            self.state = InputDrivenState.WAITING_INPUT
            self._wakeup.clear()
            timeout = (
                self.clock.spec.silence_timeout_s
                if self.clock.spec.modality == "audio" and self.clock.spec.silence_continuation
                else None
            )
            try:
                await asyncio.wait_for(self._wakeup.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                if self._stop_event.is_set():
                    return None
                window = self.clock.pop_ready_window() or self.clock.make_silence_window()
                self.state = InputDrivenState.READY
                return window
        return None

    async def step_once(self) -> TOutput | None:
        """Wait for the next ready window and execute one AR-Diffusion chunk."""
        window = await self.next_window()
        if window is None:
            return None
        self.state = InputDrivenState.RUNNING
        try:
            output = await self._execute_window(window)
        except Exception as exc:
            self.state = InputDrivenState.FAILED
            self.stats.last_error = str(exc)
            raise
        self.stats.windows_executed += 1
        if window.is_silence:
            self.stats.silence_windows += 1
        self.stats.dropped_video_frames += window.dropped_frames
        self.stats.applied_control_events += len(window.applied_event_ids)
        self.state = InputDrivenState.WAITING_INPUT
        return output

    async def close(self) -> None:
        if self.state == InputDrivenState.CLOSED:
            return
        self.state = InputDrivenState.CLOSING
        self.request_stop()
        if self._on_close is not None:
            await self._on_close(self.session_id)
        self.state = InputDrivenState.CLOSED

    def snapshot_stats(self) -> Mapping[str, Any]:
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "windows_executed": self.stats.windows_executed,
            "silence_windows": self.stats.silence_windows,
            "dropped_video_frames": self.stats.dropped_video_frames,
            "applied_control_events": self.stats.applied_control_events,
            "last_error": self.stats.last_error,
        }


__all__ = [
    "InputDrivenARDiffusionScheduler",
    "InputDrivenState",
    "InputDrivenStats",
    "MediaInputClock",
    "MediaWindowSpec",
    "ReadyMediaWindow",
]
