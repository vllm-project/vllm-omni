# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Integer audio/video clock for the ``video`` extension of ``response.output_audio.delta``.

A model that emits synchronized audio and video sends each chunk's frames on
the audio delta that plays under them. The clock states which frames and which
samples that chunk covers on two exact time bases, so a client can schedule
frames against its audio playback without floating-point drift. The audio bounds
are derived from the frame bounds: frame ``f`` starts at sample
``ceil(f * sample_rate_hz / fps)``.
"""

from __future__ import annotations

from dataclasses import dataclass


def _frame_start_sample(frame: int, *, fps: int, sample_rate_hz: int) -> int:
    return (frame * sample_rate_hz + fps - 1) // fps


@dataclass(frozen=True, slots=True)
class AVChunkClock:
    """Frames ``[frame_start, frame_stop)`` and the samples that play under them."""

    chunk_index: int
    frame_start: int
    frame_stop: int
    fps: int
    sample_rate_hz: int

    def __post_init__(self) -> None:
        values = (self.chunk_index, self.frame_start, self.frame_stop, self.fps, self.sample_rate_hz)
        if any(type(value) is not int for value in values):
            raise ValueError("AV clock values must be integers")
        if min(values) < 0 or self.fps == 0 or self.sample_rate_hz == 0:
            raise ValueError("AV clock values must be non-negative and the rates positive")
        if self.frame_stop <= self.frame_start:
            raise ValueError("an AV chunk needs at least one video frame")

    @property
    def audio_start_sample(self) -> int:
        return _frame_start_sample(self.frame_start, fps=self.fps, sample_rate_hz=self.sample_rate_hz)

    @property
    def audio_stop_sample(self) -> int:
        return _frame_start_sample(self.frame_stop, fps=self.fps, sample_rate_hz=self.sample_rate_hz)

    @property
    def num_frames(self) -> int:
        return self.frame_stop - self.frame_start

    @property
    def num_samples(self) -> int:
        return self.audio_stop_sample - self.audio_start_sample

    def to_wire(self) -> dict[str, object]:
        return {
            "chunk_index": self.chunk_index,
            "frame_start": self.frame_start,
            "frame_stop": self.frame_stop,
            "audio_start_sample": self.audio_start_sample,
            "audio_stop_sample": self.audio_stop_sample,
            "video_time_base": [1, self.fps],
            "audio_time_base": [1, self.sample_rate_hz],
        }


__all__ = ["AVChunkClock"]
