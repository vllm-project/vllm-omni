# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Integer media clocks for the optional synchronized AV audio-event extension."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AVChunkClock:
    chunk_index: int
    frame_start: int
    frame_stop: int
    audio_start_sample: int
    audio_stop_sample: int
    fps: int
    sample_rate_hz: int

    def __post_init__(self):
        values = (
            self.chunk_index,
            self.frame_start,
            self.frame_stop,
            self.audio_start_sample,
            self.audio_stop_sample,
            self.fps,
            self.sample_rate_hz,
        )
        if any(type(x) is not int for x in values) or min(values) < 0 or min(self.fps, self.sample_rate_hz) == 0:
            raise ValueError("Invalid integer AV clock")
        if self.frame_stop <= self.frame_start:
            raise ValueError("AV chunk has no video frames")

        def samples(frame):
            return (frame * self.sample_rate_hz + self.fps - 1) // self.fps

        if (self.audio_start_sample, self.audio_stop_sample) != (samples(self.frame_start), samples(self.frame_stop)):
            raise ValueError("Audio bounds do not match the video clock")

    def to_wire(self):
        return dict(
            chunk_index=self.chunk_index,
            frame_start=self.frame_start,
            frame_stop=self.frame_stop,
            audio_start_sample=self.audio_start_sample,
            audio_stop_sample=self.audio_stop_sample,
            video_time_base=[1, self.fps],
            audio_time_base=[1, self.sample_rate_hz],
        )


def validate_av_extension(video: object, channels: object, sample_rate_hz: object) -> None:
    """Check the synchronized frame sequence against the outgoing audio clock."""
    if channels is not None and (type(channels) is not int or channels <= 0):
        raise ValueError("Invalid audio channel count")
    if video is None:
        return
    if not isinstance(video, dict) or channels is None:
        raise ValueError("Video requires a channel count and a frame clock")
    base = video.get("video_time_base")
    if not isinstance(base, list) or len(base) != 2 or base[0] != 1 or type(sample_rate_hz) is not int:
        raise ValueError("Invalid AV time base")
    clock = AVChunkClock(
        video.get("chunk_index", -1),
        video.get("frame_start", -1),
        video.get("frame_stop", -1),
        video.get("audio_start_sample", -1),
        video.get("audio_stop_sample", -1),
        base[1],
        sample_rate_hz,
    )
    frames = video.get("frames")
    if (
        video.get("audio_time_base") != [1, sample_rate_hz]
        or not isinstance(frames, list)
        or len(frames) != clock.frame_stop - clock.frame_start
    ):
        raise ValueError("Mismatched AV clock")
    for pts, frame in enumerate(frames, clock.frame_start):
        if (
            not isinstance(frame, dict)
            or type(frame.get("pts")) is not int
            or frame.get("pts") != pts
            or not isinstance(frame.get("data"), str)
            or not frame["data"]
        ):
            raise ValueError("Invalid video frame")
