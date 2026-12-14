# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-aligned IC windows for one continuous MP4 and its original soundtrack."""

import io
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import MINIMAX_H3_FPS as FPS

SOURCE_SIZE = (1344, 768)
WINDOW = 124
MAX_FRAMES = 15 * FPS
PIKA_ALIGNED_FRAMES = 362


def source_frame_count(source: Path) -> int:
    """Use the video track, independently of AAC priming and container duration."""
    try:
        with av.open(str(source), format="mov") as container:
            if not container.streams.video:
                raise OmniClientError("IC requires a video track")
            stream = container.streams.video[0]
            count = stream.frames
            if count == WINDOW:
                return count
            if not (FPS <= count <= MAX_FRAMES or count == PIKA_ALIGNED_FRAMES):
                raise OmniClientError("IC requires 1–15 seconds of video or a 362-frame Pika draft")
            if (stream.width, stream.height) != SOURCE_SIZE or stream.average_rate != FPS:
                raise OmniClientError("Windowed IC requires a 1344x768 source at 24 fps")
            if container.streams.audio and container.streams.audio[0].codec_context.name != "aac":
                raise OmniClientError("Windowed IC requires AAC audio or a silent MP4")
            return count
    except av.FFmpegError as exc:
        raise OmniClientError("IC could not read the source MP4") from exc


def output_frames(count: int, requested: int | None, seconds: float | None) -> int:
    """An unset HTTP frame count arrives as 124, the model's internal window size."""
    frames = count if requested in (None, 1, WINDOW) else requested
    if seconds is not None:
        try:
            duration = float(seconds)
        except (TypeError, ValueError, OverflowError) as exc:
            raise OmniClientError("IC duration must be in [1, 15] seconds") from exc
        if isinstance(seconds, bool) or not 1 <= duration <= 15:
            raise OmniClientError("IC duration must be in [1, 15] seconds")
        duration_frames = round(duration * FPS)
        if requested not in (None, 1, WINDOW, duration_frames):
            raise OmniClientError("Conflicting IC duration and frame count")
        frames = duration_frames
    if frames != count and (count, frames) != (PIKA_ALIGNED_FRAMES, MAX_FRAMES):
        raise OmniClientError("Omit num_frames and seconds to match the IC source video")
    return frames


def window_starts(frames: int) -> list[int]:
    """Center excess overlap between full windows, including the 17n+5 Pika grid."""
    if frames <= WINDOW:
        return [0]
    gaps = 1 if frames <= 2 * WINDOW - 6 else 2
    return [round(i * (frames - WINDOW) / gaps) for i in range(gaps + 1)]


def source_windows(source: Path, starts: list[int], frames: int) -> Iterator[np.ndarray]:
    """Decode once, carrying over real overlap frames and padding only short input."""
    with av.open(str(source), format="mov") as container:
        reader = container.decode(video=0)
        width, height = SOURCE_SIZE
        rgb = np.empty((WINDOW, height, width, 3), dtype=np.uint8)
        used = 0
        for start in starts:
            check_request_cancellation()
            retained = used - start
            if retained:
                rgb[:retained] = rgb[WINDOW - retained :]
            for index in range(retained, min(WINDOW, frames - start)):
                try:
                    frame = next(reader, None)
                    if frame is None or frame.pts is None or frame.pts * frame.time_base != Fraction(used, FPS):
                        raise OmniClientError("IC source must have continuous 24 fps timestamps starting at zero")
                    rgb[index] = frame.to_ndarray(format="rgb24")
                except av.FFmpegError as exc:
                    raise OmniClientError("IC could not decode the source video") from exc
                used += 1
            if frames < WINDOW:
                rgb[frames:] = rgb[frames - 1]
            yield rgb


class WindowJoiner:
    """Trim unused context and blend only frames at the same source timestamp."""

    def __init__(self, frames: int, starts: list[int], push: Callable[[torch.Tensor], None]):
        self.push = push
        self.overlap = 5 if frames == PIKA_ALIGNED_FRAMES else 6
        self.seams = [(a + WINDOW + b - self.overlap) // 2 for a, b in zip(starts, starts[1:])]
        self.frames = frames
        self.tail: list[torch.Tensor] = []

    def begin(self, index: int, start: int) -> None:
        self.pos = start
        self.start = self.seams[index - 1] if index else 0
        self.end = self.seams[index] if index < len(self.seams) else self.frames
        self.previous = torch.cat(self.tail, dim=2) if self.tail else None
        self.tail.clear()

    def __call__(self, chunk: torch.Tensor) -> None:
        first = self.pos
        self.pos += chunk.shape[2]
        left = max(first, self.start)
        right = min(self.pos, self.end)
        if left < right:
            part = chunk[:, :, left - first : right - first]
            if self.previous is not None and left < self.start + self.overlap:
                offset = left - self.start
                length = min(right - left, self.overlap - offset)
                alpha = torch.arange(offset + 1, offset + length + 1, device=part.device, dtype=part.dtype)
                alpha = (alpha / (self.overlap + 1)).view(1, 1, -1, 1, 1)
                self.push(torch.lerp(self.previous[:, :, offset : offset + length], part[:, :, :length], alpha))
                part = part[:, :, length:]
                if offset + length == self.overlap:
                    self.previous = None
            if part.shape[2]:
                self.push(part)
        if self.end < self.frames:
            left = max(first, self.end)
            right = min(self.pos, self.end + self.overlap)
            if left < right:
                self.tail.append(chunk[:, :, left - first : right - first].contiguous())


def copy_soundtrack(video: bytes, source: Path, frames: int) -> bytes:
    """Remux the original AAC packets once, including their priming timestamp."""
    with av.open(str(source), format="mov") as draft:
        if not draft.streams.audio:
            return video
        out = io.BytesIO()
        with av.open(io.BytesIO(video)) as refined, av.open(out, mode="w", format="mp4") as mux:
            picture = mux.add_stream_from_template(refined.streams.video[0])
            track = draft.streams.audio[0]
            sound = mux.add_stream_from_template(track)
            for packet in draft.demux(track):
                if packet.dts is None:
                    continue
                remaining = round(Fraction(frames, FPS) / packet.time_base) - packet.dts
                if remaining <= 0:
                    break
                if packet.duration and packet.duration > remaining:
                    packet.duration = remaining
                packet.stream = sound
                mux.mux(packet)
            for packet in refined.demux(video=0):
                if packet.dts is not None:
                    packet.stream = picture
                    mux.mux(packet)
        return out.getvalue()
