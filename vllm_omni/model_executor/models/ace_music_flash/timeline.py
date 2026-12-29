# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming window schedule and overlap-add timeline for ACE-Music-V1-Flash.

All overlap blending and latent history stay on-device (or CPU fallback) with
zero disk I/O. Matches upstream ``acemusic/timeline.py`` arithmetic exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

FRAME_RATE = 25
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE  # 1920
CODEC_TAIL = 480
CONTEXT = 256
HOP = 512
WINDOW_FRAMES = CONTEXT + HOP  # 768
LATENT_CHANNELS = 128


@dataclass(frozen=True)
class Window:
    """One DiT/decoder rendering window in absolute 25 Hz frame coordinates."""

    start: int
    end: int
    overlap: int
    redo: int
    final: bool

    @property
    def locked(self) -> int:
        return self.overlap - self.redo

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def stable_pcm_end(self) -> int:
        """Absolute sample boundary safe to publish before the next window arrives."""
        stable_frames = self.end if self.final else max(0, self.end - CONTEXT)
        return stable_frames * SAMPLES_PER_FRAME


class Timeline:
    """Track rendered latents and blend editable PCM seams into delta emissions."""

    def __init__(self, redo: int = 16, *, fixed_window: bool = False, device: torch.device | str = "cpu") -> None:
        if redo not in (12, 16, 32):
            raise ValueError("redo must be 12, 16 or 32 frames")
        self.redo = redo
        self.fixed_window = fixed_window
        self.device = torch.device(device)
        self.latent: Tensor = torch.empty((0, LATENT_CHANNELS), dtype=torch.float32, device=self.device)
        self.committed: int = 0
        self.pending: Tensor = torch.empty((0, 2), dtype=torch.float32, device=self.device)

    def next_window(self, available: int, closed: bool) -> Window | None:
        """Return the next ready window, or ``None`` until enough tokens exist."""
        previous = int(self.latent.shape[0])
        if available <= previous:
            return None
        overlap = min(previous, CONTEXT)
        if self.fixed_window:
            target = previous - overlap + WINDOW_FRAMES
        else:
            target = previous + HOP if previous else CONTEXT
        if not closed and available < target:
            return None
        end = min(available, target)
        redo = min(overlap, self.redo)
        return Window(previous - overlap, end, overlap, redo, closed and end == available)

    def reference(self, window: Window) -> Tensor:
        """Return the overlap latent prefix for ``window``."""
        return self.latent[window.start : window.start + window.overlap].clone()

    def pcm_start_for(self, window: Window) -> int:
        """Window-local sample offset from which decoding must begin."""
        return max(0, self.committed - window.start * SAMPLES_PER_FRAME)

    def accept(
        self,
        window: Window,
        latent: Tensor,
        pcm: Tensor,
        *,
        pcm_start: int = 0,
        codec_tail: int = CODEC_TAIL,
    ) -> tuple[int, Tensor]:
        """Blend editable PCM at absolute positions and return ``(begin, delta_pcm[N, 2])``."""
        if int(self.latent.shape[0]) != window.start + window.overlap:
            raise ValueError(
                f"stale DiT window: timeline has {self.latent.shape[0]} frames, "
                f"expected {window.start + window.overlap}"
            )
        length = window.end - window.start
        expected = length * SAMPLES_PER_FRAME - codec_tail
        if (
            codec_tail not in (0, CODEC_TAIL)
            or not 0 <= pcm_start <= expected
            or tuple(latent.shape) != (length, LATENT_CHANNELS)
            or tuple(pcm.shape) != (expected - pcm_start, 2)
        ):
            raise ValueError(
                f"invalid latent {tuple(latent.shape)} or decoded PCM {tuple(pcm.shape)} "
                f"(expected latent=({length}, {LATENT_CHANNELS}), pcm=({expected - pcm_start}, 2))"
            )

        latent = latent.to(device=self.device, dtype=torch.float32)
        pcm = pcm.to(device=self.device, dtype=torch.float32)
        offset = self.committed - window.start * SAMPLES_PER_FRAME - pcm_start
        if not 0 <= offset <= int(pcm.shape[0]):
            raise ValueError(f"decoded window offset {offset} outside [0, {pcm.shape[0]}]")
        continuation = pcm[offset:].clone()

        fade = min(int(self.pending.shape[0]), int(continuation.shape[0]))
        if fade > 0:
            weight = torch.linspace(0.0, 1.0, fade, dtype=torch.float32, device=self.device).unsqueeze(1)
            continuation[:fade] = (1.0 - weight) * self.pending[:fade] + weight * continuation[:fade]

        count = min(int(continuation.shape[0]), max(0, window.stable_pcm_end - self.committed))
        begin = self.committed
        self.committed += count
        self.pending = continuation[count:]
        self.latent = torch.cat((self.latent[: window.start], latent), dim=0)
        return begin, continuation[:count]

    def finish(self) -> tuple[int, Tensor]:
        """Release any held-back editable tail when EOS lands on a rendered boundary."""
        begin = self.committed
        pcm = self.pending
        self.committed += int(pcm.shape[0])
        self.pending = torch.empty((0, 2), dtype=torch.float32, device=self.device)
        return begin, pcm

    def release(self) -> None:
        """Free retained latent and pending audio buffers."""
        self.latent = torch.empty((0, LATENT_CHANNELS), dtype=torch.float32, device=self.device)
        self.pending = torch.empty((0, 2), dtype=torch.float32, device=self.device)


__all__ = [
    "CODEC_TAIL",
    "CONTEXT",
    "FRAME_RATE",
    "HOP",
    "LATENT_CHANNELS",
    "SAMPLE_RATE",
    "SAMPLES_PER_FRAME",
    "WINDOW_FRAMES",
    "Timeline",
    "Window",
]
