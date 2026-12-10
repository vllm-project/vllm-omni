# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Render a headless duplex session with an immediate-start FIFO player."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import pybase64 as base64


def _resample_pcm16(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or not len(samples):
        return samples
    from scipy.signal import resample_poly

    divisor = gcd(source_rate, target_rate)
    resampled = resample_poly(samples.astype(np.float32), target_rate // divisor, source_rate // divisor)
    return np.clip(np.rint(resampled), -32768, 32767).astype("<i2")


@dataclass(frozen=True)
class ConversationAudio:
    user_pcm: bytes
    user_sample_rate: int
    output_sample_rate: int
    packets: tuple[tuple[float, dict[str, object]], ...]

    def write(self, output: Path) -> None:
        """Save matched-length mono stems and a stereo WAV on the input clock."""
        target_rate = self.output_sample_rate
        source_user = np.frombuffer(self.user_pcm, dtype="<i2")
        user_frames = round(len(source_user) * target_rate / self.user_sample_rate)
        user = _resample_pcm16(source_user, self.user_sample_rate, target_rate)[:user_frames]
        end_s = 0.0
        placed = []
        for arrival_s, event in self.packets:
            delta = event.get("delta") or event.get("audio")
            if not isinstance(delta, str) or not delta:
                continue
            try:
                pcm = base64.b64decode(delta, validate=True)
            except ValueError:
                continue
            if not pcm or len(pcm) % 2:
                continue
            rate = event.get("sample_rate_hz", self.output_sample_rate)
            if not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0:
                continue
            samples = np.frombuffer(pcm, dtype="<i2")
            start_s = max(end_s, arrival_s)
            end_s = start_s + len(samples) / rate
            start = round(start_s * target_rate)
            end = round(end_s * target_rate)
            if end == start:
                continue
            samples = _resample_pcm16(samples, rate, target_rate)
            placed.append((start, samples[: end - start]))

        frames = max(len(user), round(end_s * target_rate))
        stereo = np.zeros((frames, 2), dtype="<i2")
        stereo[: len(user), 0] = user
        for start, samples in placed:
            stereo[start : start + len(samples), 1] = samples

        for suffix, channels, pcm in (
            ("user", 1, stereo[:, 0]),
            ("assistant", 1, stereo[:, 1]),
            ("conversation", 2, stereo),
        ):
            path = output.with_name(f"{output.stem}.{suffix}.wav")
            temporary = path.with_suffix(".wav.part")
            try:
                with wave.open(str(temporary), "wb") as wav:
                    wav.setnchannels(channels)
                    wav.setsampwidth(2)
                    wav.setframerate(target_rate)
                    wav.writeframes(pcm.tobytes())
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
