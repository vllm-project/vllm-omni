# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Render a headless duplex session with an immediate-start FIFO player."""

from __future__ import annotations

import json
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
    packets: tuple[tuple[float, str | None, dict[str, object]], ...]

    def write(self, output: Path) -> None:
        """Save the WAVs and their packet timeline on the input clock."""
        target_rate = self.output_sample_rate
        source_user = np.frombuffer(self.user_pcm, dtype="<i2")
        user_frames = round(len(source_user) * target_rate / self.user_sample_rate)
        user = _resample_pcm16(source_user, self.user_sample_rate, target_rate)[:user_frames]
        end_s = 0.0
        placed = []
        chunks = []
        response_chunk_counts: dict[str, int] = {}
        for arrival_s, response_id, event in self.packets:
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
            source_frames = len(samples)
            rendered = _resample_pcm16(samples, rate, target_rate)[: end - start]
            placed.append((start, rendered))
            chunk_index = None
            if response_id is not None:
                chunk_index = response_chunk_counts.get(response_id, 0)
                response_chunk_counts[response_id] = chunk_index + 1
            chunks.append(
                {
                    "response_id": response_id,
                    "chunk_index": chunk_index,
                    "arrival_s": arrival_s,
                    "source_sample_rate_hz": rate,
                    "source_frames": source_frames,
                    "playback_start_frame": start,
                    "playback_end_frame": start + len(rendered),
                }
            )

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

        timeline = output.with_name(f"{output.stem}.timeline.json")
        temporary = timeline.with_suffix(".json.part")
        try:
            temporary.write_text(
                json.dumps(
                    {
                        "time_origin": "input_replay_start",
                        "playback_policy": "immediate_start_fifo",
                        "sample_rate_hz": target_rate,
                        "user_wav": f"{output.stem}.user.wav",
                        "user_frames": len(user),
                        "assistant_wav": f"{output.stem}.assistant.wav",
                        "conversation_wav": f"{output.stem}.conversation.wav",
                        "chunks": chunks,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary.replace(timeline)
        finally:
            temporary.unlink(missing_ok=True)
