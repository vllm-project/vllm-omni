# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Client Silero markers travel with their PCM packets even in a batched append."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .pcm import END_QUIET, PACKET_MS, SAMPLE_RATE

CLIENT_VAD = "client_silero_v1"
LOOKBACK = 12


@dataclass(frozen=True)
class Activity:
    active: bool
    started: bool
    stopped: bool
    grant_packet: int


class ClientTurns:
    """Validate a whole append before exposing any transition to the scheduler."""

    def __init__(self):
        self.speaking = False

    def decode(self, marks: object, first: int, count: int) -> list[Activity]:
        if not isinstance(marks, str) or len(marks) != count or not count:
            raise ValueError("expected one VAD marker per packet")
        speaking = self.speaking
        scores = []
        for packet, mark in enumerate(marks, first + 1):
            if mark not in ("vqe" if speaking else ".s"):
                raise ValueError("invalid VAD transition")
            speaking = mark in "svq"
            active = mark in "sv"
            scores.append(Activity(active, mark == "s", mark == "e", packet if active else 0))
        self.speaking = speaking
        return scores


@lru_cache(maxsize=1)
def _provider():
    from vllm_omni.engine.duplex.vad import SileroVADBackendProvider

    path = Path(__file__).with_name("silero_vad.onnx")
    provider = SileroVADBackendProvider(model_path=str(path))
    provider.get()
    return provider


def new_detector():
    from vllm_omni.engine.duplex.vad import SileroStreamingVAD, SileroVADConfig

    config = SileroVADConfig(prefix_padding_ms=LOOKBACK * PACKET_MS, silence_duration_ms=END_QUIET * PACKET_MS)
    return Detector(SileroStreamingVAD(config, backend_provider=_provider()))


class Detector:
    """One stream per connection. Preserve the last probability on partial 32 ms frames."""

    def __init__(self, detector):
        self.detector = detector
        self.voicing = False

    def reset(self):
        self.detector.reset()
        self.voicing = False

    def mark(self, chunk: bytes) -> str:
        d = self.detector
        before = d.processed_ms
        result = d.process(d.decode_audio(chunk, fmt="pcm16", sample_rate_hz=SAMPLE_RATE))
        if d.processed_ms != before:
            self.voicing = result.speech_probability >= d.config.threshold
        if result.speech_started:
            return "s"
        if result.speech_stopped:
            return "e"
        if not result.speech_active:
            return "."
        return "v" if self.voicing else "q"
