# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from vllm_omni.diffusion.interaction.modality_handlers.base import InteractionHandler
from vllm_omni.diffusion.interaction.types import InteractionPayload
from vllm_omni.diffusion.worker.utils import StepRequestState


@dataclass
class AudioStream:
    chunk_samples: int
    sequence: int = 1
    pending: tuple[np.ndarray, bool] | None = None
    waiting: bool = False
    ended: bool = False

    def parse(self, payload: InteractionPayload) -> tuple[np.ndarray, bool]:
        if self.ended or self.pending is not None:
            raise ValueError("FlashHead stream ended or already has a queued packet")
        if not isinstance(payload, Mapping):
            raise ValueError("Expected a FlashHead audio packet")
        seq, pcm, eos = payload.get("seq"), payload.get("pcm"), payload.get("eos")
        if type(seq) is not int or seq != self.sequence or not isinstance(eos, bool):
            raise ValueError("Expected an ordered FlashHead audio packet with an explicit eos flag")
        if not isinstance(pcm, bytes) or not 0 < len(pcm) <= self.chunk_samples * 4 or len(pcm) % 4:
            raise ValueError("Expected mono 16 kHz little-endian float32 PCM")
        wave = np.frombuffer(pcm, dtype="<f4")
        if (not eos and wave.size != self.chunk_samples) or not np.isfinite(wave).all():
            raise ValueError("Only the final packet may be short. All audio samples must be finite")
        return wave, eos


class FlashHeadAudioHandler(InteractionHandler):
    modality = "audio"

    def validate_payload(self, state: StepRequestState, *, payload: InteractionPayload, transition_chunks, **kwargs):
        stream = state.extra.get("audio_stream")
        if stream is None or transition_chunks not in (None, 0):
            raise ValueError("FlashHead audio packets require a live request without interpolation")
        stream.parse(payload)

    def enqueue(self, state: StepRequestState, *, payload: InteractionPayload, **kwargs):
        stream: AudioStream = state.extra["audio_stream"]
        stream.pending = stream.parse(payload)
        stream.sequence += 1

    def apply_at_chunk_boundary(self, state: StepRequestState, **kwargs):
        # prepare_next_chunk consumes at most one packet, after the previous audio is returned.
        return None
