# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse only a contiguous prefix of identical, silent streaming encoder inputs."""

from dataclasses import dataclass, replace

import torch

from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import StreamingAudioKVCache


@dataclass
class _Unit:
    signature: tuple
    template: StreamingAudioKVCache
    kv: torch.Tensor
    embedding: torch.Tensor


class SilentPrefix:
    """Cache one silent path, with a private KV buffer per session.

    Called on the worker's owner stream. A miss can use the audio side
    stream: the normal encoder waits for it before returning. Never reuse
    a live cache or use a match after speech or a cache reset.
    """

    def __init__(self):
        self.units: list[_Unit] = []

    @staticmethod
    def take_cursor(state):
        cursor = getattr(state, "_silent_prefix_cursor", None)
        if cursor is not None:
            state._silent_prefix_cursor = None
        return cursor

    def encode(self, request, chunk, encode):
        state = request.state
        index = state.audio_encoder_chunk_idx
        kv = chunk.cache
        cursor = self.take_cursor(state)
        if index == 0:
            if kv is not None:
                return encode()
            start = 0
        else:
            if kv is None or not cursor or cursor != (kv, index, kv.length):
                return encode()
            start = kv.length
        x = chunk.features
        if (
            index >= 29
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.shape not in ((1, 80, 102), (1, 80, 104))
            or not (x == -1.5).all().item()
        ):
            return encode()
        signature = (start, x.shape, chunk.feature_length, chunk.prefix_extra_frames, chunk.suffix_extra_frames)
        if index < len(self.units):
            unit = self.units[index]
            if unit.signature != signature:
                return encode()
            if kv is None:
                kv = replace(unit.template)
            end = start + unit.kv.shape[2]
            kv.reserve(end, device=unit.kv.device, dtype=unit.kv.dtype)
            kv.commit(start, unit.kv)
            kv.length = end
            state.audio_past_key_values = kv
            outputs = [unit.embedding.clone()]
        else:
            outputs = encode()
            kv = state.audio_past_key_values
            if (
                index != len(self.units)
                or outputs[0] is None
                or not isinstance(kv, StreamingAudioKVCache)
                or kv.length != start + 50
            ):
                return outputs
            rows = kv.history(kv.length)[:, :, start:].clone(memory_format=torch.contiguous_format)
            self.units.append(_Unit(signature, replace(kv), rows, outputs[0].clone()))
        state._silent_prefix_cursor = (kv, index + 1, kv.length)
        return outputs
