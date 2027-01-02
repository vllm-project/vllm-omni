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

    def _signature(self, request, chunk):
        state = request.state
        cursor = self.take_cursor(state)
        if chunk is None:
            return None
        index = state.audio_encoder_chunk_idx
        kv = chunk.cache
        if index == 0:
            if kv is not None:
                return None
            start = 0
        else:
            if kv is None or not cursor or cursor != (kv, index, kv.length):
                return None
            start = kv.length
        x = chunk.features
        if (
            index >= 29
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.shape not in ((1, 80, 102), (1, 80, 104))
            or not (x == -1.5).all().item()
        ):
            return None
        return (start, x.shape, chunk.feature_length, chunk.prefix_extra_frames, chunk.suffix_extra_frames)

    def _restore(self, state, chunk, signature):
        index = state.audio_encoder_chunk_idx
        if index >= len(self.units) or self.units[index].signature != signature:
            return None
        unit = self.units[index]
        kv = chunk.cache if chunk.cache is not None else replace(unit.template)
        start = signature[0]
        end = start + unit.kv.shape[2]
        kv.reserve(end, device=unit.kv.device, dtype=unit.kv.dtype)
        kv.commit(start, unit.kv)
        kv.length = end
        state.audio_past_key_values = kv
        state._silent_prefix_cursor = (kv, index + 1, end)
        return unit.embedding.clone()

    def _record(self, state, signature, embedding):
        index = state.audio_encoder_chunk_idx
        kv = state.audio_past_key_values
        start = signature[0]
        if not isinstance(kv, StreamingAudioKVCache) or kv.length != start + 50:
            return
        if index == len(self.units):
            rows = kv.history(kv.length)[:, :, start:].clone(memory_format=torch.contiguous_format)
            self.units.append(_Unit(signature, replace(kv), rows, embedding.clone()))
        if index < len(self.units) and self.units[index].signature == signature:
            state._silent_prefix_cursor = (kv, index + 1, kv.length)

    def encode_batch(self, requests, get_chunk, encode):
        """Encode all misses together and scatter them back into the original row order."""
        if all(
            getattr(req.state, "audio_encoder_chunk_idx", 0)
            and getattr(req.state, "_silent_prefix_cursor", None) is None
            for req in requests
        ):
            return encode(requests, None)
        outputs: list[torch.Tensor | None] = [None] * len(requests)
        misses = []
        chunks = []
        for row, request in enumerate(requests):
            chunk = get_chunk(request)
            signature = self._signature(request, chunk)
            if signature is not None:
                outputs[row] = self._restore(request.state, chunk, signature)
            if outputs[row] is None:
                misses.append((row, request, signature))
                chunks.append(chunk)
        if misses:
            embeddings = encode([request for _, request, _ in misses], chunks)
            for (row, request, signature), embedding in zip(misses, embeddings, strict=True):
                outputs[row] = embedding
                if signature is not None and embedding is not None:
                    self._record(request.state, signature, embedding)
        return outputs
