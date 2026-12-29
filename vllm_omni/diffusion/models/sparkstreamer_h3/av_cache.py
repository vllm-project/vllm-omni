# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""Chunk-aligned audio and video KV history for SparkStreamer-H3."""

from __future__ import annotations

import torch


class SparkARServingKVCache:
    def __init__(self, num_layers: int, *, history_chunks: int = 5):
        if num_layers <= 0 or history_chunks <= 0:
            raise ValueError("Layer count and history length must be positive")
        self.history_chunks = history_chunks
        self.num_layers = num_layers
        self.layers: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        self.pending: dict[int, tuple[int, torch.Tensor, torch.Tensor]] = {}
        self.audio_layers: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}
        self.audio_pending: dict[int, tuple[int, torch.Tensor, torch.Tensor]] = {}
        self.chunk_index = 0

    def history(self, layer: int, chunk_index: int) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        if chunk_index != self.chunk_index or not 0 <= layer < self.num_layers:
            raise ValueError("SparkStreamer KV layer or chunk index differs from committed history")
        return self.layers.get(layer, [])

    def stage(self, layer: int, chunk_index: int, key: torch.Tensor, value: torch.Tensor) -> None:
        self._stage(self.pending, layer, chunk_index, key, value)

    def audio_history(self, layer: int, chunk_index: int) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        self.history(layer, chunk_index)
        return self.audio_layers.get(layer, [])

    def stage_audio(self, layer: int, chunk_index: int, key: torch.Tensor, value: torch.Tensor) -> None:
        if self.chunk_index and not self.audio_layers:
            raise ValueError("Audio must start with the first video chunk")
        self._stage(self.audio_pending, layer, chunk_index, key, value)

    def _stage(
        self,
        pending: dict[int, tuple[int, torch.Tensor, torch.Tensor]],
        layer: int,
        chunk_index: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.history(layer, chunk_index)
        if (
            layer in pending
            or key.dtype != value.dtype
            or key.device != value.device
            or key.shape != value.shape
            or key.ndim != 4
            or key.shape[0] != 1
        ):
            raise ValueError("Invalid or duplicate SparkStreamer KV stage")
        pending[layer] = (chunk_index, key.detach().clone(), value.detach().clone())

    def _video_history(self) -> dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]]:
        return {
            layer: [*self.layers.get(layer, []), entry][-self.history_chunks :] for layer, entry in self.pending.items()
        }

    def commit_chunk(self, chunk_index: int) -> None:
        layers = set(range(self.num_layers))
        if chunk_index != self.chunk_index or set(self.pending) != layers:
            raise RuntimeError("SparkStreamer KV commit requires every layer of the current chunk")
        if (self.audio_pending or self.audio_layers) and set(self.audio_pending) != layers:
            raise RuntimeError("SparkStreamer audio KV commit requires every layer of the current chunk")
        self.layers.update(self._video_history())
        for layer, entry in self.audio_pending.items():
            self.audio_layers[layer] = [*self.audio_layers.get(layer, []), entry][-self.history_chunks :]
        self.pending.clear()
        self.audio_pending.clear()
        self.chunk_index += 1

    def abort(self) -> None:
        self.pending.clear()
        self.audio_pending.clear()

    def clear(self) -> None:
        self.layers.clear()
        self.pending.clear()
        self.audio_layers.clear()
        self.audio_pending.clear()
        self.chunk_index = 0
