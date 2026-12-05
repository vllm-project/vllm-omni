# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Experimental paged Whisper history for Ascend native duplex."""

from dataclasses import replace
from itertools import accumulate
from math import ceil
from weakref import WeakValueDictionary

import torch
import torch_npu

from .streaming_audio_encoder import StreamingAudioKVCache

BLOCK_SIZE = 128


class PagedWhisperPoolFullError(Exception):
    """No safe pages are available for a new history."""


class PagedWhisperSession(StreamingAudioKVCache):
    __slots__ = ("pool", "block_ids", "__weakref__")

    def __init__(self, pool, block_ids):
        super().__init__(pool.num_layers, pool.embed_dim, pool.num_heads, pool.max_positions, BLOCK_SIZE)
        self.pool = pool
        self.block_ids = block_ids

    def to_dense_cache(self):
        pool = self.pool
        pool.bind_stream()
        dense = StreamingAudioKVCache(self.num_layers, self.embed_dim, self.num_heads, self.max_positions)
        if self.length:
            dense.reserve(self.length, dtype=pool.storage.dtype, device=pool.storage.device)
            for block, start in enumerate(range(0, self.length, BLOCK_SIZE)):
                count = min(self.length - start, BLOCK_SIZE)
                data = pool.storage[:, :, self.block_ids[block], :count].flatten(-2)
                dense.commit(start, data)
            dense.length = self.length
        return dense

    def to_legacy_cache(self):
        return self.to_dense_cache().to_legacy_cache()


class PagedWhisperHistory:
    def __init__(self, encoder, slots: int):
        self.num_heads = int(encoder.config.encoder_attention_heads)
        self.embed_dim = int(encoder.config.d_model)
        self.num_layers = len(encoder.layers)
        self.max_positions = int(encoder.embed_positions.weight.shape[0])
        self.head_dim = self.embed_dim // self.num_heads
        self.blocks_per_slot = ceil(self.max_positions / BLOCK_SIZE)
        self.slots = slots
        weight = encoder.conv1.weight
        self.storage = torch.empty(
            (self.num_layers, 2, slots * self.blocks_per_slot, BLOCK_SIZE, self.num_heads, self.head_dim),
            dtype=weight.dtype,
            device=weight.device,
        )
        self._layers = [row.unbind(0) for row in self.storage.unbind(0)]
        self._live: WeakValueDictionary = WeakValueDictionary()
        self._stream = torch.npu.current_stream(weight.device)

    def bind_stream(self):
        stream = torch.npu.current_stream(self.storage.device)
        if stream != self._stream:
            stream.wait_stream(self._stream)
            self._stream = stream

    def accepts(self, chunks):
        return all(
            chunk.cache is None or isinstance(chunk.cache, PagedWhisperSession) and chunk.cache.pool is self
            for chunk in chunks
        )

    def new_session(self):
        for slot in range(self.slots):
            if slot not in self._live:
                first = slot * self.blocks_per_slot
                session = PagedWhisperSession(self, tuple(range(first, first + self.blocks_per_slot)))
                self._live[slot] = session
                return session
        raise PagedWhisperPoolFullError

    def prepare(self, rows):
        self.bind_stream()
        blocks = [block for row in rows for block in row.cache.block_ids]
        positions = []
        for row in rows:
            start = row.cache.block_ids[0] * BLOCK_SIZE + row.past
            positions.extend(range(start, start + row.length))
        parameter = torch.tensor(blocks + positions, dtype=torch.int32).to(self.storage.device)
        table = parameter[: len(blocks)].view(len(rows), self.blocks_per_slot)
        slots = parameter[len(blocks) :]
        query_ends = list(accumulate(row.length for row in rows))
        kv_lengths = [row.total for row in rows]
        return table, slots, query_ends, kv_lengths

    def attend(self, layer, query, key, value, batch):
        table, slots, query_ends, kv_lengths = batch
        keys, values = self._layers[layer]
        heads, dim = self.num_heads, self.head_dim
        torch_npu.npu_scatter_pa_kv_cache(
            key.view(-1, heads, dim), value.view(-1, heads, dim), keys, values, slots, cache_mode="Norm"
        )
        return torch_npu.npu_fused_infer_attention_score(
            query.view(-1, heads, dim),
            keys.view(-1, BLOCK_SIZE, self.embed_dim),
            values.view(-1, BLOCK_SIZE, self.embed_dim),
            block_table=table,
            input_layout="TND",
            block_size=BLOCK_SIZE,
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=kv_lengths,
            num_heads=heads,
            num_key_value_heads=heads,
            scale=1.0,
            sparse_mode=0,
            pre_tokens=65535,
            next_tokens=65535,
            inner_precise=0,
        )[0]


def to_dense_chunks(chunks):
    return [
        replace(chunk, cache=chunk.cache.to_dense_cache()) if isinstance(chunk.cache, PagedWhisperSession) else chunk
        for chunk in chunks
    ]
