# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Each duplex session owns a contiguous range of Whisper KV pages."""

from itertools import accumulate
from math import ceil
from weakref import WeakValueDictionary

import torch

from .streaming_audio_encoder import StreamingAudioKVCache

BLOCK_SIZE = 128
PAGED_SESSION_SLOTS = 18


class PagedWhisperPoolFullError(RuntimeError):
    """No free slot is available for a new history."""


class PagedWhisperSession(StreamingAudioKVCache):
    """One session's borrowed slot in a :class:`PagedWhisperHistory`."""

    __slots__ = ("pool", "slot", "block_ids", "__weakref__")

    def __init__(self, pool, slot: int, block_ids: tuple[int, ...]):
        super().__init__(pool.num_layers, pool.embed_dim, pool.num_heads, pool.max_positions, BLOCK_SIZE)
        self.pool = pool
        self.slot = slot
        self.block_ids = block_ids

    def to_legacy_cache(self):
        """Copy only committed positions before the pool can reuse this slot."""
        pool = self.pool
        if pool._live.get(self.slot) is not self:
            raise ValueError("stale paged Whisper slot")
        pool.bind_stream()
        dense = StreamingAudioKVCache(self.num_layers, self.embed_dim, self.num_heads, self.max_positions)
        if self.length:
            pages = pool.storage[:, :, self.block_ids[0] : self.block_ids[-1] + 1]
            dense.reserve(self.length, dtype=pages.dtype, device=pages.device)
            dense.commit(0, pages.flatten(2, 3)[:, :, : self.length].flatten(-2))
            dense.length = self.length
        return dense.to_legacy_cache()


class PagedWhisperHistory:
    """Fixed page storage shared by the sessions of one colocated NPU worker."""

    def __init__(self, encoder, slots: int = PAGED_SESSION_SLOTS):
        self.num_heads = int(encoder.config.encoder_attention_heads)
        self.embed_dim = int(encoder.config.d_model)
        self.num_layers = len(encoder.layers)
        self.max_positions = int(encoder.embed_positions.weight.shape[0])
        self.head_dim = self.embed_dim // self.num_heads
        self.blocks_per_slot = ceil(self.max_positions / BLOCK_SIZE)
        self.slots = int(slots)
        weight = encoder.conv1.weight
        self.device = weight.device
        self.storage = torch.empty(
            (self.num_layers, 2, self.slots * self.blocks_per_slot, BLOCK_SIZE, self.num_heads, self.head_dim),
            dtype=weight.dtype,
            device=self.device,
        )
        self._layers = [row.unbind(0) for row in self.storage.unbind(0)]
        self._live: WeakValueDictionary[int, PagedWhisperSession] = WeakValueDictionary()
        self._stream = torch.npu.current_stream(self.device) if self.device.type == "npu" else None

    def bind_stream(self) -> None:
        """Order the pages behind the stream that last owned the storage."""
        if self._stream is None:
            return
        stream = torch.npu.current_stream(self.storage.device)
        if stream != self._stream:
            stream.wait_stream(self._stream)
            self._stream = stream

    def accepts(self, chunks) -> bool:
        return all(
            chunk.cache is None or isinstance(chunk.cache, PagedWhisperSession) and chunk.cache.pool is self
            for chunk in chunks
        )

    def new_session(self) -> PagedWhisperSession:
        """Borrow the first free slot; raise instead of overwriting a live one."""
        for slot in range(self.slots):
            if slot not in self._live:
                first = slot * self.blocks_per_slot
                session = PagedWhisperSession(self, slot, tuple(range(first, first + self.blocks_per_slot)))
                self._live[slot] = session
                return session
        raise PagedWhisperPoolFullError(f"all {self.slots} paged Whisper slots are in use")

    def release(self, session) -> None:
        if isinstance(session, PagedWhisperSession) and self._live.get(session.slot) is session:
            self._live.pop(session.slot, None)

    def layer_storage(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._layers[layer]

    def prepare(self, rows):
        """Validate slot ownership before building the page table and append positions."""
        seen = set()
        for row in rows:
            cache = row.cache
            if not isinstance(cache, PagedWhisperSession) or cache.pool is not self:
                raise ValueError("paged Whisper history received a foreign cache")
            if self._live.get(cache.slot) is not cache or cache.slot in seen:
                raise ValueError("stale or duplicate paged Whisper slot")
            seen.add(cache.slot)
            capacity = len(cache.block_ids) * BLOCK_SIZE
            if row.past < 0 or row.length <= 0 or row.past + row.length > capacity:
                raise ValueError("paged Whisper row exceeds its slot capacity")
            first = cache.slot * self.blocks_per_slot
            if cache.block_ids != tuple(range(first, first + self.blocks_per_slot)):
                raise ValueError("paged Whisper slot and page table disagree")
        self.bind_stream()
        blocks = [block for row in rows for block in row.cache.block_ids]
        positions = []
        for row in rows:
            start = row.cache.block_ids[0] * BLOCK_SIZE + row.past
            positions.extend(range(start, start + row.length))
        parameter = torch.tensor(blocks + positions, dtype=torch.int32, device=self.storage.device)
        table = parameter[: len(blocks)].view(len(rows), self.blocks_per_slot)
        slots = parameter[len(blocks) :]
        query_ends = list(accumulate(row.length for row in rows))
        kv_lengths = [row.total for row in rows]
        return table, slots, query_ends, kv_lengths

    def attend(self, layer, query, key, value, batch):
        """Scatter one layer's new KV into the pages and attend over the history."""
        if self.device.type != "npu":
            raise RuntimeError("paged Whisper attention requires an Ascend NPU")
        import torch_npu

        table, slots, query_ends, kv_lengths = batch
        keys, values = self.layer_storage(layer)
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
