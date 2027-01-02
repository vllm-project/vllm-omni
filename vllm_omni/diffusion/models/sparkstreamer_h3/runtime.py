# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Raw KV history handling adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager
from vllm_omni.platforms import current_omni_platform

from .av_cache import SparkARServingKVCache as AVCache

if TYPE_CHECKING:
    from .config import SparkStreamerConfig


class ProfiledStager:
    def __init__(self, module: nn.Module, device: torch.device, *, cache_retention: Any = None) -> None:
        self.inner = PinnedModuleStager(module, device, cache_retention=cache_retention)
        self.stats = {
            "load_s": 0.0,
            "sync_s": 0.0,
            "offload_s": 0.0,
            "loads": 0,
            "gib": 0.0,
        }
        self.stats["gib"] = sum(g.master.numel() * g.master.element_size() for g in self.inner._groups) / 2**30

    def pre_forward(self, module: nn.Module) -> None:
        start = time.perf_counter()
        self.inner.load()
        self.stats["load_s"] += time.perf_counter() - start
        self.stats["loads"] += 1

    def post_forward(self, module: nn.Module) -> None:
        start = time.perf_counter()
        current_omni_platform.synchronize()
        self.stats["sync_s"] += time.perf_counter() - start
        start = time.perf_counter()
        self.inner.offload()
        self.stats["offload_s"] += time.perf_counter() - start


class StreamingBlockStager:
    def __init__(
        self,
        blocks: Iterable[nn.Module],
        device: torch.device,
        *,
        parts: Iterable[Iterable[nn.Module]] | None = None,
        slots: int = 2,
        copy_stream: Any | None = None,
        profile: bool = False,
    ) -> None:
        blocks = tuple(blocks)
        if not blocks:
            raise ValueError("StreamingBlockStager requires at least one block")
        if slots < 2:
            raise ValueError("prefetch requires at least two device slots")
        self.device = device
        self.slots = slots
        self.profile = profile
        groups = [list(part) for part in parts] if parts is not None else [[b] for b in blocks]
        self._stagers = [PinnedModuleStager(group, device) for group in groups]
        self._blocks = blocks
        self._index = {id(block): i for i, block in enumerate(blocks)}

        layout = self._stagers[0]._groups
        for stager in self._stagers[1:]:
            if [g.master.numel() for g in stager._groups] != [g.master.numel() for g in layout]:
                raise ValueError("all staged blocks must share one parameter layout")

        self._slot_storages: list[list[torch.Tensor]] = [
            [torch.empty_like(group.master, device=device) for group in layout] for _ in range(slots)
        ]
        self._slot_ready = [torch.cuda.Event() for _ in range(slots)]
        self._slot_free = [torch.cuda.Event() for _ in range(slots)]
        for event in self._slot_free:
            event.record(torch.cuda.current_stream())
        self._copy_stream = copy_stream if copy_stream is not None else torch.cuda.Stream(device=device)
        self._inflight: dict[int, int] = {}
        self._prefetched: set[int] = set()
        self._stats = {"copy_s": 0.0, "wait_s": 0.0, "bind_s": 0.0, "copies": 0, "gib": 0.0}
        self._copy_spans: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def _prefetch(self, index: int) -> None:
        if index >= len(self._blocks) or index in self._prefetched:
            return
        slot = index % self.slots
        start = time.perf_counter()
        self._copy_stream.wait_event(self._slot_free[slot])
        if self.profile:
            span_start = torch.cuda.Event(enable_timing=True)
            span_end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self._copy_stream):
                span_start.record()
                for dst, group in zip(self._slot_storages[slot], self._stagers[index]._groups):
                    dst.copy_(group.master, non_blocking=group.master.is_pinned())
                span_end.record()
                self._slot_ready[slot].record(self._copy_stream)
            self._copy_spans.append((span_start, span_end))
        else:
            with torch.cuda.stream(self._copy_stream):
                for dst, group in zip(self._slot_storages[slot], self._stagers[index]._groups):
                    dst.copy_(group.master, non_blocking=group.master.is_pinned())
                self._slot_ready[slot].record(self._copy_stream)
        self._stats["copy_s"] += time.perf_counter() - start
        self._stats["copies"] += 1
        self._stats["gib"] += (
            sum(g.master.numel() * g.master.element_size() for g in self._stagers[index]._groups) / 2**30
        )
        self._prefetched.add(index)
        self._inflight[index] = slot

    def _await(self, index: int) -> None:
        start = time.perf_counter()
        slot = index % self.slots
        torch.cuda.current_stream().wait_event(self._slot_ready[slot])
        self._stats["wait_s"] += time.perf_counter() - start

    def _begin_forward(self) -> None:
        self._prefetched.clear()
        self._inflight.clear()
        for index in range(min(self.slots, len(self._blocks))):
            self._prefetch(index)

    def pre_forward(self, module: nn.Module) -> None:
        index = self._index[id(module)]
        if index == 0:
            self._begin_forward()
        self._await(index)
        start = time.perf_counter()
        self._stagers[index]._bind(self._slot_storages[index % self.slots])
        self._stats["bind_s"] += time.perf_counter() - start
        self._prefetch(index + 1)

    def post_forward(self, module: nn.Module) -> None:
        index = self._index[id(module)]
        slot = index % self.slots
        self._slot_free[slot].record(torch.cuda.current_stream())
        self._stagers[index]._restore_masters()
        self._prefetched.discard(index)

    def install(self) -> int:
        for block in self._blocks:
            block.register_forward_pre_hook(lambda m, a, _s=self: _s.pre_forward(m))
            block.register_forward_hook(lambda m, a, o, _s=self: _s.post_forward(m), always_call=True)
        return len(self._blocks)

    def report(self, forwards: int | None = None) -> dict[str, float]:
        stats = dict(self._stats)
        if self._copy_spans:
            current_omni_platform.synchronize()
            stats["copy_gpu_s"] = sum(s.elapsed_time(e) for s, e in self._copy_spans) / 1e3
        if forwards:
            for key in ("copy_s", "wait_s", "bind_s", "copy_gpu_s"):
                if key in stats:
                    stats[f"{key}_per_forward"] = stats[key] / forwards
        return stats


HISTORY_CHUNKS: int = 5

_KV_OFFLOAD_DEFAULT: str = "0"
_KV_PIN: bool = False
_KV_GPU_CHUNKS_DEFAULT: int | None = None


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    global HISTORY_CHUNKS, _KV_OFFLOAD_DEFAULT, _KV_PIN, _KV_GPU_CHUNKS_DEFAULT
    HISTORY_CHUNKS = cfg.history_chunks
    _KV_OFFLOAD_DEFAULT = cfg.kv_offload
    _KV_PIN = cfg.kv_pin
    _KV_GPU_CHUNKS_DEFAULT = cfg.kv_gpu_chunks


def _gpu_chunks_default() -> int:
    return 1 if _KV_GPU_CHUNKS_DEFAULT is None else int(_KV_GPU_CHUNKS_DEFAULT)


def kv_window_bytes(
    num_layers: int,
    rows_per_chunk: int,
    *,
    chunks: int | None = None,
    heads: int = 56,
    head_dim: int = 128,
    itemsize: int = 2,
) -> int:
    window_chunks = HISTORY_CHUNKS if chunks is None else int(chunks)
    return num_layers * window_chunks * rows_per_chunk * 2 * heads * head_dim * itemsize


def _is_host(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "cpu"


def _to_host(tensor: torch.Tensor) -> torch.Tensor:
    moved = tensor.detach().to("cpu")
    return moved.pin_memory() if _KV_PIN else moved


class _HostWindowStager:
    def __init__(self, device: torch.device, *, max_chunks: int, rows: int, heads: int, head_dim: int, dtype):
        self.device = device
        self.rows = rows
        self.width = max_chunks * rows
        shape = (1, self.width, heads, head_dim)
        self.pin = [
            (
                torch.empty(shape, dtype=dtype, pin_memory=True),
                torch.empty(shape, dtype=dtype, pin_memory=True),
            )
            for _ in range(2)
        ]
        self.gpu = [
            (
                torch.empty(shape, dtype=dtype, device=device),
                torch.empty(shape, dtype=dtype, device=device),
            )
            for _ in range(2)
        ]
        self.stream = torch.cuda.Stream(device=device)
        self.ready: list[Any] = [None, None]
        self.layer_of: list[int | None] = [None, None]
        self.length = [0, 0]

    def prefetch(self, layer: int, entries, compute_stream) -> None:
        slot = layer % 2
        previous = self.ready[slot]
        if previous is not None:
            previous.synchronize()
        rows = 0
        for _, key, value in entries:
            width = key.shape[1]
            if rows + width > self.width:
                raise ValueError("SparkStreamer offloaded KV window exceeds its staging buffer")
            self.pin[slot][0][:, rows : rows + width].copy_(key)
            self.pin[slot][1][:, rows : rows + width].copy_(value)
            rows += width
        reusable = torch.cuda.Event()
        reusable.record(compute_stream)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(reusable)
            self.gpu[slot][0][:, :rows].copy_(self.pin[slot][0][:, :rows], non_blocking=True)
            self.gpu[slot][1][:, :rows].copy_(self.pin[slot][1][:, :rows], non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(self.stream)
        self.ready[slot] = ready
        self.layer_of[slot] = layer
        self.length[slot] = rows

    def take(self, layer: int, entries, compute_stream):
        slot = layer % 2
        if self.layer_of[slot] != layer:
            self.prefetch(layer, entries, compute_stream)
        compute_stream.wait_event(self.ready[slot])
        staged, offset = [], 0
        for chunk, key, _ in entries:
            width = key.shape[1]
            staged.append(
                (
                    chunk,
                    self.gpu[slot][0][:, offset : offset + width],
                    self.gpu[slot][1][:, offset : offset + width],
                )
            )
            offset += width
        return staged


class SparkARServingKVCache(AVCache):
    def __init__(self, num_layers: int, *, offload: bool | None = None, gpu_chunks: int | None = None):
        super().__init__(num_layers, history_chunks=HISTORY_CHUNKS)
        self.offload = (_KV_OFFLOAD_DEFAULT == "1") if offload is None else bool(offload)
        self.gpu_chunks = _gpu_chunks_default() if gpu_chunks is None else int(gpu_chunks)
        if self.gpu_chunks < 0:
            raise ValueError("sparkstreamer_kv_gpu_chunks must be >= 0")
        if not self.offload:
            self.gpu_chunks = 0
        self._stager: _HostWindowStager | None = None
        self._stager_chunk = -1

    def _video_history(self):
        committed = super()._video_history()
        if self.offload:
            for layer, entries in committed.items():
                resident = len(entries) - self.gpu_chunks
                committed[layer] = [
                    item if index >= resident or _is_host(item[1]) else (item[0], _to_host(item[1]), _to_host(item[2]))
                    for index, item in enumerate(entries)
                ]
        return committed

    def clear(self) -> None:
        super().clear()
        self._stager = None
        self._stager_chunk = -1

    def history_window(self, layer: int, chunk_index: int, device: torch.device):
        entries = self.history(layer, chunk_index)
        host = [(chunk, key, value) for chunk, key, value in entries if key.device.type == "cpu"]
        if not host:
            return entries
        if device.type != "cuda":
            return [(chunk, key.to(device), value.to(device)) for chunk, key, value in entries]
        if self._stager_chunk != chunk_index:
            self._stager_chunk = chunk_index
            if self._stager is not None:
                self._stager.layer_of = [None] * 2
        if self._stager is None:
            key = host[0][1]
            self._stager = _HostWindowStager(
                device,
                max_chunks=max(1, self.history_chunks - self.gpu_chunks),
                rows=key.shape[1],
                heads=key.shape[2],
                head_dim=key.shape[3],
                dtype=key.dtype,
            )
        compute = torch.cuda.current_stream(device)
        staged = self._stager.take(layer, host, compute)
        for ahead in (layer + 1,):
            if ahead >= self.num_layers:
                break
            slot = ahead % 2
            if self._stager.layer_of[slot] == ahead:
                continue
            entries_ahead = [
                (chunk, key, value)
                for chunk, key, value in self.history(ahead, chunk_index)
                if key.device.type == "cpu"
            ]
            if entries_ahead:
                self._stager.prefetch(ahead, entries_ahead, compute)
        result, staged_iter = [], iter(staged)
        for chunk, key, value in entries:
            result.append(next(staged_iter) if key.device.type == "cpu" else (chunk, key, value))
        return result

    @property
    def host_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for entries in self.layers.values()
            for entry in entries
            for tensor in entry[1:]
            if tensor.device.type == "cpu"
        )
