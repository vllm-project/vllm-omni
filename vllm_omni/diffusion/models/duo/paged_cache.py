# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Realization domain policy over vLLM's native BlockPool with anchored KV retention and budgeting."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

import torch
from vllm.v1.core.block_pool import BlockPool

from .contracts import PERSISTENT, RealizationGroup, validate_groups


def padded_training_rows(shared_rows: int, block_costs: Iterable[int]) -> int:
    return (shared_rows + sum(block_costs) + 127) // 128 * 128


def budget_drop_count(shared_rows: int, retained_costs: list[int], current_cost: int, budget: int) -> int:
    if type(budget) is not int or budget < 128:
        raise ValueError("Realization training token budget must be an integer >=128")
    if padded_training_rows(shared_rows, [current_cost]) > budget:
        raise ValueError("Realization training token budget cannot fit prefix, retained anchors, and current block")
    total, dropped = shared_rows + sum(retained_costs) + current_cost, 0
    for cost in retained_costs:
        if (total + 127) // 128 * 128 <= budget:
            break
        total, dropped = total - cost, dropped + 1
    return dropped


def kv_ordinary_history_blocks(
    prefix_rows: int, media_rows: int, budget: int, *, anchor_blocks: int = 0, text_rows: int = 128
) -> int:
    """Whole ordinary (non-anchor) clean blocks fitting KV context alongside prefix, anchors, and query."""
    if type(budget) is not int or budget < 128 or type(anchor_blocks) is not int or anchor_blocks < 0:
        raise ValueError("Invalid Realization KV token budget or anchor_blocks")
    required = prefix_rows + anchor_blocks * media_rows + (media_rows + text_rows + 127) // 128 * 128
    if required > budget:
        raise ValueError(f"Realization KV token budget ({budget}) cannot fit required rows ({required})")
    return (budget - required) // media_rows


@dataclass(frozen=True)
class RealizationPageSpan:
    group: RealizationGroup
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class RealizationPagedCache:
    owner: object
    epoch: int
    spans: tuple[RealizationPageSpan, ...]
    lease: object = field(default_factory=object)

    @property
    def groups(self) -> tuple[RealizationGroup, ...]:
        return tuple(s.group for s in self.spans)

    @property
    def length(self) -> int:
        return self.groups[-1].end if self.spans else 0


@dataclass
class RealizationPageTransaction:
    prior: RealizationPagedCache
    candidate: RealizationPagedCache
    new_blocks: tuple
    slots: torch.Tensor
    retain: torch.Tensor
    pending: bool = True
    written_layers: set[int] = field(default_factory=set)


def _nonneg(v: object, name: str) -> int:
    if type(v) is not int or v < 0:
        raise ValueError(f"Realization {name} must be a nonnegative integer (not bool), got {v!r}")
    return v


def select_capacity_drops(
    spans: Iterable[RealizationPageSpan],
    anchors: int,
    p_def: int,
    s_def: int,
    *,
    span_pages: Callable[[RealizationPageSpan], int] = lambda s: len(s.block_ids),
) -> set[int]:
    """Select oldest eligible ordinary blocks to satisfy physical-page and KV-slot deficits."""
    if p_def <= 0 and s_def <= 0:
        return set()
    stats: dict[int, tuple[int, int]] = {}
    for s in spans:
        if s.group.kind == "clean" and s.group.block >= anchors:
            p0, sl0 = stats.get(s.group.block, (0, 0))
            stats[s.group.block] = (p0 + span_pages(s), sl0 + s.group.end - s.group.start)
    dropped, fp, fs = set(), 0, 0
    for blk in sorted(stats):
        if fp >= p_def and fs >= s_def:
            break
        dropped.add(blk)
        fp, fs = fp + stats[blk][0], fs + stats[blk][1]
    if fp < p_def or fs < s_def:
        raise MemoryError(f"Realization page pool or kv_capacity exhausted (pages={p_def}, slots={s_def})")
    return dropped


class RealizationPagedCachePool:
    """One serialized worker's native block pool and layer-outermost KV storage."""

    def __init__(self, *, layers, heads, head_dim, num_blocks, page_size=32, dtype=torch.bfloat16, device="cuda"):
        dims = (layers, heads, head_dim, num_blocks, page_size)
        if any(type(v) is not int or v < 1 for v in dims) or num_blocks < 2:
            raise ValueError(f"Invalid Realization page geometry: {dims!r}")
        self.native = BlockPool(num_blocks, enable_caching=False, hash_block_size=page_size)
        self.page_size, self.device = page_size, torch.device(device)
        self.storage = torch.empty((layers, 2, num_blocks, page_size, heads, head_dim), dtype=dtype, device=device)
        self.owner, self.epoch, self._pending, self._closed = object(), 1, None, False
        self._live: dict[object, RealizationPagedCache] = {}

    def empty(self) -> RealizationPagedCache:
        if self._closed:
            raise ValueError("Closed Realization page pool")
        cache = RealizationPagedCache(self.owner, self.epoch, ())
        self._live[cache.lease] = cache
        return cache

    def validate(self, cache: RealizationPagedCache) -> None:
        if (
            self._closed
            or not isinstance(cache, RealizationPagedCache)
            or cache.owner is not self.owner
            or cache.epoch != self.epoch
            or self._live.get(cache.lease) is not cache
        ):
            raise ValueError("Foreign, closed, consumed, or stale Realization paged cache")
        validate_groups(cache.groups, cache.length)
        seen_ids: set[int] = set()
        ps = self.page_size
        for s in cache.spans:
            if s.group.kind not in PERSISTENT or len(s.block_ids) != (s.group.end - s.group.start + ps - 1) // ps:
                raise ValueError("Invalid persistent Realization page span")
            for b in s.block_ids:
                if b <= 0 or b >= self.storage.shape[2] or self.native.blocks[b].ref_cnt < 1 or b in seen_ids:
                    raise ValueError("Released or duplicate Realization page span")
                seen_ids.add(b)

    def release(self, cache: RealizationPagedCache) -> None:
        self.validate(cache)
        if self._pending is not None and self._pending.prior.lease is cache.lease:
            raise RuntimeError("Cannot release a cache with a pending transaction")
        self._live.pop(cache.lease)
        self.native.free_blocks([self.native.blocks[b] for s in cache.spans for b in s.block_ids])

    def pages_required(self, groups: Iterable[RealizationGroup]) -> int:
        ps = self.page_size
        return sum((g.end - g.start + ps - 1) // ps for g in groups if g.kind in PERSISTENT)

    def reserve(self, prior: RealizationPagedCache, groups) -> RealizationPageTransaction:
        self.validate(prior)
        groups = tuple(groups)
        if any(not isinstance(g, RealizationGroup) for g in groups):
            raise ValueError("Realization reservation requires semantic groups")
        validate_groups(groups, groups[-1].end if groups else 0)
        if self._pending is not None:
            raise RuntimeError("Realization worker already has an unacknowledged page transaction")
        new_groups: list[RealizationGroup] = []
        retain: list[int] = []
        cursor = prior.length
        for g in groups:
            if g.kind in PERSISTENT:
                retain.extend(range(g.start, g.end))
                new_groups.append(replace(g, start=cursor, end=cursor + g.end - g.start))
                cursor = new_groups[-1].end
        if (count := self.pages_required(new_groups)) > self.native.get_num_free_blocks():
            raise MemoryError("Realization page pool exhausted; no partial reservation")
        raw_blocks = self.native.get_new_blocks(count)
        try:
            blocks, spans, off, ps = tuple(raw_blocks), [], 0, self.page_size
            slots: list[int] = []
            for g in new_groups:
                n = g.end - g.start
                nb = (n + ps - 1) // ps
                ids = tuple(b.block_id for b in blocks[off : off + nb])
                off += nb
                spans.append(RealizationPageSpan(g, ids))
                slots.extend(ids[i // ps] * ps + i % ps for i in range(n))
            cand = RealizationPagedCache(self.owner, self.epoch, prior.spans + tuple(spans))
            s_t = torch.tensor(slots, device=self.device, dtype=torch.long)
            r_t = torch.tensor(retain, device=self.device, dtype=torch.long)
            tx = RealizationPageTransaction(prior, cand, blocks, s_t, r_t)
        except Exception:
            self.native.free_blocks(raw_blocks)
            raise
        self._pending = tx
        return tx

    def write_layer(self, tx: RealizationPageTransaction, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if tx is not self._pending or not tx.pending:
            raise RuntimeError("Stale Realization page write transaction")
        if k.dtype != self.storage.dtype or v.dtype != self.storage.dtype:
            raise TypeError(f"Realization KV write dtype mismatch: k={k.dtype}, v={v.dtype}, pool={self.storage.dtype}")
        if k.device != self.device or v.device != self.device:
            raise ValueError("Realization KV write tensors must reside on pool device")
        for side, value in enumerate((k, v)):
            self.storage[layer, side].flatten(0, 1).index_copy_(0, tx.slots, value.index_select(0, tx.retain))
        tx.written_layers.add(layer)

    def publish(self, tx: RealizationPageTransaction, *, acknowledged: bool, finite: bool) -> RealizationPagedCache:
        if tx is not self._pending or not tx.pending:
            raise RuntimeError("Stale Realization page publication")
        if not acknowledged or not finite or tx.written_layers != set(range(self.storage.shape[0])):
            self.abort(tx)
            raise RuntimeError("Realization publication requires all-layer finite GPU acknowledgement")
        tx.pending, self._pending = False, None
        self._live.pop(tx.prior.lease)
        self._live[tx.candidate.lease] = tx.candidate
        return tx.candidate

    def abort(self, tx: RealizationPageTransaction) -> None:
        if tx is not self._pending or not tx.pending:
            raise RuntimeError("Stale Realization transaction abort")
        self.native.free_blocks(tx.new_blocks)
        tx.pending, self._pending = False, None

    def retain(
        self,
        cache: RealizationPagedCache,
        *,
        first_gen_ref_chunks: int = 0,
        keep_ordinary: Callable[[int], bool] | None = None,
    ) -> RealizationPagedCache:
        """Central anchored retention predicate: H <- A union filter(H \\ A)."""
        _nonneg(first_gen_ref_chunks, "first_gen_ref_chunks")
        self.validate(cache)
        if self._pending is not None:
            raise RuntimeError("Cannot evict while a Realization page transaction is pending")
        kept: list[RealizationPageSpan] = []
        dropped: list[object] = []
        cursor = 0
        for s in cache.spans:
            if (
                s.group.kind != "clean"
                or s.group.block < first_gen_ref_chunks
                or keep_ordinary is None
                or bool(keep_ordinary(s.group.block))
            ):
                n = s.group.end - s.group.start
                kept.append(replace(s, group=replace(s.group, start=cursor, end=cursor + n)))
                cursor += n
            else:
                dropped.extend(self.native.blocks[b] for b in s.block_ids)
        if not dropped:
            return cache
        self.native.free_blocks(dropped)
        self._live.pop(cache.lease)
        result = RealizationPagedCache(self.owner, self.epoch, tuple(kept))
        self._live[result.lease] = result
        return result

    def evict(self, cache: RealizationPagedCache, first_block: int, *, first_gen_ref_chunks: int = 0):
        if type(first_block) is not int:
            raise ValueError(f"Realization eviction boundary must be int (not bool), got {first_block!r}")
        return self.retain(cache, first_gen_ref_chunks=first_gen_ref_chunks, keep_ordinary=lambda b: b >= first_block)

    def evict_reset(self, cache: RealizationPagedCache, block: int, *, first_gen_ref_chunks: int = 0):
        _nonneg(block, "block")
        return self.retain(cache, first_gen_ref_chunks=first_gen_ref_chunks, keep_ordinary=lambda b: b == block - 1)

    def evict_media_reset(self, cache: RealizationPagedCache, *, first_gen_ref_chunks: int = 0):
        return self.retain(cache, first_gen_ref_chunks=first_gen_ref_chunks, keep_ordinary=lambda _b: False)

    def evict_for_capacity(
        self,
        cache: RealizationPagedCache,
        required_pages: int,
        *,
        first_gen_ref_chunks: int = 0,
        max_past_slots: int | None = None,
    ) -> RealizationPagedCache:
        """Evict oldest eligible ordinary blocks to satisfy physical pages and logical KV slot cap."""
        _nonneg(required_pages, "required_pages")
        _nonneg(first_gen_ref_chunks, "first_gen_ref_chunks")
        self.validate(cache)
        if self._pending is not None:
            raise RuntimeError("Cannot evict while a Realization page transaction is pending")
        p_def = max(0, required_pages - self.native.get_num_free_blocks())
        s_def = max(0, cache.length - max_past_slots) if max_past_slots is not None else 0
        to_drop = select_capacity_drops(
            cache.spans,
            first_gen_ref_chunks,
            p_def,
            s_def,
            span_pages=lambda s: sum(1 for b in s.block_ids if self.native.blocks[b].ref_cnt == 1),
        )
        if not to_drop:
            return cache
        return self.retain(cache, first_gen_ref_chunks=first_gen_ref_chunks, keep_ordinary=lambda b: b not in to_drop)

    def close(self) -> None:
        if self._closed:
            return
        if self._pending is not None:
            self.abort(self._pending)
        for cache in tuple(self._live.values()):
            self.release(cache)
        self._closed, self.epoch = True, self.epoch + 1


def prefix_identity(sequence, *, namespace: str) -> str:
    """Entire domain identity for media-reset prefix verification."""
    if not namespace or any(g.kind not in ("reference", "shared", "padding") for g in sequence.groups):
        raise ValueError("Prefix identity requires namespace and prefix-only sequence")
    digest = hashlib.sha256(namespace.encode())
    for g in (*sequence.groups, *sequence.refiner_groups):
        digest.update(repr(g).encode())
    for name in sequence.__dataclass_fields__:
        if isinstance(v := getattr(sequence, name), torch.Tensor):
            v = v.detach().contiguous().to(device="cpu")
            digest.update(str((name, tuple(v.shape), v.dtype)).encode())
            if v.numel():
                digest.update(memoryview(v.view(torch.uint8).numpy()).cast("B"))
    return digest.hexdigest()
