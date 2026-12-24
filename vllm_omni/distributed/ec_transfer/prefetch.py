# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reusable background CUDA-stream micro-batching and MRv2 multimodal prefetchers."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Generic, TypeVar

import torch
from vllm.logger import init_logger
from vllm.multimodal.utils import group_and_batch_mm_kwargs

from vllm_omni.core.sched.duplex_stage_work import DuplexInputWork

from .errors import EncoderRequestError
from .transport import capture_encoder_work

logger = init_logger(__name__)

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class PendingItem(Generic[T, R]):
    """One item queued on an ``AsyncStreamBatcher`` for background encoding."""

    item: T
    discarded: threading.Event
    ready: torch.Event | None = None
    result: Future[R | None] = field(default_factory=Future)
    work: DuplexInputWork | None = None
    spans: list[tuple[int, int]] | None = None


class AsyncStreamBatcher(Generic[T, R]):
    """Coalesce stateless items into background RPC micro-batches on a dedicated stream."""

    def __init__(
        self,
        encode_batch: Callable[[list[T]], list[R] | None],
        device: torch.device | str,
        *,
        thread_name_prefix: str = "ec-prefetch",
        incomplete_error: str = "Encoder returned an incomplete batch",
    ) -> None:
        self._encode_batch = encode_batch
        self._incomplete_error = incomplete_error
        self._queue: list[PendingItem[T, R]] = []
        self._lock = Lock()
        self._stream = torch.Stream(device=device)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_name_prefix)

    def close(self) -> None:
        with self._lock:
            queued, self._queue = self._queue, []
        for entry in queued:
            entry.result.cancel()
        self._executor.shutdown(wait=True)

    def submit(
        self,
        items: Sequence[T],
        *,
        discarded: threading.Event,
        max_queue_size: int,
        work: DuplexInputWork | None = None,
    ) -> list[PendingItem[T, R]] | None:
        """Enqueue *items* if within *max_queue_size*, else return ``None`` for sync fallback."""
        if not items or discarded.is_set():
            return None
        with self._lock:
            if len(self._queue) + len(items) > max_queue_size:
                return None
            if not self._queue:
                try:
                    self._executor.submit(self._drain)
                except (RuntimeError, OSError):
                    return None
            pending: list[PendingItem[T, R]] = [PendingItem(item, discarded, work=work) for item in items]
            self._queue.extend(pending)
            return pending

    @torch.inference_mode()
    def _drain(self) -> None:
        with self._lock:
            queued, self._queue = self._queue, []
        active = [
            entry for entry in queued if not entry.discarded.is_set() and entry.result.set_running_or_notify_cancel()
        ]
        if not active:
            return
        try:
            with self._stream, capture_encoder_work(any(entry.work is not None for entry in active)) as spans:
                encoded = self._encode_batch([entry.item for entry in active])
                ready = self._stream.record_event()
            if encoded is not None and len(encoded) != len(active):
                raise EncoderRequestError(self._incomplete_error)
        except EncoderRequestError:
            ready = encoded = None
        except Exception as exc:  # noqa: BLE001
            for entry in active:
                entry.result.set_exception(exc)
            return
        values: list[R | None] = list(encoded) if encoded is not None else [None] * len(active)
        for entry, value in zip(active, values, strict=True):
            entry.ready = ready
            entry.spans = spans
            entry.result.set_result(value)

    @staticmethod
    def resolve_batch(
        items: Sequence[Any],
        fallback_encode: Callable[[list[T]], list[R] | None],
        *,
        on_hit: Callable[[R], None] | None = None,
    ) -> list[R] | None:
        """Claim completed/running background items, encode misses synchronously, and preserve order."""
        slots: list[R | None] = []
        missing: list[T] = []
        for entry in items:
            value: R | None = None
            raw = entry
            if isinstance(entry, PendingItem):
                if not entry.result.cancel():
                    value = entry.result.result()
                    if value is not None and entry.work is not None and entry.spans:
                        entry.work.spans.update(entry.spans)
                    if value is not None and entry.ready is not None:
                        entry.ready.wait()
                raw = entry.item
            if value is None:
                missing.append(raw)
            elif on_hit is not None:
                on_hit(value)
            slots.append(value)
        if not missing:
            return slots  # type: ignore[return-value]
        encoded = fallback_encode(missing)
        if encoded is None or len(encoded) != len(missing):
            return None
        results = iter(encoded)
        return [next(results) if value is None else value for value in slots]

    @staticmethod
    def batch_status(items: Sequence[Any]) -> tuple[bool, bool]:
        """Return ``(all_active_pending, all_done)`` for scheduler readiness probes."""
        if not items:
            return False, True
        ready = True
        for entry in items:
            if not isinstance(entry, PendingItem) or entry.discarded.is_set():
                return False, True
            if not entry.result.done():
                ready = False
            elif entry.result.cancelled() or entry.result.exception() is not None or not entry.result.result():
                return False, True
        return True, ready


@dataclass
class _PrefetchedFeature:
    mm_hash: str
    modality: str
    data: Any
    num_tokens: int
    future: Future[tuple[torch.Tensor, torch.Event | None]] = field(default_factory=Future)


class ExternalMMFeaturePrefetcher:
    """Overlap stateless MRv2 multimodal encoding on E with PD decode/prefill steps.

    Requests enter via ``prefetch_request(request)`` (on the EngineCore input thread),
    are coalesced by modality up to ``max_tokens_per_batch`` on a background worker +
    dedicated CUDA stream, gate admission via ``is_request_ready(request)``, and are
    claimed zero-copy into ``EncoderCache.encoder_outputs`` by ``ExternalEncoderModelState``.
    """

    def __init__(
        self,
        encode_fn: Callable[[str, dict[str, Any], int], Sequence[torch.Tensor]],
        device: torch.device | str,
        *,
        max_tokens_per_batch: int,
        max_retained_entries: int = 512,
        thread_name_prefix: str = "ec-mm-prefetch",
    ) -> None:
        self._encode_fn = encode_fn
        self._device = torch.device(device)
        self._max_tokens_per_batch = max(1, int(max_tokens_per_batch))
        self._max_retained_entries = max(1, int(max_retained_entries))
        self._lock = Lock()
        self._entries: OrderedDict[str, _PrefetchedFeature] = OrderedDict()
        self._queue: list[_PrefetchedFeature] = []
        self._worker_scheduled = False
        self._closed = False
        self._stream = torch.Stream(device=self._device)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_name_prefix)

    def prefetch_request(self, request: Any) -> None:
        """Submit uncached CPU multimodal features of *request* for background encoding."""
        mm_features = getattr(request, "mm_features", None)
        if not mm_features:
            return
        with self._lock:
            if self._closed:
                return
            self._evict_completed_locked(self._max_retained_entries)
            added = False
            for feature in mm_features:
                if feature.data is None or feature.modality == "prompt_embeds":
                    continue
                mm_hash = feature.identifier
                if mm_hash in self._entries:
                    self._entries.move_to_end(mm_hash)
                    continue
                if len(self._entries) >= self._max_retained_entries:
                    self._evict_completed_locked(self._max_retained_entries - 1)
                    if len(self._entries) >= self._max_retained_entries:
                        # All slots hold unfinished work; fall back to synchronous encoding.
                        continue
                pos = getattr(feature, "mm_position", None)
                num_tokens = max(1, int(getattr(pos, "length", 1)))
                entry = _PrefetchedFeature(mm_hash, feature.modality, feature.data, num_tokens)
                self._entries[mm_hash] = entry
                self._queue.append(entry)
                added = True
            if added and not self._worker_scheduled:
                try:
                    self._executor.submit(self._drain)
                    self._worker_scheduled = True
                except (RuntimeError, OSError):
                    for entry in self._queue:
                        entry.future.cancel()
                        entry.data = None
                        if self._entries.get(entry.mm_hash) is entry:
                            del self._entries[entry.mm_hash]
                    self._queue.clear()

    def _evict_completed_locked(self, target_size: int) -> None:
        if len(self._entries) <= target_size:
            return
        excess = len(self._entries) - target_size
        evicted = [mm_hash for mm_hash, entry in self._entries.items() if entry.future.done()][:excess]
        for mm_hash in evicted:
            self._entries.pop(mm_hash, None)

    def is_request_ready(self, request: Any) -> bool:
        """Return False while any prefetched feature of *request* is still running on E."""
        mm_features = getattr(request, "mm_features", None)
        if not mm_features:
            return True
        with self._lock:
            for feature in mm_features:
                entry = self._entries.get(feature.identifier)
                if entry is not None and not entry.future.done():
                    return False
        return True

    @torch.inference_mode()
    def _drain(self) -> None:
        while True:
            with self._lock:
                if self._closed or not self._queue:
                    self._worker_scheduled = False
                    return
                queued, self._queue = self._queue, []
            by_modality: dict[str, list[_PrefetchedFeature]] = {}
            for entry in queued:
                if not entry.future.cancelled():
                    by_modality.setdefault(entry.modality, []).append(entry)
            for modality, entries in by_modality.items():
                idx = 0
                count = len(entries)
                while idx < count:
                    chunk: list[_PrefetchedFeature] = []
                    chunk_tokens = 0
                    while idx < count:
                        entry = entries[idx]
                        if entry.future.cancelled():
                            idx += 1
                            continue
                        if chunk and chunk_tokens + entry.num_tokens > self._max_tokens_per_batch:
                            break
                        chunk.append(entry)
                        chunk_tokens += entry.num_tokens
                        idx += 1
                    if chunk:
                        self._run_chunk(modality, chunk)

    def _run_chunk(self, modality: str, chunk: list[_PrefetchedFeature]) -> None:
        active = [entry for entry in chunk if entry.future.set_running_or_notify_cancel()]
        if not active:
            return
        try:
            batches = list(
                group_and_batch_mm_kwargs(
                    [(entry.modality, entry.data) for entry in active], device="cpu", pin_memory=False
                )
            )
            outputs: list[torch.Tensor] = []
            offset = 0
            with self._stream:
                for batch_modality, num_items, mm_kwargs_batch in batches:
                    batch_tokens = sum(entry.num_tokens for entry in active[offset : offset + num_items])
                    offset += num_items
                    batch_out = list(self._encode_fn(batch_modality, mm_kwargs_batch, batch_tokens))
                    if len(batch_out) != num_items:
                        raise EncoderRequestError(
                            f"Encoder returned {len(batch_out)} embeddings for {num_items} {batch_modality} items"
                        )
                    outputs.extend(batch_out)
                ready = self._stream.record_event()
            if len(outputs) != len(active):
                raise EncoderRequestError(
                    f"Encoder returned {len(outputs)} embeddings for {len(active)} {modality} items"
                )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                for entry in active:
                    entry.data = None
                    if self._entries.get(entry.mm_hash) is entry:
                        del self._entries[entry.mm_hash]
            for entry in active:
                if not entry.future.done():
                    entry.future.set_exception(exc)
            return
        for entry, tensor in zip(active, outputs, strict=True):
            entry.data = None
            entry.future.set_result((tensor, ready))
        with self._lock:
            self._evict_completed_locked(self._max_retained_entries)

    def claim_scheduled(self, scheduled_encoder_inputs: dict[str, list[int]], encoder_cache: Any) -> None:
        """Populate ``encoder_cache.encoder_outputs`` from prefetched futures before sync fallback."""
        entries_to_claim: list[tuple[str, _PrefetchedFeature]] = []
        with self._lock:
            for req_id, indices in scheduled_encoder_inputs.items():
                features = encoder_cache.mm_features.get(req_id)
                if not features:
                    continue
                for index in indices:
                    mm_hash = features[index].identifier
                    if mm_hash in encoder_cache.encoder_outputs:
                        self._entries.pop(mm_hash, None)
                        continue
                    entry = self._entries.pop(mm_hash, None)
                    if entry is None:
                        continue
                    if entry.future.cancelled():
                        entry.data = None
                        continue
                    if entry.future.done() or not entry.future.cancel():
                        entries_to_claim.append((mm_hash, entry))
                    else:
                        # Cancelled before starting; sync execute_mm_encoder will batch it directly.
                        entry.data = None

        for mm_hash, entry in entries_to_claim:
            try:
                tensor, ready = entry.future.result()
            except EncoderRequestError:
                # Let ExternalEncoderModelState retry/split and record request-local errors cleanly.
                continue
            except Exception:  # noqa: BLE001
                logger.warning(
                    "External encoder prefetch failed for %s; falling back to sync encode",
                    mm_hash,
                    exc_info=True,
                )
                continue
            if ready is not None:
                ready.wait()
            if tensor.device.type != "cpu":
                tensor.record_stream(torch.accelerator.current_stream(tensor.device))
            encoder_cache.encoder_outputs[mm_hash] = tensor

    def discard_hashes(self, mm_hashes: Iterable[str]) -> None:
        with self._lock:
            for mm_hash in mm_hashes:
                entry = self._entries.pop(mm_hash, None)
                if entry is not None and entry.future.cancel():
                    entry.data = None

    def clear(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
            self._queue.clear()
        for entry in entries:
            if entry.future.cancel():
                entry.data = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            entries = list(self._entries.values())
            self._entries.clear()
            self._queue.clear()
        for entry in entries:
            if entry.future.cancel():
                entry.data = None
        self._executor.shutdown(wait=True)
