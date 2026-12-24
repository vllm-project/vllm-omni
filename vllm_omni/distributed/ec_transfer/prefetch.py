# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Background CUDA-stream prefetcher for stateless MRv2 multimodal features."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.multimodal.utils import group_and_batch_mm_kwargs

from .errors import EncoderRequestError

logger = init_logger(__name__)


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
                    entry = self._entries.pop(mm_hash, None)
                    if entry is None:
                        continue
                    if mm_hash in encoder_cache.encoder_outputs:
                        if entry.future.cancel():
                            entry.data = None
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
