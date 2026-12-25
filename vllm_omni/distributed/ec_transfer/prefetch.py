# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Background CUDA-stream prefetcher for stateless MRv2 multimodal features."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Container, Iterable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.multimodal.inputs import BatchedTensorInputs, MultiModalFeatureSpec
from vllm.multimodal.utils import group_and_batch_mm_kwargs

from .errors import EncoderBatchRejectedError, EncoderRequestError
from .transport import create_device_executor, detach_shared_storage

logger = init_logger(__name__)


def validate_mm_embeddings(outputs: Sequence[torch.Tensor], rows: Sequence[int]) -> None:
    """Validate a stateless RPC before publishing any of its results to the encoder cache."""
    if len(outputs) != len(rows):
        raise EncoderBatchRejectedError(f"Expected {len(rows)} embeddings, got {len(outputs)}")
    for tensor, expected in zip(outputs, rows, strict=True):
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] != expected:
            shape = getattr(tensor, "shape", None)
            raise EncoderBatchRejectedError(f"Expected a 2D embedding with {expected} rows, got {shape}")


@dataclass
class _BatchReservation:
    tokens: int
    remaining: int


@dataclass
class _PrefetchedFeature:
    mm_hash: str
    modality: str
    data: Any
    num_tokens: int
    owners: set[str]
    future: Future[torch.Event | None] = field(default_factory=Future)
    tensor: torch.Tensor | None = None
    reservation: _BatchReservation | None = None

    def matches(self, feature: MultiModalFeatureSpec) -> bool:
        return self.modality == feature.modality and self.num_tokens == feature.mm_position.get_num_embeds()


class ExternalMMFeaturePrefetcher:
    """Overlap stateless MRv2 multimodal encoding on E with PD decode/prefill steps.

    Requests enter via ``prefetch_request(request)`` (on the EngineCore input thread),
    are coalesced by modality up to ``max_tokens_per_batch`` on a background worker +
    dedicated CUDA stream, gate admission via ``is_request_ready(request)``, and are
    claimed into ``EncoderCache.encoder_outputs`` by ``ExternalEncoderModelState``.
    """

    def __init__(
        self,
        encode_fn: Callable[[str, dict[str, Any], int], Sequence[torch.Tensor]],
        device: torch.device | str,
        *,
        max_tokens_per_batch: int,
        max_retained_entries: int = 512,
        max_retained_tokens: int | None = None,
        thread_name_prefix: str = "ec-mm-prefetch",
    ) -> None:
        self._encode_fn = encode_fn
        self._device = torch.device(device)
        self._max_tokens_per_batch = max(1, int(max_tokens_per_batch))
        self._max_retained_entries = max(1, int(max_retained_entries))
        self._max_retained_tokens = (
            max_retained_tokens if max_retained_tokens is not None else self._max_tokens_per_batch
        )
        self._retained_tokens = 0
        self._retained_entries = 0
        self._lock = Lock()
        self._entries: OrderedDict[str, _PrefetchedFeature] = OrderedDict()
        self._cached_hashes: Container[str] = ()
        self._queue: dict[str, _PrefetchedFeature] = {}
        self._worker_scheduled = False
        self._closed = False
        self._stream = torch.Stream(device=self._device)
        self._executor = create_device_executor(self._device, max_workers=1, thread_name_prefix=thread_name_prefix)

    def _release(self, entry: _PrefetchedFeature) -> None:
        """Return capacity once the entry is neither indexed nor running."""
        self._retained_entries -= 1
        reservation = entry.reservation
        if reservation is None:
            self._retained_tokens -= entry.num_tokens
        else:
            reservation.remaining -= 1
            if reservation.remaining == 0:
                self._retained_tokens -= reservation.tokens

    def _remove(self, entry: _PrefetchedFeature) -> None:
        if self._entries.get(entry.mm_hash) is entry:
            del self._entries[entry.mm_hash]
            self._queue.pop(entry.mm_hash, None)
            entry.tensor = None
            if entry.future.cancel():
                entry.data = None
            if not entry.future.running():
                self._release(entry)

    def _make_room(self, tokens: int) -> bool:
        if tokens > self._max_tokens_per_batch or tokens > self._max_retained_tokens:
            return False
        remaining_entries = self._retained_entries
        remaining_tokens = self._retained_tokens
        if remaining_entries < self._max_retained_entries and remaining_tokens + tokens <= self._max_retained_tokens:
            return True
        victims: list[_PrefetchedFeature] = []
        remaining_by_res: dict[int, int] = {}
        for entry in self._entries.values():
            if not entry.future.done():
                continue
            victims.append(entry)
            remaining_entries -= 1
            reservation = entry.reservation
            if reservation is None:
                remaining_tokens -= entry.num_tokens
            else:
                res_id = id(reservation)
                left = remaining_by_res.get(res_id, reservation.remaining) - 1
                remaining_by_res[res_id] = left
                if left == 0:
                    remaining_tokens -= reservation.tokens
            if (
                remaining_entries < self._max_retained_entries
                and remaining_tokens + tokens <= self._max_retained_tokens
            ):
                for victim in victims:
                    self._remove(victim)
                return True
        return False

    def prefetch_request(self, request: Any) -> None:
        """Submit uncached CPU multimodal features of *request* for background encoding."""
        mm_features = getattr(request, "mm_features", None)
        if not mm_features:
            return
        with self._lock:
            if self._closed:
                return
            added = False
            for feature in mm_features:
                mm_hash = feature.identifier
                if feature.modality == "prompt_embeds" or mm_hash in self._cached_hashes:
                    continue
                existing = self._entries.get(mm_hash)
                if existing is not None:
                    if existing.matches(feature):
                        existing.owners.add(request.request_id)
                        self._entries.move_to_end(mm_hash)
                    continue
                if feature.data is None:
                    continue
                is_shm_handle = "address" in feature.data and "monotonic_id" in feature.data
                if is_shm_handle:
                    continue
                num_tokens = feature.mm_position.get_num_embeds()
                if not self._make_room(num_tokens):
                    continue
                entry = _PrefetchedFeature(mm_hash, feature.modality, feature.data, num_tokens, {request.request_id})
                self._entries[mm_hash] = entry
                self._retained_entries += 1
                self._retained_tokens += num_tokens
                self._queue[mm_hash] = entry
                added = True
            if added and not self._worker_scheduled:
                try:
                    self._executor.submit(self._drain)
                    self._worker_scheduled = True
                except (RuntimeError, OSError):
                    for entry in list(self._queue.values()):
                        self._remove(entry)

    def is_request_ready(self, request: Any) -> bool:
        """Return False while any prefetched feature of *request* is still running on E."""
        mm_features = getattr(request, "mm_features", None)
        if not mm_features:
            return True
        req_id = getattr(request, "request_id", None)
        with self._lock:
            for feature in mm_features:
                if feature.identifier in self._cached_hashes:
                    continue
                entry = self._entries.get(feature.identifier)
                if entry is not None and not entry.future.done() and entry.matches(feature):
                    if req_id is None or req_id in entry.owners:
                        return False
        return True

    @torch.inference_mode()
    def _drain(self) -> None:
        while True:
            with self._lock:
                if self._closed or not self._queue:
                    self._worker_scheduled = False
                    return
                queued, self._queue = self._queue.values(), {}
            by_modality: dict[str, list[_PrefetchedFeature]] = {}
            for entry in queued:
                if not entry.future.cancelled():
                    by_modality.setdefault(entry.modality, []).append(entry)
            for entries in by_modality.values():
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
                        self._run_chunk(chunk)

    def _run_chunk(self, chunk: list[_PrefetchedFeature]) -> None:
        with self._lock:
            pending = [entry for entry in chunk if not entry.future.cancelled()]
            inputs = [(entry.modality, entry.data) for entry in pending]
        offset = 0
        try:
            for _, size, kwargs in group_and_batch_mm_kwargs(inputs, device="cpu", pin_memory=False):
                batch = pending[offset : offset + size]
                offset += size
                self._run_batch(batch, kwargs)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to batch prefetched features, falling back to sync encoding", exc_info=True)
            with self._lock:
                for entry in pending[offset:]:
                    self._remove(entry)

    def _run_batch(self, batch: list[_PrefetchedFeature], kwargs: BatchedTensorInputs) -> None:
        with self._lock:
            active = [entry for entry in batch if entry.future.set_running_or_notify_cancel()]
            if not active:
                return
            rows = [entry.num_tokens for entry in active]
            reservation = _BatchReservation(sum(rows), len(active))
            for entry in active:
                entry.reservation = reservation
        try:
            if len(active) != len(batch):
                inputs = [(entry.modality, entry.data) for entry in active]
                _, _, kwargs = next(group_and_batch_mm_kwargs(inputs, device="cpu", pin_memory=False))
            with self._stream:
                outputs = self._encode_fn(active[0].modality, kwargs, reservation.tokens)
                validate_mm_embeddings(outputs, rows)
                ready = self._stream.record_event()
        except Exception as exc:  # noqa: BLE001
            if not isinstance(exc, EncoderRequestError):
                logger.warning("External encoder prefetch failed, falling back to sync encoding", exc_info=True)
            outputs = None
            ready = None
        with self._lock:
            for i, entry in enumerate(active):
                entry.data = None
                if outputs is not None and self._entries.get(entry.mm_hash) is entry:
                    entry.tensor = outputs[i]
                else:
                    self._remove(entry)
                    self._release(entry)
                entry.future.set_result(ready)

    def claim_scheduled(self, scheduled_encoder_inputs: dict[str, list[int]], encoder_cache: Any) -> None:
        """Populate ``encoder_cache.encoder_outputs`` from prefetched futures before sync fallback."""
        entries_to_claim: dict[str, _PrefetchedFeature] = {}
        with self._lock:
            self._cached_hashes = encoder_cache.encoder_outputs.keys()
            for req_id, indices in scheduled_encoder_inputs.items():
                features = encoder_cache.mm_features.get(req_id)
                if not features:
                    continue
                for index in indices:
                    mm_hash = features[index].identifier
                    entry = self._entries.get(mm_hash)
                    if entry is None or not entry.matches(features[index]):
                        continue
                    if mm_hash in encoder_cache.encoder_outputs or entry.future.cancel():
                        self._remove(entry)
                        continue
                    entries_to_claim[mm_hash] = entry

        for mm_hash, entry in entries_to_claim.items():
            ready = entry.future.result()
            with self._lock:
                if self._entries.get(mm_hash) is not entry:
                    continue
                tensor = entry.tensor
            if tensor is None:
                continue
            if ready is not None:
                ready.wait()
            if tensor.device.type != "cpu":
                tensor.record_stream(torch.accelerator.current_stream(tensor.device))
            try:
                owned = detach_shared_storage(tensor)
            except EncoderRequestError:
                with self._lock:
                    self._remove(entry)
                continue
            with self._lock:
                if self._entries.get(mm_hash) is entry:
                    encoder_cache.encoder_outputs[mm_hash] = owned
                    self._remove(entry)

    def release_request_features(self, request_id: str, mm_features: Sequence[Any], num_computed_tokens: int) -> None:
        """Drop *request_id*'s ownership of features covered by computed/cached prefix tokens."""
        if num_computed_tokens <= 0 or not mm_features:
            return
        uncovered = {
            feature.identifier
            for feature in mm_features
            if feature.mm_position.offset + feature.mm_position.length > num_computed_tokens
        }
        covered = {
            feature.identifier
            for feature in mm_features
            if feature.mm_position.offset + feature.mm_position.length <= num_computed_tokens
            and feature.identifier not in uncovered
        }
        if not covered:
            return
        with self._lock:
            for mm_hash in covered:
                entry = self._entries.get(mm_hash)
                if entry is None:
                    continue
                entry.owners.discard(request_id)
                if not entry.owners:
                    self._remove(entry)

    def finish_requests(self, request_ids: set[str]) -> None:
        """Release unclaimed features when their last request finishes or aborts."""
        with self._lock:
            for entry in list(self._entries.values()):
                entry.owners.difference_update(request_ids)
                if not entry.owners:
                    self._remove(entry)

    def discard_hashes(self, mm_hashes: Iterable[str]) -> None:
        with self._lock:
            for mm_hash in mm_hashes:
                entry = self._entries.get(mm_hash)
                if entry is not None:
                    self._remove(entry)

    def _clear_entries(self, *, close: bool = False) -> None:
        with self._lock:
            if close:
                self._closed = True
                self._cached_hashes = ()
            for entry in list(self._entries.values()):
                self._remove(entry)

    def clear(self) -> None:
        self._clear_entries()

    def close(self) -> None:
        self._clear_entries(close=True)
        self._executor.shutdown(wait=True)
