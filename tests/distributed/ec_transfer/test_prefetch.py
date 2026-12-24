# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_omni.distributed.ec_transfer.prefetch import (
    AsyncStreamBatcher,
    ExternalMMFeaturePrefetcher,
    PendingItem,
)

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _mm_feature(key: str, modality: str = "image", length: int = 4, value: float = 1.0) -> MultiModalFeatureSpec:
    elem = MultiModalFieldElem(data=torch.full((1, 2), value), field=MultiModalBatchedField(keep_on_cpu=True))
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({"pixel_values": elem}),
        modality=modality,
        identifier=key,
        mm_position=PlaceholderRange(offset=0, length=length),
    )


def test_async_stream_batcher_coalesces_resolves_and_falls_back(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    seen: list[list[int]] = []

    def encode(items: list[int]) -> list[torch.Tensor]:
        seen.append(list(items))
        return [torch.full((1, 2), float(x)) for x in items]

    batcher: AsyncStreamBatcher[int, torch.Tensor] = AsyncStreamBatcher(encode, "cpu")
    try:
        discarded = Event()
        pending = batcher.submit([1, 2], discarded=discarded, max_queue_size=4)
        assert pending is not None and len(pending) == 2
        # Over capacity returns None for sync fallback.
        assert batcher.submit([3, 4, 5], discarded=discarded, max_queue_size=2) is None
        batcher._executor.submit(lambda: None).result(timeout=5)

        hits: list[torch.Tensor] = []
        miss_item = PendingItem(9, discarded)
        miss_item.result.set_result(None)
        resolved = AsyncStreamBatcher.resolve_batch(
            [pending[0], miss_item, pending[1]],
            lambda missing: [torch.full((1, 2), float(x)) for x in missing],
            on_hit=hits.append,
        )
        assert resolved is not None and [int(t[0, 0].item()) for t in resolved] == [1, 9, 2]
        assert len(hits) == 2
    finally:
        batcher.close()


def test_external_mm_feature_prefetcher_coalesces_dedups_and_claims(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    with pytest.raises(TypeError):
        ExternalMMFeaturePrefetcher(lambda m, kw, toks: [], "cpu")  # type: ignore[call-arg]

    gate = Event()
    started = Event()
    calls: list[tuple[str, int, int]] = []

    def encode_fn(modality: str, kwargs: dict, batch_tokens: int):
        started.set()
        gate.wait(timeout=5)
        n = int(kwargs["pixel_values"].shape[0])
        calls.append((modality, n, batch_tokens))
        return [torch.full((1, 2), float(i + 1)) for i in range(n)]

    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=10)
    try:
        req1 = SimpleNamespace(mm_features=[_mm_feature("h1", "image", 4), _mm_feature("h2", "image", 4)])
        req2 = SimpleNamespace(mm_features=[_mm_feature("h2", "image", 4), _mm_feature("h3", "image", 4)])
        prefetcher.prefetch_request(req1)
        assert started.wait(timeout=5)
        assert not prefetcher.is_request_ready(req1)
        prefetcher.prefetch_request(req2)
        gate.set()
        # Wait for the single background worker to drain both batches.
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert prefetcher.is_request_ready(req1)
        assert prefetcher.is_request_ready(req2)

        cache = EncoderCache()
        cache.add_request("r1", req1.mm_features)
        cache.add_request("r2", req2.mm_features)
        prefetcher.claim_scheduled({"r1": [0, 1], "r2": [0, 1]}, cache)
        assert set(cache.encoder_outputs) == {"h1", "h2", "h3"}
        # h2 was deduplicated and encoded only once; exact token budgets forwarded.
        assert sum(count for _, count, _ in calls) == 3
        assert sum(tokens for _, _, tokens in calls) == 12
    finally:
        prefetcher.close()


def test_external_mm_feature_prefetcher_cancels_unstarted_chunk_without_waiting_for_earlier_chunk(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    chunk_a_started = Event()
    chunk_a_gate = Event()
    encoded_values: list[list[float]] = []

    def encode_fn(modality: str, kwargs: dict, batch_tokens: int):
        vals = [float(row.reshape(-1)[0].item()) for row in kwargs["pixel_values"]]
        encoded_values.append(vals)
        if 1.0 in vals:
            chunk_a_started.set()
            assert chunk_a_gate.wait(timeout=5)
        return [torch.full((1, 2), v) for v in vals]

    # Token budget 4 splits a single queued request with two 4-token features into two serial chunks: A then B.
    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=4)
    try:
        feat_a = _mm_feature("a", "image", 4, value=1.0)
        feat_b = _mm_feature("b", "image", 4, value=2.0)
        prefetcher.prefetch_request(SimpleNamespace(mm_features=[feat_a, feat_b]))
        assert chunk_a_started.wait(timeout=5)

        # Claim chunk B while chunk A is blocked: B must cancel immediately for sync fallback instead of blocking on A.
        cache = EncoderCache()
        cache.add_request("rb", [feat_b])
        prefetcher.claim_scheduled({"rb": [0]}, cache)
        assert "b" not in cache.encoder_outputs

        # Release chunk A and confirm chunk B is skipped by the background worker.
        chunk_a_gate.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert encoded_values == [[1.0]]

        cache.add_request("ra", [feat_a])
        prefetcher.claim_scheduled({"ra": [0]}, cache)
        assert "a" in cache.encoder_outputs
    finally:
        chunk_a_gate.set()
        prefetcher.close()


def test_external_mm_feature_prefetcher_bounds_burst_and_evicts_completed_entries(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started = Event()
    gate = Event()
    encoded_count = 0

    def encode_fn(modality: str, kwargs: dict, batch_tokens: int):
        nonlocal encoded_count
        if modality == "audio":
            started.set()
            assert gate.wait(timeout=5)
        n = int(kwargs["pixel_values"].shape[0])
        encoded_count += n
        return [torch.ones(1, 2) for _ in range(n)]

    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=64, max_retained_entries=16)
    try:
        # Enqueue 17 distinct features while the worker is blocked on the first audio feature.
        first_req = SimpleNamespace(mm_features=[_mm_feature("h0", "audio", 2)])
        prefetcher.prefetch_request(first_req)
        assert started.wait(timeout=5)
        burst_reqs = [SimpleNamespace(mm_features=[_mm_feature(f"h{i}", "image", 2)]) for i in range(1, 17)]
        for req in burst_reqs:
            prefetcher.prefetch_request(req)

        # Retention/outstanding capacity (16) is full; h16 falls back to normal sync encoding.
        assert len(prefetcher._entries) == 16
        assert "h16" not in prefetcher._entries
        assert prefetcher.is_request_ready(burst_reqs[-1])

        # Let all 16 accepted features finish without another enqueue or claim.
        gate.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert encoded_count == 16
        assert len(prefetcher._entries) == 16
        assert all(entry.data is None for entry in prefetcher._entries.values())

        # Once completed, a subsequent enqueue evicts the oldest completed entry and stays within the limit.
        prefetcher.prefetch_request(burst_reqs[-1])
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert len(prefetcher._entries) == 16
        assert "h0" not in prefetcher._entries and "h16" in prefetcher._entries

        # Out-of-order completion: an unfinished oldest entry does not block eviction of finished newer entries.
        prefetcher.clear()
        for i in range(15):
            prefetcher.prefetch_request(SimpleNamespace(mm_features=[_mm_feature(f"img-{i}", "image", 2)]))
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        started.clear()
        gate.clear()
        prefetcher.prefetch_request(SimpleNamespace(mm_features=[_mm_feature("blocked", "audio", 2)]))
        assert started.wait(timeout=5)
        with prefetcher._lock:
            prefetcher._entries.move_to_end("blocked", last=False)
        # Cache is at 16 with oldest entry unfinished and 15 newer entries done; enqueueing evicts a done entry.
        prefetcher.prefetch_request(SimpleNamespace(mm_features=[_mm_feature("fresh", "image", 2)]))
        assert len(prefetcher._entries) == 16
        assert (
            "blocked" in prefetcher._entries and "fresh" in prefetcher._entries and "img-0" not in prefetcher._entries
        )
    finally:
        gate.set()
        prefetcher.close()
