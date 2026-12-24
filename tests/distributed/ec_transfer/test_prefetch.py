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

from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.prefetch import ExternalMMFeaturePrefetcher

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _mm_feature(key: str, modality: str = "image", length: int = 4, value: float = 1.0) -> MultiModalFeatureSpec:
    elem = MultiModalFieldElem(data=torch.full((1, 2), value), field=MultiModalBatchedField(keep_on_cpu=True))
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({"pixel_values": elem}),
        modality=modality,
        identifier=key,
        mm_position=PlaceholderRange(offset=0, length=length),
    )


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

        prefetcher.prefetch_request(req2)
        assert prefetcher.is_request_ready(req2)
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert sum(count for _, count, _ in calls) == 3
        assert not prefetcher._entries
    finally:
        prefetcher.close()


def test_external_mm_feature_prefetcher_cancels_unstarted_chunk_and_cached_entries(monkeypatch):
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

    # Token budget 4 splits a queued request with three 4-token features into serial chunks: A, B, C.
    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=4)
    try:
        feat_a = _mm_feature("a", "image", 4, value=1.0)
        feat_b = _mm_feature("b", "image", 4, value=2.0)
        feat_c = _mm_feature("c", "image", 4, value=3.0)
        prefetcher.prefetch_request(SimpleNamespace(mm_features=[feat_a, feat_b, feat_c]))
        assert chunk_a_started.wait(timeout=5)

        # Claim B (uncached) and C (already cached): both cancel before starting without waiting for A.
        cache = EncoderCache()
        cache.add_request("rb", [feat_b, feat_c])
        cache.encoder_outputs["c"] = torch.full((1, 2), 99.0)
        prefetcher.claim_scheduled({"rb": [0, 1]}, cache)
        assert "b" not in cache.encoder_outputs

        # Release chunk A and confirm neither B nor C runs on the background worker.
        chunk_a_gate.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert encoded_values == [[1.0]]

        cache.add_request("ra", [feat_a])
        prefetcher.claim_scheduled({"ra": [0]}, cache)
        assert "a" in cache.encoder_outputs
    finally:
        chunk_a_gate.set()
        prefetcher.close()


def test_external_mm_feature_prefetcher_old_rpc_failure_preserves_reenqueued_hash(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    first_started = Event()
    first_gate = Event()
    attempt = 0

    def encode_fn(modality: str, kwargs: dict, batch_tokens: int):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            first_started.set()
            assert first_gate.wait(timeout=5)
            raise EncoderRequestError("stale failure")
        return [torch.full((1, 2), 7.0)]

    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=16)
    try:
        feat = _mm_feature("same", "image", 4)
        prefetcher.prefetch_request(SimpleNamespace(mm_features=[feat]))
        assert first_started.wait(timeout=5)

        # Discard while first RPC is in flight and re-enqueue the same hash.
        prefetcher.discard_hashes(["same"])
        prefetcher.prefetch_request(SimpleNamespace(mm_features=[feat]))
        first_gate.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)

        cache = EncoderCache()
        cache.add_request("r1", [feat])
        prefetcher.claim_scheduled({"r1": [0]}, cache)
        torch.testing.assert_close(cache.encoder_outputs["same"], torch.full((1, 2), 7.0))
    finally:
        first_gate.set()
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


def test_prefetch_counts_interleaved_embeddings_across_cache_eviction_and_reset(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    calls = []

    def encode(modality, kwargs, tokens):
        calls.append((modality, tokens))
        return [torch.ones(tokens, 2)]

    cache = EncoderCache()
    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=8)
    video = _mm_feature("v", "video")
    audio = _mm_feature("a", "audio")
    positions = torch.arange(12)
    video.mm_position = PlaceholderRange(0, 12, is_embed=positions % 2 == 0)
    audio.mm_position = PlaceholderRange(0, 12, is_embed=(positions % 2 == 1) & (positions < 8))
    request = SimpleNamespace(mm_features=[video, audio])
    cache.add_request("av", request.mm_features)

    def submit_and_drain():
        prefetcher.prefetch_request(request)
        prefetcher._executor.submit(lambda: None).result(timeout=5)

    try:
        submit_and_drain()
        prefetcher.claim_scheduled({"av": [0, 1]}, cache)
        assert calls == [("video", 6), ("audio", 4)]
        cache.free_encoder_cache("v")
        prefetcher.discard_hashes(["v"])
        submit_and_drain()
        assert calls[2:] == [("video", 6)]
        cache.reset_encoder_cache()
        prefetcher.clear()
        submit_and_drain()
        assert calls[3:] == [("video", 6), ("audio", 4)]
    finally:
        prefetcher.close()
