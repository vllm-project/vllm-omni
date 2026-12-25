# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from threading import Event
from unittest.mock import MagicMock

import pytest
import torch
from vllm import SamplingParams
from vllm.multimodal.cache.shm import ShmObjectStoreSenderCache
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.request import Request
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.prefetch import ExternalMMFeaturePrefetcher

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _request(request_id: str, *features: MultiModalFeatureSpec) -> Request:
    return Request(request_id, [0] * 16, SamplingParams(max_tokens=1), None, mm_features=list(features))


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
        return [torch.full((4, 2), float(i + 1)) for i in range(n)]

    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=10, max_retained_tokens=12)
    try:
        req1 = _request("r1", _mm_feature("h1"), _mm_feature("h2"))
        req2 = _request("r2", _mm_feature("h2"), _mm_feature("h3"))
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
        return [torch.full((4, 2), v) for v in vals]

    # Token budget 4 splits a queued request with three 4-token features into serial chunks: A, B, C.
    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=4, max_retained_tokens=12)
    try:
        feat_a = _mm_feature("a", "image", 4, value=1.0)
        feat_b = _mm_feature("b", "image", 4, value=2.0)
        feat_c = _mm_feature("c", "image", 4, value=3.0)
        prefetcher.prefetch_request(_request("r", feat_a, feat_b, feat_c))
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
        return [torch.full((4, 2), 7.0)]

    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=16)
    try:
        feat = _mm_feature("same", "image", 4)
        prefetcher.prefetch_request(_request("r1", feat))
        assert first_started.wait(timeout=5)

        # Discard while first RPC is in flight and re-enqueue the same hash.
        prefetcher.discard_hashes(["same"])
        prefetcher.prefetch_request(_request("r1", feat))
        first_gate.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)

        cache = EncoderCache()
        cache.add_request("r1", [feat])
        prefetcher.claim_scheduled({"r1": [0]}, cache)
        torch.testing.assert_close(cache.encoder_outputs["same"], torch.full((4, 2), 7.0))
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
        return [torch.ones(2, 2) for _ in range(n)]

    prefetcher = ExternalMMFeaturePrefetcher(encode_fn, "cpu", max_tokens_per_batch=64, max_retained_entries=16)
    try:
        # Enqueue 17 distinct features while the worker is blocked on the first audio feature.
        first_req = _request("r0", _mm_feature("h0", "audio", 2))
        prefetcher.prefetch_request(first_req)
        assert started.wait(timeout=5)
        burst_reqs = [_request(f"r{i}", _mm_feature(f"h{i}", "image", 2)) for i in range(1, 17)]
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
            prefetcher.prefetch_request(_request(f"r{i}", _mm_feature(f"img-{i}", "image", 2)))
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        started.clear()
        gate.clear()
        prefetcher.prefetch_request(_request("blocked", _mm_feature("blocked", "audio", 2)))
        assert started.wait(timeout=5)
        with prefetcher._lock:
            prefetcher._entries.move_to_end("blocked", last=False)
        # Cache is at 16 with oldest entry unfinished and 15 newer entries done; enqueueing evicts a done entry.
        prefetcher.prefetch_request(_request("fresh", _mm_feature("fresh", "image", 2)))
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
    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=8, max_retained_tokens=10)
    video = _mm_feature("v", "video")
    audio = _mm_feature("a", "audio")
    positions = torch.arange(12)
    video.mm_position = PlaceholderRange(0, 12, is_embed=positions % 2 == 0)
    audio.mm_position = PlaceholderRange(0, 12, is_embed=(positions % 2 == 1) & (positions < 8))
    request = _request("av", video, audio)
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


@pytest.mark.parametrize(("modality", "length"), [("audio", 4), ("image", 8), ("image", 2)])
def test_prefetch_reused_uuid_skips_incompatible_result(monkeypatch, modality, length):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()

    def encode(modality, kwargs, tokens):
        started.set()
        assert release.wait(timeout=5)
        return [torch.ones(tokens, 2)]

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=16)
    try:
        first_feat = _mm_feature("uuid")
        prefetcher.prefetch_request(_request("first", first_feat))
        assert started.wait(timeout=5)
        second = _request("second", _mm_feature("uuid", modality, length))
        prefetcher.prefetch_request(second)
        assert prefetcher.is_request_ready(second)
        release.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        cache = EncoderCache()
        cache.add_request("second", second.mm_features)
        prefetcher.claim_scheduled({"second": [0]}, cache)
        assert "uuid" not in cache.encoder_outputs
        # Incompatible claim must leave the original request's prefetched result intact.
        cache.add_request("first", [first_feat])
        prefetcher.claim_scheduled({"first": [0]}, cache)
        torch.testing.assert_close(cache.encoder_outputs["uuid"], torch.ones(4, 2))
    finally:
        release.set()
        prefetcher.close()


@pytest.mark.parametrize("shape", [(3, 2), (4, 1, 2)])
def test_prefetch_rejects_malformed_embedding(monkeypatch, shape):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    prefetcher = ExternalMMFeaturePrefetcher(lambda *_: [torch.ones(shape)], "cpu", max_tokens_per_batch=8)
    try:
        request = _request("r", _mm_feature("x"))
        prefetcher.prefetch_request(request)
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        cache = EncoderCache()
        cache.add_request("r", request.mm_features)
        prefetcher.claim_scheduled({"r": [0]}, cache)
        assert not cache.encoder_outputs
        assert not prefetcher._entries
    finally:
        prefetcher.close()


def test_prefetch_isolates_rpcs_within_one_token_chunk(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    first, second, release_first, release_second = Event(), Event(), Event(), Event()
    calls = []

    def encode(modality, kwargs, tokens):
        calls.append((list(kwargs), len(next(iter(kwargs.values()))), tokens))
        if "pixel_values" in kwargs:
            first.set()
            assert release_first.wait(timeout=5)
            return [torch.ones(tokens, 2)]
        second.set()
        assert release_second.wait(timeout=5)
        raise EncoderRequestError("second RPC timed out")

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=16)
    try:
        a, b, c = (_mm_feature(k) for k in "abc")
        for feature in (b, c):
            feature.data = MultiModalKwargsItem({"image_embeds": feature.data["pixel_values"]})
        prefetcher.prefetch_request(_request("r", a, b, c))
        assert first.wait(timeout=5)
        assert not prefetcher._entries["b"].future.running()
        cache = EncoderCache()
        cache.add_request("r", [a, b, c])
        prefetcher.claim_scheduled({"r": [1]}, cache)
        assert not cache.encoder_outputs
        release_first.set()
        assert second.wait(timeout=5)
        assert prefetcher.is_request_ready(_request("other", a))
        release_second.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        prefetcher.claim_scheduled({"r": [0, 2]}, cache)
        assert calls == [(["pixel_values"], 1, 4), (["image_embeds"], 1, 4)]
        assert set(cache.encoder_outputs) == {"a"}
        torch.testing.assert_close(cache.encoder_outputs["a"], torch.ones(4, 2))
    finally:
        release_first.set()
        release_second.set()
        prefetcher.close()


def test_prefetch_token_budget_and_last_owner_release(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()
    calls = []

    def encode(modality, kwargs, tokens):
        calls.append(tokens)
        started.set()
        assert release.wait(timeout=5)
        return [torch.ones(tokens, 2)]

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=4, max_retained_tokens=8)
    try:
        shared = _mm_feature("shared")
        prefetcher.prefetch_request(_request("a", shared, _mm_feature("pending")))
        assert started.wait(timeout=5)
        prefetcher.prefetch_request(_request("b", shared, _mm_feature("overflow", length=1)))
        assert set(prefetcher._entries) == {"shared", "pending"}
        prefetcher.finish_requests({"a"})
        assert set(prefetcher._entries) == {"shared"}
        release.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert calls == [4]
        prefetcher.prefetch_request(_request("c", _mm_feature("oversize", length=9)))
        assert set(prefetcher._entries) == {"shared"}
        prefetcher.prefetch_request(
            _request("d", _mm_feature("above_batch_limit", length=8), _mm_feature("new", length=2))
        )
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert calls == [4, 2]
        assert set(prefetcher._entries) == {"shared", "new"}
        prefetcher.prefetch_request(_request("e", _mm_feature("replacement")))
        assert set(prefetcher._entries) == {"new", "replacement"}
        prefetcher.finish_requests({"d", "e"})
        assert not prefetcher._entries
    finally:
        release.set()
        prefetcher.close()


@pytest.mark.parametrize("fail,token_limit,entry_limit", [(False, 8, 2), (True, 16, 1)])
def test_prefetch_holds_budget_until_aborted_rpc_returns(monkeypatch, fail, token_limit, entry_limit):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()

    def encode(modality, kwargs, tokens):
        started.set()
        assert release.wait(timeout=5)
        if fail:
            raise EncoderRequestError("aborted")
        return [torch.ones(tokens, 2)]

    prefetcher = ExternalMMFeaturePrefetcher(
        encode, "cpu", max_tokens_per_batch=8, max_retained_tokens=token_limit, max_retained_entries=entry_limit
    )
    try:
        prefetcher.prefetch_request(_request("a", _mm_feature("first", length=8)))
        assert started.wait(timeout=5)
        prefetcher.finish_requests({"a"})
        other = _request("b", _mm_feature("next", length=8))
        prefetcher.prefetch_request(other)
        assert not prefetcher._entries
        assert prefetcher._retained_tokens == 8
        release.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert prefetcher._retained_tokens == 0
        assert prefetcher._retained_entries == 0
        assert not prefetcher._entries
    finally:
        release.set()
        prefetcher.close()


def test_prefetch_releases_completed_result_while_next_rpc_is_running(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    waiting, release = Event(), Event()
    refs = []

    def encode(modality, kwargs, tokens):
        if modality == "audio":
            waiting.set()
            assert release.wait(timeout=5)
        output = torch.ones(tokens, 2)
        refs.append(weakref.ref(output))
        return [output]

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=8)
    try:
        prefetcher.prefetch_request(_request("r", _mm_feature("image"), _mm_feature("audio", "audio")))
        assert waiting.wait(timeout=5)
        assert refs[0]() is not None
        prefetcher.finish_requests({"r"})
        assert refs[0]() is None
        release.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert refs[1]() is None
        assert not prefetcher._entries
    finally:
        release.set()
        prefetcher.close()


@pytest.mark.parametrize("cancel_in_flight", [False, True])
def test_prefetch_charges_shared_storage_until_last_view_is_released(monkeypatch, cancel_in_flight):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()
    packed_ptrs: list[int] = []

    def encode(modality, kwargs, tokens):
        started.set()
        assert release.wait(timeout=5)
        output = torch.arange(tokens * 2, dtype=torch.float32).view(tokens, 2)
        if len(kwargs["pixel_values"]) == 2:
            packed_ptrs.append(output.untyped_storage().data_ptr())
            return output.split([1, 7])
        return (output,)

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=8, max_retained_tokens=16)
    cache = EncoderCache()
    try:
        smalls = []
        for i in range(2):
            started.clear()
            release.clear()
            small = _mm_feature(f"small{i}", length=1)
            smalls.append(small)
            prefetcher.prefetch_request(_request(f"r{i}", small, _mm_feature(f"large{i}", length=7)))
            assert started.wait(timeout=5)
            prefetcher.prefetch_request(_request("keeper", small))
            if cancel_in_flight:
                prefetcher.finish_requests({f"r{i}"})
            release.set()
            prefetcher._executor.submit(lambda: None).result(timeout=5)
            if not cancel_in_flight:
                prefetcher.finish_requests({f"r{i}"})

        assert set(prefetcher._entries) == {"small0", "small1"}
        prefetcher.prefetch_request(_request("next", _mm_feature("next", length=8)))
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert set(prefetcher._entries) == {"small1", "next"}

        # Claiming small1 detaches it from the packed 8-token buffer before releasing its reservation.
        cache.add_request("keeper", [smalls[1]])
        prefetcher.claim_scheduled({"keeper": [0]}, cache)
        cached = cache.encoder_outputs["small1"]
        assert cached.shape == (1, 2)
        assert cached.untyped_storage().nbytes() == cached.nbytes
        assert cached.untyped_storage().data_ptr() != packed_ptrs[1]

        prefetcher.finish_requests({"keeper", "next"})
        assert prefetcher._retained_tokens == 0

        # Claiming the small view before the large sibling aborts keeps the full reservation until abort.
        if not cancel_in_flight:
            small_c = _mm_feature("small_c", length=1)
            prefetcher.prefetch_request(_request("r_large_c", small_c, _mm_feature("large_c", length=7)))
            prefetcher.prefetch_request(_request("r_small_c", small_c))
            prefetcher._executor.submit(lambda: None).result(timeout=5)
            cache.add_request("r_small_c", [small_c])
            prefetcher.claim_scheduled({"r_small_c": [0]}, cache)
            assert prefetcher._retained_tokens == 8
            assert cache.encoder_outputs["small_c"].untyped_storage().data_ptr() != packed_ptrs[-1]
            prefetcher.finish_requests({"r_large_c"})
            assert prefetcher._retained_tokens == 0 and not prefetcher._entries
    finally:
        release.set()
        prefetcher.close()


def test_prefetch_release_request_features_drops_prefix_covered_and_unblocks_readiness(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()
    encoded: list[float] = []

    def encode(modality, kwargs, tokens):
        vals = [float(row.reshape(-1)[0].item()) for row in kwargs["pixel_values"]]
        encoded.extend(vals)
        if 1.0 in vals:
            started.set()
            assert release.wait(timeout=5)
        return [torch.ones(4, 2) for _ in vals]

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=4, max_retained_tokens=16)
    try:
        shared = _mm_feature("shared", length=4, value=1.0)
        prefix = _mm_feature("prefix", length=4, value=2.0)
        suffix = _mm_feature("suffix", length=4, value=3.0)
        suffix.mm_position = PlaceholderRange(offset=4, length=4)

        req_a = _request("a", shared)
        req_b = _request("b", shared, prefix, suffix)
        prefetcher.prefetch_request(req_a)
        assert started.wait(timeout=5)
        prefetcher.prefetch_request(req_b)
        assert not prefetcher.is_request_ready(req_a)
        assert not prefetcher.is_request_ready(req_b)

        # Prefix cache covers [0, 4): drop b's ownership of shared and cancel b-only prefix, keeping suffix.
        prefetcher.release_request_features("b", req_b.mm_features, num_computed_tokens=4)
        assert (
            "shared" in prefetcher._entries and "prefix" not in prefetcher._entries and "suffix" in prefetcher._entries
        )
        assert not prefetcher.is_request_ready(req_a)
        # req_b still owns suffix (unstarted), so once suffix is also covered req_b becomes ready immediately
        # even while req_a's shared RPC is still in flight.
        prefetcher.release_request_features("b", [suffix], num_computed_tokens=8)
        assert prefetcher.is_request_ready(req_b)
        assert not prefetcher.is_request_ready(req_a)

        release.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        assert encoded == [1.0]

        # A repeated hash appearing both inside and after the cached prefix stays owned until both are covered.
        started.clear()
        release.clear()
        rep_prefix = _mm_feature("dup", length=4, value=1.0)
        rep_suffix = _mm_feature("dup", length=4, value=1.0)
        rep_suffix.mm_position = PlaceholderRange(offset=8, length=4)
        req_dup = _request("dup_req", rep_prefix, rep_suffix)
        prefetcher.prefetch_request(req_dup)
        assert started.wait(timeout=5)
        prefetcher.release_request_features("dup_req", req_dup.mm_features, num_computed_tokens=4)
        assert "dup" in prefetcher._entries and not prefetcher.is_request_ready(req_dup)
        prefetcher.release_request_features("dup_req", req_dup.mm_features, num_computed_tokens=12)
        assert "dup" not in prefetcher._entries and prefetcher.is_request_ready(req_dup)
    finally:
        release.set()
        prefetcher.close()


def test_prefetch_skips_shm_handle_until_resolved(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    encode = MagicMock(return_value=[torch.ones(4, 2)])
    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=4)
    try:
        feature = _mm_feature("image")
        sender = ShmObjectStoreSenderCache.__new__(ShmObjectStoreSenderCache)
        feature.data = sender.address_as_item(42, 1, [1, 2, 3])
        request = _request("r", feature)
        prefetcher.prefetch_request(request)
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        encode.assert_not_called()
        assert prefetcher.is_request_ready(request)
        assert prefetcher._retained_tokens == 0

        feature.data = _mm_feature("image").data
        prefetcher.prefetch_request(request)
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        encode.assert_called_once()
    finally:
        prefetcher.close()


def test_prefetch_incompatible_claim_does_not_cancel_queued_entry(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()

    def encode(modality, kwargs, tokens):
        val = float(kwargs["pixel_values"].reshape(-1)[0])
        if val == 1.0:
            started.set()
            assert release.wait(timeout=5)
        return [torch.full((tokens, 2), val)]

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=4, max_retained_tokens=16)
    try:
        prefetcher.prefetch_request(_request("blocker", _mm_feature("blk", length=4, value=1.0)))
        assert started.wait(timeout=5)
        queued_feat = _mm_feature("shared", modality="image", length=4, value=2.0)
        prefetcher.prefetch_request(_request("first", queued_feat))
        incompatible = _request("second", _mm_feature("shared", modality="audio", length=4, value=3.0))
        cache = EncoderCache()
        cache.add_request("second", incompatible.mm_features)
        # Claiming with an incompatible modality while "shared" is still queued must not cancel it.
        prefetcher.claim_scheduled({"second": [0]}, cache)
        assert "shared" in prefetcher._entries and not prefetcher._entries["shared"].future.cancelled()
        release.set()
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        cache.add_request("first", [queued_feat])
        prefetcher.claim_scheduled({"first": [0]}, cache)
        torch.testing.assert_close(cache.encoder_outputs["shared"], torch.full((4, 2), 2.0))
    finally:
        release.set()
        prefetcher.close()


def test_prefetch_make_room_keeps_completed_entries_when_in_flight_prevents_fit(monkeypatch):
    monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
    started, release = Event(), Event()

    def encode(modality, kwargs, tokens):
        if tokens == 6:
            started.set()
            assert release.wait(timeout=5)
        return [torch.ones(tokens, 2)]

    prefetcher = ExternalMMFeaturePrefetcher(encode, "cpu", max_tokens_per_batch=8, max_retained_tokens=8)
    try:
        prefetcher.prefetch_request(_request("r1", _mm_feature("done", length=2)))
        prefetcher._executor.submit(lambda: None).result(timeout=5)
        prefetcher.prefetch_request(_request("r2", _mm_feature("busy", length=6)))
        assert started.wait(timeout=5)
        # Evicting "done" (2 tokens) would still leave "busy" (6 tokens), so 4 tokens cannot fit.
        prefetcher.prefetch_request(_request("r3", _mm_feature("cant_fit", length=4)))
        assert set(prefetcher._entries) == {"done", "busy"}
        assert prefetcher._retained_tokens == 8
    finally:
        release.set()
        prefetcher.close()
