# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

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

from vllm_omni.distributed.ec_transfer.client import StatefulEncoderEndpoint, validate_encoder_endpoints
from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.prefetch import (
    AsyncStreamBatcher,
    ExternalMMFeaturePrefetcher,
    PendingItem,
)
from vllm_omni.distributed.ec_transfer.server import EncoderProducerMixin, EncoderWork, build_encoder_engine_args

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _mm_feature(key: str, modality: str = "image", length: int = 4) -> MultiModalFeatureSpec:
    elem = MultiModalFieldElem(data=torch.ones(1, 2), field=MultiModalBatchedField(keep_on_cpu=True))
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({"pixel_values": elem}),
        modality=modality,
        identifier=key,
        mm_position=PlaceholderRange(offset=0, length=length),
    )


def test_validate_encoder_endpoints():
    assert validate_encoder_endpoints(None) == ()
    assert validate_encoder_endpoints(["/run/e0.sock", "/run/e1.sock"]) == ("/run/e0.sock", "/run/e1.sock")
    for bad in ("/run/e.sock", [], ["relative.sock"], ["/run/e.sock", "/run/e.sock"]):
        with pytest.raises(ValueError, match="distinct absolute"):
            validate_encoder_endpoints(bad)


def test_stateful_encoder_endpoint_filters_stale_continuations_and_tracks_releases():
    ep = StatefulEncoderEndpoint.__new__(StatefulEncoderEndpoint)
    ep.lock = RLock()
    ep.closed = False
    ep.channel = Mock(slot=None)
    ep._sessions = set()
    ep.channel.call.side_effect = lambda op, units: [torch.full((1, 2), float(idx)) for _, idx, _ in units]

    # Fresh chunk 0 establishes session "s1"; stale continuation for unknown "s2" fails locally.
    out = ep.call("audio", [("s1", 0, {}), ("s2", 1, {})])
    assert torch.is_tensor(out[0])
    assert isinstance(out[1], EncoderRequestError)
    assert ep._sessions == {"s1"}
    assert ep.channel.call.call_args.args == ("audio", [("s1", 0, {})])

    # Continuation for established "s1" reaches the channel.
    out2 = ep.call("audio", [("s1", 1, {})])
    assert torch.is_tensor(out2[0])

    # Explicit release clears session tracking so subsequent continuation fails locally.
    ep.release("s1")
    assert "s1" not in ep._sessions
    out3 = ep.call("audio", [("s1", 2, {})])
    assert len(out3) == 1 and isinstance(out3[0], EncoderRequestError)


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
    gate = Event()
    started = Event()
    calls: list[tuple[str, int]] = []

    def encode_fn(modality: str, kwargs: dict):
        started.set()
        gate.wait(timeout=5)
        n = int(kwargs["pixel_values"].shape[0])
        calls.append((modality, n))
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
        # h2 was deduplicated and encoded only once.
        assert sum(count for _, count in calls) == 3
    finally:
        prefetcher.close()


def test_encoder_producer_mixin_coalescing_spans_and_engine_args():
    class DummyProducer(EncoderProducerMixin):
        def __init__(self):
            self.config = SimpleNamespace(hidden_size=4)
            self._init_encoder_producer()
            self.calls = []

        def dispatch_encoder_work(self, operation, payload):
            self.calls.append((operation, list(payload)))
            return [torch.ones(1, 4) * x for x in payload]

        def can_merge_encoder_work(self, work):
            return work.operation == "vision", set()

    producer = DummyProducer()
    w1 = EncoderWork("vision", [1, 2], spans=[])
    w2 = EncoderWork("vision", [3], spans=[])
    w3 = EncoderWork("other", [4])
    producer.pending = [w1, w2, w3]
    out = producer.embed_multimodal(duplex_slot=torch.tensor([0, 1, 2]))
    assert len(out) == 3
    assert producer.calls == [("vision", [1, 2, 3]), ("other", [4])]
    assert w1.spans and w2.spans and w1.spans == w2.spans
    assert w1.descriptor is not None and w2.descriptor is not None and w3.descriptor is not None

    args = SimpleNamespace(
        model="m",
        revision=None,
        trust_remote_code=False,
        dtype="bfloat16",
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.1,
        hf_overrides={"a": 1},
        control_fd=None,
        enforce_eager=False,
    )
    stub = Mock()
    build_encoder_engine_args(args, Mock(), model_arch="Dummy", model_stage="thinker", engine_args_cls=stub)
    kw = stub.call_args.kwargs
    assert kw["mm_encoder_only"] is True
    assert kw["enforce_eager"] is True
    assert kw["model_arch"] == "Dummy"
    assert kw["hf_overrides"] == {"a": 1}
