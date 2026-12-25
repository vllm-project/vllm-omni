# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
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
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.prefetch import ExternalMMFeaturePrefetcher
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.worker.model_states.external_encoder import ExternalEncoderModelState

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _image(key):
    pixels = MultiModalFieldElem(data=torch.ones(1), field=MultiModalBatchedField(keep_on_cpu=True))
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({"pixel_values": pixels}),
        modality="image",
        identifier=key,
        mm_position=PlaceholderRange(offset=0, length=1),
    )


def _batch(*req_ids):
    n = len(req_ids)
    batch = InputBatch.make_dummy(n, n, InputBuffers(n, n, torch.device("cpu")), is_padding=False)
    batch.req_ids = list(req_ids)
    batch.has_prefill = True
    batch.prefill_len_np[:] = 1
    return batch


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setattr("vllm.v1.worker.gpu.mm.encoder_runner.PIN_MEMORY", False)
    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.thinker = Mock(uses_encoder_engine=True)
    model._minicpmo45_duplex_data_plane_helper = Mock()
    model.embed_input_ids = Mock(side_effect=lambda ids, **_: torch.zeros(len(ids), 2))
    state = ExternalEncoderModelState.__new__(ExternalEncoderModelState)
    state.model = model
    state.device = torch.device("cpu")
    state.encoder_cache = EncoderCache()
    state.encoder_runner = EncoderRunner(model, 8, 2, state.encoder_cache, torch.float32, state.device)
    state.supports_mm_inputs = True
    state.mm_pruner = state.prompt_embeds_state = None
    state.has_preprocess = False
    return state


def test_chat_encoder_error_is_scoped_to_missing_media_and_next_request_can_recover(state):
    cache = state.encoder_cache
    cache.add_request("chat", [_image("x")])
    cache.add_request("shared", [replace(_image("x"), data=None)])
    cache.add_request("text", [])
    cache.add_request("cached", [_image("y")])
    cache.encoder_outputs["y"] = torch.full((1, 2), 2.0)
    rpc = state.model._duplex_data_plane_helper().multimodal_embeddings
    rpc.side_effect = [EncoderRequestError("encoder offline"), [torch.ones(1, 2)]]
    batch = _batch("chat", "text", "cached", "shared")
    state.prepare_inputs_embeds({"chat": [0]}, batch, None)
    state.run_preprocess(batch, {})
    mask, reasons = state.get_request_errors()
    assert mask.tolist() == [True, False, False, True]
    assert reasons == {"chat": "encoder offline", "shared": "encoder offline"}
    assert batch.num_scheduled_tokens.tolist() == [1, 1, 1, 1]
    assert set(cache.encoder_outputs) == {"y"}
    assert state._missing_cache_keys == {"x"}
    assert state.model.embed_input_ids.call_args.kwargs["is_multimodal"].tolist() == [False, False, True, False]
    assert state.gather_mm_embeddings(batch)[1].tolist() == [False, False, True, False]

    cache.add_request("retry", [_image("x")])
    retry = _batch("retry")
    state.prepare_inputs_embeds({}, retry, None)
    state.run_preprocess(retry, {})
    assert state.get_request_errors() is None
    assert state._missing_cache_keys is None
    torch.testing.assert_close(cache.encoder_outputs["x"], torch.ones(1, 2))
    assert rpc.call_count == 2

    # Once recovered, steady-state prefill steps skip missing-feature scans.
    state._missing_features = Mock(side_effect=AssertionError("unexpected scan"))
    state.prepare_inputs_embeds({}, _batch("text"), None)


@pytest.mark.parametrize("action", ["evict", "reset", "retry"])
def test_failed_media_stops_scanning_after_last_owner_and_tracks_scheduler_eviction(state, action):
    cache = state.encoder_cache
    cache.add_request("failed", [_image("x")])
    cache.add_request("shared", [replace(_image("x"), data=None)])
    cache.add_request("text", [])
    rpc = state.model._duplex_data_plane_helper().multimodal_embeddings
    rpc.side_effect = [EncoderRequestError("offline"), [torch.ones(1, 2)]]
    state.prepare_inputs_embeds({"failed": [0]}, _batch("failed"), None)

    step = SchedulerOutput.make_empty()
    step.finished_req_ids = {"failed"}
    state.get_request_lifecycle(step)
    cache.remove_request("failed")
    state.prepare_inputs_embeds({}, _batch("shared"), None)
    assert state._encoder_errors == {0: "Missing encoder input after an earlier failure"}

    step = SchedulerOutput.make_empty()
    if action == "reset":
        step.preempted_req_ids = {"shared"}
    else:
        step.finished_req_ids = {"shared"}
    state.get_request_lifecycle(step)
    cache.remove_request("shared")
    scan = state._missing_features
    state._missing_features = Mock(side_effect=AssertionError("unexpected scan"))
    state.prepare_inputs_embeds({}, _batch("text"), None)
    step = SchedulerOutput.make_empty()
    if action != "retry":
        if action == "evict":
            step.free_encoder_mm_hashes = ["x"]
        else:
            step.encoder_cache_epoch += 1
        state.get_request_lifecycle(step)
        assert state._missing_cache_keys is None
        return

    state._missing_features = scan
    retry = Mock(spec=NewRequestData, req_id="retry", mm_features=[_image("x")])
    step.scheduled_new_reqs = [retry]
    state.get_request_lifecycle(step)
    cache.add_request(retry.req_id, retry.mm_features)
    state.prepare_inputs_embeds({}, _batch("retry"), None)
    torch.testing.assert_close(cache.encoder_outputs["x"], torch.ones(1, 2))
    assert state._missing_cache_keys is None
    assert rpc.call_count == 2


def test_unexpected_model_error_is_not_suppressed(state):
    state.encoder_cache.add_request("chat", [_image("x")])
    state.model._duplex_data_plane_helper().multimodal_embeddings.side_effect = RuntimeError("unexpected")
    with pytest.raises(RuntimeError, match="unexpected"):
        state.prepare_inputs_embeds({"chat": [0]}, _batch("chat"), None)


def test_rejected_chat_batch_is_split_but_transport_failure_is_not_retried(state):
    from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError

    rpc = state.model._duplex_data_plane_helper().multimodal_embeddings
    rpc.side_effect = [
        EncoderBatchRejectedError("bad batch"),
        EncoderBatchRejectedError("bad image"),
        [torch.ones(1, 2)],
        EncoderRequestError("timeout"),
    ]
    cache = state.encoder_cache
    for name in ("bad", "good", "other"):
        cache.add_request(name, [_image(name)])
    batch = _batch("bad", "good")
    state.prepare_inputs_embeds({"bad": [0], "good": [0]}, batch, None)
    state.run_preprocess(batch, {})
    assert state.get_request_errors()[0].tolist() == [True, False]
    assert state.get_request_errors()[1] == {"bad": "bad image"}
    assert set(cache.encoder_outputs) == {"good"}
    assert rpc.call_count == 3

    batch = _batch("bad", "other")
    state.prepare_inputs_embeds({"bad": [0], "other": [0]}, batch, None)
    state.run_preprocess(batch, {})
    assert state.get_request_errors()[0].tolist() == [True, True]
    assert rpc.call_count == 4


def test_chat_failure_preserves_duplex_errors_and_skips_future_media(state, monkeypatch):
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState

    def preprocess(self, input_batch, model_inputs):
        self._preprocess_error = (torch.tensor([False, True, False]), {"duplex": "audio failed"})

    monkeypatch.setattr(OmniModelState, "run_preprocess", preprocess)
    cache = state.encoder_cache
    cache.add_request("chat", [_image("x")])
    cache.add_request("duplex", [])
    cache.add_request("future", [replace(_image("x"), mm_position=PlaceholderRange(offset=4, length=1))])
    rpc = state.model._duplex_data_plane_helper().multimodal_embeddings
    rpc.side_effect = EncoderRequestError("image failed")
    batch = _batch("chat", "duplex", "future")
    state.prepare_inputs_embeds({"chat": [0]}, batch, None)
    state.run_preprocess(batch, {})
    mask, reasons = state.get_request_errors()
    assert mask.tolist() == [True, True, False]
    assert reasons == {"chat": "image failed", "duplex": "audio failed"}
    rpc.assert_called_once()


def test_split_retry_reports_transport_failure_to_shared_media_and_stops(state):
    from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError

    rpc = state.model._duplex_data_plane_helper().multimodal_embeddings
    rpc.side_effect = [EncoderBatchRejectedError("batch"), [torch.ones(1, 2)], EncoderRequestError("timeout")]
    for name in ("good", "slow", "later"):
        state.encoder_cache.add_request(name, [_image(name)])
    state.encoder_cache.add_request("shared", [replace(_image("slow"), data=None)])
    batch = _batch("good", "slow", "shared", "later")
    state.prepare_inputs_embeds({"good": [0], "slow": [0], "later": [0]}, batch, None)
    state.run_preprocess(batch, {})
    assert state.get_request_errors()[1] == {"slow": "timeout", "shared": "timeout", "later": "batch"}
    assert rpc.call_count == 3


def test_earlier_failed_shared_media_keeps_its_reason_when_unrelated_batch_fails(state):
    rpc = state.model._duplex_data_plane_helper().multimodal_embeddings
    rpc.side_effect = [EncoderRequestError("first failure"), EncoderRequestError("unrelated failure")]
    state.encoder_cache.add_request("first", [_image("old")])
    state.encoder_cache.add_request("old_shared", [replace(_image("old"), data=None)])
    state.prepare_inputs_embeds({"first": [0]}, _batch("first"), None)

    state.encoder_cache.add_request("new", [_image("fresh")])
    batch = _batch("old_shared", "new")
    state.prepare_inputs_embeds({"new": [0]}, batch, None)
    state.run_preprocess(batch, {})
    assert state.get_request_errors()[1] == {
        "old_shared": "Missing encoder input after an earlier failure",
        "new": "unrelated failure",
    }


def test_external_encoder_model_state_claims_prefetch_aligns_sync_tokens_and_closes(state):
    cache = state.encoder_cache
    prefetched_img = replace(_image("prefetched"), mm_position=PlaceholderRange(offset=0, length=6))
    sync_img = replace(_image("sync"), mm_position=PlaceholderRange(offset=6, length=10))
    cache.add_request("r1", [prefetched_img, sync_img])

    claimed_tensor = torch.full((6, 2), 3.0)
    packed = torch.arange(32, dtype=torch.float32).view(16, 2)
    sync_view = packed.split([10, 6])[0]
    calls = []
    client = Mock()
    client.prefetcher = Mock()

    def fake_claim(inputs, enc_cache):
        assert inputs == {"r1": [0, 1]}
        enc_cache.encoder_outputs["prefetched"] = claimed_tensor

    client.prefetcher.claim_scheduled.side_effect = fake_claim

    def fake_encode(modality, kwargs, *, num_tokens=None):
        calls.append((modality, kwargs["pixel_values"].device.type, num_tokens))
        return [sync_view]

    client.encode_mm_inputs.side_effect = fake_encode
    state._external_encoder_client = client
    state.model.external_encoder_client = client

    state.prepare_inputs_embeds({"r1": [0, 1]}, _batch("r1"), None)
    # Only the unclaimed "sync" feature runs synchronously, preserves its exact length (10),
    # and detaches from the larger packed storage before entering EncoderCache.
    assert calls == [("image", "cpu", 10)]
    torch.testing.assert_close(cache.encoder_outputs["prefetched"], claimed_tensor)
    cached_sync = cache.encoder_outputs["sync"]
    torch.testing.assert_close(cached_sync, sync_view)
    assert cached_sync.untyped_storage().nbytes() == cached_sync.nbytes
    assert cached_sync.untyped_storage().data_ptr() != packed.untyped_storage().data_ptr()

    client.prefetcher.discard_hashes.assert_called_once_with(["sync"])
    client.prefetcher.discard_hashes.reset_mock()
    hit_features = [_image("h_hit")]
    step = SchedulerOutput.make_empty()
    step.finished_req_ids = {"cancelled"}
    step.free_encoder_mm_hashes = ["prefetched"]
    step.scheduled_new_reqs = [
        Mock(spec=NewRequestData, req_id="r_hit", mm_features=hit_features, num_computed_tokens=4),
        Mock(spec=NewRequestData, req_id="r_miss", mm_features=[_image("h_miss")], num_computed_tokens=0),
    ]
    state.get_request_lifecycle(step)
    client.prefetcher.discard_hashes.assert_called_once_with(["prefetched"])
    client.prefetcher.finish_requests.assert_called_once_with({"cancelled"})
    client.prefetcher.release_request_features.assert_called_once_with("r_hit", hit_features, 4)

    step2 = SchedulerOutput.make_empty()
    step2.encoder_cache_epoch = state._encoder_cache_epoch + 1
    state.get_request_lifecycle(step2)
    client.prefetcher.clear.assert_called_once()

    state.close()
    client.close.assert_called_once()
    assert state.external_encoder_client is None
    assert state.model.external_encoder_client is None


@pytest.mark.parametrize("model_owned", [False, True], ids=["stateless", "minicpmo"])
def test_later_rpc_failure_preserves_successful_shared_media(state, model_owned):
    cache = state.encoder_cache
    audio = replace(_image("a"), modality="audio")
    cache.add_request("image", [_image("i")])
    cache.add_request("audio", [audio])
    cache.add_request("shared", [replace(audio, data=None)])
    if model_owned:
        encode = state.model._duplex_data_plane_helper().multimodal_embeddings
    else:
        state._external_encoder_client = Mock(prefetcher=None)
        encode = state._external_encoder_client.encode_mm_inputs
    encode.side_effect = [[torch.ones(1, 2)], EncoderRequestError("image timeout")]

    batch = _batch("image", "audio", "shared")
    state.prepare_inputs_embeds({"image": [0], "audio": [0]}, batch, None)
    state.run_preprocess(batch, {})
    mask, reasons = state.get_request_errors()
    assert mask.tolist() == [True, False, False]
    assert reasons == {"image": "image timeout"}
    assert encode.call_count == 2
    if not model_owned:
        assert [call.args[0] for call in encode.call_args_list] == ["audio", "image"]
    torch.testing.assert_close(cache.encoder_outputs["a"], torch.ones(1, 2))
    assert state._missing_cache_keys == {"i"}


@pytest.mark.parametrize("prefetch", [False, True])
def test_embedding_clone_oom_is_request_local(state, monkeypatch, prefetch, request):
    class UncopyableView(torch.Tensor):
        def clone(self, *args, **kwargs):
            raise torch.OutOfMemoryError("out of memory")

    image = _image("i")
    state.encoder_cache.add_request("image", [image])
    state.encoder_cache.add_request("text", [])
    packed = torch.ones(2, 2)
    view = packed[:1].as_subclass(UncopyableView)
    client = state._external_encoder_client = Mock(prefetcher=None)
    client.encode_mm_inputs.return_value = [view]
    if prefetch:
        monkeypatch.setattr(torch, "Stream", lambda **_: MagicMock())
        client.prefetcher = ExternalMMFeaturePrefetcher(lambda *_: [view], "cpu", max_tokens_per_batch=1)
        request.addfinalizer(client.prefetcher.close)
        client.prefetcher.prefetch_request(Mock(request_id="image", mm_features=[image]))
        client.prefetcher._executor.submit(lambda: None).result(timeout=5)
        client.encode_mm_inputs.return_value = [torch.ones(1, 2)]

    batch = _batch("image", "text")
    state.prepare_inputs_embeds({"image": [0]}, batch, None)
    state.run_preprocess(batch, {})
    client.encode_mm_inputs.assert_called_once()
    if prefetch:
        assert state.get_request_errors() is None
        assert set(state.encoder_cache.encoder_outputs) == {"i"}
        assert not client.prefetcher._entries
        assert client.prefetcher._retained_tokens == 0
    else:
        mask, reasons = state.get_request_errors()
        assert mask.tolist() == [True, False]
        assert "Failed to copy" in reasons["image"]
        assert not state.encoder_cache.encoder_outputs


def test_stateless_sync_counts_interleaved_embeddings(state):
    client = Mock(prefetcher=None)
    client.encode_mm_inputs.side_effect = [[torch.ones(4, 2)], [torch.ones(6, 2)]]
    state._external_encoder_client = client
    positions = torch.arange(12)
    features = [
        replace(_image(modality), modality=modality, mm_position=PlaceholderRange(0, 12, is_embed=mask))
        for modality, mask in [("video", positions % 2 == 0), ("audio", (positions % 2 == 1) & (positions < 8))]
    ]
    state.encoder_cache.add_request("av", features)
    state.execute_mm_encoder({"av": [0, 1]})
    assert [(call.args[0], call.kwargs["num_tokens"]) for call in client.encode_mm_inputs.call_args_list] == [
        ("audio", 4),
        ("video", 6),
    ]
    assert state.encoder_cache.encoder_outputs["video"].shape == (6, 2)


@pytest.mark.parametrize("shape", [(2, 2), (1, 1, 2)])
def test_stateless_invalid_embedding_is_request_local(state, shape):
    client = Mock(prefetcher=None)
    client.encode_mm_inputs.return_value = [torch.ones(shape)]
    state._external_encoder_client = client
    state.encoder_cache.add_request("image", [_image("bad")])
    state.encoder_cache.add_request("text", [])
    batch = _batch("image", "text")
    state.prepare_inputs_embeds({"image": [0]}, batch, None)
    state.run_preprocess(batch, {})
    mask, reasons = state.get_request_errors()
    assert mask.tolist() == [True, False]
    assert "embedding" in reasons["image"]
    assert not state.encoder_cache.encoder_outputs


def test_split_retry_preserves_cached_modality_without_recording_stale_error(state):
    from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError

    cache = state.encoder_cache
    audio = replace(_image("a1"), modality="audio", mm_position=PlaceholderRange(offset=0, length=1))
    img_bad = replace(_image("i1"), mm_position=PlaceholderRange(offset=1, length=1))
    img_ok = _image("i2")
    cache.add_request("mixed", [audio, img_bad])
    cache.add_request("shared_audio", [replace(audio, data=None)])
    cache.add_request("good_img", [img_ok])

    client = Mock(prefetcher=None)
    client.encode_mm_inputs.side_effect = [
        # Initial batch: audio succeeds, batched images rejected.
        [torch.ones(1, 2)],
        EncoderBatchRejectedError("bad image batch"),
        # Split retry for "mixed": audio is already cached, only image runs and fails.
        EncoderBatchRejectedError("bad i1"),
        # Split retry for "good_img": succeeds.
        [torch.full((1, 2), 2.0)],
    ]
    state._external_encoder_client = client

    batch = _batch("mixed", "shared_audio", "good_img")
    batch.prefill_len_np[0] = 2
    batch.num_scheduled_tokens[0] = 2
    state.prepare_inputs_embeds({"mixed": [0, 1], "good_img": [0]}, batch, None)
    state.run_preprocess(batch, {})
    mask, reasons = state.get_request_errors()
    assert mask.tolist() == [True, False, False]
    assert reasons == {"mixed": "bad i1"}
    assert set(cache.encoder_outputs) == {"a1", "i2"}
    assert state._missing_cache_keys == {"i1"}


def test_sync_uses_only_scheduled_features_and_preserves_prompt_embeds(state, monkeypatch):
    class LookupOnlyCache(dict):
        def __iter__(self):
            raise AssertionError("unrelated cache entries must not be scanned")

    cache = state.encoder_cache
    cache.encoder_outputs = LookupOnlyCache(resident=torch.ones(1, 2))
    client = Mock(prefetcher=None)
    client.encode_mm_inputs.return_value = [torch.ones(3, 2)]
    state._external_encoder_client = client
    monkeypatch.setattr("vllm.v1.worker.gpu.mm.encoder_runner.async_tensor_h2d", lambda t, device: t)
    prompt = torch.zeros(1, 2)
    data = MultiModalKwargsItem({"embedding": MultiModalFieldElem(data=prompt, field=MultiModalBatchedField())})
    features = [
        _image("resident"),
        replace(_image("prompt"), modality="prompt_embeds", data=data),
        replace(_image("new"), data=None),
        replace(_image("new"), mm_position=PlaceholderRange(0, 3)),
    ]
    cache.add_request("mixed", features)
    state.execute_mm_encoder({"mixed": [0, 1, 2, 3]})
    assert client.encode_mm_inputs.call_args.kwargs["num_tokens"] == 3
    assert cache.encoder_outputs["prompt"] is prompt
    assert cache.encoder_outputs["new"].shape == (3, 2)


def test_stateless_sync_aligns_token_counts_per_emitted_feature_with_reused_uuid(state):
    cache = state.encoder_cache
    first = replace(_image("reused"), mm_position=PlaceholderRange(offset=0, length=4))
    second_shared_none = replace(_image("reused"), data=None, mm_position=PlaceholderRange(offset=0, length=8))
    cache.add_request("r1", [first])
    cache.add_request("r2", [second_shared_none])

    calls = []
    client = Mock(prefetcher=None)

    def fake_encode(modality, kwargs, *, num_tokens=None):
        calls.append((modality, num_tokens))
        return [torch.ones(num_tokens, 2)]

    client.encode_mm_inputs.side_effect = fake_encode
    state._external_encoder_client = client

    state.execute_mm_encoder({"r1": [0], "r2": [0]})
    assert calls == [("image", 4)]
    assert cache.encoder_outputs["reused"].shape == (4, 2)


def test_rejected_singleton_does_not_split_unrelated_modality(state):
    from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError

    cache = state.encoder_cache
    cache.add_request("bad", [replace(_image("a"), modality="audio")])
    for name in ("one", "two"):
        cache.add_request(name, [_image(name)])
    client = state._external_encoder_client = Mock(prefetcher=None)
    calls = []

    def encode(modality, kwargs, *, num_tokens):
        calls.append((modality, num_tokens))
        if modality == "audio":
            raise EncoderBatchRejectedError("bad audio")
        return [torch.ones(1, 2)] * num_tokens

    client.encode_mm_inputs.side_effect = encode
    batch = _batch("bad", "one", "two")
    state.prepare_inputs_embeds({rid: [0] for rid in batch.req_ids}, batch, None)
    state.run_preprocess(batch, {})
    assert calls == [("audio", 1), ("image", 2)]
    assert state.get_request_errors()[1] == {"bad": "bad audio"}
    assert set(cache.encoder_outputs) == {"one", "two"}


def test_single_request_rejected_batch_splits_per_feature(state):
    from vllm_omni.distributed.ec_transfer.errors import EncoderBatchRejectedError

    cache = state.encoder_cache
    img_ok = replace(_image("ok_img"), mm_position=PlaceholderRange(offset=0, length=2))
    img_bad = replace(_image("bad_img"), mm_position=PlaceholderRange(offset=2, length=2))
    cache.add_request("single", [img_ok, img_bad])

    client = Mock(prefetcher=None)
    client.encode_mm_inputs.side_effect = [
        EncoderBatchRejectedError("combined batch exceeds budget"),
        [torch.full((2, 2), 3.0)],
        EncoderBatchRejectedError("bad_img invalid"),
    ]
    state._external_encoder_client = client

    batch = _batch("single")
    batch.prefill_len_np[0] = 4
    batch.num_scheduled_tokens[0] = 4
    state.prepare_inputs_embeds({"single": [0, 1]}, batch, None)
    state.run_preprocess(batch, {})
    mask, reasons = state.get_request_errors()
    assert mask.tolist() == [True]
    assert reasons == {"single": "bad_img invalid"}
    assert set(cache.encoder_outputs) == {"ok_img"}
    assert state._missing_cache_keys == {"bad_img"}
    assert client.encode_mm_inputs.call_count == 3
