# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from unittest.mock import Mock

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
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.worker_v2.model_states.external_encoder import ExternalEncoderModelState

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
    from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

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


def test_external_encoder_model_state_claims_prefetch_and_uses_cpu_encode_hook(state):
    cache = state.encoder_cache
    cache.add_request("r1", [_image("prefetched"), _image("sync")])
    claimed_tensor = torch.full((1, 2), 3.0)
    sync_tensor = torch.full((1, 2), 5.0)
    prefetcher = Mock()

    def fake_claim(inputs, enc_cache):
        assert inputs == {"r1": [0, 1]}
        enc_cache.encoder_outputs["prefetched"] = claimed_tensor

    prefetcher.claim_scheduled.side_effect = fake_claim
    state.model.external_encoder_prefetcher = prefetcher
    encode_calls = []

    def fake_encode_external(modality, kwargs):
        encode_calls.append((modality, kwargs["pixel_values"].device.type))
        return [sync_tensor]

    state.model.encode_external_mm_inputs = fake_encode_external
    state.prepare_inputs_embeds({"r1": [0, 1]}, _batch("r1"), None)
    assert encode_calls == [("image", "cpu")]
    torch.testing.assert_close(cache.encoder_outputs["prefetched"], claimed_tensor)
    torch.testing.assert_close(cache.encoder_outputs["sync"], sync_tensor)

    step = SchedulerOutput.make_empty()
    step.free_encoder_mm_hashes = ["prefetched"]
    state.get_request_lifecycle(step)
    prefetcher.discard_hashes.assert_called_once_with(["prefetched"])

    step2 = SchedulerOutput.make_empty()
    step2.encoder_cache_epoch = state._encoder_cache_epoch + 1
    state.get_request_lifecycle(step2)
    prefetcher.clear.assert_called_once()


def test_external_encoder_model_state_forwards_num_tokens_and_closes_owned_client(state):
    cache = state.encoder_cache
    img_a = replace(_image("a"), mm_position=PlaceholderRange(offset=0, length=6))
    img_b = replace(_image("b"), mm_position=PlaceholderRange(offset=6, length=10))
    cache.add_request("r1", [img_a, img_b])

    calls = []
    client = Mock()
    client.prefetcher = Mock()
    client.prefetcher.claim_scheduled.side_effect = lambda inputs, enc_cache: None

    def fake_encode(modality, kwargs, *, num_tokens=None):
        calls.append((modality, kwargs["pixel_values"].device.type, num_tokens))
        return [torch.full((1, 2), 4.0), torch.full((1, 2), 6.0)]

    client.encode_mm_inputs.side_effect = fake_encode
    state._external_encoder_client = client

    state.prepare_inputs_embeds({"r1": [0, 1]}, _batch("r1"), None)
    assert calls == [("image", "cpu", 16)]
    torch.testing.assert_close(cache.encoder_outputs["a"], torch.full((1, 2), 4.0))
    torch.testing.assert_close(cache.encoder_outputs["b"], torch.full((1, 2), 6.0))

    state.close()
    client.close.assert_called_once()
    assert state.external_encoder_client is None
