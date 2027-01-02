# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.higgs_audio_v2.configuration_higgs_audio_v2 import HiggsAudioV2Config
from vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_v2_talker import (
    HiggsAudioRMSNorm,
    HiggsAudioV2DecoderLayer,
    HiggsAudioV2Sampler,
    HiggsAudioV2TalkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.higgs_audio_v2.model_state import HiggsAudioV2ModelState
from vllm_omni.model_executor.models.higgs_audio_v2.pipeline import HIGGS_AUDIO_V2_PIPELINE
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_sampler import OmniSamplingOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _RoutingTestAttention(torch.nn.Module):
    def forward(self, positions, hidden_states):
        return hidden_states


class _RoutingTestFinalNorm(torch.nn.Module):
    def forward(self, hidden_states, residual):
        return hidden_states + residual


@pytest.mark.parametrize("token_ids", [[4, 4], [9, 4], [3, 4], [1, 1], [4, 1, 9, 3, 4]])
@torch.inference_mode()
def test_reuse_routing_indices_across_layers(token_ids):
    """Pure audio skips boolean indexing; BOS and mixed spans keep their experts."""
    model = object.__new__(HiggsAudioV2TalkerForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = _Config()
    layers = []
    for _ in range(2):
        layer = object.__new__(HiggsAudioV2DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.self_attn = _RoutingTestAttention()
        layer.input_layernorm = HiggsAudioRMSNorm(4)
        layer.audio_input_layernorm = HiggsAudioRMSNorm(4)
        layer.post_attention_layernorm = HiggsAudioRMSNorm(4)
        layer.audio_post_attention_layernorm = HiggsAudioRMSNorm(4)
        layer.mlp = torch.nn.Linear(4, 4, bias=False)
        layer.audio_mlp = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.constant_(layer.mlp.weight, 2)
        torch.nn.init.constant_(layer.audio_mlp.weight, 3)
        layers.append(layer)
    model.layers = torch.nn.ModuleList(layers)
    model.norm = _RoutingTestFinalNorm()
    input_ids = torch.tensor(token_ids)
    positions = torch.arange(len(token_ids))
    embeddings = torch.arange(len(token_ids) * 4, dtype=torch.float32).reshape(-1, 4)
    mask = model.audio_token_mask(input_ids)
    expected = embeddings.clone()
    for layer in model.layers:
        for selected, pre, post, mlp in (
            (~mask, layer.input_layernorm, layer.post_attention_layernorm, layer.mlp),
            (mask, layer.audio_input_layernorm, layer.audio_post_attention_layernorm, layer.audio_mlp),
        ):
            rows = expected[selected]
            rows = rows + pre(rows)
            expected[selected] = rows + mlp(post(rows))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = model(input_ids, positions, inputs_embeds=embeddings)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    nonzero_calls = sum(event.count for event in profile.key_averages() if event.key == "aten::nonzero")
    assert nonzero_calls <= (0 if mask.all() else 2)
    if (input_ids == model.config.audio_token_id).all():
        captured = model(input_ids, positions, audio_decode_embeds=embeddings)
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)


@dataclass
class _Config:
    audio_bos_token_id: int = 3
    audio_token_id: int = 4
    audio_eos_token_id: int = 5
    audio_delay_token_id: int = 9
    audio_stream_bos_id: int = 6
    audio_stream_eos_id: int = 7
    num_codebooks: int = 2
    codebook_size: int = 8


@dataclass
class _SamplerOutput:
    sampled_token_ids: torch.Tensor
    num_sampled: torch.Tensor | None = None
    num_rejected: torch.Tensor | None = None


@dataclass
class _SamplerBatch:
    req_ids: list[str]
    num_reqs: int
    num_draft_tokens: int
    logits_indices: torch.Tensor
    input_ids: torch.Tensor


@dataclass
class _CodesBatch:
    num_reqs: int
    cu_num_logits_np: np.ndarray


@dataclass
class _StateBatch:
    num_reqs: int
    req_ids: list[str]
    query_start_loc_np: np.ndarray
    input_ids: torch.Tensor
    positions: torch.Tensor


def _model() -> HiggsAudioV2TalkerForConditionalGeneration:
    return object.__new__(HiggsAudioV2TalkerForConditionalGeneration)


def test_higgs_audio_v2_registers_model_owned_mrv2_sampler(mocker) -> None:
    model = _model()
    base_sampler = mocker.Mock()

    sampler, draft_sampler = model.create_custom_sampler(base_sampler)

    assert isinstance(sampler, HiggsAudioV2Sampler)
    assert sampler.base_sampler is base_sampler
    assert sampler.model is model
    assert draft_sampler is None


def test_higgs_audio_v2_sampler_publishes_current_step_codes(mocker) -> None:
    model = _model()
    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    logits = torch.zeros(2, 8)
    model.compute_logits = mocker.Mock(return_value=logits)
    model._row_req_ids = mocker.Mock(return_value=["second", "first"])
    model._apply_audio_mode_bias = mocker.Mock()
    sampled = _SamplerOutput(
        sampled_token_ids=torch.tensor([[4], [4]]),
        num_sampled=torch.tensor([1, 1]),
        num_rejected=torch.tensor([0, 0]),
    )
    model._dispatch_audio_codes = mocker.Mock(return_value=sampled)
    current_codes = {"codes": {"audio": [torch.tensor([[1, 2]]), torch.tensor([[3, 4]])]}}
    model._current_codes_by_request = mocker.Mock(return_value=current_codes)
    base_sampler = mocker.Mock(return_value=sampled)
    batch = _SamplerBatch(
        req_ids=["second", "first", "stale"],
        num_reqs=2,
        num_draft_tokens=0,
        logits_indices=torch.tensor([0, 2]),
        input_ids=torch.tensor([3, 99, 4]),
    )

    result = HiggsAudioV2Sampler(base_sampler, model).sample_step(
        hidden,
        batch,
        req_states=object(),
        grammar_output=None,
        standard_sample=mocker.Mock(),
    )

    assert isinstance(result, OmniSamplingOutput)
    assert result.sampler_output is sampled
    assert result.multimodal_outputs is current_codes
    assert result.include_hidden_states is False
    assert result.owns_multimodal_outputs is True
    compute_args = model.compute_logits.call_args.args
    assert torch.equal(compute_args[0], hidden[batch.logits_indices])
    assert compute_args[1] is None
    model._apply_audio_mode_bias.assert_called_once_with(
        logits,
        None,
        request_ids=["second", "first"],
        row_prev_tokens=[3, 4],
    )
    dispatch_args = model._dispatch_audio_codes.call_args.args
    dispatch_kwargs = model._dispatch_audio_codes.call_args.kwargs
    assert dispatch_args[0] is sampled
    assert torch.equal(dispatch_args[1], hidden[batch.logits_indices])
    assert dispatch_args[2] is None
    assert dispatch_kwargs == {"request_ids": ["second", "first"]}


@pytest.mark.parametrize("nvidia,triton_available", [(False, True), (False, False), (True, False)])
def test_higgs_audio_v2_mrv2_sample_emits_request_keyed_codec_frame(mocker, nvidia, triton_available) -> None:
    module = "vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_v2_talker"
    mocker.patch(f"{module}.current_platform.is_cuda", return_value=nvidia)
    mocker.patch(f"{module}.HAS_TRITON", triton_available)

    class CudaLikeLogits(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    model = _model()
    model.config = _Config()
    model._audio_state_uses_request_ids = True
    model._batch_req_ids = ["request-a"]
    model._batch_query_start_loc = [0, 1]
    model._last_step_input_ids = torch.tensor([4])
    model._last_step_query_start_loc = torch.tensor([0, 1])
    model._last_logits_hidden = torch.ones(1, 2)
    logits = torch.zeros((1, 2, 8)).as_subclass(CudaLikeLogits)
    model.__dict__["audio_codebook_logits"] = lambda hidden, mask: logits
    model.__dict__["_sample_audio_codes_upstream"] = lambda logits, **_: torch.tensor([1, 2])
    sampler_output = _SamplerOutput(sampled_token_ids=torch.tensor([[4]]))

    result = model._dispatch_audio_codes(
        sampler_output,
        model._last_logits_hidden,
        None,
        request_ids=["request-a"],
    )

    assert result is sampler_output
    expected_logits = torch.zeros((1, 2, 8))
    expected_logits[0, 0, 6] = float("-inf")
    expected_logits[0, 1].fill_(float("-inf"))
    expected_logits[0, 1, 6] = 0
    torch.testing.assert_close(logits, expected_logits, atol=0, rtol=0)
    assert model._last_audio_codes.tolist() == [[1, 6]]
    assert model._audio_state["request-a"]["audio_out_ids"].tolist() == [[1], [6]]


def test_higgs_audio_v2_partial_prefill_does_not_advance_audio_state() -> None:
    model = _model()
    model.config = _Config()
    model._last_first_audio_after_bos = torch.tensor([False])
    sampler_output = _SamplerOutput(
        sampled_token_ids=torch.tensor([[4]]),
        num_sampled=torch.tensor([0]),
        num_rejected=torch.tensor([0]),
    )

    result = model._dispatch_audio_codes(
        sampler_output,
        torch.ones(1, 2),
        None,
        request_ids=["request-a"],
    )

    assert result is sampler_output
    assert model._last_audio_codes is None
    assert model._audio_state == {}


def test_higgs_audio_v2_current_codes_keep_empty_request_rows() -> None:
    model = _model()
    model._last_audio_codes = torch.tensor([[-1, -1], [3, 4]])
    batch = _CodesBatch(
        num_reqs=2,
        cu_num_logits_np=np.array([0, 1, 2]),
    )

    result = model._current_codes_by_request(batch)

    rows = result["codes"]["audio"]
    assert [row.tolist() for row in rows] == [[], [[3, 4]]]
    assert rows[0].shape == (0, 2)
    assert all(row.dtype == torch.int32 for row in rows)


def test_higgs_audio_v2_mrv2_postprocess_does_not_replay_previous_codes() -> None:
    model = _model()
    model._uses_model_state = True
    model._last_audio_codes = torch.tensor([[1, 2]])

    assert model.postprocess(torch.zeros(1, 2)) == {}


def test_higgs_audio_v2_recompute_preemption_fails_closed() -> None:
    assert HIGGS_AUDIO_V2_PIPELINE.stages[0].recompute_preemption == "fail"


def test_higgs_audio_v2_maps_flat_token_positions_to_request_ids() -> None:
    model = _model()
    model._audio_state_uses_request_ids = True
    model._batch_req_ids = ["prefill", "decode"]
    model._batch_query_start_loc = [0, 3, 4]

    assert model._audio_state_key_for_position(0) == "prefill"
    assert model._audio_state_key_for_position(2) == "prefill"
    assert model._audio_state_key_for_position(3) == "decode"


def test_higgs_audio_v2_prepare_runner_inputs_refreshes_compacted_layout() -> None:
    model = _model()
    input_ids = object()
    positions = object()

    result = model.prepare_runner_inputs(
        req_ids=["second", "first"],
        query_start_loc=[0, 1, 5],
        input_ids=input_ids,
        positions=positions,
    )

    assert result == (input_ids, positions)
    assert model._batch_req_ids == ["second", "first"]
    assert model._batch_query_start_loc == [0, 1, 5]
    assert model._audio_state_uses_request_ids is True


def test_higgs_audio_v2_model_state_forwards_authoritative_batch_layout(mocker) -> None:
    state = object.__new__(HiggsAudioV2ModelState)
    state.model = mocker.Mock()
    batch = _StateBatch(
        num_reqs=2,
        req_ids=["second", "first", "stale"],
        query_start_loc_np=np.array([0, 1, 5, 99]),
        input_ids=torch.arange(5),
        positions=torch.arange(5),
    )

    parent_prepare = mocker.patch.object(OmniModelState, "prepare_inputs", return_value={"ready": True})
    result = state.prepare_inputs(batch, req_states=object())

    assert result == {"ready": True}
    parent_prepare.assert_called_once()
    state.model.prepare_runner_inputs.assert_called_once()
    kwargs = state.model.prepare_runner_inputs.call_args.kwargs
    assert kwargs["req_ids"] == ["second", "first"]
    assert kwargs["query_start_loc"].tolist() == [0, 1, 5]
    assert kwargs["input_ids"] is batch.input_ids
    assert kwargs["positions"] is batch.positions


def test_higgs_audio_v2_model_state_forwards_request_cleanup(mocker) -> None:
    state = object.__new__(HiggsAudioV2ModelState)
    state.model = mocker.Mock()

    parent_cleanup = mocker.patch.object(OmniModelState, "on_requests_finished")
    state.on_requests_finished({"finished"})

    parent_cleanup.assert_called_once_with({"finished"})
    state.model.on_requests_finished.assert_called_once_with({"finished"})


def test_higgs_audio_v2_releases_request_keyed_audio_history() -> None:
    model = _model()
    model._audio_state = {"finished": {"audio_out_ids": object()}, "live": {}}
    model._slot_output_len = {"finished": 7, "live": 2}

    model.on_requests_finished({"finished"})

    assert model._audio_state == {"live": {}}
    assert model._slot_output_len == {"live": 2}


@pytest.mark.parametrize("field", ["audio_stream_bos_id", "audio_stream_eos_id"])
@pytest.mark.parametrize("token_id", [-1, 1026, 1027])
def test_higgs_audio_v2_rejects_out_of_range_stream_tokens(field, token_id):
    with pytest.raises(ValueError, match=field):
        HiggsAudioV2Config(codebook_size=1026, **{field: token_id})


def test_higgs_audio_v2_stream_token_config_round_trip():
    config = HiggsAudioV2Config()
    restored = HiggsAudioV2Config.from_dict(config.to_dict())
    assert (restored.audio_stream_bos_id, restored.audio_stream_eos_id) == (1024, 1025)
    boundary = HiggsAudioV2Config(codebook_size=8, audio_stream_bos_id=0, audio_stream_eos_id=7)
    assert (boundary.audio_stream_bos_id, boundary.audio_stream_eos_id) == (0, 7)


def test_device_bias_tracks_request_order_and_reuse():
    model = _model()
    model.config = _Config()
    model._audio_state = {
        "end": {"device_delay": torch.tensor([1, 0], dtype=torch.int32)},
        "live": {"device_delay": torch.tensor([1, 1], dtype=torch.int32)},
    }
    keys = ["text", "live", "end", "new"]
    logits = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    expected = torch.full_like(logits, -torch.inf)
    expected[0] = logits[0]
    expected[1, 4] = logits[1, 4]
    expected[2, 5] = logits[2, 5]
    expected[3, 4] = logits[3, 4]
    model._bias_device_audio(logits, torch.tensor([2, 4, 4, 3]), keys)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    assert model._last_first_audio_after_bos.tolist() == [False, False, False, True]
    model.on_requests_finished(["end", "absent"])
    assert model._device_delays(["end", "live"], logits.device).tolist() == [[0, -1], [1, 1]]


def test_dense_publication_preserves_multirow_boundaries():
    model = _model()
    model._all_rows_have_codes = True
    model._last_audio_codes = torch.arange(6).reshape(3, 2)
    batch = _CodesBatch(num_reqs=3, cu_num_logits_np=np.array([0, 2, 2, 3]))
    rows = model._current_codes_by_request(batch)["codes"]["audio"]
    assert [r.tolist() for r in rows] == [[[0, 1], [2, 3]], [], [[4, 5]]]


@pytest.mark.parametrize(
    ("flags", "enabled"),
    [
        ({}, False),
        ({"forward_returns_tensor": True}, True),
        ({"mrv2_forward_returns_tensor": True}, True),
        ({"forward_returns_tensor": False, "mrv2_forward_returns_tensor": True}, False),
        ({"forward_returns_tensor": True, "mrv2_forward_returns_tensor": False}, True),
    ],
)
def test_audio_decode_graph_uses_runner_tensor_capability(mocker, flags, enabled):
    from vllm_omni.worker.omni_model_runner import _needs_capture_tensor_unwrap

    model = _model()
    model.config = mocker.Mock(hidden_size=2)
    for name, value in flags.items():
        setattr(model, name, value)
    config = mocker.Mock()
    config.scheduler_config.max_num_seqs = 4
    mocker.patch.object(OmniModelState, "__init__", return_value=None)
    mocker.patch.object(OmniModelState, "dtype", torch.float32, create=True)

    state = HiggsAudioV2ModelState(config, model, None, torch.device("cpu"))
    assert _needs_capture_tensor_unwrap(model) is not enabled
    assert (state._audio_buffer is not None) is enabled


def test_audio_decode_graph_requires_live_audio_feedback(mocker):
    state = object.__new__(HiggsAudioV2ModelState)
    state._audio_buffer = torch.ones(4, 2)
    state.model = mocker.Mock(config=_Config())
    history = state.model._audio_state = {"b": {"audio_out_ids": torch.tensor([[1, 2], [3, 4]])}}
    batch = mocker.Mock(has_prefill=False, req_ids=["b", "a"], idx_mapping_np=np.array([2, 0]))
    requests = mocker.Mock(last_sampled_tokens=torch.tensor([[4], [1], [4]]))
    assert not state.can_replay_decode(batch, requests)
    history["a"] = {"audio_out_ids": torch.tensor([[5], [6]])}
    assert state.can_replay_decode(batch, requests)
    batch.has_prefill = True
    assert not state.can_replay_decode(batch, requests)
    batch.has_prefill = False
    for token in (1, 3, 5, 9):
        requests.last_sampled_tokens[2] = token
        assert not state.can_replay_decode(batch, requests)
    requests.last_sampled_tokens[2] = 4
    state._audio_buffer = None
    assert not state.can_replay_decode(batch, requests)


def test_audio_decode_graph_reuses_capture_storage_after_compaction(mocker):
    state = object.__new__(HiggsAudioV2ModelState)
    state._audio_buffer = torch.ones(4, 2)
    state.model = mocker.Mock()
    state.model._audio_state = {
        "a": {"audio_out_ids": torch.tensor([[5], [6]])},
        "b": {"audio_out_ids": torch.tensor([[1, 2], [3, 4]])},
    }
    state.model.embed_audio_codes = lambda codes: codes.T.float()
    mocker.patch.object(OmniModelState, "prepare_dummy_inputs", side_effect=lambda *_: {})
    assert "audio_decode_embeds" not in state.prepare_dummy_inputs(2, 4)
    captured = state.prepare_dummy_inputs(4, 4)["audio_decode_embeds"]
    batch = mocker.Mock(req_ids=["b", "a"], num_reqs=2, num_tokens_after_padding=4)
    state.stage_decode_feedback(batch)
    assert captured.tolist() == [[2, 4], [5, 6], [0, 0], [0, 0]]
    batch.req_ids = ["a"]
    batch.num_reqs = 1
    state.stage_decode_feedback(batch)
    assert captured.tolist() == [[5, 6], [0, 0], [0, 0], [0, 0]]


@pytest.mark.parametrize("has_history", [False, True])
def test_audio_decode_runner_dispatch_and_feedback(mocker, has_history):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    state = object.__new__(HiggsAudioV2ModelState)
    state.model = mocker.Mock(config=_Config())
    state.model._audio_state = {"a": {"audio_out_ids": torch.tensor([[5], [6]])}} if has_history else {}
    state.model.embed_audio_codes = lambda codes: codes.T.float()
    captured = state._audio_buffer = torch.zeros(1, 2)
    batch = mocker.Mock(
        has_prefill=False,
        req_ids=["a"],
        idx_mapping_np=np.array([0]),
        num_reqs=1,
        num_tokens=1,
        num_tokens_after_padding=1,
    )
    runner = mocker.MagicMock(is_encoder_decoder=False, lora_config=None, _exclude_full_graph=False, _kstep_frames=0)
    runner.model_state.can_replay_decode = state.can_replay_decode
    runner.model_state.stage_decode_feedback = state.stage_decode_feedback
    runner.req_states.last_sampled_tokens = torch.tensor([[4]])
    runner.gather_batch_req_state.return_value = (batch, 1)
    runner._adjust_dispatch_token_count.return_value = (1, 1)
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"a": 1}
    scheduled.total_num_scheduled_tokens = 1

    class StopStepError(Exception):
        pass

    def dispatch(*, use_eager, **kwargs):
        assert use_eager is not has_history
        if use_eager:
            raise StopStepError
        return BatchExecutionDescriptor(CUDAGraphMode.FULL, 1, 1), None

    runner._dispatch_batch_descriptor.side_effect = dispatch
    runner.prepare_inputs.return_value = batch
    runner.prepare_attn.return_value = ({}, {})
    runner._prepare_mm_inputs.return_value = (None, None, None)
    runner.model_state.prepare_inputs.return_value = {}
    runner._full_graph_step_output.return_value = None
    mocker.patch("vllm_omni.worker.omni_model_runner.build_slot_mappings_by_layer", return_value={})

    def replay(desc):
        assert captured.tolist() == [[5, 6]]
        raise StopStepError

    runner.cudagraph_manager.run_fullgraph.side_effect = replay
    with pytest.raises(StopStepError):
        OmniGPUModelRunner.execute_model(runner, scheduled)
    assert runner.cudagraph_manager.run_fullgraph.call_count == int(has_history)
