# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AR detachment keeps the native request alive until audio or cancellation."""

import gc
import weakref

import pytest
import torch
from transformers import PretrainedConfig
from vllm import SamplingParams
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.model_executor.models.yue2.runtime import (
    Yue2ForCausalLM,
    Yue2ModelRunnerOutput,
    Yue2SchedulerBase,
)
from vllm_omni.model_executor.models.yue2.yue2 import (
    MUSIC_END,
    _RequestState,
    _RowConstants,
    _SynthesisJob,
    _SynthesisQueue,
)
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_v2_initializes_the_existing_acoustic_runtime(mocker):
    config = mocker.Mock(
        spec=VllmConfig,
        parallel_config=mocker.Mock(spec=ParallelConfig, tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=mocker.Mock(spec=SchedulerConfig, async_scheduling=False),
        model_config=mocker.Mock(spec=ModelConfig, use_v2_model_runner=True, hf_config=PretrainedConfig()),
        cache_config=mocker.Mock(spec=CacheConfig, enable_prefix_caching=False),
        speculative_config=None,
        kv_transfer_config=None,
    )
    initialize = mocker.patch(
        "vllm_omni.model_executor.models.yue2.runtime.Yue2Backbone.__init__", autospec=True, return_value=None
    )
    model = Yue2ForCausalLM(vllm_config=config)
    initialize.assert_called_once_with(model, vllm_config=config, prefix="")
    assert model.acoustic_started == []


def test_speculative_decoding_is_rejected_before_backbone_initialization(mocker):
    config = mocker.Mock(
        spec=VllmConfig,
        parallel_config=mocker.Mock(spec=ParallelConfig, tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=mocker.Mock(spec=SchedulerConfig, async_scheduling=False),
        model_config=mocker.Mock(spec=ModelConfig, use_v2_model_runner=True),
        speculative_config=object(),
    )
    initialize = mocker.patch("vllm_omni.model_executor.models.yue2.runtime.Yue2Backbone.__init__", return_value=None)
    with pytest.raises(ValueError, match="YuE2 does not support speculative decoding"):
        Yue2ForCausalLM(vllm_config=config)
    initialize.assert_not_called()


def test_b1_output_owns_audio_after_job_release(mocker):
    audio = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, ::2]
    state = _RequestState(
        "song",
        mocker.Mock(spec=_RowConstants),
        job=mocker.Mock(spec=_SynthesisJob, done=lambda: True, finish=lambda: (audio, False)),
        truncated=True,
    )
    model = mocker.Mock(
        spec=Yue2ForCausalLM,
        _synthesis=mocker.Mock(spec=_SynthesisQueue, pump=lambda: None),
        _states={"song": state},
        _decode_t0={"song": 0},
    )
    payload = Yue2ForCausalLM.poll_audio(model)["song"]
    torch.testing.assert_close(payload["audio"], audio)
    assert payload["audio"].is_contiguous() and payload["audio"]._base is None
    assert payload["audio"].untyped_storage().data_ptr() != audio.untyped_storage().data_ptr()
    audio.fill_(-1)
    assert payload["audio"].tolist() == [[0, 2, 4], [6, 8, 10]]
    assert payload["sr"].item() == 48000 and payload["meta.truncated"].item() == 1
    assert payload["meta.error"].item() == 0 and state.job is None and not model._decode_t0
    assert Yue2ForCausalLM.poll_audio(model) == {}


@pytest.mark.parametrize("outcome", ["success", "error", "abort"])
def test_detach_and_delayed_completion_with_coalesced_tokens(mocker, outcome):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

    from tests.core.sched.test_omni_ar_scheduler_logprobs import _bind_request_lifecycle, _make_scheduler_stub

    request = OmniRequest("song", [1, 2, 3], SamplingParams(max_tokens=20, detokenize=False), None)
    request.status = RequestStatus.RUNNING
    request.prefill_stats.set(num_prompt_tokens=3, num_local_cached_tokens=0, num_external_cached_tokens=0)
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler.__dict__.update(vars(_make_scheduler_stub([request])))
    scheduler.async_kv_waiting = create_request_queue(SchedulingPolicy.FCFS)
    _bind_request_lifecycle(scheduler, update_request=lambda r, tokens: (tokens, False))
    del scheduler._update_request_with_output
    scheduler.max_model_len = 4096
    scheduler.num_spec_tokens = 0
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler.num_waiting_for_streaming_input = 0
    scheduler._hold_payloadless_outputs = True
    scheduler._held_token_ids = {}
    scheduler._pending_input_timeout_outputs = {}
    scheduler._streaming_context_overflow = {}
    scheduler.kv_cache_manager.estimate_cached_tokens = lambda req: 0
    scheduler.vllm_config.model_config.engine_output_type = "audio"
    scheduler._inflight_prefills = {request}
    scheduler._free_request_blocks = mocker.Mock()
    scheduler.encoder_cache_manager = mocker.Mock(spec=EncoderCacheManager)

    def step(token=None, *, started=False, payload=None):
        scheduled = {"song": 1} if token is not None else {}
        schedule = mocker.Mock(
            spec=OmniSchedulerOutput,
            num_scheduled_tokens=scheduled,
            total_num_scheduled_tokens=len(scheduled),
            scheduled_spec_decode_tokens={},
        )
        output = Yue2ModelRunnerOutput(
            req_ids=["song"] if scheduled else [],
            sampled_token_ids=[[token]] if scheduled else [],
            multimodal_outputs=[{}] if scheduled else [],
            acoustic_started=["song"] if started else [],
            acoustic_ready={"song": payload} if payload is not None else {},
        )
        result = scheduler.update_from_output(schedule, output)
        return [item for batch in result.values() for item in batch.outputs]

    (first,) = step(151853)
    assert first.new_token_ids == [151853]
    assert step(151854) == []
    assert scheduler._held_token_ids == {"song": [151854]}
    assert step(MUSIC_END, started=True) == []
    scheduler._free_request_blocks.assert_called_once_with(request)
    assert not scheduler.running and not scheduler._inflight_prefills
    assert scheduler.requests["song"] is request and scheduler.get_num_unfinished_requests() == 1
    assert step() == []
    if outcome == "abort":
        request.status = RequestStatus.FINISHED_ABORTED
        scheduler.requests.clear()
        assert step(payload={"audio": torch.ones(2, 3), "meta.error": torch.tensor(False)}) == []
        assert scheduler.get_num_unfinished_requests() == 0
        return
    failed = outcome == "error"
    payload = {"audio": torch.ones(2, 3), "meta.error": torch.tensor(failed)}
    (final,) = step(payload=payload)
    assert final.new_token_ids == [151854, MUSIC_END]
    assert final.is_coalesced
    assert final.finish_reason == (FinishReason.ERROR if failed else FinishReason.STOP)
    assert final.multimodal_output is payload
    assert not scheduler._held_token_ids and not scheduler.requests
    assert scheduler.get_num_unfinished_requests() == 0
    assert step(payload=payload) == []


def test_semantic_transition_carries_client_seed_and_isolation_flag(mocker):
    """#11246: the ABC -> semantic transition keeps the isolation flag.

    The semantic phase rebuilds SamplingParams from the nested semantic args;
    the client seed (request-local randomness) and the explicit
    seeded-isolation marker must both carry across, so an isolated request
    does not rejoin the batch after the boundary. A seed-only request
    carries its seed but no marker and keeps normal batching.
    """
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

    from tests.core.sched.test_omni_ar_scheduler_logprobs import _bind_request_lifecycle, _make_scheduler_stub
    from vllm_omni.core.sched.seeded_isolation import request_is_seeded
    from vllm_omni.model_executor.models.yue2.request import SEMANTIC_ARGS

    def make_request(*, isolated: bool):
        extra_args = {
            SEMANTIC_ARGS: {"yue2_max_audio_frames": 8, "yue2_seed": 5},
            "tts_local_seed": 831001,
        }
        if isolated:
            extra_args["omni_user_seed"] = True
        request = OmniRequest("song", [1, 2, 3], SamplingParams(max_tokens=20, detokenize=False), None)
        request.sampling_params.seed = 831001
        request.sampling_params.extra_args = extra_args
        request.status = RequestStatus.RUNNING
        request.prefill_stats.set(num_prompt_tokens=3, num_local_cached_tokens=0, num_external_cached_tokens=0)
        request.yue2_next_prefix = [7, 8, 9]
        return request

    for isolated, expect_seeded in ((True, True), (False, False)):
        request = make_request(isolated=isolated)
        scheduler = object.__new__(Yue2SchedulerBase)
        scheduler.__dict__.update(vars(_make_scheduler_stub([request])))
        scheduler.async_kv_waiting = create_request_queue(SchedulingPolicy.FCFS)
        _bind_request_lifecycle(scheduler, update_request=lambda r, tokens: (tokens, False))
        del scheduler._update_request_with_output
        scheduler.max_model_len = 4096
        scheduler.num_spec_tokens = 0
        scheduler._pause_state = PauseState.UNPAUSED
        scheduler.num_waiting_for_streaming_input = 0
        scheduler._hold_payloadless_outputs = False
        scheduler._held_token_ids = {}
        scheduler._pending_input_timeout_outputs = {}
        scheduler._streaming_context_overflow = {}
        scheduler.kv_cache_manager.estimate_cached_tokens = lambda req: 0
        scheduler.vllm_config.model_config.engine_output_type = "audio"
        scheduler._inflight_prefills = {request}
        scheduler._free_request_blocks = mocker.Mock()
        scheduler.encoder_cache_manager = mocker.Mock(spec=EncoderCacheManager)
        scheduler._release_replaced_streaming_prompt_cache = mocker.Mock()
        scheduler.waiting.prepend_request = mocker.Mock()
        replaces = []
        scheduler._replace_streaming_session = lambda req, update: replaces.append((req, update))

        schedule = mocker.Mock(
            spec=OmniSchedulerOutput,
            num_scheduled_tokens={request.request_id: 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
        )
        output = Yue2ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[5]],
            multimodal_outputs=[{}],
            acoustic_started=[],
            acoustic_ready={},
        )
        scheduler.update_from_output(schedule, output)

        assert replaces, "the semantic transition must fire for the queued prefix"
        _, update = replaces[0]
        rebuilt = update.sampling_params
        assert rebuilt.seed == 831001
        assert rebuilt.extra_args["tts_local_seed"] == 831001
        assert request_is_seeded(rebuilt) is expect_seeded
        if isolated:
            assert rebuilt.extra_args["omni_user_seed"] is True
        else:
            assert "omni_user_seed" not in rebuilt.extra_args
        # The model-local seed is separate and untouched.
        assert rebuilt.extra_args["yue2_seed"] == 5


def test_dropped_yue2_batched_model_frees_queue_and_graphs_without_gc(mocker) -> None:
    """Dropping Yue2ForCausalLM with BatchedSynthesisQueue releases queue and CUDA graphs immediately."""
    from vllm_omni.model_executor.models.yue2.batched_synthesis import BatchedSynthesisQueue

    hf_config = PretrainedConfig(yue2_nar_batch_size=2, yue2_vae_batch_size=1, yue2_vae_tile_frames=1024)
    config = mocker.Mock(
        spec=VllmConfig,
        parallel_config=mocker.Mock(spec=ParallelConfig, tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=mocker.Mock(spec=SchedulerConfig, async_scheduling=False),
        model_config=mocker.Mock(spec=ModelConfig, use_v2_model_runner=True, hf_config=hf_config),
        cache_config=mocker.Mock(spec=CacheConfig, enable_prefix_caching=False),
        speculative_config=None,
        kv_transfer_config=None,
    )
    mocker.patch(
        "vllm_omni.model_executor.models.yue2.runtime.Yue2Backbone.__init__",
        new=lambda self, *, vllm_config, prefix="": None,
    )
    model = Yue2ForCausalLM(vllm_config=config)
    assert isinstance(model._synthesis, BatchedSynthesisQueue)

    class _FakeGraph:
        pass

    model._sampler_graphs = {"k": _FakeGraph()}
    model._synthesis.graph_pool._anchor = _FakeGraph()
    model_ref = weakref.ref(model)
    queue_ref = weakref.ref(model._synthesis)
    sampler_graph_ref = weakref.ref(model._sampler_graphs["k"])
    pool_graph_ref = weakref.ref(model._synthesis.graph_pool._anchor)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert model_ref() is None
        assert queue_ref() is None
        assert sampler_graph_ref() is None
        assert pool_graph_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_batched_synthesis_queue_raises_reference_error_when_model_dropped(mocker) -> None:
    """Holding BatchedSynthesisQueue alone must not keep the owning model alive, while None remains valid."""
    from vllm_omni.model_executor.models.yue2.batched_synthesis import BatchedSynthesisQueue

    assert BatchedSynthesisQueue(None, 2, 1, 1024).model is None

    hf_config = PretrainedConfig(yue2_nar_batch_size=2, yue2_vae_batch_size=1, yue2_vae_tile_frames=1024)
    config = mocker.Mock(
        spec=VllmConfig,
        parallel_config=mocker.Mock(spec=ParallelConfig, tensor_parallel_size=1, pipeline_parallel_size=1),
        scheduler_config=mocker.Mock(spec=SchedulerConfig, async_scheduling=False),
        model_config=mocker.Mock(spec=ModelConfig, use_v2_model_runner=True, hf_config=hf_config),
        cache_config=mocker.Mock(spec=CacheConfig, enable_prefix_caching=False),
        speculative_config=None,
        kv_transfer_config=None,
    )
    mocker.patch(
        "vllm_omni.model_executor.models.yue2.runtime.Yue2Backbone.__init__",
        new=lambda self, *, vllm_config, prefix="": None,
    )
    model = Yue2ForCausalLM(vllm_config=config)
    queue = model._synthesis

    model_ref = weakref.ref(model)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert model_ref() is None
    finally:
        if was_enabled:
            gc.enable()

    with pytest.raises(ReferenceError):
        _ = queue.model
