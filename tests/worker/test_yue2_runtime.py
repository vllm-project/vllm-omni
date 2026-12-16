# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AR detachment keeps the native request alive until audio or cancellation."""

import pytest
import torch
from transformers import PretrainedConfig
from vllm import SamplingParams
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.model_executor.models.yue2.runtime import (
    AcousticPhase,
    Yue2ForCausalLM,
    Yue2ModelRunnerOutput,
    Yue2Scheduler,
    Yue2SchedulerBase,
)
from vllm_omni.model_executor.models.yue2.yue2 import (
    CODEC_OFFSET,
    MUSIC_END,
)
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_async_booking_reserves_one_output_only_for_complete_rows(mocker):
    scheduler = object.__new__(Yue2Scheduler)
    scheduler.scheduler_config = mocker.Mock(async_scheduling=True)
    complete = mocker.Mock(is_prefill_chunk=False, num_output_placeholders=1)
    partial = mocker.Mock(is_prefill_chunk=True, num_output_placeholders=0)
    scheduler.requests = {"complete": complete, "partial": partial}
    output = mocker.Mock(num_scheduled_tokens={"complete": 1, "partial": 2})
    booked = mocker.patch.object(OmniARScheduler, "_update_after_schedule")
    scheduler._update_after_schedule(output)
    booked.assert_called_once_with(output)
    assert complete.num_output_placeholders == 2
    assert partial.num_output_placeholders == 0


@pytest.mark.parametrize("append_result", ["fits", "extended", "unavailable", "multichunk", "wrong_prefix"])
def test_acoustic_allocation_and_abort_before_ack(mocker, append_result):
    request = OmniRequest(
        "song",
        [1, 2],
        SamplingParams(max_tokens=4, extra_args={"yue2_prefix_ids": [1, 2], "yue2_max_audio_frames": 2}),
        None,
    )
    frames = 3 if append_result == "multichunk" else 1
    request.append_output_token_ids([CODEC_OFFSET] * frames + [MUSIC_END])
    request.num_computed_tokens = request.num_tokens
    request.yue2_acoustic_phase = AcousticPhase.TAIL_PENDING
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler._retiring_acoustic = {}
    scheduler.requests = {"song": request}
    scheduler.running = [request]
    scheduler.finished_req_ids_dict = {}
    scheduler.max_model_len = 24
    scheduler.block_size = 4
    scheduler.kv_cache_manager = mocker.Mock()
    cache = scheduler.kv_cache_manager
    cache.get_block_ids.return_value = ([7, 1],)
    if append_result in ("extended", "unavailable"):
        cache.get_block_ids.side_effect = [([7],), ([7, 1],)]
    if append_result == "unavailable":
        cache.allocate_slots.return_value = None
    if append_result == "multichunk":
        scheduler.max_model_len = 8
    if append_result == "wrong_prefix":
        request.sampling_params.extra_args["yue2_prefix_ids"] = [2, 1]

    def schedule(_scheduler, _throttle):
        output = OmniSchedulerOutput.make_empty()
        if request in scheduler.running:
            output.num_scheduled_tokens["song"] = 1
        return output

    mocker.patch.object(OmniARScheduler, "schedule", schedule)
    emitted = scheduler.schedule()
    if append_result in ("extended", "unavailable"):
        cache.allocate_slots.assert_called_once_with(request, 1, num_lookahead_tokens=2)
    else:
        cache.allocate_slots.assert_not_called()
    assert "song" in emitted.acoustic_tails
    if append_result in ("unavailable", "multichunk", "wrong_prefix"):
        assert not emitted.acoustic_kv_bindings and not getattr(request, "yue2_retain_acoustic_kv", False)
        return
    assert emitted.acoustic_kv_bindings == {"song": ([7, 1], 4, 1)}
    assert request.yue2_acoustic_phase is AcousticPhase.TAIL_IN_FLIGHT
    assert not scheduler.schedule().num_scheduled_tokens

    free = mocker.patch.object(OmniARScheduler, "_free_request_blocks")
    request.status = RequestStatus.FINISHED_ABORTED
    scheduler._free_request_blocks(request)
    scheduler.requests.clear()
    free.assert_not_called()

    mocker.patch.object(OmniARScheduler, "update_from_output", return_value={})
    acknowledgement = Yue2ModelRunnerOutput(req_ids=[], sampled_token_ids=[], acoustic_retired={"song"})
    scheduler.update_from_output(OmniSchedulerOutput.make_empty(), acknowledgement)
    free.assert_called_once_with(request)
    assert not scheduler._retiring_acoustic


def test_kv_pressure_preempts_ar_while_borrowed_acoustic_pages_remain_live():
    from tests.core.sched.test_omni_recompute_preemption import _output, _scheduler

    scheduler = _scheduler(mode="allow", num_blocks=3, scheduler_cls=Yue2SchedulerBase)
    acoustic = OmniRequest("acoustic", list(range(16)), SamplingParams(max_tokens=32), None)
    scheduler.add_request(acoustic)
    scheduler.update_from_output(scheduler.schedule(), _output(acoustic))
    acoustic.yue2_retain_acoustic_kv = True
    scheduler.update_from_output(
        OmniSchedulerOutput.make_empty(),
        Yue2ModelRunnerOutput(req_ids=[], sampled_token_ids=[], acoustic_started=["acoustic"]),
    )
    borrowed = scheduler.kv_cache_manager.get_block_ids("acoustic")
    assert borrowed[0] and acoustic not in scheduler.running

    ar = OmniRequest("ar", list(range(16)), SamplingParams(max_tokens=32), None)
    scheduler.add_request(ar)
    scheduler.update_from_output(scheduler.schedule(), _output(ar))
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0

    pressure = scheduler.schedule()
    assert not pressure.num_scheduled_tokens
    assert ar.status == RequestStatus.PREEMPTED
    assert scheduler.requests["acoustic"] is acoustic and not acoustic.is_finished()
    assert scheduler.kv_cache_manager.get_block_ids("acoustic") == borrowed

    scheduler.update_from_output(
        pressure, Yue2ModelRunnerOutput(req_ids=[], sampled_token_ids=[], acoustic_retired={"acoustic"})
    )
    assert not scheduler.kv_cache_manager.get_block_ids("acoustic")[0]
    assert scheduler.schedule().num_scheduled_tokens["ar"] > 0


@pytest.mark.parametrize("placeholders", [0, 2])
def test_empty_semantic_eos_finishes_without_parking(placeholders):
    request = OmniRequest(
        "empty",
        [1, 2],
        SamplingParams(
            max_tokens=4,
            extra_args={
                "yue2_prefix_ids": [1, 2],
                "yue2_max_audio_frames": 2,
                "yue2_min_tokens": 0,
            },
        ),
        None,
    )
    request.num_output_placeholders = placeholders
    scheduler = object.__new__(Yue2SchedulerBase)
    assert scheduler._update_request_with_output(request, [MUSIC_END]) == ([], True)
    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.num_output_placeholders == max(0, placeholders - 1)
    assert getattr(request, "yue2_acoustic_phase", None) is None


def test_semantic_budget_preserves_last_codec_before_scheduling_eos(mocker):
    request = OmniRequest(
        "song",
        [1, 2],
        SamplingParams(
            max_tokens=4,
            extra_args={"yue2_prefix_ids": [1, 2], "yue2_phase": "semantic", "yue2_max_audio_frames": 2},
        ),
        None,
    )
    scheduler = object.__new__(Yue2SchedulerBase)

    def append(_, req, tokens, is_stale=False):
        req.append_output_token_ids(tokens)
        return tokens, False

    mocker.patch.object(OmniARScheduler, "_update_request_with_output", append)
    scheduler._update_request_with_output(request, [CODEC_OFFSET])
    assert not getattr(request, "yue2_force_music_end", False)
    scheduler._update_request_with_output(request, [CODEC_OFFSET + 1])
    assert request.yue2_force_music_end and not request.is_finished()
    assert scheduler._update_request_with_output(request, [MUSIC_END]) == ([], False)
    assert request.yue2_acoustic_phase is AcousticPhase.TAIL_PENDING and not request.yue2_force_music_end
    assert list(request.output_token_ids) == [CODEC_OFFSET, CODEC_OFFSET + 1, MUSIC_END]


def test_skip_synthesis_eos_uses_normal_scheduler_finish(mocker):
    request = OmniRequest(
        "song",
        [1, 2],
        SamplingParams(
            max_tokens=4,
            extra_args={
                "yue2_prefix_ids": [1, 2],
                "yue2_phase": "semantic",
                "yue2_max_audio_frames": 2,
                "yue2_skip_synthesis": True,
            },
        ),
        None,
    )
    scheduler = object.__new__(Yue2SchedulerBase)
    update = mocker.patch.object(
        OmniARScheduler,
        "_update_request_with_output",
        return_value=([], True),
    )

    assert scheduler._update_request_with_output(request, [MUSIC_END]) == ([], True)
    update.assert_called_once_with(request, [MUSIC_END], is_stale=False)
    assert getattr(request, "yue2_acoustic_phase", None) is None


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
    assert model._synthesis.nar_batch_size == 1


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


def test_acoustic_payload_owns_audio_after_job_release():
    audio = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, ::2]
    from vllm_omni.model_executor.models.yue2.batched_synthesis import BatchedSynthesisQueue

    payload = BatchedSynthesisQueue._payload(audio, False, True)
    torch.testing.assert_close(payload["audio"], audio)
    assert payload["audio"].is_contiguous() and payload["audio"]._base is None
    assert payload["audio"].untyped_storage().data_ptr() != audio.untyped_storage().data_ptr()
    audio.fill_(-1)
    assert payload["audio"].tolist() == [[0, 2, 4], [6, 8, 10]]
    assert payload["sr"].item() == 48000 and payload["meta.truncated"].item() == 1
    assert payload["meta.error"].item() == 0


@pytest.mark.parametrize("outcome", ["success", "error", "abort"])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("lookahead", [False, True])
def test_detach_and_delayed_completion_with_coalesced_tokens(mocker, outcome, paged, lookahead):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

    from tests.core.sched.test_omni_ar_scheduler_logprobs import _bind_request_lifecycle, _make_scheduler_stub

    request = OmniRequest("song", [1, 2, 3], SamplingParams(max_tokens=20, detokenize=False), None)
    request.status = RequestStatus.RUNNING
    request.prefill_stats.set(num_prompt_tokens=3, num_local_cached_tokens=0, num_external_cached_tokens=0)
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler._retiring_acoustic = {}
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

    def step(token=None, *, started=False, retired=False, payload=None, end=None):
        scheduled = {"song": 1} if token is not None else {}
        schedule = mocker.Mock(
            spec=OmniSchedulerOutput,
            num_scheduled_tokens=scheduled,
            total_num_scheduled_tokens=len(scheduled),
            scheduled_spec_decode_tokens={},
            acoustic_kv_bindings={"song": ([1, 2], 6, 2)} if paged and started else {},
            scheduled_end_positions={} if end is None else {"song": end},
        )
        output = Yue2ModelRunnerOutput(
            req_ids=["song"] if scheduled else [],
            sampled_token_ids=[[token]] if scheduled else [],
            multimodal_outputs=[{}] if scheduled else [],
            acoustic_started=["song"] if started else [],
            acoustic_retired={"song"} if retired else set(),
            acoustic_ready={"song": payload} if payload is not None else {},
        )
        result = scheduler.update_from_output(schedule, output)
        return [item for batch in result.values() for item in batch.outputs]

    (first,) = step(151853)
    assert first.new_token_ids == [151853]
    assert step(151854) == []
    assert scheduler._held_token_ids == {"song": [151854]}
    # Recompute invalidated the original in-flight EOS. It must neither
    # start the acoustic lifecycle nor flush the held semantic token.
    request.num_in_flight_tokens = 1
    request.async_tokens_to_discard = 1
    assert step(MUSIC_END) == []
    assert request.async_tokens_to_discard == 0
    assert request.num_in_flight_tokens == 0
    assert MUSIC_END not in request.output_token_ids
    assert getattr(request, "yue2_acoustic_phase", None) is None
    assert request in scheduler.running
    assert scheduler._held_token_ids == {"song": [151854]}
    scheduler._free_request_blocks.assert_not_called()

    if lookahead:
        request.sampling_params.extra_args = {
            "yue2_prefix_ids": [1, 2, 3],
            "yue2_max_audio_frames": 10,
        }
        request.num_computed_tokens = request.num_tokens + 1
        request.num_in_flight_tokens = 2
    assert step(MUSIC_END) == []
    assert request.output_token_ids[-1] == MUSIC_END
    assert scheduler.running == ([] if lookahead else [request])
    scheduler._free_request_blocks.assert_not_called()
    if lookahead:
        request.num_output_placeholders = 1
        assert step(MUSIC_END, end=request.num_tokens) == []
        assert request.yue2_acoustic_phase is AcousticPhase.TAIL_READY
        assert request.num_output_placeholders == 0
        assert list(request.output_token_ids).count(MUSIC_END) == 1
        scheduler._free_request_blocks.assert_not_called()

        def next_schedule(_, throttle_prefills=False):
            assert request not in scheduler.running
            return OmniSchedulerOutput.make_empty()

        mocker.patch.object(OmniARScheduler, "schedule", new=next_schedule)
        if paged:
            scheduler.block_size = 16
            scheduler.kv_cache_manager.get_block_ids = lambda _: ([3],)
            handoff = scheduler.schedule()
            assert not handoff.num_scheduled_tokens
            assert handoff.acoustic_tails == {"song": ([151853, 151854], False)}
            assert handoff.acoustic_kv_bindings == {"song": ([3], 6, 2)}
            assert request.yue2_acoustic_phase is AcousticPhase.HANDOFF_SUBMITTED
            assert not scheduler.schedule().acoustic_tails
        assert step(started=True) == []
    else:
        assert step(MUSIC_END, started=True) == []
    if paged:
        scheduler._free_request_blocks.assert_not_called()
    else:
        scheduler._free_request_blocks.assert_called_once_with(request)
    assert not scheduler.running and not scheduler._inflight_prefills
    assert scheduler.requests["song"] is request and scheduler.get_num_unfinished_requests() == 1
    assert step() == []
    if paged:
        scheduler._free_request_blocks.assert_not_called()
        assert step(retired=True) == []
        scheduler._free_request_blocks.assert_called_once_with(request)
        assert not request.yue2_retain_acoustic_kv
        assert scheduler.requests["song"] is request and not request.is_finished()
        assert step(retired=True) == []
        scheduler._free_request_blocks.assert_called_once_with(request)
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


@pytest.mark.parametrize("negative_first", [False, True])
def test_cfg_natural_eos_keeps_both_branches_until_handoff(mocker, negative_first):
    parent = OmniRequest("song", [1], SamplingParams(max_tokens=20, extra_args={"yue2_cfg_scale": 1.5}), None)
    negative = OmniRequest(
        "negative",
        [2],
        SamplingParams(
            max_tokens=20,
            extra_args={"yue2_cfg_parent": "song", "yue2_skip_synthesis": True},
        ),
        None,
    )
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler.requests = {"song": parent, "negative": negative}
    stop = mocker.patch.object(OmniARScheduler, "_update_request_with_output", return_value=([], True))
    for request in (parent, negative):
        request.append_output_token_ids([CODEC_OFFSET])
    branches = (negative, parent) if negative_first else (parent, negative)
    for request in branches:
        assert scheduler._update_request_with_output(request, [MUSIC_END]) == ([], False)
        assert list(request.output_token_ids) == [CODEC_OFFSET, MUSIC_END]

    stop.assert_not_called()
    assert parent.yue2_acoustic_phase is AcousticPhase.TAIL_PENDING
    parent.yue2_acoustic_phase = AcousticPhase.SYNTHESIZING
    assert scheduler._update_request_with_output(negative, [MUSIC_END]) == ([], True)
    stop.assert_called_once_with(negative, [MUSIC_END], is_stale=False)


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
