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

from tests.core.sched.test_omni_recompute_preemption import _output, _scheduler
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


@pytest.fixture
def song():
    params = SamplingParams(
        max_tokens=4,
        stop_token_ids=[MUSIC_END],
        extra_args={"yue2_prefix_ids": [1, 2], "yue2_max_audio_frames": 2},
    )
    return OmniRequest("song", [1, 2], params, None)


@pytest.mark.parametrize("case", ["extend", "no_space", "multichunk", "wrong_prefix"])
def test_acoustic_handoff_borrows_only_compatible_pages(song, case):
    # One codec plus EOS fills the first page. Latents require another page.
    scheduler = _scheduler(
        scheduler_cls=Yue2SchedulerBase,
        block_size=4,
        num_blocks=2 if case == "no_space" else 4,
        max_model_len=8 if case == "multichunk" else 24,
        async_scheduling=False,
    )
    # At context 8, reaching the two-frame budget also requires two chunks.
    capped = case == "multichunk"
    codec = [CODEC_OFFSET, CODEC_OFFSET + 1] if capped else [CODEC_OFFSET]
    scheduler.add_request(song)
    for token in [*codec, MUSIC_END]:
        result = _output(song)
        result.sampled_token_ids = [[token]]
        step = scheduler.schedule()
        assert step.forced_tokens == ({"song": MUSIC_END} if capped and token == MUSIC_END else {})
        scheduler.update_from_output(step, result)
    if case == "wrong_prefix":
        song.sampling_params.extra_args["yue2_prefix_ids"] = [2, 1]

    tail = scheduler.schedule()
    assert tail.acoustic_tails == {"song": (codec, capped)}
    if case != "extend":
        assert not tail.acoustic_kv_bindings
        return

    cache = scheduler.kv_cache_manager
    (pages,) = cache.get_block_ids("song")
    assert len(pages) == 2
    assert tail.acoustic_kv_bindings == {"song": (pages, 4, 1)}
    # Cancellation before the worker ACK must not recycle pages still in use.
    scheduler.finish_requests(["song"], RequestStatus.FINISHED_ABORTED)
    assert cache.get_block_ids("song")[0] == pages
    scheduler.update_from_output(tail, Yue2ModelRunnerOutput(req_ids=[], acoustic_retired={"song"}))
    assert not cache.get_block_ids("song")[0]


def test_kv_pressure_preempts_ar_while_borrowed_acoustic_pages_remain_live():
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


@pytest.mark.parametrize("stride", [1, 2])
def test_acoustic_payload_owns_audio_after_job_release(stride):
    audio = torch.arange(12, dtype=torch.float32).reshape(2, 6)[:, ::stride]
    from vllm_omni.model_executor.models.yue2.batched_synthesis import BatchedSynthesisQueue

    payload = BatchedSynthesisQueue._payload(audio, False, True)
    assert payload["audio"].is_contiguous()
    expected = audio.clone()
    audio.fill_(-1)
    torch.testing.assert_close(payload["audio"], expected)
    assert payload["sr"].item() == 48000 and payload["meta.truncated"].item() == 1
    assert payload["meta.error"].item() == 0


@pytest.mark.parametrize("outcome", ["success", "error", "abort"])
def test_detach_and_delayed_completion_with_coalesced_tokens(mocker, outcome):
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


def test_async_lookahead_reuses_eos_step_for_kv_handoff(song):
    scheduler = _scheduler(scheduler_cls=Yue2Scheduler, async_scheduling=True)
    scheduler.add_request(song)

    def complete(step, token):
        output = _output(song)
        output.sampled_token_ids = [[token]]
        scheduler.update_from_output(step, output)

    prefill = scheduler.schedule()
    decode = scheduler.schedule()
    complete(prefill, CODEC_OFFSET)
    # N+1 has already been submitted when the scheduler observes EOS from N.
    lookahead = scheduler.schedule()
    assert lookahead.num_scheduled_tokens == {"song": 1}
    complete(decode, MUSIC_END)
    assert song.yue2_acoustic_phase is AcousticPhase.TAIL_IN_FLIGHT
    assert lookahead.scheduled_end_positions["song"] == song.num_tokens
    idle = scheduler.schedule()
    assert not idle.num_scheduled_tokens and not idle.acoustic_tails

    complete(lookahead, MUSIC_END)
    assert list(song.output_token_ids) == [CODEC_OFFSET, MUSIC_END]
    assert song.num_output_placeholders == 0
    handoff = scheduler.schedule()
    (pages,) = scheduler.kv_cache_manager.get_block_ids("song")
    assert not handoff.num_scheduled_tokens
    assert handoff.acoustic_tails == {"song": ([CODEC_OFFSET], False)}
    assert handoff.acoustic_kv_bindings == {"song": (pages, 4, 1)}
    scheduler.update_from_output(idle, _output())
    assert not scheduler.schedule().acoustic_tails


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
