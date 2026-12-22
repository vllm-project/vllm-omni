# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local prefill/decode phase rotation tests for MiniCPM-o 4.5 duplex Thinker."""

from concurrent.futures import Future

import pytest
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import create_request_queue
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
from vllm.v1.structured_output.request import StructuredOutputRequest

from tests.core.sched.test_ar_generation_coalescing import prepare_schedule_boundary, scheduler
from tests.core.sched.test_omni_recompute_preemption import _output, _request
from tests.core.sched.test_omni_recompute_preemption import _scheduler as _real_scheduler
from vllm_omni.core.sched import pd_rotation as pd_rotation_mod
from vllm_omni.core.sched.omni_ar_scheduler import VLLMScheduler
from vllm_omni.core.sched.pd_rotation import LocalPDRotator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _mock_rotation_scheduler(*, enabled: bool = True, decode_next: bool = True):
    s = scheduler()
    s.scheduler_reserve_full_isl = False
    s.num_sampled_tokens_per_step = 1
    s.prefill_capacity_bound = False
    s.async_kv_waiting = create_request_queue(s.policy)
    s.current_step = 0
    s.num_waiting_for_streaming_input = 0
    s._pd_rotator = LocalPDRotator(decode_next=decode_next) if enabled else None
    return s


def _rotation_scheduler(enabled=True, **model_overrides):
    model = {
        "model_arch": "MiniCPMO45OmniForConditionalGeneration",
        "model_stage": "llm",
        "stage_id": 0,
        "session_mode": "duplex",
    }
    return _real_scheduler(
        mode="allow",
        num_blocks=8,
        model_overrides={**model, **model_overrides},
        additional_config={} if enabled is None else {"minicpmo_duplex_split_prefill_decode": enabled},
    )


@pytest.mark.parametrize(
    "enabled,model_overrides,expected",
    [
        pytest.param(True, {}, True, id="duplex-thinker"),
        pytest.param(None, {}, False, id="omitted"),
        pytest.param(False, {}, False, id="disabled"),
        pytest.param(True, {"session_mode": "turn"}, False, id="turn"),
        pytest.param(True, {"model_stage": "tts", "stage_id": 1}, False, id="talker"),
        pytest.param(True, {"model_arch": "OtherModel"}, False, id="other-model"),
    ],
)
def test_split_prefill_decode_additional_config(enabled, model_overrides, expected):
    assert (_rotation_scheduler(enabled, **model_overrides)._pd_rotator is not None) is expected


@pytest.mark.parametrize(
    "enabled,model_overrides,expect_warning",
    [
        pytest.param(True, {}, False, id="duplex-thinker"),
        pytest.param(False, {"session_mode": "turn"}, False, id="disabled-turn"),
        pytest.param(True, {"session_mode": "turn"}, True, id="turn"),
        pytest.param(True, {"model_stage": "tts", "stage_id": 1}, True, id="talker"),
        pytest.param(True, {"model_arch": "OtherModel"}, True, id="other-model"),
    ],
)
def test_split_prefill_decode_warns_when_ignored_on_ineligible_stage(mocker, enabled, model_overrides, expect_warning):
    warn = mocker.patch.object(pd_rotation_mod.logger, "warning_once")
    _rotation_scheduler(enabled, **model_overrides)
    if expect_warning:
        warn.assert_called_once()
    else:
        warn.assert_not_called()


def test_split_prefill_decode_rejects_non_boolean():
    with pytest.raises(ValueError, match="minicpmo_duplex_split_prefill_decode must be a boolean"):
        _rotation_scheduler("false")


@pytest.mark.parametrize(
    "native_decode,native_prompt",
    [
        pytest.param(False, False, id="chat-only"),
        pytest.param(True, False, id="waiting-chat"),
        pytest.param(False, True, id="running-chat"),
        pytest.param(True, True, id="duplex-only"),
    ],
)
def test_split_prefill_decode_keeps_chat_admission(native_decode, native_prompt):
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    decode, prompt = _request("decode", 8, 4), _request("prompt", 8, 4)
    decode.resumable = native_decode
    prompt.resumable = native_prompt
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.add_request(prompt)

    step = s.schedule()
    if native_decode and native_prompt:
        assert step.num_scheduled_tokens == {"decode": 1}
        s.update_from_output(step, _output(decode))
        assert s.schedule().num_scheduled_tokens == {"prompt": 8}
    else:
        assert step.num_scheduled_tokens == {"decode": 1, "prompt": 8}
        assert s._pd_rotator.decode_next


@pytest.mark.parametrize("split_prefill_decode", [False, True])
def test_split_prefill_decode_dispatches_one_phase_at_a_time(monkeypatch, split_prefill_decode):
    s = _mock_rotation_scheduler(enabled=split_prefill_decode)
    for request in s.requests.values():
        request.resumable = True
    decode, chunk, new, resumed = s.requests.values()
    decode.status = chunk.status = RequestStatus.RUNNING
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    chunk.num_computed_tokens = chunk.num_prompt_tokens - 1
    s.running = [chunk, decode]
    s.waiting.add_request(new)
    resumed.status = RequestStatus.PREEMPTED
    s.waiting.add_request(resumed)
    prepare_schedule_boundary(monkeypatch, s)
    seen = []

    def book(self, throttle_prefills=False):
        self.current_step += 1
        ids = [r.request_id for r in self.running if r.next_decode_eligible_step <= self.current_step]
        if len(self.running) < self.max_num_active_reqs:
            ids.extend(r.request_id for r in self.waiting)
        seen.append(ids)
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = dict.fromkeys(ids, 1)
        out.total_num_scheduled_tokens = len(ids)
        return out

    monkeypatch.setattr(VLLMScheduler, "schedule", book)
    for _ in range(2):
        s.schedule()
        assert s.running == [chunk, decode]
        assert list(s.waiting) == [new, resumed]
        assert s.max_num_active_reqs == s.max_num_running_reqs == 128
    if split_prefill_decode:
        assert seen == [[decode.request_id], [r.request_id for r in (chunk, new, resumed)]]
    else:
        assert seen == [[r.request_id for r in (chunk, decode, new, resumed)]] * 2


@pytest.mark.parametrize("queue_name", ["waiting", "kv_holding_waiting", "async_kv_waiting"])
def test_split_prefill_decode_separates_newly_ready_grammar_from_decode(monkeypatch, mocker, queue_name):
    s = _rotation_scheduler()
    decode, prompt = _request("decode", 8, 4), _request("prompt", 8, 4)
    decode.resumable = prompt.resumable = True
    decode.status = RequestStatus.RUNNING
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [decode]
    grammar: Future[StructuredOutputGrammar] = Future()
    prompt.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(json_object=True))
    prompt.structured_output_request.grammar = grammar
    prompt.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    queue = getattr(s, queue_name)
    queue.add_request(prompt)
    prepare_schedule_boundary(monkeypatch, s)

    def book(self, throttle_prefills=False):
        self.current_step += 1
        scheduled = [r for r in self.running if r.next_decode_eligible_step <= self.current_step]
        if len(self.running) < self.max_num_active_reqs:
            scheduled.extend(r for r in queue if self._handle_blocked_waiting_request(r))
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = {r.request_id: 1 for r in scheduled}
        out.total_num_scheduled_tokens = len(scheduled)
        return out

    monkeypatch.setattr(VLLMScheduler, "schedule", book)
    assert s.schedule().num_scheduled_tokens == {decode.request_id: 1}
    assert prompt.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    grammar.set_result(mocker.Mock(spec=StructuredOutputGrammar))
    assert s.schedule().num_scheduled_tokens == {prompt.request_id: 1}
    assert prompt.status == RequestStatus.WAITING
    assert s.schedule().num_scheduled_tokens == {decode.request_id: 1}


def test_split_prefill_decode_leaves_failed_grammar_to_upstream():
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    decode, prompt = _request("decode", 8, 4), _request("prompt", 8, 4)
    decode.resumable = prompt.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    grammar: Future[StructuredOutputGrammar] = Future()
    prompt.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(json_object=True))
    prompt.structured_output_request.grammar = grammar
    prompt.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    s.add_request(prompt)
    s._pd_rotator.decode_next = False

    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert not s._pd_rotator.decode_next
    s.update_from_output(step, _output(decode))

    grammar.set_exception(ValueError("invalid grammar"))
    assert s.schedule().num_scheduled_tokens == {"decode": 1}
    assert "prompt" in s.grammar_compile_error_reqs
    assert not s._pd_rotator.decode_next


@pytest.mark.parametrize("decode_next", [True, False])
def test_split_prefill_decode_failed_grammar_ahead_of_ready_prompt_keeps_phases_split(decode_next):
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    decode, bad, ready = _request("decode", 8, 4), _request("bad", 8, 4), _request("ready", 8, 4)
    decode.resumable = bad.resumable = ready.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))

    grammar: Future[StructuredOutputGrammar] = Future()
    grammar.set_exception(ValueError("invalid grammar"))
    bad.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(json_object=True))
    bad.structured_output_request.grammar = grammar
    bad.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    s.add_request(bad)
    s.add_request(ready)
    s._pd_rotator.decode_next = decode_next

    first = s.schedule()
    if decode_next:
        assert first.num_scheduled_tokens == {"decode": 1}
        s.update_from_output(first, _output(decode))
        second = s.schedule()
        assert second.num_scheduled_tokens == {"ready": 8}
        assert "bad" in s.grammar_compile_error_reqs
    else:
        assert first.num_scheduled_tokens == {"ready": 8}
        assert "bad" in s.grammar_compile_error_reqs
        s.update_from_output(first, _output(ready))
        assert s.schedule().num_scheduled_tokens == {"decode": 1, "ready": 1}


@pytest.mark.parametrize("capacity_bound", [False, True])
def test_split_prefill_decode_respects_upstream_prefill_throttle(capacity_bound):
    s = _mock_rotation_scheduler(enabled=True, decode_next=False)
    assert s._pd_rotator is not None
    s.prefill_capacity_bound = capacity_bound
    prompt, decode, *_ = s.requests.values()
    prompt.resumable = decode.resumable = True
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [prompt, decode]

    deferred, admit_prefills, next_decode = s._pd_rotator.select_phase(s, throttle_prefills=True)

    assert deferred == ([decode] if capacity_bound else [prompt])
    assert admit_prefills is capacity_bound
    assert next_decode is capacity_bound


def test_split_prefill_decode_restores_eligibility_and_admission_after_failure(monkeypatch):
    s = _mock_rotation_scheduler(enabled=True, decode_next=True)
    assert s._pd_rotator is not None
    prompt, decode, *_ = s.requests.values()
    prompt.resumable = decode.resumable = True
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [prompt, decode]
    initial_steps = [request.next_decode_eligible_step for request in s.running]
    prepare_schedule_boundary(monkeypatch, s, fail=True)

    with pytest.raises(RuntimeError, match="allocation failed"):
        s.schedule()

    assert [request.next_decode_eligible_step for request in s.running] == initial_steps
    assert s.running == [prompt, decode]
    assert s.max_num_active_reqs == s.max_num_running_reqs == 128
    assert s.prefill_capacity_bound is False
    assert s._pd_rotator.decode_next is True


def test_split_prefill_decode_skips_rotation_during_seeded_isolation(monkeypatch):
    s = _mock_rotation_scheduler(enabled=True, decode_next=True)
    assert s._pd_rotator is not None
    prompt, decode, seeded, *_ = s.requests.values()
    prompt.resumable = decode.resumable = seeded.resumable = True
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    seeded.sampling_params.seed = 42
    seeded.sampling_params.extra_args = {"omni_user_seed": True}
    s.running = [prompt, decode]
    s.waiting.add_request(seeded)
    prepare_schedule_boundary(monkeypatch, s)
    seen = []

    def book(self, throttle_prefills=False):
        self.current_step += 1
        ids = [r.request_id for r in self.running if r.next_decode_eligible_step <= self.current_step]
        seen.append(ids)
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = dict.fromkeys(ids, 1)
        out.total_num_scheduled_tokens = len(ids)
        return out

    monkeypatch.setattr(VLLMScheduler, "schedule", book)
    s.schedule()
    assert seen == [[prompt.request_id, decode.request_id]]
    assert s._pd_rotator.decode_next is True


@pytest.mark.parametrize(
    "prompt_len,max_tokens,in_flight",
    [pytest.param(8, 2, 2, id="output-limit"), pytest.param(63, 20, 1, id="context-limit")],
)
def test_split_prefill_decode_skips_exhausted_async_decode(prompt_len, max_tokens, in_flight):
    s = _real_scheduler(mode="allow", num_blocks=8, max_model_len=64, async_scheduling=True)
    s._pd_rotator = LocalPDRotator(decode_next=True)
    decode = _request("decode", prompt_len, max_tokens)
    decode.resumable = True
    s.add_request(decode)
    for _ in range(in_flight):
        assert "decode" in s.schedule().num_scheduled_tokens
    assert decode.num_output_placeholder_steps == in_flight
    s._pd_rotator.decode_next = True
    prompt = _request("prompt", 8, 2)
    prompt.resumable = True
    s.add_request(prompt)
    assert s.schedule().num_scheduled_tokens == {"prompt": 8}


@pytest.mark.parametrize(
    "reserve_full,watermark,required",
    [
        pytest.param(True, 1, 2, id="full"),
        pytest.param(False, 0, 1, id="chunk"),
        pytest.param(False, 1, 1, id="chunk-watermark"),
    ],
)
def test_split_prefill_decode_waits_for_kv_capacity(reserve_full, watermark, required):
    s = _real_scheduler(mode="allow", num_blocks=2 + required + watermark, max_num_batched_tokens=8)
    s._pd_rotator = LocalPDRotator(decode_next=True)
    s.scheduler_reserve_full_isl = reserve_full
    s.kv_cache_manager.watermark_blocks = watermark
    decode = _request("decode", 8, 4)
    decode.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    prompt = _request("prompt", 24, 2)
    prompt.resumable = True
    s.add_request(prompt)
    s._pd_rotator.decode_next = False

    pool = s.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == required + watermark - 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == required + watermark
    assert s.schedule().num_scheduled_tokens == {"prompt": 8}


def test_split_prefill_decode_skips_preempted_stale_output():
    s = _real_scheduler(mode="allow", num_blocks=8, max_model_len=64, async_scheduling=True)
    s._pd_rotator = LocalPDRotator(decode_next=True)
    decode = _request("decode", 8, 8)
    stale = _request("stale", 8, 8)
    decode.resumable = stale.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    stale.status = RequestStatus.PREEMPTED
    stale.drop_stale_output = False
    stale.num_stale_output_tokens = 1
    s.requests[stale.request_id] = stale
    s.waiting.add_request(stale)
    s._pd_rotator.decode_next = False

    # Stale-output preempted request cannot resume yet; decode must run instead of an empty step.
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    # A ready waiting request behind the stale-output head still claims the prefill turn.
    ready = _request("ready", 8, 2)
    ready.resumable = True
    s.add_request(ready)
    assert s.schedule().num_scheduled_tokens == {"ready": 8}


def test_split_prefill_decode_clears_stale_prefill_capacity_bound():
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    decode = _request("decode", 8, 4)
    decode.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.prefill_capacity_bound = True
    s._pd_rotator.decode_next = True

    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert s.prefill_capacity_bound is False
    assert s._pd_rotator.decode_next is False
    s.update_from_output(step, _output(decode))

    prompt = _request("prompt", 8, 2)
    prompt.resumable = True
    s.add_request(prompt)
    # With prefill_capacity_bound cleared, throttle_prefills is honored again.
    deferred, admit_prefills, next_decode = s._pd_rotator.select_phase(s, throttle_prefills=True)
    assert deferred == []
    assert admit_prefills is False
    assert next_decode is False


def test_split_prefill_decode_updates_phase_after_single_phase_steps():
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    first = _request("first", 8, 6)
    first.resumable = True
    s._pd_rotator.decode_next = False
    s.add_request(first)
    # Prefill-only step sets decode_next=True so decode runs next when work arrives.
    s.update_from_output(s.schedule(), _output(first))
    assert s._pd_rotator.decode_next is True

    # Decode-only step sets decode_next=False so a newly arriving prefill runs immediately next.
    s.update_from_output(s.schedule(), _output(first))
    assert s._pd_rotator.decode_next is False

    second = _request("second", 8, 2)
    second.resumable = True
    s.add_request(second)
    assert s.schedule().num_scheduled_tokens == {"second": 8}


def test_split_prefill_decode_full_isl_respects_non_chunked_budget_and_lookahead():
    # Non-chunked prompt exceeding max_num_batched_tokens must not hold decode even with reserve_full_isl=True.
    s = _real_scheduler(mode="allow", num_blocks=8, max_num_batched_tokens=8)
    s._pd_rotator = LocalPDRotator(decode_next=True)
    s.scheduler_reserve_full_isl = True
    s.scheduler_config.enable_chunked_prefill = False
    decode = _request("decode", 4, 4)
    decode.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    too_long = _request("too_long", 12, 2)
    too_long.resumable = True
    s.add_request(too_long)
    s._pd_rotator.decode_next = False
    assert s.schedule().num_scheduled_tokens == {"decode": 1}

    # With reserve_full_isl=True and num_lookahead_tokens crossing a block boundary, check both bounds.
    s2 = _real_scheduler(mode="allow", num_blocks=5, max_num_batched_tokens=32)
    s2._pd_rotator = LocalPDRotator(decode_next=True)
    s2.scheduler_reserve_full_isl = True
    s2.num_lookahead_tokens = 4
    s2.kv_cache_manager.watermark_blocks = 1
    d2 = _request("d2", 8, 4)
    d2.resumable = True
    s2.add_request(d2)
    s2.update_from_output(s2.schedule(), _output(d2))
    # 16-token prompt needs 1 block for full ISL, but 16 + 4 lookahead needs 2 blocks (+1 watermark = 3).
    p2 = _request("p2", 16, 2)
    p2.resumable = True
    s2.add_request(p2)
    s2._pd_rotator.decode_next = False
    pool = s2.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 2
    step = s2.schedule()
    assert step.num_scheduled_tokens == {"d2": 1}
    s2.update_from_output(step, _output(d2))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == 3
    assert s2.schedule().num_scheduled_tokens == {"p2": 16}


def test_split_prefill_decode_accounts_for_pad_spec_decode_on_one_token_resume():
    s = _real_scheduler(mode="allow", num_blocks=5, max_num_batched_tokens=32)
    s._pd_rotator = LocalPDRotator(decode_next=True)
    s.num_spec_tokens = 7
    s.dynamic_sd_lookup = None
    s.kv_cache_manager.watermark_blocks = 1
    decode = _request("decode", 8, 4)
    resumed = _request("resumed", 15, 4)
    decode.resumable = resumed.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.add_request(resumed)
    s._pd_rotator.decode_next = False
    s.update_from_output(s.schedule(), _output(resumed))
    # Simulate resumed sitting in waiting with 15 computed tokens and a 1-token append (total 16).
    s.running.remove(resumed)
    resumed.status = RequestStatus.WAITING
    resumed.num_computed_tokens = 15
    resumed._all_token_ids = list(resumed.prompt_token_ids) + [1]
    resumed.prompt_token_ids = list(resumed._all_token_ids)
    resumed.num_prompt_tokens = 16
    s.waiting.add_request(resumed)
    s._pd_rotator.decode_next = False

    # Pool has 5 blocks total: 1 null, 1 decode, 1 resumed, 1 held => 1 free block (== watermark).
    # Unpadded 1-token chunk fits in block 0 (0 new blocks), but pad_spec_decode expands to 1+7=8 tokens (1 new block).
    pool = s.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == 2
    assert s.schedule().num_scheduled_tokens == {"resumed": 8}


def test_split_prefill_decode_adaptive_threshold_matches_upstream_counts(monkeypatch):
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    s.scheduler_config.enable_chunked_prefill = True
    s.scheduler_config.long_prefill_token_threshold = 4
    s.scheduler_config.max_num_batched_tokens = 12
    s.max_num_scheduled_tokens = 12
    s.adaptive_long_prefill_threshold = True
    prompt = _request("prompt", 12, 2)

    # Zero or one eligible request disables long_prefill_token_threshold (no cap, no division by zero).
    for counts in ((0, 0), (0, 1)):
        monkeypatch.setattr(s, "get_request_counts", lambda c=counts: c)
        assert s._pd_rotator._first_prefill_chunk_size(s, prompt) == 12

    # Multiple eligible requests apply max(threshold, max_num_batched_tokens // num_eligible_reqs).
    monkeypatch.setattr(s, "get_request_counts", lambda: (1, 1))
    assert s._pd_rotator._first_prefill_chunk_size(s, prompt) == 6
    monkeypatch.setattr(s, "get_request_counts", lambda: (1, 3))
    assert s._pd_rotator._first_prefill_chunk_size(s, prompt) == 4


def test_split_prefill_decode_skips_zero_chunk_waiting_head_to_detect_ready_follower(monkeypatch):
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    decode, skipped, ready = _request("decode", 8, 4), _request("skipped", 8, 4), _request("ready", 8, 4)
    decode.resumable = skipped.resumable = ready.resumable = True
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    s.add_request(skipped)
    s.add_request(ready)
    s._pd_rotator.decode_next = True

    orig_reserve = s._reserve_prefill_lookahead
    monkeypatch.setattr(
        s,
        "_reserve_prefill_lookahead",
        lambda req, computed, num_new: 0 if req.request_id == "skipped" else orig_reserve(req, computed, num_new),
    )
    # Decode turn must still close admission because `ready` sits behind the zero-chunk head `skipped`.
    first = s.schedule()
    assert first.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(first, _output(decode))
    assert s.schedule().num_scheduled_tokens == {"ready": 8}
