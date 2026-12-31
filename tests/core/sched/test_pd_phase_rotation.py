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


def _rotation_scheduler(enabled=True, max_num_seqs=2, **model_overrides):
    model = {
        "model_arch": "MiniCPMO45OmniForConditionalGeneration",
        "model_stage": "llm",
        "stage_id": 0,
        "session_mode": "duplex",
    }
    return _real_scheduler(
        mode="allow",
        num_blocks=8,
        max_num_seqs=max_num_seqs,
        model_overrides={**model, **model_overrides},
        additional_config={} if enabled is None else {"minicpmo_duplex_split_prefill_decode": enabled},
    )


def _duplex_request(req_id: str, prompt_len: int = 8, max_tokens: int = 4):
    req = _request(req_id, prompt_len, max_tokens)
    req.resumable = True
    return req


def _add_running_decode(s, req_id: str = "decode", prompt_len: int = 8, max_tokens: int = 4, *, resumable: bool = True):
    decode = _request(req_id, prompt_len, max_tokens)
    decode.resumable = resumable
    s.add_request(decode)
    s.update_from_output(s.schedule(), _output(decode))
    return decode


def _make_grammar_prompt(req_id: str = "prompt"):
    prompt = _duplex_request(req_id)
    future: Future[StructuredOutputGrammar] = Future()
    prompt.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(json_object=True))
    prompt.structured_output_request.grammar = future
    prompt.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    return prompt, future


def _setup_running_mixed(s):
    for request in s.requests.values():
        request.resumable = True
    prompt, decode, *rest = s.requests.values()
    prompt.status = decode.status = RequestStatus.RUNNING
    prompt.num_computed_tokens = prompt.num_prompt_tokens - 1
    decode.num_computed_tokens = decode.num_prompt_tokens
    decode.num_output_placeholders = 1
    s.running = [prompt, decode]
    return prompt, decode, rest


def _make_book(seen: list[list[str]], *, include_waiting: bool = True):
    def book(self, throttle_prefills=False):
        self.current_step += 1
        ids = [r.request_id for r in self.running if r.next_decode_eligible_step <= self.current_step]
        if include_waiting and len(self.running) < self.max_num_active_reqs:
            ids.extend(r.request_id for r in self.waiting)
        seen.append(ids)
        out = SchedulerOutput.make_empty()
        out.num_scheduled_tokens = dict.fromkeys(ids, 1)
        out.total_num_scheduled_tokens = len(ids)
        return out

    return book


@pytest.mark.parametrize(
    "enabled,model_overrides,expected_enabled,expect_warning",
    [
        pytest.param(True, {}, True, False, id="duplex-thinker"),
        pytest.param(
            True, {"model_arch": "MiniCPMO55OmniForConditionalGeneration"}, True, False, id="duplex-thinker-55"
        ),
        pytest.param(True, {"supports_local_pd_rotation": False}, False, True, id="pipeline-opt-out"),
        pytest.param(
            True, {"model_arch": "OtherModel", "supports_local_pd_rotation": True}, True, False, id="pipeline-opt-in"
        ),
        pytest.param(None, {}, False, False, id="omitted"),
        pytest.param(False, {}, False, False, id="disabled"),
        pytest.param(True, {"session_mode": "turn"}, False, True, id="turn"),
        pytest.param(True, {"model_stage": "tts", "stage_id": 1}, False, True, id="talker"),
        pytest.param(True, {"model_arch": "OtherModel"}, False, True, id="other-model"),
    ],
)
def test_split_prefill_decode_additional_config(mocker, enabled, model_overrides, expected_enabled, expect_warning):
    warn = mocker.patch.object(pd_rotation_mod.logger, "warning_once")
    s = _rotation_scheduler(enabled, **model_overrides)
    assert (s._pd_rotator is not None) is expected_enabled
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
    decode = _add_running_decode(s, resumable=native_decode)
    prompt = _request("prompt", 8, 4)
    prompt.resumable = native_prompt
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
    chunk, decode, (new, resumed) = _setup_running_mixed(s)
    s.waiting.add_request(new)
    resumed.status = RequestStatus.PREEMPTED
    s.waiting.add_request(resumed)
    prepare_schedule_boundary(monkeypatch, s)
    seen: list[list[str]] = []
    monkeypatch.setattr(VLLMScheduler, "schedule", _make_book(seen))

    for _ in range(2):
        s.schedule()
        assert s.running == [chunk, decode]
        assert list(s.waiting) == [new, resumed]
        assert s.max_num_active_reqs == s.max_num_running_reqs == 128
    if split_prefill_decode:
        assert seen == [[decode.request_id], [r.request_id for r in (chunk, new, resumed)]]
    else:
        assert seen == [[r.request_id for r in (chunk, decode, new, resumed)]] * 2


def test_split_prefill_decode_handles_pending_and_failed_grammar():
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    decode = _add_running_decode(s, max_tokens=8)
    bad1, grammar1 = _make_grammar_prompt("bad1")
    s.add_request(bad1)
    s._pd_rotator.decode_next = False

    # Pending grammar cannot claim a prefill turn; decode runs and keeps decode_next=False.
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert not s._pd_rotator.decode_next
    s.update_from_output(step, _output(decode))

    # Alone failed grammar leaves admission open so upstream records the error while decode runs.
    grammar1.set_exception(ValueError("invalid grammar"))
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert "bad1" in s.grammar_compile_error_reqs
    s.update_from_output(step, _output(decode))

    # Failed grammar ahead of a ready prompt still keeps decode and prefill in separate steps.
    bad2, grammar2 = _make_grammar_prompt("bad2")
    grammar2.set_exception(ValueError("invalid grammar"))
    s.add_request(bad2)
    s.add_request(_duplex_request("ready"))
    s._pd_rotator.decode_next = True
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))
    assert s.schedule().num_scheduled_tokens == {"ready": 8}
    assert "bad2" in s.grammar_compile_error_reqs


def test_split_prefill_decode_updates_phase_and_prefill_throttle():
    s = _rotation_scheduler()
    assert s._pd_rotator is not None
    s._pd_rotator.decode_next = False
    decode = _add_running_decode(s, max_tokens=6)
    # Prefill-only step sets decode_next=True so decode runs next when work arrives.
    assert s._pd_rotator.decode_next is True

    # Decode-only step clears stale prefill_capacity_bound and sets decode_next=False.
    s.prefill_capacity_bound = True
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    assert s.prefill_capacity_bound is False
    assert s._pd_rotator.decode_next is False
    s.update_from_output(step, _output(decode))

    s.add_request(_duplex_request("prompt", 8, 2))
    # Upstream prefill throttling holds prefill unless prefill_capacity_bound is set.
    assert s._pd_rotator.select_phase(s, throttle_prefills=True) == ([], False, False)
    s.prefill_capacity_bound = True
    assert s._pd_rotator.select_phase(s, throttle_prefills=True) == ([decode], True, True)
    s.prefill_capacity_bound = False

    # Newly arriving prefill runs immediately after the prior decode-only step.
    assert s.schedule().num_scheduled_tokens == {"prompt": 8}


def test_split_prefill_decode_restores_eligibility_and_admission_after_failure(monkeypatch):
    s = _mock_rotation_scheduler(decode_next=True)
    assert s._pd_rotator is not None
    prompt, decode, _ = _setup_running_mixed(s)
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
    s = _mock_rotation_scheduler(decode_next=True)
    assert s._pd_rotator is not None
    prompt, decode, (seeded, *_) = _setup_running_mixed(s)
    seeded.sampling_params.seed = 42
    seeded.sampling_params.extra_args = {"omni_user_seed": True}
    s.waiting.add_request(seeded)
    prepare_schedule_boundary(monkeypatch, s)
    seen: list[list[str]] = []
    monkeypatch.setattr(VLLMScheduler, "schedule", _make_book(seen, include_waiting=False))

    s.schedule()
    assert seen == [[prompt.request_id, decode.request_id]]
    assert s._pd_rotator.decode_next is True


@pytest.mark.parametrize(
    "prompt_len,max_tokens,in_flight",
    [pytest.param(8, 2, 2, id="output-limit"), pytest.param(63, 20, 1, id="context-limit")],
)
def test_split_prefill_decode_skips_exhausted_async_decode(prompt_len, max_tokens, in_flight):
    s = _real_scheduler(mode="allow", num_blocks=8, max_model_len=64, async_scheduling=True)
    s._pd_rotator = LocalPDRotator()
    decode = _duplex_request("decode", prompt_len, max_tokens)
    s.add_request(decode)
    for _ in range(in_flight):
        assert "decode" in s.schedule().num_scheduled_tokens
    assert decode.num_output_placeholder_steps == in_flight
    s._pd_rotator.decode_next = True
    s.add_request(_duplex_request("prompt", 8, 2))
    assert s.schedule().num_scheduled_tokens == {"prompt": 8}


@pytest.mark.parametrize(
    "reserve_full,watermark,lookahead,prompt_len,max_batched,required",
    [
        pytest.param(True, 1, 0, 24, 8, 2, id="full"),
        pytest.param(False, 1, 0, 24, 8, 1, id="chunk-watermark"),
        pytest.param(True, 1, 4, 16, 32, 2, id="full-lookahead"),
    ],
)
def test_split_prefill_decode_waits_for_kv_capacity(
    reserve_full, watermark, lookahead, prompt_len, max_batched, required
):
    s = _real_scheduler(mode="allow", num_blocks=2 + required + watermark, max_num_batched_tokens=max_batched)
    s._pd_rotator = LocalPDRotator()
    s.scheduler_reserve_full_isl = reserve_full
    s.num_lookahead_tokens = lookahead
    s.kv_cache_manager.watermark_blocks = watermark
    decode = _add_running_decode(s)
    s.add_request(_duplex_request("prompt", prompt_len, 2))
    s._pd_rotator.decode_next = False

    pool = s.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == required + watermark - 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == required + watermark
    assert s.schedule().num_scheduled_tokens == {"prompt": min(prompt_len, max_batched)}


def test_split_prefill_decode_full_isl_respects_non_chunked_budget():
    s = _real_scheduler(mode="allow", num_blocks=8, max_num_batched_tokens=8)
    s._pd_rotator = LocalPDRotator()
    s.scheduler_reserve_full_isl = True
    s.scheduler_config.enable_chunked_prefill = False
    _add_running_decode(s, prompt_len=4)
    s.add_request(_duplex_request("too_long", 12, 2))
    s._pd_rotator.decode_next = False
    assert s.schedule().num_scheduled_tokens == {"decode": 1}


def test_split_prefill_decode_skips_preempted_stale_output():
    s = _real_scheduler(mode="allow", num_blocks=8, max_model_len=64, async_scheduling=True)
    s._pd_rotator = LocalPDRotator()
    decode = _add_running_decode(s, max_tokens=8)
    stale = _duplex_request("stale", 8, 8)
    stale.status = RequestStatus.PREEMPTED
    stale.drop_stale_output = False
    stale.num_stale_output_tokens = 1
    s.requests[stale.request_id] = stale
    s.waiting.add_request(stale)
    s._pd_rotator.decode_next = False

    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    s.add_request(_duplex_request("ready", 8, 2))
    assert s.schedule().num_scheduled_tokens == {"ready": 8}


def test_split_prefill_decode_accounts_for_pad_spec_decode_on_one_token_resume():
    s = _real_scheduler(mode="allow", num_blocks=5, max_num_batched_tokens=32)
    s._pd_rotator = LocalPDRotator()
    s.num_spec_tokens = 7
    s.dynamic_sd_lookup = None
    s.kv_cache_manager.watermark_blocks = 1
    decode = _add_running_decode(s)
    resumed = _duplex_request("resumed", 15, 4)
    s.add_request(resumed)
    s._pd_rotator.decode_next = False
    s.update_from_output(s.schedule(), _output(resumed))
    s.running.remove(resumed)
    resumed.status = RequestStatus.WAITING
    resumed.num_computed_tokens = 15
    resumed._all_token_ids = list(resumed.prompt_token_ids) + [1]
    resumed.prompt_token_ids = list(resumed._all_token_ids)
    resumed.num_prompt_tokens = 16
    s.waiting.add_request(resumed)
    s._pd_rotator.decode_next = False

    pool = s.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    assert pool.get_num_free_blocks() == 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"decode": 1}
    s.update_from_output(step, _output(decode))

    pool.free_blocks(held)
    assert pool.get_num_free_blocks() == 2
    assert s.schedule().num_scheduled_tokens == {"resumed": 8}


def test_prefill_admission_limit_keeps_live_streams_and_restores_capacity():
    s = _rotation_scheduler(max_num_seqs=8, model_arch="MiniCPMO55OmniForConditionalGeneration")
    s.vllm_config.additional_config["minicpmo_duplex_max_prefill_admissions"] = 1
    s._pd_rotator = LocalPDRotator.from_vllm_config(s.vllm_config)
    capacity = s.max_num_active_reqs
    s.add_request(_duplex_request("one"))
    s.add_request(_duplex_request("two"))
    s.num_waiting_for_streaming_input = 2
    with pytest.raises(RuntimeError, match="injected"):
        with s._pd_rotator.step(s, False):
            assert s.max_num_active_reqs == 3
            raise RuntimeError("injected")
    assert s.max_num_active_reqs == capacity
    first = s.schedule()
    assert list(first.num_scheduled_tokens) == ["one"]
    assert s.max_num_active_reqs == capacity
    assert [r.request_id for r in s.waiting] == ["two"]


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_prefill_admission_limit_must_be_positive(limit):
    s = _rotation_scheduler()
    s.vllm_config.additional_config["minicpmo_duplex_max_prefill_admissions"] = limit
    with pytest.raises(ValueError, match="positive integer"):
        LocalPDRotator.from_vllm_config(s.vllm_config)


def test_decode_budget_runs_consecutive_decodes_before_prefill(monkeypatch):
    s = _mock_rotation_scheduler(decode_next=True)
    s._pd_rotator = LocalPDRotator(decode_next=True, decode_budget=3)
    chunk, decode, (new, _) = _setup_running_mixed(s)
    s.waiting.add_request(new)
    prepare_schedule_boundary(monkeypatch, s)
    seen: list[list[str]] = []
    monkeypatch.setattr(VLLMScheduler, "schedule", _make_book(seen))

    for _ in range(5):
        s.schedule()
    assert seen == [
        [decode.request_id],
        [decode.request_id],
        [decode.request_id],
        [chunk.request_id, new.request_id],
        [decode.request_id],
    ]


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_decode_budget_must_be_positive(budget):
    s = _rotation_scheduler()
    s.vllm_config.additional_config["minicpmo_duplex_pd_decode_budget"] = budget
    with pytest.raises(ValueError, match="positive integer"):
        LocalPDRotator.from_vllm_config(s.vllm_config)


def test_decode_budget_does_not_starve_prefill_after_throttle_or_deferred_admission(monkeypatch):
    # Case 1: upstream throttle_prefills=True when decode_next=False must NOT charge the
    # decode budget or flip decode_next=True; once throttle clears, prefill runs immediately.
    s = _rotation_scheduler()
    s._pd_rotator = LocalPDRotator(decode_next=False, decode_budget=4)
    _add_running_decode(s, max_tokens=8)
    s._pd_rotator.decode_next = False
    s.add_request(_duplex_request("ready", 8, 2))

    with s._pd_rotator.step(s, throttle_prefills=True):
        pass
    assert s._pd_rotator.decode_next is False
    assert s._pd_rotator._consecutive_decodes == 0
    assert s.schedule().num_scheduled_tokens == {"ready": 8}

    # Case 2: waiting prompt deferred on encoder (hold_admission=True, ready=False)
    # must NOT charge the decode budget or flip decode_next=True.
    s2 = _rotation_scheduler()
    s2._pd_rotator = LocalPDRotator(decode_next=False, decode_budget=4)
    decode2 = _add_running_decode(s2, max_tokens=8)
    s2._pd_rotator.decode_next = False
    s2.add_request(_duplex_request("enc_wait", 8, 2))
    ready_flag = False
    monkeypatch.setattr(s2, "_encoder_input_ready_for_admission", lambda req: ready_flag)

    step1 = s2.schedule()
    assert step1.num_scheduled_tokens == {decode2.request_id: 1}
    assert s2._pd_rotator.decode_next is False
    assert s2._pd_rotator._consecutive_decodes == 0
    s2.update_from_output(step1, _output(decode2))

    ready_flag = True
    step2 = s2.schedule()
    assert step2.num_scheduled_tokens == {"enc_wait": 8}
