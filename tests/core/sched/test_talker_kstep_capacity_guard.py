# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Capacity guard on the Talker K-step draft drop (PR #7929 review).

A busy stream keeps a request queued on most steps. Treating "something is
waiting" as "a prefill row joins this step" cleared the Talker's continuation
drafts on nearly every decode step, so a large share of steps ran the
single-frame path. vLLM only admits a waiting request while
``len(running) + num_waiting_for_streaming_input < max_num_running_reqs``
(vllm v1/core/sched/scheduler.py:864), so a full running batch admits
nothing and its uniform decode spans may keep the drafts.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from vllm.config import DeviceConfig, SpeculativeConfig
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

from tests.core.sched.test_generation_scheduler_init import _config
from tests.core.sched.test_minicpmo_terminal_row import _Request
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler, VLLMScheduler
from vllm_omni.core.sched.talker_kstep_stats import TalkerKStepStats

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _req(spec_token_ids: list[int], *, num_computed_tokens: int = 100, num_tokens: int = 101) -> SimpleNamespace:
    return SimpleNamespace(
        spec_token_ids=list(spec_token_ids),
        num_computed_tokens=num_computed_tokens,
        num_tokens=num_tokens,
        prompt_token_ids=[0] * 50,
    )


def _sched(*, running: list, waiting: list, max_num_running_reqs: int | None, num_spec_tokens: int = 7):
    sched = SimpleNamespace(
        _talker_kstep_armed=lambda: True,
        num_spec_tokens=num_spec_tokens,
        max_model_len=4096,
        num_waiting_for_streaming_input=0,
        running=running,
        waiting=waiting,
    )
    if max_num_running_reqs is not None:
        sched.max_num_running_reqs = max_num_running_reqs
    sched._talker_waiting_prefill_may_run = lambda: OmniARScheduler._talker_waiting_prefill_may_run(sched)
    return sched


def test_waiting_admitted_drops_the_drafts():
    """Capacity available: the waiting prefill joins the step, spans would be
    uneven, so the K-step drafts must be dropped."""
    running = [_req([1, 2, 3, 4, 5, 6, 7]), _req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=8)
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [] for req in running)


def test_full_running_batch_keeps_the_drafts():
    """Capacity full: nothing new is admitted, the step is a pure decode batch
    with uniform spans, and the K-step drafts survive."""
    running = [_req([1, 2, 3, 4, 5, 6, 7]) for _ in range(4)]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=4)
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [1, 2, 3, 4, 5, 6, 7] for req in running)


def test_waiting_for_streaming_input_counts_towards_capacity():
    """vLLM counts the streaming-waiting requests in the same guard, so they
    can fill the batch on their own."""
    running = [_req([1, 2, 3]) for _ in range(3)]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=4)
    sched.num_waiting_for_streaming_input = 1
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [1, 2, 3] for req in running)


def test_no_waiting_keeps_the_drafts():
    running = [_req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8)
    assert sched._talker_waiting_prefill_may_run() is False
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == [1, 2, 3, 4, 5, 6, 7]


def test_chunked_prefill_row_in_running_still_drops_the_drafts():
    """A running request that is still consuming its prompt (a streaming or
    chunked input) puts a foreign row width in the batch regardless of the
    waiting queue, so the drafts go."""
    running = [
        _req([1, 2, 3, 4, 5, 6, 7]),
        _req([1, 2, 3, 4, 5, 6, 7], num_computed_tokens=10, num_tokens=60),
    ]
    sched = _sched(running=running, waiting=[], max_num_running_reqs=8)
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert all(req.spec_token_ids == [] for req in running)


def test_unknown_capacity_keeps_the_pre_drop_behaviour():
    """No capacity information: assume the waiting request joins, which is
    the direction that cannot feed the runner a mixed span."""
    running = [_req([1, 2, 3, 4, 5, 6, 7])]
    sched = _sched(running=running, waiting=[object()], max_num_running_reqs=None)
    assert sched._talker_waiting_prefill_may_run() is True
    OmniARScheduler._drop_talker_drafts_if_prefill_pending(sched)
    assert running[0].spec_token_ids == []


def _dynamic_sched(*, device="cuda", eager=True):
    sched = _sched(running=[], waiting=[], max_num_running_reqs=16)
    sched.num_spec_tokens = 7
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

    config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=7,
        prompt_lookup_min=1,
        prompt_lookup_max=1,
        num_speculative_tokens_per_batch_size=[[1, 1, 7], [2, 2, 3], [3, 16, 0]],
    )
    sched.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
        config.num_speculative_tokens_per_batch_size, 16, config.num_speculative_tokens
    )
    sched.vllm_config = SimpleNamespace(
        device_config=SimpleNamespace(device_type=device),
        model_config=SimpleNamespace(enforce_eager=eager),
    )
    return sched


def _booked_output(widths):
    return SimpleNamespace(
        num_scheduled_tokens={rid: n + 1 for rid, n in enumerate(widths)},
        scheduled_spec_decode_tokens={rid: list(range(n)) for rid, n in enumerate(widths)},
        total_num_scheduled_tokens=sum(n + 1 for n in widths),
        num_spec_tokens_to_schedule=7,
    )


def test_dynamic_cuda_trims_current_step_not_only_next_proposal():
    sched = _dynamic_sched()
    output = _booked_output([7, 7])
    OmniARScheduler._enforce_kstep_span_uniformity(sched, output)
    assert output.num_scheduled_tokens == {0: 4, 1: 4}
    assert output.scheduled_spec_decode_tokens == {0: [0, 1, 2], 1: [0, 1, 2]}
    assert output.total_num_scheduled_tokens == 8
    assert output.num_spec_tokens_to_schedule == 3
    # The schedule() backstop must not change the already-booked output.
    OmniARScheduler._enforce_kstep_span_uniformity(sched, output)
    assert output.total_num_scheduled_tokens == 8


def test_dynamic_cuda_can_return_to_full_k_on_next_step():
    sched = _dynamic_sched()
    short = _booked_output([7, 7])
    OmniARScheduler._enforce_kstep_span_uniformity(sched, short)
    full = _booked_output([7])
    OmniARScheduler._enforce_kstep_span_uniformity(sched, full)
    assert full.num_scheduled_tokens == {0: 8}
    assert full.num_spec_tokens_to_schedule == 7


def test_dynamic_cuda_zero_drafts_books_single_frames():
    output = _booked_output([7, 7, 7])
    OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(), output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1, 2: 1}
    assert output.scheduled_spec_decode_tokens == {}
    assert output.total_num_scheduled_tokens == 3
    assert output.num_spec_tokens_to_schedule == 0


def test_dynamic_cuda_insufficient_budget_keeps_single_frame_fallback():
    output = _booked_output([7, 2])
    OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(), output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1}
    assert output.scheduled_spec_decode_tokens == {}


def test_dynamic_cuda_does_not_trim_prefill_rows():
    output = _booked_output([7])
    output.num_scheduled_tokens[1] = 20
    output.total_num_scheduled_tokens += 20
    OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(), output)
    assert output.num_scheduled_tokens == {0: 1, 1: 20}
    assert output.total_num_scheduled_tokens == 21


def test_dynamic_lookup_does_not_enable_narrow_static_graph_or_npu():
    for device, eager in [("cuda", False), ("npu", True)]:
        output = _booked_output([7, 7])
        OmniARScheduler._enforce_kstep_span_uniformity(_dynamic_sched(device=device, eager=eager), output)
        assert output.num_scheduled_tokens == {0: 8, 1: 8}
        assert output.num_spec_tokens_to_schedule == 7


def test_dynamic_width_is_booked_by_real_upstream_accounting():
    @dataclass(eq=False)
    class RequestState:
        num_computed_tokens: int
        num_in_flight_tokens: int
        num_tokens: int
        num_output_placeholders: int
        use_structured_output: bool
        # The pinned schedule() body frees consumed encoder inputs at
        # schedule time and reads this attribute on every request; a text-only
        # Talker session carries the disabled default.
        has_encoder_inputs: bool = False

    sched = object.__new__(OmniARScheduler)
    fixture = _dynamic_sched()
    sched.vllm_config = fixture.vllm_config
    sched.dynamic_sd_lookup = fixture.dynamic_sd_lookup
    sched.num_spec_tokens = fixture.num_spec_tokens
    sched._talker_kstep_armed = lambda: True
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.requests = {
        rid: RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            num_output_placeholders=0,
            use_structured_output=False,
        )
        for rid in range(2)
    }
    output = _booked_output([7, 7])
    output.has_structured_output_requests = False
    sched._update_after_schedule(output)
    assert [r.num_computed_tokens for r in sched.requests.values()] == [104, 104]
    assert [r.num_in_flight_tokens for r in sched.requests.values()] == [4, 4]
    assert output.total_num_scheduled_tokens == 8


def test_draftless_mixed_batch_keeps_prefill_span():
    sched = _sched(running=[], waiting=[], max_num_running_reqs=4)
    output = _booked_output([7, 0])
    output.scheduled_spec_decode_tokens.clear()
    OmniARScheduler._enforce_kstep_span_uniformity(sched, output)
    assert output.num_scheduled_tokens == {0: 8, 1: 1}
    assert output.total_num_scheduled_tokens == 9


@pytest.mark.parametrize("with_decode_peer", [False, True])
def test_resumed_single_token_condition_is_not_booked_as_kstep_decode(with_decode_peer):
    """A Venus audio-bos flush has one new prompt row, not sixteen codec rows."""

    @dataclass(eq=False)
    class RequestState:
        num_computed_tokens: int
        num_in_flight_tokens: int
        num_tokens: int
        prompt_token_ids: list[int]
        num_output_placeholders: int
        use_structured_output: bool
        # Read on every scheduled request by the pinned _update_after_schedule;
        # Request derives it from mm_features, empty for these text-only rows.
        has_encoder_inputs: bool = False

    sched = object.__new__(OmniARScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 15
    sched.defer_block_free = False
    sched._inflight_prefills = set()
    sched.requests = {
        0: RequestState(
            num_computed_tokens=146,
            num_in_flight_tokens=0,
            num_tokens=147,
            prompt_token_ids=[0] * 147,
            num_output_placeholders=0,
            use_structured_output=False,
        )
    }
    if with_decode_peer:
        sched.requests[1] = RequestState(
            num_computed_tokens=100,
            num_in_flight_tokens=0,
            num_tokens=101,
            prompt_token_ids=[0] * 50,
            num_output_placeholders=0,
            use_structured_output=False,
        )
    stats = sched._talker_kstep_stats = TalkerKStepStats(interval=10)
    output = _booked_output([15] * len(sched.requests))
    output.has_structured_output_requests = False
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == dict.fromkeys(sched.requests, 1)
    assert output.scheduled_spec_decode_tokens == {}
    assert sched.requests[0].num_computed_tokens == 147
    assert all(r.num_in_flight_tokens == 1 for r in sched.requests.values())
    # The schedule() backstop sees already-advanced counts and stays idempotent.
    sched._enforce_kstep_span_uniformity(output)
    assert output.total_num_scheduled_tokens == len(sched.requests)
    assert stats.steps == stats.frames == int(with_decode_peer)
    assert stats.fallbacks == ({"mixed_prefill": 1} if with_decode_peer else {})
    assert stats.paths == ({"post_prompt": 1} if with_decode_peer else {})
    # The next codec decode can still use the configured K-step width.
    for request in sched.requests.values():
        request.num_tokens = request.num_computed_tokens + 1
        request.num_in_flight_tokens = 0
    decode = _booked_output([15] * len(sched.requests))
    decode.has_structured_output_requests = False
    sched._update_after_schedule(decode)
    assert decode.num_scheduled_tokens == dict.fromkeys(sched.requests, 16)
    assert sched.requests[0].num_computed_tokens == 163
    assert stats.steps == 1 + int(with_decode_peer)
    assert stats.frames == 16 + int(with_decode_peer)


def test_generation_scheduler_folds_drafts_before_booking(monkeypatch):
    from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler, VLLMScheduler

    sched = OmniGenerationScheduler.__new__(OmniGenerationScheduler)
    sched._talker_kstep_armed = lambda: True
    sched.num_spec_tokens = 7
    output = _booked_output([7, 0])
    del output.scheduled_spec_decode_tokens[1]
    output.num_scheduled_tokens[1] = 5
    booked = []
    monkeypatch.setattr(
        VLLMScheduler, "_update_after_schedule", lambda self, step: booked.append(step.total_num_scheduled_tokens)
    )
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 5}
    assert output.scheduled_spec_decode_tokens == {}
    assert booked == [6]


@pytest.fixture
def talker_config(monkeypatch, mocker):
    def upstream_init(self, config):
        self.vllm_config = config
        self.max_num_running_reqs = config.scheduler_config.max_num_seqs
        self.kv_cache_manager = mocker.Mock(spec=KVCacheManager)

    monkeypatch.setattr(VLLMScheduler, "__init__", upstream_init)
    mocker.patch("vllm_omni.core.sched.omni_ar_scheduler.install_decode_allocate_fast_path")
    config = _config()
    config.model_config.model_stage = "tts"
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=12, prompt_lookup_min=1, prompt_lookup_max=1
    )
    return config


@pytest.mark.parametrize(
    ("interval", "override", "expected"),
    [(None, None, None), (0, None, None), (2, None, 2), (2, 0, None), (2, 10, 10)],
)
def test_kstep_stats_interval(talker_config, interval, override, expected):
    if interval is not None:
        talker_config.additional_config = {"talker_kstep_stats_interval": interval}
    if override is not None:
        talker_config.model_config.stage_connector_config["extra"]["talker_kstep_stats_interval"] = override

    stats = OmniARScheduler(talker_config)._talker_kstep_stats
    if expected is None:
        assert stats is None
    else:
        assert stats.interval == expected
        assert stats.steps == stats.frames == 0


def test_kstep_stats_interval_ignored_by_thinker(talker_config):
    talker_config.model_config.model_stage = "llm"
    talker_config.model_config.architecture = "MiniCPMO55OmniForConditionalGeneration"
    talker_config.additional_config = {"talker_kstep_stats_interval": 1}
    assert OmniARScheduler(talker_config)._talker_kstep_stats is None


@pytest.mark.parametrize("stage", ["llm", "tts"])
@pytest.mark.parametrize("preempted", [False, True])
def test_kstep_stats_exclude_terminal_draft_trimming(talker_config, monkeypatch, stage, preempted):
    model = talker_config.model_config
    model.model_arch = model.architecture = "MiniCPMO45OmniForConditionalGeneration"
    model.model_stage = stage
    model.stage_id = 0 if stage == "llm" else 1
    model.session_mode = "turn"
    model.async_chunk = False
    talker_config.device_config = DeviceConfig(device="cpu")
    talker_config.additional_config = {"talker_kstep_stats_interval": 1}
    monkeypatch.setattr(VLLMScheduler, "_update_after_schedule", lambda self, step: None)
    sched = OmniARScheduler(talker_config)
    sched.max_model_len = 4096
    sched.num_sampled_tokens_per_step = 1
    sched.num_spec_tokens = talker_config.speculative_config.num_speculative_tokens

    stopped = _Request(request_id="stop", status=RequestStatus.FINISHED_LENGTH_CAPPED)
    if preempted:
        stopped.num_computed_tokens = 0
    finished = sched._defer_minicpmo45_terminal_row(stopped, preempted=preempted)
    assert finished is (stage == "tts")
    if finished:
        assert not sched._minicpmo45_terminal_rows
        first = _Request(request_id="live")
    else:
        first = stopped
        first.status = RequestStatus.RUNNING
        first.num_computed_tokens = first.num_tokens - 1

    sched.requests = {first.request_id: first, "peer": _Request(request_id="peer")}
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = dict.fromkeys(sched.requests, 13)
    output.scheduled_spec_decode_tokens = {rid: [1] * 12 for rid in sched.requests}
    output.total_num_scheduled_tokens = 26
    sched._update_after_schedule(output)

    stats = sched._talker_kstep_stats
    if stage == "llm":
        assert output.num_scheduled_tokens == {"stop": 1, "peer": 13}
        assert stats is None
    else:
        assert output.num_scheduled_tokens == {"live": 13, "peer": 13}
        assert (stats.steps, stats.frames) == (1, 13)
        assert not stats.fallbacks


def test_kstep_stats_interval_requires_multiframe_decode(talker_config):
    talker_config.speculative_config = None
    talker_config.additional_config = {"talker_kstep_stats_interval": 1}
    assert OmniARScheduler(talker_config)._talker_kstep_stats is None


@pytest.mark.parametrize("interval", [True, False, -1, 0.0, 1.5, "1", "", None, []])
def test_kstep_stats_interval_rejects_invalid_values(talker_config, interval):
    talker_config.additional_config = {"talker_kstep_stats_interval": interval}
    with pytest.raises(ValueError, match="talker_kstep_stats_interval"):
        OmniARScheduler(talker_config)


def test_kstep_stats_interval_rejects_empty_connector_override(talker_config):
    talker_config.additional_config = {"talker_kstep_stats_interval": 2}
    talker_config.model_config.stage_connector_config["extra"]["talker_kstep_stats_interval"] = ""
    with pytest.raises(ValueError, match="talker_kstep_stats_interval"):
        OmniARScheduler(talker_config)


@pytest.fixture
def measured_talker(talker_config, monkeypatch):
    monkeypatch.setattr(VLLMScheduler, "_update_after_schedule", lambda self, step: None)
    talker_config.additional_config = {"talker_kstep_stats_interval": 2}
    sched = OmniARScheduler(talker_config)
    sched.num_spec_tokens = talker_config.speculative_config.num_speculative_tokens
    sched.max_model_len = 4096
    sched.waiting = []
    sched.requests = {i: _req([1] * 12) for i in range(3)}
    for rid, req in sched.requests.items():
        req.request_id = rid
    sched.running = list(sched.requests.values())
    return sched


def test_kstep_stats_count_steps_not_rows_or_backstop_calls(measured_talker, mocker):
    sched = measured_talker
    log = mocker.patch("vllm_omni.core.sched.talker_kstep_stats.logger.info")
    full = _booked_output([12, 12])
    sched._update_after_schedule(full)
    sched._enforce_kstep_span_uniformity(full)
    log.assert_not_called()

    mixed = _booked_output([12, 12, 19])
    del mixed.scheduled_spec_decode_tokens[2]
    sched.requests[2].num_computed_tokens = 0
    sched._update_after_schedule(mixed)
    sched._enforce_kstep_span_uniformity(mixed)
    assert mixed.num_scheduled_tokens == {0: 1, 1: 1, 2: 20}
    assert mixed.total_num_scheduled_tokens == 22
    log.assert_called_once()
    assert log.call_args.args[1:] == (2, 14, 7.0, 0, {"mixed_prefill": 1}, {"post_rewrite": 1})


@pytest.mark.parametrize("reason", ["context_limit", "prefill_pending", "span_mismatch"])
def test_kstep_stats_preserve_pre_schedule_reason(measured_talker, reason):
    sched = measured_talker
    if reason == "context_limit":
        sched.running = sched.running[:1]
        sched.max_model_len = 113
    elif reason == "prefill_pending":
        sched.waiting = [object()]
    else:
        sched.running[1].num_tokens = 102
    sched._drop_talker_drafts_if_prefill_pending()
    if reason == "context_limit":
        output = _booked_output([11])
    else:
        assert not sched.running[0].spec_token_ids
        output = _booked_output([0])
        output.scheduled_spec_decode_tokens.clear()
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: 1}
    sched._update_after_schedule(output)
    assert sched._talker_kstep_stats.fallbacks == {reason: 1, "no_drafts": 1}
    path = "post_rewrite" if reason == "context_limit" else "pre_clear"
    assert sched._talker_kstep_stats.paths == {path: 1, "no_change": 1}


def test_kstep_stats_skip_empty_and_attribute_final_span_rewrite(measured_talker):
    sched = measured_talker
    sched.waiting = [object()]
    sched._drop_talker_drafts_if_prefill_pending()
    sched._update_after_schedule(_booked_output([]))
    sched._update_after_schedule(_booked_output([12, 5]))
    stats = sched._talker_kstep_stats
    assert stats.steps == stats.frames == 1
    assert stats.fallbacks == {"span_mismatch": 1}
    assert stats.paths == {"post_rewrite": 1}


def test_kstep_stats_dynamic_policy_is_not_a_fallback(measured_talker):
    sched = measured_talker
    dynamic = _dynamic_sched()
    sched.vllm_config.device_config = dynamic.vllm_config.device_config
    sched.vllm_config.model_config.enforce_eager = True
    sched.dynamic_sd_lookup = dynamic.dynamic_sd_lookup
    sched._update_after_schedule(_booked_output([12, 12]))
    single = _booked_output([12, 12, 12])
    sched._update_after_schedule(single)
    assert not single.scheduled_spec_decode_tokens
    sched._update_after_schedule(single)
    stats = sched._talker_kstep_stats
    assert (stats.steps, stats.frames, stats.dynamic_single) == (3, 4 + 1 + 1, 2)
    assert not stats.fallbacks and not stats.paths


@pytest.mark.parametrize("computed", [48, 50, 100])
@pytest.mark.parametrize("path", ["pre_clear", "post_rewrite"])
def test_kstep_stats_classify_one_and_two_by_prompt_progress(measured_talker, computed, path):
    sched = measured_talker
    peer = sched.requests[1]
    peer.num_computed_tokens = computed
    peer.num_tokens = computed + 2
    peer.spec_token_ids = []
    sched.running = sched.running[:2]
    if path == "pre_clear":
        sched._drop_talker_drafts_if_prefill_pending()
        output = _booked_output([0, 1])
        output.scheduled_spec_decode_tokens.clear()
    else:
        output = _booked_output([12, 1])
        del output.scheduled_spec_decode_tokens[1]
    sched._update_after_schedule(output)
    stats = sched._talker_kstep_stats
    assert output.num_scheduled_tokens == {0: 1, 1: 2}
    assert stats.steps == stats.frames == 1
    reason = "mixed_prefill" if computed < 50 else "span_mismatch"
    assert stats.fallbacks == {reason: 1}
    assert stats.paths == {path: 1}


def test_kstep_stats_clear_on_wide_decode_peer(measured_talker):
    sched = measured_talker
    sched.running = sched.running[:2]
    sched.requests[0].spec_token_ids = []
    sched.requests[1].num_tokens = 102
    sched._drop_talker_drafts_if_prefill_pending()
    assert not sched.requests[1].spec_token_ids
    output = _booked_output([0, 1])
    output.scheduled_spec_decode_tokens.clear()
    sched._update_after_schedule(output)
    assert sched._talker_kstep_stats.paths == {"pre_clear": 1}
    assert sched._talker_kstep_stats.fallbacks == {"span_mismatch": 1}


@pytest.mark.parametrize("cleared_elsewhere", [False, True])
def test_kstep_stats_guard_without_booked_clear(measured_talker, cleared_elsewhere):
    sched = measured_talker
    sched.waiting = [object()]
    sched.running = sched.running[:2] if cleared_elsewhere else sched.running[:1]
    sched.requests[0].spec_token_ids = []
    sched._drop_talker_drafts_if_prefill_pending()
    output = _booked_output([0])
    output.scheduled_spec_decode_tokens.clear()
    sched._update_after_schedule(output)
    assert sched._talker_kstep_stats.paths == {"no_change": 1}
    assert sched._talker_kstep_stats.fallbacks == {"no_drafts": 1}


def test_kstep_stats_both_guards_count_one_step(measured_talker):
    sched = measured_talker
    sched.running = sched.running[:1]
    sched.waiting = [object()]
    sched._drop_talker_drafts_if_prefill_pending()
    sched.requests[1].num_computed_tokens = 49
    output = _booked_output([0, 12])
    del output.scheduled_spec_decode_tokens[0]
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1}
    stats = sched._talker_kstep_stats
    assert stats.steps == stats.frames == 1
    assert stats.paths == {"pre_clear+post_prompt": 1}
    assert stats.fallbacks == {"mixed_prefill": 1}


def test_kstep_stats_pre_clear_and_post_rewrite_count_one_step(measured_talker, mocker):
    sched = measured_talker
    warning = mocker.patch("vllm_omni.core.sched.omni_scheduler_mixin.logger.warning")
    sched.running = sched.running[:1]
    sched.waiting = [sched.requests[1], sched.requests[2]]
    sched.requests[2].num_computed_tokens = 46
    sched.requests[2].num_tokens = 50
    sched.requests[2].spec_token_ids = []
    sched._drop_talker_drafts_if_prefill_pending()
    assert not sched.requests[0].spec_token_ids
    assert len(sched.requests[1].spec_token_ids) == 12

    output = _booked_output([0, 12, 3])
    output.scheduled_spec_decode_tokens = {1: sched.requests[1].spec_token_ids}
    sched._update_after_schedule(output)
    sched._enforce_kstep_span_uniformity(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 1, 2: 4}
    assert output.total_num_scheduled_tokens == 6
    assert not output.scheduled_spec_decode_tokens
    warning.assert_called_once()
    stats = sched._talker_kstep_stats
    assert stats.steps == stats.frames == 1
    assert stats.paths == {"pre_clear+post_rewrite": 1}
    assert stats.fallbacks == {"mixed_prefill": 1}


@pytest.mark.parametrize("waiting", [False, True])
def test_kstep_stats_same_mixed_batch_different_clear_points(measured_talker, mocker, waiting):
    sched = measured_talker
    warning = mocker.patch("vllm_omni.core.sched.omni_scheduler_mixin.logger.warning")
    sched.running = sched.running[:1]
    sched.waiting = [object(), object()] if waiting else []
    sched._drop_talker_drafts_if_prefill_pending()
    for rid, remaining in ((1, 5), (2, 4)):
        sched.requests[rid].num_computed_tokens = 50 - remaining
        sched.requests[rid].num_tokens = 50
    drafts = sched.requests[0].spec_token_ids
    output = _booked_output([len(drafts), 4, 3])
    output.scheduled_spec_decode_tokens = {0: drafts} if drafts else {}
    sched._update_after_schedule(output)
    assert output.num_scheduled_tokens == {0: 1, 1: 5, 2: 4}
    assert sched._talker_kstep_stats.fallbacks == {"mixed_prefill": 1}
    assert sched._talker_kstep_stats.paths == {"pre_clear" if waiting else "post_rewrite": 1}
    assert warning.call_count == int(not waiting)
