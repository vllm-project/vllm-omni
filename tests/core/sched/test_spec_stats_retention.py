# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.spec_decode.metrics import SpecDecodingStats

from vllm_omni.core.sched import omni_scheduler_mixin
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _draft(length, accepted):
    stats = SpecDecodingStats.new(3)
    stats.observe_draft_stats_per_req(length, accepted, length)
    return stats


@pytest.fixture(params=[OmniARScheduler, OmniGenerationScheduler])
def scheduler(request, monkeypatch):
    sched = request.param.__new__(request.param)
    sched.collect_stats = True
    sched.get_num_unfinished_requests = lambda: 1
    sched._last_stats_time = 10.0
    monkeypatch.setattr(omni_scheduler_mixin, "time", SimpleNamespace(monotonic=lambda: 10.5))
    monkeypatch.setattr(
        Scheduler,
        "make_stats",
        lambda self, spec, *_: SchedulerStats(spec_decoding_stats=spec) if self.collect_stats else None,
    )
    return sched


def _step(scheduler, spec=None):
    outputs: dict[int, EngineCoreOutputs] = {}
    scheduler._attach_scheduler_stats(outputs, spec, None, None, None)
    return outputs[0].scheduler_stats if outputs else None


def test_throttled_steps_include_position_counts_once(scheduler):
    first = SpecDecodingStats.new(3)
    first.observe_draft_stats_per_req(3, 2, 2)
    assert _step(scheduler, first) is None
    assert _step(scheduler) is None
    assert _step(scheduler, _draft(1, 0)) is None
    scheduler._last_stats_time -= 1
    report = _step(scheduler, _draft(2, 1))
    expected = SpecDecodingStats.new(3)
    expected.observe_draft_stats_per_req(3, 2, 2)
    expected.observe_draft_stats_per_req(1, 0, 1)
    expected.observe_draft_stats_per_req(2, 1, 2)
    assert report.spec_decoding_stats == expected

    scheduler._last_stats_time -= 1
    assert _step(scheduler).spec_decoding_stats is None


def test_idle_step_flushes_pending_drafts_without_waiting_for_another_request(scheduler):
    assert _step(scheduler, _draft(3, 1)) is None
    scheduler.get_num_unfinished_requests = lambda: 0
    assert _step(scheduler).spec_decoding_stats == _draft(3, 1)
    assert _step(scheduler) is None


def test_early_flush_keeps_next_regular_report_due(scheduler, monkeypatch):
    scheduler.get_num_unfinished_requests = lambda: 0
    assert _step(scheduler, _draft(2, 1)).spec_decoding_stats == _draft(2, 1)

    scheduler.get_num_unfinished_requests = lambda: 1
    monkeypatch.setattr(omni_scheduler_mixin.time, "monotonic", lambda: 11.0)
    assert _step(scheduler).spec_decoding_stats is None
    assert _step(scheduler) is None


def test_last_step_flushes_both_pending_and_current_drafts_once(scheduler):
    assert _step(scheduler, _draft(3, 2)) is None
    scheduler.get_num_unfinished_requests = lambda: 0
    expected = _draft(3, 2)
    expected.observe_draft_stats_per_req(2, 1, 2)
    assert _step(scheduler, _draft(2, 1)).spec_decoding_stats == expected
    assert _step(scheduler) is None


def test_disabled_stats_do_not_retain_drafts(scheduler):
    assert _step(scheduler, _draft(2, 1)) is None
    scheduler.collect_stats = False
    assert _step(scheduler, _draft(3, 2)) is None
    scheduler.collect_stats = True
    scheduler._last_stats_time -= 1
    assert _step(scheduler).spec_decoding_stats is None


def test_non_speculative_idle_step_remains_throttled(scheduler):
    scheduler.get_num_unfinished_requests = lambda: 0
    assert _step(scheduler) is None


def test_pending_drafts_are_local_to_each_replica(scheduler):
    other = object.__new__(type(scheduler))
    other.collect_stats = True
    other.get_num_unfinished_requests = lambda: 1
    other._last_stats_time = scheduler._last_stats_time
    assert _step(scheduler, _draft(3, 2)) is None
    assert _step(other, _draft(1, 1)) is None
    scheduler._last_stats_time -= 1
    other._last_stats_time -= 1
    assert _step(scheduler).spec_decoding_stats == _draft(3, 2)
    assert _step(other).spec_decoding_stats == _draft(1, 1)
