# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A MiniCPM-o 4.5 trim that needs a rebuild waits for the pause after the answer.

``Engine`` runs the real scheduler and the real worker input code and records the rows in the KV cache. Every case
says the same units to a session with the base policy, which rebuilds before the answer, and to one with the gap
policy, and compares what the next unit will attend to.
"""

from __future__ import annotations

import random

import pytest

from tests.helpers.duplex_window_engine import (
    CHUNK_EOS,
    CONTEXT,
    HIGH,
    LISTEN,
    LOW,
    SPEAK,
    Engine,
    fed_rows,
)
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler
from vllm_omni.core.sched.output import OmniChunkCommit
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.gap_rebuild import MiniCPMO45GapWindowPolicy
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import MiniCPMO45SchedulerWindowPolicy

# isort: off
from vllm.platforms import current_platform
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus
# isort: on

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ANSWER = 8

MODES = [
    pytest.param((OmniARScheduler, 0), id="sync"),
    pytest.param((OmniARAsyncScheduler, 0), id="async"),
    pytest.param((OmniARAsyncScheduler, 3), id="async-drafts"),
]


@pytest.fixture(autouse=True)
def _cpu_platform(monkeypatch):
    monkeypatch.setattr(current_platform, "device_type", "cpu")


@pytest.fixture
def engine(tmp_path_factory):
    def make(policy, mode=(OmniARScheduler, 0), **kwargs):
        return Engine(tmp_path_factory.mktemp("stage0"), policy, scheduler_cls=mode[0], drafts=mode[1], **kwargs)

    return make


@pytest.fixture
def pair(engine):
    def make(mode=(OmniARScheduler, 0), **kwargs):
        return (
            engine(MiniCPMO45SchedulerWindowPolicy(), mode, **kwargs),
            engine(MiniCPMO45GapWindowPolicy(), mode, **kwargs),
        )

    return make


def _script(seed: int, count: int) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(seed)
    units = []
    for index in range(count):
        text = [100 + rng.randrange(50) for _ in range(rng.randint(3, 15))]
        if index % 5 < 3:
            units.append((text, [LISTEN]))
        else:
            units.append((text, [SPEAK, *(60 + rng.randrange(30) for _ in range(rng.randint(1, 6))), CHUNK_EOS]))
    return units


def _rebuilds(engine: Engine) -> list[tuple[str, int, int]]:
    """Prefills from row zero after the first: whole-window rebuilds."""
    seen, found = set(), []
    for rid, start, end in engine.worker.prefilled:
        if start == 0 and rid in seen:
            found.append((rid, start, end))
        seen.add(rid)
    return found


def _is_due(engine: Engine, rid: str) -> bool:
    return bool(getattr(engine.request(rid), "_minicpmo45_trim_due", False))


def _rebuilding(engine: Engine, rid: str) -> bool:
    return bool(getattr(engine.request(rid), "_omni_window_rebuild", False))


def _say_until_due(engine: Engine, script, said: list, session: str = "a") -> str:
    """Say units until one crosses the high mark; that unit is answered, but its rebuild has not run a step."""
    for text, reply in script:
        rid = engine.append(session, text, reply)
        said.append((text, reply))
        while engine.step() or engine.in_flight:
            if _rebuilding(engine, rid):
                return rid
        if _is_due(engine, rid):
            return rid
    raise AssertionError("the script never crosses the high mark")


@pytest.mark.parametrize("mode", MODES)
def test_every_pause_ends_with_the_rows_of_the_base_policy(pair, mode):
    base, gap = pair(mode)
    said: list = []
    for text, reply in _script(0, 70):
        said.append((text, reply))
        for engine in (base, gap):
            rid = engine.say("a", text, reply)
            engine.check_in_sync(rid, "a")
        kept = len(getattr(gap.request(rid), "_minicpmo45_window_units", ()))
        assert gap.attended(rid) == fed_rows(said, len(said) - 1 - kept)
        assert gap.attended(rid) == base.attended(rid)
        assert gap.blocks(rid) <= base.blocks(rid)
        assert not gap.scheduler._inflight_prefills

    assert len(_rebuilds(gap)) == len(_rebuilds(base)) > 3
    assert gap.worker.sampled == base.worker.sampled
    assert gap.segments(rid) == base.segments(rid)


@pytest.mark.parametrize("mode", MODES)
def test_dropped_units_stay_open_to_a_playback_rollback(pair, mode):
    base, gap = pair(mode)
    for text, reply in _script(0, 40):
        for engine in (base, gap):
            rid = engine.say("a", text, reply, playback_rollback_floor_seq=1)
        checkpoints = [getattr(e.request(rid), "_minicpmo45_evicted_previous", {}) for e in (base, gap)]
        histories = [e.worker.helper.sessions["a"].evicted_sampling_history for e in (base, gap)]
        assert checkpoints[0] == checkpoints[1]
        assert histories[0] == histories[1]
        assert histories[1].keys() == checkpoints[1].keys()
    assert len(histories[1]) > 3


@pytest.mark.parametrize("mode", MODES)
def test_no_answer_waits_for_a_rebuild(pair, mode):
    base, gap = pair(mode)
    longest: dict = {}
    for engine in (base, gap):
        for text, reply in _script(1, 60):
            before = len(engine.outputs)
            first = len(engine.worker.prefilled)
            engine.append("a", text, reply)
            while len(engine.outputs) == before:
                engine.step()
            for _, start, end in engine.worker.prefilled[first:]:
                longest[engine] = max(longest.get(engine, 0), end - start)
            engine.run()
        assert _rebuilds(engine)
    assert longest[base] > LOW - 20
    assert longest[gap] <= len(CONTEXT) + 1 + 15


def test_rebuild_adds_no_event_to_the_next_answer(pair):
    base, gap = pair()
    for engine in (base, gap):
        engine.scheduler.collect_stats = True
        engine.scheduler.make_stats = lambda *args, **kwargs: None
        for text, reply in _script(1, 60):
            engine.say("a", text, reply)
        assert _rebuilds(engine)
    events = [[[event.type for event in out.events or ()] for out in engine.outputs] for engine in (base, gap)]
    assert events[0] == events[1]
    assert any(events[0])


def test_unit_that_arrives_in_the_last_rebuild_step_starts_with_pipeline_parallelism(engine):
    """There, vLLM schedules nothing after an idle step until that step or one with tokens is read."""
    gap = engine(MiniCPMO45GapWindowPolicy(), (OmniARAsyncScheduler, 0))
    gap.scheduler.skip_idle_steps = True
    rid = _say_until_due(gap, _script(1, 60), [])
    gap.step()
    assert gap.in_flight and _rebuilding(gap, rid)
    gap.append("a", [100, 101], [LISTEN])
    gap.step()
    assert not gap.in_flight and gap.scheduler.should_schedule()


def test_step_with_tokens_ends_the_wait_after_an_idle_step(engine):
    gap = engine(MiniCPMO45GapWindowPolicy())
    gap.scheduler.skip_idle_steps = True
    rid = gap.append("a", [100, 101], [SPEAK, 60, CHUNK_EOS])
    working = gap.scheduler.schedule()
    result = gap.worker.execute(working, {rid: 0})
    idle = gap.scheduler.schedule()
    assert working.num_scheduled_tokens and not idle.num_scheduled_tokens
    assert not gap.scheduler.should_schedule()
    gap.scheduler.update_from_output(working, result)
    assert gap.scheduler.should_schedule()


def test_unit_that_crosses_the_mark_is_answered_with_the_long_context(engine):
    gap = engine(MiniCPMO45GapWindowPolicy())
    said: list = []
    rid = _say_until_due(gap, _script(2, 40), said)
    assert gap.worker.kv[rid][: len(fed_rows(said, 0))] == fed_rows(said, 0)
    assert len(fed_rows(said, 0)) > HIGH - 20
    gap.run()
    assert LOW - 20 < gap.request(rid).num_computed_tokens <= LOW + ANSWER


@pytest.mark.parametrize("mode", MODES)
def test_input_that_never_pauses_is_trimmed_before_the_answer(pair, mode):
    base, gap = pair(mode)
    script = _script(3, 80)
    for engine in (base, gap):
        rid = engine.append("a", *script[0])
        for text, reply in script[1:]:
            engine.append("a", text, reply)
            while engine.request(rid).streaming_queue:
                engine.step()
                assert engine.request(rid).num_tokens < HIGH + 60
        engine.run()
        engine.check_in_sync(rid, "a")
    assert _rebuilds(gap)
    assert [text for text, _ in gap.segments(rid)] == [text for text, _ in base.segments(rid)]


def test_long_context_that_would_not_fit_is_trimmed_before_the_answer(pair):
    base, gap = pair(max_model_len=HIGH + 16)
    for text, reply in _script(4, 60):
        for engine in (base, gap):
            rid = engine.say("a", text, reply)
            engine.check_in_sync(rid, "a")
        assert gap.attended(rid) == base.attended(rid)
    assert gap.worker.prefilled == base.worker.prefilled


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("steps", [0, 2])
def test_unit_that_arrives_during_a_rebuild_waits_for_it(pair, mode, steps):
    base, gap = pair(mode, token_budget=24)
    script = _script(5, 60)
    said: list = []
    rid = _say_until_due(gap, script, said)
    for _ in range(steps):
        gap.step()
    assert _rebuilding(gap, rid)
    for text, reply in script[: len(said)]:
        base.say("a", text, reply)
    for text, reply in script[len(said) : len(said) + 4]:
        for engine in (base, gap):
            engine.say("a", text, reply)
            engine.check_in_sync(rid, "a")
        assert gap.attended(rid) == base.attended(rid)
    assert gap.worker.sampled == base.worker.sampled
    assert gap.segments(rid) == base.segments(rid)


@pytest.mark.parametrize("mode", MODES)
def test_two_sessions(pair, mode):
    base, gap = pair(mode, token_budget=48)
    scripts = {"a": _script(6, 60), "b": _script(7, 60)}
    for index in range(60):
        for engine in (base, gap):
            rids = [engine.append(session, *script[index]) for session, script in scripts.items()]
            engine.run()
            for rid, session in zip(rids, scripts, strict=True):
                engine.check_in_sync(rid, session)
        for rid in rids:
            assert gap.attended(rid) == base.attended(rid)
    for rid in rids:
        assert gap.segments(rid) == base.segments(rid)
    gap.scheduler.finish_requests(rids, RequestStatus.FINISHED_ABORTED)
    gap.run()
    assert gap.free_blocks() == gap.total_blocks


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("steps", [0, 2, None])
def test_barge_in_during_and_after_a_rebuild_keeps_the_same_window(pair, mode, steps):
    """The new epoch's request replays the window the old one leaves; both sides must have rebased it."""
    base, gap = pair(mode, token_budget=24)
    script = _script(8, 60)
    said: list = []
    rid = _say_until_due(gap, script, said)
    if steps is None:
        gap.run()
    else:
        for _ in range(steps):
            gap.step()
        assert _rebuilding(gap, rid)
    for text, reply in script[: len(said)]:
        base.say("a", text, reply)
    for engine in (base, gap):
        new = _barge_in(engine, script[len(said)])
        engine.run()
        engine.check_in_sync(new, "a")
    assert gap.attended(new) == base.attended(new)
    for text, reply in script[len(said) + 1 : len(said) + 20]:
        for engine in (base, gap):
            engine.say("a", text, reply, epoch=1)
            engine.check_in_sync(new, "a")
        assert gap.attended(new) == base.attended(new)


def _barge_in(engine: Engine, unit, **kwargs) -> str:
    return engine.append("a", *unit, epoch=1, **kwargs)


@pytest.mark.parametrize("mode", MODES)
def test_barge_in_while_the_long_context_is_answered(engine, mode):
    gap = engine(MiniCPMO45GapWindowPolicy(), mode)
    script = _script(9, 60)
    for text, reply in script:
        rid = gap.append("a", text, [SPEAK, 60, 61, 62, 63, 64, 65, CHUNK_EOS])
        if _is_due(gap, rid):
            break
        gap.run()
    for _ in range(3):
        gap.step()
    assert _is_due(gap, rid) and not gap.parked(rid)
    new = _barge_in(gap, ([150, 151, 152], [LISTEN]))
    gap.run()
    gap.check_in_sync(new, "a")
    assert gap.request(new).num_computed_tokens <= HIGH + ANSWER
    for text, reply in script[:30]:
        gap.say("a", text, reply, epoch=1)
        gap.check_in_sync(new, "a")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("back", [0, 3])
def test_playback_rollback_after_a_rebuild(pair, mode, back):
    base, gap = pair(mode)
    script = _script(10, 60)
    said: list = []
    rid = _say_until_due(gap, script, said)
    for text, reply in script[: len(said)]:
        base.say("a", text, reply)
    for engine in (base, gap):
        engine.interrupt("a", rollback_after_seq=len(said) - back)
        engine.run()
        engine.check_in_sync(rid, "a")
        engine.say("a", *script[len(said)])
        engine.check_in_sync(rid, "a")
    assert gap.attended(rid) == base.attended(rid)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("steps", [1, 3])
def test_preempted_rebuild_starts_again_and_ends_the_same(pair, mode, steps):
    base, gap = pair(mode, token_budget=24)
    script = _script(11, 60)
    said: list = []
    rid = _say_until_due(gap, script, said)
    for _ in range(steps):
        gap.step()
    assert _rebuilding(gap, rid)
    gap.scheduler.reset_prefix_cache(reset_running_requests=True)
    assert gap.request(rid).num_computed_tokens == 0
    gap.run()
    for text, reply in script[: len(said)]:
        base.say("a", text, reply)
    gap.check_in_sync(rid, "a")
    assert gap.attended(rid) == base.attended(rid)
    for text, reply in script[len(said) : len(said) + 4]:
        for engine in (base, gap):
            engine.say("a", text, reply)
        gap.check_in_sync(rid, "a")
        assert gap.attended(rid) == base.attended(rid)
    assert gap.worker.sampled == base.worker.sampled


@pytest.mark.parametrize(("mode", "steps"), [((OmniARAsyncScheduler, 0), 4), ((OmniARAsyncScheduler, 3), 2)])
def test_session_that_loses_its_pages_as_its_answer_ends_is_trimmed_with_the_next_unit(engine, mode, steps):
    """It parks with no row computed, so there is nothing for a rebuild to save: the next unit recomputes them all."""
    gap = engine(MiniCPMO45GapWindowPolicy(), mode)
    for text, _ in _script(20, 60):
        rid = gap.append("a", text, [SPEAK, 60, 61, CHUNK_EOS])
        if _is_due(gap, rid):
            break
        gap.run()
    for _ in range(steps):
        gap.step()
    request = gap.request(rid)
    gap.scheduler.running.remove(request)
    gap.scheduler._preempt_request(request, 0.0)
    gap.read()
    assert gap.parked(rid) and _is_due(gap, rid)
    gap.run()
    assert request.num_computed_tokens == 0 and not _rebuilding(gap, rid)
    gap.say("a", [150, 151], [LISTEN])
    gap.check_in_sync(rid, "a")
    assert not _is_due(gap, rid) and request.num_tokens < LOW + ANSWER


@pytest.mark.parametrize("mode", MODES)
def test_full_page_pool(pair, mode):
    """Just enough pages for two sessions trimmed as base. A trim that waits may not leave the other session without."""
    base, gap = pair(mode, blocks=2 * (HIGH // 16 + 1) + (mode[1] > 0), token_budget=48)
    scripts = {"a": _script(12, 50), "b": _script(13, 50)}
    for index in range(50):
        for engine in (base, gap):
            rids = [engine.append(session, *script[index]) for session, script in scripts.items()]
            engine.run()
            for rid, session in zip(rids, scripts, strict=True):
                engine.check_in_sync(rid, session)
    for rid in rids:
        assert sum((text for text, _ in gap.segments(rid)), []) == sum((text for text, _ in base.segments(rid)), [])
    gap.scheduler.finish_requests(rids, RequestStatus.FINISHED_ABORTED)
    gap.run()
    assert gap.free_blocks() == gap.total_blocks


def test_trimmed_request_yields_to_session_that_can_release_pages(pair):
    """The first trim frees four pages but needs six. The second session can run without allocating a page."""
    base, gap = pair(blocks=10)
    for engine in (base, gap):
        first = engine.say("b", [100] * 42)
        second = engine.say("a", [100] * 82)
        engine.append("b", [100] * 75)
        engine.append("a", [100] * 3)
        engine.append("a", [100] * 26)
        engine.run()
        for rid, session in ((first, "b"), (second, "a")):
            assert engine.parked(rid)
            engine.check_in_sync(rid, session)
    for rid in (first, second):
        assert gap.segments(rid) == base.segments(rid)
        assert gap.attended(rid) == base.attended(rid)


def test_queued_session_with_a_due_trim_makes_room_for_the_one_before_it(pair):
    for engine in pair():
        first = engine.say("a", [100] * 3)
        for _ in range(18):
            second = engine.say("b", [100] * 3)
        pool = engine.scheduler.kv_cache_manager.block_pool
        pool.get_new_blocks(pool.get_num_free_blocks())
        engine.append("a", [100] * 3)
        engine.append("b", [100] * 6)
        assert engine.scheduler._request_remaining_blocks(engine.request(first)) == 1
        engine.scheduler.skip_idle_steps = True
        engine.step()
        assert engine.scheduler.should_schedule() or not engine.unfinished()
        engine.run()
        assert _rebuilds(engine)
        for rid, session in ((first, "a"), (second, "b")):
            engine.check_in_sync(rid, session)


@pytest.mark.parametrize("answered", [False, True])
def test_trim_of_a_queued_unit_reaches_the_worker_with_that_unit(engine, answered):
    """Until then the worker keeps the untrimmed window. Before and after, a barge-in hands on what both sides have."""
    gap = engine(MiniCPMO45GapWindowPolicy())
    gap.say("a", [100] * 3)
    for _ in range(18):
        rid = gap.say("b", [100] * 3)
    kept = len(gap.worker.helper.sessions["b"].window_units)
    pool = gap.scheduler.kv_cache_manager.block_pool
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    gap.append("a", [100] * 60)
    gap.append("b", [140] * 6)
    assert _is_due(gap, rid)
    for _ in range(2):
        gap.step()
    assert not _is_due(gap, rid) and gap.request(rid).status == RequestStatus.WAITING
    assert gap.request(rid).model_intermediate_buffer["duplex"]["stage0_window"]["drop_units"] > 0
    assert len(gap.worker.helper.sessions["b"].window_units) == kept
    pool.free_blocks(taken)
    if answered:
        gap.run()
    gap.scheduler.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
    for text in ([150], [151]):
        new = gap.say("b", text, epoch=1)
        gap.check_in_sync(new, "b")
    assert gap.attended(new).count(140) == (6 if answered else 0)


@pytest.mark.parametrize("mode", MODES)
def test_session_closed_during_a_rebuild(engine, mode):
    gap = engine(MiniCPMO45GapWindowPolicy(), mode, token_budget=24)
    rid = _say_until_due(gap, _script(14, 60), [])
    gap.step()
    assert _rebuilding(gap, rid)
    gap.scheduler.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
    gap.run()
    assert rid not in gap.scheduler.requests
    assert gap.free_blocks() == gap.total_blocks
    assert gap.scheduler.num_waiting_for_streaming_input == 0


@pytest.mark.parametrize("mode", MODES)
def test_last_input_marker_that_waited_for_a_rebuild_ends_the_session(engine, mode, monkeypatch):
    gap = engine(MiniCPMO45GapWindowPolicy(), mode, token_budget=24)
    rid = _say_until_due(gap, _script(15, 60), [])
    gap.step()
    monkeypatch.setattr(gap.scheduler, "_native_data_plane", True)
    ended: list[str] = []
    execute = gap.worker.execute

    def record_ended(output, starts):
        ended.extend(output.data_plane_terminal_req_ids)
        return execute(output, starts)

    monkeypatch.setattr(gap.worker, "execute", record_ended)
    gap.request(rid).streaming_queue.append(None)
    gap.run()
    gap.step()
    assert ended == [rid]
    assert rid not in gap.scheduler.requests
    assert gap.free_blocks() == gap.total_blocks


def test_rebuild_the_worker_cannot_do_fails_that_session_only(engine):
    gap = engine(MiniCPMO45GapWindowPolicy())
    script = _script(16, 60)
    gap.say("b", *script[0])
    rid = _say_until_due(gap, script, [])
    gap.worker.helper.sessions["a"].window_units.pop()
    gap.run()
    assert rid not in gap.scheduler.requests
    assert gap.segments(rid)[-1][1] == FinishReason.ERROR
    other = gap.say("b", *script[1])
    gap.check_in_sync(other, "b")


@pytest.mark.parametrize(
    "config",
    [
        {"duplex_preserve_tool_frames": True},
        {"duplex_wrap_unit_audio_markers": True},
        {
            "duplex_window_config": {
                "sliding_window_mode": "basic",
                "basic_window_high_tokens": HIGH,
                "basic_window_low_tokens": LOW,
                "basic_dual_span": True,
            }
        },
        {"duplex_window_config": {"sliding_window_mode": "context", "context_max_units": 4}},
        {"duplex_window_config": {"sliding_window_mode": "off"}},
    ],
    ids=["tool-frames", "audio-markers", "dual-span", "context", "off"],
)
def test_other_window_kinds_keep_the_base_policy(pair, config):
    base, gap = pair(max_model_len=2048)
    for text, reply in _script(17, 40):
        for engine in (base, gap):
            rid = engine.say("a", text, reply, config=config)
    assert gap.worker.prefilled == base.worker.prefilled
    assert gap.attended(rid) == base.attended(rid)


class _PolicyWithoutDeferredTrims:
    """A window policy of someone else's, written before a trim could be put off."""

    def __init__(self):
        self._base = MiniCPMO45SchedulerWindowPolicy()

    def __getattr__(self, name):
        if name == "apply_deferred_trim":
            raise AttributeError(name)
        return getattr(self._base, name)


def test_policy_that_cannot_put_a_trim_off_works_as_before(engine):
    base, other = engine(MiniCPMO45SchedulerWindowPolicy()), engine(_PolicyWithoutDeferredTrims())
    for text, reply in _script(19, 40):
        for one in (base, other):
            rid = one.say("a", text, reply)
            one.check_in_sync(rid, "a")
    assert _rebuilds(other)
    assert other.worker.prefilled == base.worker.prefilled


@pytest.mark.parametrize("mode", MODES)
def test_rebuild_hands_the_next_stage_no_speech(engine, mode, monkeypatch):
    gap = engine(MiniCPMO45GapWindowPolicy(), mode, token_budget=24)
    monkeypatch.setattr(gap.scheduler, "_native_resumable", True, raising=False)
    commits: list[OmniChunkCommit] = []
    execute = gap.worker.execute

    def record(output, starts):
        steps.extend(output.num_scheduled_tokens)
        commits.extend(output.chunk_commits)
        return execute(output, starts)

    rid = _say_until_due(gap, _script(1, 60), [])
    steps = [step_rid for output, _ in gap.in_flight for step_rid in output.num_scheduled_tokens]
    gap.scheduler._pending_chunk_commits.clear()
    monkeypatch.setattr(gap.worker, "execute", record)
    gap.run()
    commits += gap.scheduler._pending_chunk_commits
    assert len(steps) > 1 and set(steps) == {rid}
    assert commits == [OmniChunkCommit(rid, [], discard=True)] * len(steps)


def _nothing_special(monkeypatch, scheduler, request):
    pass


def _no_answer_limit(monkeypatch, scheduler, request):
    add_request = scheduler.add_request

    def without_limit(unit):
        unit.sampling_params.max_tokens = None
        add_request(unit)

    monkeypatch.setattr(scheduler, "add_request", without_limit)


def _prefix_caching(monkeypatch, scheduler, request):
    monkeypatch.setattr(scheduler.cache_config, "enable_prefix_caching", True)


def _kv_connector(monkeypatch, scheduler, request):
    monkeypatch.setattr(scheduler, "connector", object())


def _archived_tool_results(monkeypatch, scheduler, request):
    monkeypatch.setattr(request, "_duplex_archived_tool_lengths", [2], raising=False)


def _tool_results_in_a_unit(monkeypatch, scheduler, request):
    monkeypatch.setitem(request._minicpmo45_window_units[0], "tool_lengths", (2,))


@pytest.mark.parametrize(
    ("prepare", "waits"),
    [
        (_nothing_special, True),
        (_no_answer_limit, False),
        (_prefix_caching, False),
        (_kv_connector, False),
        (_archived_tool_results, False),
        (_tool_results_in_a_unit, False),
    ],
)
def test_trim_that_cannot_wait_is_planned_with_its_unit(engine, monkeypatch, prepare, waits):
    gap = engine(MiniCPMO45GapWindowPolicy())
    text = [100] * 10
    rid = gap.say("a", text)
    while gap.request(rid).num_tokens + len(text) + 3 <= HIGH:
        gap.say("a", text)
    with monkeypatch.context() as patch:
        prepare(patch, gap.scheduler, gap.request(rid))
        gap.append("a", text)
    window = gap.request(rid).model_intermediate_buffer["duplex"]["stage0_window"]
    assert _is_due(gap, rid) is waits
    assert ("drop_units" in window) is not waits


def test_session_that_opted_out_of_replay_keeps_the_base_policy(pair):
    base, gap = pair()
    for text, reply in _script(18, 40):
        for engine in (base, gap):
            engine.say("a", text, reply, session_window_replay=False)
    assert gap.worker.prefilled == base.worker.prefilled
