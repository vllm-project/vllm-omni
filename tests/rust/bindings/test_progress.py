# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rust-owned stage progress of registered request states: set/dict parity of the
views, single ownership, re-registration, and graph policy reads."""

import gc
import itertools
import random
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]


SET_FIELDS = ("final_output_stage_ids", "finished_final_output_stage_ids", "finished_stage_ids")
FIELDS = (*SET_FIELDS, "stage_submit_ts")


@dataclass
class Streaming:
    enabled: bool = False


@dataclass
class RequestState:
    _native_progress_enabled = True

    request_id: str
    final_stage_id: int = -1
    final_output_stage_ids: set[int] = field(default_factory=set)
    finished_final_output_stage_ids: set[int] = field(default_factory=set)
    finished_stage_ids: set[int] = field(default_factory=set)
    stage_submit_ts: dict[int, float] = field(default_factory=dict)
    streaming: Streaming = field(default_factory=Streaming)
    session_owned: bool = False
    skip_legacy_stage_forward: bool = False


@dataclass
class DuplexRequestState(RequestState):
    session_id: str = ""
    is_control_plane: bool = False


@dataclass
class LegacyState:
    request_id: str
    finished_stage_ids: set[int] = field(default_factory=set)
    stage_submit_ts: dict[int, float] = field(default_factory=dict)


def registered(state, request_id="r"):
    registry = _omni_control.RequestRegistry()
    registry[request_id] = state
    return registry


def plain(state):
    return {name: getattr(state, name) for name in FIELDS}


def test_registration_moves_progress_into_rust():
    state = DuplexRequestState(
        "r",
        final_stage_id=2,
        final_output_stage_ids={1, 2},
        finished_stage_ids={0},
        stage_submit_ts={2: 1.5, 0: 1},
        session_id="s",
    )
    registry = registered(state)

    assert type(state.finished_stage_ids) is _omni_control.StageIdSet
    assert type(state.stage_submit_ts) is _omni_control.StageSubmitTimes
    assert state.final_output_stage_ids == {1, 2} and {1, 2} == state.final_output_stage_ids
    assert state.finished_final_output_stage_ids == set()
    assert state.stage_submit_ts == {2: 1.5, 0: 1.0}
    assert list(state.stage_submit_ts) == [2, 0]
    assert registry.progress("r") == ([1, 2], [], [0], [2, 0])

    state.finished_stage_ids.add(2)
    state.finished_final_output_stage_ids.add(2)
    state.stage_submit_ts[1] = 3.0
    state.stage_submit_ts.pop(0)
    assert registry.progress("r") == ([1, 2], [2], [0, 2], [2, 1])
    assert repr(state.finished_stage_ids) == "{0, 2}"
    assert repr(state.stage_submit_ts) == "{2: 1.5, 1: 3.0}"
    assert registry.owner("r") == ("s", None, False)


def test_unmarked_objects_are_untouched():
    registry = _omni_control.RequestRegistry()
    namespace = SimpleNamespace(finished_stage_ids={1}, stage_submit_ts={}, _native_progress_enabled=True)
    legacy = LegacyState("l")
    objects = [legacy, MagicMock(), MagicMock(spec=RequestState), namespace, object()]
    before = [dict(vars(obj)) if hasattr(obj, "__dict__") else None for obj in objects]
    for request_id, obj in zip("abcde", objects):
        registry[request_id] = obj
        assert registry.progress(request_id) is None
    assert [dict(vars(obj)) if hasattr(obj, "__dict__") else None for obj in objects] == before
    assert type(legacy.finished_stage_ids) is set


def test_invalid_progress_rejects_registration_unchanged():
    registry = _omni_control.RequestRegistry()
    state = RequestState("r", finished_stage_ids={0}, stage_submit_ts={0: "late"})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        registry["r"] = state
    assert "r" not in registry
    assert type(state.finished_stage_ids) is set and state.stage_submit_ts == {0: "late"}


def test_unregistered_marked_state_keeps_python_containers():
    state = RequestState("r")
    assert type(state.finished_stage_ids) is set
    assert type(state.stage_submit_ts) is dict


def test_set_view_matches_set():
    rng = random.Random(3)
    state = RequestState("r")
    registered(state)
    for name in SET_FIELDS:
        view, reference = getattr(state, name), set()
        for _ in range(400):
            stage = rng.randrange(-1, 5)
            op = rng.randrange(6)
            if op == 0:
                view.add(stage)
                reference.add(stage)
            elif op == 1:
                view.discard(stage)
                reference.discard(stage)
            elif op == 2:
                if stage in reference:
                    view.remove(stage)
                    reference.remove(stage)
                else:
                    with pytest.raises(KeyError):
                        view.remove(stage)
            elif op == 3 and rng.random() < 0.1:
                view.clear()
                reference.clear()
            other = set(rng.sample(range(-1, 5), rng.randrange(4)))
            assert view == reference and not view != reference
            assert (view <= other) == (reference <= other)
            assert (view > other) == (reference > other)
            assert view.issubset(other) == reference.issubset(other)
            assert view.issuperset(other) == reference.issuperset(other)
            assert view.issubset(list(other)) == reference.issubset(other)
            assert other.issubset(view) == other.issubset(reference)
            assert len(view) == len(reference) and bool(view) == bool(reference)
            assert list(view) == sorted(reference) and sorted(view) == sorted(reference)
            assert (stage in view) == (stage in reference)
            assert view.copy() == reference and type(view.copy()) is set
            assert (view or {9}) == (reference or {9})
    assert "x" not in view and None not in view
    view.discard("x")
    with pytest.raises(TypeError):
        view.add("x")
    with pytest.raises(TypeError):
        hash(view)
    assert view != [1] and view != {1: 0}


def test_submit_view_matches_dict():
    rng = random.Random(5)
    state = RequestState("r")
    registered(state)
    view, reference = state.stage_submit_ts, {}
    for step in range(800):
        stage = rng.randrange(4)
        op = rng.randrange(6)
        if op < 2:
            view[stage] = reference[stage] = float(step)
        elif op == 2:
            assert view.pop(stage, None) == reference.pop(stage, None)
        elif op == 3:
            if stage in reference:
                del view[stage]
                del reference[stage]
            else:
                with pytest.raises(KeyError):
                    del view[stage]
                with pytest.raises(KeyError):
                    view.pop(stage)
        elif op == 4:
            assert view.get(stage) == reference.get(stage)
            assert view.get(stage, -1.0) == reference.get(stage, -1.0)
            if stage in reference:
                assert view[stage] == reference[stage]
            else:
                with pytest.raises(KeyError):
                    view[stage]
        elif rng.random() < 0.05:
            view.clear()
            reference.clear()
        assert view == reference and reference == view
        assert list(view) == list(reference)
        assert view.keys() == list(reference.keys())
        assert view.values() == list(reference.values())
        assert view.items() == list(reference.items())
        assert dict(view) == reference and view.copy() == reference
        assert set(view) == set(reference) and len(view) == len(reference)
        assert any(s > 1 for s in view) == any(s > 1 for s in reference)
    # Exercise invalid keys against the native mapping.
    assert "x" not in view and view.get("x", 7) == 7 and view.pop("x", 7) == 7  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        view["x"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        hash(view)


def test_views_share_one_progress_per_state():
    state = RequestState("r", final_stage_id=1, final_output_stage_ids={1})
    registry = registered(state)
    state.finished_final_output_stage_ids.add(1)
    assert state.final_output_stage_ids.issubset(state.finished_final_output_stage_ids)
    assert state.finished_final_output_stage_ids.issuperset(state.final_output_stage_ids)
    assert not state.final_output_stage_ids.issubset(state.finished_stage_ids)
    state.stage_submit_ts[0] = 1.0
    assert set(state.stage_submit_ts).issubset(state.finished_stage_ids) is False
    state.finished_stage_ids.add(0)
    assert set(state.stage_submit_ts).issubset(state.finished_stage_ids)

    twin = RequestState(
        "r",
        final_stage_id=1,
        final_output_stage_ids={1},
        finished_final_output_stage_ids={1},
        finished_stage_ids={0},
        stage_submit_ts={0: 1.0},
    )
    assert state == twin and twin == state
    assert registry.progress("r") == ([1], [1], [0], [0])


def test_restore_and_reregistration_keep_one_copy():
    state = RequestState("r", finished_stage_ids={0})
    registry = registered(state)
    views = [getattr(state, name) for name in FIELDS]
    generation = registry.generation("r")

    registry["r"] = state
    assert [getattr(state, name) for name in FIELDS] == views
    assert all(getattr(state, name) is view for name, view in zip(FIELDS, views))
    assert registry.generation("r") == generation

    state.finished_stage_ids = {3}
    registry["r"] = state
    assert type(state.finished_stage_ids) is _omni_control.StageIdSet
    assert registry.progress("r")[2] == [3]
    views[0].add(1)
    assert 1 in state.final_output_stage_ids
    assert registry.progress("r")[0] == [1]

    assert registry.pop("r") is state
    assert registry.progress("r") is None
    state.finished_stage_ids.add(4)
    state.stage_submit_ts[2] = 2.0
    assert state.finished_stage_ids == {3, 4}

    registry["again"] = state
    assert all(getattr(state, name) is view for name, view in zip(FIELDS[:1], views))
    assert registry.progress("again") == ([1], [], [3, 4], [2])
    registry["copy"] = state
    state.finished_stage_ids.discard(3)
    assert registry.progress("copy") == registry.progress("again") == ([1], [], [4], [2])


def test_partial_adoption_does_not_overwrite_another_request():
    first = RequestState("a", finished_stage_ids={1}, final_output_stage_ids={3}, stage_submit_ts={0: 1.0})
    registry = registered(first, "a")
    second = RequestState("b", finished_stage_ids=first.finished_stage_ids)
    registry["b"] = second
    first.finished_stage_ids.add(2)
    assert first.final_output_stage_ids == {3}
    assert first.stage_submit_ts == {0: 1.0}
    assert second.finished_stage_ids == {1}
    assert registry.progress("b")[2] == [1]


def test_replacing_request_id_and_retire_release_states():
    registry = _omni_control.RequestRegistry()
    old = RequestState("r", finished_stage_ids={0})
    registry["r"] = old
    old_generation = registry.generation("r")
    new = RequestState("r")
    registry["r"] = new
    assert registry.progress("r") == ([], [], [], [])
    assert old.finished_stage_ids == {0}
    assert registry.retire("r", old_generation) is None
    assert registry.retire("r", registry.generation("r")) is new

    ref = weakref.ref(old)
    del old
    gc.collect()
    assert ref() is None


def _random_state(rng, cls=RequestState, **extra):
    stages = range(4)
    return cls(
        "r",
        final_stage_id=rng.choice(stages),
        final_output_stage_ids=set(rng.sample(stages, rng.randrange(3))),
        finished_final_output_stage_ids=set(rng.sample(stages, rng.randrange(4))),
        finished_stage_ids=set(rng.sample(stages, rng.randrange(4))),
        stage_submit_ts={stage: float(stage) for stage in rng.sample(stages, rng.randrange(4))},
        streaming=Streaming(rng.random() < 0.3),
        session_owned=rng.random() < 0.3,
        skip_legacy_stage_forward=rng.random() < 0.2,
        **extra,
    )


def _decisions(state):
    graph = _omni_control.GraphPolicy
    out = []
    for has_pending, flag in itertools.product((False, True), repeat=2):
        out.append(graph.plan_completion(state, has_pending=has_pending, request_finished=flag))
        out.append(graph.raw_terminal_action(state, has_pending=has_pending, final_output=flag))
    for stage in range(4):
        out.append(graph.abort_output_targets(state, stage_id=stage))
        out.append(graph.plan_raw_terminal_mark(state, stage_id=stage, has_finish_reason=True, segment_finished=False))
        plan = graph.plan_stage_output(
            state,
            stage_id=stage,
            finished=True,
            segment_finished=False,
            cfg_companion=False,
            final_output=True,
            yield_stage=False,
            has_stage_metrics=True,
            async_chunk=False,
        )
        out.append(repr(plan))
        out.append(
            graph.forward_decision(
                state,
                next_stage=stage,
                num_stages=4,
                finished=True,
                segment_finished=False,
                async_chunk=False,
                receives_async_chunks=lambda _: False,
                cfg_companions_pending=lambda: False,
            )
        )
    return out


@pytest.mark.parametrize("cls", [RequestState, DuplexRequestState])
def test_graph_policy_reads_registered_progress(cls):
    rng = random.Random(11)
    for _ in range(200):
        seed = rng.random()
        native = _random_state(random.Random(seed), cls)
        reference = _random_state(random.Random(seed), cls)
        registered(native)
        assert type(native.stage_submit_ts) is _omni_control.StageSubmitTimes
        assert plain(native) == plain(reference)
        assert _decisions(native) == _decisions(reference)
