# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``_omni_control.RequestRegistry`` against the orchestrator's ``request_states``
dict: mapping parity, generations, duplex ownership, and reference cleanup."""

import gc
import random
import sys
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.rust._extension import native as _omni_control

pytestmark = [pytest.mark.local_model, pytest.mark.cpu]


@dataclass(frozen=True, slots=True)
class Fence:
    session_id: str
    epoch: int = 0
    turn_id: int = 0


@dataclass(eq=False)
class State:
    request_id: str
    session_owned: bool = False
    stage_submit_ts: dict = field(default_factory=dict)


@dataclass(eq=False)
class DuplexState(State):
    session_id: str = ""
    fence: Fence | None = None
    is_control_plane: bool = False


@pytest.fixture
def registry():
    return _omni_control.RequestRegistry()


def test_random_operations_match_dict():
    rng = random.Random(1)
    reference: dict = {}
    registry = _omni_control.RequestRegistry()
    pool = [State("x"), object(), SimpleNamespace(a=1), MagicMock(), DuplexState("d", fence=Fence("s", 2))]
    ids = ["a", "b", "c", "d", "e"]
    for _ in range(2000):
        rid = rng.choice(ids)
        op = rng.randrange(7)
        if op < 3:
            value = rng.choice(pool)
            reference[rid] = value
            registry[rid] = value
        elif op == 3:
            assert registry.pop(rid, None) is reference.pop(rid, None)
        elif op == 4 and rid in reference:
            del reference[rid]
            del registry[rid]
        elif op == 5:
            assert registry.get(rid) is reference.get(rid)
        elif rng.random() < 0.05:
            reference.clear()
            registry.clear()
        assert len(registry) == len(reference)
        assert bool(registry) == bool(reference)
        assert list(registry) == list(reference)
        assert registry.keys() == list(reference.keys())
        assert all(a is b for a, b in zip(registry.values(), reference.values(), strict=True))
        assert [(k, id(v)) for k, v in registry.items()] == [(k, id(v)) for k, v in reference.items()]
        assert registry == reference
        assert registry.snapshot() == reference
        assert all((rid in registry) == (rid in reference) for rid in ids)


def test_mapping_errors_and_defaults(registry):
    state = State("r")
    assert registry == {}
    assert not registry
    assert registry.get("r") is None
    assert registry.get("r", "fallback") == "fallback"
    assert registry.pop("r", None) is None
    assert registry.pop("r", 7) == 7
    with pytest.raises(KeyError):
        registry["r"]
    with pytest.raises(KeyError):
        registry.pop("r")
    with pytest.raises(KeyError):
        del registry["r"]
    with pytest.raises(TypeError):
        registry[1] = state
    with pytest.raises(TypeError):
        registry.pop("r", 1, 2)
    assert None not in registry
    assert registry.get(None) is None
    registry["r"] = state
    assert registry["r"] is state
    assert registry == {"r": state}
    assert registry != {"r": State("r")}
    assert registry != {}
    assert (registry == [("r", state)]) is False
    other = _omni_control.RequestRegistry()
    other["r"] = state
    assert registry == other
    assert "RequestRegistry({'r': " in repr(registry)
    assert isinstance(registry.snapshot(), dict)


def test_iteration_is_a_snapshot(registry):
    for rid in "abc":
        registry[rid] = State(rid)
    for rid in registry:
        registry.pop(rid)
        registry[rid + "2"] = State(rid)
    assert list(registry) == ["a2", "b2", "c2"]
    for rid, _ in registry.items():
        del registry[rid]
    assert registry == {}


def test_generations_fence_stale_callbacks(registry):
    first = State("r")
    assert registry.generation("r") is None
    registry["r"] = first
    gen1 = registry.generation("r")
    registry["r"] = first
    assert registry.generation("r") == gen1

    second = State("r")
    registry["r"] = second
    gen2 = registry.generation("r")
    assert gen2 > gen1
    assert not registry.is_current("r", gen1)
    assert registry.is_current("r", gen2)
    assert not registry.is_current("r", None)
    assert not registry.is_current("missing", gen2)

    assert registry.retire("r", gen1) is None
    assert registry["r"] is second
    assert registry.retire("r", None) is None
    assert registry.retire("r", gen2) is second
    assert registry.retire("r", gen2) is None

    registry["r"] = second
    gen3 = registry.generation("r")
    assert gen3 > gen2
    assert registry.retire("r", gen2) is None
    registry.clear()
    registry["r"] = second
    assert registry.generation("r") > gen3


def test_duplex_ownership_and_fence_updates(registry):
    data = DuplexState("data", session_owned=True, session_id="s", fence=Fence("s", 1))
    atd = DuplexState("atd", session_owned=True, session_id="s", fence=Fence("s", 0), is_control_plane=True)
    foreign = DuplexState("foreign", session_id="t", is_control_plane=True)
    registry["turn"] = State("turn")
    registry["data"] = data
    registry["atd"] = atd
    registry["foreign"] = foreign
    assert registry.owner("turn") == (None, None, False)
    assert registry.owner("data") == ("s", 1, False)
    assert registry.owner("foreign") == ("t", None, True)
    assert registry.owner("missing") is None

    assert registry.session_sidecars("s") == ["atd"]

    gen = registry.generation("data")
    data.fence = Fence("s", 4, 2)
    data.is_control_plane = True
    assert registry.owner("data") == ("s", 1, False)
    assert registry.refresh("data") == gen
    assert registry.owner("data") == ("s", 4, True)
    assert registry.session_sidecars("s") == ["data", "atd"]
    assert registry.refresh("missing") is None

    data.fence = None
    registry["data"] = data
    assert registry.generation("data") == gen
    assert registry.owner("data") == ("s", None, True)


def test_turn_identity_stays_with_python_fence(registry):
    state = DuplexState("data", session_id="s", fence=Fence("s", 1, 2**80))
    registry["data"] = state
    generation = registry.generation("data")
    state.fence = Fence("s", 1, 2**80 + 1)
    assert registry.refresh("data") == generation
    assert registry["data"].fence.turn_id == 2**80 + 1
    assert registry.owner("data") == ("s", 1, False)


def test_mock_attributes_are_not_ownership(registry):
    registry["mock"] = MagicMock()
    registry["spec"] = MagicMock(spec=["request_id"])
    registry["plain"] = object()
    registry["truthy"] = SimpleNamespace(session_id=1, fence=SimpleNamespace(epoch=True), is_control_plane=1)
    for rid in registry:
        assert registry.owner(rid) == (None, None, False)
    assert registry.session_sidecars("s") == []


def test_ownership_errors_propagate_and_leave_registry_unchanged(registry):
    class Broken:
        @property
        def session_id(self):
            raise ValueError("boom")

    registry["r"] = State("r")
    with pytest.raises(ValueError):
        registry["r"] = Broken()
    assert isinstance(registry["r"], State)


def test_reregistration_and_removal_release_references(registry):
    state = State("r")
    baseline = sys.getrefcount(state)
    for _ in range(100):
        registry["r"] = state
        registry["r"] = state
        registry.refresh("r")
        registry.retire("r", registry.generation("r"))
        registry["r"] = state
        registry["r"] = State("r")
        registry["r"] = state
        registry.pop("r")
        registry["r"] = state
        del registry["r"]
        registry["r"] = state
        registry.clear()
    assert sys.getrefcount(state) == baseline


def test_registry_cycles_are_collected():
    registry = _omni_control.RequestRegistry()
    state = State("r")
    state.registry = registry  # type: ignore[attr-defined]  # Deliberate reference cycle.
    registry["r"] = state
    state_ref = weakref.ref(state)
    del registry, state
    gc.collect()
    assert state_ref() is None


def test_state_finalizers_may_reenter(registry):
    class Reentrant:
        def __del__(self):
            registry.pop("other", None)
            registry["late"] = State("late")

    registry["r"] = Reentrant()
    registry["other"] = State("other")
    registry["r"] = State("r")
    assert list(registry) == ["r", "late"]

    registry["r"] = Reentrant()
    registry.clear()
    assert list(registry) == ["late"]

    registry["r"] = Reentrant()
    assert registry.retire("r", registry.generation("r")) is not None
    gc.collect()
    assert "late" in registry
