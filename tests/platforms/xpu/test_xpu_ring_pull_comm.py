# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for ring K/V transport selection in ``ring_pull_comm``.

The hop itself (DeepSymm's copy-engine relay) is covered by ``test_ring_ce_comm.py`` and, on
XPUs, by a Wan ring run. What runs here is the part that decides *whether* to use the relay:
every failure has to resolve to RingComm on every rank, because a group where some ranks push
on the copy engine and others post xccl sends hangs instead of raising.
"""

import socket
import sys
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from vllm_omni.platforms.xpu.distributed import ring_pull_comm as rpc

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _no_collectives(*args, **kwargs):
    raise AssertionError("xccl selection must not run a collective")


def _fake_group(monkeypatch: pytest.MonkeyPatch, world_size: int, peers: list[tuple] | None = None):
    """A group of `world_size` ranks seen from rank 0. `peers` are the all_gather_object
    entries of ranks 1..n-1; by default they report the same thing as rank 0."""
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)

    def all_gather_object(out, obj, group=None):
        out[0] = obj
        for r in range(1, world_size):
            out[r] = obj if peers is None else peers[r - 1]

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    return SimpleNamespace(group_name="g")


class _FakeCeState:
    """Stands in for ``_CeRingState``: records construction, never touches deep_symm."""

    built: list = []
    fail_warm_up = False

    def __init__(self, group):
        self.write = True
        _FakeCeState.built.append(group)

    def warm_up(self):
        if _FakeCeState.fail_warm_up:
            raise RuntimeError("RingControl wait_handle timed out")

    def allocated_bytes(self):
        return 0

    def make_comm(self):
        return ("ipc_ce", self)


@pytest.fixture
def fake_relay(monkeypatch: pytest.MonkeyPatch):
    _FakeCeState.built = []
    _FakeCeState.fail_warm_up = False
    monkeypatch.setattr(rpc, "_states", {})
    monkeypatch.setattr(rpc, "_CeRingState", _FakeCeState)
    monkeypatch.setattr(rpc.ring_ce_comm, "probe", lambda: (True, ""))


@pytest.mark.parametrize("value", [None, "xccl", "XCCL", "bogus"])
def test_ring_comm_defaults_to_xccl(monkeypatch: pytest.MonkeyPatch, value):
    if value is None:
        monkeypatch.delenv(rpc.RING_COMM_TRANSPORT_ENV, raising=False)
    else:
        monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, value)
    monkeypatch.setattr(rpc, "_states", {})
    monkeypatch.setattr(dist, "all_gather_object", _no_collectives)
    monkeypatch.setattr(dist, "get_rank", _no_collectives)

    assert rpc.get_ring_pull_comm(SimpleNamespace(group_name="g")) is None
    # The default never touches the group, so nothing is cached for it either.
    assert rpc._states == {}
    assert rpc.allocated_bytes() == 0


def test_ring_comm_none_group_is_xccl(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, "ipc_ce")
    monkeypatch.setattr(rpc, "_states", {})
    monkeypatch.setattr(dist, "all_gather_object", _no_collectives)
    assert rpc.get_ring_pull_comm(None) is None


@pytest.mark.parametrize("choice", ["ipc_ce", "auto", "ipc_pull", "IPC_PULL"])
def test_ring_comm_uses_the_deepsymm_relay(monkeypatch: pytest.MonkeyPatch, fake_relay, choice):
    """ipc_pull is a deprecated alias: it selects the relay too."""
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, choice)
    group = _fake_group(monkeypatch, world_size=2)

    name, state = rpc.get_ring_pull_comm(group)
    assert name == "ipc_ce"
    assert rpc._states == {"g": state}
    # Cached: later passes build a comm on the same state without a collective.
    monkeypatch.setattr(dist, "all_gather_object", _no_collectives)
    assert rpc.get_ring_pull_comm(group) == ("ipc_ce", state)


@pytest.mark.parametrize("choice", ["ipc_ce", "auto"])
def test_ring_comm_probe_failure_falls_back_and_caches(monkeypatch: pytest.MonkeyPatch, fake_relay, choice):
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, choice)
    monkeypatch.setattr(rpc.ring_ce_comm, "probe", lambda: (False, "no DeepSymm relay"))
    group = _fake_group(monkeypatch, world_size=2)

    assert rpc.get_ring_pull_comm(group) is None
    assert rpc._states == {"g": None}
    assert _FakeCeState.built == []
    # Cached: the second call is a dict lookup, no collective.
    monkeypatch.setattr(dist, "all_gather_object", _no_collectives)
    assert rpc.get_ring_pull_comm(group) is None


@pytest.mark.parametrize("choice", ["ipc_ce", "auto"])
def test_ring_comm_peer_without_relay_falls_back_everywhere(monkeypatch: pytest.MonkeyPatch, fake_relay, choice):
    """Rank 0 has the DeepSymm relay, rank 1 does not: rank 0 must not build one either."""
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, choice)
    group = _fake_group(
        monkeypatch, world_size=2, peers=[(False, socket.gethostname(), "deep_symm._C has no RingControl")]
    )

    assert rpc.get_ring_pull_comm(group) is None
    assert rpc._states == {"g": None}
    assert _FakeCeState.built == []


def test_ring_comm_group_across_hosts_falls_back(monkeypatch: pytest.MonkeyPatch, fake_relay):
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, "ipc_ce")
    group = _fake_group(monkeypatch, world_size=2, peers=[(True, "some-other-host", "")])

    assert rpc.get_ring_pull_comm(group) is None
    assert _FakeCeState.built == []


def test_ring_comm_relay_warm_up_failure_falls_back(monkeypatch: pytest.MonkeyPatch, fake_relay):
    """The relay's IPC handle exchange raises on this rank: the second agree round must turn
    that into xccl on every rank."""
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, "auto")
    _FakeCeState.fail_warm_up = True
    group = _fake_group(monkeypatch, world_size=2)

    assert rpc.get_ring_pull_comm(group) is None
    assert rpc._states == {"g": None}


def test_ring_comm_single_rank_is_xccl(monkeypatch: pytest.MonkeyPatch, fake_relay):
    monkeypatch.setenv(rpc.RING_COMM_TRANSPORT_ENV, "ipc_ce")
    group = _fake_group(monkeypatch, world_size=1)

    assert rpc.get_ring_pull_comm(group) is None
    assert _FakeCeState.built == []


def test_release_all_clears_and_releases_states(fake_relay):
    released = []

    class _State:
        def __init__(self, name):
            self.name = name

        def release(self):
            released.append(self.name)

    rpc._states.update({"a": _State("a"), "b": None, "c": _State("c")})

    rpc.release_all()

    assert rpc._states == {}
    assert released == ["a", "c"]


def test_xpu_platform_releases_a_loaded_relay_module_only(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

    released = []
    name = "vllm_omni.platforms.xpu.distributed.ring_pull_comm"
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(release_all=lambda: released.append(True)))
    XPUOmniPlatform.release_ring_kv_comms()
    monkeypatch.delitem(sys.modules, name)
    XPUOmniPlatform.release_ring_kv_comms()

    assert released == [True]
