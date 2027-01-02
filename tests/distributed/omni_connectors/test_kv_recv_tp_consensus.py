# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-TP KV receive consensus (#5627) — CPU-testable mechanism.

In pure TP (LOCAL role) each rank fetches its own KV shard independently and
``distribute_kv_cache`` is a no-op, so one rank's silent receive timeout used
to send only that rank into the pipeline's no-KV prefill — desyncing TP
collectives until the NCCL watchdog killed the worker. These tests cover the
identical-state verdict exchange: skip guards, both rank roles, KV dropping
on any cross-rank divergence (primary or CFG companion roles), that the
exchange runs on the TP group and never on ``world`` (which also holds DP/PP
ranks working on other requests), and the wiring from both distributed-receive
entry points.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVCacheConfig,
    OmniKVTransferManager,
    ReceiveRole,
    _TransferTopoConfig,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeGroup:
    """Scripted stand-in for one rank's view of a GroupCoordinator."""

    def __init__(self, rank_in_group, world_size, peer_signatures=None, verdict=None):
        self.rank_in_group = rank_in_group
        self.world_size = world_size
        self._peer_signatures = list(peer_signatures or [])
        self._verdict = verdict
        self.sent = []
        self.broadcasts = []

    def recv_object(self, src):
        return self._peer_signatures.pop(0)

    def send_object(self, obj, dst):
        self.sent.append((obj, dst))

    def broadcast_object(self, obj=None, src=0):
        self.broadcasts.append(obj)
        return obj if obj is not None else self._verdict

    @property
    def touched(self):
        return bool(self.sent or self.broadcasts)


def _topo(role=ReceiveRole.LOCAL, tp_active=True, tp_group=None, world=None):
    tp_size = tp_group.world_size if tp_group is not None else 1
    return _TransferTopoConfig(
        role=role,
        tp_active=tp_active,
        cfg_size=1,
        cfg_rank=0,
        cfg_group=None,
        sp_size=1,
        sp_rank=0,
        sp_group=None,
        world=world,
        tp_group=tp_group,
        tp_size=tp_size,
    )


def _manager(topo, need_recv_cache=True):
    mgr = OmniKVTransferManager(OmniKVCacheConfig(need_recv_cache=need_recv_cache))
    mgr._topo_config = topo
    return mgr


def _req_with_kv(rid="r1", cfg_text=False):
    kv = SimpleNamespace(key_cache=[], value_cache=[])
    sp = SimpleNamespace(past_key_values=kv, kv_metadata={"ropes": [3]})
    if cfg_text:
        sp.cfg_text_past_key_values = SimpleNamespace(key_cache=[], value_cache=[])
    return SimpleNamespace(
        request_id=rid,
        past_key_values=kv,
        kv_metadata={"ropes": [3]},
        sampling_params=sp,
    )


def _signature_of(req, received=True):
    return (received, tuple(sorted(OmniKVTransferManager._collect_request_kv_payload(req))))


# --------------------------------------------------------------------------- #
#  Skip guards — no exchange may happen (a one-sided exchange would deadlock)
# --------------------------------------------------------------------------- #


def test_pass_through_outside_pure_tp():
    group = _FakeGroup(0, 2, peer_signatures=[(False, ())])
    for topo in (
        _topo(role=ReceiveRole.LEADER, tp_active=True, tp_group=group),
        _topo(role=ReceiveRole.LOCAL, tp_active=False, tp_group=group),
        _topo(role=ReceiveRole.LOCAL, tp_active=True, tp_group=None),
    ):
        mgr = _manager(topo)
        assert mgr._tp_local_receive_consensus(_req_with_kv(), True) is True
        assert not group.touched


def test_pass_through_single_rank_group_no_recv_config_and_dummy():
    group = _FakeGroup(0, 1)
    assert _manager(_topo(tp_group=group))._tp_local_receive_consensus(_req_with_kv(), True) is True

    group2 = _FakeGroup(0, 2, peer_signatures=[(False, ())])
    mgr = _manager(_topo(tp_group=group2), need_recv_cache=False)
    assert mgr._tp_local_receive_consensus(_req_with_kv(), True) is True

    mgr3 = _manager(_topo(tp_group=group2))
    dummy = _req_with_kv(rid=DUMMY_DIFFUSION_REQUEST_ID)
    assert mgr3._tp_local_receive_consensus(dummy, False) is False
    assert not group2.touched


def test_world_group_is_never_used_for_the_exchange():
    """DP replicas / PP stages live in ``world`` and work on other requests —
    the exchange must be scoped to the TP group (review #5636, P1)."""
    tp_group = _FakeGroup(0, 2, peer_signatures=[(True, ())])
    world = _FakeGroup(0, 4, peer_signatures=[(False, ()), (False, ()), (False, ())])
    mgr = _manager(_topo(tp_group=tp_group, world=world))
    req = SimpleNamespace(request_id="r1", sampling_params=SimpleNamespace())

    assert mgr._tp_local_receive_consensus(req, True) is True
    assert tp_group.touched
    assert not world.touched


# --------------------------------------------------------------------------- #
#  Rank 0: collects signatures, decides, broadcasts
# --------------------------------------------------------------------------- #


def test_rank0_drops_kv_when_peer_missed_primary():
    req = _req_with_kv()
    peer_sig = (False, ())
    group = _FakeGroup(0, 2, peer_signatures=[peer_sig])
    mgr = _manager(_topo(tp_group=group))

    assert mgr._tp_local_receive_consensus(req, True) is False
    assert group.broadcasts == [False]  # peers were told to fall back too
    assert req.past_key_values is None
    assert req.kv_metadata is None
    assert req.sampling_params.past_key_values is None
    assert req.sampling_params.kv_metadata is None


def test_rank0_keeps_kv_when_all_ranks_match():
    req = _req_with_kv()
    group = _FakeGroup(0, 2, peer_signatures=[_signature_of(req)])
    mgr = _manager(_topo(tp_group=group))

    assert mgr._tp_local_receive_consensus(req, True) is True
    assert group.broadcasts == [True]
    assert req.past_key_values is not None
    assert req.sampling_params.past_key_values is not None


def test_rank0_drops_kv_on_companion_role_divergence():
    """Primary received everywhere but cfg_text only landed on this rank —
    divergent branch caches would desync TP collectives (review #5636, P1)."""
    req = _req_with_kv(cfg_text=True)
    peer_sig = _signature_of(_req_with_kv(cfg_text=False))  # peer lacks cfg_text
    group = _FakeGroup(0, 2, peer_signatures=[peer_sig])
    mgr = _manager(_topo(tp_group=group))

    assert mgr._tp_local_receive_consensus(req, True) is False
    assert group.broadcasts == [False]
    assert req.past_key_values is None
    assert req.sampling_params.cfg_text_past_key_values is None


def test_rank0_keeps_symmetric_partial_state():
    """cfg_text absent on every rank is consistent — Bagel's empty
    unconditional branch — and must NOT be cleared or failed."""
    req = _req_with_kv(cfg_text=False)
    group = _FakeGroup(0, 2, peer_signatures=[_signature_of(req)])
    mgr = _manager(_topo(tp_group=group))

    assert mgr._tp_local_receive_consensus(req, True) is True
    assert req.past_key_values is not None


def test_rank0_own_miss_fails_verdict_even_if_peers_received():
    req = SimpleNamespace(request_id="r1", sampling_params=SimpleNamespace())
    group = _FakeGroup(0, 3, peer_signatures=[(True, ("past_key_values",)), (True, ("past_key_values",))])
    mgr = _manager(_topo(tp_group=group))
    assert mgr._tp_local_receive_consensus(req, False) is False
    assert group.broadcasts == [False]


# --------------------------------------------------------------------------- #
#  Rank > 0: reports signature, honors verdict
# --------------------------------------------------------------------------- #


def test_follower_rank_drops_kv_on_negative_verdict():
    req = _req_with_kv()
    sig_before_clear = _signature_of(req)
    group = _FakeGroup(1, 2, verdict=False)
    mgr = _manager(_topo(tp_group=group))

    assert mgr._tp_local_receive_consensus(req, True) is False
    assert group.sent == [(sig_before_clear, 0)]
    assert req.past_key_values is None
    assert req.sampling_params.past_key_values is None


def test_follower_rank_keeps_kv_on_positive_verdict():
    req = _req_with_kv()
    group = _FakeGroup(1, 2, verdict=True)
    mgr = _manager(_topo(tp_group=group))

    assert mgr._tp_local_receive_consensus(req, True) is True
    assert group.sent == [(_signature_of(req), 0)]
    assert req.past_key_values is not None


# --------------------------------------------------------------------------- #
#  Wiring — both distributed-receive entry points run the consensus
# --------------------------------------------------------------------------- #


def _wired_manager(monkeypatch, consensus_calls):
    mgr = _manager(_topo(tp_group=_FakeGroup(0, 2)))

    def fake_consensus(req, received):
        consensus_calls.append(received)
        return False

    monkeypatch.setattr(mgr, "_tp_local_receive_consensus", fake_consensus)
    monkeypatch.setattr(mgr, "receive_multi_kv_cache", lambda *a, **k: True)
    return mgr


def test_receive_multi_kv_cache_distributed_runs_consensus(monkeypatch):
    calls: list[bool] = []
    mgr = _wired_manager(monkeypatch, calls)
    assert mgr.receive_multi_kv_cache_distributed(_req_with_kv()) is False
    assert calls == [True]


def test_consume_and_distribute_kv_cache_runs_consensus(monkeypatch):
    calls: list[bool] = []
    mgr = _wired_manager(monkeypatch, calls)
    assert mgr.consume_and_distribute_kv_cache(_req_with_kv()) is False
    assert calls == [True]


@pytest.mark.parametrize(
    "pp_rank,cfg_size,cfg_rank,expected",
    [
        (0, 1, 0, ["pp"]),
        (1, 1, 0, ["pp"]),
        (0, 2, 0, ["cfg_send", "sp", "pp"]),
        (0, 2, 1, ["cfg_recv", "sp", "pp"]),
        (1, 2, 1, ["pp"]),
    ],
)
def test_sync_tp_fallback_distributes_cfg_sp_before_pp(pp_rank, cfg_size, cfg_rank, expected, mocker):
    leader = pp_rank == 0 and cfg_rank == 0
    topo = _TransferTopoConfig(
        role=ReceiveRole.LEADER if leader else ReceiveRole.FOLLOWER,
        tp_active=True,
        cfg_size=cfg_size,
        cfg_rank=cfg_rank,
        cfg_group="cfg",
        sp_size=cfg_size,
        sp_rank=0,
        sp_group="sp",
        world="world",
        pp_size=2,
        pp_rank=pp_rank,
        pp_group="pp",
    )
    manager = _manager(topo)
    payload = {"past_key_values": object()}
    calls = []
    manager._collect_request_kv_payload = mocker.Mock(return_value=payload)
    manager._build_cfg_rank_local_payloads = mocker.Mock(return_value=[payload, payload])
    manager._cfg_scatter = mocker.Mock(side_effect=lambda *args: calls.append("cfg_send"))

    def receive(*args):
        calls.append("cfg_recv")
        return payload

    def broadcast(group, data, device, src):
        calls.append(group)
        assert data is (payload if pp_rank == 0 else None)
        return payload

    manager._recv_kv_payload = receive
    manager._broadcast_kv_payload = broadcast
    assert manager.distribute_kv_cache(_req_with_kv("A"), received=leader) is payload
    assert calls == expected
    manager.close()


def test_sync_pp0_readers_preserve_tp_receive_consensus():
    group = _FakeGroup(0, 2, peer_signatures=[(False, ())])
    manager = _manager(replace(_topo(tp_group=group), role=ReceiveRole.LEADER, pp_size=2))
    request = _req_with_kv()
    assert manager._tp_local_receive_consensus(request, True) is False
    assert group.broadcasts == [False]
    assert not manager._collect_request_kv_payload(request)
    manager.close()


@pytest.mark.parametrize("has_companions,has_collector", [(False, False), (True, False), (False, True), (True, True)])
def test_sync_receive_skips_unused_kv_distribution(has_companions, has_collector, monkeypatch):
    manager = _manager(_topo(), need_recv_cache=False)
    request = _req_with_kv() if has_companions else SimpleNamespace(request_id="r1")
    if has_companions:
        request.sampling_params.cfg_kv_request_ids = {"text": "companion"}
    received = []
    distributed = []

    def receive(req, collector, target_device):
        received.append((req, collector))
        return False

    def distribute(req, target_device, *, received):
        distributed.append(req)

    def collect(*args):
        return {}

    collector = collect if has_collector else None
    monkeypatch.setattr(manager, "receive_multi_kv_cache", receive)
    monkeypatch.setattr(manager, "distribute_kv_cache", distribute)

    assert not manager.receive_multi_kv_cache_distributed(request, cfg_kv_collect_func=collector)
    if has_companions and has_collector:
        assert received == [(request, collector)]
        assert distributed == [request]
    else:
        assert not received
        assert not distributed
