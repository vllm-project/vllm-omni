# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure sharing identities and writer-replica contribution roles."""

from dataclasses import replace

import pytest

from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
from vllm_omni.diffusion.weight_management.host.layout import HostDemand
from vllm_omni.diffusion.weight_management.host.record import LocalKey, LocalRecord
from vllm_omni.diffusion.weight_management.host.share import build_share_plan, resolve_roles, sharing_fingerprint
from vllm_omni.diffusion.weight_management.interfaces import RankFingerprints, Topology

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def topology(count=2, scoped=True):
    key = LocalKey("boot", (1, 2), (3, 4), (5, 6), 1000)
    records = tuple(LocalRecord(rank, 100 + rank, "host", "boot", key, (), 123, "test") for rank in range(count))
    return Topology("a" * 32, scoped, 2, count, records, ())


def fingerprints(count=2):
    return tuple(RankFingerprints(rank, {"dit": "d", "encoder": "e"}, "b" * 32, {}) for rank in range(count))


def test_whole_component_identity_and_plan_define_sets():
    topo = topology(4)
    fps = fingerprints(4)
    fps = (
        fps[0],
        replace(fps[1], content_identities={"encoder": "e", "dit": "d"}),
        replace(fps[2], content_identities={"dit": "d"}),
        replace(fps[3], plan_fingerprint="b" * 32 + "/private"),
    )
    plan = build_share_plan(topo, fps)
    assert tuple(item.members for item in plan.sets) == ((0, 1), (2,))
    assert plan.set_for(0) is plan.set_for(1)
    assert plan.set_for(0).representative == 0
    assert plan.set_for(3) is None
    assert plan.private_reasons[3]
    changed = build_share_plan(replace(topo, deployment_id="c" * 32, stage_id=99), fps)
    assert changed.sets[0].share_fingerprint == plan.sets[0].share_fingerprint
    assert changed.sets[0].socket_name != plan.sets[0].socket_name
    assert len(plan.sets[0].socket_name) == 80
    with pytest.raises(IndexError):
        plan.set_for(-1)


def test_unscoped_singleton_missing_keys_and_empty_content_are_private():
    topo = topology(3, scoped=False)
    topo = replace(topo, records=(topo.records[0], replace(topo.records[1], local_key=None), topo.records[2]))
    fps = (*fingerprints(2), replace(fingerprints(3)[2], plan_fingerprint=""))
    plan = build_share_plan(topo, fps)
    assert not plan.sets
    assert plan.private_reasons[0] and plan.private_reasons[1]
    assert plan.private_reasons[2] is None
    assert build_share_plan(topology(1), fingerprints(1)).set_for(0) is not None


def test_local_identity_and_tp_content_separate_sharing():
    topo = topology()
    fps = fingerprints()
    first = sharing_fingerprint(topo.records[0].local_key, fps[0])
    assert first != sharing_fingerprint(replace(topo.records[0].local_key, memory_cgroup=(7, 8)), fps[0])
    assert first != sharing_fingerprint(topo.records[0].local_key, replace(fps[0], content_identities={"dit": "tp1"}))


@pytest.mark.parametrize(
    "outcome,expected",
    [("writer", ("coordinator", "producer")), ("remote", ("waiter", "waiter")), ("private", ("private", "private"))],
)
def test_fixed_roles_allow_only_elected_replica_to_contribute(outcome, expected):
    plan = build_share_plan(topology(), fingerprints())
    demand = HostDemand(100, 0, 0, 0, 0)
    records = tuple(
        ElectionRecord(
            rank,
            outcome if rank == 0 else "none",
            plan.sets[0].share_fingerprint,
            100,
            2,
            False,
            100,
            1000,
            demand,
            None,
        )
        for rank in range(2)
    )
    assert resolve_roles(plan, records) == expected
