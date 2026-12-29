# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Basic-profile election exchanges real private demand without shared resources."""

from multiprocessing.reduction import ForkingPickler

import pytest

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import Entry, HostPlan, request
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl, LocalRecord
from vllm_omni.diffusion.weight_management.interfaces import HostRequest, RankFingerprints, Topology
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("nonempty", [True, False])
def test_private_election_reports_demand_and_fresh_capacity(nonempty, monkeypatch):
    manager = HostWeightManagerImpl(make_startup_context())
    local = LocalRecord(0, 123, "host", "machine", None, (), 2 * 1024**3, "fixture")
    topo = Topology("a" * 32, False, 0, 1, (local,), ())
    req = request("encoder.a") if nonempty else HostRequest((), {}, 0, 0, True)
    manifest = ExpectedManifest(1, (Entry("encoder.a"),))
    host_layout = manager.layout(HostPlan(req), manifest)
    fingerprints = (RankFingerprints(0, {}, host_layout.plan_fingerprint, {}),)
    with pytest.raises(LifecycleError, match="confirmed layout"):
        manager.share_plan(topo, fingerprints)
    host_layout.bind_groups({})
    plan = manager.share_plan(topo, fingerprints)
    assert plan.sets == () and plan.set_for(0) is None
    with pytest.raises(IndexError):
        plan.set_for(-1)
    calls = []

    def sample():
        calls.append("sample")
        return local

    monkeypatch.setattr(manager, "local_record", sample)
    decision = manager.elect(plan)
    record = decision.record()
    assert calls == ["sample"]
    assert record.outcome == ("private" if nonempty else "none")
    assert record.demand == host_layout.demand()
    assert record.available_bytes == local.available_bytes
    assert ForkingPickler.loads(ForkingPickler.dumps(record)) == record
    decision.close()
    decision.close()
    with pytest.raises(LifecycleError, match="already created"):
        manager.elect(plan)
