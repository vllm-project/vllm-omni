# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A selected startup rebuilds despite surviving sealed listeners from an old epoch."""

import os
import secrets
import socket
from dataclasses import replace

import pytest
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_coupled_election import MANIFEST, NAMES, FixedManager
from tests.diffusion.weight_management.host.test_coupled_plan import inputs
from tests.diffusion.weight_management.host.test_layout import HostPlan, ShardRequest, ShardUnitRequest
from vllm_omni.diffusion.weight_management.host.share import data_endpoint
from vllm_omni.diffusion.weight_management.interfaces import Elections, RankFingerprints
from vllm_omni.diffusion.weight_management.loader import FinalEntry, FinalManifest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def generation(deployment, startup):
    """Run two TP singleton sets with real listeners, memfds, sealing and rebinding."""
    topology, _ = inputs()
    topology = replace(
        topology,
        deployment_id=deployment,
        replica_startup_id=startup,
        records=tuple(replace(record, pid=os.getpid(), available_bytes=2**40) for record in topology.records),
    )
    managers, layouts, elections, storage = [], [], [], []
    names = []
    try:
        for rank in range(2):
            manager = FixedManager(make_startup_context(rank=rank, world_size=2), topology.records[rank], deployment)
            layout = manager.layout(
                HostPlan(ShardRequest((ShardUnitRequest("dit", "dit", "local", NAMES),), {}, staging_bytes=0)), MANIFEST
            )
            layout.bind_groups({})
            managers.append(manager)
            layouts.append(layout)
        fingerprints = tuple(
            RankFingerprints(
                rank, {"dit": f"source-{rank}"}, layouts[rank].plan_fingerprint, {}, MANIFEST.write_groups, NAMES
            )
            for rank in range(2)
        )
        plans = [manager.share_plan(topology, fingerprints) for manager in managers]
        elections = [manager.elect(plan) for manager, plan in zip(managers, plans)]
        claims = tuple(election.cohort_record() for election in elections)
        for election in elections:
            election.complete(claims)
        records = tuple(election.record() for election in elections)
        for rank, (manager, layout, plan, election) in enumerate(zip(managers, layouts, plans, elections)):
            decisions = Elections(election, records)
            manager.admit(topology, plan, decisions, layout)
            owned = manager.allocate(layout, plan, decisions)
            storage.append(owned)
            election.close()
            owned.connect_writer()
            tensors = {name: nn.Parameter(owned.view(name), requires_grad=False) for name in NAMES}
            for name, tensor in tensors.items():
                if not tensor.is_meta:
                    tensor.data.fill_(8 if name.endswith("scale") else 2 + 6 * rank)
                owned.note_written(name)
            final = FinalManifest(
                1,
                MANIFEST.digest(),
                tuple(
                    FinalEntry(
                        name,
                        "dit",
                        (1,),
                        entry.dtype,
                        (1,),
                        "host",
                        name,
                        (),
                        "shared" if tensors[name].is_meta else "self",
                    )
                    for name, entry in zip(NAMES, MANIFEST.entries)
                ),
                _live={name: (tensor,) for name, tensor in tensors.items()},
            )
            del tensor
            owned.seal(final)
            assert all(tensors[name].item() == (8 if name.endswith("scale") else 2 + 6 * rank) for name in NAMES)
            names.append(data_endpoint(plan.set_for(rank), records[rank].owner_startup_id))
        return plans[0], records, storage, tuple(names)
    except BaseException:
        for owned in storage:
            owned.close()
        for election in elections:
            election.close()
        raise


def test_old_epoch_orphan_does_not_block_reconstruction_or_capture_late_consumers():
    """Closing the old anchor leaves one old listener alive while a new epoch builds."""
    deployment = secrets.token_hex(16)
    old_plan, old_records, old_storage, old_names = generation(deployment, secrets.token_hex(16))
    new_storage = []
    late_storage = []
    all_names = set(old_names)
    try:
        anchor = old_plan.cohorts[0].anchor_rank
        old_storage[anchor].close()
        new_plan, new_records, new_storage, new_names = generation(deployment, secrets.token_hex(16))
        all_names.update(new_names)
        assert tuple(item.share_fingerprint for item in old_plan.sets) == tuple(
            item.share_fingerprint for item in new_plan.sets
        )
        assert old_records[0].owner_startup_id != new_records[0].owner_startup_id
        assert set(old_names).isdisjoint(new_names)
        _, late_records, late_storage, late_names = generation(deployment, secrets.token_hex(16))
        assert all(record.outcome == "remote" for record in late_records)
        assert tuple(late_names) == new_names
        assert all(record.owner_startup_id == new_records[0].owner_startup_id for record in late_records)
    finally:
        for storage in (*old_storage, *new_storage, *late_storage):
            storage.close()
    for name in (*all_names, old_plan.cohorts[0].socket_name):
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC) as probe:
            probe.bind(name)
