# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
import torch.distributed as dist

from tests.diffusion.weight_management.fakes import (
    FakeHostWeightManager,
    FakeLoader,
    FakeOffloader,
    FakePlacementPlan,
    make_startup_context,
    run_startup,
)
from tests.diffusion.weight_management.test_group_multiproc import init_gloo, launch_workers
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.group import GroupConfirmation
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.policy import (
    ComponentRef,
    HostPolicy,
    parse_policy_choice,
    resolve_selection,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.parallel]


class _Loader(FakeLoader):
    def build_structure(self):
        model, _ = super().build_structure()
        name = "vae" if self.ctx.rank == 1 else "dit"
        declare_components(model, [ComponentDecl(name, name, "0")])
        return model, build_catalog(model)

    def preflight(self, catalog, plan):
        result = super().preflight(catalog, plan)
        return replace(result, content_identities={name: "same" for name in catalog.entries})


class _Offloader(FakeOffloader):
    def plan(self, catalog, topology, policy):
        selection = resolve_selection(
            policy,
            [ComponentRef(name, catalog.entries[name].decl.role, False) for name in catalog.declaration_order],
            pipeline="TinyPipeline",
        )
        return FakePlacementPlan(unmatched=frozenset(selection.unmatched))


class _Factory:
    def create(self, ctx):
        events: list[str] = []
        self.hwm = FakeHostWeightManager(ctx, events)
        return _Loader(ctx, events), self.hwm, _Offloader(ctx, events)


def _worker(rank, world_size, ports, key, queue):
    init_gloo(rank, world_size, ports)
    channel = GroupConfirmation(
        world_size=world_size, rank=rank, cpu_group=dist.group.WORLD if world_size > 1 else None
    )
    context = make_startup_context(rank=rank, world_size=world_size)
    context.od_config.model_class_name = "TinyPipeline"
    context = replace(
        context, policy=parse_policy_choice(None, {"components": {key: {"mode": "module"}}}, host=HostPolicy(False, 0))
    )
    factory = _Factory()
    try:
        try:
            handle = run_startup(context, factory=factory, group=channel)
        except PlanningError as exc:
            assert factory.hwm.storage is None
            queue.put((rank, (exc.what, exc.fix)))
        else:
            handle.close()
            queue.put((rank, ("ok", None)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("world_size,key", [(1, "typo"), (1, "dit"), (2, "typo"), (2, "vae")])
def test_driver_intersects_strict_misses_before_allocation(world_size, key):
    results = launch_workers(_worker, world_size, key)
    if key != "typo":
        assert all(what == "ok" for what, _ in results.values())
    else:
        for rank, (what, fix) in results.items():
            role = "vae" if rank else "dit"
            assert "offload policy key(s) 'typo' match no component of TinyPipeline on any rank" in what
            assert f"declared on this rank: {role} ({role})" in what
            assert fix == "remove the key(s), or use one of the declared component names or roles"
