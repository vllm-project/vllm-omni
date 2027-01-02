# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Strict resident runtime fixtures; platform admission is substituted on CPU."""

from __future__ import annotations

from dataclasses import dataclass
from operator import attrgetter
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import FakeHostStorage, FakeHostWeightManager, make_startup_context
from vllm_omni.diffusion.weight_management.components import (
    _CATALOGS,
    ComponentCatalog,
    ComponentDecl,
    declare_components,
)
from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.interfaces import ParallelCoordinate, RankCoordinates, Topology
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest


@dataclass(frozen=True)
class FinalEntry:
    name: str
    component: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    residency: str
    storage_key: str | None
    aliases: tuple[str, ...]
    written: str = "self"


@dataclass(frozen=True)
class FinalManifest:
    entries: tuple[FinalEntry, ...]
    bindings: dict[str, tuple[torch.Tensor, ...]]
    version: int = 1
    expected_digest: str = "owned-by-loader"

    def live(self, name):
        return self.bindings[name]


class Storage(FakeHostStorage):
    def view(self, name):
        pytest.fail("resident runtime must not request host views")

    def ranges(self, unit):
        pytest.fail("resident runtime must not request host ranges")


def manifest_for(model, catalog):
    entries = []
    bindings = {}
    for component, entry in catalog.entries.items():
        for tensor in entry.tensors:
            entries.append(
                FinalEntry(
                    tensor.name,
                    component,
                    tensor.shape,
                    tensor.dtype,
                    tensor.stride,
                    "hsdp" if entry.hsdp_managed else "device",
                    None,
                    tensor.aliases,
                )
            )
            refs = tuple(attrgetter(name)(model) for name in (tensor.name, *tensor.aliases))
            for name in (tensor.name, *tensor.aliases):
                bindings[name] = refs
    return FinalManifest(tuple(sorted(entries, key=lambda item: item.name)), bindings)


def topology(fs=1):
    one = ParallelCoordinate(1, 0)
    coordinate = RankCoordinates(one, one, one, one, one, one, one, None, ParallelCoordinate(fs, 0))
    return Topology("0" * 32, False, 0, 1, (), (coordinate,))


@pytest.fixture
def compile_backend(unified, monkeypatch):
    from weakref import WeakKeyDictionary

    from vllm_omni.diffusion import compile as compilation

    monkeypatch.setattr(compilation, "_component_residency", WeakKeyDictionary(), raising=False)
    return unified


def record_compiles(monkeypatch):
    calls = []

    def compile_fn(fn, **kwargs):
        calls.append((fn, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", compile_fn)
    return calls


@pytest.fixture
def resident_inputs(monkeypatch):
    from vllm_omni.diffusion.weight_management.offload import create_offloader, transaction

    events: list[str] = []

    def free_memory(device):
        events.append("free")
        return 1_000_000

    platform = SimpleNamespace(empty_cache=lambda: events.append("empty"), get_free_memory=free_memory)
    monkeypatch.setattr(transaction, "current_omni_platform", platform)
    model = nn.Module()
    model.body = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 2))
    model.body[1].register_buffer("scratch", torch.arange(4), persistent=False)
    declare_components(model, (ComponentDecl("body", "dit", "body"),))
    catalog = build_catalog(model)
    ctx = make_startup_context()
    offloader = create_offloader(ctx)
    storage = Storage()
    return SimpleNamespace(
        model=model,
        catalog=catalog,
        ctx=ctx,
        offloader=offloader,
        storage=storage,
        platform=platform,
        events=events,
    )


@pytest.fixture
def resident(resident_inputs):
    resident_inputs.plan = resident_inputs.offloader.plan(resident_inputs.catalog, topology(), None)
    return resident_inputs


def registered_catalog(model, entries, declaration_order=None, **facts):
    source = build_catalog(model)
    owners = {}
    for entry in source.entries.values():
        for root in entry.roots:
            module = attrgetter(root)(model) if root else model
            for path, _module in module.named_modules(prefix=root, remove_duplicate=False):
                try:
                    owners[path] = source.module_owner(path)
                except PlanningError:
                    pass
    catalog = ComponentCatalog(entries, declaration_order or tuple(entries), module_owners=owners, **facts)
    _CATALOGS[model] = catalog
    return catalog


def prepare(resident):
    resident.plan.bind_groups({})
    return resident.offloader.prepare_materialization(resident.model, resident.plan, resident.storage)


def commit(resident):
    return prepare(resident).commit(manifest_for(resident.model, resident.catalog))


class Loader:
    def __init__(self, resident):
        self.resident = resident
        self.close_count = 0

    def build_structure(self):
        return self.resident.model, self.resident.catalog

    def preflight(self, catalog, plan):
        assert catalog is self.resident.catalog and plan.host_request().units == ()
        return SimpleNamespace(
            content_identities={name: name for name in catalog.entries},
            expected_manifest=expected_manifest(catalog),
        )

    def write(self, model, storage, transaction):
        assert storage.connected
        with self.resident.ctx.memory_pools.weights():
            for name, param in model.named_parameters():
                assert transaction.target(name) is None
                param.data.fill_(2)

    def finalize(self, model, storage):
        manifest = manifest_for(model, self.resident.catalog)
        storage.seal(manifest)
        model.eval()
        return manifest

    def close(self):
        self.close_count += 1


class HostManager(FakeHostWeightManager):
    def layout(self, plan, expected_manifest):
        assert plan.host_request().units == () and expected_manifest
        return super().layout(plan, expected_manifest)

    def allocate(self, layout, share_plan, elections):
        self.storage = Storage(self.election)
        return self.storage


class RuntimeFactory:
    def __init__(self, resident):
        self.resident = resident
        self.loader = Loader(resident)
        self.hwm = HostManager(resident.ctx, [])

    def create(self, ctx):
        assert ctx is self.resident.ctx
        return self.loader, self.hwm, self.resident.offloader
