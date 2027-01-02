# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Module transaction ownership and sealed-host materialization boundaries."""

import weakref
from dataclasses import replace
from operator import attrgetter
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import FinalEntry, FinalManifest, topology
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import (
    CommitError,
    DeviceCapacityError,
    LifecycleError,
    PrepareError,
    RuntimeFault,
)
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload import transaction
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class Storage:
    """Strict CPU views for the transaction, with a real sealed-view prohibition."""

    def __init__(self, plan, model):
        """Allocate actual CPU tensor views for the plan's canonical host keys."""
        self.views = {
            name: torch.empty_strided(t.shape, t.stride, dtype=t.dtype)
            for name, t in plan._tensors.items()
            if plan.placement(name).residency == "host"
        }
        self.connected = False
        self.sealed = False
        self.close_count = 0
        self.view_calls: list[str] = []
        self.model = model

    def connect_writer(self):
        """Enable writable views for the simulated Loader phase."""
        self.connected = True

    def view(self, name):
        """Reject view acquisition outside the connected, unsealed write phase."""
        if not self.connected or self.sealed:
            raise LifecycleError("host views require connected unsealed storage")
        self.view_calls.append(name)
        return self.views[name]

    def ranges(self, unit):
        """These materialized tensors have no checkpoint pages to warm."""
        assert self.sealed
        return []

    def seal(self, manifest):
        """Publish the test's immutable service phase."""
        self.sealed = True

    def close(self):
        """Verify guard teardown precedes releasing local views."""
        assert all("_apply" not in module.__dict__ for module in self.model.modules())
        self.close_count += 1
        self.views.clear()


def tied_model(**buffers):
    model = nn.Module()
    model.text = nn.Linear(3, 2, bias=False)
    model.text.tie = model.text.weight
    for name, buffer in buffers.items():
        model.text.register_buffer(name, buffer)
    model.dit = nn.Linear(2, 3, bias=False)
    declare_components(model, (ComponentDecl("text", "text_encoder", "text"), ComponentDecl("dit", "dit", "dit")))
    return model


def module_case(model):
    catalog = build_catalog(model)
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    planner = UnifiedOffloader(ctx)
    plan = planner.plan(catalog, topology(), parse_policy_choice("module", None, host=HostPolicy(False, 0)))
    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    return SimpleNamespace(model=model, catalog=catalog, ctx=ctx, plan=plan, planner=planner)


@pytest.fixture
def module_tx(monkeypatch):
    """Use real module/catalog/CPU tensors and substitute only accelerator telemetry."""
    model = tied_model(layout=torch.ones(1, 2, 2, 2).contiguous(memory_format=torch.channels_last))
    case = module_case(model)
    case.plan.bind_groups({})
    case.platform = SimpleNamespace(empty_cache=lambda: None, get_free_memory=lambda device: 100_000)
    monkeypatch.setattr(transaction, "current_omni_platform", case.platform)
    case.storage = Storage(case.plan, model)
    return case


def write_and_seal(case, tx):
    """Emulate Loader writes and buffer replacement, then publish exact live aliases."""
    case.storage.connect_writer()
    entries = []
    bindings = {}
    values = {}
    for component, entry in case.catalog.entries.items():
        for tensor in entry.tensors:
            original = attrgetter(tensor.name)(case.model)
            values[tensor.name] = original.detach().clone()
            target = tx.target(tensor.name)
            if target is not None:
                target.copy_(original)
                if tensor.kind == "parameter":
                    original.data = target
                else:
                    owner = attrgetter(tensor.module)(case.model)
                    owner._buffers[tensor.name.rsplit(".", 1)[-1]] = target
            refs = tuple(
                {id(t): t for t in (attrgetter(name)(case.model) for name in (tensor.name, *tensor.aliases))}.values()
            )
            for name in (tensor.name, *tensor.aliases):
                bindings[name] = refs
            residency = case.plan.placement(tensor.name).residency
            entries.append(
                FinalEntry(
                    tensor.name,
                    component,
                    tensor.shape,
                    tensor.dtype,
                    tensor.stride,
                    residency,
                    tensor.name if residency == "host" else None,
                    tensor.aliases,
                )
            )
    manifest = FinalManifest(tuple(entries), bindings)
    case.storage.seal(manifest)
    return manifest, values


def test_module_targets_resolve_aliases_and_preserve_storage_phase(module_tx):
    """Only canonical host views are requested while the transaction remains open."""
    case = module_tx
    tx = transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    case.storage.connect_writer()
    assert tx.target("text.weight") is tx.target("text.tie") is case.storage.views["text.weight"]
    assert case.storage.view_calls == ["text.weight", "text.weight"]
    tx.abort()
    tx.abort()
    assert case.storage.close_count == 1
    with pytest.raises(LifecycleError):
        tx.target("text.weight")


def test_module_commit_uses_final_live_host_views_after_seal(module_tx):
    """Commit never reacquires writable views and leaves activation to runtime hooks."""
    case = module_tx
    with pytest.raises(LifecycleError, match="groups must be bound"):
        case.planner.prepare_materialization(case.model, replace(case.plan), case.storage)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, expected = write_and_seal(case, tx)
    view_calls = tuple(case.storage.view_calls)
    runtime = tx.commit(manifest)
    assert tuple(case.storage.view_calls) == view_calls
    assert all(param.numel() == 0 for param in case.model.parameters())
    assert case.model.text.layout.numel() == 0
    assert all(entry.fully_resident is False for entry in case.catalog.entries.values())
    with runtime.execution(), runtime.grad_mode():
        inputs = torch.ones(1, 3)
        assert torch.equal(case.model.text(inputs), torch.nn.functional.linear(inputs, expected["text.weight"]))
        assert torch.equal(case.model.text.weight, expected["text.weight"])
        assert torch.equal(case.model.text.layout, expected["text.layout"])
    runtime.close()
    runtime.close()
    tx.abort()
    assert case.storage.close_count == 1 and case.model.text.weight.numel() == 0


@pytest.mark.parametrize("field,value", [("storage_key", None), ("residency", "device"), ("stride", (99, 1))])
def test_invalid_host_manifest_publishes_nothing(module_tx, field, value):
    """Every host field is validated before catalog writes or placeholder binding."""
    case = module_tx
    tx = transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    entries = (replace(manifest.entries[0], **{field: value}), *manifest.entries[1:])
    with pytest.raises(CommitError):
        tx.commit(replace(manifest, entries=entries))
    assert all(entry.fully_resident is None for entry in case.catalog.entries.values())
    assert all(param.numel() > 0 for param in case.model.parameters())
    assert all("_apply" not in module.__dict__ for module in case.model.modules())
    tx.abort()
    assert case.storage.close_count == 1 and all(param.numel() == 0 for param in case.model.parameters())
    assert case.model.text.layout.numel() == 0


def test_abort_detaches_replaced_buffers_without_final_manifest(module_tx):
    """Preparation retains original slots so a late writer failure cannot strand host views."""
    case = module_tx
    tx = transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    write_and_seal(case, tx)
    tx.abort()
    assert all(param.numel() == 0 for param in case.model.parameters())
    assert case.model.text.layout.numel() == 0 and case.storage.close_count == 1


def test_module_capacity_admission_precedes_staging_and_keeps_caller_owner(module_tx):
    """Service peak, not cold host bytes, is admitted before transfer allocation."""
    case = module_tx
    demand = case.plan.device_demand
    case.platform.get_free_memory = lambda device: demand.service_use_bytes - 1
    with pytest.raises(DeviceCapacityError):
        transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    assert case.storage.close_count == 0 and not case.ctx.memory_pools.events
    case.platform.get_free_memory = lambda device: demand.service_use_bytes
    tx = transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    tx.abort()
    assert case.storage.close_count == 1


def test_staging_prepare_failure_preserves_caller_storage(module_tx, monkeypatch):
    """Keep the wrapped exception alive while checking that staging has been released."""
    case = module_tx
    allocate = torch.empty
    acquired: list[weakref.ReferenceType[torch.Tensor]] = []

    def empty(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8 and args == (16,):
            if acquired:
                raise ValueError("second staging failed")
            tensor = allocate(*args, **kwargs)
            acquired.append(weakref.ref(tensor))
            return tensor
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    with pytest.raises(PrepareError) as caught:
        transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    assert isinstance(caught.value.__cause__, ValueError)
    assert "second staging" in str(caught.value.__cause__)
    assert acquired and acquired[0]() is None and case.storage.close_count == 0
    assert all(param.numel() > 0 for param in case.model.parameters())


def test_module_guard_keeps_declared_format_when_placeholders_are_empty(module_tx):
    """The movement guard probes the original layout rather than a one-dimensional placeholder."""
    case = module_tx
    tx = transaction.prepare_resident(case.ctx, case.model, case.plan, case.storage)
    manifest, expected = write_and_seal(case, tx)
    runtime = tx.commit(manifest)
    with pytest.raises(RuntimeFault, match="stride"):
        case.model.text.to(memory_format=torch.contiguous_format)
    case.model.text.to_empty(device="cpu")
    runtime._transfer.load("text/module")
    pointer = case.model.text.weight.data_ptr()
    case.model.text.to_empty(device="cpu")
    assert case.model.text.weight.data_ptr() == pointer
    assert torch.equal(case.model.text.weight, expected["text.weight"])
    runtime.close()


def test_commit_failure_keeps_module_resources_for_explicit_abort(module_tx, monkeypatch):
    """A failed hook installation cannot transfer or prematurely close host ownership."""
    case = module_tx
    ctx = case.ctx
    from unittest.mock import Mock

    monkeypatch.setattr(transaction, "install_guard", Mock(side_effect=RuntimeError("hook failure")))
    tx = transaction.prepare_resident(ctx, case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert case.storage.close_count == 0
    tx.abort()
    assert case.storage.close_count == 1 and all(param.numel() == 0 for param in case.model.parameters())
