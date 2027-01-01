# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Postcommit guards preserve storage and exact instance dispatch."""

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload.conftest import commit, registered_catalog
from vllm_omni.diffusion.weight_management.errors import RuntimeFault

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "method",
    [
        lambda m: m.to("meta"),
        lambda m: m.half(),
        lambda m: m.double(),
        lambda m: m.bfloat16(),
        lambda m: m.type(torch.float64),
        lambda m: m.to_empty(device="meta"),
        lambda m: m.cuda(),
        lambda m: m.xpu(),
    ],
)
def test_root_and_descendant_moves_rejected(resident, method):
    r = resident
    runtime = commit(r)
    before = [(tensor.data_ptr(), tensor.clone()) for tensor in r.model.body.parameters()]
    for module in (r.model.body, r.model.body[0]):
        with pytest.raises(RuntimeFault):
            method(module)
    for tensor, (pointer, content) in zip(r.model.body.parameters(), before):
        assert tensor.data_ptr() == pointer and torch.equal(tensor, content)
    runtime.close()


def test_same_device_empty_and_dtype_noop_preserve_bytes(resident):
    r = resident
    runtime = commit(r)
    tensors = tuple(r.model.body.parameters()) + tuple(r.model.body.buffers())
    before = [(tensor.data_ptr(), tensor.clone()) for tensor in tensors]
    assert r.model.body.to("cpu") is r.model.body
    assert r.model.body.float() is r.model.body
    assert r.model.body.cpu() is r.model.body
    assert r.model.body.to_empty(device="cpu") is r.model.body
    for tensor, (pointer, content) in zip(tensors, before):
        assert tensor.data_ptr() == pointer and torch.equal(tensor, content)
    assert r.model.body.to_empty(device="meta", recurse=False) is r.model.body
    runtime.close()
    assert all("_apply" not in module.__dict__ for module in r.model.body.modules())


@pytest.mark.parametrize("channels_last", [False, True])
def test_memory_format_changes_reject_and_noops_preserve(resident, channels_last):
    r = resident
    weight = torch.randn(2, 3, 4, 5)
    if channels_last:
        weight = weight.to(memory_format=torch.channels_last)
    r.model.body[0].weight = nn.Parameter(weight)
    from tests.diffusion.weight_management.offload.conftest import topology
    from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog

    r.catalog = build_catalog(r.model)
    r.plan = r.offloader.plan(r.catalog, topology(), None)
    runtime = commit(r)
    same = torch.channels_last if channels_last else torch.contiguous_format
    other = torch.contiguous_format if channels_last else torch.channels_last
    assert r.model.body.to(memory_format=same) is r.model.body
    with pytest.raises(RuntimeFault):
        r.model.body.to(memory_format=other)
    runtime.close()


def test_guard_never_calls_function_on_managed_tensor_and_restores_override(resident):
    r = resident

    def old(fn, recurse=True):
        return "original"

    r.model.body[0]._apply = old
    runtime = commit(r)
    managed = {id(tensor) for tensor in r.model.body.parameters()}
    probes = []

    def fn(tensor):
        assert id(tensor) not in managed and tensor.numel() <= 4
        probes.append(tensor)
        return tensor

    r.model.body._apply(fn)
    assert probes
    runtime.close()
    assert r.model.body[0].__dict__["_apply"] is old
    assert "_apply" not in r.model.body.__dict__


def test_owned_object_roots_carving_hsdp_aliases_and_buffer_only_leaves(resident):
    from dataclasses import replace
    from types import SimpleNamespace

    from tests.diffusion.weight_management.offload.conftest import Storage, topology
    from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
    from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog

    r = resident
    model = nn.Module()
    root = nn.Module()
    root.owned = nn.Linear(2, 2)
    root.buffers_only = nn.Module()
    root.buffers_only.register_buffer("scratch", torch.ones(3), persistent=False)
    root.carved = nn.Linear(2, 2, dtype=torch.float64)
    root.shard = nn.Linear(2, 2, device="meta", dtype=torch.bfloat16)
    model.container = SimpleNamespace(root=root, alias=root)
    declare_components(
        model,
        (
            ComponentDecl("outer", "dit", ("container.root", "container.alias")),
            ComponentDecl("inner", "vae", "container.root.carved"),
            ComponentDecl("shard", "other", "container.root.shard"),
        ),
    )
    catalog = build_catalog(model)
    entries = dict(catalog.entries)
    entries["shard"] = replace(entries["shard"], hsdp_managed=True)
    r.catalog = registered_catalog(model, entries, catalog.declaration_order)
    r.model, r.storage = model, Storage()
    r.plan = r.offloader.plan(r.catalog, topology(fs=2), None)
    runtime = commit(r)
    assert r.catalog.entries["shard"].fully_resident is False
    assert "_apply" not in root.shard.__dict__
    assert root.float() is root and root.carved.weight.dtype == torch.float64
    with pytest.raises(RuntimeFault):
        root.carved.half()
    with pytest.raises(RuntimeFault):
        root.buffers_only.to("meta")
    assert root.to_empty(device="meta", recurse=False) is root
    runtime.close()
    assert all("_apply" not in module.__dict__ for module in root.modules())


def test_guard_checks_original_probe_layout_for_inplace_function(resident):
    runtime = commit(resident)

    def mutate(tensor):
        tensor.data = tensor.data.to(torch.float64)
        return tensor

    with pytest.raises(RuntimeFault, match="dtype"):
        resident.model.body._apply(mutate)
    runtime.close()
