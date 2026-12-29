# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real anonymous host mappings enforce writes, sealing and local cleanup."""

import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.weight_management.host.test_layout import PAGE, Entry, layout
from vllm_omni.diffusion.weight_management.errors import AllocationError, FinalizeError, LifecycleError, WriteError
from vllm_omni.diffusion.weight_management.host.local_storage import PrivateHostStorage, rebind_to_view

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class InferenceParameter(torch.nn.Parameter):
    """A standard subclass whose inference flag must reach its constructor."""

    __slots__ = ("weight_loader", "unset")


@pytest.mark.parametrize("dtype", [torch.float32, torch.int8])
def test_rebind_inference_subclass_preserves_flags_identity_and_metadata(dtype):
    """Sealed host rebinding can replace integer storage without enabling gradients."""
    parameter = InferenceParameter(torch.zeros(2, dtype=dtype), requires_grad=False)
    parameter.marker = "preserved"
    alias = parameter
    target = torch.ones(2, dtype=dtype)
    rebind_to_view(parameter, target, "encoder.weight")
    assert parameter is alias and type(parameter) is InferenceParameter
    assert not parameter.requires_grad and parameter.marker == "preserved"
    assert parameter.data_ptr() == target.data_ptr() and torch.equal(parameter, target)


def allocate(*entries):
    plan = layout(entries)
    plan.bind_groups({})
    storage = PrivateHostStorage(plan)
    storage.connect_writer()
    return storage


def final_manifest(entries, tensors):
    return SimpleNamespace(
        entries=tuple(
            SimpleNamespace(
                name=e.name,
                component=e.component,
                shape=e.shape,
                dtype=e.dtype,
                stride=e.stride,
                aliases=e.aliases,
                residency="host",
                storage_key=e.name,
                written="self",
            )
            for e in entries
        ),
        live=lambda name: (tensors[name],),
    )


def test_real_mapping_preserves_strides_aliases_and_survives_until_last_tensor():
    entry = Entry("encoder.a", aliases=("encoder.tied",))
    storage = allocate(entry)
    tensor = storage.view(entry.name)
    tensor.copy_(torch.arange(6).reshape(2, 3))
    assert tensor.stride() == (1, 2)
    storage.note_written(entry.name)
    tensors = {entry.name: tensor, entry.aliases[0]: torch.nn.Parameter(tensor)}
    storage.seal(final_manifest((entry,), tensors))
    ranges = storage.ranges(SimpleNamespace(tensors=(entry.name,)))
    assert len(ranges) == 1
    assert ranges[0].address == tensor.data_ptr()
    assert ranges[0].length == entry.nbytes and not ranges[0].read_only
    assert ranges[0].mapping.address % 4096 == 0
    assert ranges[0].address + ranges[0].length <= ranges[0].mapping.address + ranges[0].mapping.length
    with pytest.raises(LifecycleError):
        storage.view(entry.name)
    storage.close()
    storage.close()
    assert torch.equal(tensor, torch.arange(6).reshape(2, 3))
    with pytest.raises(LifecycleError):
        storage.ranges(SimpleNamespace(tensors=(entry.name,)))


@pytest.mark.parametrize("failure", ["unwritten", "missing", "dtype", "binding", "alias"])
def test_seal_rejects_partial_or_wrong_live_bindings(failure):
    entry = Entry("encoder.a", aliases=("encoder.tied",))
    storage = allocate(entry)
    tensor = storage.view(entry.name)
    tensors = {entry.name: tensor, entry.aliases[0]: tensor}
    final = final_manifest((entry,), tensors)
    if failure != "unwritten":
        storage.note_written(entry.name)
    if failure == "missing":
        final.entries = ()
    elif failure == "dtype":
        final.entries[0].dtype = torch.bfloat16
    elif failure == "binding":
        tensors[entry.name] = tensor.clone()
    elif failure == "alias":
        tensors[entry.aliases[0]] = tensor.clone()
    with pytest.raises(FinalizeError):
        storage.seal(final)
    storage.close()


def test_write_boundary_and_ranges_require_correct_phase():
    entry = Entry("encoder.a")
    storage = allocate(entry)
    with pytest.raises(WriteError):
        storage.view("missing")
    with pytest.raises(WriteError):
        storage.note_written("missing")
    with pytest.raises(LifecycleError):
        storage.ranges(SimpleNamespace(tensors=(entry.name,)))
    storage.close()
    with pytest.raises(LifecycleError):
        storage.note_written(entry.name)


def test_adjacent_extents_merge_without_crossing_mapping():
    entries = (Entry("encoder.a"), Entry("encoder.b"), replace(Entry("encoder.c"), dtype=torch.float16, nbytes=12))
    storage = allocate(*entries)
    tensors = {e.name: storage.view(e.name) for e in entries}
    for e in entries:
        storage.note_written(e.name)
    storage.seal(final_manifest(entries, tensors))
    ranges = storage.ranges(SimpleNamespace(tensors=tuple(e.name for e in reversed(entries))))
    assert sorted(r.length for r in ranges) == [12, 48]
    storage.close()


def test_partial_allocation_releases_mappings_with_exception_traceback_retained(monkeypatch):
    from vllm_omni.diffusion.weight_management.observability import memory_report

    before = memory_report().host_bytes["private"]
    import vllm_omni.diffusion.weight_management.host.local_storage as module

    original = module.HostMapping
    created: list[weakref.ReferenceType[object]] = []

    def fail_second(*args, **kwargs):
        if created:
            raise OSError("injected allocation failure")
        base = original(*args, **kwargs)
        created.append(weakref.ref(base))
        return base

    monkeypatch.setattr(module, "HostMapping", fail_second)
    plan = layout((Entry("encoder.a"), replace(Entry("encoder.b"), dtype=torch.float16, nbytes=12)))
    plan.bind_groups({})
    with pytest.raises(AllocationError) as captured:
        PrivateHostStorage(plan)
    assert captured.value.__cause__.args == ("injected allocation failure",)
    assert created and created[0]() is None
    assert memory_report().host_bytes["private"] == before


@pytest.mark.parametrize(
    ("case", "count", "error"),
    [
        ("same_size", 6, None),
        ("tied", 6, None),
        ("growth", 7, None),
        ("missing_alias", 6, "aliases"),
        ("oversized", PAGE, "mappings exceed admitted"),
        ("transient", PAGE // 4 + 1, "admitted transient"),
        ("wrong_live", 6, "binding"),
    ],
)
def test_private_relayout_preserves_aliases_and_checks_budget_before_mapping(case, count, error, monkeypatch):
    from vllm_omni.diffusion.weight_management.host import local_storage
    from vllm_omni.diffusion.weight_management.loader import FinalEntry, FinalManifest

    original = Entry("encoder.a", aliases=("encoder.tied",), replaced_at_finalize=True)
    fixed = Entry("encoder.b")
    storage = allocate(original, fixed)
    try:
        for entry in (original, fixed):
            storage.view(entry.name).fill_(2)
            storage.note_written(entry.name)
        changed = torch.arange(count, dtype=torch.float32)
        unchanged = storage.view(fixed.name).detach()
        alias = changed.detach() if case != "wrong_live" else changed.clone()
        if case == "tied":
            changed = alias = InferenceParameter(changed, requires_grad=False)
            loader = object()
            changed.weight_loader = loader
        live = {original.name: (changed,), original.aliases[0]: (alias,), fixed.name: (unchanged,)}
        final = FinalManifest(
            1,
            "fixture",
            (
                FinalEntry(
                    original.name,
                    "encoder",
                    (count,),
                    changed.dtype,
                    (1,),
                    "host",
                    original.name,
                    () if case == "missing_alias" else original.aliases,
                    "self",
                ),
                FinalEntry(
                    fixed.name, "encoder", fixed.shape, fixed.dtype, fixed.stride, "host", fixed.name, (), "self"
                ),
            ),
            _live=live,
        )
        before = changed.data_ptr()
        if error:

            def unexpected_mapping(*args):
                pytest.fail("invalid layout allocated a replacement mapping")

            monkeypatch.setattr(local_storage, "HostMapping", unexpected_mapping)
            with pytest.raises(FinalizeError, match=error):
                storage.seal(final)
            assert changed.data_ptr() == before
            return
        storage.seal(final)
        assert alias.data_ptr() == changed.data_ptr() != before
        if case == "tied":
            assert final.live(original.name)[0] is final.live(original.aliases[0])[0] is changed
            assert changed.weight_loader is loader and not hasattr(changed, "unset")
        assert torch.equal(changed, torch.arange(count, dtype=torch.float32))
        assert torch.all(unchanged == 2)
    finally:
        storage.close()
