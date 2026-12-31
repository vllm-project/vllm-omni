# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded native writes preserve shard bytes while reclaiming completed pages."""

import ctypes
import mmap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.host.test_layout import ShardComponentRequest, ShardRequest, ShardUnitRequest
from tests.diffusion.weight_management.host.test_shard_storage import PAGE, private_bytes, resident_pages
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import WriteError
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.plan import Transport

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class Plan:
    """Publish Unit roots and actual private-shard requests before planner activation."""

    def __init__(self, groups, *, count=3, rank=1):
        self.units = {root: SimpleNamespace(roots=(root,), transport=Transport.ALLGATHER) for root, _, _ in groups}
        self.request = ShardRequest(
            tuple(ShardUnitRequest(root, component, "sharded", names) for root, component, names in groups),
            {component: ShardComponentRequest(component, count, rank, "thin") for _, component, _ in groups},
            staging_bytes=0,
        )

    def host_request(self):
        return self.request


class Transaction:
    def __init__(self, storage):
        self.storage = storage

    def target(self, name):
        return self.storage.view(name)


class IsolatedSysApi(SysApi):
    """Use distinct edge advice to keep smaps VMAs inside their own reservations."""

    def reserve(self, size):
        assert size < int(Path("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").read_text())
        mapping = super().reserve(size)
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping.buffer))
        api = ctypes.CDLL(None, use_errno=True)
        api.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        assert api.madvise(address, PAGE, mmap.MADV_DONTDUMP) == 0
        assert api.madvise(address + size - PAGE, PAGE, mmap.MADV_NOHUGEPAGE) == 0
        return mapping


def loader_for(root, monkeypatch, construct):
    config = OmniDiffusionConfig(model=str(root), dtype=torch.float32, enforce_eager=True)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config))
    monkeypatch.setattr(loader, "_construct", construct)
    return loader


def allocate(preflight, plan, sysapi=None):
    layout = build_layout(plan.host_request(), preflight.expected_manifest)
    object.__setattr__(layout, "_bound", True)
    storage = ShardHostStorage(layout, sysapi or IsolatedSysApi())
    storage.connect_writer()
    return layout, storage


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("handling", ["raise", "swallow", "cause", "context", "unrelated", "cycle"])
def test_third_inflight_shard_write_fails_before_touch_or_source_read(tmp_path, monkeypatch, unified, whole, handling):
    """Two unfinished destinations also exclude a third complete write in flight."""
    shape = (4 * PAGE // 4,)
    counts = []
    save_file({name: torch.ones(shape) for name in ("a", "b", "c")}, tmp_path / "model.safetensors")

    def construct():
        model = nn.Module()
        model.part = nn.Module()
        for name in ("a", "b", "c"):
            model.part.register_parameter(name, nn.Parameter(torch.empty(shape), requires_grad=False))
        model.part.alias = model.part.a
        declare_components(model, (ComponentDecl("dit", "dit", "part"),))

        def write(module, weights):
            for name, value in weights:
                target = getattr(module, name)
                count = target.numel() if name == "c" and whole else target.numel() // 2
                try:
                    target[:count].copy_(value[:count])
                except WriteError as error:
                    counts.append({name: binding.written for name, binding in loader._writer.bindings.items()})
                    if handling in ("cause", "cycle"):
                        wrapper = RuntimeError("native loader wrapper")
                        if handling == "cycle":
                            error.__cause__ = wrapper
                        raise wrapper from error
                    if handling == "context":
                        raise RuntimeError("native loader wrapper")
                    if handling == "raise":
                        raise
            if handling == "unrelated":
                raise RuntimeError("independent native failure")

        declare_weights(model.part, sources=WeightSource(str(tmp_path)), writer=write)
        return model

    loader = loader_for(tmp_path, monkeypatch, construct)
    storage = None
    try:
        model, catalog = loader.build_structure()
        originals = tuple(getattr(model.part, name) for name in ("a", "b", "c"))
        names = tuple(t.name for t in catalog.entries["dit"].tensors)
        plan = Plan((("part", "dit", names),), count=1, rank=0)
        preflight = loader.preflight(catalog, plan)
        _, storage = allocate(preflight, plan)
        reads = []
        read = preflight.reader_state._read

        def record(file, header, selection):
            reads.append(header.name)
            return read(file, header, selection)

        monkeypatch.setattr(preflight.reader_state, "_read", record)
        if handling == "unrelated":
            message = "independent native failure"
        elif handling in ("cause", "context", "cycle"):
            message = "native loader wrapper"
        else:
            message = "at most 2 in-flight sharded tensors"
        with pytest.raises(WriteError, match=message) as error:
            loader.write(model, storage, Transaction(storage))
        if handling in ("cause", "context", "cycle"):
            wrapper = error.value.__cause__
            assert isinstance(wrapper, RuntimeError) and str(wrapper) == "native loader wrapper"
            budget = wrapper.__context__ if handling == "context" else wrapper.__cause__
            assert isinstance(budget, WriteError) and "part.c" in str(budget)
            if handling == "cycle":
                assert budget.__cause__ is wrapper
        elif handling == "unrelated":
            assert isinstance(error.value.__cause__, RuntimeError)
            assert error.value.__cause__.__context__ is None
        else:
            assert "part.c" in str(error.value)
        assert reads == ["a", "b"]
        assert counts == [{"part.a": shape[0] // 2, "part.b": shape[0] // 2, "part.c": 0}]
        assert all(
            getattr(model.part, name) is original and original.is_meta
            for name, original in zip(("a", "b", "c"), originals)
        )
        assert model.part.alias is originals[0]
        assert resident_pages(storage) == 4
        assert private_bytes(storage) == 4 * PAGE
        assert not storage._notified
        assert torch.count_nonzero(storage.view("part.c")) == 0
    finally:
        loader.close()
        assert loader._writer is None and preflight.reader_state._closed and not preflight.reader_state.streams
        if storage is not None:
            storage.close()
            assert storage._phase == "closed" and not storage._maps and not storage._views
