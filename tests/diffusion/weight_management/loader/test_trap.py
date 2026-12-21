# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint payload traps use real files and restore public reader bindings."""

import importlib
import importlib.abc
import importlib.machinery
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from types import ModuleType

import pytest
import safetensors
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.weight_management.errors import ConstructionError, WriteError
from vllm_omni.diffusion.weight_management.loader.trap import ReadTrap

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def trap():
    reader_trap = ReadTrap(lambda: "construct", lambda: True)
    try:
        reader_trap.install()
        yield reader_trap
    finally:
        reader_trap.close()


@pytest.mark.parametrize("opener", ["safetensors", "safetensors.torch"])
@pytest.mark.parametrize("sealed", [False, True])
def test_trusted_handles_and_slices_cannot_leak_permission(tmp_path, opener, sealed):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.arange(6).reshape(2, 3)}, path, metadata={"format": "pt"})
    reader_trap = ReadTrap(lambda: "write" if sealed else "construct", lambda: not sealed)
    reader_trap.install()
    try:
        with reader_trap.trusted():
            handle = importlib.import_module(opener).safe_open(path, framework="pt")
            handle.__enter__()
            tensor_slice = handle.get_slice("weight")
        try:
            assert handle.keys() == handle.offset_keys() == ["weight"]
            assert handle.metadata() == {"format": "pt"}
            assert tensor_slice.get_shape() == [2, 3]
            assert tensor_slice.get_dtype() == "I64"
            error = WriteError if sealed else ConstructionError
            for read in (lambda: handle.get_tensor("weight"), handle.get_tensors, lambda: tensor_slice[:]):
                with pytest.raises(error):
                    read()
                with reader_trap.trusted():
                    assert read() is not None
            with pytest.raises(ValueError, match="reader failed"):
                with reader_trap.trusted():
                    with reader_trap.trusted():
                        raise ValueError("reader failed")
            with pytest.raises(error):
                handle.get_tensor("weight")
            reader_trap.close()
            assert torch.equal(handle.get_tensor("weight"), tensor_slice[:])
            assert handle.get_tensors()["weight"].shape == (2, 3)
        finally:
            handle.__exit__(None, None, None)
    finally:
        reader_trap.close()


def test_violations_are_frozen_located_and_survive_close(tmp_path, monkeypatch, trap):
    path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones(1)}, path)
    facade = ModuleType("vllm_omni.diffusion.model_loader.fake_facade")
    exec("import torch\ndef read(path):\n    return torch.load(path, token='do-not-report-this')\n", facade.__dict__)
    monkeypatch.setitem(sys.modules, facade.__name__, facade)
    for _ in range(2):
        with pytest.raises(ConstructionError) as caught:
            facade.read(path)
        assert "do-not-report-this" not in str(caught.value)
    assert len(trap.violations) == 2
    violation = trap.violations[0]
    assert violation.kind == "payload"
    assert violation.call == "torch.load"
    assert violation.where.endswith("/test_violations_are_frozen_located_and_survive_close")
    assert __file__ in violation.where
    with pytest.raises(FrozenInstanceError):
        setattr(violation, "call", "changed")
    trap.close()
    trap.close()
    with pytest.raises(ConstructionError) as caught:
        trap.check_violations()
    assert str(caught.value).count(violation.call) == 2


def test_bound_load_state_dict_alias_cannot_bypass_construction(monkeypatch):
    model = torch.nn.Linear(1, 1)
    state = {"weight": torch.ones(1, 1), "bias": torch.ones(1)}
    alias = ModuleType("bound_state_dict_reader")
    setattr(alias, "reader", model.load_state_dict)
    original = alias.reader
    monkeypatch.setitem(sys.modules, alias.__name__, alias)
    reader_trap = ReadTrap(lambda: "construct", lambda: True)
    try:
        reader_trap.install()
        with pytest.raises(ConstructionError, match="load_state_dict"):
            alias.reader(state)
        with reader_trap.trusted():
            alias.reader(state)
    finally:
        reader_trap.close()
    assert alias.reader is original


def test_install_failure_restores_every_owned_patch(monkeypatch):
    original = torch.load
    original_open = safetensors.safe_open
    original_state = torch.nn.Module.load_state_dict
    before = tuple(sys.meta_path)

    class RejectProxy(ModuleType):
        def __setattr__(self, name, value):
            if name == "read" and value is not original:
                raise ValueError("patch failed")
            super().__setattr__(name, value)

    module = RejectProxy("reject_reader_patch")
    module.read = original
    monkeypatch.setitem(sys.modules, module.__name__, module)
    reader_trap = ReadTrap(lambda: "construct", lambda: True)
    try:
        with pytest.raises(ValueError, match="patch failed"):
            reader_trap.install()
        assert torch.load is original
        assert safetensors.safe_open is original_open
        assert torch.nn.Module.load_state_dict is original_state
        assert tuple(sys.meta_path) == before
    finally:
        reader_trap.close()


@pytest.mark.parametrize("active_error", [False, True])
def test_close_continues_after_restore_failure_and_allows_retry(monkeypatch, active_error):
    original = torch.load
    original_open = safetensors.safe_open

    class RejectRestore(ModuleType):
        fail = False

        def __setattr__(self, name, value):
            if self.fail and name == "read" and value is original:
                raise ValueError("restore failed")
            super().__setattr__(name, value)

    module = RejectRestore("reject_reader_restore")
    module.read = original
    monkeypatch.setitem(sys.modules, module.__name__, module)
    reader_trap = ReadTrap(lambda: "construct", lambda: True)
    reader_trap.install()
    module.fail = True
    try:
        if active_error:
            with pytest.raises(RuntimeError, match="model failed"):
                try:
                    raise RuntimeError("model failed")
                finally:
                    reader_trap.close()
        else:
            with pytest.raises(ValueError, match="restore failed"):
                reader_trap.close()
        assert torch.load is original
        assert safetensors.safe_open is original_open
        module.fail = False
        reader_trap.close()
        assert module.read is original
    finally:
        module.fail = False
        reader_trap.close()


@pytest.mark.parametrize("scan", ["_scan_aliases", "_patch_classes"])
def test_passive_scans_do_not_resolve_opaque_globals(scan):
    from transformers import BertModel

    assert BertModel is not None
    resolved = []

    class Deferred:
        def __getattribute__(self, name):
            if name == "__class__":
                resolved.append(name)
                raise AssertionError("passive scan resolved an optional dependency")
            return super().__getattribute__(name)

        def __getattr__(self, name):
            resolved.append(name)
            raise AssertionError("passive scan inspected an opaque global")

    facade = ModuleType("opaque_optional_dependency")
    setattr(facade, "deferred", Deferred())
    reader_trap = ReadTrap(lambda: "construct", lambda: True)
    try:
        getattr(reader_trap, scan)(facade)
        assert resolved == []
    finally:
        reader_trap.close()


def test_trust_does_not_cross_threads(trap, tmp_path):
    path = tmp_path / "weights.pt"
    torch.save(torch.ones(2), path)
    with ThreadPoolExecutor(max_workers=1) as pool, trap.trusted():
        assert torch.equal(torch.load(path, weights_only=True), torch.ones(2))
        with pytest.raises(ConstructionError):
            pool.submit(torch.load, path, weights_only=True).result()
