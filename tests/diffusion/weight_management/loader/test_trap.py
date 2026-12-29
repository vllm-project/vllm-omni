# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint payload traps use real files and restore public reader bindings."""

import importlib
import importlib.abc
import importlib.machinery
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from functools import partial
from threading import Event, get_ident
from types import ModuleType

import pytest
import safetensors
import torch
from safetensors.torch import save_file

from vllm_omni.diffusion.weight_management.errors import ConstructionError, FinalizeError, WriteError
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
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


def test_payload_rejection_headers_and_trusted_reads(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.ones(2, 3)}, path)
    original = safetensors.safe_open
    with StructureContext() as context:
        with safetensors.safe_open(path, framework="pt") as handle:
            assert handle.keys() == ["weight"]
            assert handle.get_slice("weight").get_shape() == [2, 3]
            with pytest.raises(ConstructionError, match="get_tensor"):
                handle.get_tensor("weight")
            with context.trap.trusted():
                assert torch.equal(handle.get_tensor("weight"), torch.ones(2, 3))
        with pytest.raises(ConstructionError, match="get_tensor"):
            context.check_violations()
        context.seal()
        context.set_operation("write")
        with pytest.raises(WriteError):
            with safetensors.safe_open(path, framework="pt") as handle:
                handle.get_slice("weight")[:]
        context.set_operation("finalize")
        with pytest.raises(FinalizeError):
            context.check_violations()
    assert safetensors.safe_open is original
    with safetensors.safe_open(path, framework="pt") as handle:
        assert handle.get_tensor("weight").shape == (2, 3)


@pytest.mark.parametrize("sealed", [False, True])
def test_all_payload_readers_and_bulk_access_are_guarded(tmp_path, sealed):
    import safetensors.torch

    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.ones(1)}, path)
    encoded = safetensors.torch.save({"weight": torch.ones(1)})
    torch_path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones(1)}, torch_path)
    readers = (
        lambda: safetensors.torch.load_file(path),
        lambda: safetensors.torch.load(encoded),
        lambda: torch.load(torch_path),
        lambda: torch.serialization.load(torch_path),
    )
    with StructureContext() as context:
        if sealed:
            context.seal()
        for read in readers:
            with pytest.raises(ConstructionError):
                read()
            with context.trap.trusted():
                assert read()["weight"].shape == (1,)
        with safetensors.safe_open(path, framework="pt") as handle:
            assert handle.get_slice("weight").get_dtype() == "F32"
            assert handle.metadata() is None
            with pytest.raises(ConstructionError):
                handle.get_tensors()
        saved_load = torch.load
    assert saved_load(torch_path)["weight"].shape == (1,)


@pytest.mark.parametrize(
    "module_name",
    ["vllm_omni.diffusion.models.fake_reader", "vllm.fake_reader", "diffusers.fake_reader", "torchvision.fake_reader"],
)
@pytest.mark.parametrize("wrapped_load", [False, True])
def test_imported_aliases_new_imports_and_thread_local_trust(tmp_path, monkeypatch, module_name, wrapped_load):
    if wrapped_load:
        monkeypatch.setattr(torch, "load", partial(torch.load))
        assert torch.load is not torch.serialization.load
    path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones(1)}, path)
    module = ModuleType(module_name)
    setattr(module, "read", torch.load)
    original = module.read
    original_serialization_load = torch.serialization.load
    monkeypatch.setitem(sys.modules, module.__name__, module)
    (tmp_path / "late_reader.py").write_text("from torch.serialization import load as read\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with StructureContext() as context:
        late = importlib.import_module("late_reader")
        with pytest.raises(ConstructionError):
            module.read(path)
        with pytest.raises(ConstructionError):
            late.read(path)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with context.trap.trusted():
                with context.trap.trusted():
                    assert module.read(path)["weight"].shape == (1,)
                    with pytest.raises(ConstructionError):
                        pool.submit(module.read, path).result()

            def trusted_worker():
                with context.trap.trusted():
                    return module.read(path)["weight"].shape

            assert pool.submit(trusted_worker).result() == (1,)
    assert module.read is original
    assert late.read is original_serialization_load
    sys.modules.pop("late_reader")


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


def test_original_error_survives_recorded_violation_and_cleanup(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"weight": torch.ones(1)}, path)
    original = torch.load
    with pytest.raises(ValueError, match="constructor failed"):
        with StructureContext():
            with pytest.raises(ConstructionError):
                torch.load(path)
            raise ValueError("constructor failed")
    assert torch.load is original


def test_load_state_dict_real_values_are_only_allowed_after_seal():
    with StructureContext() as context:
        model = torch.nn.Linear(1, 1)
        with pytest.raises(ConstructionError, match="load_state_dict"):
            model.load_state_dict({"weight": torch.ones(1, 1), "bias": torch.ones(1)})
        model.load_state_dict(model.state_dict())
        context.seal()
        model.load_state_dict({"weight": torch.ones(1, 1), "bias": torch.ones(1)}, assign=True)
        assert not model.weight.is_meta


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


def test_optional_framework_imports_guard_and_restore_new_descriptors():
    factories = []
    with StructureContext():
        for module_name, class_name, method in (
            ("transformers.models.auto.modeling_auto", "AutoModel", "from_pretrained"),
            ("diffusers.loaders.single_file_model", "FromOriginalModelMixin", "from_single_file"),
        ):
            cls = getattr(importlib.import_module(module_name), class_name)
            descriptor = vars(cls)[method]
            factories.append((cls, method, descriptor.__func__.__wrapped__))
            with pytest.raises(ConstructionError, match=method):
                getattr(cls, method)("no-checkpoint")
    for cls, method, original_function in factories:
        assert vars(cls)[method].__func__ is original_function


def test_direct_hf_descriptors_and_bound_alias_restore():
    from transformers import BertModel
    from transformers.modeling_utils import PreTrainedModel

    descriptor = vars(PreTrainedModel)["from_pretrained"]
    module = ModuleType("diffusers_fake_reader")
    setattr(module, "read", BertModel.from_pretrained)
    original = module.read
    sys.modules[module.__name__] = module
    try:
        with StructureContext():
            with pytest.raises(ConstructionError, match="from_pretrained"):
                module.read("no-checkpoint")
            with pytest.raises(ConstructionError, match="from_pretrained"):
                BertModel.from_pretrained("no-checkpoint")
        assert vars(PreTrainedModel)["from_pretrained"] is descriptor
        assert module.read is original
    finally:
        sys.modules.pop(module.__name__)


@pytest.mark.parametrize("sealed", [False, True])
@pytest.mark.parametrize(
    ("module_name", "class_name", "method"),
    [
        ("transformers.modeling_utils", "PreTrainedModel", "from_pretrained"),
        ("transformers.models.auto.modeling_auto", "AutoModel", "from_pretrained"),
        ("diffusers.models.modeling_utils", "ModelMixin", "from_pretrained"),
        ("diffusers.pipelines.pipeline_utils", "DiffusionPipeline", "from_pretrained"),
        ("diffusers.loaders.single_file_model", "FromOriginalModelMixin", "from_single_file"),
    ],
)
def test_all_direct_framework_factories_are_guarded_and_restored(module_name, class_name, method, sealed, monkeypatch):
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    descriptor = vars(cls)[method]
    alias = ModuleType("model_factory_alias")
    setattr(alias, "reader", getattr(cls, method))
    original_alias = alias.reader
    monkeypatch.setitem(sys.modules, alias.__name__, alias)
    with StructureContext() as context:
        if sealed:
            context.seal()
            context.set_operation("finalize")
        factory = getattr(cls, method)
        assert factory.__self__ is cls
        assert factory.__name__ == original_alias.__name__
        for call in (factory, alias.reader):
            with pytest.raises(FinalizeError if sealed else ConstructionError, match=method):
                call("no-checkpoint", token="private-token")
        assert factory.__func__.__wrapped__ is descriptor.__func__
    assert vars(cls)[method] is descriptor
    assert alias.reader is original_alias


def test_inherited_factory_overrides_restore_absence_and_subclass_binding(monkeypatch):
    from diffusers.models import modeling_utils

    parent = modeling_utils.ModelMixin

    class Child(modeling_utils.ModelMixin):
        pass

    assert "from_pretrained" not in vars(Child)
    parent_descriptor = vars(parent)["from_pretrained"]
    monkeypatch.setattr(modeling_utils, "ModelMixin", Child)
    alias = ModuleType("inherited_factory_alias")
    setattr(alias, "reader", Child.from_pretrained)
    original_alias = alias.reader
    monkeypatch.setitem(sys.modules, alias.__name__, alias)
    with StructureContext():
        assert Child.from_pretrained.__self__ is Child
        with pytest.raises(ConstructionError):
            alias.reader("no-checkpoint")
    assert "from_pretrained" not in vars(Child)
    assert vars(parent)["from_pretrained"] is parent_descriptor
    assert alias.reader is original_alias


def test_late_bound_factory_aliases_restore_original_function(tmp_path, monkeypatch):
    from transformers import BertModel

    original = BertModel.from_pretrained
    (tmp_path / "late_factory.py").write_text(
        "from transformers import BertModel, PreTrainedModel\n"
        "reader = BertModel.from_pretrained\n"
        "class FactoryMeta(type): pass\n"
        "class LateModel(PreTrainedModel, metaclass=FactoryMeta):\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, *args, **kwargs):\n"
        "        return cls.__name__\n"
        "original = vars(LateModel)['from_pretrained']\n"
        "late_reader = LateModel.from_pretrained\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with StructureContext() as context:
            late = importlib.import_module("late_factory")
            assert late.reader.__self__ is BertModel
            with pytest.raises(ConstructionError):
                late.reader("no-checkpoint")
            with pytest.raises(ConstructionError):
                late.late_reader("no-checkpoint")
            with context.trap.trusted():
                assert late.LateModel.from_pretrained("no-checkpoint") == "LateModel"
        assert late.reader.__self__ is original.__self__
        assert late.reader.__func__ is original.__func__
        assert vars(late.LateModel)["from_pretrained"] is late.original
        assert late.late_reader("no-checkpoint") == "LateModel"
    finally:
        sys.modules.pop("late_factory", None)


def test_import_hooks_delegate_creation_resources_namespaces_and_recursive_finders(tmp_path, monkeypatch):
    original = torch.load
    (tmp_path / "trap_dependency.py").write_text("from torch import load as read\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    class Loader(importlib.abc.Loader):
        resource_marker = object()

        def create_module(self, spec):
            module = ModuleType(spec.name)
            setattr(module, "created", True)
            return module

        def exec_module(self, module):
            module.read = torch.load

    loader = Loader()

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            importlib.import_module("trap_dependency")
            if fullname == "trap_custom_reader":
                return importlib.machinery.ModuleSpec(fullname, loader)
            if fullname == "trap_namespace":
                return importlib.machinery.ModuleSpec(fullname, None, is_package=True)
            return None

    finder = Finder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    before = tuple(sys.meta_path)
    try:
        with StructureContext():
            module = importlib.import_module("trap_custom_reader")
            namespace = importlib.import_module("trap_namespace")
            dependency = sys.modules["trap_dependency"]
            assert module.created
            assert getattr(module.__loader__, "resource_marker") is loader.resource_marker
            assert namespace.__spec__ is not None
            assert namespace.__spec__.submodule_search_locations == []
            for read in (module.read, dependency.read):
                with pytest.raises(ConstructionError):
                    read("no-checkpoint")
        assert tuple(sys.meta_path) == before
        assert module.read is dependency.read is original
        assert module.__spec__ is not None
        assert module.__loader__ is module.__spec__.loader is loader
    finally:
        for name in ("trap_custom_reader", "trap_namespace", "trap_dependency"):
            sys.modules.pop(name, None)


def test_import_execution_error_preserves_original_exception(tmp_path, monkeypatch):
    (tmp_path / "trap_failed_import.py").write_text("raise ValueError('import failed')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    original = torch.load
    before = tuple(sys.meta_path)
    with pytest.raises(ValueError, match="import failed"):
        with StructureContext():
            importlib.import_module("trap_failed_import")
    assert torch.load is original
    assert tuple(sys.meta_path) == before
    assert "trap_failed_import" not in sys.modules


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
@pytest.mark.parametrize("rebound", [False, True])
def test_close_continues_after_restore_failure_and_allows_retry(monkeypatch, active_error, rebound):
    original = torch.load
    original_open = safetensors.safe_open
    expected = safetensors.torch.load_file if rebound else original

    class RejectRestore(ModuleType):
        fail = False

        def __setattr__(self, name, value):
            if self.fail and name == "read" and value is expected:
                raise ValueError("restore failed")
            super().__setattr__(name, value)

    module = RejectRestore("reject_reader_restore")
    module.read = original
    monkeypatch.setitem(sys.modules, module.__name__, module)
    reader_trap = ReadTrap(lambda: "construct", lambda: True)
    reader_trap.install()
    if rebound:
        module.read = safetensors.torch.load_file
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
        assert module.read is expected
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


def test_retained_readers_follow_the_live_trap_and_its_trust(tmp_path):
    path = tmp_path / "weights.safetensors"
    pt = tmp_path / "weights.pt"
    weight = torch.ones(1)
    save_file({"weight": weight}, path)
    torch.save(weight, pt)
    with StructureContext() as first:
        load = torch.load
        handle = safetensors.safe_open(path, framework="pt")
        with handle:
            part = handle.get_slice("weight")
            reads = (lambda: load(pt), lambda: handle.get_tensor("weight"), lambda: part[:])
            first.close()
            for read in reads:
                assert torch.equal(read(), weight)
            with StructureContext() as second:
                with first.trap.trusted():
                    for read in reads:
                        with pytest.raises(ConstructionError):
                            read()
                with second.trap.trusted():
                    for read in reads:
                        assert torch.equal(read(), weight)
                assert len(second.trap.violations) == len(reads)
                assert not first.trap.violations
                with pytest.raises(ConstructionError, match="violations"):
                    second.check_violations()


@pytest.mark.parametrize("final", ["reader", "original", "other", "deleted", "after_import"])
def test_import_preserves_final_binding(monkeypatch, final):
    name = "trap_rebound_import"
    original = safetensors.torch.load_file

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            module = ModuleType(spec.name)
            vars(module)["read"] = torch.load
            return module

        def exec_module(self, module):
            if final == "deleted":
                del module.read
            elif final == "other":
                module.read = len
            elif final != "after_import":
                module.read = original if final == "original" else safetensors.torch.load_file

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == name:
                return importlib.machinery.ModuleSpec(name, Loader())
            return None

    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    try:
        with StructureContext():
            module = importlib.import_module(name)
            if final == "after_import":
                vars(module)["read"] = safetensors.torch.load_file
            if final in ("reader", "original", "after_import"):
                with pytest.raises(ConstructionError):
                    module.read("no-checkpoint")
        if final == "deleted":
            assert "read" not in vars(module)
        else:
            assert module.read is (len if final == "other" else original)
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "pause",
    [
        "find",
        "find_restart",
        "create",
        "create_restart",
        "create_default_restart",
        "exec",
        "exec_restart",
        "exec_twice",
    ],
)
def test_close_during_background_import(monkeypatch, pause):
    started, resume = Event(), Event()
    captured, finish = Event(), Event()
    name = "trap_inflight_import"

    class Loader(importlib.abc.Loader):
        def create_module(self, spec):
            if pause.startswith("create"):
                module = ModuleType(spec.name)
                vars(module)["read"] = torch.load
                started.set()
                assert resume.wait(10)
                return None if pause == "create_default_restart" else module
            return None

        def exec_module(self, module):
            if pause not in ("create", "create_restart"):
                module.read = torch.load
            saved = module.read
            if pause.startswith("exec"):
                started.set()
                assert resume.wait(10)
            module.saved = saved
            module.current = torch.load
            if pause == "exec_twice":
                captured.set()
                assert finish.wait(10)

    loader = Loader()

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == name:
                if pause.startswith("find"):
                    started.set()
                    assert resume.wait(10)
                return importlib.machinery.ModuleSpec(name, loader)
            return None

    original = torch.load
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with StructureContext():
                future = pool.submit(importlib.import_module, name)
                assert started.wait(10)
            if pause == "exec_twice":
                with StructureContext():
                    resume.set()
                    assert captured.wait(10)
                finish.set()
                module = future.result(timeout=10)
            elif pause.endswith("_restart"):
                with StructureContext():
                    resume.set()
                    module = future.result(timeout=10)
                    assert module.read is module.saved is module.current is torch.load
                    with pytest.raises(ConstructionError):
                        module.read("no-checkpoint")
            else:
                resume.set()
                module = future.result(timeout=10)
        assert module.__spec__ is not None
        assert module.__loader__ is module.__spec__.loader is loader
        assert module.read is module.saved is module.current is original
    finally:
        resume.set()
        finish.set()
        sys.modules.pop(name, None)


def test_close_returns_bounded_blocked_reads():
    with StructureContext() as context:
        for _ in range(70):
            with pytest.raises(ConstructionError):
                torch.load("no-checkpoint")
        with pytest.raises(ConstructionError):
            safetensors.torch.load_file("no-checkpoint")
        records = context.close()
    assert len(records) == 64
    assert records[-1].call == "safetensors.torch.load_file"
    assert all(item.blocked and item.thread_id == get_ident() for item in records)
    assert records == context.close()
    with pytest.raises(ConstructionError, match="violations"):
        context.check_violations()
