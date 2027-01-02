# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real native streams bind final storage and prove complete destination writes."""

import fcntl
import gc
import mmap
import os
import warnings

import pytest
import safetensors.torch
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.diffusion.weight_management.loader.test_reader import context_for, record_reads
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import FinalizeError, LifecycleError, WriteError
from vllm_omni.diffusion.weight_management.interfaces import HostRequest, HostUnitRequest, ShardedComponentRequest
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class ShardedPlan:
    units: dict[str, None] = {}

    def __init__(self, names=("part.weight", "part.qkv")):
        self.names = tuple(names)

    def host_request(self) -> HostRequest:
        return HostRequest(
            units=(HostUnitRequest("dit", "dit", "sharded", self.names),),
            sharded={"dit": ShardedComponentRequest("dit", 1, 0, "thin")},
            staging_bytes=512 * 1024**2,
            transient_bytes=0,
            shapes_final=True,
        )


class SpecialParameter(nn.Parameter):
    __slots__ = ("weight_loader",)


def packed_loader(parameter, tensor, shard):
    parameter.data.narrow(0, shard * 2, 2).copy_(tensor)


class NativePart(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weight = SpecialParameter(torch.empty(2, 2), requires_grad=False)
        self.weight.weight_loader = default_weight_loader
        self.weight.marker = object()
        self.alias = self.weight
        self.qkv = nn.Parameter(torch.empty(6, 2))
        self.qkv.weight_loader = packed_loader
        self.register_buffer("scale", torch.zeros(2))
        self.register_buffer("cache", torch.empty(2, device="meta"), persistent=False)

    def load_weights(self, weights):
        if self.mode == "reported_only":
            return set(dict(self.named_parameters())) | {"scale", "cache"}
        for name, tensor in weights:
            if name == "ignored_head":
                continue
            if name in ("q", "k", "v"):
                self.qkv.weight_loader(self.qkv, tensor, ("q", "k", "v").index(name))
                continue
            target = getattr(self, name)
            if self.mode == "state_dict" and name != "cache":
                self.load_state_dict({name: tensor}, strict=False)
                continue
            if name == "weight" and self.mode.startswith("op:"):
                operation = self.mode.removeprefix("op:")
                with torch.no_grad():
                    if operation == "index_copy":
                        target.index_copy_(0, torch.tensor([0]), tensor[:1])
                        target.index_copy_(0, torch.tensor([1]), tensor[1:])
                    elif operation == "index_put":
                        target.index_put_((torch.tensor([0]),), tensor[:1])
                        target.index_put_((torch.tensor([1]),), tensor[1:])
                    elif operation == "scatter":
                        target.scatter_(0, torch.tensor([[0, 0], [1, 1]]), tensor)
                    elif operation == "masked_fill":
                        target.masked_fill_(torch.tensor([[True, False], [False, True]]), 7)
                        target.masked_fill_(torch.tensor([[False, True], [True, False]]), 7)
                    elif operation == "fill":
                        target.fill_(7)
                    elif operation == "zero":
                        target.zero_()
                    elif operation == "duplicate_index":
                        target.index_copy_(0, torch.tensor([0, 0]), tensor)
                    elif operation == "overlap":
                        target.index_copy_(0, torch.tensor([0]), tensor[:1])
                        target[0].fill_(7)
                continue
            if self.mode == "caught_shape" and name == "weight":
                try:
                    target.data.copy_(tensor.reshape(-1))
                except RuntimeError:
                    pass
            if self.mode == "round" and name == "weight":
                tensor = tensor.to(dtype=torch.bfloat16)
            default_weight_loader(target, tensor)
            if name == "weight" and self.mode in ("duplicate", "caught_duplicate"):
                if self.mode == "caught_duplicate":
                    try:
                        default_weight_loader(target, tensor)
                    except WriteError:
                        pass
                else:
                    default_weight_loader(target, tensor)
            if name == "weight" and self.mode == "caught_read":
                try:
                    safetensors.torch.load_file("forbidden-native-read.safetensors")
                except WriteError:
                    pass
        if self.mode == "replace":
            self.weight.data = self.weight.data.clone()
        if self.mode == "replace_object":
            self.weight = nn.Parameter(self.weight.detach().clone())
        return {"weight", "qkv", "scale", "cache"}

    def train(self, mode=True):
        super().train(mode)
        if not mode and self.mode == "eval_write":
            self.weight.data.zero_()
        return self

    def post_load_weights(self):
        raise AssertionError("generic Loader must not call model post-load hooks")


class NativePipeline(nn.Module):
    def __init__(self, root, mode, pipeline):
        super().__init__()
        self.part = NativePart(mode)
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        buffer = BufferSource("cache", str(root), "cache.safetensors", "cached")
        if pipeline:
            from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

            declare_weights(self.part, sources=buffer)
            self.weights_sources = [
                DiffusersPipelineLoader.ComponentSource(
                    str(root),
                    None,
                    None,
                    prefix="part.",
                    allow_patterns_overrides=["model.safetensors"],
                )
            ]
        else:
            declare_weights(
                self.part,
                sources=(WeightSource(str(root), files=("model.safetensors",)), buffer),
                writer=NativePart.load_weights if mode == "custom" else None,
            )

    def load_weights(self, weights):
        self.part.load_weights((name.removeprefix("part."), tensor) for name, tensor in weights)
        return {"part.weight", "part.qkv", "part.scale", "part.cache"}


class PlainPipeline(nn.Module):
    def __init__(self, root):
        super().__init__()
        self.part = nn.Module()
        weight = SpecialParameter(torch.empty_strided((2, 3), (5, 1), device="meta"))
        weight.weight_loader = lambda target, value: default_weight_loader(target, value + 1)
        self.part.weight = weight
        self.part.alias = self.part.weight
        self.part.scalar = nn.Parameter(torch.empty((), device="meta"))
        self.part.empty = nn.Parameter(torch.empty((0, 3), device="meta"))
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


class Storage:
    def __init__(self, manifest, host_names=None):
        self.views = {}
        self.notes = []
        self.sealed = False
        self.on_seal = None
        entries = [entry for entry in manifest.entries if host_names is None or entry.name in host_names]
        self.arena = torch.empty(sum(entry.nbytes + 64 for entry in entries), dtype=torch.uint8)
        offset = 0
        for entry in entries:
            offset = (offset + 63) // 64 * 64
            view = self.arena.narrow(0, offset, entry.nbytes).view(entry.dtype)
            self.views[entry.name] = view.as_strided(entry.shape, entry.stride)
            offset += entry.nbytes

    def owned_interval(self, name):
        """Ordinary storage owns complete outputs."""
        return None

    def note_written(self, name):
        assert name not in self.notes
        self.notes.append(name)

    def seal(self, manifest):
        assert set(self.notes) == self.views.keys()
        for entry in manifest.entries:
            if entry.residency == "host":
                tensor = manifest.live(entry.name)[0]
                assert tensor.data_ptr() == self.views[entry.name].data_ptr()
        if self.on_seal is not None:
            self.on_seal(manifest)
        self.sealed = True


class Transaction:
    def __init__(self, storage):
        self.storage = storage

    def target(self, name):
        return self.storage.views.get(name)

    def write_partition(self, name):
        """Use complete outputs in the existing storage double."""
        return None


@pytest.fixture
def native(tmp_path, monkeypatch, unified):
    loaders = []

    def make(
        *, mode="normal", pipeline=False, missing=None, host=True, plain=False, buffer_dtype=torch.float32, plan=None
    ):
        weights = {
            "weight": torch.tensor([[1.001, 2.002], [3.003, 4.004]]),
            "q": torch.full((2, 2), 10.0),
            "k": torch.full((2, 2), 20.0),
            "v": torch.full((2, 2), 30.0),
            "scale": torch.tensor([5.0, 6.0]),
            "ignored_head": torch.full((100,), -1.0),
        }
        if missing:
            weights.pop(missing)
        if plain:
            weights = {
                "alias": torch.arange(6.0).reshape(2, 3),
                "scalar": torch.tensor(9.0),
                "empty": torch.empty(0, 3),
            }
        save_file(weights, tmp_path / "model.safetensors")
        save_file({"cached": torch.tensor([7.0, 8.0], dtype=buffer_dtype)}, tmp_path / "cache.safetensors")
        loader = UnifiedLoader(context_for(tmp_path))
        loaders.append(loader)
        monkeypatch.setattr(
            loader, "_construct", lambda: PlainPipeline(tmp_path) if plain else NativePipeline(tmp_path, mode, pipeline)
        )
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, plan)
        storage = Storage(preflight.expected_manifest, None if host else {"part.weight"})
        return loader, model, preflight, storage, Transaction(storage), weights

    try:
        yield make
    finally:
        for loader in loaders:
            loader.close()


@pytest.mark.parametrize(
    "mode,pipeline,host",
    [("normal", False, False), ("normal", True, True), ("state_dict", False, True), ("custom", False, True)],
)
def test_real_native_values_identity_aliases_buffers_and_live_manifest(native, pipeline, host, monkeypatch, mode):
    loader, model, preflight, storage, transaction, weights = native(mode=mode, pipeline=pipeline, host=host)
    parameter = model.part.weight
    marker = parameter.marker
    weight_loader = parameter.weight_loader
    read_keys = record_reads(monkeypatch, preflight.reader_state, lambda file, header, plan: header.key)
    loader.write(model, storage, transaction)
    assert model.part.weight is parameter is model.part.alias
    assert type(parameter) is SpecialParameter and not parameter.requires_grad
    assert parameter.marker is marker and parameter.weight_loader is weight_loader
    assert torch.equal(parameter, weights["weight"])
    assert torch.equal(model.part.qkv, torch.cat([weights["q"], weights["k"], weights["v"]]))
    assert torch.equal(model.part.scale, weights["scale"])
    assert torch.equal(model.part.cache, torch.tensor([7.0, 8.0]))
    assert "ignored_head" not in read_keys
    assert sorted(storage.notes) == sorted(storage.views)
    final = loader.finalize(model, storage)
    assert storage.sealed and not model.training and not model.part.training
    assert final.expected_digest == preflight.expected_manifest.digest()
    assert final.live("part.weight") == (parameter,)
    assert final.live("part.alias") == (parameter,)
    assert [entry.name for entry in final.entries] == [entry.name for entry in preflight.expected_manifest.entries]
    assert {entry.storage_key for entry in final.entries if entry.residency == "host"} == storage.views.keys()
    loader.close()
    loader.close()
    assert torch.equal(model.part.weight, weights["weight"])
    assert final.live("part.weight")[0] is parameter


def test_intermediate_native_dtype_rounding_is_preserved(native):
    loader, model, preflight, storage, transaction, weights = native(mode="round")
    loader.write(model, storage, transaction)
    assert model.part.weight.dtype == torch.float32
    assert torch.equal(model.part.weight, weights["weight"].to(torch.bfloat16).to(torch.float32))
    assert not torch.equal(model.part.weight, weights["weight"])
    loader.finalize(model, storage)


@pytest.mark.parametrize("operation", ["index_copy", "index_put", "scatter", "masked_fill", "fill", "zero"])
def test_native_indexed_and_constant_writes_have_exact_coverage(native, operation):
    """Disjoint semantic writes complete each canonical host tensor once."""
    loader, model, _, storage, transaction, weights = native(mode=f"op:{operation}")
    loader.write(model, storage, transaction)
    expected = (
        torch.zeros_like(weights["weight"])
        if operation == "zero"
        else torch.full_like(weights["weight"], 7)
        if operation in ("masked_fill", "fill")
        else weights["weight"]
    )
    assert torch.equal(model.part.weight, expected)
    assert storage.notes.count("part.weight") == 1
    loader.finalize(model, storage)


@pytest.mark.parametrize("operation", ["duplicate_index", "overlap"])
def test_indexed_overlap_fails_before_mutation(native, operation):
    """Repeated indexed elements cannot silently count as complete writes."""
    loader, model, _, storage, transaction, _ = native(mode=f"op:{operation}")
    with pytest.raises(WriteError, match="overlapping"):
        loader.write(model, storage, transaction)
    assert model.part.weight.is_meta


def test_calibration_runs_under_readonly_guard_before_eval(native, monkeypatch):
    """Calibration reaches the common guarded writer/waiter evaluation path."""
    import vllm_omni.diffusion.attention.backends.trtllm_calibration as calibration

    loader, model, _, storage, transaction, _ = native()
    seen = []

    def calibrate(config, pipeline, schedule=None):
        """Record ordering through the model's observable evaluation state."""
        assert pipeline.training
        pipeline.calibrated = True
        seen.append(schedule)

    monkeypatch.setattr(calibration, "apply_skip_softmax_calibration", calibrate)
    loader.write(model, storage, transaction)
    loader.finalize(model, storage)
    assert model.calibrated and not model.training and seen == [None]


def test_plain_writer_alias_source_scalar_empty_and_full_strided_target(native):
    loader, model, preflight, storage, transaction, weights = native(plain=True)
    parameter = model.part.weight
    custom_loader = parameter.weight_loader
    loader.write(model, storage, transaction)
    assert model.part.weight is model.part.alias is parameter
    assert model.part.weight.stride() == (5, 1)
    assert torch.equal(model.part.weight, weights["alias"] + 1)
    assert model.part.scalar.item() == 9
    assert model.part.empty.shape == (0, 3)
    assert len(storage.notes) == 3
    final = loader.finalize(model, storage)
    assert final.live("part.weight")[0] is final.live("part.alias")[0] is parameter
    assert parameter.weight_loader is custom_loader


def test_overlapping_transaction_targets_fail_before_writes(native):
    loader, model, preflight, storage, transaction, weights = native()
    storage.views["part.scale"] = storage.views["part.weight"].view(-1)[:2]
    with pytest.raises(WriteError, match="targets overlap"):
        loader.write(model, storage, transaction)
    assert model.part.weight.is_meta and model.part.scale.device.type == "cpu"
    assert storage.notes == []


def test_close_after_write_restores_unfinalized_bindings(native):
    loader, model, preflight, storage, transaction, weights = native()
    parameter, buffer = model.part.weight, model.part.scale
    loader.write(model, storage, transaction)
    assert not parameter.is_meta
    loader.close()
    assert parameter.is_meta and model.part.weight is model.part.alias is parameter
    assert model.part.scale is buffer and model.part.cache.is_meta
    assert not storage.sealed


@pytest.mark.parametrize("view", [False, True], ids=["leaf", "view"])
def test_host_buffer_placeholder_rebinding_releases_mapping(native, view):
    """A live finalized buffer must not retain a mapped view after becoming empty."""
    loader, model, _, storage, transaction, weights = native()
    with mmap.mmap(-1, mmap.PAGESIZE) as mapping:
        target = torch.frombuffer(memoryview(mapping), dtype=torch.float32, count=2)
        storage.views["part.scale"] = target.as_strided((2,), (1,)) if view else target
        del target
        loader.write(model, storage, transaction)
        final = loader.finalize(model, storage)
        loader.close()
        buffer = model.part.scale
        assert torch.equal(buffer, weights["scale"]) and buffer.stride() == (1,)
        buffer.data = torch.empty(0, dtype=buffer.dtype)
        storage.views.clear()
        del final
        gc.collect()
        mapping.close()
        assert mapping.closed and model.part.scale is buffer and buffer.numel() == 0


@pytest.mark.parametrize("pipeline,dtype", [(False, torch.float16), (True, torch.float64)])
def test_buffer_source_dtype_mismatch_rejected_before_custom_writer(native, pipeline, dtype):
    loader, model, preflight, storage, transaction, weights = native(pipeline=pipeline, buffer_dtype=dtype)
    parameter = model.part.weight
    with pytest.raises(WriteError, match="buffer.*dtype") as error:
        loader.write(model, storage, transaction)
    assert "part.cache" in str(error.value)
    assert model.part.weight is model.part.alias is parameter
    assert parameter.is_meta and model.part.cache.is_meta
    assert storage.notes == [] and not storage.sealed


def test_close_always_restores_read_traps_after_writer_cleanup_error(native, monkeypatch):
    original_load = torch.load
    loader, model, preflight, storage, transaction, weights = native()
    loader.write(model, storage, transaction)
    close = loader._writer.close

    def fail_close():
        close()
        raise RuntimeError("writer close probe failed")

    monkeypatch.setattr(loader._writer, "close", fail_close)
    with pytest.raises(RuntimeError, match="writer close probe failed"):
        loader.close()
    assert loader.context.phase == "CLOSED" and torch.load is original_load
    assert model.part.weight.is_meta
    with pytest.raises(LifecycleError, match="closed"):
        next(preflight.reader_state.iter_tensors("part"))


def test_finalization_preserves_original_seal_failure(native):
    loader, model, preflight, storage, transaction, weights = native()
    loader.write(model, storage, transaction)
    original = ValueError("seal probe failed")

    def fail(manifest):
        raise original

    storage.on_seal = fail
    with pytest.raises(FinalizeError, match="seal probe failed") as error:
        loader.finalize(model, storage)
    assert error.value.__cause__ is original
    assert model.part.weight.is_meta and model.part.cache.is_meta


@pytest.mark.parametrize(
    "mode,missing,match",
    [
        ("normal", "v", "incomplete native tensor writes"),
        ("reported_only", None, "incomplete native tensor writes"),
        ("duplicate", None, "overlapping tensor write"),
        ("caught_duplicate", None, "overlapping tensor write"),
        ("caught_read", None, "checkpoint read violations"),
        ("caught_shape", None, "destination write failed"),
        ("replace", None, "changed a bound tensor"),
        ("replace_object", None, "changed a bound tensor"),
    ],
)
def test_missing_fused_bytes_false_credit_and_mutation_fail_and_restore(native, mode, missing, match):
    loader, model, preflight, storage, transaction, weights = native(mode=mode, missing=missing)
    parameter = model.part.weight
    old_buffer = model.part.scale
    with pytest.raises((WriteError, FinalizeError), match=match) as error:
        loader.write(model, storage, transaction)
    if mode == "caught_shape":
        assert isinstance(error.value.__cause__, RuntimeError)
    assert model.part.weight is parameter is model.part.alias
    assert model.part.weight.is_meta and model.part.qkv.is_meta and model.part.cache.is_meta
    assert model.part.scale is old_buffer
    assert not storage.sealed
    loader.close()
    assert model.part.weight.is_meta


@pytest.mark.parametrize("phase", ["seal", "eval"])
def test_finalization_forbids_post_seal_byte_changes_and_restores_bindings(native, phase):
    loader, model, preflight, storage, transaction, weights = native(mode="eval_write" if phase == "eval" else "normal")
    loader.write(model, storage, transaction)
    if phase == "seal":
        storage.on_seal = lambda final: final.live("part.weight")[0].data.zero_()
    with pytest.raises(FinalizeError, match="immutable after sealing"):
        loader.finalize(model, storage)
    assert model.part.weight.is_meta and model.part.cache.is_meta


def test_transaction_layout_validation_and_operation_lifecycle(native):
    loader, model, preflight, storage, transaction, weights = native()
    with pytest.raises(LifecycleError, match="successful native write"):
        loader.finalize(model, storage)
    storage.views["part.weight"] = torch.empty(4)
    with pytest.raises(WriteError, match="invalid final layout"):
        loader.write(model, storage, transaction)
    assert model.part.weight.is_meta
    with pytest.raises(LifecycleError, match="only once"):
        loader.write(model, storage, transaction)


class MemfdStorage:
    """Writer-contract fixture with a real sealed memfd and read-only handoff."""

    def __init__(self, manifest, values, *, waiter):
        self.views = {}
        self.notes = []
        self.files = []
        self.sealed = False
        for entry in manifest.entries:
            fd = os.memfd_create("writer-contract", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
            os.ftruncate(fd, entry.nbytes)
            writable = mmap.mmap(fd, entry.nbytes, access=mmap.ACCESS_WRITE)
            target = torch.frombuffer(writable, dtype=entry.dtype).as_strided(entry.shape, entry.stride)
            if waiter:
                target.copy_(values[entry.name])
                self.views[entry.name] = torch.empty_strided(
                    entry.shape, entry.stride, dtype=entry.dtype, device="meta"
                )
            else:
                self.views[entry.name] = target
            self.files.append((entry, fd, writable))
        self.readonly = []

    def note_written(self, name):
        assert name not in self.notes
        self.notes.append(name)

    def seal(self, manifest):
        assert set(self.notes) == self.views.keys()
        for entry, fd, writable in self.files:
            readonly_fd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
            try:
                readonly = mmap.mmap(readonly_fd, entry.nbytes, access=mmap.ACCESS_READ)
            finally:
                os.close(readonly_fd)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given buffer is not writable")
                target = torch.frombuffer(readonly, dtype=entry.dtype).as_strided(entry.shape, entry.stride)
            for tensor in manifest.live(entry.name):
                self.rebind(tensor, target)
            self.views[entry.name] = manifest.live(entry.name)[0]
            writable.close()
            seals = 0xF
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), seals)
            assert fcntl.fcntl(fd, getattr(fcntl, "F_GET_SEALS", 1034)) == seals
            self.readonly.append(readonly)
        self.sealed = True

    @staticmethod
    def rebind(tensor, target):
        if isinstance(tensor, nn.Parameter):
            replacement = tensor.__class__.__new__(tensor.__class__, target)
            replacement.requires_grad_(tensor.requires_grad)
            replacement.__dict__.update(tensor.__dict__)
        else:
            replacement = target.detach()
        torch.utils.swap_tensors(tensor, replacement)

    def close(self):
        self.views.clear()
        for _, fd, writable in self.files:
            writable.close()
            os.close(fd)
        self.files.clear()


def native_values(weights):
    return {
        "part.weight": weights["weight"],
        "part.qkv": torch.cat([weights["q"], weights["k"], weights["v"]]),
        "part.scale": weights["scale"],
        "part.cache": torch.tensor([7.0, 8.0]),
    }


@pytest.mark.parametrize("waiter", [False, True])
def test_memfd_seal_rebind_preserves_live_identity_and_provenance(native, monkeypatch, waiter):
    loader, model, preflight, _, _, weights = native()
    values = native_values(weights)
    storage = MemfdStorage(preflight.expected_manifest, values, waiter=waiter)
    parameter, marker = model.part.weight, model.part.weight.marker
    if waiter:
        monkeypatch.setattr(preflight.reader_state, "_read", lambda *_: pytest.fail("meta target read payload"))
    try:
        loader.write(model, storage, Transaction(storage))
        final = loader.finalize(model, storage)
        assert storage.sealed
        assert {entry.written for entry in final.entries} == {"shared" if waiter else "self"}
        assert model.part.weight is model.part.alias is parameter
        assert type(parameter) is SpecialParameter and parameter.marker is marker
        assert final.live("part.alias")[0] is parameter
        for name, value in values.items():
            assert torch.equal(final.live(name)[0], value)
        loader.close()
        assert torch.equal(parameter, weights["weight"])
    finally:
        loader.close()
        storage.close()


def test_shared_meta_targets_still_require_complete_observed_writes(native, monkeypatch):
    loader, model, preflight, storage, transaction, _ = native(missing="v")
    for entry in preflight.expected_manifest.entries:
        storage.views[entry.name] = torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
    monkeypatch.setattr(preflight.reader_state, "_read", lambda *_: pytest.fail("meta target read payload"))
    with pytest.raises(WriteError, match="incomplete native tensor writes.*part.qkv"):
        loader.write(model, storage, transaction)
    assert not storage.sealed and "part.qkv" not in storage.notes
    assert model.part.weight.is_meta and model.part.cache.is_meta


def test_sharded_meta_provenance_and_eval_placeholders_restore_actual_bindings(native, monkeypatch):
    loader, model, preflight, storage, transaction, _ = native(plan=ShardedPlan())
    entry = next(entry for entry in preflight.expected_manifest.entries if entry.name == "part.weight")
    storage.views[entry.name] = torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
    parameter = model.part.weight
    snapshots: list[int] = []

    def evaluate():
        snapshots.extend((model.part.weight.numel(), model.part.qkv.numel()))
        assert model.part.weight is model.part.alias is parameter
        return model

    monkeypatch.setattr(model, "eval", evaluate)
    loader.write(model, storage, transaction)
    qkv_storage = model.part.qkv.untyped_storage()._cdata
    final = loader.finalize(model, storage)
    assert snapshots == [0, 0]
    assert {entry.name: entry.written for entry in final.entries} == {
        "part.weight": "out_of_range",
        "part.qkv": "self",
        "part.scale": "self",
        "part.cache": "self",
    }
    assert model.part.weight is parameter and parameter.is_meta and parameter.shape == (2, 2)
    assert model.part.qkv.shape == (6, 2) and model.part.qkv.untyped_storage()._cdata == qkv_storage


@pytest.mark.parametrize("change", ["shape", "dtype", "identity", "alias", "meta", "overlap"])
def test_seal_resnapshot_rejects_undeclared_binding_changes(native, change):
    loader, model, _, storage, transaction, _ = native()
    parameter, buffer = model.part.weight, model.part.scale
    loader.write(model, storage, transaction)

    def corrupt(final):
        if change == "shape":
            parameter.data = parameter.data.reshape(4)
        elif change == "dtype":
            parameter.data = parameter.data.to(torch.float64)
        elif change == "identity":
            model.part.weight = nn.Parameter(parameter.detach())
        elif change == "alias":
            model.part.alias = nn.Parameter(parameter.detach())
        elif change == "meta":
            torch.utils.swap_tensors(parameter, SpecialParameter(torch.empty_like(parameter, device="meta")))
        else:
            model.part.scale.data = parameter.data.view(-1)[:2]

    storage.on_seal = corrupt
    with pytest.raises(FinalizeError, match="changed a bound|invalid device|targets overlap"):
        loader.finalize(model, storage)
    assert model.part.weight is model.part.alias is parameter and parameter.is_meta
    assert model.part.scale is buffer and model.part.cache.is_meta


@pytest.mark.parametrize("phase", ["seal", "eval"])
def test_rebound_storage_write_is_guarded_before_touching_readonly_pages(native, monkeypatch, phase):
    loader, model, preflight, _, _, weights = native()
    values = native_values(weights)
    storage = MemfdStorage(preflight.expected_manifest, values, waiter=True)
    seal = storage.seal

    def seal_and_mutate(manifest):
        seal(manifest)
        model.part.weight.data.zero_()

    if phase == "seal":
        monkeypatch.setattr(storage, "seal", seal_and_mutate)
    else:
        monkeypatch.setattr(model, "eval", lambda: model.part.weight.data.zero_())
    try:
        loader.write(model, storage, Transaction(storage))
        with pytest.raises(FinalizeError, match="immutable after sealing"):
            loader.finalize(model, storage)
        assert model.part.weight.is_meta and model.part.cache.is_meta
    finally:
        loader.close()
        storage.close()


@pytest.mark.parametrize("change_layout", [False, True])
def test_sharded_eval_failure_restores_placeholder_then_original_bindings(native, monkeypatch, change_layout):
    loader, model, _, storage, transaction, _ = native(plan=ShardedPlan())
    parameter, buffer = model.part.weight, model.part.scale

    def evaluate():
        assert parameter.numel() == model.part.qkv.numel() == 0
        if change_layout:
            parameter.data = parameter.data.reshape(0, 2)
            return model
        raise ValueError("eval probe failed")

    monkeypatch.setattr(model, "eval", evaluate)
    loader.write(model, storage, transaction)
    with pytest.raises(FinalizeError, match="sharded placeholder" if change_layout else "eval probe failed"):
        loader.finalize(model, storage)
    assert parameter.is_meta and parameter.shape == (2, 2) and model.part.weight is model.part.alias is parameter
    assert model.part.scale is buffer and model.part.qkv.shape == (6, 2)
