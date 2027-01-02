# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native preflight inspects actual safetensors headers and streams trusted reads."""

import json
import mmap
import os
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration, WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PreflightError
from vllm_omni.diffusion.weight_management.interfaces import HostRequest, HostUnitRequest, ShardedComponentRequest
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def context_for(path):
    return replace(
        make_startup_context(),
        od_config=SimpleNamespace(
            model=str(path),
            revision=None,
            dtype=torch.float32,
            quantization_config=None,
            parallel_config=None,
        ),
    )


def make_part(sources, *, custom=False):
    model = nn.Module()
    model.part = nn.Linear(2, 2, bias=False, device="meta")
    declare_components(model, (ComponentDecl("dit", "dit", "part"),))
    catalog = build_catalog(model, sources={"part.weight": "declared:part"})
    declaration = WeightDeclaration(
        model.part, tuple(sources), None, (lambda module, weights: None) if custom else None, torch.float32
    )
    return model, catalog, declaration


@contextmanager
def native_reader(path, source=None):
    with StructureContext() as context:
        reader = NativeReader(context_for(path), context.trap)
        if source is not None:
            reader.streams = (reader.resolve("part", source),)
        yield reader


def preflight_part(reader, model, catalog, declaration=None, *, unit_roots=()):
    declarations = {} if declaration is None else {id(model.part): declaration}
    return reader.prepare(
        model, catalog, declarations, {"part": model.part}, expected_manifest(catalog), unit_roots=unit_roots
    )


def record_reads(monkeypatch, reader, select):
    calls = []
    read = reader._read

    def record(file, header, plan):
        calls.append(select(file, header, plan))
        return read(file, header, plan)

    monkeypatch.setattr(reader, "_read", record)
    return calls


def test_shards_filters_prefixes_and_declaration_order(tmp_path):
    save_file(
        {"orig.weight": torch.arange(4.0).reshape(2, 2), "ignored": torch.ones(1)}, tmp_path / "part-2.safetensors"
    )
    save_file({"orig.other": torch.tensor([10.0])}, tmp_path / "part-10.safetensors")
    source = WeightSource(str(tmp_path), strip_prefix="orig.", add_prefix="dst.", include=("orig.*",))
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        stream = reader.resolve("part", source)
        assert [file.relative for file in stream.files] == ["part-2.safetensors", "part-10.safetensors"]
        assert [tensor.name for file in stream.files for tensor in file.tensors] == ["dst.weight", "dst.other"]
        reader.streams = (stream,)
        values = []
        for name, tensor in reader.iter_tensors("part"):
            target = torch.empty(tensor.shape)
            target.copy_(tensor)
            values.append((name, target))
        assert torch.equal(values[0][1], torch.arange(4.0).reshape(2, 2))
        assert values[1][1].item() == 10
        context.check_violations()


def test_explicit_multiple_files_and_ordered_sources(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "a.safetensors")
    save_file({"extra": torch.ones(1)}, tmp_path / "b.safetensors")
    save_file({"ignored": torch.ones(1)}, tmp_path / "unselected.safetensors")
    with native_reader(tmp_path) as reader:
        selected = reader.resolve("part", WeightSource(str(tmp_path), files=("b.safetensors", "a.safetensors")))
        assert [file.relative for file in selected.files] == ["a.safetensors", "b.safetensors"]
        reader.streams = (
            reader.resolve("part", WeightSource(str(tmp_path), files=("b.safetensors",))),
            reader.resolve("part", WeightSource(str(tmp_path), files=("a.safetensors",))),
        )
        assert [name for name, tensor in reader.iter_tensors("part")] == ["extra", "weight"]


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_bounded_units_order_all_files_and_sources_with_longest_prefixed_root(tmp_path, pipeline, bounded, monkeypatch):
    """Ordering uses metadata across sources and preserves module/pipeline naming."""
    weights = {
        "raw.1.weight": torch.tensor([1.0]),
        "raw.10.weight": torch.tensor([10.0]),
        "raw.100.weight": torch.tensor([100.0]),
        "raw.2.a10": torch.tensor([210.0]),
        "raw.2.a2": torch.tensor([22.0]),
        "unmatched": torch.tensor([-1.0]),
    }
    save_file(weights, tmp_path / "a.safetensors")
    save_file({"raw.1.bias": torch.tensor([11.0])}, tmp_path / "b.safetensors")
    save_file({"raw.10.bias": torch.tensor([110.0])}, tmp_path / "c.safetensors")
    sources = tuple(
        WeightSource(str(tmp_path), files=files, include=("raw.*",), strip_prefix="raw.", add_prefix="blocks.")
        for files in (("[ac].safetensors",), ("b.safetensors",))
    ) + (WeightSource(str(tmp_path), files=("a.safetensors",), include=("unmatched",)),)
    model, catalog, declaration = make_part(sources, custom=True)
    if pipeline:
        model.weights_sources = tuple(
            SimpleNamespace(
                model_or_path=source.location,
                allow_patterns_overrides=source.files,
                subfolder=None,
                revision=None,
                prefix="part.",
                weight_name_patterns=source.include,
            )
            for source in sources
        )
        roots = (("part.raw",), ("part.raw.10",), ("part.raw.1",))
    else:
        roots = (("part.blocks",), ("part.blocks.10",), ("part.blocks.1",))

    def names(name):
        return "part." + name.replace("blocks.", "raw.") if pipeline else name

    with native_reader(tmp_path) as reader:
        calls = record_reads(monkeypatch, reader, lambda file, header, plan: header.name)
        preflight_part(reader, model, catalog, None if pipeline else declaration, unit_roots=roots if bounded else ())
        tensors = list(reader.iter_tensors("" if pipeline else "part", pipeline=pipeline))
        assert not calls
        expected = (
            [
                "blocks.2.a2",
                "blocks.2.a10",
                "blocks.100.weight",
                "blocks.10.bias",
                "blocks.10.weight",
                "blocks.1.bias",
                "blocks.1.weight",
                "unmatched",
            ]
            if bounded
            else [
                "blocks.1.weight",
                "blocks.2.a2",
                "blocks.2.a10",
                "blocks.10.weight",
                "blocks.100.weight",
                "blocks.10.bias",
                "blocks.1.bias",
                "unmatched",
            ]
        )
        assert [name for name, _ in tensors] == list(map(names, expected))
        for _, tensor in tensors:
            torch.empty(tensor.shape, device="meta", dtype=tensor.dtype).copy_(tensor)
        assert not calls
        for _, tensor in tensors:
            torch.empty(tensor.shape).copy_(tensor)
        assert calls == list(map(names, expected))
        reader.close()


def test_bounded_rules_order_renamed_winners_without_payload_reads(tmp_path, monkeypatch):
    """Later sources win before rule renaming and Unit ordering of lazy values."""
    from vllm_omni.diffusion.weight_management.loader.rules.types import Conversion, RuleTable

    save_file({"old.1.weight": torch.tensor([1.0]), "old.2.weight": torch.tensor([2.0])}, tmp_path / "a.safetensors")
    save_file({"old.1.weight": torch.tensor([11.0])}, tmp_path / "b.safetensors")
    sources = tuple(WeightSource(str(tmp_path), files=(file,)) for file in ("a.safetensors", "b.safetensors"))
    model, catalog, declaration = make_part(sources, custom=True)
    table = RuleTable("torch.nn.Linear", 1, {}, conversions=(Conversion("rename", r"blocks.\1", src=r"old\.(.*)"),))
    declaration = replace(declaration, rules=table)
    with native_reader(tmp_path) as reader:
        preflight_part(reader, model, catalog, declaration, unit_roots=(("part.blocks.2",), ("part.blocks.1",)))
        reads = record_reads(monkeypatch, reader, lambda file, header, plan: file.relative)
        values = list(reader.iter_tensors("part"))
        assert [name for name, _ in values] == ["blocks.2.weight", "blocks.1.weight"]
        assert not reads
        assert [tensor.item() for _, tensor in values] == [2.0, 11.0]
        assert reads == ["a.safetensors", "b.safetensors"]
        reader.close()


@pytest.mark.parametrize("sharded", [False, True])
def test_pipeline_patterns_preserve_resolver_priority_and_key_filter(tmp_path, sharded):
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

    save_file({"weight": torch.zeros(2, 2), "other": torch.ones(1)}, tmp_path / "model.safetensors")
    if sharded:
        save_file({"weight": torch.ones(2, 2)}, tmp_path / "model-1.safetensors")
    model, catalog, _ = make_part((), custom=True)
    model.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(
            str(tmp_path),
            None,
            None,
            prefix="part.",
            allow_patterns_overrides=["model-*.safetensors", "model.safetensors"],
            weight_name_patterns=("weight",),
        )
    ]
    with native_reader(tmp_path) as reader:
        preflight_part(reader, model, catalog)
        ((name, value),) = reader.iter_tensors(pipeline=True)
        assert name == "part.weight"
        assert torch.equal(torch.empty(2, 2).copy_(value), torch.full((2, 2), float(sharded)))


def test_retargeted_checkpoint_link_fails_preflight(tmp_path, unified):
    from vllm_omni.diffusion.model_loader.construct import inspect_checkpoint

    link = tmp_path / "weights.safetensors"
    for name in ("first", "second"):
        save_file({"weight": torch.ones(2, 2)}, tmp_path / name)
    link.symlink_to("first")
    with StructureContext() as context:
        inspect_checkpoint(link)
        context.seal()
        link.unlink()
        link.symlink_to("second")
        reader = NativeReader(context_for(tmp_path), context.trap)
        with pytest.raises(PreflightError, match="changed.*construction"):
            reader.resolve("part", WeightSource(str(link)))


def test_remote_resolution_keeps_pinned_revision_and_excludes_cache_path(tmp_path, monkeypatch):
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

    monkeypatch.setattr(
        "vllm_omni.diffusion.model_loader.hub_prefetch.prefetch_subfolders", lambda *args, **kwargs: None
    )

    first, second = tmp_path / "cache-one" / "snapshots" / "abc123", tmp_path / "cache-two" / "snapshots" / "abc123"
    for root in (first, second):
        (root / "component").mkdir(parents=True)
        save_file({"weight": torch.ones(2, 2)}, root / "component" / "model.safetensors")
    source = WeightSource("organization/model", revision="release", subfolder="component")
    model, catalog, declaration = make_part((source,))
    with native_reader(tmp_path) as reader:
        calls = []
        current = [first]

        def resolve(location, subfolder, revision, fallback, patterns):
            calls.append((location, subfolder, revision, fallback, patterns))
            root = current[0] / subfolder
            return str(root), [str(root / "model.safetensors")], True

        resolver = DiffusersPipelineLoader.__new__(DiffusersPipelineLoader)
        resolver.quant_config = None
        resolver._resolve_weight_index = lambda *args: None
        resolver._prepare_weights = resolve
        reader._resolver = resolver
        identities = preflight_part(reader, model, catalog, declaration)
        assert reader.streams[0].files[0].revision == "abc123"
        current[0] = second
        assert preflight_part(reader, model, catalog, declaration) == identities
        assert calls == [("organization/model", "component", "release", False, ["*.safetensors"])] * 2


def test_trusted_scope_does_not_escape_iterator(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    with native_reader(tmp_path, WeightSource(str(tmp_path))) as reader:
        _, tensor = next(reader.iter_tensors("part"))
        torch.empty(2, 2).copy_(tensor)
        with safetensors.safe_open(tmp_path / "model.safetensors", framework="pt") as handle:
            with pytest.raises(ConstructionError, match="checkpoint read rejected"):
                handle.get_tensor("weight")


def test_header_preflight_never_reads_payload_bytes(tmp_path, monkeypatch):
    file = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(2, 2)}, file)
    limit = 8 + int.from_bytes(file.read_bytes()[:8], "little")
    original = Path.open
    reads = []

    class HeaderOnly:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def fileno(self):
            return self.handle.fileno()

        def read(self, size):
            assert self.handle.tell() + size <= limit
            reads.append(size)
            return self.handle.read(size)

    def open_path(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        return HeaderOnly(handle) if path == file else handle

    with StructureContext() as context:
        monkeypatch.setattr(Path, "open", open_path)
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.resolve("part", WeightSource(str(file)))
        assert sum(reads) == limit


def test_empty_inventory_and_missing_buffer_cannot_succeed(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    source = WeightSource(str(tmp_path))
    model, catalog, declaration = make_part((source, source))
    with native_reader(tmp_path) as reader:
        preflight_part(reader, model, catalog, declaration)
        assert [name for name, _ in reader.iter_tensors("part")] == ["weight"]
        with pytest.raises(PreflightError, match="no checkpoint sources"):
            preflight_part(reader, model, catalog)
        with pytest.raises(PreflightError, match="buffer source key"):
            reader.resolve("part", BufferSource("cache", str(tmp_path), "model.safetensors", key="missing"))


@pytest.mark.parametrize("custom", [False, True])
def test_native_custom_mapping_is_checked_by_writer_not_literal_keys(tmp_path, custom):
    save_file({"packed_qkv": torch.ones(6, 2)}, tmp_path / "model.safetensors")
    model, catalog, declaration = make_part((WeightSource(str(tmp_path)),), custom=custom)
    with native_reader(tmp_path) as reader:
        if custom:
            preflight_part(reader, model, catalog, declaration)
        else:
            with pytest.raises(PreflightError, match="required checkpoint key.*part.weight"):
                preflight_part(reader, model, catalog, declaration)


def test_source_backed_buffer_and_pipeline_prefixed_stream(tmp_path):
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

    save_file({"cached": torch.tensor([7.0, 8.0])}, tmp_path / "buffer.safetensors")
    save_file({"qkv": torch.ones(6, 2)}, tmp_path / "dit.safetensors")
    model = nn.Module()
    model.part = nn.Module()
    model.part.register_buffer("lookup", torch.empty(2, device="meta"), persistent=False)
    model.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(
            str(tmp_path),
            None,
            None,
            prefix="part.",
            allow_patterns_overrides=["dit.safetensors"],
        )
    ]
    declare_components(model, (ComponentDecl("dit", "dit", "part"),))
    catalog = build_catalog(model, sources={"part.lookup": "declared:part"})
    declaration = WeightDeclaration(
        model.part, (BufferSource("lookup", str(tmp_path), "buffer.safetensors", "cached"),), None, None, torch.float32
    )
    with native_reader(tmp_path) as reader:
        preflight_part(reader, model, catalog, declaration)
        assert next(reader.iter_tensors("part"))[0] == "lookup"
        assert next(reader.iter_tensors(pipeline=True))[0] == "part.qkv"


@pytest.mark.parametrize("case", ["missing", "duplicate", "prefix", "empty", "torch", "bad_header", "bad_extent"])
def test_invalid_native_sources_fail_with_location(tmp_path, case):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model.safetensors")
    source = WeightSource(str(tmp_path))
    if case == "missing":
        source = replace(source, files=("absent.safetensors",))
    elif case == "duplicate":
        save_file({"weight": torch.zeros(2, 2)}, tmp_path / "other.safetensors")
    elif case == "prefix":
        source = replace(source, strip_prefix="wrong.")
    elif case == "empty":
        source = replace(source, exclude=("*",))
    elif case == "torch":
        source = replace(source, format="torch")
    elif case == "bad_header":
        (tmp_path / "model.safetensors").write_bytes(b"not-a-header")
    elif case == "bad_extent":
        with (tmp_path / "model.safetensors").open("ab") as handle:
            handle.write(b"extra")
    with native_reader(tmp_path) as reader:
        with pytest.raises(PreflightError) as error:
            reader.resolve("part", source)
        assert error.value.where and str(tmp_path) in error.value.where


def test_index_missing_shard_and_duplicate_header(tmp_path):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "model-1.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {"weight": "model-1.safetensors", "missing": "model-2.safetensors"},
            }
        )
    )
    with native_reader(tmp_path) as reader:
        with pytest.raises(PreflightError, match="missing"):
            reader.resolve("part", WeightSource(str(tmp_path)))
        raw = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{}}'
        bad = tmp_path / "duplicate.safetensors"
        bad.write_bytes(len(raw).to_bytes(8, "little") + raw + b"0000")
        with pytest.raises(PreflightError, match="duplicate header key"):
            reader.resolve("part", WeightSource(str(bad)))


def test_local_provenance_ignores_cache_path_and_detects_mapping_changes(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    for directory in (first, second):
        save_file({"weight": torch.ones(2, 2), "unused": torch.zeros(1)}, directory / "model.safetensors")
    model, catalog, declaration = make_part((WeightSource(str(first), include=("weight",)),))
    with native_reader(tmp_path) as reader:
        manifest = expected_manifest(catalog)
        identities = reader.prepare(model, catalog, {id(model.part): declaration}, {"part": model.part}, manifest)
        first_file = reader.streams[0].files[0]
        second_file = reader.resolve("part", replace(declaration.sources[0], location=str(second))).files[0]
        assert first_file.header_digest == second_file.header_digest
        changed = replace(declaration, sources=(replace(declaration.sources[0], exclude=("unused",)),))
        assert reader.prepare(model, catalog, {id(model.part): changed}, {"part": model.part}, manifest) != identities
        iterator = reader.iter_tensors("part")
        _, tensor = next(iterator)
        with (first / "model.safetensors").open("ab") as handle:
            handle.write(b"x")
        with pytest.raises(PreflightError, match="changed after preflight"):
            torch.empty(2, 1, dtype=torch.float16).copy_(tensor.to(torch.float16)[:, 1:])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_loader_preflight_lifecycle_and_no_empty_success(tmp_path, monkeypatch, unified, dtype):
    save_file({"weight": torch.ones(2, 2, dtype=dtype)}, tmp_path / "model.safetensors")
    loader = UnifiedLoader(context_for(tmp_path))

    def construct():
        model = nn.Module()
        model.part = nn.Linear(2, 2, bias=False)
        declare_components(model, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(model.part, sources=WeightSource(str(tmp_path)))
        return model

    monkeypatch.setattr(loader, "_construct", construct)
    model, catalog = loader.build_structure()

    def placement(component, name):
        host = HostRequest(
            (HostUnitRequest("part", component, "sharded", (name,)),),
            {component: ShardedComponentRequest(component, 2, 0, "thin")},
            0,
            0,
            True,
        )
        unit = SimpleNamespace(roots=("part",), transport=SimpleNamespace(value="allgather"))
        return SimpleNamespace(host_request=lambda: host, units={"part": unit})

    with pytest.raises(PreflightError, match="thin loading"):
        loader.preflight(catalog, placement("absent", "part.weight"))
    with pytest.raises(PreflightError, match="sharded tensor names"):
        loader.preflight(catalog, placement("dit", "missing.weight"))
    result = loader.preflight(catalog, placement("dit", "part.weight"))
    if dtype == model.part.weight.dtype:
        assert result.expected_manifest.file_sources.keys() == {"part.weight"}
        assert not result.sharded_names
    else:
        assert not result.expected_manifest.file_sources
        assert result.sharded_names == {"part.weight"}
    assert result.expected_manifest.entries[0].name == "part.weight"
    assert result.content_identities.keys() == {"dit"}
    with pytest.raises(LifecycleError, match="once"):
        loader.preflight(catalog, None)
    loader.close()
    with pytest.raises(LifecycleError, match="closed"):
        next(result.reader_state.iter_tensors("part"))


@pytest.fixture
def native_slice_reader(tmp_path, monkeypatch):
    source = (torch.arange(48, dtype=torch.float32).reshape(6, 8) + 0.12345) / 3
    file = tmp_path / "model.safetensors"
    save_file({"weight": source}, file)
    selected = []
    opened = []

    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        safe_open = safetensors.safe_open

        class Slice:
            def __init__(self, real):
                self.real = real

            def __getitem__(self, selection):
                selected.append(torch.arange(48).reshape(6, 8)[selection].flatten().tolist())
                return self.real[selection]

        class Handle:
            def __init__(self, *args, **kwargs):
                self.real = safe_open(*args, **kwargs)

            def __enter__(self):
                opened.append(self)
                self.real.__enter__()
                return self

            def __exit__(self, *args):
                opened.remove(self)
                return self.real.__exit__(*args)

            def get_tensor(self, key):
                pytest.fail("slice materialization must not call get_tensor")

            def get_slice(self, key):
                return Slice(self.real.get_slice(key))

        monkeypatch.setattr(safetensors, "safe_open", Handle)
        model, catalog, declaration = make_part((WeightSource(str(file)),))
        assert preflight_part(reader, model, catalog, declaration).keys() == {"dit"}
        name, lazy = next(reader.iter_tensors("part"))
        assert name == "weight" and lazy.device.type == "cpu"
        try:
            yield source, reader, lazy, selected, opened, context
        finally:
            reader.close()


@pytest.mark.parametrize(
    "transform,rectangular",
    [
        (lambda x: x.to(torch.float16).narrow(0, 2, 3), True),
        (lambda x: x.to(torch.float16).narrow(1, 2, 3), True),
        (lambda x: x.to(torch.float16).t().narrow(0, 2, 3), True),
        (lambda x: x.chunk(3, 0)[1].to(torch.float16).split([2, 3, 3], 1)[1], True),
        (lambda x: x.reshape(3, 2, 8).permute(1, 0, 2).narrow(1, 1, 1).reshape(2, 8), True),
        (lambda x: x.t().reshape(4, 12).narrow(1, 2, 4).to(torch.float16), False),
        (lambda x: x[:, 1:7:2].to(torch.float16).reshape(-1)[2:8], False),
        (lambda x: x[2, 1:7].unsqueeze(0).squeeze(0), True),
        (lambda x: x.to(torch.float16).to(torch.float32)[:, 3:5], True),
        (lambda x: x[:, :0].to(torch.float16), True),
        (lambda x: x[:, 1:].t().to(torch.float64), True),
        (lambda x: torch.cat((x.t(), x.t()), dim=1)[2:4, 4:9], False),
        (lambda x: torch.stack((x[:, 1:].t(), x[:, 1:].t()), dim=1)[1:4, :, 2:5], False),
    ],
    ids=[
        "row-tp",
        "column-tp",
        "transpose-tp",
        "chunk-split",
        "permuted-view",
        "reshape-copy",
        "stepped-index",
        "select",
        "rounding",
        "empty",
        "sliced-transpose-fp64",
        "cat-transposed",
        "stack-transposed",
    ],
)
def test_native_slices_read_only_selected_values(native_slice_reader, transform, rectangular):
    source, reader, lazy, selected, opened, context = native_slice_reader
    expected = transform(source)
    indices = transform(torch.arange(48, dtype=torch.float32).reshape(6, 8)).to(torch.int64).flatten()
    view = transform(lazy)
    assert view.shape == expected.shape and view.stride() == expected.stride()
    assert view.storage_offset() == expected.storage_offset()
    assert view.dtype == expected.dtype and not selected and not opened
    torch.empty(view.shape, device="meta", dtype=view.dtype).copy_(view)
    assert not selected
    target = torch.empty(view.shape, dtype=view.dtype)
    target.copy_(view)
    assert torch.equal(target, expected)
    assert sorted(index for part in selected for index in part) == sorted(indices.tolist())
    if rectangular:
        assert len(selected) == bool(expected.numel())
    assert not opened
    context.check_violations()
    reader.close()
    with pytest.raises(LifecycleError, match="closed"):
        target.copy_(view)


def test_repeated_lazy_input_reads_once_per_operation(native_slice_reader):
    source, _, lazy, selected, _, _ = native_slice_reader
    view = lazy.to(torch.float16)[:, 2:4]
    for count in (1, 2):
        assert torch.equal(view + view, source[:, 2:4].half() * 2)
        assert len(selected) == count


@pytest.mark.parametrize("dimension", [0, 1], ids=["column-linear", "row-linear"])
def test_real_tp_weight_loaders_use_one_selected_slice(native_slice_reader, dimension):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

    source, _, lazy, selected, opened, context = native_slice_reader
    layer_cls = ColumnParallelLinear if dimension == 0 else RowParallelLinear
    layer = layer_cls.__new__(layer_cls)
    nn.Module.__init__(layer)
    layer.tp_rank = 1
    shape = list(source.shape)
    shape[dimension] //= 2
    parameter = nn.Parameter(torch.empty(shape, dtype=torch.float16), requires_grad=False)
    setattr(parameter, "output_dim" if dimension == 0 else "input_dim", dimension)
    layer.weight_loader(parameter, lazy.to(torch.float16))
    expected = source.half().chunk(2, dimension)[1]
    assert torch.equal(parameter, expected)
    assert len(selected) == 1 and len(selected[0]) == expected.numel()
    assert not opened
    context.check_violations()


def test_storage_based_views_fail_without_payload(native_slice_reader):
    _, _, lazy, selected, _, _ = native_slice_reader
    with pytest.raises(PreflightError, match="as_strided"):
        lazy[:, 1:3].as_strided((2, 2), (8, 1))
    assert not selected


@pytest.mark.parametrize("shape", [(), (0, 3), (2, 1, 3)])
def test_scalar_empty_and_singleton_source_shapes(tmp_path, shape):
    source = torch.arange(max(1, torch.empty(shape).numel()), dtype=torch.float32)
    source = source[: torch.empty(shape).numel()].reshape(shape) + 1
    save_file({"weight": source}, tmp_path / "model.safetensors")
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.streams = (reader.resolve("part", WeightSource(str(tmp_path))),)
        _, lazy = next(reader.iter_tensors("part"))
        target = torch.empty(shape, dtype=torch.float16)
        target.copy_(lazy.to(torch.float16))
        assert torch.equal(target, source.half())
        stacked = torch.empty((2, *shape))
        stacked.copy_(torch.stack((lazy, lazy)))
        assert torch.equal(stacked, torch.stack((source, source)))
        context.check_violations()


def test_copying_reshape_selection_crosses_multiple_bounded_tiles(tmp_path):
    source = torch.arange(256 * 512, dtype=torch.float32).reshape(256, 512) / 7
    save_file({"weight": source}, tmp_path / "model.safetensors")
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.streams = (reader.resolve("part", WeightSource(str(tmp_path))),)
        _, lazy = next(reader.iter_tensors("part"))
        view = lazy.to(torch.float16).t().reshape(-1)[1000:100000].to(torch.float32)
        expected = source.half().t().reshape(-1)[1000:100000].float()
        target = torch.empty_like(expected)
        target.copy_(view)
        assert torch.equal(target, expected)
        context.check_violations()


@pytest.mark.parametrize("format", ["safetensors", "torch"])
def test_release_checkpoint_cache_between_reads_and_at_close(tmp_path, monkeypatch, format):
    """Only payload reads count, and unsupported advice cannot fail a load."""
    path = tmp_path / ("model.safetensors" if format == "safetensors" else "model.pt")
    values = {"a": torch.arange(mmap.PAGESIZE), "b": torch.arange(mmap.PAGESIZE)}
    (save_file if format == "safetensors" else torch.save)(values, path)
    calls = []
    advised = threading.Event()

    def advise(fd, offset, length, advice):
        calls.append((os.fstat(fd).st_ino, offset, length, advice))
        advised.set()
        raise OSError("unsupported filesystem")

    monkeypatch.setattr(os, "posix_fadvise", advise)
    monkeypatch.setattr("vllm_omni.diffusion.weight_management.loader.reader._CACHE_BATCH_BYTES", 32)
    with native_reader(tmp_path, WeightSource(str(path), format=format)) as reader:
        tensors = dict(reader.iter_tensors("part"))
        assert not calls
        assert torch.equal(torch.empty_like(values["a"]).copy_(tensors["a"]), values["a"])
        assert not calls
        assert torch.equal(torch.empty_like(values["b"]).copy_(tensors["b"]), values["b"])
        page = mmap.PAGESIZE
        expected = []
        for header in reader.streams[0].files[0].tensors:
            begin = (header.data_offset + page - 1) // page * page
            end = (header.data_offset + values[header.key].nbytes) // page * page
            expected.append((path.stat().st_ino, begin, end - begin, os.POSIX_FADV_DONTNEED))
        assert advised.wait(timeout=5)
        assert calls == expected[:1]
        reader.close()
        reader.close()
        assert calls == expected


def test_cache_release_skips_replaced_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(4096)}, path)
    monkeypatch.setattr(os, "posix_fadvise", lambda *args: pytest.fail("advised a replacement"))
    with native_reader(tmp_path, WeightSource(str(path))) as reader:
        _, lazy = next(reader.iter_tensors("part"))
        torch.empty(4096).copy_(lazy)
        replacement = tmp_path / "new"
        save_file({"weight": torch.zeros(2)}, replacement)
        replacement.replace(path)
        reader.close()


@pytest.mark.parametrize("format", ["safetensors", "torch"])
def test_cache_release_preserves_other_rank_columns(tmp_path, monkeypatch, format):
    """Two disjoint rows must not evict intervening columns or shared boundary pages."""
    page = mmap.PAGESIZE
    path = tmp_path / ("model.safetensors" if format == "safetensors" else "model.pt")
    weight = torch.arange(2 * page, dtype=torch.float32).view(2, page)
    (save_file if format == "safetensors" else torch.save)({"weight": weight}, path)
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, start, size, advice: calls.append((start, size)))
    with native_reader(tmp_path, WeightSource(str(path), format=format)) as reader:
        _, lazy = next(reader.iter_tensors("part"))
        part = lazy[:, page // 4 : 3 * page // 4].T.half()
        dest = torch.empty(part.shape, dtype=part.dtype)
        dest.copy_(part)
        assert torch.equal(dest, weight[:, page // 4 : 3 * page // 4].T.half())
        reader.close()
        assert calls == [(2 * page, page), (6 * page, page)]


def test_standard_override_has_distinct_shared_content_identity(tmp_path):
    save_file({"weight": torch.ones(2, 2, dtype=torch.float16)}, tmp_path / "model.safetensors")
    model, catalog, decl = make_part([WeightSource(str(tmp_path))])
    model.part.load_weights = lambda weights: model.part.weight.copy_(dict(weights)["weight"] * 2)
    with native_reader(tmp_path) as reader:
        custom = preflight_part(reader, model, catalog, decl)
    with native_reader(tmp_path) as reader:
        standard = preflight_part(reader, model, catalog, replace(decl, writer="standard"))
    assert custom["dit"] != standard["dit"]


def test_standard_row_shards_require_exact_metadata_and_distinct_identities(tmp_path):
    weight = torch.arange(8, dtype=torch.float32).view(4, 2)
    save_file({"weight": weight}, tmp_path / "model.safetensors")
    model, catalog, decl = make_part([WeightSource(str(tmp_path))])
    identities = set()
    for rank in range(2):
        shard = ShardGroupSpec("rows", 2, rank)
        local = replace(decl, row_shards={"weight": shard}, strict_dtype=True)
        with native_reader(tmp_path) as reader:
            identities.add(preflight_part(reader, model, catalog, local)["dit"])
        assert torch.equal(local.local_value("weight", weight, model.part.weight), weight.chunk(2)[rank])
        for invalid in (weight.half(), weight[:3]):
            with pytest.raises(PreflightError):
                local.local_value("weight", invalid, model.part.weight)
    assert len(identities) == 2
