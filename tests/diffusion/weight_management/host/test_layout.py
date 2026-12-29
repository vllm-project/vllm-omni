# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private host layout preserves aliases, strides, capacity and deterministic identity."""

import json
import mmap
import struct
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import LifecycleError, PreflightError
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.interfaces import HostRequest
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest

PAGE = max(4096, mmap.PAGESIZE)
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass(frozen=True)
class Entry:
    name: str
    component: str = "encoder"
    kind: str = "parameter"
    shape: tuple[int, ...] = (2, 3)
    dtype: torch.dtype = torch.float32
    stride: tuple[int, ...] = (1, 2)
    nbytes: int = 24
    aliases: tuple[str, ...] = ()
    replaced_at_finalize: bool = False


@dataclass
class ShardUnitRequest:
    unit_id: str
    component: str
    backend: Literal["local", "sharded"]
    tensors: tuple[str, ...]


@dataclass
class ShardComponentRequest:
    component: str
    group_size: int
    group_index: int
    cold_start: Literal["thin", "full_then_trim"]


@dataclass
class ShardRequest:
    units: tuple[ShardUnitRequest, ...]
    sharded: dict[str, ShardComponentRequest]
    staging_bytes: int = 512 * 1024**2
    transient_bytes: int = 0
    shapes_final: bool = True


def request(*names):
    return SimpleNamespace(
        units=(SimpleNamespace(unit_id="encoder", component="encoder", backend="local", tensors=names),),
        sharded={},
        staging_bytes=512 * 1024**2,
        transient_bytes=0,
        shapes_final=True,
    )


def layout(entries, req=None):
    from vllm_omni.diffusion.weight_management.loader import ExpectedManifest

    manifest = ExpectedManifest(1, tuple(entries))
    return build_layout(req or request(*(entry.name for entry in entries)), manifest)


def test_deterministic_layout_preserves_storage_extent_and_alias():
    a = Entry("encoder.a", aliases=("encoder.tied",))
    b = replace(a, name="encoder.b", dtype=torch.bfloat16, nbytes=12, aliases=())
    first = layout((a, b))
    second = layout((b, a), request(b.name, a.name))
    assert first.plan_fingerprint == second.plan_fingerprint
    assert len(first.plan_fingerprint) == 32
    assert first.shareable
    assert len(first.local_files) == 2
    assert first.demand().local_bytes == sum(file.size for file in first.local_files)
    assert first.demand().staging_bytes == 512 * 1024**2
    assert first.demand().transient_bytes == 24
    item = next(tensor for file in first.local_files for tensor in file.tensors if tensor.name == a.name)
    assert (item.stride, item.nbytes, item.aliases) == ((1, 2), 24, a.aliases)
    assert item.offset % a.dtype.itemsize == 0
    first.bind_groups({})
    with pytest.raises(LifecycleError, match="already bound"):
        first.bind_groups({})


@pytest.mark.parametrize(
    "failure",
    ["missing", "duplicate", "tensor_duplicate", "manifest_duplicate", "component", "extent", "alias", "sharded"],
)
def test_invalid_host_request_fails_before_allocation(failure):
    entry = Entry("encoder.a")
    req = request(entry.name)
    entries: tuple[Entry, ...] = (entry,)
    if failure == "missing":
        req.units[0].tensors = ("encoder.missing",)
    elif failure == "duplicate":
        req.units = (*req.units, req.units[0])
    elif failure == "tensor_duplicate":
        req.units[0].tensors = (entry.name, entry.name)
    elif failure == "manifest_duplicate":
        entries = (entry, entry)
    elif failure == "component":
        entries = (replace(entry, component="dit"),)
    elif failure == "extent":
        entries = (replace(entry, nbytes=4),)
    elif failure == "alias":
        entries = (replace(entry, aliases=("encoder.b",)), replace(entry, name="encoder.b"))
    else:
        req.sharded = {"encoder": object()}
    with pytest.raises(PreflightError):
        layout(entries, req)


def test_empty_request_has_no_mapping_staging_or_transient():
    req = SimpleNamespace(units=(), sharded={}, staging_bytes=0, transient_bytes=0, shapes_final=True)
    result = layout((Entry("encoder.a"),), req)
    assert result.local_files == ()
    assert result.plan_fingerprint == ""
    assert result.demand().local_bytes == result.demand().staging_bytes == result.demand().transient_bytes == 0


@pytest.mark.parametrize("half_dtype", [torch.float16, torch.bfloat16])
def test_flatten_groups_round_elements_and_preserve_strided_spans(half_dtype):
    from vllm_omni.diffusion.weight_management.host import flatten_shard_unit

    tensors = (
        Entry("encoder.z", shape=(2,), stride=(2,), nbytes=12, aliases=("encoder.alias",)),
        Entry("encoder.a", shape=(2,), stride=(1,), nbytes=8),
        Entry("encoder.half", shape=(1,), stride=(1,), dtype=half_dtype, nbytes=2),
    )
    result = flatten_shard_unit(tensors, 3)
    assert [group.dtype for group in result.groups] == [half_dtype, torch.float32]
    half, single = result.groups
    assert (half.elements, half.segment_elements, half.segment_bytes, half.padded_bytes) == (1, 1, 2, 6)
    assert (single.elements, single.segment_elements, single.segment_bytes, single.padded_bytes) == (5, 2, 8, 24)
    assert [(tensor.name, tensor.offset, tensor.nbytes) for tensor in single.tensors] == [
        ("encoder.a", 0, 8),
        ("encoder.z", 8, 12),
    ]
    assert result.nbytes == 30
    assert flatten_shard_unit((), 3).groups == ()
    with pytest.raises(PreflightError):
        flatten_shard_unit((tensors[0], tensors[0]), 3)


@pytest.mark.parametrize("reason", ["shapes", "replacement", "dtype"])
def test_ineligible_local_layout_remains_private(reason):
    entry = Entry("encoder.a")
    req = request(entry.name)
    if reason == "shapes":
        req.shapes_final = False
    elif reason == "replacement":
        entry = replace(entry, replaced_at_finalize=True)
    else:
        entry = replace(entry, dtype=torch.complex64, nbytes=48)
    result = layout((entry,), req)
    assert result.plan_fingerprint.endswith("/private")
    assert not result.shareable
    assert reason in result.not_shareable_reason
    assert result.local_files[0].tensors[0].nbytes == entry.nbytes


def sharded_request(
    *names: str,
    group_size: int = 3,
    group_index: int = 1,
    cold_start: Literal["thin", "full_then_trim"] = "thin",
) -> ShardRequest:
    return ShardRequest(
        units=(ShardUnitRequest("encoder", "encoder", "sharded", names),),
        sharded={"encoder": ShardComponentRequest("encoder", group_size, group_index, cold_start)},
    )


def test_shard_layout_page_placement_and_demand():
    entries = (
        Entry("encoder.a", shape=(2,), stride=(1,), nbytes=8, aliases=("encoder.alias",)),
        Entry("encoder.z", shape=(2,), stride=(2,), nbytes=12),
        Entry("encoder.half", shape=(1,), stride=(1,), dtype=torch.float16, nbytes=2),
    )
    result = layout(entries, sharded_request(*(entry.name for entry in entries)))
    assert result.plan_fingerprint == ""
    assert not result.shareable
    component = result.sharded[0]
    assert component.size == 2 * PAGE
    assert [(group.offset, group.owned_offset, group.owned_bytes) for group in component.units[0].groups] == [
        (0, 2, 2),
        (PAGE, PAGE + 8, 8),
    ]
    assert [(tensor.name, tensor.offset, tensor.aliases) for tensor in component.tensors] == [
        ("encoder.a", PAGE, ("encoder.alias",)),
        ("encoder.half", 0, ()),
        ("encoder.z", PAGE + 8, ()),
    ]
    demand = result.demand()
    assert (demand.local_bytes, demand.shard_bytes, demand.cold_extra_bytes) == (0, 2 * PAGE, 2 * PAGE + 30)
    assert demand.transient_bytes == 12
    assert demand.staging_bytes == 512 * 1024**2
    full = layout(entries, sharded_request(*(entry.name for entry in entries), cold_start="full_then_trim"))
    assert full.demand().cold_extra_bytes == 2 * PAGE


@pytest.mark.parametrize("size,rank", [(2, 1), (3, 0)])
def test_bind_shard_group_rejects_actual_coordinate_mismatch(monkeypatch, size, rank):
    from vllm_omni.diffusion.weight_management.errors import GroupConfirmationError
    from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup

    result = layout((Entry("encoder.a"),), sharded_request("encoder.a"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: rank)
    group = AllGatherGroup("encoder", (0, 1, 2), object())
    with pytest.raises(GroupConfirmationError, match="encoder"):
        result.bind_groups({"encoder": (group,)})
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 1)
    result.bind_groups({"encoder": (group,)})


@pytest.mark.parametrize(
    "dtype,code,itemsize", [(torch.bfloat16, "BF16", 2), (torch.float16, "F16", 2), (torch.float32, "F32", 4)]
)
def test_local_header_reads_with_safetensors(tmp_path, dtype, code, itemsize):
    from safetensors import safe_open

    entries = (
        Entry("encoder.b", shape=(1,), stride=(1,), dtype=dtype, nbytes=itemsize),
        Entry("encoder.a", shape=(2,), stride=(1,), dtype=dtype, nbytes=2 * itemsize),
    )
    file = layout(entries).local_files[0]
    path = tmp_path / "weights.safetensors"
    path.write_bytes(struct.pack("<Q", len(file.header)) + file.header + bytes(3 * itemsize))
    with path.open("rb") as source:
        header_length = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_length))
    assert header_length % 8 == 0
    assert header["encoder.a"] == {"dtype": code, "shape": [2], "data_offsets": [0, 2 * itemsize]}
    assert header["encoder.b"]["data_offsets"] == [2 * itemsize, 3 * itemsize]
    assert file.tensors[0].offset == header_length + 8
    assert file.tensors[1].offset == header_length + 8 + 2 * itemsize
    assert file.size == path.stat().st_size
    with safe_open(path, framework="pt", device="cpu") as reader:
        assert reader.keys() == ["encoder.a", "encoder.b"]
        assert reader.get_tensor("encoder.a").dtype == dtype
        assert reader.get_tensor("encoder.b").shape == (1,)


def test_strided_header_preserves_extent_aliases_and_canonical_json():
    entry = Entry("encoder.a", shape=(2,), stride=(3,), nbytes=16, aliases=("encoder.tied",))
    file = layout((entry,)).local_files[0]
    header = json.loads(file.header)
    assert header[entry.name]["data_offsets"] == [0, 16]
    assert json.loads(header["__metadata__"]["strides"]) == {entry.name: [3]}
    assert json.loads(header["__metadata__"]["aliases"]) == {entry.name: ["encoder.tied"]}
    assert (
        file.header.rstrip(b" ")
        == json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    )


def test_fingerprint_excludes_capacity_and_nonlocal_shard_coordinates():
    local = Entry("encoder.local")
    shard = replace(local, name="dit.weight", component="dit")
    req = request(local.name)
    shard_req = sharded_request(shard.name)
    shard_req.units[0].component = "dit"
    shard_req.units[0].unit_id = "dit.blocks"
    spec = shard_req.sharded.pop("encoder")
    spec.component = "dit"
    req.units += shard_req.units
    req.sharded = {"dit": spec}
    first = layout((local, shard), req)
    req.staging_bytes += 1024
    req.transient_bytes = 4096
    spec.group_index = 2
    second = layout((shard, local), req)
    assert first.plan_fingerprint == second.plan_fingerprint
    assert first.local_files == second.local_files
    assert first.demand() != second.demand()
    req.shapes_final = False
    assert layout((local, shard), req).plan_fingerprint == first.plan_fingerprint + "/private"
    assert layout((local, replace(shard, replaced_at_finalize=True)), request(local.name)).plan_fingerprint.endswith(
        "/private"
    )


def test_retained_pages_include_both_owned_edges_and_padding():
    entry = Entry("encoder.a", shape=(3 * PAGE // 4 + 1,), stride=(1,), nbytes=3 * PAGE + 4)
    first = layout((entry,), sharded_request(entry.name, group_index=0))
    last = layout((entry,), sharded_request(entry.name, group_index=2))
    assert first.sharded[0].size == last.sharded[0].size == 4 * PAGE
    assert first.sharded[0].units[0].groups[0].layout.padded_bytes == 3 * PAGE + 12
    assert first.demand().shard_bytes == last.demand().shard_bytes == 2 * PAGE


@pytest.mark.parametrize("failure", ["size", "rank", "cold", "component", "unit", "replacement", "extent", "stride"])
def test_invalid_shard_requests_fail_preflight(failure):
    entry = Entry("encoder.a")
    req = sharded_request(entry.name)
    spec = req.sharded["encoder"]
    if failure == "size":
        spec.group_size = 0
    elif failure == "rank":
        spec.group_index = 3
    elif failure == "cold":
        setattr(spec, "cold_start", "unknown")
    elif failure == "component":
        spec.component = "dit"
    elif failure == "unit":
        req.units += (req.units[0],)
    elif failure == "replacement":
        entry = replace(entry, replaced_at_finalize=True)
    elif failure == "extent":
        entry = replace(entry, nbytes=23)
    else:
        entry = replace(entry, stride=(-1, 2))
    with pytest.raises(PreflightError):
        layout((entry,), req)


def test_full_then_trim_accepts_declared_replacements_without_relayout():
    entry = replace(Entry("encoder.a"), replaced_at_finalize=True)
    result = layout((entry,), sharded_request(entry.name, cold_start="full_then_trim"))
    assert result.sharded[0].tensors[0].replaced_at_finalize
    assert result.sharded[0].tensors[0].shape == (2, 3)
    assert result.demand().cold_extra_bytes == PAGE


@pytest.mark.parametrize("group_size,nbytes", [(0, 4), (2, -4), (2, 3)])
def test_flatten_rejects_bad_group_size_and_extent(group_size, nbytes):
    from vllm_omni.diffusion.weight_management.host import flatten_shard_unit

    with pytest.raises(PreflightError):
        flatten_shard_unit((Entry("a", nbytes=nbytes),), group_size)


def test_shard_zero_extent_needs_no_pages():
    entry = Entry("encoder.empty", shape=(0, 3), stride=(3, 1), nbytes=0)
    result = layout((entry,), sharded_request(entry.name))
    assert result.sharded[0].size == 0
    assert result.demand().shard_bytes == result.demand().cold_extra_bytes == 0


def test_bind_shard_group_requires_exactly_one_local_group():
    from vllm_omni.diffusion.weight_management.errors import GroupConfirmationError
    from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup

    result = layout((Entry("encoder.a"),), sharded_request("encoder.a"))
    local = AllGatherGroup("encoder", (0, 1, 2), object())
    for groups in (
        {},
        {"encoder": (AllGatherGroup("encoder", (0, 1, 2), None),)},
        {"encoder": (local, local)},
    ):
        with pytest.raises(GroupConfirmationError):
            result.bind_groups(groups)


def test_shard_units_preserve_plan_order_without_sharing_pages():
    entries = tuple(Entry(name, shape=(1,), stride=(1,), nbytes=4) for name in ("encoder.a", "encoder.z"))
    req = sharded_request(entries[1].name)
    req.units[0].unit_id = "last-name-first"
    req.units += (ShardUnitRequest("first-name-last", "encoder", "sharded", (entries[0].name,)),)
    result = layout(entries, req)
    component = result.sharded[0]
    assert [unit.unit_id for unit in component.units] == ["last-name-first", "first-name-last"]
    assert [unit.groups[0].offset for unit in component.units] == [0, PAGE]
    assert component.size == result.demand().shard_bytes == 2 * PAGE
    assert result.demand().cold_extra_bytes == 2 * PAGE + 12


def test_component_may_mix_local_remainder_and_sharded_blocks():
    local = Entry("encoder.remainder")
    block = replace(local, name="encoder.block")
    req = request(local.name)
    shard_req = sharded_request(block.name)
    shard_req.units[0].unit_id = "encoder/block"
    req.units += shard_req.units
    req.sharded = shard_req.sharded
    result = layout((local, block), req)
    assert result.shareable
    assert result.local_files[0].tensors[0].name == local.name
    assert result.sharded[0].tensors[0].name == block.name
    assert result.local_files[0].key == "encoder/float32"
    assert result.sharded[0].component == "encoder"
    assert result.demand().shard_bytes == PAGE


def test_thin_component_rejects_replacements_outside_shard_units():
    block = Entry("encoder.block")
    resident = replace(block, name="encoder.resident", replaced_at_finalize=True)
    with pytest.raises(PreflightError):
        layout((block, resident), sharded_request(block.name))


def test_catalog_to_layout_counts_tied_parameters_once():
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(3, 2, bias=False, device="meta", dtype=torch.bfloat16)
    model.encoder.tied_weight = model.encoder.weight
    declare_components(model, (ComponentDecl("encoder", "text_encoder", "encoder"),))
    manifest = expected_manifest(build_catalog(model))
    (weight,) = manifest.entries
    result = build_layout(request(weight.name), manifest)
    (file,) = result.local_files
    (tensor,) = file.tensors
    assert tensor.aliases == weight.aliases and len(tensor.aliases) == 1
    assert file.size == 8 + len(file.header) + 12
    assert result.demand().local_bytes == file.size
    with pytest.raises(PreflightError, match="missing"):
        build_layout(request(tensor.aliases[0]), manifest)


def test_local_header_rejects_reserved_metadata_name():
    with pytest.raises(PreflightError, match="reserved"):
        layout((Entry("__metadata__"),))


@dataclass
class HostPlan:
    """The host request seam required by the actual manager."""

    request: HostRequest

    def host_request(self) -> HostRequest:
        """Return the fixed local-backend tensor request."""
        return self.request


def test_manager_layout_is_single_assignment():
    from tests.diffusion.weight_management.fakes import make_startup_context
    from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
    from vllm_omni.diffusion.weight_management.loader import ExpectedManifest

    manager = HostWeightManagerImpl(make_startup_context())
    req = HostRequest((), {}, 0, 0, True)
    plan = HostPlan(req)
    expected = ExpectedManifest(1, ())
    assert manager.layout(plan, expected).local_files == ()
    with pytest.raises(LifecycleError, match="already computed"):
        manager.layout(plan, expected)
