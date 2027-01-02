# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic local and sharded host layouts without storage allocation."""

from __future__ import annotations

import hashlib
import json
import logging
import mmap
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Protocol

import torch

from ..errors import GroupConfirmationError, LifecycleError, PreflightError
from ..interfaces import HostRequest, storage_span, valid_layout
from ..interfaces import HostUnitRequest as HostUnitRequest
from ..interfaces import ShardedComponentRequest as ShardedComponentRequest

if TYPE_CHECKING:
    from ..backing import FileSource, LogicalSlice
    from ..interfaces import AllGatherGroups
    from ..loader import ExpectedManifest

logger = logging.getLogger(__name__)
_PAGE_SIZE = max(4096, mmap.PAGESIZE)


class ShardTensor(Protocol):
    """Metadata required by both host and device shard flattening."""

    @property
    def name(self) -> str:
        """Return the canonical tensor name."""
        ...

    @property
    def dtype(self) -> torch.dtype:
        """Return the final storage dtype."""
        ...

    @property
    def nbytes(self) -> int:
        """Return the storage extent, including strided gaps."""
        ...


@dataclass(frozen=True)
class ShardTensorLayout:
    """One tensor's byte extent relative to its flattened dtype group."""

    name: str
    dtype: torch.dtype
    nbytes: int
    offset: int


@dataclass(frozen=True)
class ShardGroupLayout:
    """One dtype group's element-rounded partition, without backend alignment."""

    dtype: torch.dtype
    tensors: tuple[ShardTensorLayout, ...]
    elements: int
    segment_elements: int
    segment_bytes: int
    padded_bytes: int


@dataclass(frozen=True)
class ShardUnitLayout:
    """Canonical dtype groups and total padded bytes of a repeated-block Unit."""

    groups: tuple[ShardGroupLayout, ...]
    nbytes: int


@dataclass(frozen=True)
class ShardGroupPlacement:
    """A flattened group's page-aligned placement and rank-owned byte interval."""

    layout: ShardGroupLayout
    offset: int
    owned_offset: int
    owned_bytes: int


@dataclass(frozen=True)
class ShardUnitPlacement:
    """One planned Unit's flattened layout and host reservation placements."""

    unit_id: str
    layout: ShardUnitLayout
    groups: tuple[ShardGroupPlacement, ...]

    @property
    def owned_page_bytes(self) -> int:
        """Count whole host pages touched by this rank's nonempty segments."""
        return sum(
            _round_page(g.owned_offset + g.owned_bytes) - g.owned_offset // _PAGE_SIZE * _PAGE_SIZE
            for g in self.groups
            if g.owned_bytes
        )

    @property
    def slot_bytes(self) -> int:
        """Each dtype group starts on a 256-byte device slot boundary."""
        return sum((g.layout.segment_bytes + 255) // 256 * 256 for g in self.groups)


@dataclass(frozen=True)
class ShardComponentLayout:
    """One component's anonymous shard reservation and estimated coordinates."""

    component: str
    group_size: int
    group_index: int
    cold_start: Literal["thin", "full_then_trim"]
    units: tuple[ShardUnitPlacement, ...]
    tensors: tuple[TensorLayout, ...]
    size: int


@dataclass(frozen=True)
class HostDemand:
    """Per-rank committed and transient bytes exchanged before allocation."""

    local_bytes: int
    shard_bytes: int
    cold_extra_bytes: int
    staging_bytes: int
    transient_bytes: int
    file_pages: tuple[tuple[tuple[int, int], int, int], ...] = ()


@dataclass(frozen=True)
class TensorLayout:
    """One canonical tensor extent relative to its component mapping."""

    name: str
    component: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    nbytes: int
    aliases: tuple[str, ...]
    offset: int
    replaced_at_finalize: bool
    logical: LogicalSlice | None = None


@dataclass(frozen=True)
class LocalFileLayout:
    """A component/dtype mapping with a fixed JSON header and exact extents."""

    key: str
    header: bytes
    tensors: tuple[TensorLayout, ...]
    size: int


def pack_local_file(key: str, tensors: Sequence[TensorLayout], digest: str) -> LocalFileLayout:
    """Pack canonical local extents with the same header for initial and final layouts."""
    tensors = sorted(tensors, key=lambda tensor: tensor.name)
    cursor = 0
    header: dict[str, object] = {}
    for tensor in tensors:
        if tensor.name == "__metadata__":
            raise PreflightError("reserved local tensor name", where=tensor.name)
        header[tensor.name] = {
            "dtype": _DTYPES.get(tensor.dtype, str(tensor.dtype).removeprefix("torch.")),
            "shape": tensor.shape,
            "data_offsets": (cursor, cursor + tensor.nbytes),
        }
        cursor += tensor.nbytes
    header["__metadata__"] = {
        "format": "vllm-omni-hwm",
        "version": "1",
        "component": tensors[0].component,
        "dtype": str(tensors[0].dtype),
        "expected_digest": digest,
        "aliases": _json({t.name: t.aliases for t in tensors if t.aliases}).decode(),
        "strides": _json({t.name: t.stride for t in tensors}).decode(),
    }
    raw = _json(header)
    raw += b" " * (-(8 + len(raw)) % max(8, tensors[0].dtype.itemsize))
    cursor = 8 + len(raw)
    packed = []
    for tensor in tensors:
        packed.append(replace(tensor, offset=cursor))
        cursor += tensor.nbytes
    return LocalFileLayout(key, raw, tuple(packed), cursor)


@dataclass(frozen=True)
class HostLayout:
    """Pure layout snapshot, confirmed once before storage allocation."""

    plan_fingerprint: str
    local_files: tuple[LocalFileLayout, ...]
    staging_bytes: int
    transient_bytes: int
    shareable: bool = False
    not_shareable_reason: str | None = "no local content"
    sharded: tuple[ShardComponentLayout, ...] = ()
    checkpoint: tuple[tuple[TensorLayout, FileSource], ...] = ()
    _bound: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def local_tensors(self) -> dict[str, TensorLayout]:
        """Index canonical local tensors in file order without retaining another copy."""
        return {t.name: t for file in self.local_files for t in file.tensors}

    @property
    def local_mapping_bytes(self) -> int:
        """Count each local allocation up to the end of its last page."""
        return sum(_round_page(file.size) for file in self.local_files)

    @property
    def private_relayout_bytes(self) -> int:
        """Reserve a full rebuild plus one page per possible new dtype file."""
        replacements = sum(t.replaced_at_finalize for file in self.local_files for t in file.tensors)
        return self.local_mapping_bytes + replacements * _PAGE_SIZE if replacements else 0

    def demand(self) -> HostDemand:
        """Return picklable capacity terms without reading machine state."""
        shard_bytes = sum(unit.owned_page_bytes for component in self.sharded for unit in component.units)
        thin_units = [unit for component in self.sharded if component.cold_start == "thin" for unit in component.units]
        largest_unit = max((unit.layout.nbytes for unit in thin_units), default=0)
        largest_tensors = sorted(
            (
                _round_page(tensor.nbytes)
                for unit in thin_units
                for group in unit.layout.groups
                for tensor in group.tensors
            ),
            reverse=True,
        )[:2]
        cold_extra = (
            largest_unit
            + sum(largest_tensors)
            + sum(component.size for component in self.sharded if component.cold_start == "full_then_trim")
        )
        return HostDemand(
            sum(file.size for file in self.local_files) if self.shareable else self.local_mapping_bytes,
            shard_bytes,
            cold_extra + self.private_relayout_bytes,
            self.staging_bytes,
            self.transient_bytes,
            tuple(
                (s.stamp.identity, s.start // _PAGE_SIZE * _PAGE_SIZE, _round_page(s.start + s.extent(t.dtype)))
                for t, s in self.checkpoint
            ),
        )

    def bind_groups(self, groups: AllGatherGroups) -> None:
        """Validate actual group metadata against every estimated shard coordinate."""
        if self._bound:
            raise LifecycleError("host layout groups already bound")
        for component in self.sharded:
            local = [group for group in groups.get(component.component, ()) if group.group is not None]
            if len(local) != 1 or local[0].component != component.component:
                raise GroupConfirmationError(
                    f"{component.component}: expected one local shard group", component=component.component
                )
            actual_size = torch.distributed.get_world_size(local[0].group)
            actual_index = torch.distributed.get_rank(local[0].group)
            if (actual_size, actual_index) != (component.group_size, component.group_index):
                raise GroupConfirmationError(
                    f"{component.component}: estimated shard coordinates "
                    f"N={component.group_size}, r={component.group_index}; "
                    f"actual N={actual_size}, r={actual_index}",
                    component=component.component,
                )
        object.__setattr__(self, "_bound", True)


_DTYPES = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.bool: "BOOL",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def _json(value: object) -> bytes:
    """Encode canonical layout metadata independent of insertion order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _round_page(size: int) -> int:
    """Round a byte count to the backend's host page boundary."""
    return (size + _PAGE_SIZE - 1) // _PAGE_SIZE * _PAGE_SIZE


def flatten_shard_unit(tensors: Sequence[ShardTensor], group_size: int) -> ShardUnitLayout:
    """Pack canonical dtype groups and element-rounded shards without alignment."""
    if type(group_size) is not int or group_size < 1:
        raise PreflightError("shard group size must be positive")
    grouped: dict[torch.dtype, list[ShardTensor]] = {}
    names: set[str] = set()
    for tensor in tensors:
        if tensor.name in names:
            raise PreflightError("duplicate shard tensor", where=tensor.name)
        names.add(tensor.name)
        if tensor.nbytes < 0 or tensor.nbytes % tensor.dtype.itemsize:
            raise PreflightError("invalid shard storage extent", where=tensor.name)
        grouped.setdefault(tensor.dtype, []).append(tensor)
    groups = []
    for dtype, members in sorted(grouped.items(), key=lambda item: str(item[0])):
        cursor = 0
        packed = []
        for tensor in sorted(members, key=lambda tensor: tensor.name):
            packed.append(ShardTensorLayout(tensor.name, dtype, tensor.nbytes, cursor))
            cursor += tensor.nbytes
        elements = cursor // dtype.itemsize
        segment_elements = (elements + group_size - 1) // group_size
        segment_bytes = segment_elements * dtype.itemsize
        groups.append(
            ShardGroupLayout(
                dtype, tuple(packed), elements, segment_elements, segment_bytes, group_size * segment_bytes
            )
        )
    return ShardUnitLayout(tuple(groups), sum(group.padded_bytes for group in groups))


def place_shard_unit(
    unit_id: str, members: Sequence[TensorLayout], group_size: int, group_index: int, cursor: int
) -> tuple[ShardUnitPlacement, list[TensorLayout], int]:
    """Place one Unit at the next page boundary for planning or final repacking."""
    flat = flatten_shard_unit(members, group_size)
    by_name = {t.name: t for t in members}
    groups = []
    placed: list[TensorLayout] = []
    for group in flat.groups:
        owned = cursor + group_index * group.segment_bytes
        groups.append(ShardGroupPlacement(group, cursor, owned, group.segment_bytes))
        placed.extend(replace(by_name[t.name], offset=cursor + t.offset) for t in group.tensors)
        cursor += _round_page(group.padded_bytes)
    return ShardUnitPlacement(unit_id, flat, tuple(groups)), placed, cursor


def build_layout(request: HostRequest, expected: ExpectedManifest) -> HostLayout:
    """Validate host requests and fix local headers, shard reservations and demand."""
    if request.staging_bytes < 0 or request.transient_bytes < 0:
        raise PreflightError("host demand cannot be negative")
    entries = {entry.name: entry for entry in expected.entries}
    if len(entries) != len(expected.entries):
        raise PreflightError("duplicate expected manifest tensor")
    aliases: set[str] = set(entries)
    for entry in expected.entries:
        for alias in entry.aliases:
            if alias in aliases:
                raise PreflightError("duplicate manifest alias", where=alias)
            aliases.add(alias)
    grouped: dict[str, list[TensorLayout]] = {}
    sources = dict(getattr(expected, "file_sources", {}))
    checkpoint = []
    if sources and any(sources.keys() & set(group.tensors) for group in expected.write_groups):
        raise PreflightError("checkpoint views require independent writes")
    shard_units: dict[str, list[tuple[str, tuple[TensorLayout, ...]]]] = {}
    unit_ids: set[str] = set()
    selected: set[str] = set()
    for unit in request.units:
        if unit.unit_id in unit_ids:
            raise PreflightError("duplicate host Unit", where=unit.unit_id)
        unit_ids.add(unit.unit_id)
        if unit.backend not in ("local", "sharded"):
            raise PreflightError("unknown host backend", where=unit.unit_id)
        if unit.backend == "sharded" and unit.component not in request.sharded:
            raise PreflightError("inconsistent sharded component request", component=unit.component)
        unit_tensors = []
        for name in unit.tensors:
            if name in selected or name not in entries:
                raise PreflightError("missing or multiply requested host tensor", where=name)
            selected.add(name)
            entry = entries[name]
            if entry.component != unit.component:
                raise PreflightError("host Unit component mismatch", where=name)
            if not valid_layout(entry.shape, entry.stride):
                raise PreflightError("invalid host shape/stride", where=name)
            if entry.nbytes != storage_span(entry.shape, entry.dtype, entry.stride):
                raise PreflightError("invalid host storage extent", where=name)
            key = f"{entry.component}/{str(entry.dtype).removeprefix('torch.')}"
            tensor = TensorLayout(
                entry.name,
                entry.component,
                entry.shape,
                entry.dtype,
                entry.stride,
                entry.nbytes,
                entry.aliases,
                0,
                entry.replaced_at_finalize,
            )
            if name in sources:
                source = sources.pop(name)
                if tensor.replaced_at_finalize:
                    raise PreflightError("incompatible checkpoint view", where=name)
                source.validate(name, tensor.dtype, tensor.nbytes)
                checkpoint.append((replace(tensor, offset=source.offset, logical=source.logical), source))
            elif unit.backend == "local":
                grouped.setdefault(key, []).append(tensor)
            else:
                unit_tensors.append(tensor)
        if unit.backend == "sharded":
            units = shard_units.setdefault(unit.component, [])
            if len(unit_tensors) == len(unit.tensors):
                units.append((unit.unit_id, tuple(unit_tensors)))
            elif unit_tensors or request.sharded[unit.component].cold_start != "thin":
                raise PreflightError("inconsistent checkpoint-backed shard unit", where=unit.unit_id)
    if sources:
        raise PreflightError("unknown checkpoint-backed host tensors", where=", ".join(sorted(sources)))
    files = []
    fingerprint = []
    for key, tensors in sorted(grouped.items()):
        file = pack_local_file(key, tensors, expected.digest(t.name for t in tensors))
        files.append(file)
        fingerprint.append(
            (
                key,
                len(file.header),
                file.size - 8 - len(file.header),
                [(t.name, t.shape, str(t.dtype), t.stride, t.offset, t.nbytes, t.aliases) for t in file.tensors],
            )
        )
    shards = []
    for component, spec in sorted(request.sharded.items()):
        if (
            component not in shard_units
            or spec.component != component
            or type(spec.group_size) is not int
            or type(spec.group_index) is not int
            or spec.group_size < 1
            or not 0 <= spec.group_index < spec.group_size
            or spec.cold_start not in ("thin", "full_then_trim")
        ):
            raise PreflightError("invalid sharded component request", component=component)
        if spec.cold_start == "thin" and any(
            entry.replaced_at_finalize for entry in expected.entries if entry.component == component
        ):
            raise PreflightError("thin shards cannot contain finalization replacements", component=component)
        if not shard_units[component]:
            continue
        cursor = 0
        placed_units = []
        placed_tensors: list[TensorLayout] = []
        for unit_id, members in shard_units[component]:
            placement, placed, cursor = place_shard_unit(unit_id, members, spec.group_size, spec.group_index, cursor)
            placed_units.append(placement)
            placed_tensors.extend(placed)
        shards.append(
            ShardComponentLayout(
                component,
                spec.group_size,
                spec.group_index,
                spec.cold_start,
                tuple(placed_units),
                tuple(sorted(placed_tensors, key=lambda tensor: tensor.name)),
                cursor,
            )
        )
    reason = None
    if not files:
        reason = "no local content"
    elif not request.shapes_final:
        reason = "local shapes are not final"
    elif any(entry.replaced_at_finalize for entry in expected.entries):
        reason = "manifest contains finalization replacement entries"
    elif any(tensor.dtype not in _DTYPES for file in files for tensor in file.tensors):
        reason = "local dtype has no safetensors mapping"
    if files and reason is not None:
        logger.warning("Local host layout uses private storage: %s", reason)
    digest = hashlib.blake2b(_json(fingerprint), digest_size=16).hexdigest() if files else ""
    if files and reason is not None:
        digest += "/private"
    fallback_staging_bytes = 2 * 256 * 1024**2
    staging = max(request.staging_bytes, fallback_staging_bytes) if request.units else 0
    replacements = sum(_round_page(entries[name].nbytes) for name in selected if entries[name].replaced_at_finalize)
    transient = max(request.transient_bytes, replacements, max((entries[name].nbytes for name in selected), default=0))
    return HostLayout(
        digest, tuple(files), staging, transient, reason is None, reason, tuple(shards), tuple(checkpoint)
    )
