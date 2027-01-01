# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Anonymous private host mappings with checked write, seal and range lifecycles."""

from __future__ import annotations

import os
import struct
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import torch

from ..errors import AllocationError, FinalizeError, LifecycleError, WriteError
from ..interfaces import storage_span, valid_layout
from ..observability import record_host_mapping
from ..parameter import copy_parameter_metadata
from .layout import HostLayout, LocalFileLayout, TensorLayout, _round_page, pack_local_file
from .sysapi import HostMapping

if TYPE_CHECKING:
    from ..interfaces import HostUnit
    from ..loader import FinalManifest


@dataclass(frozen=True)
class Mapping:
    """Page-aligned private mapping identity and address bounds."""

    mapping_id: str
    address: int
    length: int
    kind: Literal["private", "shared", "shard", "checkpoint"] = "private"
    prefault: Callable[[int, int], None] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class MemoryRange:
    """A sealed Unit's byte interval within one mapping."""

    address: int
    length: int
    mapping: Mapping
    read_only: bool = False


class Storage:
    """Process-local lifecycle shared by private, sharded and composite storage."""

    def __init__(self, layout: HostLayout) -> None:
        if not layout._bound:
            raise LifecycleError("host layout must be bound before allocation")
        self._layout = layout
        self._pid = os.getpid()
        self._phase = "allocated"
        self._views: dict[str, torch.Tensor] = {}
        self._notified: set[str] = set()

    def logical_view(self, tensor_key: str) -> torch.Tensor:
        """Borrow a complete canonical tensor until close, independently of device binding."""
        self._require("sealed", "logical views require sealed storage")
        if any(t.name == tensor_key for c in self._layout.sharded for t in c.tensors):
            raise LifecycleError("thin storage has no complete logical view")
        return self._views[tensor_key].detach()

    def _require(self, phase: str, message: str) -> None:
        if self._phase == "closed" or self._pid != os.getpid():
            raise LifecycleError("host storage is closed or belongs to another process")
        if self._phase != phase:
            raise LifecycleError(message)

    def _require_writable(self) -> None:
        self._require("writing", "host writes require connected unsealed storage")

    def connect_writer(self) -> None:
        """Enter the write phase once."""
        self._require("allocated", "host writer already connected")
        self._connect_writer()
        self._phase = "writing"

    def _connect_writer(self) -> None:
        """Local mappings are ready on allocation. Shared storage establishes its grants here."""

    def view(self, tensor_key: str) -> torch.Tensor:
        """Return a canonical writable view or a no-op meta target."""
        self._require_writable()
        try:
            return self._views[tensor_key]
        except KeyError as error:
            raise WriteError("unknown host tensor", where=tensor_key) from error

    def note_written(self, tensor_key: str) -> None:
        """Record a Loader-verified write."""
        self.view(tensor_key)
        self._notified.add(tensor_key)

    def close(self) -> None:
        """Only the creating process may release backend resources."""
        if self._phase == "closed":
            return
        self._phase = "closed"
        if self._pid == os.getpid():
            self._views.clear()
            self._notified.clear()
            self._release()

    def _release(self) -> None:
        raise NotImplementedError


def release_mapping(mapping: HostMapping | None) -> None:
    """Live exporters retain the mapping until their last tensor is released."""
    if mapping is not None:
        try:
            mapping.close()
        except BufferError:
            pass


def write_header(file: LocalFileLayout, mapping: HostMapping) -> None:
    """Write the length-prefixed canonical header."""
    mapping[:8] = struct.pack("<Q", len(file.header))
    mapping[8 : 8 + len(file.header)] = file.header


class PrivateHostStorage(Storage):
    """Own writable CPU weights until runtime drops its last live tensor binding."""

    def __init__(self, layout: HostLayout) -> None:
        super().__init__(layout)
        self._maps: list[HostMapping] = []
        self._ranges: dict[str, MemoryRange] = {}
        try:
            for file in layout.local_files:
                base = HostMapping(-1, _round_page(file.size))
                self._maps.append(base)
                write_header(file, base)
                mapping_views(file, base, "private", self._views, self._ranges)
                del base
        except BaseException as exc:
            self.close()
            if not isinstance(exc, Exception):
                raise
            raise AllocationError("private host mapping allocation failed") from exc

    def sealed_ranges(self) -> dict[str, MemoryRange]:
        """Expose sealed intervals for units spanning private and checkpoint storage."""
        self._require("sealed", "host ranges require sealed storage")
        return self._ranges

    def owned_interval(self, tensor_key: str) -> tuple[int, int] | None:
        """Private storage owns each complete tensor."""
        self.view(tensor_key)
        return None

    def seal(self, final_manifest: FinalManifest) -> None:
        """Verify all final host metadata and live aliases before publishing ranges."""
        self._require_writable()
        validate_host_names(self._layout, final_manifest)
        self._relayout(final_manifest)
        validate_final(self._layout, final_manifest, self._views, self._notified)
        self._phase = "sealed"

    def _relayout(self, manifest: FinalManifest) -> None:
        """Move declared changed-layout replacements into final anonymous storage."""
        old = self._layout.local_tensors
        changed = final_replacements(old.values(), manifest)
        if not changed:
            return
        grouped: dict[str, list[TensorLayout]] = {}
        for name, original in old.items():
            tensor = changed.get(name, original)
            grouped.setdefault(f"{tensor.component}/{str(tensor.dtype).removeprefix('torch.')}", []).append(tensor)
        files = tuple(
            pack_local_file(key, tensors, manifest.digest(tensor.name for tensor in tensors))
            for key, tensors in sorted(grouped.items())
        )
        layout = replace(self._layout, local_files=files)
        if layout.local_mapping_bytes > self._layout.private_relayout_bytes:
            raise FinalizeError("final private mappings exceed admitted bounds")
        validate_replacement_budget(self._layout, changed)
        sources = dict(self._views)
        for name in changed:
            live = manifest.live(name)
            if not live:
                raise FinalizeError("host live references are empty", where=name)
            sources[name] = live[0]
        validate_final(layout, manifest, sources, self._notified)
        object.__setattr__(layout, "_bound", True)
        replacement = PrivateHostStorage(layout)
        try:
            replacement.connect_writer()
            with torch.no_grad():
                for name in old:
                    replacement.view(name).copy_(sources[name])
                    replacement.note_written(name)
                rebind_live((t for file in files for t in file.tensors), manifest, replacement._views)
            self._layout = layout
            self._maps, replacement._maps = replacement._maps, self._maps
            self._views, replacement._views = replacement._views, self._views
            self._ranges, replacement._ranges = replacement._ranges, self._ranges
        finally:
            replacement.close()

    def ranges(self, unit: HostUnit) -> list[MemoryRange]:
        """Return sorted merged Unit extents without crossing mapping boundaries."""
        self._require("sealed", "host ranges require sealed storage")
        return merged_ranges(self._ranges, unit.tensors)

    def _release(self) -> None:
        self._ranges.clear()
        for mapping in self._maps:
            release_mapping(mapping)
        self._maps.clear()


def rebind_live(tensors: Iterable[TensorLayout], manifest: FinalManifest, views: dict[str, torch.Tensor]) -> None:
    """Rebind each live object once, even when multiple aliases refer to it."""
    rebound: set[int] = set()
    for tensor in tensors:
        for name in (tensor.name, *tensor.aliases):
            for obj in manifest.live(name):
                if id(obj) not in rebound:
                    rebind_to_view(obj, views[tensor.name], name)
                    rebound.add(id(obj))


def mapping_views(
    file: LocalFileLayout,
    mapping: HostMapping,
    kind: Literal["private", "shared", "shard"],
    views: dict[str, torch.Tensor],
    ranges: dict[str, MemoryRange] | None = None,
    *,
    read_only: bool = False,
    names: frozenset[str] | None = None,
) -> Mapping:
    """Populate caller-owned views. The caller clears them during rollback."""
    base = view = None
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            base = torch.frombuffer(mapping.buffer, dtype=torch.uint8)
        address = base.data_ptr()
        length = _round_page(len(mapping))
        identity = Mapping(f"{kind}:{file.key}", address, length, kind)
        record_host_mapping(identity)
        for tensor in file.tensors:
            if names is not None and tensor.name not in names:
                continue
            if tensor.nbytes:
                view = base[tensor.offset : tensor.offset + tensor.nbytes].view(tensor.dtype)
                view = view.as_strided(tensor.shape, tensor.stride)
            else:
                view = torch.empty_strided(tensor.shape, tensor.stride, dtype=tensor.dtype)
            views[tensor.name] = view
            if ranges is not None:
                ranges[tensor.name] = MemoryRange(address + tensor.offset, tensor.nbytes, identity, read_only)
        return identity
    finally:
        base = view = None


def validate_final(
    layout: HostLayout, final_manifest: FinalManifest, views: dict[str, torch.Tensor], written: set[str]
) -> None:
    """Check complete writes, final metadata and every canonical/alias binding."""
    declared = layout.local_tensors
    if written != set(declared):
        raise FinalizeError(f"host tensors not fully written: {sorted(set(declared) - written)}")
    validate_bindings(declared, final_manifest, views)


def final_replacements(tensors: Iterable[TensorLayout], manifest: FinalManifest) -> dict[str, TensorLayout]:
    """Resolve declared layout changes before allocating any replacement mappings."""
    entries = {entry.name: entry for entry in manifest.entries}
    changed = {}
    for tensor in tensors:
        entry = entries.get(tensor.name)
        if entry is None:
            raise FinalizeError("host tensor missing from final manifest", where=tensor.name)
        if (entry.shape, entry.dtype, entry.stride) == (tensor.shape, tensor.dtype, tensor.stride):
            continue
        if not tensor.replaced_at_finalize:
            raise FinalizeError("undeclared host finalization replacement", where=tensor.name)
        if not valid_layout(entry.shape, entry.stride):
            raise FinalizeError("invalid final host tensor layout", where=tensor.name)
        changed[tensor.name] = replace(
            tensor,
            shape=entry.shape,
            dtype=entry.dtype,
            stride=entry.stride,
            nbytes=storage_span(entry.shape, entry.dtype, entry.stride),
        )
    return changed


def validate_replacement_budget(layout: HostLayout, changed: dict[str, TensorLayout]) -> None:
    """Each live replacement can occupy a separate allocation."""
    if sum(_round_page(tensor.nbytes) for tensor in changed.values()) > layout.transient_bytes:
        raise FinalizeError("final host replacements exceed admitted transient bytes")


def validate_host_names(layout: HostLayout, final_manifest: FinalManifest) -> None:
    """Check the complete host partition once before any backend publishes bindings."""
    names = set(layout.local_tensors)
    names.update(t.name for t, _ in layout.checkpoint)
    names.update(t.name for component in layout.sharded for t in component.tensors)
    entries = {entry.name: entry for entry in final_manifest.entries}
    if len(entries) != len(final_manifest.entries):
        raise FinalizeError("duplicate final manifest tensor")
    if {entry.name for entry in final_manifest.entries if entry.residency == "host"} != names:
        raise FinalizeError("final host tensor names differ from allocated layout")


def validate_bindings(
    declared: dict[str, TensorLayout], final_manifest: FinalManifest, views: dict[str, torch.Tensor]
) -> None:
    """Check one backend's metadata and canonical/alias live bindings."""
    entries = {entry.name: entry for entry in final_manifest.entries}
    for name, tensor in declared.items():
        entry = entries.get(name)
        if entry is None:
            raise FinalizeError("host tensor missing from final manifest", where=name)
        expected = {
            "component": tensor.component,
            "shape": tensor.shape,
            "dtype": tensor.dtype,
            "stride": tensor.stride,
            "aliases": tensor.aliases,
            "residency": "host",
            "storage_key": name,
        }
        for attribute, value in expected.items():
            if getattr(entry, attribute) != value:
                raise FinalizeError(f"host final {attribute} mismatch", where=name)
        view = views[name]
        for alias in (name, *tensor.aliases):
            live = final_manifest.live(alias)
            if not live:
                raise FinalizeError("host live references are empty", where=alias)
            for obj in live:
                if (
                    obj.is_meta != view.is_meta
                    or obj.device.type != view.device.type
                    or obj.dtype != tensor.dtype
                    or tuple(obj.shape) != tensor.shape
                    or tuple(obj.stride()) != tensor.stride
                    or (not obj.is_meta and obj.data_ptr() != view.data_ptr())
                ):
                    raise FinalizeError("host live binding mismatch", where=alias)


def merged_ranges(by_name: dict[str, MemoryRange], names: Iterable[str]) -> list[MemoryRange]:
    """Merge adjacent Unit extents without crossing mapping or access boundaries."""
    try:
        ranges = sorted((by_name[name] for name in names), key=lambda r: r.address)
    except KeyError as exc:
        raise LifecycleError("Unit contains an unknown host tensor", where=str(exc)) from exc
    merged: list[MemoryRange] = []
    for current in ranges:
        if not current.length:
            continue
        if (
            merged
            and merged[-1].mapping == current.mapping
            and merged[-1].address + merged[-1].length == current.address
        ):
            previous = merged.pop()
            current = MemoryRange(
                previous.address, previous.length + current.length, previous.mapping, previous.read_only
            )
        merged.append(current)
    return merged


def rebind_to_view(obj: torch.Tensor, target: torch.Tensor, name: str) -> None:
    """Swap backing storage while retaining the live object's class and metadata."""
    try:
        if isinstance(obj, torch.nn.Parameter):
            if type(obj) is torch.nn.Parameter:
                replacement = torch.nn.Parameter(target, requires_grad=obj.requires_grad)
            else:
                replacement = obj.__class__.__new__(obj.__class__, target, requires_grad=obj.requires_grad)
                replacement.requires_grad_(obj.requires_grad)
            copy_parameter_metadata(obj, replacement)
        else:
            replacement = target.detach() if type(obj) is torch.Tensor else target.as_subclass(type(obj))
            replacement.requires_grad_(obj.requires_grad)
            replacement.__dict__.update(obj.__dict__)
        torch.utils.swap_tensors(obj, replacement)
    except Exception as error:
        raise FinalizeError("host live object cannot be rebound", where=name) from error
