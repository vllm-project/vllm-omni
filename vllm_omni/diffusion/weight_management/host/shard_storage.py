# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reserve and seal process-local shards with ShardHostStorage.

Page reclamation and final relayout preserve owned intervals; Reader ordering
and device transport remain outside this module.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ..errors import AllocationError, FinalizeError, LifecycleError, WriteError
from ..interfaces import storage_span, valid_layout
from .layout import (
    _PAGE_SIZE,
    HostLayout,
    LocalFileLayout,
    ShardComponentLayout,
    ShardGroupPlacement,
    TensorLayout,
    _round_page,
    place_shard_unit,
)
from .local_storage import Mapping, MemoryRange, Storage, mapping_views, rebind_live, release_mapping, validate_bindings
from .sysapi import HostMapping, SysApi

if TYPE_CHECKING:
    from ..interfaces import HostUnit
    from ..loader import FinalManifest


def _outside_pages(start: int, end: int, group: ShardGroupPlacement) -> list[tuple[int, int]]:
    """Select extent-covering pages without owned bytes in an isolated dtype group."""
    start = start // _PAGE_SIZE * _PAGE_SIZE
    end = _round_page(end)
    if not group.owned_bytes:
        return [(start, end - start)] if end > start else []
    owned_start = group.owned_offset // _PAGE_SIZE * _PAGE_SIZE
    owned_end = _round_page(group.owned_offset + group.owned_bytes)
    return [(a, b - a) for a, b in ((start, min(end, owned_start)), (max(start, owned_end), end)) if b > a]


class ShardHostStorage(Storage):
    """Own anonymous component reservations, views and one global thin pending list."""

    def __init__(self, layout: HostLayout, sysapi: SysApi) -> None:
        """Reserve confirmed shard layouts without touching tensor payload pages."""
        super().__init__(layout)
        self._sysapi = sysapi
        self._components = {component.component: component for component in layout.sharded}
        self._maps: dict[str, HostMapping] = {}
        self._identities: dict[str, Mapping] = {}
        self._tensors: dict[str, TensorLayout] = {}
        self._thin: dict[str, ShardGroupPlacement] = {}
        self._pending: list[tuple[str, int, int]] = []
        self._pending_bytes = 0
        self._threshold = max(
            (u.layout.nbytes for c in layout.sharded if c.cold_start == "thin" for u in c.units), default=0
        )
        views: dict[str, torch.Tensor] = {}
        try:
            for component in layout.sharded:
                mapping = sysapi.reserve(component.size) if component.size else None
                if mapping is not None:
                    self._maps[component.component] = mapping
                if component.cold_start == "thin":
                    for unit in component.units:
                        for group in unit.groups:
                            self._thin.update((t.name, group) for t in group.layout.tensors)
                self._tensors.update((tensor.name, tensor) for tensor in component.tensors)
                views, identity = self._component_views(component, mapping)
                self._views.update(views)
                if identity is not None:
                    self._identities[component.component] = identity
        except BaseException as error:
            views.clear()
            self.close()
            if not isinstance(error, Exception):
                raise
            raise AllocationError("shard reservation allocation failed") from error

    @staticmethod
    def _interval(tensor: TensorLayout, group: ShardGroupPlacement) -> tuple[int, int]:
        """Clip the owned segment to tensor-relative byte offsets."""
        offset = group.owned_offset - tensor.offset
        first = max(0, min(tensor.nbytes, offset))
        return first, max(first, min(tensor.nbytes, offset + group.owned_bytes))

    def _component_views(
        self, component: ShardComponentLayout, mapping: HostMapping | None
    ) -> tuple[dict[str, torch.Tensor], Mapping | None]:
        """Build full strided views, replacing thin wholly outside extents with meta."""
        views: dict[str, torch.Tensor] = {}
        identity = None
        try:
            if mapping is not None:
                file = LocalFileLayout(component.component, b"", component.tensors, component.size)
                identity = mapping_views(file, mapping, "shard", views)
            for tensor in component.tensors:
                if component.cold_start == "thin":
                    first, last = self._interval(tensor, self._thin[tensor.name])
                    if first < last and tensor.name in views:
                        continue
                elif tensor.name in views:
                    continue
                device = "meta" if component.cold_start == "thin" else "cpu"
                views[tensor.name] = torch.empty_strided(tensor.shape, tensor.stride, dtype=tensor.dtype, device=device)
        except BaseException:
            views.clear()
            raise
        return views, identity

    def owned_interval(self, tensor_key: str) -> tuple[int, int] | None:
        """Expose authoritative thin ownership before sealing, including empty intervals."""
        self.view(tensor_key)
        group = self._thin.get(tensor_key)
        return None if group is None else self._interval(self._tensors[tensor_key], group)

    def note_written(self, tensor_key: str) -> None:
        """Queue pages of partially owned thin tensors once, flushing at one Unit."""
        interval = self.owned_interval(tensor_key)
        if interval is None or tensor_key in self._notified:
            return
        self._notified.add(tensor_key)
        first, last = interval
        tensor = self._tensors[tensor_key]
        if 0 < last - first < tensor.nbytes:
            for offset, length in _outside_pages(tensor.offset, tensor.offset + tensor.nbytes, self._thin[tensor_key]):
                self._pending.append((tensor.component, offset, length))
                self._pending_bytes += length
            if self._pending_bytes >= self._threshold:
                self._flush()

    def _flush(self) -> None:
        """Discard queued completed pages before allowing the Loader to continue."""
        try:
            for component, offset, length in self._pending:
                self._sysapi.discard(self._maps[component], offset, length)
        except Exception as error:
            self.close()
            raise WriteError("shard page reclamation failed") from error
        self._pending.clear()
        self._pending_bytes = 0

    @staticmethod
    def _relayout(component: ShardComponentLayout, tensors: tuple[TensorLayout, ...]) -> ShardComponentLayout:
        """Repack final layouts with the same flattening and admission limits as planning."""
        by_name = {tensor.name: tensor for tensor in tensors}
        cursor = 0
        units = []
        placed: list[TensorLayout] = []
        for original in component.units:
            members = [by_name[t.name] for group in original.layout.groups for t in group.tensors]
            unit, tensors_in_unit, cursor = place_shard_unit(
                original.unit_id, members, component.group_size, component.group_index, cursor
            )
            if (
                unit.layout.nbytes > original.layout.nbytes
                or unit.owned_page_bytes > original.owned_page_bytes
                or unit.slot_bytes > original.slot_bytes
            ):
                raise FinalizeError("final shard Unit exceeds admitted bounds", where=original.unit_id)
            placed.extend(tensors_in_unit)
            units.append(unit)
        if cursor > component.size:
            raise FinalizeError("final shard reservation exceeds admitted bounds", component=component.component)
        return replace(component, units=tuple(units), tensors=tuple(placed), size=cursor)

    def _replace_component(
        self, old: ShardComponentLayout, final: ShardComponentLayout, manifest: FinalManifest
    ) -> None:
        """Copy only owned final intervals, then rebind before releasing the old reservation."""
        mapping = self._sysapi.reserve(final.size) if final.size else None
        views: dict[str, torch.Tensor] = {}
        target = source = source_bytes = None
        try:
            views, identity = self._component_views(final, mapping)
            if mapping is not None:
                target = torch.frombuffer(mapping.buffer, dtype=torch.uint8)
                by_name = {t.name: t for t in final.tensors}
                for unit in final.units:
                    for group in unit.groups:
                        for extent in group.layout.tensors:
                            tensor = by_name[extent.name]
                            first, last = self._interval(tensor, group)
                            if first < last:
                                source = manifest.live(tensor.name)[0]
                                source_bytes = source.as_strided((tensor.nbytes // source.element_size(),), (1,))
                                target[tensor.offset + first : tensor.offset + last].copy_(
                                    source_bytes.view(torch.uint8)[first:last]
                                )
                target = source = source_bytes = None
            rebind_live(final.tensors, manifest, views)
            old_mapping = self._maps.pop(old.component, None)
            self._views.update(views)
            if mapping is not None:
                self._maps[final.component] = mapping
            if identity is not None:
                self._identities[final.component] = identity
            else:
                self._identities.pop(final.component, None)
            self._components[final.component] = final
            self._tensors.update((tensor.name, tensor) for tensor in final.tensors)
            if old_mapping is not None:
                self._sysapi.discard(old_mapping, 0, old.size)
                release_mapping(old_mapping)
        except BaseException:
            target = source = source_bytes = None
            views.clear()
            release_mapping(mapping)
            raise

    def seal(self, final_manifest: FinalManifest) -> None:
        """Validate Loader-approved final bindings and retain only owned-covering pages."""
        self._require_writable()
        try:
            entries = {entry.name: entry for entry in final_manifest.entries}
            for component in tuple(self._components.values()):
                final_tensors = []
                changed = False
                for tensor in component.tensors:
                    entry = entries.get(tensor.name)
                    if entry is None:
                        raise FinalizeError("shard tensor missing from final manifest", where=tensor.name)
                    metadata = (entry.shape, entry.dtype, entry.stride)
                    if metadata != (tensor.shape, tensor.dtype, tensor.stride):
                        if component.cold_start != "full_then_trim" or not tensor.replaced_at_finalize:
                            raise FinalizeError("undeclared shard replacement", where=tensor.name)
                        if not valid_layout(entry.shape, entry.stride):
                            raise FinalizeError("invalid final shard shape/stride", where=tensor.name)
                        nbytes = storage_span(entry.shape, entry.dtype, entry.stride)
                        if nbytes > self._layout.transient_bytes:
                            raise FinalizeError(
                                "final shard tensor exceeds admitted transient bytes", where=tensor.name
                            )
                        tensor = replace(
                            tensor, shape=entry.shape, dtype=entry.dtype, stride=entry.stride, nbytes=nbytes
                        )
                        changed = True
                    final_tensors.append(tensor)
                if changed:
                    final = self._relayout(component, tuple(final_tensors))
                    live = {t.name: final_manifest.live(t.name)[0] for t in final.tensors}
                    validate_bindings({t.name: t for t in final.tensors}, final_manifest, live)
                    self._replace_component(component, final, final_manifest)
            validate_bindings(self._tensors, final_manifest, self._views)
            self._flush()
            for component in self._components.values():
                for unit in component.units:
                    for group in unit.groups:
                        for offset, length in _outside_pages(
                            group.offset, group.offset + _round_page(group.layout.padded_bytes), group
                        ):
                            self._sysapi.discard(self._maps[component.component], offset, length)
            self._phase = "sealed"
        except Exception as error:
            self.close()
            if isinstance(error, FinalizeError):
                raise
            raise FinalizeError("shard host sealing failed") from error

    def ranges(self, unit: HostUnit) -> list[MemoryRange]:
        """Expose exactly each planned Unit's owned dtype-group interval in flatten order."""
        self._require("sealed", "host ranges require sealed storage")
        names = tuple(unit.tensors)
        for component in self._components.values():
            for planned in component.units:
                expected = {t.name for group in planned.layout.groups for t in group.tensors}
                if unit.unit_id == planned.unit_id and len(names) == len(expected) and set(names) == expected:
                    identity = self._identities.get(component.component)
                    return [
                        MemoryRange(identity.address + group.owned_offset, group.owned_bytes, identity)
                        for group in planned.groups
                        if identity is not None and group.owned_bytes
                    ]
        raise LifecycleError("Unit differs from planned shard partition")

    def _release(self) -> None:
        self._pending.clear()
        self._pending_bytes = 0
        self._thin.clear()
        self._identities.clear()
        for mapping in self._maps.values():
            release_mapping(mapping)
        self._maps.clear()
