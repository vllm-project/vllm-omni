# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed Unit records, ring resources and bounded host copies owned by UnitTransfer."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import mmap
import weakref
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from vllm_omni.platforms import current_omni_platform

from ..errors import CommitError, LifecycleError, RuntimeFault
from ..interfaces import StartupContext
from ..parameter import copy_parameter_metadata
from ..startup import ResourceKind, ResourceLedger, fail_weight_runtime
from .layout import plan_rings, service_use_bytes
from .plan import (
    PlacementPlan,
    Transport,
    Trigger,
    Unit,
    UnitKind,
    unit_layout,
)
from .registration import validate_ranges

if TYPE_CHECKING:
    from ..components import TensorDecl
    from ..host.local_storage import MemoryRange

logger = logging.getLogger(__name__)


def complete(
    actions: Iterable[Callable[[], None]],
    on_error: Callable[[str], None] | None = None,
    *,
    log_secondary: logging.Logger | None = None,
) -> None:
    """Finish independent cleanup actions, giving interruptions precedence."""
    failures = []
    for action in actions:
        try:
            action()
        except BaseException as exc:
            failures.append(exc)
            if on_error is not None:
                on_error(str(exc))
    if failures:
        first = next((exc for exc in failures if not isinstance(exc, Exception)), failures[0])
        if log_secondary is not None:
            for failure in failures:
                if failure is not first:
                    log_secondary.error("module release failed: %s", failure, exc_info=failure)
        raise first


@dataclass
class _Stage:
    """One reusable CPU chunk and the completion event protecting its contents."""

    buffer: torch.Tensor | None = None
    event: torch.Event | None = None

    def wait(self) -> None:
        """Wait before CPU overwrite and release the completed event reference."""
        event, self.event = self.event, None
        try:
            if event is not None:
                event.synchronize()
        finally:
            event = None

    def close(self) -> None:
        """Drain the chunk before dropping its pinned allocation, even on failure."""
        try:
            self.wait()
        finally:
            self.buffer = None


@dataclass
class _Binding:
    """Stable canonical/alias tensor objects and their empty placeholder."""

    targets: tuple[torch.Tensor, ...]
    placeholder: torch.Tensor

    def empty(self) -> None:
        """Detach every live alias from device or host storage without replacement."""
        for target in self.targets:
            if target.is_meta:
                if isinstance(target, torch.nn.Parameter):
                    replacement = target.__class__.__new__(
                        target.__class__, self.placeholder, requires_grad=target.requires_grad
                    )
                    copy_parameter_metadata(target, replacement)
                else:
                    replacement = self.placeholder.detach().requires_grad_(target.requires_grad)
                    replacement.__dict__.update(target.__dict__)
                torch.utils.swap_tensors(target, replacement)
            else:
                target.data = self.placeholder

    def close(self) -> None:
        """Detach live aliases before dropping this Unit's final host view."""
        try:
            self.empty()
        finally:
            self.targets = ()


@dataclass(frozen=True)
class ShardGroup:
    """One flattened dtype group's offsets in assembled weights and shard slots."""

    dtype: torch.dtype
    segment_bytes: int
    assembled_offset: int
    padded_bytes: int
    slot_offset: int


@dataclass
class RingResources:
    """One Transport's fixed backing, copy stream and two position event pairs."""

    buffer: torch.Tensor | None = None
    copy_stream: torch.Stream | None = None
    ready: tuple[torch.Event, ...] = ()
    done: tuple[torch.Event, ...] = ()


@dataclass
class ShardSlot:
    """One fixed shard input protected by H2D and assembly completion events."""

    buffer: torch.Tensor | None = None
    h2d: torch.Event | None = None
    assembled: torch.Event | None = None
    used: bool = False


@dataclass
class UnitRecord:
    """Final Unit layout, sources and fixed or use-triggered device views.

    Positions and assembled views follow HEAD/TAIL order; shard views follow slot
    order. Sources follow final layout for rank-local Units and positive dtype
    groups for AllGather. Sources remain owned until placeholder cleanup.
    """

    unit: Unit
    layout: tuple[tuple[TensorDecl, int], ...]
    buffer: torch.Tensor | None = None
    upload_ready: torch.Event | None = None
    views: dict[str, torch.Tensor] = field(default_factory=dict)
    positions: tuple[dict[str, torch.Tensor], ...] = ()
    groups: tuple[ShardGroup, ...] = ()
    sources: tuple[torch.Tensor, ...] = ()
    spans: list[tuple[torch.Tensor, int]] = field(default_factory=list)
    copy_bytes: int = 0
    padding: list[tuple[int, int]] = field(default_factory=list)
    shard_views: tuple[tuple[torch.Tensor, ...], ...] = ()
    assembled_views: tuple[tuple[torch.Tensor, ...], ...] = ()
    order: torch.Tensor | None = None

    def typed_views(self, buffer: torch.Tensor, start: int = 0) -> dict[str, torch.Tensor]:
        """Interpret a ring position or use allocation with the final tensor strides."""
        try:
            return {
                extent.name: buffer.narrow(0, start + offset, extent.nbytes)
                .view(extent.dtype)
                .as_strided(extent.shape, extent.stride)
                for extent, offset in self.layout
            }
        finally:
            del buffer

    def prepare_mapped_shard(self, live: Callable[[str], tuple[torch.Tensor, ...]], rank: int) -> None:
        """Intersect the canonical assembled layout with this rank's per-dtype slots."""
        groups = {group.dtype: group for group in self.groups}
        filled = dict.fromkeys(groups, 0)
        pieces = []
        segments = []
        for extent, offset in self.layout:
            group = groups[extent.dtype]
            start = group.assembled_offset + rank * group.segment_bytes
            left = max(start, offset)
            right = min(start + group.segment_bytes, offset + extent.nbytes)
            if left < right:
                tensor = live(extent.name)[0].detach()
                flat = tensor.as_strided((extent.nbytes // extent.dtype.itemsize,), (1,)).view(torch.uint8)
                pieces.append(flat.narrow(0, left - offset, right - left))
                segments.append((right - left, group.slot_offset + left - start))
                filled[group.dtype] += right - left
        self.sources = tuple(pieces)
        self.prepare_spans(segments)
        for group in self.groups:
            size = filled[group.dtype]
            if size < group.segment_bytes:
                self.padding.append((group.slot_offset + size, group.segment_bytes - size))
                self.copy_bytes = max(self.copy_bytes, group.slot_offset + group.segment_bytes)

    def prepare_spans(self, segments: list[tuple[int, int]] | None = None) -> None:
        """Merge only physically adjacent ranges with contiguous destination offsets."""
        if self.unit.transport is Transport.RANK_LOCAL:
            segments = [(extent.nbytes, offset) for extent, offset in self.layout]
        elif segments is None:
            segments = [(g.segment_bytes, g.slot_offset) for g in self.groups if g.segment_bytes]
        if len(self.sources) != len(segments):
            raise CommitError("Unit source count differs from final layout", where=self.unit.unit_id)
        for source, (size, offset) in zip(self.sources, segments):
            if not size:
                continue
            self.copy_bytes = offset + size
            raw = source.as_strided((size // source.dtype.itemsize,), (1,)).view(torch.uint8)
            if self.spans:
                previous, start = self.spans[-1]
                if (
                    start + previous.numel() == offset
                    and previous.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
                    and previous.data_ptr() + previous.numel() == raw.data_ptr()
                ):
                    self.spans[-1] = (previous.as_strided((offset + size - start,), (1,)), start)
                    continue
            self.spans.append((raw, offset))

    def split_at_registrations(self, ends: tuple[int, ...]) -> None:
        """A CUDA copy must stay inside one registration, even on contiguous pages."""
        spans = []
        for raw, offset in self.spans:
            address = raw.data_ptr()
            start = 0
            for index in range(bisect_right(ends, address), len(ends)):
                stop = ends[index] - address
                if stop >= raw.numel():
                    break
                spans.append((raw[start:stop], offset + start))
                start = stop
            spans.append((raw[start:] if start else raw, offset + start))
        self.spans = spans

    def release_sources(self) -> None:
        """Drop all host views before HWM unmaps their backing storage."""
        self.spans.clear()
        self.sources = ()

    def close(self) -> None:
        """Release retained typed views before their backing allocation."""
        self.upload_ready = None
        self.views.clear()
        self.positions = ()
        self.shard_views = ()
        self.assembled_views = ()
        self.buffer = None
        self.order = None


class UnitTransfer:
    """Own fixed ring/shard resources and shared staging without host writeback."""

    def __init__(
        self,
        ctx: StartupContext,
        plan: PlacementPlan,
        *,
        ledger: ResourceLedger,
    ) -> None:
        """Create the resource owner; ordered preparation phases acquire allocations."""
        self._ctx = ctx
        self._plan = plan
        self._ledger = ledger
        self._closed = False
        self._registered_units: frozenset[str] | None = None
        self._position = 0
        self._staging: list[_Stage] = []
        self._bindings: dict[str, _Binding] = {}
        self._units: dict[str, UnitRecord] = {}
        self._rings: dict[Transport, RingResources] = {}
        self._ring_buffer: torch.Tensor | None = None
        streaming = {u.component for u in plan.units.values() if u.trigger is Trigger.RING}
        self.ring_borrowers = {
            u.unit_id
            for u in plan.units.values()
            if streaming
            and u.kind is UnitKind.MODULE
            and plan.components[u.component].role == "vae"
            and streaming <= plan.yielders[u.unit_id]
        }
        self.shard_slots: list[ShardSlot] = []
        self.order_receives: dict[str, torch.Tensor] = {}
        self.assembly_stream: torch.Stream | None = None
        self._placeholders: dict[torch.dtype, torch.Tensor] = {}
        self._device_tensors: list[weakref.ReferenceType[torch.Tensor]] = []
        self.collective_count = 0
        self.unsafe_assembly = False
        self._last_assembly: torch.Event | None = None
        self._shard_position = 0
        self._ledger.register(self, ResourceKind.INFLIGHT, self.drain)
        self._ledger.register(self._rings, ResourceKind.DEVICE, self._release_fixed)
        self._ledger.register(self._units, ResourceKind.PLACEHOLDER, self._clear)

    def memory_resources(self) -> tuple[int, dict[str, int]]:
        """Return fixed allocation sizes without entering execution or synchronizing."""

        def size(tensor: torch.Tensor | None) -> int:
            return 0 if tensor is None else tensor.numel() * tensor.element_size()

        def ring_size(transport: Transport) -> int:
            ring = self._rings.get(transport)
            return size(ring.buffer) if ring is not None else 0

        return sum(size(stage.buffer) for stage in self._staging), {
            "ring_rank_local": ring_size(Transport.RANK_LOCAL),
            "ring_allgather": ring_size(Transport.ALLGATHER),
            "shard": sum(size(slot.buffer) for slot in self.shard_slots),
        }

    def prepare_fixed(self) -> None:
        """Acquire present Transport rings, shard slots and order receives in slots()."""
        ctx, plan = self._ctx, self._plan
        sharded = [unit for unit in plan.units.values() if unit.transport is Transport.ALLGATHER]
        if not plan.rings and not sharded:
            return
        with torch.inference_mode(False), torch.enable_grad(), ctx.memory_pools.slots():
            if self.ring_borrowers:
                self._ring_buffer = self._allocate(plan.device_demand.ring_bytes)
                offset = 0
                for transport, ring in plan.rings.items():
                    self._rings[transport] = RingResources(
                        buffer=self._ring_buffer.narrow(0, offset, ring.buffer_bytes)
                    )
                    offset += ring.buffer_bytes
            else:
                for transport, ring in plan.rings.items():
                    self._rings[transport] = RingResources(buffer=self._allocate(ring.buffer_bytes))
            if sharded:
                shard_size = max(self._layout(unit)[2] for unit in sharded)
                for _ in range(2):
                    self.shard_slots.append(ShardSlot(buffer=self._allocate(shard_size)))
                for component in plan.components.values():
                    if component.group_size is not None:
                        self.order_receives[component.name] = torch.empty(
                            component.group_size, dtype=torch.int64, device=ctx.device
                        )

    def prepare_copies(self, *, staging: bool) -> None:
        """Create streams/events and planned staging after overlays are allocated."""
        self._require_live()
        platform = current_omni_platform
        for resources in self._rings.values():
            resources.copy_stream = platform.Stream()
            resources.ready = (platform.Event(), platform.Event())
            resources.done = (platform.Event(), platform.Event())
        if self.shard_slots:
            self.assembly_stream = platform.Stream()
            if Transport.ALLGATHER not in self._rings:
                self._rings[Transport.ALLGATHER] = RingResources(copy_stream=platform.Stream())
            for slot in self.shard_slots:
                slot.h2d = platform.Event()
                slot.assembled = platform.Event()
        if staging:
            self.ensure_staging()

    def prepare_views(self) -> None:
        """Build typed views after moving unsourced buffers, keeping version counters enabled."""
        self._require_live()
        ctx, plan = self._ctx, self._plan
        with torch.inference_mode(False), torch.enable_grad():
            for unit in plan.units.values():
                layout, size, _, groups = self._layout(unit)
                if size != unit.device_bytes:
                    raise LifecycleError("Unit layout differs from its admitted allocation", where=unit.unit_id)
                state = UnitRecord(unit, layout, groups=groups)
                self._units[unit.unit_id] = state
                self._ledger.register(state, ResourceKind.DEVICE, state.close)
                self._views(state)
            if not self.shard_slots:
                return
            identities: dict[int, str] = {}
            with ctx.memory_pools.weights():
                for key, state in self._units.items():
                    if state.unit.transport is not Transport.ALLGATHER:
                        continue
                    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
                    identity = int.from_bytes(digest, "little", signed=True)
                    if identity in identities:
                        raise LifecycleError(
                            f"AllGather Unit identity collision with {identities[identity]}", where=key
                        )
                    identities[identity] = key
                    state.order = torch.tensor([identity], dtype=torch.int64, device=ctx.device)

    def track_device_tensors(self, tensors: Iterable[torch.Tensor]) -> None:
        """Observe permanent bindings without retaining model graphs or host mappings."""
        self._device_tensors.extend(weakref.ref(tensor) for tensor in tensors)

    def quarantine(self, reason: str) -> None:
        """Keep every possible device target before ledger callbacks detach its views."""
        if self.unsafe_assembly:
            return
        self.unsafe_assembly = True
        tensors = [tensor for ref in self._device_tensors if (tensor := ref()) is not None]
        tensors.extend(value for resources in self._rings.values() if (value := resources.buffer) is not None)
        tensors.extend(value for slot in self.shard_slots if (value := slot.buffer) is not None)
        tensors.extend(self.order_receives.values())
        tensors.extend(
            value for state in self._units.values() for value in (state.buffer, state.order) if value is not None
        )
        owners: list[object] = [tensor.untyped_storage() for tensor in tensors if tensor.device == self._ctx.device]
        owners.append(self._ctx.memory_pools)
        owners.extend(getattr(self._ctx.memory_pools, "_native_pool_owners", ()))
        for resources in self._rings.values():
            owners.extend((resources.copy_stream, *resources.ready, *resources.done))
        for slot in self.shard_slots:
            owners.extend((slot.h2d, slot.assembled))
        owners.extend((self.assembly_stream, self._last_assembly))
        owners.extend(
            self._plan.group(name) for name, item in self._plan.components.items() if item.group_size is not None
        )
        fail_weight_runtime(reason, tuple(owners))

    def prepare_failure(self, reason: str) -> None:
        """Classify incomplete assembly without waiting on a potentially stuck collective."""
        if self.collective_count and not self.unsafe_assembly:
            try:
                complete = self._last_assembly is not None and self._last_assembly.query()
            except BaseException:
                self.quarantine(reason)
                raise
            if not complete:
                self.quarantine(reason)

    def finish_assembly(self) -> None:
        """Surface asynchronous collective assertions before an execution returns outputs."""
        if self._last_assembly is not None:
            self._wait_assembly(self._last_assembly)

    def _wait_assembly(self, event: torch.Event) -> None:
        """Retain collective targets if synchronization fails."""
        try:
            event.synchronize()
        except BaseException as exc:
            self.quarantine(str(exc))
            raise

    def gather_into(self, unit_id: str, position: int, *, wait_done: bool) -> None:
        """Assemble one Unit from alternating H2D slots on the ordered assembly stream."""
        state = self.record(unit_id)
        resources = self._rings[Transport.ALLGATHER]
        stream = self.assembly_stream
        assert stream is not None and resources.copy_stream is not None and state.order is not None
        slot_index = self._shard_position
        slot = self.shard_slots[slot_index]
        assert slot.buffer is not None and slot.h2d is not None and slot.assembled is not None
        if slot.used:
            self._wait_assembly(slot.assembled)
        self._shard_position = 1 - slot_index
        self.copy_into(unit_id, slot.buffer, stream=resources.copy_stream)
        slot.h2d.record(resources.copy_stream)
        group = self._plan.group(state.unit.component)
        receive = self.order_receives[state.unit.component]
        try:
            with current_omni_platform.stream(stream):
                self.collective_count += 1
                self._last_assembly = None
                torch.distributed.all_gather_into_tensor(receive, state.order, group=group)
                torch._assert_async((receive == state.order).all(), "AllGather Unit order mismatch")
                stream.wait_event(slot.h2d)
                if wait_done:
                    stream.wait_event(resources.done[position])
                for source, destination in zip(state.shard_views[slot_index], state.assembled_views[position]):
                    if source.numel():
                        torch.distributed.all_gather_into_tensor(destination, source, group=group)
                resources.ready[position].record(stream)
                slot.assembled.record(stream)
                self._last_assembly = slot.assembled
                slot.used = True
        except BaseException as exc:
            if self._last_assembly is None and self.collective_count:
                self.quarantine(str(exc))
            raise

    def _allocate(self, size: int) -> torch.Tensor:
        """Allocate a fixed slot owned by the device pool."""
        return torch.empty(size, dtype=torch.uint8, device=self._ctx.device)

    def _release_fixed(self) -> None:
        """Release the fixed pool, including any partially prepared stream or event sets."""
        for ring in self._rings.values():
            ring.buffer = ring.copy_stream = None
            ring.ready = ring.done = ()
        for slot in self.shard_slots:
            slot.buffer = slot.h2d = slot.assembled = None
        self._rings.clear()
        self._ring_buffer = None
        self.shard_slots.clear()
        self.order_receives.clear()
        self.assembly_stream = None
        self._last_assembly = None

    def _layout(
        self, unit: Unit, tensors: Mapping[str, TensorDecl] | None = None
    ) -> tuple[tuple[tuple[TensorDecl, int], ...], int, int, tuple[ShardGroup, ...]]:
        """Build one rank-local or shared flattened AllGather layout from metadata."""
        source = self._plan._tensors if tensors is None else tensors
        members = [source[name] for name in unit.tensors]
        if unit.transport is Transport.RANK_LOCAL:
            layout, size = unit_layout(members, kind=unit.kind)
            return layout, size, 0, ()
        from ..host.layout import flatten_shard_unit

        component = self._plan.components[unit.component]
        assert component.group_size is not None
        flat = flatten_shard_unit(members, component.group_size)
        assembled = slot = 0
        result: list[tuple[TensorDecl, int]] = []
        groups = []
        for group in flat.groups:
            groups.append(ShardGroup(group.dtype, group.segment_bytes, assembled, group.padded_bytes, slot))
            result.extend((source[tensor.name], assembled + tensor.offset) for tensor in group.tensors)
            assembled += (group.padded_bytes + 255) // 256 * 256
            slot += (group.segment_bytes + 255) // 256 * 256
        return tuple(result), assembled, slot, tuple(groups)

    def _views(self, state: UnitRecord) -> None:
        """Build both ring positions without allocating per-Unit device storage."""
        for extent, _ in state.layout:
            if extent.dtype not in self._placeholders:
                self._placeholders[extent.dtype] = torch.empty(0, dtype=extent.dtype, device=self._ctx.device)
        state.shard_views = tuple(
            tuple(slot.buffer.narrow(0, group.slot_offset, group.segment_bytes) for group in state.groups)
            for slot in self.shard_slots
            if state.groups and slot.buffer is not None
        )
        if state.unit.trigger is not Trigger.RING:
            return
        buffer = self._rings[state.unit.transport].buffer
        assert buffer is not None
        starts = (0, buffer.numel() - state.unit.device_bytes)
        state.assembled_views = tuple(
            tuple(buffer.narrow(0, start + group.assembled_offset, group.padded_bytes) for group in state.groups)
            for start in starts
            if state.groups
        )
        state.positions = tuple(state.typed_views(buffer, start) for start in starts)

    def rebuild(self, tensors: Mapping[str, TensorDecl]) -> None:
        """Check final demand before rebuilding views at the admitted addresses."""
        layouts = {key: self._layout(state.unit, tensors) for key, state in self._units.items()}
        units = {
            key: replace(
                state.unit,
                device_bytes=layouts[key][1],
                tensors=tuple(extent.name for extent, _ in layouts[key][0]),
                nbytes=sum(extent.nbytes for extent, _ in layouts[key][0]),
            )
            for key, state in self._units.items()
        }
        rings = plan_rings(units, {key: value[2] for key, value in layouts.items()})
        for transport, ring in rings.items():
            if ring.buffer_bytes > self._plan.rings[transport].buffer_bytes:
                raise CommitError("final ring demand exceeds admission", where=transport.value)
        slot = self.shard_slots[0].buffer if self.shard_slots else None
        if max((value[2] for value in layouts.values()), default=0) > (0 if slot is None else slot.numel()):
            raise CommitError("final shard-slot demand exceeds admission")
        if service_use_bytes(units, self._plan.components) > self._plan.device_demand.service_use_bytes:
            raise CommitError("final use demand exceeds admission")
        with torch.inference_mode(False), torch.enable_grad():
            for key, state in self._units.items():
                state.unit = units[key]
                state.layout, _, _, state.groups = layouts[key]
                self._views(state)

    def ring(self, transport: Transport) -> RingResources:
        """Return the owned Transport resources, raising LifecycleError after close."""
        self._require_live()
        return self._rings[transport]

    def mapped_shard_source(
        self, key: str, live: Callable[[str], tuple[torch.Tensor, ...]]
    ) -> tuple[tuple[int, int], ...]:
        """Retain only mapped shard fragments and report their exact host addresses."""
        state = self._units[key]
        rank = self._plan.components[state.unit.component].group_index
        assert rank is not None
        state.prepare_mapped_shard(live, rank)
        return tuple((raw.data_ptr(), raw.numel()) for raw, _ in state.spans)

    def shard_sources(self, ranges: Mapping[str, Sequence[MemoryRange]]) -> dict[str, tuple[torch.Tensor, ...]]:
        """Validate flattened segment bounds before constructing zero-copy byte views."""
        sources = {}
        for key, spans in ranges.items():
            state = self._units[key]
            if state.unit.transport is not Transport.ALLGATHER:
                continue
            positive = [group for group in state.groups if group.segment_bytes]
            if len(spans) != len(positive):
                raise CommitError("AllGather source count differs from dtype groups", where=key)
            if any(span.length != group.segment_bytes for span, group in zip(spans, positive)):
                raise CommitError("AllGather source length differs from flattened segment", where=key)
            if list(spans) != sorted(spans, key=lambda span: span.address):
                raise CommitError("AllGather source ranges are not in flatten order", where=key)
            validate_ranges({key: spans}, {key: [(span.address, span.length) for span in spans]})
            sources[key] = tuple(
                torch.frombuffer((ctypes.c_ubyte * span.length).from_address(span.address), dtype=torch.uint8)
                for span in spans
            )
        return sources

    def ensure_staging(self) -> None:
        """Allocate two bounded buffers once; partial failure remains ledger-owned."""
        self._require_live()
        if self._staging:
            return
        for _ in range(2):
            stage = _Stage()
            self._staging.append(stage)
            self._ledger.register(stage, ResourceKind.STAGING, stage.close)
            stage.buffer = torch.empty(
                self._plan.host_request().staging_bytes // 2,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self._plan.pin_cpu_memory,
            )

    def _require_live(self) -> None:
        """Reject operations after terminal cleanup."""
        if self._closed:
            raise LifecycleError("Unit transfer is closed")

    def bind(
        self,
        live: Callable[[str], tuple[torch.Tensor, ...]],
        registered_units: frozenset[str] = frozenset(),
        shard_sources: Mapping[str, tuple[torch.Tensor, ...]] | None = None,
    ) -> None:
        """Capture sealed final host views before publishing execution-device placeholders."""
        self._require_live()
        if self._registered_units is not None:
            raise LifecycleError("Unit transfer bindings already committed")
        for state in self._units.values():
            for name in state.unit.tensors:
                decl = self._plan._tensors[name]
                targets = tuple({id(t): t for alias in (name, *decl.aliases) for t in live(alias)}.values())
                binding = _Binding(targets, self._placeholders[targets[0].dtype])
                self._bindings[name] = binding
            if state.unit.transport is Transport.RANK_LOCAL:
                state.sources = tuple(self._bindings[t.name].targets[0].detach() for t, _ in state.layout)
            elif state.spans or state.padding:
                continue
            elif shard_sources is not None:
                state.sources = shard_sources[state.unit.unit_id]
            state.prepare_spans()
        for binding in self._bindings.values():
            binding.empty()
        self._registered_units = registered_units

    def prepare_staged_checkpoint(self, unit_id: str) -> None:
        """Fault in unregistered source pages before announcing readiness.

        A registered range is already pinned. For staged transfers touch only the
        bytes bound to this rank, including the final partial page of each span.
        """
        for raw, _ in self.record(unit_id).spans:
            raw[:: mmap.PAGESIZE].sum()
            raw[-1].item()

    def record(self, unit_id: str) -> UnitRecord:
        """Resolve one committed Unit, preserving useful lifecycle diagnostics."""
        self._require_live()
        if self._registered_units is None:
            raise LifecycleError("Unit transfer has no committed host bindings")
        try:
            return self._units[unit_id]
        except KeyError as exc:
            raise LifecycleError("unknown transfer Unit", where=unit_id) from exc

    def resident(self, unit_id: str) -> bool:
        """Report whether a committed Unit currently owns a device allocation."""
        return self.record(unit_id).buffer is not None

    def activate(self, unit_id: str, views: Mapping[str, torch.Tensor]) -> None:
        """Bind ready typed views to every committed alias."""
        for name in self.record(unit_id).unit.tensors:
            for tensor in self._bindings[name].targets:
                tensor.data = views[name]

    def detach(self, unit_id: str) -> None:
        """Reset committed aliases to placeholders without releasing fixed backing."""
        for name in self.record(unit_id).unit.tensors:
            self._bindings[name].empty()

    def _wait(self) -> None:
        """Attempt every staging completion before propagating the first failure."""
        complete(stage.wait for stage in self._staging)

    def _drain_device(self) -> None:
        """Avoid waiting on a potentially stuck collective after any copy failure."""
        if self.unsafe_assembly:
            return
        if self.assembly_stream is not None:
            self.assembly_stream.synchronize()
        if self._ctx.device.type != "cpu":
            current_omni_platform.synchronize()

    def drain(self) -> None:
        """Drain independent host reads, then assembly and device only when trusted."""
        if self._closed:
            return
        copies = [ring.copy_stream.synchronize for ring in self._rings.values() if ring.copy_stream is not None]
        complete([self._wait, *copies, self._drain_device], self.quarantine if self.collective_count else None)

    def _release(self, state: UnitRecord) -> None:
        """Restore every alias to placeholders before releasing a Unit allocation."""
        try:
            self.detach(state.unit.unit_id)
        finally:
            state.close()

    def copy_into(self, unit_id: str, destination: torch.Tensor, *, stream: torch.Stream | None = None) -> None:
        """Enqueue final byte spans. The caller owns readiness and binding."""
        state = self.record(unit_id)
        if (
            destination.dtype != torch.uint8
            or destination.device != self._ctx.device
            or destination.dim() != 1
            or not destination.is_contiguous()
            or destination.numel() < state.copy_bytes
        ):
            raise RuntimeFault("invalid Unit copy destination", component=state.unit.component, where=unit_id)
        try:
            self._copy_spans(state, destination, state.spans, stream)
        finally:
            del destination

    def _copy_spans(
        self,
        state: UnitRecord,
        destination: torch.Tensor,
        spans: Iterable[tuple[torch.Tensor, int]],
        stream: torch.Stream | None,
    ) -> None:
        unit_id = state.unit.unit_id
        raw = chunk = None
        pinned = self._plan.pin_cpu_memory
        assert self._registered_units is not None
        direct = unit_id in self._registered_units
        try:
            with current_omni_platform.stream(stream) if stream is not None else nullcontext():
                for offset, size in state.padding:
                    destination.narrow(0, offset, size).zero_()
                for raw, offset in spans:
                    if direct:
                        destination.narrow(0, offset, raw.numel()).copy_(raw, non_blocking=True)
                        continue
                    for start in range(0, raw.numel(), self._plan.host_request().staging_bytes // 2):
                        stage = self._staging[self._position % 2]
                        stage.wait()
                        assert stage.buffer is not None
                        size = min(stage.buffer.numel(), raw.numel() - start)
                        chunk = stage.buffer[:size]
                        chunk.copy_(raw[start : start + size])
                        destination.narrow(0, offset + start, size).copy_(chunk, non_blocking=pinned)
                        if pinned:
                            stage.event = current_omni_platform.record_device_event()
                            if stage.event is None:
                                current_omni_platform.synchronize()
                        self._position += 1
        finally:
            raw = chunk = None
            del destination

    def _load_module(self, state: UnitRecord, buffer: torch.Tensor) -> None:
        """Split merged spans at a whole tensor and preserve alignment in the rebased suffix."""
        split = next(
            (offset for tensor, offset in state.layout if offset + tensor.nbytes > buffer.numel()),
            state.unit.device_bytes,
        )
        base = split // 256 * 256
        state.buffer = torch.empty(state.unit.device_bytes - base, dtype=torch.uint8, device=buffer.device)
        prefix, suffix = [], []
        raw = view = None
        try:
            for tensor, offset in state.layout:
                raw = buffer if offset < split else state.buffer
                start = offset if offset < split else offset - base
                view = raw.narrow(0, start, tensor.nbytes).view(tensor.dtype)
                state.views[tensor.name] = view.as_strided(tensor.shape, tensor.stride)

            for raw, offset in state.spans:
                cut = min(raw.numel(), max(0, split - offset))
                if cut:
                    prefix.append((raw[:cut], offset))
                if cut < raw.numel():
                    suffix.append((raw[cut:], offset + cut - base))
            self._copy_spans(state, buffer, prefix, None)
            self._copy_spans(state, state.buffer, suffix, None)
        finally:
            prefix.clear()
            suffix.clear()
            del buffer, raw, view

    def load(self, unit_id: str, *, borrow_rings: bool = False) -> None:
        """Copy retained host spans directly or through bounded chunks on the compute stream."""
        state = self.record(unit_id)
        if state.unit.trigger is Trigger.RING or state.unit.transport is Transport.ALLGATHER:
            raise RuntimeFault(
                "use loading requires a rank-local use Unit", component=state.unit.component, where=unit_id
            )
        if state.buffer is not None:
            if state.upload_ready is not None:
                current_omni_platform.current_stream().wait_event(state.upload_ready)
            return
        try:
            if borrow_rings and self._ring_buffer is not None:
                self._load_module(state, self._ring_buffer)
            else:
                state.buffer = torch.empty(state.unit.device_bytes, dtype=torch.uint8, device=self._ctx.device)
                state.views.update(state.typed_views(state.buffer))
                self.copy_into(unit_id, state.buffer)
            if self._ctx.device.type != "cpu" and self._registered_units and unit_id in self._registered_units:
                state.upload_ready = current_omni_platform.Event()
                state.upload_ready.record(current_omni_platform.current_stream())
            self._wait()
            self.activate(unit_id, state.views)
        except BaseException as exc:
            try:
                if self._ctx.device.type != "cpu":
                    current_omni_platform.synchronize()
                else:
                    self._wait()
            except Exception:
                logger.exception("Unit transfer drain failed")
            try:
                self._release(state)
            except Exception:
                logger.exception("Unit transfer release failed")
            if not isinstance(exc, Exception):
                raise
            raise RuntimeFault("Unit transfer failed", component=state.unit.component) from exc

    def release(self, unit_id: str) -> None:
        """Drop device storage after its compute completes, with no host writeback."""
        state = self.record(unit_id)
        if state.buffer is not None:
            if self._ctx.device.type != "cpu" and not self.unsafe_assembly:
                current_omni_platform.synchronize()
            self._release(state)

    def _clear(self) -> None:
        """Drop record containers after placeholder/source callbacks and before storage."""
        self._closed = True
        try:
            complete(binding.close for binding in reversed(self._bindings.values()))
        finally:
            self._bindings.clear()
            for state in self._units.values():
                state.release_sources()
            self._units.clear()
            self._device_tensors.clear()
            self._staging.clear()
            self._placeholders.clear()
