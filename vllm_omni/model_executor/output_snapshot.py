# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Owned, dtype-grouped snapshots for asynchronous runner outputs."""

from __future__ import annotations

from collections import UserList, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from vllm_omni.data_entry_keys import _IMMUTABLE_CPU_TENSORS


@dataclass(frozen=True)
class RequestOutputSnapshot:
    """Already partitioned, CPU-owned payloads in the current request order.

    Model finalizers may return this after D2H completes to avoid recursively
    cloning and partitioning data whose request ownership is already known.
    """

    inter_stage: list[dict[str, Any] | None]
    client: list[dict[str, Any] | None] | None = None


_FAST_LEAF_TYPES = frozenset({torch.Tensor, int, float, bool, str, bytes, type(None)})


class _FallbackToPytreeError(Exception):
    """Raised when a payload contains a custom container needing pytree."""


class _FastTreeSpec:
    """Lightweight tree spec for plain dict/list/tuple payloads."""

    __slots__ = ("node",)

    def __init__(self, node: Any) -> None:
        self.node = node


def _fast_flatten_node(obj: Any, leaves: list[Any]) -> Any:
    obj_type = type(obj)
    if obj_type in _FAST_LEAF_TYPES:
        leaves.append(obj)
        return None
    if obj_type is dict:
        keys = tuple(obj.keys())
        return ("d", keys, tuple(_fast_flatten_node(v, leaves) for v in obj.values()))
    if obj_type is list:
        return ("l", tuple(_fast_flatten_node(v, leaves) for v in obj))
    if obj_type is tuple:
        return ("t", tuple(_fast_flatten_node(v, leaves) for v in obj))
    raise _FallbackToPytreeError


def _fast_unflatten_node(node: Any, leaves: list[Any], cursor: list[int]) -> Any:
    if node is None:
        idx = cursor[0]
        cursor[0] = idx + 1
        return leaves[idx]
    kind = node[0]
    if kind == "d":
        return {k: _fast_unflatten_node(child, leaves, cursor) for k, child in zip(node[1], node[2], strict=True)}
    if kind == "l":
        return [_fast_unflatten_node(child, leaves, cursor) for child in node[1]]
    return tuple(_fast_unflatten_node(child, leaves, cursor) for child in node[1])


def _flatten_payload(payload: dict[str, Any]) -> tuple[list[Any], Any]:
    leaves: list[Any] = []
    try:
        node = _fast_flatten_node(payload, leaves)
    except _FallbackToPytreeError:
        return tree_flatten(payload)
    return leaves, _FastTreeSpec(node)


def _unflatten_payload(leaves: list[Any], spec: Any) -> Any:
    if isinstance(spec, _FastTreeSpec):
        return _fast_unflatten_node(spec.node, leaves, [0])
    return tree_unflatten(leaves, spec)


class PackedOutputSnapshot(dict):
    """A normal payload mapping with an internal batched-copy plan.

    The runner's snapshot-slot event protects the device slabs until D2H is
    complete. Host slabs are allocated per output, so downstream consumers can
    retain their views without depending on reuse of the device ring slot.
    """

    def __init__(
        self,
        leaves: list[Any],
        spec: Any,
        groups: list[tuple[list[int], torch.Tensor]],
        *,
        borrowed_cpu: tuple[int, ...] = (),
    ) -> None:
        super().__init__(_unflatten_payload(leaves, spec))
        self._leaves = leaves
        self._spec = spec
        self._groups = groups
        self._borrowed_cpu = borrowed_cpu
        self.producer_event: torch.cuda.Event | None = None

    def record_producer_event(self, stream: torch.cuda.Stream) -> None:
        """Publish readiness when a model produces on a separate CUDA stream."""
        self.producer_event = torch.cuda.Event()
        self.producer_event.record(stream)

    def copy_to_cpu(
        self,
        copy_tensor: Callable[[torch.Tensor], torch.Tensor],
        *,
        own_borrowed_cpu: bool = False,
        preserve_immutable: bool = False,
    ) -> dict[str, Any]:
        leaves = list(self._leaves)
        for indices, slab in self._groups:
            cpu = copy_tensor(slab)
            offset = 0
            for index in indices:
                value = leaves[index]
                size = value.numel()
                leaves[index] = cpu.narrow(0, offset, size).view(value.shape)
                offset += size
        # cuda_only leaves can refer to a model-wide token cache. An owned
        # output must isolate every occurrence before exposing the rows unless
        # the caller declared inter-stage immutable constants read-only.
        if own_borrowed_cpu:
            if preserve_immutable:
                for index in self._borrowed_cpu:
                    leaf = leaves[index]
                    if id(leaf) not in _IMMUTABLE_CPU_TENSORS:
                        leaves[index] = leaf.clone()
            else:
                for index in self._borrowed_cpu:
                    leaves[index] = leaves[index].clone()
        return _unflatten_payload(leaves, self._spec)


def pack_output_snapshot(
    payload: dict[str, Any],
    slot: dict[tuple[Any, ...], torch.Tensor],
    *,
    max_buckets: int,
    reuse_existing_storage: bool = False,
    cuda_only: bool = False,
) -> PackedOutputSnapshot | None:
    """Copy tensor leaves once per dtype/device, retaining their exact values.

    No CUDA synchronization is introduced here. The caller must select the
    producer stream and wait for the previous consumer before reusing a slot.
    Each cached dtype/device group retains only its largest capacity, not one
    allocation per payload length. Variable-length prefills must not accumulate
    historical GPU snapshots after their host copies finish.

    With ``cuda_only=True`` only immutable CPU leaves may bypass the copy.
    All accelerator leaves, including empty tensors, still need a host copy.
    """
    leaves, spec = _flatten_payload(payload)
    grouped: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    borrowed_cpu = []
    for index, value in enumerate(leaves):
        if isinstance(value, torch.Tensor):
            device = value.device
            if cuda_only and device.type == "cpu":
                borrowed_cpu.append(index)
                if value.requires_grad:
                    leaves[index] = value.detach()
                continue
            # Preserve the existing per-tensor path for unusual layouts.
            if value.layout != torch.strided or value.is_quantized:
                return None
            if device.type == "cpu" and value.numel() == 0:
                leaves[index] = value.new_empty(value.shape)
                continue
            grouped[(value.dtype, device)].append(index)
        elif not isinstance(spec, _FastTreeSpec) and isinstance(value, (Mapping, list, tuple, UserList)):
            # PyTree can treat unregistered container subclasses as opaque leaves.
            return None
    groups = []
    for (dtype, device), indices in grouped.items():
        values = [leaves[index].detach().reshape(-1) for index in indices]
        size = sum(value.numel() for value in values)
        # A producer may have already written the leaves into one contiguous
        # per-forward slab.  Reuse that storage directly instead of copying
        # it into a second packed slab.  The strict offset/stride check keeps
        # this optimization limited to views whose order matches the copy
        # plan; arbitrary payloads retain the existing copy path.
        if reuse_existing_storage and values and all(value.is_contiguous() for value in values):
            storage = values[0].untyped_storage()
            offset = values[0].storage_offset()
            cursor = offset
            shares_storage = True
            for value in values:
                if value.untyped_storage().data_ptr() != storage.data_ptr() or value.storage_offset() != cursor:
                    shares_storage = False
                    break
                cursor += value.numel()
            if shares_storage:
                slab = values[0].as_strided((size,), (1,), storage_offset=offset)
                offset = 0
                for index, value in zip(indices, values):
                    shape = leaves[index].shape
                    leaves[index] = slab.narrow(0, offset, value.numel()).view(shape)
                    offset += value.numel()
                groups.append((indices, slab))
                continue
        key = ("packed-output", dtype, device)
        slab = slot.get(key)
        if slab is None or slab.numel() < size:
            slab = torch.empty(size, dtype=dtype, device=device)
            if key in slot or len(slot) < max_buckets:
                slot[key] = slab
        # Copy only the live prefix; unused capacity is neither published nor
        # transferred to the host on shorter prefills and decode steps.
        slab = slab[:size]
        if len(values) == 1:
            slab.copy_(values[0])
        else:
            torch.cat(values, out=slab)
        offset = 0
        for index, value in zip(indices, values):
            shape = leaves[index].shape
            leaves[index] = slab.narrow(0, offset, value.numel()).view(shape)
            offset += value.numel()
        groups.append((indices, slab))
    return PackedOutputSnapshot(leaves, spec, groups, borrowed_cpu=tuple(borrowed_cpu))
