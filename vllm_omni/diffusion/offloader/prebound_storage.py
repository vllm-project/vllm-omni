# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional host storage preparation before ordinary checkpoint loading."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import chain

import torch
from torch import nn

from .tensor_utils import (
    clear_tensor_storage,
    describe_tensor_storage,
    group_named_tensors_by_dtype,
    set_tensor_storage,
    tensor_storage_metadata,
)

_STORAGE_ATTRIBUTE = "_omni_prebound_host_storage"


@dataclass(frozen=True)
class PreboundStorage:
    """One block's initialized host buffers and immutable layout description."""

    flats: dict[torch.dtype, torch.Tensor]
    layouts: dict[torch.dtype, tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]]


def get_prebound_storage(block: nn.Module) -> PreboundStorage | None:
    return getattr(block, _STORAGE_ATTRIBUTE, None)


def release_prebound_storage(block: nn.Module) -> None:
    """Release only the additional owner; bound tensors retain their storage."""
    if get_prebound_storage(block) is not None:
        delattr(block, _STORAGE_ATTRIBUTE)


def _is_cpu_strided_tensor(tensor: torch.Tensor) -> bool:
    return (
        tensor.device.type == "cpu"
        and not hasattr(tensor, "to_local")
        and not torch.nn.parameter.is_lazy(tensor)
        and tensor.layout is torch.strided
    )


def _can_prebind_tensor(tensor: torch.Tensor, disjoint_ptrs: set[int]) -> bool:
    if not (
        _is_cpu_strided_tensor(tensor)
        and not tensor.is_quantized
        and tensor.numel() != 0
        and tensor._base is None
        and tensor.storage_offset() == 0
        and tensor.is_contiguous()
    ):
        return False
    storage = tensor.untyped_storage()
    return storage.nbytes() == tensor.numel() * tensor.element_size() and storage.data_ptr() in disjoint_ptrs


def _disjoint_storage_ptrs(owner: nn.Module) -> set[int]:
    """Return storage pointers with CPU byte ranges disjoint from all others."""
    ranges: list[tuple[int, int]] = []
    for _, tensor in chain(owner.named_parameters(remove_duplicate=False), owner.named_buffers(remove_duplicate=False)):
        if not _is_cpu_strided_tensor(tensor):
            continue
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if size:
            start = storage.data_ptr()
            ranges.append((start, start + size))

    disjoint = {start for start, _ in ranges}
    furthest_start = furthest_end = 0
    ranges.sort()
    for start, end in ranges:
        if start < furthest_end:
            disjoint.discard(furthest_start)
            disjoint.discard(start)
        if end > furthest_end:
            furthest_start, furthest_end = start, end
    return disjoint


def _prebind_block(block: nn.Module, *, pin_memory: bool) -> None:
    """Keep rollback references local to the block being rebound."""
    grouped = group_named_tensors_by_dtype(dict(block.named_parameters()), dict(block.named_buffers()))
    flats = {}
    layouts = {}
    bindings = []
    for dtype, weights in grouped.items():
        flat = torch.empty(sum(value.numel() for _, value in weights), dtype=dtype, device="cpu", pin_memory=pin_memory)
        offset = 0
        for name, value in weights:
            view = flat.narrow(0, offset, value.numel()).view(value.shape)
            view.copy_(value.detach())
            bindings.append((value, view, value.data))
            offset += value.numel()
        flats[dtype] = flat
        layouts[dtype] = tuple((name, tuple(value.shape), value.stride()) for name, value in weights)
    try:
        for target, view, _ in bindings:
            set_tensor_storage(target, view)
        setattr(block, _STORAGE_ATTRIBUTE, PreboundStorage(flats, layouts))
    except BaseException:
        for target, _, original in bindings:
            set_tensor_storage(target, original)
        raise


def prebind_blocks(blocks: Iterable[nn.Module], *, pin_memory: bool, owner: nn.Module) -> int:
    """Preserve initialized values, rebinding eligible blocks transactionally."""
    inventories = [
        (
            block,
            list(block.named_parameters(remove_duplicate=False)) + list(block.named_buffers(remove_duplicate=False)),
        )
        for block in blocks
    ]
    if not inventories:
        return 0
    disjoint = _disjoint_storage_ptrs(owner)
    prepared = 0
    for block, named in inventories:
        if get_prebound_storage(block) is not None or not named:
            continue
        if not all(_can_prebind_tensor(tensor, disjoint) for _, tensor in named):
            continue
        _prebind_block(block, pin_memory=pin_memory)
        prepared += 1
    return prepared


def adopt_prebound_storage(
    params: Mapping[str, nn.Parameter],
    buffers: Mapping[str, torch.Tensor],
    storage: PreboundStorage,
    *,
    pin_memory: bool,
) -> tuple[dict[torch.dtype, torch.Tensor], dict[torch.dtype, list[dict[str, object]]]] | None:
    """Adopt only the same CPU layout and pin policy; otherwise leave it intact."""
    grouped = group_named_tensors_by_dtype(params, buffers)
    if set(grouped) != set(storage.flats):
        return None
    metadata: dict[torch.dtype, list[dict[str, object]]] = {}
    targets = []
    for dtype, named in grouped.items():
        flat = storage.flats[dtype]
        layout = tuple((name, tuple(value.shape), value.stride()) for name, value in named)
        if (
            layout != storage.layouts[dtype]
            or flat.device.type != "cpu"
            or flat.dtype != dtype
            or flat.is_pinned() != pin_memory
        ):
            return None
        specs = describe_tensor_storage(named)
        if flat.numel() != sum(spec.storage_numel for spec in specs):
            return None
        offset = 0
        for spec in specs:
            if spec.value.device.type != "cpu" or spec.value.dtype != dtype:
                return None
            if spec.value.data_ptr() != flat.data_ptr() + offset * flat.element_size():
                return None
            metadata.setdefault(dtype, []).append(tensor_storage_metadata(spec, offset, include_device=True))
            targets.append(spec.target)
            offset += spec.storage_numel
    clear_tensor_storage(targets)
    return storage.flats, metadata
