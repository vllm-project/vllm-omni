# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Owned-module traversal and reversible instance movement guards."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from operator import attrgetter

import torch
from torch import nn

from ..components import ComponentCatalog
from ..errors import RuntimeFault


def owned_modules(model: nn.Module, catalog: ComponentCatalog) -> tuple[tuple[str, str, nn.Module], ...]:
    """Resolve owned roots through objects, excluding carved and HSDP subtrees."""
    result = []
    seen: set[int] = set()
    for component, entry in catalog.entries.items():
        if entry.hsdp_managed:
            continue
        blocked = {id(attrgetter(path)(model) if path else model) for path in entry.carved}

        def visit(path: str, module: nn.Module) -> None:
            """Collect each owned module once without crossing a carved identity."""
            if id(module) in seen or id(module) in blocked:
                return
            seen.add(id(module))
            result.append((component, path, module))
            for name, child in module._modules.items():
                if child is not None:
                    visit(f"{path}.{name}" if path else name, child)

        for path in entry.roots:
            visit(path, attrgetter(path)(model) if path else model)
    return tuple(result)


def _direct_tensors(module: nn.Module) -> Iterator[torch.Tensor]:
    """Yield direct parameters and buffers without visiting foreign descendants."""
    for tensor in (*module._parameters.values(), *module._buffers.values()):
        if tensor is not None:
            yield tensor


def _probe(dtype: torch.dtype, stride: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Build a tiny probe preserving dtype, rank and stride orientation."""
    strides = [0] * len(stride)
    step = 1
    for dim in sorted(range(len(stride)), key=lambda dim: stride[dim]):
        if stride[dim]:
            strides[dim] = step
            step *= 2
    return torch.empty_strided((2,) * len(stride), tuple(strides), dtype=dtype, device=device)


def install_guard(
    module: nn.Module,
    component: str,
    path: str,
    owned: Mapping[int, tuple[str, nn.Module]],
    device: torch.device,
    layouts: Mapping[int, tuple[torch.dtype, tuple[int, ...]]],
) -> Callable[[], None]:
    """Install an instance guard and return exact prior-dispatch restoration."""
    had_override = "_apply" in module.__dict__
    previous = module.__dict__.get("_apply")

    def guarded_apply(fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> nn.Module:
        """Validate conversions on probes and leave all managed storage untouched."""
        seen: set[int] = set()

        def validate(current: nn.Module) -> None:
            """Check this owned module and optionally its owned descendants."""
            if id(current) not in owned or id(current) in seen:
                return
            seen.add(id(current))
            current_path = owned[id(current)][0]
            for tensor in _direct_tensors(current):
                try:
                    dtype, stride = layouts.get(id(tensor), (tensor.dtype, tuple(tensor.stride())))
                    probe = _probe(dtype, stride, device)
                    before = (probe.device, probe.dtype, probe.stride())
                    converted = fn(probe)
                    changed = [
                        name
                        for name, before, after in (
                            ("device", before[0], converted.device),
                            ("dtype", before[1], converted.dtype),
                            ("stride", before[2], converted.stride()),
                        )
                        if before != after
                    ]
                except Exception as exc:
                    raise RuntimeFault(
                        "managed tensor conversion failed", component=component, where=current_path
                    ) from exc
                if changed:
                    raise RuntimeFault(
                        "managed tensor conversion changes " + ", ".join(changed),
                        component=component,
                        where=current_path,
                    )
            if recurse:
                for child in current.children():
                    validate(child)

        validate(module)
        return module

    def restore() -> None:
        """Restore the precise instance override or recover class dispatch."""
        if had_override:
            module.__dict__["_apply"] = previous
        else:
            module.__dict__.pop("_apply", None)

    module.__dict__["_apply"] = guarded_apply
    return restore
