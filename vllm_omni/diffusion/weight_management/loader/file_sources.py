# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prove which local safetensors byte ranges already have the final host layout."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from ..backing import FileSource, LogicalSlice
from .catalog import _join, _resolve

if TYPE_CHECKING:
    from torch import nn

    from vllm_omni.diffusion.model_loader.construct import WeightDeclaration

    from ..components import ComponentCatalog
    from ..interfaces import HostRequest
    from .manifest import ExpectedManifest, ManifestEntry
    from .reader import NativeReader, ResolvedFile, ResolvedStream, TensorHeader
    from .rules.types import RuleTable


def _source(file: ResolvedFile, header: TensorHeader, entry: ManifestEntry, view: torch.Tensor) -> FileSource | None:
    """Require an exact, byte-preserving, dense view wholly inside one tensor."""
    if (
        header.data_offset is None
        or header.dtype != entry.dtype
        or view.dtype != entry.dtype
        or view.shape != entry.shape
        or view.stride() != entry.stride
        or not view.is_contiguous()
        or view.is_conj()
        or view.is_neg()
        or view.nbytes != entry.nbytes
    ):
        return None
    offset = header.data_offset + view.storage_offset() * view.element_size()
    size = math.prod(header.shape) * header.dtype.itemsize
    if (
        offset % view.element_size()
        or offset + entry.nbytes > header.data_offset + size
        or header.data_offset + size > file.size
    ):
        return None
    if entry.nbytes < size:
        return FileSource(
            file.path, offset, entry.nbytes, file.stamp, LogicalSlice(header.shape, offset - header.data_offset)
        )
    return FileSource(file.path, offset, entry.nbytes, file.stamp)


class CheckpointViews:
    """Infer backing from the standard writer and the actual metadata conversion pass."""

    def __init__(self) -> None:
        self._origins: dict[str, dict[str, str]] = {}

    def observe_rules(
        self, binding: str, table: RuleTable, inputs: Mapping[str, torch.Tensor], outputs: Mapping[str, torch.Tensor]
    ) -> None:
        """Follow the actual metadata conversions, without replaying them or retaining tensors."""
        self._origins.pop(binding, None)
        if any(rule.kind == "custom" for rule in table.write_transforms):
            return
        by_storage = {value.untyped_storage(): name for name, value in inputs.items()}
        self._origins[binding] = {
            name: by_storage[value.untyped_storage()]
            for name, value in outputs.items()
            if value.untyped_storage() in by_storage
        }

    def resolve(
        self,
        model: nn.Module,
        reader: NativeReader,
        catalog: ComponentCatalog,
        manifest: ExpectedManifest,
        request: HostRequest,
        declarations: Mapping[int, WeightDeclaration],
    ) -> dict[str, FileSource]:
        """Keep unknown writers and values requiring actual computation on native storage."""
        if catalog.dynamic_lora is not None or (reader.adapters is not None and reader.adapters.manifests):
            return {}
        eligible = {
            name
            for unit in request.units
            if unit.backend == "local" or request.sharded[unit.component].cold_start == "thin"
            for name in unit.tensors
        }
        eligible.difference_update(name for group in manifest.write_groups for name in group.tensors)
        owners = {
            tensor.name: tensor.source
            for component in catalog.entries.values()
            if component.shapes_final and not component.hsdp_managed and not component.decl.fixed_adapters
            for tensor in component.tensors
            if tensor.name in eligible
        }
        entries = {
            e.name: e
            for e in manifest.entries
            if e.name in owners
            and e.kind in ("parameter", "buffer")
            and not e.aliases
            and not e.replaced_at_finalize
            and e.nbytes
        }
        groups: dict[str, list[ResolvedStream]] = defaultdict(list)
        for stream in reader.streams:
            if not stream.pipeline:
                groups[stream.binding].append(stream)

        sources = {}
        for binding, streams in groups.items():
            module = _resolve(model, binding)
            declaration = declarations.get(id(module))
            if (
                declaration is None
                or not declaration.standard
                or any(s.checkpoint_adapter is not None for s in streams)
            ):
                continue
            winners = {}
            for stream in streams:
                for file in stream.files:
                    local_file = os.path.isfile(file.path)
                    for header in file.tensors:
                        winners[header.name] = file, header, local_file
            ruled = binding in reader.rules
            origins = self._origins.get(binding, {}) if ruled else {k: k for k in winners}
            for name, key in origins.items():
                full = _join(binding, name)
                entry = entries.get(full)
                if entry is None or owners[full] != f"declared:{binding}":
                    continue
                file, header, local_file = winners[key]
                if file.format != "safetensors" or not local_file:
                    continue
                target = _resolve(model, full)
                if not isinstance(target, torch.Tensor) or any(
                    hasattr(target, attr) for attr in ("weight_loader", "checkpoint_weight_transform")
                ):
                    continue
                raw = (
                    reader.rule_metadata[binding][name]
                    if ruled
                    else torch.empty(header.shape, dtype=header.dtype, device="meta")
                )
                view = declaration.local_value(name, raw, target)
                source = _source(file, header, entry, view)
                if source is not None:
                    sources[full] = source
        for unit in request.units:
            if unit.backend == "sharded" and not sources.keys() >= set(unit.tensors):
                for name in unit.tensors:
                    sources.pop(name, None)
        return sources
