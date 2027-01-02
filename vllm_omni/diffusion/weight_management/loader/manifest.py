# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Final-layout metadata passed from Loader preflight to host allocation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Literal, NoReturn

import torch

from ..backing import FileSource
from ..components import ComponentCatalog
from ..errors import FinalizeError, PreflightError
from ..interfaces import storage_span, valid_layout


@dataclass(frozen=True)
class ManifestEntry:
    """One canonical final tensor, including the storage extent of strided views."""

    name: str
    component: str
    kind: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    nbytes: int
    aliases: tuple[str, ...]
    replaced_at_finalize: bool

    def with_layout(self, tensor: torch.Tensor) -> ManifestEntry:
        """Keep the tensor identity and aliases while updating its physical layout."""
        shape, stride = tuple(tensor.shape), tuple(tensor.stride())
        return replace(
            self, shape=shape, dtype=tensor.dtype, stride=stride, nbytes=storage_span(shape, tensor.dtype, stride)
        )


@dataclass(frozen=True)
class WriteGroup:
    """Opaque final tensors that must have one producer, declared by Loader."""

    key: str
    tensors: tuple[str, ...]
    collective: Literal["tp"] | None = None


def _digest(
    version: int,
    entries: tuple[ManifestEntry | FinalEntry, ...],
    names: Iterable[str] | None,
    *,
    final: bool,
) -> str:
    selected = None if names is None else frozenset(names)
    if selected is not None and selected - {entry.name for entry in entries}:
        if final:
            raise FinalizeError("final manifest digest requested unknown tensor names")
        raise PreflightError("manifest digest requested unknown tensor names")
    layouts = []
    for entry in sorted(entries, key=lambda entry: entry.name):
        if selected is None or entry.name in selected:
            layout = asdict(entry)
            layout.pop("written", None)
            layout["dtype"] = str(entry.dtype)
            layouts.append(layout)
    return metadata_digest({"version": version, "entries": layouts})


@dataclass(frozen=True)
class ExpectedManifest:
    """Versioned, name-sorted projection of the final catalog; no live tensors."""

    version: int
    entries: tuple[ManifestEntry, ...]
    write_groups: tuple[WriteGroup, ...] = ()
    file_sources: Mapping[str, FileSource] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Reject ambiguous groups before any host allocation or producer assignment."""
        if not isinstance(self.write_groups, tuple):
            raise PreflightError("manifest write groups must be an immutable tuple")
        names = {entry.name for entry in self.entries}
        keys: set[str] = set()
        grouped: set[str] = set()
        for group in self.write_groups:
            if (
                not isinstance(group.key, str)
                or not group.key
                or not isinstance(group.tensors, tuple)
                or group.key in keys
                or not group.tensors
                or not all(isinstance(name, str) and name for name in group.tensors)
                or group.collective not in (None, "tp")
                or len(set(group.tensors)) != len(group.tensors)
                or set(group.tensors) - names
                or grouped.intersection(group.tensors)
            ):
                raise PreflightError("invalid or overlapping manifest write group", where=group.key)
            keys.add(group.key)
            grouped.update(group.tensors)

    def write_groups_digest(self) -> str:
        """Hash semantic groups separately from content/layout and producer choices."""
        return metadata_digest(
            [
                {"key": group.key, "tensors": sorted(group.tensors), "collective": group.collective}
                for group in sorted(self.write_groups, key=lambda group: group.key)
            ]
        )

    def component(self, name: str) -> tuple[ManifestEntry, ...]:
        """Return the canonical entries owned by a component."""
        return tuple(entry for entry in self.entries if entry.component == name)

    def digest(self, names: Iterable[str] | None = None) -> str:
        """Digest all entries or an exact set of canonical names in stable order."""
        return _digest(self.version, self.entries, names, final=False)


@dataclass(frozen=True)
class FinalEntry:
    """Actual final tensor layout and its canonical host storage key, if any."""

    name: str
    component: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    residency: Literal["host", "device", "hsdp"]
    storage_key: str | None
    aliases: tuple[str, ...]
    written: Literal["self", "shared", "out_of_range"]


@dataclass(frozen=True)
class FinalManifest:
    """Final metadata plus process-local live canonical/alias tensor bindings."""

    version: int
    expected_digest: str
    entries: tuple[FinalEntry, ...]
    _live: Mapping[str, tuple[torch.Tensor, ...]] = field(default_factory=dict, repr=False, compare=False, kw_only=True)

    def digest(self, names: Iterable[str] | None = None) -> str:
        """Digest selected final layouts, excluding write provenance and live objects."""
        return _digest(self.version, self.entries, names, final=True)

    def live(self, name: str) -> tuple[torch.Tensor, ...]:
        """Return the actual bound canonical and alias objects for a tensor name."""
        try:
            return self._live[name]
        except KeyError as exc:
            raise FinalizeError("final manifest has no live tensor binding", where=name) from exc

    def __reduce__(self) -> NoReturn:
        """Reject serialization of process-local live tensor references."""
        raise TypeError("FinalManifest live bindings cannot be pickled")


def metadata_digest(value: object) -> str:
    """Hash canonical JSON metadata without checkpoint payloads or process state."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def expected_manifest(catalog: ComponentCatalog, *, write_groups: tuple[WriteGroup, ...] = ()) -> ExpectedManifest:
    """Project canonical catalog tensors, excluding separately declared dynamic slots."""
    catalog.require_complete()
    entries = []
    for component, entry in catalog.entries.items():
        for tensor in entry.tensors:
            if not valid_layout(tensor.shape, tensor.stride):
                raise PreflightError("invalid final tensor layout", where=tensor.name, component=component)
            entries.append(
                ManifestEntry(
                    tensor.name,
                    component,
                    tensor.kind,
                    tensor.shape,
                    tensor.dtype,
                    tensor.stride,
                    tensor.nbytes,
                    tensor.aliases,
                    tensor.name in entry.finalize_replaced,
                )
            )
    return ExpectedManifest(1, tuple(sorted(entries, key=lambda entry: entry.name)), write_groups)
