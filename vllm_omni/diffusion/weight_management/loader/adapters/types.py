# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Immutable adapter headers and ordered operations, without tensor payloads."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from vllm_omni.diffusion.model_loader.construct import WeightSource

from ...components import AdapterLocation, ComponentCatalog
from ...errors import PreflightError
from ..checkpoint import read_safetensors
from ..reader import ResolvedFile, TensorHeader


@dataclass(frozen=True)
class TensorRef:
    """Validated file stamp and one tensor header; never an open file or payload."""

    file: ResolvedFile
    header: TensorHeader

    @property
    def nbytes(self) -> int:
        """Return the compact on-disk payload extent."""
        return math.prod(self.header.shape) * self.header.dtype.itemsize


@dataclass(frozen=True)
class LowRank:
    """Intrinsic low-rank factors and native layout, excluding user LoRA scale."""

    a: TensorRef
    b: TensorRef
    scale: float | TensorRef = 1.0
    layout: str = "plain"


@dataclass(frozen=True)
class Difference:
    """A full-rank additive change or independently assigned tensor."""

    value: TensorRef


@dataclass(frozen=True)
class AdapterEntry:
    """One rounding operation on an original checkpoint target."""

    checkpoint_name: str
    terms: tuple[LowRank | Difference, ...]
    shape: tuple[int, ...]
    head_dim: int = 0
    assignment: bool = False

    def references(self) -> Iterator[TensorRef]:
        """Yield all input tensors, including any tensor-valued scale."""
        for term in self.terms:
            if isinstance(term, LowRank):
                yield term.a
                yield term.b
                if isinstance(term.scale, TensorRef):
                    yield term.scale
            else:
                yield term.value


@dataclass(frozen=True)
class AdapterManifest:
    """Header-only producer output and original user-visible source identity."""

    format: str
    location: AdapterLocation
    entries: tuple[AdapterEntry, ...]
    extra_sources: tuple[WeightSource, ...] = ()


class AdapterReader(Protocol):
    """Trusted owner of short-lived factor reads."""

    def read_adapter(self, reference: TensorRef, device: torch.device) -> torch.Tensor:
        """Read a validated reference to the execution device."""
        ...


class AdapterFormat(Protocol):
    """Closed startup converter contract, shared by configured and fixed fusion."""

    name: str
    fusable: bool
    overlayable: bool

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Recognize an artifact using only metadata."""
        ...

    def manifest(self, location: AdapterLocation, catalog: ComponentCatalog) -> AdapterManifest:
        """Validate and map headers to original checkpoint names."""
        ...

    def delta(self, entry: AdapterEntry, reader: AdapterReader, device: torch.device) -> torch.Tensor:
        """Reconstruct one target without retaining factors."""
        ...

    def combine(self, w: torch.Tensor, delta: torch.Tensor, stage_dtype: torch.dtype) -> torch.Tensor:
        """Apply the format's rounding policy."""
        ...

    def extra_sources(self, location: AdapterLocation) -> tuple[WeightSource, ...]:
        """Expose additional structural weights as ordinary sources."""
        ...


@dataclass(frozen=True)
class Operation:
    """A converter and entry paired once during header preparation."""

    format: AdapterFormat
    entry: AdapterEntry


@dataclass(frozen=True)
class PreparedAdapters:
    """Loader-owned operations and admission facts, never materialized deltas."""

    operations: Mapping[str, tuple[Operation, ...]]
    assignments: tuple[AdapterEntry, ...]
    manifests: tuple[AdapterManifest, ...]
    peak_bytes: int


def check_assignments(catalog: ComponentCatalog, entries: tuple[AdapterEntry, ...], marker: str, label: str) -> None:
    """Require the adapter to initialize every tensor in the branch it introduces."""
    expected = {
        tensor.name for component in catalog.entries.values() for tensor in component.tensors if marker in tensor.name
    }
    actual = {entry.checkpoint_name for entry in entries if entry.assignment}
    if expected != actual:
        raise PreflightError(
            f"{label} mismatch: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )


def configured_paths(model: torch.nn.Module) -> tuple[str, ...]:
    """Identify native adapter sources already validated by the pipeline."""
    paths = getattr(getattr(model, "od_config", None), "lora_path", ()) or ()
    return (paths,) if isinstance(paths, str) else tuple(paths)


def references(path: Path) -> tuple[dict[str, TensorRef], dict[str, str]]:
    """Read validated safetensors headers and their small string metadata only."""
    tensors, stamp, digest, metadata = read_safetensors(path)
    headers = tuple(TensorHeader(key, key, t.shape, t.dtype, t.data_offset) for key, t in tensors.items())
    revision = next((path.parts[index + 1] for index, part in enumerate(path.parts[:-1]) if part == "snapshots"), None)
    file = ResolvedFile(str(path.absolute()), path.name, stamp.size, stamp, digest, headers, revision)
    return {h.key: TensorRef(file, h) for h in headers}, metadata


def manifest_identity(manifest: AdapterManifest) -> dict[str, object]:
    """Include ordered format operations and header provenance, excluding cache paths."""
    from dataclasses import asdict

    def reference(ref: TensorRef) -> tuple[object, ...]:
        """Retain only cache-independent file and tensor identity."""
        return ref.file.relative, ref.file.size, ref.file.header_digest, ref.file.revision, ref.header.key

    return {
        "format": manifest.format,
        "origin": asdict(manifest.location),
        "mode": "fuse",
        "extra_sources": [source.content_metadata() for source in manifest.extra_sources],
        "entries": [
            (
                entry.checkpoint_name,
                entry.assignment,
                entry.head_dim,
                [
                    (
                        "low_rank",
                        reference(term.a),
                        reference(term.b),
                        reference(term.scale) if isinstance(term.scale, TensorRef) else term.scale,
                        term.layout,
                    )
                    if isinstance(term, LowRank)
                    else ("difference", reference(term.value))
                    for term in entry.terms
                ],
            )
            for entry in manifest.entries
        ],
    }


def check_pair(a: TensorRef, b: TensorRef, name: str) -> tuple[int, int]:
    """Validate matrix factors before any payload read or destination write."""
    ashape, bshape = a.header.shape, b.header.shape
    if len(ashape) != 2 or len(bshape) != 2 or ashape[0] <= 0 or ashape[0] != bshape[1]:
        raise PreflightError(f"invalid paired low-rank shapes for {name}: {ashape}, {bshape}")
    if not a.header.dtype.is_floating_point or not b.header.dtype.is_floating_point:
        raise PreflightError(f"non-floating low-rank factors for {name}")
    return bshape[0], ashape[1]


def peak_bytes(entry: AdapterEntry) -> int:
    """Bound live input/upload/widened factors, products, layout copies and output casts.

    The same conservative bound covers host factor reads. It deliberately allows
    grouped QKV products and their concatenation to coexist with W and casts.
    """
    factors = sum(ref.nbytes + math.prod(ref.header.shape) * 4 for ref in entry.references())
    return factors + math.prod(entry.shape) * 4 * 6 + min(math.prod(entry.shape), 65536) * 128
