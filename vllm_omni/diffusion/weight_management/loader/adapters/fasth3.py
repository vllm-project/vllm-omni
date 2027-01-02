# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FastH3 header manifests and the released native fp32 fusion arithmetic."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from vllm_omni.diffusion.models.minimax_h3.fasth3 import (
    FastH3AdapterError,
    FastH3ServingContract,
    _adapter_target,
    _check_block_coverage,
    _check_declared_counts,
    _is_fasth3_release,
    _ParamPatch,
    _reconstruct_patch,
    _resolve_adapter_file,
)

from ...components import AdapterLocation, ComponentCatalog, pipeline_of
from ...errors import PreflightError
from .diffusers import (
    DiffusersFormat,
    adapter_file,
)
from .types import (
    AdapterEntry,
    AdapterManifest,
    AdapterReader,
    Difference,
    LowRank,
    TensorRef,
    check_assignments,
    check_pair,
    configured_paths,
    references,
)


@dataclass(frozen=True)
class FastH3Header(FastH3ServingContract):
    """A structural contract and immutable entries, without applied-fusion methods."""

    source: Path
    requires_vsa: bool
    entries: tuple[AdapterEntry, ...]


def read_header(path: str | Path, *, head_dim: int, num_blocks: int, num_refiner_blocks: int) -> FastH3Header | None:
    """Apply the release's count, pairing, placement and block-coverage checks."""
    file = _resolve_adapter_file(path)
    if file is None:
        return None
    refs, metadata = references(file)
    if not _is_fasth3_release(metadata):
        return None
    pairs: dict[str, dict[str, dict[str, TensorRef]]] = {}
    diffs: dict[str, TensorRef] = {}
    assignments = []
    blocks: dict[str, set[int]] = {}
    counts = {"low_rank_tensors": 0, "diff_tensors": 0, "set_weight_tensors": 0}
    for key, ref in refs.items():
        target = _adapter_target(key)
        if target is None:
            raise FastH3AdapterError(f"{file}: unknown H3 adapter key {key}")
        name, role, layout, block = target
        if block is not None:
            blocks.setdefault(block[0], set()).add(block[1])
        if role == "set_weight":
            counts["set_weight_tensors"] += 1
            assignments.append(AdapterEntry(name, (Difference(ref),), ref.header.shape, assignment=True))
        elif role in ("diff", "diff_b"):
            counts["diff_tensors"] += 1
            if name in diffs or layout != "plain":
                raise FastH3AdapterError(f"{file}: duplicate or fused-layout full-rank delta for {name}")
            diffs[name] = ref
        else:
            counts["low_rank_tensors"] += 1
            pair = pairs.setdefault(name, {}).setdefault(layout, {})
            if role in pair:
                raise FastH3AdapterError(f"{file}: duplicate factor for {name}")
            pair[role] = ref
    _check_declared_counts(metadata, counts, weights_path=file)
    _check_block_coverage(
        blocks, expected={"blocks.": num_blocks, "token_refiner.blocks.": num_refiner_blocks}, weights_path=file
    )
    entries = []
    for name in dict.fromkeys((*pairs, *diffs)):
        slots = pairs.get(name, {})
        if any(set(pair) != {"lora_a", "lora_b"} for pair in slots.values()):
            raise FastH3AdapterError(f"FastH3 adapter has an unpaired factor for {name}")
        if any(slot in ("q", "k", "v") for slot in slots) and set(slots) != {"q", "k", "v"}:
            raise FastH3AdapterError(f"FastH3 adapter requires paired q/k/v projections for {name}")
        terms: list[LowRank | Difference] = []
        shape = diffs[name].header.shape if name in diffs else None
        for layout, pair in slots.items():
            actual = check_pair(pair["lora_a"], pair["lora_b"], name)
            if layout in ("q", "k", "v"):
                if actual[0] % head_dim:
                    raise FastH3AdapterError(f"QKV rows for {name} must be a multiple of head_dim")
                actual = (actual[0] * 3, actual[1])
            if layout == "swap_halves" and actual[0] % 2:
                raise FastH3AdapterError(f"gate/up rows for {name} must be even")
            if shape is not None and shape != actual:
                raise FastH3AdapterError(f"inconsistent FastH3 delta shapes for {name}: {shape}, {actual}")
            shape = actual
            terms.append(LowRank(pair["lora_a"], pair["lora_b"], layout=layout))
        if name in diffs:
            terms.append(Difference(diffs[name]))
        assert shape is not None
        entries.append(AdapterEntry(name, tuple(terms), shape, head_dim))
    return FastH3Header(file, bool(assignments), tuple(entries + assignments))


class FastH3Format(DiffusersFormat):
    """Claim only released FastH3 identities and reuse native delta reconstruction."""

    name = "fasth3"
    overlayable = False

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Resolve a single release file without reading any factors."""
        configured = getattr(pipeline_of(catalog), "_fasth3", None)
        if isinstance(configured, FastH3Header) and location.location in configured_paths(pipeline_of(catalog)):
            return True
        file = _resolve_adapter_file(
            Path(location.location) / location.filename if location.filename else location.location
        )
        return file is not None and _is_fasth3_release(references(file)[1])

    def manifest(self, location: AdapterLocation, catalog: ComponentCatalog) -> AdapterManifest:
        """Resolve structural coverage against the native transformer's architecture."""
        model = pipeline_of(catalog)
        transformer = getattr(model, "transformer", None)
        arch = getattr(transformer, "arch", None)
        if arch is None:
            raise PreflightError("FastH3 requires a native H3 transformer architecture")
        configured = getattr(model, "_fasth3", None)
        header = (
            configured
            if isinstance(configured, FastH3Header) and location.location in configured_paths(model)
            else read_header(
                adapter_file(location),
                head_dim=arch.attention_head_dim,
                num_blocks=arch.num_layers,
                num_refiner_blocks=arch.token_refiner_num_layers,
            )
        )
        if header is None:
            raise PreflightError("source is not a released FastH3 adapter", where=location.location)
        entries = tuple(
            replace(entry, checkpoint_name="transformer." + entry.checkpoint_name) for entry in header.entries
        )
        if header.requires_vsa:
            check_assignments(catalog, entries, ".attn.to_gate_compress.", "FastH3 gate")
        return AdapterManifest(
            self.name,
            location,
            entries,
        )

    def delta(self, entry: AdapterEntry, reader: AdapterReader, device: torch.device) -> torch.Tensor:
        """Build one ephemeral native patch and release all loaded factors on return."""
        patch = _ParamPatch(layout=next((term.layout for term in entry.terms if isinstance(term, LowRank)), "plain"))
        for term in entry.terms:
            if isinstance(term, LowRank):
                patch.low_rank[term.layout] = (reader.read_adapter(term.a, device), reader.read_adapter(term.b, device))
            else:
                patch.diff = reader.read_adapter(term.value, device)
        delta = _reconstruct_patch(patch, head_dim=entry.head_dim, device=device)
        assert delta is not None
        return delta

    def combine(self, w: torch.Tensor, delta: torch.Tensor, stage_dtype: torch.dtype) -> torch.Tensor:
        """Match native fp32 addition followed by checkpoint-dtype rounding."""
        return delta.add_(w.to(device=delta.device)).to(dtype=w.dtype)
