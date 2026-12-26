# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Expected manifests preserve final catalog layout and deterministic identity."""

from dataclasses import asdict, replace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import FinalizeError, PreflightError
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest, FinalEntry, FinalManifest, ManifestEntry
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import WriteGroup, expected_manifest, metadata_digest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_projection_covers_strided_storage_scalar_empty_and_aliases():
    model = nn.Module()
    model.part = nn.Module()
    model.part.weight = nn.Parameter(torch.empty_strided((2, 3), (5, 1), device="meta"))
    model.part.tied = model.part.weight
    model.part.scalar = nn.Parameter(torch.empty((), device="meta", dtype=torch.float64))
    model.part.empty = nn.Parameter(torch.empty((0, 3), device="meta"))
    model.part.register_buffer("persistent", torch.ones(2, dtype=torch.int64))
    model.part.register_buffer("dynamic", torch.empty(2, device="meta"), persistent=False)
    declare_components(model, (ComponentDecl("dit", "dit", "part"),))
    catalog = build_catalog(model)
    manifest = expected_manifest(catalog)
    entries = {entry.name: entry for entry in manifest.entries}
    assert tuple(entries) == tuple(sorted(entries))
    assert entries["part.weight"].nbytes == 8 * 4
    assert entries["part.weight"].stride == (5, 1)
    assert entries["part.weight"].aliases == ("part.tied",)
    assert entries["part.scalar"].nbytes == 8
    assert entries["part.empty"].nbytes == 0
    assert entries["part.persistent"].kind == "buffer"
    assert "part.dynamic" not in entries
    assert manifest.component("dit") == manifest.entries
    assert manifest.component("absent") == ()


def test_manifest_digest_is_order_independent_and_selects_exact_names():
    first = ManifestEntry("a", "dit", "parameter", (2,), torch.float32, (1,), 8, (), False)
    second = replace(first, name="b", component="vae")
    manifest = ExpectedManifest(1, (first, second))
    assert manifest.digest() == ExpectedManifest(1, (second, first)).digest()
    assert manifest.digest(("b", "a", "a")) == manifest.digest()
    assert manifest.digest(("a",)) == ExpectedManifest(1, (first,)).digest()
    assert manifest.digest(()) == ExpectedManifest(1, ()).digest()
    with pytest.raises(PreflightError, match="unknown"):
        manifest.digest(("missing",))
    for field, value in {
        "name": "changed",
        "component": "vae",
        "kind": "buffer",
        "shape": (1, 2),
        "dtype": torch.float16,
        "stride": (2,),
        "nbytes": 16,
        "aliases": ("alias",),
        "replaced_at_finalize": True,
    }.items():
        assert manifest.digest() != ExpectedManifest(1, (replace(first, **{field: value}), second)).digest()
    assert manifest.digest() != replace(manifest, version=2).digest()


def test_nonfinal_catalog_shapes_allow_full_allocation_manifest():
    model = nn.Module()
    model.part = nn.Linear(2, 2, device="meta")
    declare_components(model, (ComponentDecl("dit", "dit", "part"),))
    catalog = build_catalog(model)
    catalog.entries["dit"].shapes_final = False
    assert expected_manifest(catalog).entries


def test_write_groups_have_separate_order_independent_control_identity():
    """Atomic producer metadata does not alter content or physical layout identity."""
    first = ManifestEntry("a", "dit", "quant_output", (2,), torch.float32, (1,), 8, (), False)
    second = replace(first, name="b")
    manifest = ExpectedManifest(1, (first, second), (WriteGroup("layer", ("a", "b")),))
    dense = replace(manifest, write_groups=())
    assert manifest.digest() == dense.digest()
    assert manifest.write_groups_digest() != dense.write_groups_digest()
    reordered = replace(manifest, write_groups=(WriteGroup("layer", ("b", "a")),))
    assert manifest.write_groups_digest() == reordered.write_groups_digest()
    collective = replace(manifest, write_groups=(WriteGroup("layer", ("a", "b"), "tp"),))
    assert manifest.write_groups_digest() != collective.write_groups_digest()
    assert manifest.digest() == collective.digest()


@pytest.mark.parametrize(
    "groups",
    [
        (WriteGroup("", ("a",)),),
        (WriteGroup("layer", ([],)),),
        (WriteGroup("layer", ()),),
        (WriteGroup("layer", ("unknown",)),),
        (WriteGroup("layer", ("a", "a")),),
        (WriteGroup("layer", ("a",)), WriteGroup("layer", ("b",))),
        (WriteGroup("first", ("a",)), WriteGroup("second", ("a",))),
    ],
)
def test_write_groups_reject_missing_duplicate_and_overlapping_outputs(groups):
    """Invalid ownership groups fail before producer selection or allocation."""
    entry = ManifestEntry("a", "dit", "quant_output", (1,), torch.float32, (1,), 4, (), False)
    with pytest.raises(PreflightError, match="write group"):
        ExpectedManifest(1, (entry, replace(entry, name="b")), groups)


def test_final_manifest_digests_layout_without_write_provenance_or_live_objects():
    entry = FinalEntry("a", "dit", (2,), torch.float32, (1,), "host", "a", ("alias",), "self")
    tensor = torch.tensor([1.0, 2.0])
    final = FinalManifest(1, "expected", (entry,), _live={"a": (tensor,), "alias": (tensor,)})
    assert final.live("a")[0] is tensor is final.live("alias")[0]
    assert final.digest() == replace(final, entries=(replace(entry, written="shared"),), _live={}).digest()
    assert final.digest(("a",)) == final.digest()
    assert final.digest(()) == replace(final, entries=()).digest()
    assert final.digest() != replace(final, entries=(replace(entry, residency="device", storage_key=None),)).digest()
    with pytest.raises(FinalizeError, match="unknown"):
        final.digest(("missing",))
    with pytest.raises(FinalizeError, match="no live tensor"):
        final.live("missing")
    with pytest.raises(TypeError, match="cannot be pickled"):
        final.__reduce__()


@pytest.mark.parametrize("layout", ["empty", "expanded", "overlap"])
def test_storage_span_matches_backing_storage(layout):
    model = nn.Module()
    model.transformer = nn.Module()
    if layout == "expanded":
        tensor = torch.empty(1, 3).expand(4, 3)
    else:
        tensor = torch.empty_strided((0, 3) if layout == "empty" else (2, 3), (1, 1))
    model.transformer.register_buffer("data", tensor)
    (entry,) = expected_manifest(build_catalog(model)).entries
    assert entry.nbytes == tensor.untyped_storage().nbytes()


def test_digest_uses_sorted_names_and_qualified_dtype_across_insertion_orders():
    def project(order):
        model = nn.Module()
        for name in order:
            layer = nn.Module()
            layer.register_buffer("data", torch.empty(2, dtype=torch.float8_e4m3fn))
            setattr(model, name, layer)
        declare_components(model, [ComponentDecl(name, "other", name) for name in order])
        sources = {f"{name}.data": name for name in order}
        return expected_manifest(build_catalog(model, sources=sources))

    manifest = project(("z", "a"))
    assert manifest.digest() == project(("a", "z")).digest()
    assert [entry.name for entry in manifest.entries] == ["a.data", "z.data"]
    layouts = [{**asdict(entry), "dtype": "torch.float8_e4m3fn"} for entry in manifest.entries]
    assert manifest.digest() == metadata_digest({"version": 1, "entries": layouts})
