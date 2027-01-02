# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observed tensor peaks follow real storage lifetimes and quantized component writes."""

import gc
import logging
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.diffusion.weight_management.loader import test_quant as fixtures
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.quant import (
    QuantizationSpec,
    QuantOutputSpec,
    register_quantization_method,
)
from vllm_omni.diffusion.weight_management.loader.reader import LazyTensor, _SlicePlan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
quant_loader = fixtures.quant_loader


def _peak(permanent=()):
    """Use CPU as the execution device to test real allocation lifetimes cheaply."""
    from vllm_omni.diffusion.weight_management.loader.transient import WriteTransientPeak

    return WriteTransientPeak(torch.device("cpu"), permanent)


def _events(caplog):
    """Read only the required producer's public event fields."""
    return [
        dict(field.split("=", 1) for field in record.getMessage().split("write_transient_peak ", 1)[1].split())
        for record in caplog.records
        if "write_transient_peak " in record.getMessage()
    ]


def test_views_count_backing_storage_once_without_retaining_it():
    """A strided allocation survives its original tensor only while a real view exists."""
    permanent = torch.empty(64)
    peak = _peak((permanent,))
    with peak.scope("first"):
        value = torch.empty_strided((2, 3), (8, 2))
        view = value[:1]
        weak = StorageWeakRef(value.untyped_storage())
        permanent.zero_()
        assert peak.peaks["first"] == 52
        del value
        gc.collect()
        assert not weak.expired()
        del view
        gc.collect()
        assert weak.expired()
        replacement = torch.empty(4)
        assert peak.peaks["first"] == 52
        del replacement
    with peak.scope("second"):
        other = torch.empty(2)
        assert peak.peaks == {"first": 52, "second": 8}
        del other


def test_meta_fake_empty_and_storage_less_wrappers_do_not_count():
    """Advertised shape/device is insufficient evidence of an allocated execution-device storage."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    meta = torch.empty(2, device="meta")
    lazy = LazyTensor(_SlicePlan(meta, meta), lambda plan: pytest.fail("observation read a lazy payload"))
    with FakeTensorMode():
        fake = torch.empty(1024)
    peak = _peak()
    with peak.scope("empty", (meta, lazy, fake)):
        torch.empty(0)
        torch.empty(1024, device="meta")
    assert peak.peaks == {"empty": 0}


def test_nested_lazy_scratch_is_observed_before_release():
    """The resumed observer sees short-lived actual reader scratch without duplicating destinations."""
    destination = torch.empty(2)
    peak = _peak((destination,))
    weak = []

    def read(plan):
        """Hold scratch across the real payload operation, then release it before copy returns."""
        scratch = torch.empty(1024)
        weak.append(StorageWeakRef(scratch.untyped_storage()))
        return torch.ones(2) * 2

    meta = torch.empty(2, device="meta")
    with peak.scope("dit"):
        destination.copy_(LazyTensor(_SlicePlan(meta, meta), read))
    assert destination.tolist() == [2, 2]
    assert peak.peaks == {"dit": 4112}
    assert all(reference.expired() for reference in weak)


def test_failed_scope_restores_observation_context():
    """Unwinding one layer cannot attribute later allocations or reads to that component."""
    peak = _peak()
    with pytest.raises(ValueError, match="stop"):
        with peak.scope("failed"):
            value = torch.empty(4)
            del value
            raise ValueError("stop")
    meta = torch.empty(2, device="meta")
    outside = torch.empty(2)
    outside.copy_(LazyTensor(_SlicePlan(meta, meta), lambda plan: torch.ones(2)))
    with peak.scope("next"):
        value = torch.empty(2)
        del value
    assert peak.peaks == {"failed": 16, "next": 8}


@pytest.mark.parametrize("meta", [False, True])
def test_quantized_write_emits_actual_peak_once_with_published_preweight_bound(quant_loader, monkeypatch, caplog, meta):
    """A real registered method's short scratch is observed even for a no-read meta consumer."""
    caplog.set_level(logging.INFO, logger="vllm_omni.diffusion.weight_management.loader")
    original = fixtures.TinyMethod.process_weights_after_loading
    weak = []

    def process(method, layer):
        """Retain a measurable temporary only during the real method invocation."""
        scratch = torch.empty(128)
        weak.append(StorageWeakRef(scratch.untyped_storage()))
        original(method, layer)

    monkeypatch.setattr(fixtures.TinyMethod, "process_weights_after_loading", process)
    model, catalog = quant_loader.build_structure()
    catalog.write_transient = replace(catalog.write_transient, quant_layer_bytes=9999)
    preflight = quant_loader.preflight(catalog, None)
    storage = fixtures.Storage(preflight.expected_manifest)
    if meta:
        storage.views = {
            entry.name: torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
            for entry in preflight.expected_manifest.entries
        }
        monkeypatch.setattr(preflight.reader_state, "_read", lambda *args: pytest.fail("meta consumer read payload"))
    quant_loader.write(model, storage, fixtures.Transaction(storage))
    if not meta:
        quant_loader.finalize(model, storage)
    (event,) = _events(caplog)
    assert event["component"] == "dit"
    assert 512 < int(event["peak_bytes"]) < int(event["quant_layer_bytes"]) == 9999
    assert all(reference.expired() for reference in weak)
    assert model.part.processed and model.part.input_scale is None
    if meta:
        assert all(tensor.is_meta for tensor in model.part.parameters())
        assert set(storage.notes) == {entry.name for entry in preflight.expected_manifest.entries}


class EmptyMethod:
    """A registered zero-sized identity transform with no tensor scratch."""

    def process_weights_after_loading(self, layer):
        """Initialize ordinary runtime state without allocating tensors."""
        layer.processed = True


def _empty_spec(layer):
    """Declare the exact empty final layout using the normal quantization registry."""
    weight = layer.weight
    return QuantizationSpec(
        ("weight",), (QuantOutputSpec("weight", tuple(weight.shape), weight.dtype, tuple(weight.stride())),), "empty-v1"
    )


class QuantParts(nn.Module):
    """Independent actual components share the generic writer but retain separate peaks."""

    def __init__(self, root, empty=False):
        """Declare one empty or two ordinary quantized checkpoint bindings."""
        super().__init__()
        declarations = []
        for name, shape in (("left", (0, 2)),) if empty else (("left", (2, 3)), ("right", (1, 2))):
            part = nn.Module()
            part.weight = nn.Parameter(torch.empty(shape), requires_grad=False)
            part.weight.weight_loader = default_weight_loader
            part.quant_method = EmptyMethod() if empty else fixtures.TinyMethod()
            setattr(self, name, part)
            declarations.append(ComponentDecl(name, "dit", name))
            declare_weights(part, sources=WeightSource(str(root), files=(name + ".safetensors",)))
        declare_components(self, tuple(declarations))


@pytest.mark.parametrize("empty", [False, True])
def test_component_events_include_zero_and_actual_output_scratch_beyond_preweights(
    quant_loader, monkeypatch, caplog, empty
):
    """Events distinguish measured simultaneous storage from the catalog's preweights-only allowance."""
    caplog.set_level(logging.INFO, logger="vllm_omni.diffusion.weight_management.loader")
    register_quantization_method(EmptyMethod, _empty_spec)
    root = Path(quant_loader.ctx.od_config.model)
    for name, shape in (("left", (0, 2)),) if empty else (("left", (2, 3)), ("right", (1, 2))):
        save_file({"weight": torch.ones(shape)}, root / (name + ".safetensors"))
    monkeypatch.setattr(quant_loader, "_construct", lambda: QuantParts(root, empty))
    model, catalog = quant_loader.build_structure()
    preflight = quant_loader.preflight(catalog, None)
    storage = fixtures.Storage(preflight.expected_manifest)
    quant_loader.write(model, storage, fixtures.Transaction(storage))
    quant_loader.finalize(model, storage)
    events = {event["component"]: event for event in _events(caplog)}
    assert len(_events(caplog)) == len(events) == (1 if empty else 2)
    if empty:
        assert events == {"left": {"component": "left", "peak_bytes": "0", "quant_layer_bytes": "0"}}
    else:
        assert set(events) == {"left", "right"}
        assert all(
            int(event["quant_layer_bytes"]) == catalog.write_transient.quant_layer_bytes == 24
            for event in events.values()
        )
        assert int(events["left"]["peak_bytes"]) > 24
        assert int(events["right"]["peak_bytes"]) < int(events["left"]["peak_bytes"])
