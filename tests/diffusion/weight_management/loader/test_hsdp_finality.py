# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HSDP layout preparation reaches real final-manifest validation and runtime."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod

from tests.diffusion.weight_management.loader import test_hsdp_loader as fixtures
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.weight_management.loader.quant import (
    QuantizationSpec,
    QuantOutputSpec,
    register_quantization_method,
)
from vllm_omni.diffusion.weight_management.offload import transaction
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
hsdp_loader = fixtures.hsdp_loader


class MetadataKernel:
    """Provide the same live weight accessor that the existing HSDP helper adapts."""

    def _get_layer_params(self, layer):
        """Read only the layer's current parameter object."""
        return layer.weight, None, None, None


class MetadataMethod(Fp8PerTensorOnlineLinearMethod):
    """Exercise the real FP8 layout helper with a CPU-only metadata driver."""

    def __init__(self):
        """Avoid kernel selection; no FP8 execution claim is made by this driver."""
        self.fp8_linear = MetadataKernel()

    def process_weights_after_loading(self, layer):
        """Produce the documented transposed layout using ordinary CPU tensors."""
        layer.weight = nn.Parameter(layer.weight.detach().t(), requires_grad=False)


def output_specs(layer):
    """Declare the method's layout independently of the final FSDP preparation."""
    n, k = layer.weight.shape
    return QuantizationSpec(
        ("weight",), (QuantOutputSpec("weight", (k, n), torch.float32, (1, k)),), "metadata-transpose-v1"
    )


class Storage(fixtures.NoHostStorage):
    """Release test-only manifest references through the real transaction ledger."""

    def close(self):
        """Own no host bytes."""
        self.manifest = None


def test_hsdp_quant_layout_preparation_commits_truthful_manifest(hsdp_loader, monkeypatch, tmp_path):
    """Actual FP8 layout preparation must be declared before Offloader validates handoff."""
    loader, _ = hsdp_loader
    construct = loader._construct

    def pipeline():
        """Keep the existing declaration owner while installing a rectangular layer."""
        model = construct()
        model.transformer.block = nn.Linear(3, 4, bias=False)
        model.transformer.block.quant_method = MetadataMethod()
        return model

    register_quantization_method(MetadataMethod, output_specs)
    monkeypatch.setattr(loader, "_construct", pipeline)
    monkeypatch.setattr(fixtures.DiT, "load_weights", None)
    monkeypatch.setattr(
        transaction,
        "current_omni_platform",
        SimpleNamespace(empty_cache=lambda: None, get_free_memory=lambda device: 1_000_000),
    )
    values = torch.arange(12.0).reshape(4, 3)
    save_file({"block.weight": values, "root_weight": torch.tensor([13.0, 17.0])}, tmp_path / "model.safetensors")
    model, catalog = loader.build_structure()
    offloader = UnifiedOffloader(loader.ctx)
    plan = offloader.plan(catalog, topology(fs=1), None)
    plan.bind_groups({})
    loader.preflight(catalog, plan)
    storage = Storage()
    loading = offloader.prepare_materialization(model, plan, storage)
    runtime = None
    try:
        loader.write(model, storage, loading)
        final = loader.finalize(model, storage)
        runtime = loading.commit(final)
        assert "transformer.block.weight" in catalog.entries["nested"].finalize_replaced
        assert model.transformer.block._omni_fp8_fsdp_row_major
        assert torch.equal(model.transformer.block.weight.to_local(), values)
        with runtime.execution(), runtime.grad_mode():
            assert not torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
        assert all(entry.fully_resident is False for entry in catalog.entries.values())
    finally:
        if runtime is not None:
            runtime.close()
        loading.abort()
