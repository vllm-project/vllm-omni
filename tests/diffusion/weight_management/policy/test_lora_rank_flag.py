# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Public dynamic LoRA ranks reach actual committed slots and native manager serving."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import get_args

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import VllmConfig
from vllm.config.lora import MaxLoRARanks
from vllm.lora.request import LoRARequest

from tests.diffusion.weight_management.fakes import FakeHostStorage, make_startup_context
from tests.diffusion.weight_management.loader import test_overlay as overlays
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.config.omni_config import _DiffusionConfigProjection
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.weight_management.components import weight_generation
from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
from vllm_omni.diffusion.weight_management.offload import create_offloader, transaction
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.manager import LoRAManager

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
tp_one = overlays.tp_one
RANKS = tuple(get_args(MaxLoRARanks))


def _config(boundary, **values):
    """Exercise the existing raw projection or terminal public configuration boundary."""
    values = {"weight_backend": "unified", "dtype": torch.float32, **values}
    return (
        _DiffusionConfigProjection.from_kwargs(**values) if boundary == "projection" else OmniDiffusionConfig(**values)
    )


@pytest.mark.parametrize("boundary", ["projection", "terminal"])
@pytest.mark.parametrize("rank", RANKS)
def test_public_rank_accepts_each_upstream_literal(boundary, rank):
    """Public acceptance follows the authoritative enum rather than manager rounding or extensions."""
    config = _config(boundary, max_lora_rank=rank)
    assert config.max_lora_rank == rank and type(config.max_lora_rank) is int
    assert config.max_cpu_loras == 1


@pytest.mark.parametrize("boundary", ["projection", "terminal"])
@pytest.mark.parametrize("rank", [True, False, 0, -1, 7, 8.0, "8", [], {}, 768, 1024])
def test_public_rank_rejects_unsupported_values_without_coercion(boundary, rank):
    """P30 reports the public flag and original value before any dataclass coercion."""
    with pytest.raises(ConfigError) as error:
        _config(boundary, max_lora_rank=rank, stage_id=7)
    assert error.value.what == f"--diffusion-max-lora-rank must be one of {RANKS}; got {rank!r}"
    assert error.value.stage_id == 7


@pytest.mark.parametrize("boundary", ["projection", "terminal"])
def test_default_and_legacy_rank_behavior_stays_explicit(boundary):
    """None keeps the default disabled while the legacy selector retains P01."""
    assert _config(boundary).max_lora_rank is None
    with pytest.raises(ConfigError, match="max_lora_rank requires --weight-backend unified"):
        _config(boundary, weight_backend="legacy", max_lora_rank=8)
    assert _config(boundary, weight_backend="legacy").max_lora_rank is None


def test_valid_rank_reaches_existing_preshard_gate():
    """Enabling public ranks must not bypass P28 or the preserved LoRA/quantization restrictions."""
    with pytest.raises(ConfigError, match="does not support dynamic LoRA \\(max_lora_rank\\)"):
        _config("terminal", max_lora_rank=8, hsdp_weight_load_strategy="pre_sharded")
    assert _config("terminal", max_lora_rank=8, hsdp_weight_load_strategy="full").max_lora_rank == 8


def test_parsing_rank_and_distill_options_reads_no_adapter_files(monkeypatch):
    """Rank and backend validation never resolves adapter headers or payloads during parsing."""
    from vllm_omni.diffusion.weight_management.loader import overlay

    def forbidden(*args, **kwargs):
        """Any adapter resolution here would be premature IO."""
        pytest.fail("argument parsing read an adapter")

    monkeypatch.setattr(overlay, "get_adapter_absolute_path", forbidden)
    monkeypatch.setattr(overlay.PEFTHelper, "from_local_dir", forbidden)
    for backend in ("peft", "distill"):
        assert _config("terminal", max_lora_rank=8, lora_backend=backend, lora_path="not-opened").max_lora_rank == 8


def _model(root):
    """Use the real house tiny pipeline and its supported metadata-only CPU linear fallback."""
    model = overlays.OverlayPipeline(root)
    base = model.transformer.first
    base._cpu_skip_gemm_dispatch = True
    base.quant_method.process_weights_after_loading(base)
    return model


@contextmanager
def _loaded(config, root, monkeypatch):
    """Run real construction, reading, transaction, finalization, slot commit and Worker manager wiring."""
    monkeypatch.setattr(
        transaction,
        "current_omni_platform",
        SimpleNamespace(empty_cache=lambda: None, get_free_memory=lambda device: 1_000_000),
    )
    context = replace(make_startup_context(), od_config=config, vllm_config=VllmConfig())
    loader = UnifiedLoader(context)
    monkeypatch.setattr(loader, "_construct", lambda: _model(root))
    loading = runtime = worker = None
    try:
        model, catalog = loader.build_structure()
        offloader = create_offloader(context)
        plan = offloader.plan(catalog, topology(), None)
        plan.bind_groups({})
        preflight = loader.preflight(catalog, plan)
        assert all("lora_" not in entry.name for entry in preflight.expected_manifest.entries)
        assert all(parameter.is_meta for parameter in model.parameters())
        assert not catalog.bound_overlay_slots
        if config.max_lora_rank or config.lora_path:
            with pytest.raises(ValueError, match="committed"):
                LoRAManager(model, context.device, config.dtype, catalog=catalog)
        storage = FakeHostStorage()
        loading = offloader.prepare_materialization(model, plan, storage)
        loader.write(model, storage, loading)
        final = loader.finalize(model, storage)
        loader.close()
        runtime = loading.commit(final)
        worker = object.__new__(DiffusionWorker)
        worker.model_runner = SimpleNamespace(pipeline=model)
        worker.lora_manager = None
        worker.od_config = config
        worker.device = context.device
        worker.vllm_config = context.vllm_config
        worker.init_lora_manager()
        yield model, catalog, runtime, worker
    finally:
        if worker is not None and worker.lora_manager is not None:
            worker.lora_manager.close()
        if runtime is not None:
            runtime.close()
        elif loading is not None:
            loading.abort()
        loader.close()


def test_public_config_preflight_is_metadata_only(unified, tmp_path, monkeypatch):
    """A valid public rank reaches header planning with only meta parameters and meta slots."""
    save_file({"first.weight": torch.zeros(4, 3)}, tmp_path / "base.safetensors")
    config = _config("terminal", model=str(tmp_path), max_lora_rank=8, lora_path="not-opened")
    context = replace(make_startup_context(), od_config=config, vllm_config=VllmConfig())
    loader = UnifiedLoader(context)
    monkeypatch.setattr(loader, "_construct", lambda: _model(tmp_path))
    monkeypatch.setattr(NativeReader, "_read", lambda *args: pytest.fail("preflight materialized payload"))
    try:
        model, catalog = loader.build_structure()
        loader.preflight(catalog, None)
        assert catalog.dynamic_lora.slot_rank == 8 and catalog.dynamic_lora.from_flag
        assert all(parameter.is_meta for parameter in model.parameters())
        assert all(tensor.is_meta for tensor in loader._overlay.overlay_tensors)
        assert not catalog.bound_overlay_slots
    finally:
        loader.close()


@pytest.mark.parametrize("mode", ["explicit", "inferred", "distill"])
def test_public_config_serves_from_actual_committed_slots(unified, tmp_path, monkeypatch, mode):
    """Explicit/header-inferred/distilled configurations activate and unload real adapters without replacing slots."""
    save_file({"first.weight": torch.zeros(4, 3)}, tmp_path / "base.safetensors")
    startup, a0, b0 = overlays.adapter(tmp_path, "startup", 3)
    path, a, b = overlays.adapter(tmp_path, "runtime", 2)
    oversize, _, _ = overlays.adapter(tmp_path, "oversize", 16)
    config = _config(
        "terminal",
        model=str(tmp_path),
        max_lora_rank=None if mode == "inferred" else 8,
        lora_path=startup if mode != "explicit" else None,
        lora_backend="distill" if mode == "distill" else "peft",
        lora_scale=0.5 if mode == "inferred" else 1.0,
        max_cpu_loras=2,
    )
    with _loaded(config, tmp_path, monkeypatch) as (model, catalog, runtime, worker):
        assert catalog.dynamic_lora.slot_rank == 8
        assert catalog.dynamic_lora.from_flag is (mode != "inferred")
        if mode == "inferred":
            assert catalog.dynamic_lora.startup_adapter == startup
        slots = tuple(catalog.bound_overlay_slots.values())
        addresses = tuple((id(value), value.data_ptr()) for value in slots)
        assert slots and all(not value.is_meta for value in slots)
        tree = tuple((name, id(module)) for name, module in model.named_modules())
        manager = worker.lora_manager
        assert isinstance(manager, LoRAManager)
        worker.init_lora_manager()
        assert worker.lora_manager is manager
        x = torch.tensor([[1.0, 2.0, 3.0]])
        fused = b0 @ a0 if mode == "distill" else torch.zeros(4, 3)
        initial = 1 if mode == "inferred" else 0
        assert weight_generation(model) == initial
        registered = manager.list_adapters()
        with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
            worker.add_lora(LoRARequest("oversize", 99, oversize))
        assert manager.list_adapters() == registered and weight_generation(model) == initial
        with runtime.execution():
            expected = x @ fused.T + ((x @ a0.T) @ b0.T * 0.5 if mode == "inferred" else 0)
            torch.testing.assert_close(model.transformer.first(x), expected)
        request = LoRARequest("runtime", 2, path)
        assert worker.add_lora(request)
        assert weight_generation(model) == initial
        manager.set_active_adapter(request, 0.5)
        assert weight_generation(model) == initial + 1
        with runtime.execution():
            torch.testing.assert_close(model.transformer.first(x), x @ fused.T + (x @ a.T) @ b.T * 0.5)
        assert manager.remove_adapter(2)
        assert weight_generation(model) == initial + 2
        with runtime.execution():
            torch.testing.assert_close(model.transformer.first(x), x @ fused.T)
        assert addresses == tuple((id(value), value.data_ptr()) for value in catalog.bound_overlay_slots.values())
        assert tree == tuple((name, id(module)) for name, module in model.named_modules())


def test_none_disables_real_worker_manager_and_rejects_adapter_requests(unified, tmp_path, monkeypatch):
    """Disabled public defaults reject add and execution before any adapter payload can be opened."""
    save_file({"first.weight": torch.zeros(4, 3)}, tmp_path / "base.safetensors")
    config = _config("terminal", model=str(tmp_path))
    with _loaded(config, tmp_path, monkeypatch) as (model, catalog, runtime, worker):
        assert catalog.dynamic_lora is None and not catalog.overlay_slots
        assert worker.lora_manager is None
        with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
            LoRAManager(model, worker.device, config.dtype, catalog=catalog)
        request = LoRARequest("disabled", 2, "not-opened")
        with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
            worker.add_lora(request)
        prompt = OmniDiffusionRequest("test", OmniDiffusionSamplingParams(lora_request=request, seed=0), "disabled")
        with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
            worker.execute_model(prompt, config)
