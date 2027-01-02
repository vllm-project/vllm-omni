# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.lora.request import LoRARequest

from tests.diffusion.weight_management.fakes import FakeHostStorage, make_startup_context
from tests.diffusion.weight_management.loader.test_overlay import OverlayPipeline, adapter
from tests.diffusion.weight_management.loader.test_quant_gpu import native_config as _native_config
from tests.diffusion.weight_management.offload.conftest import topology
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.weight_management.components import weight_generation
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload import create_offloader
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend
from vllm_omni.lora.manager import LoRAManager
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]
native_config = _native_config


def test_cuda_commit_activation_padding_and_addresses(tmp_path, monkeypatch, native_config):
    device = current_omni_platform.get_torch_device(0)
    save_file({"first.weight": torch.zeros(4, 3)}, tmp_path / "base.safetensors")
    path4, a4, b4 = adapter(tmp_path, "rank4", 4)
    path2, a2, b2 = adapter(tmp_path, "rank2", 2)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        dtype=torch.float32,
        parallel_config=None,
        quantization_config=None,
        max_lora_rank=8,
        lora_path=None,
    )
    context = replace(make_startup_context(), od_config=config, vllm_config=native_config, device=device)
    loader = UnifiedLoader(context)
    monkeypatch.setattr(loader, "_construct", lambda: OverlayPipeline(tmp_path))
    runtime = manager = None
    transaction = None
    try:
        model, catalog = loader.build_structure()
        assert all(
            tensor.is_meta
            for tensor in (*model.transformer.first.lora_a_stacked, *model.transformer.first.lora_b_stacked)
        )
        wrappers = tuple((name, id(layer)) for name, layer in model.named_modules())
        offloader = create_offloader(context)
        plan = offloader.plan(catalog, topology(), None)
        plan.bind_groups({})
        preflight = loader.preflight(catalog, plan)
        assert all("lora_" not in entry.name for entry in preflight.expected_manifest.entries)
        storage = FakeHostStorage()
        transaction = offloader.prepare_materialization(model, plan, storage)
        loader.write(model, storage, transaction)
        final = loader.finalize(model, storage)
        loader.close()
        runtime = transaction.commit(final)
        slots = tuple(catalog.bound_overlay_slots.values())
        addresses = tuple((id(tensor), tensor.data_ptr()) for tensor in slots)
        assert all(tensor.device == device and not tensor.is_meta for tensor in slots)
        parameter = model.transformer.first.base_layer.weight
        base_identity = id(parameter), parameter.data_ptr()
        manager = LoRAManager(model, device, torch.float32, max_cached_adapters=2, catalog=catalog)
        x = torch.tensor([[1.0, 2.0, 3.0]], device=device)
        for index, (path, a, b) in enumerate(((path4, a4, b4), (path2, a2, b2)), 1):
            manager.set_active_adapter(LoRARequest(str(index), index, path))
            assert weight_generation(model) == index
            with runtime.execution():
                torch.testing.assert_close(model.transformer.first(x), (x @ a.to(device).T) @ b.to(device).T)
        assert not model.transformer.first.lora_a_stacked[0][0, 0, 2:].any()
        assert not model.transformer.first.lora_b_stacked[0][0, 0, :, 2:].any()
        manager.remove_adapter(2)
        assert weight_generation(model) == 3
        with runtime.execution():
            torch.testing.assert_close(model.transformer.first(x), torch.zeros(1, 4, device=device))
        assert addresses == tuple((id(tensor), tensor.data_ptr()) for tensor in slots)
        for slot in catalog.overlay_slots:
            kind, index = slot.name[len(slot.layer) + 1 :].split(".")
            assert (
                getattr(model.get_submodule(slot.layer), kind + "_stacked")[int(index)]
                is catalog.bound_overlay_slots[slot.name]
            )
        assert base_identity == (id(parameter), parameter.data_ptr())
        assert wrappers == tuple((name, id(layer)) for name, layer in model.named_modules())
    finally:
        if manager is not None:
            manager.close()
        if runtime is not None:
            runtime.close()
        elif transaction is not None:
            transaction.abort()
        loader.close()
        clear_process_weight_backend(owner=owner)
