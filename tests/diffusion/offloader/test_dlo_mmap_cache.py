# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rank-local pinned checkpoint cache, exercised without a CUDA runtime."""

from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import vllm_omni.diffusion.offloader.distributed_layerwise_backend as dlo
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, TensorBinding
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.bank = nn.Parameter(torch.empty(2, 2, dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("bias", torch.empty(1, dtype=torch.float32))

    def forward(self):
        return self.bank.clone(), self.bias.clone()


def _backend(tmp_path, monkeypatch, budget, *, resident=2, device_type="cuda", contiguous=False):
    patch_offload_runtime(monkeypatch, dlo.current_omni_platform, synchronize=True)
    monkeypatch.setattr(dlo.current_omni_platform, "is_cuda", lambda: device_type == "cuda")
    monkeypatch.setattr(dlo.current_omni_platform, "is_npu", lambda: device_type == "npu")
    monkeypatch.setattr(dlo.current_omni_platform, "is_xpu", lambda: device_type == "xpu")
    monkeypatch.setattr(dlo.current_omni_platform, "is_musa", lambda: device_type == "musa")
    monkeypatch.setattr(dlo, "_configure_pinned_host_allocator", lambda: None)
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    return _build_backend(tmp_path, budget, resident, torch.device("cpu"), contiguous=contiguous)


def _build_backend(tmp_path, budget, resident, device, *, contiguous=False):
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    pipeline.transformer.blocks = nn.ModuleList(_Block() for _ in range(5))
    pipeline._offload_plan = OffloadPlan(
        block_attrs={"transformer": ("blocks",)},
        resident_dit_paths=frozenset({"transformer"}),
        mmap_cache_bytes=budget,
        immutable_component_paths=frozenset({"transformer"}),
    )
    path = str(tmp_path / "blocks.safetensors")
    tensors, bindings, expected = {}, {}, []
    for i in range(5):
        prefix = f"transformer.blocks.{i}."
        bank = torch.arange(16, dtype=torch.bfloat16).view(4, 4) + i * 16
        bias = torch.tensor([i + 0.5])
        tensors[prefix + "bank"], tensors[prefix + "bias"] = bank, bias

        def slice_bank(x):
            return x[2:].view(-1)[:4].view(2, 2) if contiguous else x[2:, ::2]

        bindings[prefix + "bank"] = TensorBinding(prefix + "bank", path, slice_bank)
        bindings[prefix + "bias"] = TensorBinding(prefix + "bias", path)
        expected.append((slice_bank(bank), bias))
    save_file(tensors, path)
    backend = dlo.DistributedLayerwiseOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            dp_size=4,
            dlo_use_allgather=False,
            dlo_resident_layers=resident,
        ),
        device,
        HostWeightPlan("checkpoint_mmap", bindings, frozenset({"transformer."})),
    )
    backend.enable(pipeline)
    return pipeline, backend, expected


@pytest.mark.parametrize(("budget", "count"), [(0, 0), (17, 0), (18, 1), (53, 2), (54, 3)])
def test_dlo_mmap_cache_uses_transformed_storage_and_restores(tmp_path, monkeypatch, budget, count):
    pipeline, backend, expected = _backend(tmp_path, monkeypatch, budget)
    (hooks,) = backend._all_hook_groups
    assert len(hooks) == 3
    assert sum(bool(hook.cpu_shards) for hook in hooks) == count
    for hook in hooks[:count]:
        monkeypatch.setattr(hook, "_stage_mmap_sources", lambda slot: pytest.fail("repacked cached block"))
    for _ in range(2):
        backend.load_resident_layers()
        try:
            for _ in range(3):
                for block, (bank, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
                    actual_bank, actual_bias = block()
                    assert torch.equal(actual_bank, bank)
                    assert torch.equal(actual_bias, bias)
        finally:
            backend.offload_resident_layers()
    backend.disable()
    assert all(not hook.cpu_shards for hook in hooks)
    for block, (bank, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
        assert torch.equal(block.bank, bank) and block.bank.stride() == bank.stride()
        assert torch.equal(block.bias, bias)


@pytest.mark.parametrize("device_type", ["musa", "npu", "xpu"])
def test_dlo_mmap_cache_is_available_on_accelerators(tmp_path, monkeypatch, device_type):
    pipeline, backend, expected = _backend(tmp_path, monkeypatch, 90, resident=0, device_type=device_type)
    (hooks,) = backend._all_hook_groups
    assert all(hook.cpu_shards for hook in hooks)
    for block, (bank, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
        actual_bank, actual_bias = block()
        assert torch.equal(actual_bank, bank) and torch.equal(actual_bias, bias)
    backend.shutdown()


def test_dlo_mmap_cache_allocation_failure_keeps_staging(tmp_path, monkeypatch):
    pipeline, backend, expected = _backend(tmp_path, monkeypatch, 0)
    (hooks,) = backend._all_hook_groups
    empty = torch.empty

    def fail_pinning(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("injected pinning failure")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pinning)
    backend._cache_streamed_dit(hooks, 54)
    assert all(not hook.cpu_shards for hook in hooks)
    for block, (bank, bias) in zip(pipeline.transformer.blocks[2:], expected[2:], strict=True):
        actual_bank, actual_bias = block()
        assert torch.equal(actual_bank, bank) and torch.equal(actual_bias, bias)
    backend.shutdown()


def test_dlo_mmap_cache_ineligible_transfers(tmp_path, monkeypatch):
    _, backend, _ = _backend(tmp_path, monkeypatch, 0)
    (hooks,) = backend._all_hook_groups
    plan = backend.host_weight_plan
    backend.host_weight_plan = replace(plan, backing_kind="host_weight_runtime")
    backend._cache_streamed_dit(hooks, 54)
    backend.host_weight_plan = plan
    backend.config.pin_cpu_memory = False
    backend._cache_streamed_dit(hooks, 54)
    backend.config = OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, dlo_use_allgather=True)
    backend._cache_streamed_dit(hooks, 54)
    assert all(not hook.cpu_shards for hook in hooks)
    backend.shutdown()


def test_cached_weights_remain_guarded_until_disable(tmp_path, monkeypatch):
    pipeline, backend, expected = _backend(tmp_path, monkeypatch, 90, resident=0)
    assert pipeline._dlo_residency_controller is backend and not backend.has_resident_layers
    (hooks,) = backend._all_hook_groups
    assert all(hook.cpu_shards for hook in hooks)
    for block, (bank, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
        actual_bank, actual_bias = block()
        assert torch.equal(actual_bank, bank) and torch.equal(actual_bias, bias)

    def fail_restore():
        raise RuntimeError("injected restore failure")

    with monkeypatch.context() as fault:
        fault.setattr(hooks[0], "restore_next_block_to_cpu", fail_restore)
        with pytest.raises(RuntimeError, match="injected restore failure"):
            backend.disable()
    assert pipeline._dlo_residency_controller is backend
    assert all(hook.cpu_shards and hook._prev_hook is not None for hook in hooks)
    backend.disable()
    assert pipeline._dlo_residency_controller is None
    assert all(not hook.cpu_shards and hook._prev_hook is None for hook in hooks)


def test_cache_rejects_mutable_and_fully_resident_stacks(tmp_path, monkeypatch):
    pipeline, backend, _ = _backend(tmp_path, monkeypatch, 90, resident=0)
    backend.disable()
    with monkeypatch.context() as fault:
        fault.setattr(pipeline, "_offload_plan", replace(pipeline._offload_plan, immutable_component_paths=frozenset()))
        with pytest.raises(ValueError, match="immutable"):
            backend.enable(pipeline)
    backend.config.dlo_resident_layers = len(pipeline.transformer.blocks)
    with pytest.raises(ValueError, match="streamed"):
        backend.enable(pipeline)
    assert not backend.enabled
    assert pipeline._dlo_residency_controller is None


def test_cache_only_shutdown_releases_the_prefetched_slot(tmp_path, monkeypatch):
    pipeline, backend, _ = _backend(tmp_path, monkeypatch, 90, resident=0)
    blocks = pipeline.transformer.blocks
    for block in blocks:
        block()
    assert blocks[0].bank.numel() and blocks[0].bias.numel()
    backend.shutdown()
    assert pipeline._dlo_residency_controller is None
    assert all(not b.bank.numel() and not b.bias.numel() for b in blocks)


@pytest.mark.parametrize("pinned", [True, False])
def test_checkpoint_registration_covers_local_views_and_rolls_back(tmp_path, monkeypatch, pinned):
    monkeypatch.setenv("VLLM_OMNI_DLO_REGISTER_CHECKPOINT_MMAP", "1")
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    events = []
    registered: set[int] = set()
    monkeypatch.setattr(dlo, "_ACTIVE_MMAP_REGISTRATIONS", [])

    class Registration:
        total_bytes = 4096
        region_count = 1

        def verify_ranges(self, regions):
            if not pinned:
                raise dlo.HostRegistrationError("not pinned")

        def close(self):
            events.append("close")
            return ()

    def register(regions, **kwargs):
        registered.update(region.address for region in regions)
        assert sorted(region.length for region in regions) == [4] * 5 + [8] * 5
        events.append("register")
        return Registration()

    monkeypatch.setattr(dlo, "register_host_mappings", register)
    pipeline, backend, expected = _backend(tmp_path, monkeypatch, 0, contiguous=True)
    assert events == (["register"] if pinned else ["register", "close"])
    if pinned:
        monkeypatch.setattr(
            dlo.DistributedLayerwiseOffloadHook, "_pack_mmap_sources", lambda *a: pytest.fail("unexpected staging")
        )
    for _ in range(2):
        backend.load_resident_layers()
        for block, (bank, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
            values = block()
            assert torch.equal(values[0], bank) and torch.equal(values[1], bias)
        backend.offload_resident_layers()
    if pinned:
        with monkeypatch.context() as fault:
            fault.setattr(Registration, "close", lambda self: ("busy",))
            with pytest.raises(dlo.HostRegistrationCleanupError, match="failed to unregister"):
                backend.disable()
        ((_, retained),) = dlo._ACTIVE_MMAP_REGISTRATIONS
        assert {view.data_ptr() for view in retained} == registered
    backend.disable()
    assert not dlo._ACTIVE_MMAP_REGISTRATIONS
    assert events == ["register", "close"]
    for block, (bank, _) in zip(pipeline.transformer.blocks, expected, strict=True):
        assert torch.equal(block.bank, bank)


@pytest.mark.parametrize("flag,budget,contiguous", [("1", 0, False), ("0", 0, True), ("1", 54, True)])
def test_checkpoint_registration_preserves_staging_paths(tmp_path, monkeypatch, flag, budget, contiguous):
    monkeypatch.setenv("VLLM_OMNI_DLO_REGISTER_CHECKPOINT_MMAP", flag)
    monkeypatch.setattr(dlo, "register_host_mappings", lambda *a, **kw: pytest.fail("unexpected registration"))
    _, backend, _ = _backend(tmp_path, monkeypatch, budget, contiguous=contiguous)
    backend.disable()
