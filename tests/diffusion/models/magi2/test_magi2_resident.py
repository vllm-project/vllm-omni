# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 immutable DLO storage across ordinary and interrupted requests."""

from dataclasses import replace
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn

import vllm_omni.diffusion.offloader.distributed_layerwise_backend as dlo
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, TensorBinding
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline
from vllm_omni.diffusion.models.magi2.weight_loading import Magi2WeightsMixin, resident_offload_plan
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _config(**overrides):
    config = dict(
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        dlo_resident_layers=2,
        enable_sleep_mode=False,
        dtype=torch.bfloat16,
        quantization_config=None,
        weight_transfer_config=None,
        lora_application="runtime",
        lora_path=None,
    )
    return SimpleNamespace(**{**config, **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {"dlo_resident_layers": 0},
        {"enable_distributed_layerwise_offload": False},
        {"enable_sleep_mode": True},
        {"weight_transfer_config": {}},
        {"dtype": torch.float16},
        {"quantization_config": object()},
        {"lora_application": "merged"},
        {"lora_path": "adapter"},
    ],
)
def test_reject_unsafe_retention(overrides):
    plan = OffloadPlan()
    config = _config(**overrides)
    assert resident_offload_plan(config, plan, False) is plan
    with pytest.raises(ValueError, match="magi2_dlo_retain_resident"):
        resident_offload_plan(config, plan, True)


def test_retention_needs_explicit_opt_in():
    plan = OffloadPlan()
    with pytest.raises(ValueError, match="bool"):
        resident_offload_plan(_config(), plan, "false")
    retained = resident_offload_plan(_config(), plan, True)
    assert not plan.retain_resident_storage
    assert retained.retain_resident_storage
    assert not retained.independently_managed_submodules
    assert retained.immutable_component_paths == {"transformer"}
    with pytest.raises(ValueError, match="merged"):
        Magi2WeightsMixin()._validate_diffusion_lora_load()


def _enable(tmp_path, monkeypatch):
    patch_offload_runtime(monkeypatch, dlo.current_omni_platform, synchronize=True)
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    layers = nn.ModuleList(nn.Linear(2, 2, bias=False, dtype=torch.bfloat16) for _ in range(5))
    pipeline.transformer.layers = layers
    plan = OffloadPlan(block_attrs={"transformer": ("layers",)}, resident_dit_paths=frozenset({"transformer"}))
    pipeline._offload_plan = resident_offload_plan(_config(), plan, True)
    config = OffloadConfig(
        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
        dp_size=4,
        dlo_use_allgather=False,
        dlo_resident_layers=2,
        pin_cpu_memory=False,
    )
    with monkeypatch.context() as fault:
        fault.setattr(pipeline, "_offload_plan", replace(plan, retain_resident_storage=True))
        with pytest.raises(ValueError, match="immutable"):
            resolve_offload_plan(pipeline, config)
    path = str(tmp_path / "weights.safetensors")
    banks = {
        f"transformer.layers.{i}.weight": torch.arange(16, dtype=torch.bfloat16).view(8, 2) + i * 16
        for i in range(len(layers))
    }
    save_file(banks, path)
    bindings = {key: TensorBinding(key, path, lambda source: source[4:6]) for key in banks}
    backend = dlo.DistributedLayerwiseOffloadBackend(
        config, torch.device("cpu"), HostWeightPlan("checkpoint_mmap", bindings, frozenset({"transformer."}))
    )
    backend.enable(pipeline)
    assert backend.retains_resident_storage
    assert backend._resident_layer_group.rank_local_mmap
    return pipeline, backend, [bank[4:6] for bank in banks.values()]


@pytest.mark.parametrize("shutdown", [False, True])
@torch.no_grad()
def test_resident_mmap_rebind_and_release(tmp_path, monkeypatch, shutdown):
    pipeline, backend, expected = _enable(tmp_path, monkeypatch)
    group = backend._resident_layer_group
    layers = pipeline.transformer.layers
    copy = Mock(wraps=group._copy_to_device)
    monkeypatch.setattr(group, "_copy_to_device", copy)
    for request in range(3):
        backend.load_resident_layers()
        for _ in range(1 if request == 0 else 2):
            for layer, weight in zip(layers, expected, strict=True):
                actual = layer(torch.eye(2, dtype=torch.bfloat16))
                assert torch.equal(actual.view(torch.int16), weight.T.view(torch.int16))
        if request < 2:
            backend.offload_resident_layers()
            assert all(layer.weight.numel() == 0 for layer in layers[:2])
            assert group._gpu_buffers
    assert copy.call_count == 1
    if shutdown:
        (hooks,) = backend._all_hook_groups
        assert layers[2].weight.numel() > 0
        backend.shutdown()
        assert all(layer.weight.numel() == 0 for layer in layers)
        assert all(hook._prev_hook is None for hook in hooks)
    else:
        backend.disable()
        for layer, weight in zip(layers, expected, strict=True):
            assert torch.equal(layer.weight, weight)
        layers[0].weight.fill_(3)
        backend.enable(pipeline)
        backend.load_resident_layers()
        assert torch.all(layers[0].weight == 3)
        backend.disable()
    assert not group._gpu_buffers
    assert pipeline._dlo_residency_controller is None
    assert not backend.retains_resident_storage


def test_explicit_release_discards_an_already_unbound_copy(tmp_path, monkeypatch):
    pipeline, backend, _ = _enable(tmp_path, monkeypatch)
    backend.load_resident_layers()
    backend.offload_resident_layers()
    group = backend._resident_layer_group
    assert group._gpu_buffers and not group.loaded
    backend.offload_resident_layers(release_storage=True)
    backend.offload_resident_layers(release_storage=True)
    assert not group._gpu_buffers
    assert all(layer.weight.numel() == 0 for layer in pipeline.transformer.layers)
    backend.shutdown()


def test_bad_warm_rebind_discards_backing_and_retries(tmp_path, monkeypatch):
    pipeline, backend, expected = _enable(tmp_path, monkeypatch)
    group = backend._resident_layer_group
    backend.load_resident_layers()
    backend.offload_resident_layers()
    with monkeypatch.context() as fault:
        fault.setattr(group, "_bind_device_buffers", Mock(side_effect=RuntimeError("warm bind")))
        with pytest.raises(RuntimeError, match="warm bind"):
            backend.load_resident_layers()
    assert not group._gpu_buffers
    backend.load_resident_layers()
    assert torch.equal(pipeline.transformer.layers[0].weight, expected[0])
    backend.offload_resident_layers()
    backend.shutdown()
    assert not group._gpu_buffers


@pytest.mark.parametrize(
    "overrides",
    [
        {"enable_distributed_layerwise_offload": False},
        {"dlo_use_allgather": True},
        {"pin_cpu_memory": False},
        {"parallel_config": SimpleNamespace(tensor_parallel_size=2)},
        {"parallel_config": SimpleNamespace(use_hsdp=True)},
        {"host_weight_runtime_mode": "preferred"},
        {"dtype": torch.float16},
        {"quantization_config": object()},
        {"lora_application": "merged"},
        {"lora_path": "adapter"},
        {"weight_transfer_config": {}},
    ],
)
def test_cache_requires_immutable_rank_local_checkpoint(overrides):
    plan = OffloadPlan(mmap_cache_bytes=2**30)
    with pytest.raises(ValueError, match="magi2_dlo_cache_gib"):
        resident_offload_plan(_config(dlo_resident_layers=0, **overrides), plan, False)


def test_cache_does_not_require_residency():
    config = _config(dlo_resident_layers=0)
    plan = resident_offload_plan(config, OffloadPlan(mmap_cache_bytes=2**30), False)
    assert plan.immutable_component_paths == {"transformer"}
    assert not plan.retain_resident_storage
    pipeline = SimpleNamespace(_offload_plan=plan, _dlo_residency_controller=SimpleNamespace(has_resident_layers=False))
    with Magi2VideoPipeline._resident_layers(pipeline):
        with pytest.raises(RuntimeError, match="Disable DLO"):
            Magi2VideoPipeline.load_weights(pipeline, ())


def _rank_load_retry(rank, root):
    """Fail one TP1 rank in a partial warm bind, drain the other rank and retry."""
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        with pytest.MonkeyPatch.context() as patch, torch.no_grad():
            local = root / str(rank)
            local.mkdir()
            pipeline, backend, expected = _enable(local, patch)
            group = backend._resident_layer_group
            coordinator = SimpleNamespace(world_size=2, rank_in_group=rank, cpu_group=dist.group.WORLD)
            pipeline._agree_stage = partial(Magi2VideoPipeline._agree_stage, pipeline, group=coordinator)
            scope = Magi2VideoPipeline._resident_layers
            with scope(pipeline):
                assert group.loaded
            assert group._gpu_buffers
            layers = pipeline.transformer.layers

            def fail_bind(buffers):
                layers[0].weight.data = buffers[0][torch.bfloat16].view(2, 2)
                raise torch.OutOfMemoryError("injected rank-local failure")

            with patch.context() as fault:
                if rank == 1:
                    fault.setattr(group, "_bind_device_buffers", fail_bind)
                with pytest.raises(RuntimeError, match="injected rank-local failure"):
                    with scope(pipeline):
                        pytest.fail("entered denoising after a peer failed")
            assert not group.loaded and not group._gpu_buffers
            assert all(layer.weight.numel() == 0 for layer in layers[:2])
            with scope(pipeline):
                for layer, weight in zip(layers, expected, strict=True):
                    assert torch.equal(layer(torch.eye(2, dtype=torch.bfloat16)), weight.T)
            assert group._gpu_buffers
            backend.shutdown()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp1_resident_failure_releases_peer_and_retries(tmp_path):
    torch.multiprocessing.spawn(_rank_load_retry, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("failure", ["synchronize", "release"])
@torch.no_grad()
def test_failed_shutdown_keeps_weight_guard_and_retry_state(tmp_path, monkeypatch, failure):
    pipeline, backend, _ = _enable(tmp_path, monkeypatch)
    (hooks,) = backend._all_hook_groups
    backend.load_resident_layers()
    for layer in pipeline.transformer.layers:
        layer(torch.eye(2, dtype=torch.bfloat16))
    with monkeypatch.context() as fault:
        target, name = (
            (dlo.current_omni_platform, "synchronize")
            if failure == "synchronize"
            else (backend, "_release_mmap_handles")
        )
        fault.setattr(target, name, Mock(side_effect=RuntimeError("cleanup failed")))
        with pytest.raises(RuntimeError, match="cleanup failed"):
            backend.shutdown()
    assert pipeline._dlo_residency_controller is backend
    assert all(hook._prev_hook is not None for hook in hooks)
    with pytest.raises(RuntimeError, match="Finish DLO cleanup"):
        backend.load_resident_layers()
    with pytest.raises(RuntimeError, match="Disable DLO"):
        Magi2VideoPipeline.load_weights(pipeline, ())
    backend.shutdown()
    assert all(layer.weight.numel() == 0 for layer in pipeline.transformer.layers)
    assert all(hook._prev_hook is None for hook in hooks)
    assert pipeline._dlo_residency_controller is None
