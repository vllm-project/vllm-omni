# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import dataclasses
import gc
import threading
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, cast

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn

import vllm_omni.diffusion.distributed.parallel_state as omni_parallel_state
import vllm_omni.diffusion.offloader.distributed_layerwise_backend as dist_backend_module
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, TensorBinding
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import (
    DistributedLayerwiseOffloadBackend,
    DistributedLayerwiseOffloadHook,
)
from vllm_omni.diffusion.offloader.offload_plan import BackingKind, OffloadPlan
from vllm_omni.diffusion.offloader.plan_resolver import ResolvedComponent
from vllm_omni.diffusion.offloader.submodule_offload_backend import SubmoduleOffloadBackend

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@dataclass(frozen=True)
class _FakeGroupCoord:
    device_group: object
    rank_in_group: int
    world_size: int
    rank: int
    ranks: list[int]


def _configure_dist_group(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rank: int,
    world_size: int = 2,
    via_sp: bool = False,
    group_token: object | None = None,
) -> object:
    token = object() if group_token is None else group_token
    coord = _FakeGroupCoord(
        device_group=token,
        rank_in_group=rank,
        world_size=world_size,
        rank=rank,
        ranks=list(range(world_size)),
    )

    def unexpected_group() -> _FakeGroupCoord:
        raise AssertionError(f"Unexpected parallel group queried when via_sp={via_sp}")

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(omni_parallel_state, "get_data_parallel_world_size", lambda: 1 if via_sp else world_size)
    monkeypatch.setattr(omni_parallel_state, "get_dp_group", unexpected_group if via_sp else (lambda: coord))
    monkeypatch.setattr(omni_parallel_state, "get_sp_group", (lambda: coord) if via_sp else unexpected_group)
    return token


def _run_lockstep_pair(
    monkeypatch: pytest.MonkeyPatch,
    worker_fn: Callable[[int], None],
    *,
    thread_prefix: str = "dlo_rank",
    abort_on_error: bool = True,
) -> tuple[list[int], list[BaseException | None]]:
    barrier = threading.Barrier(2)
    slots: list[torch.Tensor | None] = [None, None, None, None]
    calls = [0, 0]
    errors: list[BaseException | None] = [None, None]
    rank0_name = f"{thread_prefix}0"
    rank1_name = f"{thread_prefix}1"

    def lockstep_gather(output: torch.Tensor, local_shard: torch.Tensor, group: object = None) -> None:
        del group
        r_id = 0 if threading.current_thread().name == rank0_name else 1
        calls[r_id] += 1
        with torch.no_grad():
            slots[r_id * 2] = output.detach()
            slots[r_id * 2 + 1] = torch.tensor(local_shard.tolist(), dtype=local_shard.dtype)
            barrier.wait(timeout=10.0)
            if r_id == 1:
                out0, s0, s1 = slots[0], slots[1], slots[3]
                assert out0 is not None and s0 is not None and s1 is not None
                assert s0.shape == s1.shape and s0.dtype == s1.dtype
                gathered = torch.cat([s0, s1])
                out0.copy_(gathered)
                output.detach().copy_(gathered)
            barrier.wait(timeout=10.0)

    monkeypatch.setattr(dist, "all_gather_into_tensor", lockstep_gather)

    def _runner(r_id: int) -> None:
        try:
            worker_fn(r_id)
        except BaseException as exc:
            errors[r_id] = exc
            if abort_on_error:
                barrier.abort()

    threads = [
        threading.Thread(target=_runner, args=(0,), name=rank0_name),
        threading.Thread(target=_runner, args=(1,), name=rank1_name),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    del threads
    return calls, errors


def _run_lockstep_disable(
    monkeypatch: pytest.MonkeyPatch,
    backends: Sequence[DistributedLayerwiseOffloadBackend],
) -> list[int]:
    calls, errors = _run_lockstep_pair(monkeypatch, lambda r_id: backends[r_id].disable())
    for err in errors:
        if err is not None:
            raise err
    return calls


def _install_inproc_pair_allgather(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Callable[[int], None], deque[tuple[torch.Tensor, torch.Tensor]]]:
    active_rank = 0
    rank0_queue: deque[tuple[torch.Tensor, torch.Tensor]] = deque()

    def set_rank(rank: int) -> None:
        nonlocal active_rank
        active_rank = rank

    def fake_all_gather(output: torch.Tensor, local_shard: torch.Tensor, group: object = None) -> None:
        del group
        if active_rank == 0:
            rank0_queue.append((output, torch.tensor(local_shard.tolist(), dtype=local_shard.dtype)))
            return
        first_output, first_shard = rank0_queue.popleft()
        gathered = torch.cat([first_shard, local_shard])
        first_output[:] = gathered
        output[:] = gathered

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather)
    return set_rank, rank0_queue


@pytest.fixture
def patched_offload_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_offload_runtime(monkeypatch, dist_backend_module.current_omni_platform, synchronize=True)


def _qkv_to_runtime(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(2, 3, 2, 4).transpose(0, 1).reshape(12, 4)


def _runtime_to_checkpoint_qkv(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(3, 2, 2, 4).transpose(0, 1).reshape(12, 4)


class _MixedDtypeBlock(nn.Module):
    def __init__(self, *, include_non_persistent: bool = False) -> None:
        super().__init__()
        self.qkv = nn.Linear(4, 12, bias=False)
        self.proj = nn.Parameter(torch.zeros(6, 4, dtype=torch.bfloat16))
        self.register_buffer("scale", torch.zeros(4, dtype=torch.float32))
        if include_non_persistent:
            self.register_buffer("inv_freq", torch.linspace(1.0, 4.0, 4, dtype=torch.float32), persistent=False)


class _NonBlockEmbedder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.register_buffer("freqs", torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32), persistent=False)


class _FiveBlockTransformer(nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(
        self,
        num_blocks: int = 5,
        *,
        include_non_persistent: bool = False,
        include_non_block_child: bool = False,
    ) -> None:
        super().__init__()
        if include_non_block_child:
            self.time_embed = _NonBlockEmbedder()
        self.blocks = nn.ModuleList(
            [_MixedDtypeBlock(include_non_persistent=include_non_persistent) for _ in range(num_blocks)]
        )


class _SingleDitPipeline(nn.Module):
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = []
    _vae_modules: ClassVar[list[str]] = []
    _resident_modules: ClassVar[list[str]] = []

    def __init__(
        self,
        num_blocks: int = 5,
        *,
        include_non_persistent: bool = False,
        include_non_block_child: bool = False,
    ) -> None:
        super().__init__()
        self.transformer = _FiveBlockTransformer(
            num_blocks=num_blocks,
            include_non_persistent=include_non_persistent,
            include_non_block_child=include_non_block_child,
        )


def _populate_expected_weights(
    num_blocks: int = 5,
    *,
    include_non_block_child: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    runtime_weights: dict[str, torch.Tensor] = {}
    checkpoint_weights: dict[str, torch.Tensor] = {}
    if include_non_block_child:
        te_w = torch.arange(16, dtype=torch.float32).view(4, 4) / 4.0
        runtime_weights["transformer.time_embed.proj.weight"] = te_w
        checkpoint_weights["time_embed.proj.weight"] = te_w.contiguous()
    for idx in range(num_blocks):
        base = float(idx * 100)
        qkv_runtime = (torch.arange(48, dtype=torch.float32).view(12, 4) + base) / 8.0
        proj_runtime = (torch.arange(24, dtype=torch.float32).view(6, 4) + base + 50.0).to(torch.bfloat16)
        scale_runtime = torch.arange(4, dtype=torch.float32) + base + 90.0

        runtime_weights[f"transformer.blocks.{idx}.qkv.weight"] = qkv_runtime
        runtime_weights[f"transformer.blocks.{idx}.proj"] = proj_runtime
        runtime_weights[f"transformer.blocks.{idx}.scale"] = scale_runtime

        checkpoint_weights[f"blocks.{idx}.qkv.weight"] = _runtime_to_checkpoint_qkv(qkv_runtime).contiguous()
        checkpoint_weights[f"blocks.{idx}.proj"] = proj_runtime.contiguous()
        checkpoint_weights[f"blocks.{idx}.scale"] = scale_runtime.contiguous()
    return runtime_weights, checkpoint_weights


def _make_bindings(
    checkpoint_path: str,
    num_blocks: int = 5,
    *,
    include_non_block_child: bool = False,
) -> dict[str, TensorBinding]:
    bindings: dict[str, TensorBinding] = {}
    if include_non_block_child:
        bindings["transformer.time_embed.proj.weight"] = TensorBinding(
            checkpoint_key="time_embed.proj.weight",
            file_path=checkpoint_path,
        )
    for idx in range(num_blocks):
        bindings[f"transformer.blocks.{idx}.qkv.weight"] = TensorBinding(
            checkpoint_key=f"blocks.{idx}.qkv.weight",
            file_path=checkpoint_path,
            transform=_qkv_to_runtime,
        )
        bindings[f"transformer.blocks.{idx}.proj"] = TensorBinding(
            checkpoint_key=f"blocks.{idx}.proj",
            file_path=checkpoint_path,
        )
        bindings[f"transformer.blocks.{idx}.scale"] = TensorBinding(
            checkpoint_key=f"blocks.{idx}.scale",
            file_path=checkpoint_path,
        )
    return bindings


def _build_two_rank_dlo_pair(
    monkeypatch: pytest.MonkeyPatch,
    runtime_weights: dict[str, torch.Tensor],
    plan: HostWeightPlan,
    planned_modes: tuple[bool, bool],
    *,
    num_blocks: int = 2,
    chunk_size_bytes: int = 64,
) -> list[tuple[_SingleDitPipeline, DistributedLayerwiseOffloadBackend]]:
    shared_token = object()
    ranks: list[tuple[_SingleDitPipeline, DistributedLayerwiseOffloadBackend]] = []
    for rank, use_plan in enumerate(planned_modes):
        _configure_dist_group(monkeypatch, rank=rank, world_size=2, group_token=shared_token)
        pipeline = _SingleDitPipeline(num_blocks=num_blocks)
        if not use_plan:
            pipeline.load_state_dict(runtime_weights, strict=True)
        backend = DistributedLayerwiseOffloadBackend(
            OffloadConfig(
                strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
                pin_cpu_memory=False,
                dp_size=2,
                dlo_use_allgather=True,
                chunk_size_bytes=chunk_size_bytes,
            ),
            torch.device("cpu"),
            host_weight_plan=plan if use_plan else None,
        )
        backend.enable(pipeline)
        assert backend._using_allgather_mmap is use_plan
        ranks.append((pipeline, backend))
    return ranks


def _prefetch_two_rank_sweep(
    monkeypatch: pytest.MonkeyPatch,
    ranks: Sequence[tuple[_SingleDitPipeline, DistributedLayerwiseOffloadBackend]],
    num_blocks: int = 2,
) -> None:
    set_rank, rank0_queue = _install_inproc_pair_allgather(monkeypatch)
    for idx in range(num_blocks):
        for rank in range(2):
            set_rank(rank)
            ranks[rank][1]._all_hook_groups[0][idx].prefetch_layer(slot=idx % 2, non_blocking=False)
        assert not rank0_queue


def _assert_blocks_equal(
    ranks: Sequence[tuple[_SingleDitPipeline, DistributedLayerwiseOffloadBackend]],
    runtime_weights: dict[str, torch.Tensor],
    num_blocks: int = 2,
) -> None:
    for pipeline, _backend in ranks:
        for idx in range(num_blocks):
            block = pipeline.transformer.blocks[idx]
            assert torch.equal(block.qkv.weight, runtime_weights[f"transformer.blocks.{idx}.qkv.weight"])
            assert torch.equal(block.proj, runtime_weights[f"transformer.blocks.{idx}.proj"])
            assert torch.equal(block.scale, runtime_weights[f"transformer.blocks.{idx}.scale"])


@pytest.mark.parametrize(
    ("pin_cpu_memory", "use_plan", "via_sp"),
    [
        (False, True, False),
        (False, True, True),
        (True, True, False),
        (False, False, False),
        (True, False, False),
    ],
)
def test_multirank_init_dp_group_matrix_across_pinning_backing_and_sp(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    pin_cpu_memory: bool,
    use_plan: bool,
    via_sp: bool,
) -> None:
    _, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "model.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(dist_backend_module.current_omni_platform, "is_cuda", lambda: False)

    group_token = _configure_dist_group(monkeypatch, rank=1, world_size=2, via_sp=via_sp)
    plan = (
        HostWeightPlan(
            backing_kind="checkpoint_mmap",
            bindings=_make_bindings(str(checkpoint_file), num_blocks=2),
        )
        if use_plan
        else None
    )
    pipeline = _SingleDitPipeline(num_blocks=2)
    backend = DistributedLayerwiseOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=pin_cpu_memory,
            dp_size=2,
            dlo_use_allgather=True,
        ),
        torch.device("cpu"),
        host_weight_plan=plan,
    )
    assert backend.dp_group is None
    backend.enable(pipeline)

    assert backend.dp_group is group_token
    assert backend.rank == 1
    assert backend.dp_size == 2
    expect_allgather_mmap = (not pin_cpu_memory) and use_plan
    assert backend._using_allgather_mmap is expect_allgather_mmap
    assert not hasattr(backend, "_mmap_file_cache")
    for hook in backend._all_hook_groups[0]:
        assert hook.allgather_mmap is expect_allgather_mmap
        assert bool(hook._allgather_copy_plans) is expect_allgather_mmap
        assert hook._sync_restore_staging is (not pin_cpu_memory)
        assert bool(hook.cpu_shards) is (not expect_allgather_mmap)
    backend.shutdown()


def test_unpinned_allgather_mmap_avoids_persistent_cpu_shards_and_bounds_staging(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_blocks = 5
    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=num_blocks)
    checkpoint_file = tmp_path / "model.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings=_make_bindings(str(checkpoint_file), num_blocks=num_blocks),
    )
    ranks = _build_two_rank_dlo_pair(
        monkeypatch,
        runtime_weights,
        plan,
        (True, True),
        num_blocks=num_blocks,
    )

    for rank_idx, (_pipeline, backend) in enumerate(ranks):
        assert backend.rank == rank_idx
        assert not backend._using_rank_local_mmap
        assert not hasattr(backend, "_mmap_file_cache")
        hooks = backend._all_hook_groups[0]
        assert len(hooks) == num_blocks
        for hook in hooks:
            assert hook.allgather_mmap
            assert bool(hook._allgather_copy_plans)
            assert not hook.rank_local_mmap
            assert hook.cpu_shards == {}
            assert hook._allgather_baked_bytes == 0
            assert hook.manifest is not None
            assert hook.cpu_staging_buffers[0] is not None
            assert hook.cpu_staging_buffers[1] is not None
            for dm in hook.manifest.dtypes:
                assert hook.cpu_staging_buffers[0][dm.dtype].numel() == dm.local_numel
                assert dm.local_numel < dm.total_numel

    set_rank, rank0_queue = _install_inproc_pair_allgather(monkeypatch)
    for cycle in range(3):
        for hook_idx in range(num_blocks):
            slot = (cycle * num_blocks + hook_idx) % 2
            for rank in range(2):
                set_rank(rank)
                ranks[rank][1]._all_hook_groups[0][hook_idx].prefetch_layer(slot=slot, non_blocking=False)
            assert not rank0_queue
            for rank in range(2):
                block = ranks[rank][0].transformer.blocks[hook_idx]
                assert torch.equal(block.qkv.weight, runtime_weights[f"transformer.blocks.{hook_idx}.qkv.weight"])
                assert torch.equal(block.proj, runtime_weights[f"transformer.blocks.{hook_idx}.proj"])
                assert torch.equal(block.scale, runtime_weights[f"transformer.blocks.{hook_idx}.scale"])

    disable_calls = _run_lockstep_disable(monkeypatch, [backend for _pipeline, backend in ranks])
    assert disable_calls[0] == disable_calls[1] > 0
    for _pipeline, backend in ranks:
        assert not backend._using_allgather_mmap
        assert not hasattr(backend, "_mmap_file_cache")
    _assert_blocks_equal(ranks, runtime_weights, num_blocks=num_blocks)

    for pipeline, backend in ranks:
        assert backend.host_weight_plan is None
        backend.enable(pipeline)
        assert not backend._using_allgather_mmap
        assert all(bool(hook.cpu_shards) for hook in backend._all_hook_groups[0])
        backend.shutdown()


def test_unpinned_allgather_mmap_with_non_persistent_buffers_and_non_cpu_device(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SimAccelDevice:
        def __init__(self) -> None:
            self.type = "cuda"
            self.index = 0

        def __str__(self) -> str:
            return "cuda:0"

    sim_device = _SimAccelDevice()
    real_to: Callable[..., torch.Tensor] = torch.Tensor.to
    real_empty: Callable[..., torch.Tensor] = torch.empty
    real_module_to: Callable[..., nn.Module] = nn.Module.to
    non_block_placed: list[str] = []

    def sim_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if args and args[0] is sim_device:
            raise AssertionError("Non-persistent buffer on allgather_mmap DiT was restored to accelerator early")
        if kwargs.get("device") is sim_device:
            return real_to(self, device=torch.device("cpu"))
        return real_to(self, *args, **kwargs)

    def sim_empty(*size: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") is sim_device:
            return real_empty(*size, **{**kwargs, "device": torch.device("cpu")})
        return real_empty(*size, **kwargs)

    def sim_module_to(self: nn.Module, *args: object, **kwargs: object) -> nn.Module:
        if args and args[0] is sim_device:
            non_block_placed.append(self.__class__.__name__)
            return real_module_to(self, torch.device("cpu"))
        return real_module_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", sim_to)
    monkeypatch.setattr(torch, "empty", sim_empty)
    monkeypatch.setattr(nn.Module, "to", sim_module_to)

    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=2, include_non_block_child=True)
    checkpoint_file = tmp_path / "model.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    expected_inv_freq = torch.linspace(1.0, 4.0, 4, dtype=torch.float32)
    expected_freqs = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32)

    shared_token = object()
    ranks: list[tuple[_SingleDitPipeline, DistributedLayerwiseOffloadBackend]] = []
    for rank in range(2):
        _configure_dist_group(monkeypatch, rank=rank, world_size=2, group_token=shared_token)
        pipeline = _SingleDitPipeline(num_blocks=2, include_non_persistent=True, include_non_block_child=True)
        backend = DistributedLayerwiseOffloadBackend(
            OffloadConfig(
                strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
                pin_cpu_memory=False,
                dp_size=2,
                dlo_use_allgather=True,
            ),
            cast(torch.device, sim_device),
            host_weight_plan=HostWeightPlan(
                backing_kind="checkpoint_mmap",
                bindings=_make_bindings(str(checkpoint_file), num_blocks=2, include_non_block_child=True),
            ),
        )
        backend.enable(pipeline)
        ranks.append((pipeline, backend))

    assert "_NonBlockEmbedder" in non_block_placed
    _prefetch_two_rank_sweep(monkeypatch, ranks, num_blocks=2)
    for hook_idx in range(2):
        for rank in range(2):
            block = ranks[rank][0].transformer.blocks[hook_idx]
            assert torch.equal(block.inv_freq, expected_inv_freq)
            assert torch.equal(block.qkv.weight, runtime_weights[f"transformer.blocks.{hook_idx}.qkv.weight"])
            assert torch.equal(ranks[rank][0].transformer.time_embed.freqs, expected_freqs)
            assert torch.equal(
                ranks[rank][0].transformer.time_embed.proj.weight,
                runtime_weights["transformer.time_embed.proj.weight"],
            )

    for _pipeline, backend in ranks:
        backend.shutdown()


@pytest.mark.parametrize("teardown_mode", ["disable", "shutdown"])
def test_disable_and_shutdown_break_hook_cycle_and_unlink_checkpoint_without_gc(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    teardown_mode: str,
) -> None:
    _, checkpoint_weights = _populate_expected_weights(num_blocks=3)
    checkpoint_file = tmp_path / f"model_{teardown_mode}.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    _configure_dist_group(monkeypatch, rank=0, world_size=2)

    pipeline = _SingleDitPipeline(num_blocks=3)
    backend = DistributedLayerwiseOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=False,
            dp_size=2,
            dlo_use_allgather=True,
        ),
        torch.device("cpu"),
        host_weight_plan=HostWeightPlan(
            backing_kind="checkpoint_mmap",
            bindings=_make_bindings(str(checkpoint_file), num_blocks=3),
        ),
    )
    backend.enable(pipeline)
    hook_refs = [weakref.ref(h) for h in backend._all_hook_groups[0]]
    source_refs = [
        weakref.ref(src)
        for h in backend._all_hook_groups[0]
        for copy_plan in h._allgather_copy_plans.values()
        for src, _ in copy_plan.sources
    ]
    assert all(ref() is not None for ref in hook_refs)
    assert source_refs and all(ref() is not None for ref in source_refs)
    collective_calls = 0

    def single_rank_gather(output: torch.Tensor, local_shard: torch.Tensor, group: object = None) -> None:
        nonlocal collective_calls
        del group
        collective_calls += 1
        with torch.no_grad():
            output.detach().copy_(local_shard.detach().repeat(2))

    monkeypatch.setattr(dist, "all_gather_into_tensor", single_rank_gather)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        if teardown_mode == "disable":
            backend.disable()
            assert collective_calls > 0
        else:
            backend.shutdown()
            assert collective_calls == 0
            assert backend._poisoned_reason is not None
            assert all(param.numel() == 0 for param in pipeline.transformer.parameters())
        assert not hasattr(backend, "_mmap_file_cache")
        assert all(ref() is None for ref in hook_refs)
        assert all(ref() is None for ref in source_refs)
        checkpoint_file.unlink()
        assert not checkpoint_file.exists()
    finally:
        if was_enabled:
            gc.enable()


def test_mixed_planned_and_pinned_dits_under_unpinned_allgather(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DualDitPipeline(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer", "transformer_2"]
        _encoder_modules: ClassVar[list[str]] = []
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []
        _offload_plan = OffloadPlan(component_backing={"transformer_2": BackingKind.PINNED})

        def __init__(self) -> None:
            super().__init__()
            self.transformer = _FiveBlockTransformer(num_blocks=2)
            self.transformer_2 = _FiveBlockTransformer(num_blocks=2)

    _, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "model.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    _configure_dist_group(monkeypatch, rank=0, world_size=2)

    pipeline = _DualDitPipeline()
    backend = DistributedLayerwiseOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=False,
            dp_size=2,
            dlo_use_allgather=True,
        ),
        torch.device("cpu"),
        host_weight_plan=HostWeightPlan(
            backing_kind="checkpoint_mmap",
            bindings=_make_bindings(str(checkpoint_file), num_blocks=2),
            planned_source_prefixes=frozenset({"transformer."}),
        ),
    )
    backend.enable(pipeline)

    assert len(backend._all_hook_groups) == 2
    assert all(hook.allgather_mmap and hook.cpu_shards == {} for hook in backend._all_hook_groups[0])
    assert all((not hook.allgather_mmap) and bool(hook.cpu_shards) for hook in backend._all_hook_groups[1])
    backend.shutdown()


def test_unpinned_allgather_mmap_with_resident_head_keeps_shard_sized_staging(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ResidentHeadPipeline(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = []
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []
        _offload_plan = OffloadPlan(resident_dit_paths=frozenset({"transformer"}))

        def __init__(self) -> None:
            super().__init__()
            self.transformer = _FiveBlockTransformer(num_blocks=4)

    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=4)
    checkpoint_file = tmp_path / "model_resident.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    _configure_dist_group(monkeypatch, rank=0, world_size=2)

    pipeline = _ResidentHeadPipeline()
    backend = DistributedLayerwiseOffloadBackend(
        OffloadConfig(
            strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
            pin_cpu_memory=False,
            dp_size=2,
            dlo_use_allgather=True,
            dlo_resident_layers=1,
        ),
        torch.device("cpu"),
        host_weight_plan=HostWeightPlan(
            backing_kind="checkpoint_mmap",
            bindings=_make_bindings(str(checkpoint_file), num_blocks=4),
        ),
    )
    backend.enable(pipeline)

    hook0 = backend._all_hook_groups[0][0]
    assert hook0.allgather_mmap
    assert hook0.manifest is not None
    assert hook0.cpu_staging_buffers[0] is not None
    for dm in hook0.manifest.dtypes:
        assert hook0.cpu_staging_buffers[0][dm.dtype].numel() == dm.local_numel
        assert dm.local_numel < dm.total_numel
    assert backend._resident_layer_group is not None
    assert backend._resident_layer_group._cpu_staging_buffers == []
    backend.load_resident_layers()
    assert torch.equal(
        pipeline.transformer.blocks[0].qkv.weight,
        runtime_weights["transformer.blocks.0.qkv.weight"],
    )
    backend.offload_resident_layers()
    backend.shutdown()


@pytest.mark.parametrize("planned_modes", [(True, True), (False, False), (True, False), (False, True)])
def test_asymmetric_mmap_and_ordinary_ranks_disable_in_collective_lockstep(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    planned_modes: tuple[bool, bool],
) -> None:
    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "model_asym.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings=_make_bindings(str(checkpoint_file), num_blocks=2),
    )
    ranks = _build_two_rank_dlo_pair(monkeypatch, runtime_weights, plan, planned_modes)

    disable_calls = _run_lockstep_disable(monkeypatch, [backend for _pipeline, backend in ranks])
    expected_calls = [13, 13] if any(planned_modes) else [12, 12]
    assert disable_calls == expected_calls
    _assert_blocks_equal(ranks, runtime_weights)


@pytest.mark.parametrize(
    ("fail_rank", "planned_modes"),
    [
        (0, (True, False)),
        (1, (False, True)),
        (0, (True, True)),
        (1, (True, True)),
    ],
)
def test_single_rank_staging_failure_during_disable_aborts_cleanly_and_supports_retry(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    fail_rank: int,
    planned_modes: tuple[bool, bool],
) -> None:
    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "model_fault.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings=_make_bindings(str(checkpoint_file), num_blocks=2),
    )
    ranks = _build_two_rank_dlo_pair(monkeypatch, runtime_weights, plan, planned_modes)

    inject_state = {"armed": False, "injected": False}
    fail_hook = ranks[fail_rank][1]._all_hook_groups[0][0]
    real_stage = fail_hook._stage_allgather_mmap_shard

    def fault_stage(slot: int) -> dict[torch.dtype, torch.Tensor]:
        if inject_state["armed"] and not inject_state["injected"]:
            inject_state["injected"] = True
            raise torch.OutOfMemoryError("injected single-rank staging allocation failure")
        return real_stage(slot)

    monkeypatch.setattr(fail_hook, "_stage_allgather_mmap_shard", fault_stage)
    _prefetch_two_rank_sweep(monkeypatch, ranks)

    inject_state["armed"] = True
    calls, rank_errors = _run_lockstep_pair(
        monkeypatch,
        lambda r_id: ranks[r_id][1].disable(),
        thread_prefix="fault_r",
        abort_on_error=False,
    )

    assert inject_state["injected"]
    assert calls == [1, 1]
    assert isinstance(rank_errors[fail_rank], torch.OutOfMemoryError)
    assert isinstance(rank_errors[1 - fail_rank], RuntimeError)
    assert "Peer rank failed" in str(rank_errors[1 - fail_rank])
    for r_id, (_pipeline, backend) in enumerate(ranks):
        assert backend.enabled
        assert len(backend._all_hook_groups[0]) == 2
        if planned_modes[r_id]:
            assert all(bool(h._allgather_copy_plans) for h in backend._all_hook_groups[0])

    inject_state["armed"] = False
    retry_calls = _run_lockstep_disable(monkeypatch, [backend for _pipeline, backend in ranks])
    assert retry_calls == [13, 13]
    for _pipeline, backend in ranks:
        assert not backend.enabled
        assert not hasattr(backend, "_mmap_file_cache")
    _assert_blocks_equal(ranks, runtime_weights)


@pytest.mark.parametrize(
    ("fail_rank", "planned_modes", "fail_hook_idx"),
    [
        (0, (True, False), 0),
        (1, (False, True), 0),
        (0, (True, False), 1),
        (1, (False, True), 1),
        (0, (True, True), 0),
        (1, (True, True), 1),
    ],
)
def test_single_rank_staging_failure_during_forward_aborts_cleanly_and_recovers(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    fail_rank: int,
    planned_modes: tuple[bool, bool],
    fail_hook_idx: int,
) -> None:
    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=3)
    checkpoint_file = tmp_path / "model_fwd_fault.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings=_make_bindings(str(checkpoint_file), num_blocks=3),
    )

    def _block_forward(self: _MixedDtypeBlock, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.qkv.weight)[:, :4] + self.scale

    monkeypatch.setattr(_MixedDtypeBlock, "forward", _block_forward)
    ranks = _build_two_rank_dlo_pair(monkeypatch, runtime_weights, plan, planned_modes, num_blocks=3)

    inject_state = {"armed": True, "injected": False}
    fail_hook = ranks[fail_rank][1]._all_hook_groups[0][fail_hook_idx]
    real_stage = fail_hook._stage_allgather_mmap_shard

    def fault_stage(slot: int) -> dict[torch.dtype, torch.Tensor]:
        if inject_state["armed"] and not inject_state["injected"]:
            inject_state["injected"] = True
            raise torch.OutOfMemoryError("injected forward staging failure")
        return real_stage(slot)

    monkeypatch.setattr(fail_hook, "_stage_allgather_mmap_shard", fault_stage)
    x_input = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 16.0

    def _run_forward(r_id: int) -> None:
        with torch.no_grad():
            cur = x_input
            for blk in ranks[r_id][0].transformer.blocks:
                cur = blk(cur)

    calls, rank_errors = _run_lockstep_pair(
        monkeypatch,
        _run_forward,
        thread_prefix="fwd_fault_r",
        abort_on_error=False,
    )

    expected_abort_calls = [1, 1] if fail_hook_idx == 0 else [7, 7]
    assert inject_state["injected"]
    assert calls == expected_abort_calls
    assert isinstance(rank_errors[fail_rank], torch.OutOfMemoryError)
    assert isinstance(rank_errors[1 - fail_rank], RuntimeError)
    assert "Peer rank failed while staging AllGather block" in str(rank_errors[1 - fail_rank])
    for pipeline, backend in ranks:
        assert backend.enabled
        assert all(not hook.is_materialized for hook in backend._all_hook_groups[0])
        assert all(param.numel() == 0 for param in pipeline.transformer.parameters())

    inject_state["armed"] = False
    ref_out = x_input
    for idx in range(3):
        ref_out = (
            torch.nn.functional.linear(ref_out, runtime_weights[f"transformer.blocks.{idx}.qkv.weight"])[:, :4]
            + runtime_weights[f"transformer.blocks.{idx}.scale"]
        )

    outputs: list[torch.Tensor | None] = [None, None]

    def _run_retry_forward(r_id: int) -> None:
        with torch.no_grad():
            cur = x_input
            for blk in ranks[r_id][0].transformer.blocks:
                cur = blk(cur)
            outputs[r_id] = cur

    retry_fwd_calls, retry_errors = _run_lockstep_pair(
        monkeypatch,
        _run_retry_forward,
        thread_prefix="fwd_retry_r",
    )
    for err in retry_errors:
        if err is not None:
            raise err
    assert retry_fwd_calls[0] == retry_fwd_calls[1] > 0
    for out in outputs:
        assert out is not None and torch.equal(out, ref_out)

    disable_calls = _run_lockstep_disable(monkeypatch, [backend for _pipeline, backend in ranks])
    assert disable_calls == [19, 19]
    _assert_blocks_equal(ranks, runtime_weights, num_blocks=3)


@pytest.mark.parametrize(
    ("fail_rank", "planned_modes", "fail_last_block"),
    [
        (0, (True, False), False),
        (1, (False, True), False),
        (0, (True, True), False),
        (0, (False, False), False),
        (0, (True, False), True),
        (1, (False, False), True),
    ],
)
def test_single_rank_cpu_writeback_failure_during_disable_completes_collectives_and_retries(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    fail_rank: int,
    planned_modes: tuple[bool, bool],
    fail_last_block: bool,
) -> None:
    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "model_writeback_fault.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings=_make_bindings(str(checkpoint_file), num_blocks=2),
    )
    ranks = _build_two_rank_dlo_pair(monkeypatch, runtime_weights, plan, planned_modes)
    _prefetch_two_rank_sweep(monkeypatch, ranks)

    target_thread = f"wb_r{fail_rank}"
    target_hook = ranks[fail_rank][1]._all_hook_groups[0][-1 if fail_last_block else 0]
    target_param = target_hook.next_block.qkv.weight
    writeback_state = {"armed": True, "injected": False}
    real_restore = dist_backend_module.restore_tensor_storage

    def fault_restore(target: torch.Tensor, value: torch.Tensor, *, device: torch.device | str) -> None:
        if (
            writeback_state["armed"]
            and not writeback_state["injected"]
            and threading.current_thread().name == target_thread
            and str(device) == "cpu"
            and target is target_param
        ):
            writeback_state["injected"] = True
            raise torch.OutOfMemoryError("injected single-rank CPU writeback failure")
        real_restore(target, value, device=device)

    monkeypatch.setattr(dist_backend_module, "restore_tensor_storage", fault_restore)
    calls, rank_errors = _run_lockstep_pair(
        monkeypatch,
        lambda r_id: ranks[r_id][1].disable(),
        thread_prefix="wb_r",
        abort_on_error=False,
    )

    expected_calls = [13, 13] if any(planned_modes) else [11, 11]
    assert writeback_state["injected"]
    assert calls == expected_calls
    assert isinstance(rank_errors[fail_rank], torch.OutOfMemoryError)
    assert isinstance(rank_errors[1 - fail_rank], RuntimeError)
    assert "Peer rank failed while writing restored AllGather block to CPU" in str(rank_errors[1 - fail_rank])
    for r_id, (_pipeline, backend) in enumerate(ranks):
        assert backend.enabled
        assert len(backend._all_hook_groups[0]) == 2
        if planned_modes[r_id]:
            assert all(bool(h._allgather_copy_plans) for h in backend._all_hook_groups[0])

    writeback_state["armed"] = False
    retry_calls = _run_lockstep_disable(monkeypatch, [backend for _pipeline, backend in ranks])
    assert retry_calls == expected_calls
    for _pipeline, backend in ranks:
        assert not backend.enabled
        assert not hasattr(backend, "_mmap_file_cache")
    _assert_blocks_equal(ranks, runtime_weights)


@pytest.mark.parametrize("planned_modes", [(True, True), (True, False), (False, True)])
def test_allgather_mmap_precompiles_layout_transforms_and_reuses_status_scratch(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    planned_modes: tuple[bool, bool],
) -> None:
    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "model_precompiled_qkv.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))

    phase = {"post_enable": False}

    def grouped_qkv_transform(weight: torch.Tensor) -> torch.Tensor:
        if phase["post_enable"]:
            raise torch.OutOfMemoryError("layout transform must not allocate after enable()")
        rest = weight.shape[1:]
        grouped = weight.reshape(2, 6, *rest)
        q, k, v = torch.split(grouped, [2, 2, 2], dim=1)
        return torch.cat([q.reshape(4, *rest), k.reshape(4, *rest), v.reshape(4, *rest)], dim=0)

    bindings = _make_bindings(str(checkpoint_file), num_blocks=2)
    for idx in range(2):
        key = f"transformer.blocks.{idx}.qkv.weight"
        bindings[key] = dataclasses.replace(bindings[key], transform=grouped_qkv_transform)
    plan = HostWeightPlan(backing_kind="checkpoint_mmap", bindings=bindings)

    def _block_forward(self: _MixedDtypeBlock, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.qkv.weight)[:, :4] + self.scale

    monkeypatch.setattr(_MixedDtypeBlock, "forward", _block_forward)
    ranks = _build_two_rank_dlo_pair(monkeypatch, runtime_weights, plan, planned_modes)

    phase["post_enable"] = True
    real_zeros = torch.zeros
    real_any = torch.Tensor.any

    def forbid_int32_zeros(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("dtype") == torch.int32:
            raise AssertionError("status sync must reuse pre-allocated int32 status buffers")
        return real_zeros(*args, **kwargs)

    def forbid_int32_any(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if self.dtype == torch.int32:
            raise AssertionError("status sync must not call Tensor.any() on int32 status buffers")
        return real_any(self, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros", forbid_int32_zeros)
    monkeypatch.setattr(torch.Tensor, "any", forbid_int32_any)

    def _run_infer(r_id: int) -> None:
        with torch.no_grad():
            x0 = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 16.0
            x = x0
            ref = x0
            for idx, blk in enumerate(ranks[r_id][0].transformer.blocks):
                x = blk(x)
                qkv_w = runtime_weights[f"transformer.blocks.{idx}.qkv.weight"]
                scale_b = runtime_weights[f"transformer.blocks.{idx}.scale"]
                ref = torch.nn.functional.linear(ref, qkv_w)[:, :4] + scale_b
                assert torch.equal(x, ref)
            for hook in ranks[r_id][1]._all_hook_groups[0]:
                assert hook.cpu_staging_events == [None, None]

    _, fwd_errors = _run_lockstep_pair(monkeypatch, _run_infer, thread_prefix="pre_r")
    for err in fwd_errors:
        if err is not None:
            raise err

    disable_calls = _run_lockstep_disable(monkeypatch, [b for _p, b in ranks])
    assert disable_calls == [13, 13]
    _assert_blocks_equal(ranks, runtime_weights)


@pytest.mark.parametrize("split_submodules", [True, False])
def test_submodule_offload_backend_supports_split_and_fallback_with_allgather_mmap(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    split_submodules: bool,
) -> None:
    class _SplitBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adaln_proj = nn.Linear(4, 4, bias=False)
            self.attn = nn.Linear(4, 4, bias=False)
            self.mlp = nn.Linear(4, 4, bias=False)
            self.norm = nn.LayerNorm(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.attn(self.adaln_proj(self.norm(x))))

    class _WrappedBlock(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, self.inner(x))

    class _SplitTransformer(nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self, *, wrap_whole: bool = False) -> None:
            super().__init__()
            raw_blocks: list[nn.Module] = [_SplitBlock() for _ in range(3)]
            self.blocks = nn.ModuleList([_WrappedBlock(b) for b in raw_blocks] if wrap_whole else raw_blocks)

        def forward(self, x: torch.Tensor, indices: list[int] | None = None) -> torch.Tensor:
            order = list(range(len(self.blocks))) if indices is None else indices
            for idx in order:
                x = self.blocks[idx](x)
            return x

    class _SplitPipeline(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = []
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []

        def __init__(self, *, wrap_whole: bool = False) -> None:
            super().__init__()
            self.transformer = _SplitTransformer(wrap_whole=wrap_whole)

    wrap_whole = not split_submodules
    torch.manual_seed(79)
    reference = _SplitPipeline(wrap_whole=wrap_whole)
    expected_state = {
        k: torch.tensor(v.tolist(), dtype=v.dtype).reshape(v.shape) for k, v in reference.state_dict().items()
    }

    if split_submodules:
        pipe_single = _SplitPipeline(wrap_whole=False)
        pipe_single.load_state_dict(expected_state, strict=True)
        sub_backend_single = SubmoduleOffloadBackend(
            OffloadConfig(
                strategy=OffloadStrategy.SUBMODULE,
                pin_cpu_memory=False,
                dp_size=1,
                dlo_use_allgather=False,
            ),
            torch.device("cpu"),
        )
        sub_backend_single.enable(pipe_single)
        assert len(sub_backend_single._all_hook_groups[0]) == 9
        sub_backend_single.disable()

    ckpt_path = tmp_path / f"sub_{split_submodules}.safetensors"
    save_file(expected_state, str(ckpt_path))
    bindings_sub = {k: TensorBinding(checkpoint_key=k, file_path=str(ckpt_path)) for k in expected_state}

    shared_token = object()
    ranks: list[tuple[_SplitPipeline, SubmoduleOffloadBackend]] = []
    for rank in range(2):
        _configure_dist_group(monkeypatch, rank=rank, world_size=2, group_token=shared_token)
        pipe_ag = _SplitPipeline(wrap_whole=wrap_whole)
        use_plan = rank == 0 or split_submodules
        if not use_plan:
            pipe_ag.load_state_dict(expected_state, strict=True)
        sub_backend_ag = SubmoduleOffloadBackend(
            OffloadConfig(
                strategy=OffloadStrategy.SUBMODULE,
                pin_cpu_memory=False,
                dp_size=2,
                dlo_use_allgather=True,
                chunk_size_bytes=64,
            ),
            torch.device("cpu"),
            host_weight_plan=HostWeightPlan(backing_kind="checkpoint_mmap", bindings=bindings_sub)
            if use_plan
            else None,
        )
        sub_backend_ag.enable(pipe_ag)
        assert len(sub_backend_ag._all_hook_groups[0]) == (9 if split_submodules else 3)
        assert all(h.allgather_mmap is use_plan for h in sub_backend_ag._all_hook_groups[0])
        ranks.append((pipe_ag, sub_backend_ag))

    x = torch.linspace(-0.5, 0.5, 8, dtype=torch.float32).reshape(2, 4)

    def _run_forward(r_id: int) -> None:
        with torch.no_grad():
            for indices in (None, [0, 2], None, [1, 2], None):
                got = ranks[r_id][0].transformer(x, indices)
                want = reference.transformer(x, indices)
                assert torch.equal(got, want)

    _, fwd_errors = _run_lockstep_pair(monkeypatch, _run_forward, thread_prefix="sub_r")
    for err in fwd_errors:
        if err is not None:
            raise err

    _run_lockstep_disable(monkeypatch, [b for _p, b in ranks])
    for pipe_ag, _b in ranks:
        for k, v in pipe_ag.state_dict().items():
            assert torch.equal(v, expected_state[k])


@pytest.mark.parametrize("include_non_persistent", [False, True])
def test_magi2_style_bare_new_backend_load_weights_via_mmap(
    tmp_path,
    include_non_persistent: bool,
) -> None:
    _, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "magi_fixture.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))

    pipeline = _SingleDitPipeline(num_blocks=2, include_non_persistent=include_non_persistent)
    backend = object.__new__(DistributedLayerwiseOffloadBackend)
    backend.device = torch.device("cpu")
    backend._using_rank_local_mmap = False
    backend._mmap_transforms_by_tensor_id = {}
    backend._mmap_fused_by_tensor_id = {}
    backend._load_weights_via_mmap(
        pipeline,
        (ResolvedComponent(path="transformer", module=pipeline.transformer, selected=True),),
        HostWeightPlan(
            backing_kind="checkpoint_mmap",
            bindings=_make_bindings(str(checkpoint_file), num_blocks=2),
        ),
    )
    assert callable(backend._mmap_transforms_by_tensor_id[id(pipeline.transformer.blocks[0].qkv.weight)])


def test_varying_stride_and_opaque_fallback_transforms_reconstruct_and_account_bytes(
    tmp_path,
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def varying_stride_layout(tensor: torch.Tensor) -> torch.Tensor:
        logical = tensor.reshape(4, 12).T
        return logical.contiguous() if isinstance(tensor, nn.Parameter) else logical

    grad_bias = torch.ones(1, dtype=torch.float32, requires_grad=True)

    def opaque_value_transform(tensor: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            return torch.sigmoid(_qkv_to_runtime(tensor) + grad_bias)

    runtime_weights, checkpoint_weights = _populate_expected_weights(num_blocks=2)
    checkpoint_file = tmp_path / "varying_and_opaque.safetensors"
    save_file(checkpoint_weights, str(checkpoint_file))
    bindings = _make_bindings(str(checkpoint_file), num_blocks=2)
    bindings["transformer.blocks.0.qkv.weight"] = dataclasses.replace(
        bindings["transformer.blocks.0.qkv.weight"],
        transform=varying_stride_layout,
    )
    runtime_weights["transformer.blocks.0.qkv.weight"] = varying_stride_layout(
        checkpoint_weights["blocks.0.qkv.weight"]
    ).contiguous()
    bindings["transformer.blocks.1.qkv.weight"] = dataclasses.replace(
        bindings["transformer.blocks.1.qkv.weight"],
        transform=opaque_value_transform,
    )
    runtime_weights["transformer.blocks.1.qkv.weight"] = (
        opaque_value_transform(checkpoint_weights["blocks.1.qkv.weight"]).detach().contiguous()
    )

    plan = HostWeightPlan(backing_kind="checkpoint_mmap", bindings=bindings)
    with torch.enable_grad():
        ranks = _build_two_rank_dlo_pair(monkeypatch, runtime_weights, plan, (True, True))

    baked_per_rank: list[int] = []
    for _pipeline, backend in ranks:
        hooks = backend._all_hook_groups[0]
        by_block = {id(h.next_block): h for h in hooks}
        assert by_block[id(_pipeline.transformer.blocks[0])]._allgather_baked_bytes == 0
        block1_hook = by_block[id(_pipeline.transformer.blocks[1])]
        assert block1_hook._allgather_baked_bytes > 0
        baked_per_rank.append(block1_hook._allgather_baked_bytes)
        for copy_plan in block1_hook._allgather_copy_plans.values():
            for src_tensor, _spans in copy_plan.sources:
                assert not src_tensor.requires_grad
                assert src_tensor.grad_fn is None
    assert sum(baked_per_rank) == runtime_weights["transformer.blocks.1.qkv.weight"].numel() * 4

    _prefetch_two_rank_sweep(monkeypatch, ranks)
    _assert_blocks_equal(ranks, runtime_weights)
    for _pipeline, backend in ranks:
        hooks = list(backend._all_hook_groups[0])
        backend.shutdown()
        assert all(h._allgather_baked_bytes == 0 for h in hooks)


@pytest.mark.parametrize(
    ("dp_size", "pin_memory", "rank_local_mmap", "expected_msg"),
    [
        (1, False, False, "allgather_mmap requires dp_size > 1"),
        (2, True, False, "allgather_mmap requires pin_memory=False"),
        (2, False, True, "mutually exclusive"),
    ],
)
def test_hook_allgather_mmap_validation_guards(
    dp_size: int,
    pin_memory: bool,
    rank_local_mmap: bool,
    expected_msg: str,
) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        DistributedLayerwiseOffloadHook(
            next_block=nn.Linear(2, 2),
            device=torch.device("cpu"),
            dp_group=cast(dist.ProcessGroup, object()) if dp_size > 1 else None,
            dp_size=dp_size,
            rank=0,
            pin_memory=pin_memory,
            rank_local_mmap=rank_local_mmap,
            allgather_mmap=True,
        )


@pytest.mark.parametrize("use_submodule", [False, True])
def test_all_ordinary_unpinned_forward_skips_per_layer_readiness_votes(
    patched_offload_runtime: None,
    monkeypatch: pytest.MonkeyPatch,
    use_submodule: bool,
) -> None:
    class _SubBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adaln_proj = nn.Linear(4, 4, bias=False)
            self.attn = nn.Linear(4, 4, bias=False)
            self.mlp = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.attn(self.adaln_proj(x)))

    class _SubTransformer(nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_SubBlock() for _ in range(3)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x)
            return x

    class _SubPipeline(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = []
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []

        def __init__(self) -> None:
            super().__init__()
            self.transformer = _SubTransformer()

    torch.manual_seed(113)
    ref_pipe = _SubPipeline()
    expected_state = {
        k: torch.tensor(v.tolist(), dtype=v.dtype).reshape(v.shape) for k, v in ref_pipe.state_dict().items()
    }
    x_input = torch.linspace(-0.5, 0.5, 12, dtype=torch.float32).reshape(3, 4)
    with torch.no_grad():
        ref_out = ref_pipe.transformer(x_input)

    backend_cls = SubmoduleOffloadBackend if use_submodule else DistributedLayerwiseOffloadBackend
    strategy = OffloadStrategy.SUBMODULE if use_submodule else OffloadStrategy.DISTRIBUTED_LAYER_WISE
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(dist_backend_module.current_omni_platform, "is_cuda", lambda: False)

    def _measure_two_steps(*, pin_cpu_memory: bool) -> tuple[list[int], list[int], list[int], list[int]]:
        shared_token = object()
        monkeypatch.setattr(
            dist,
            "all_gather_into_tensor",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("enable() entered a startup collective")),
        )
        pair: list[tuple[_SubPipeline, DistributedLayerwiseOffloadBackend]] = []
        sync_counts = [0, 0]
        for r_id in range(2):
            _configure_dist_group(monkeypatch, rank=r_id, world_size=2, group_token=shared_token)
            pipe = _SubPipeline()
            pipe.load_state_dict(expected_state, strict=True)
            backend = backend_cls(
                OffloadConfig(
                    strategy=strategy,
                    pin_cpu_memory=pin_cpu_memory,
                    dp_size=2,
                    dlo_use_allgather=True,
                    chunk_size_bytes=64,
                ),
                torch.device("cpu"),
            )
            orig_sync = getattr(backend.comm_stream, "synchronize", lambda: None)

            def counting_sync(_idx: int = r_id, _orig: Callable[[], None] = orig_sync) -> None:
                sync_counts[_idx] += 1
                _orig()

            monkeypatch.setattr(backend.comm_stream, "synchronize", counting_sync, raising=False)
            backend.enable(pipe)
            if not pin_cpu_memory:
                scratch = backend._all_hook_groups[0][0]._restore_status_scratch
                assert scratch is not None and scratch.any_mmap is None
                assert scratch.local_has_mmap is False
            pair.append((pipe, backend))

        def _forward_worker(r_id: int) -> None:
            with torch.no_grad():
                out = pair[r_id][0].transformer(x_input)
                assert torch.equal(out, ref_out)

        step1_calls, step1_errs = _run_lockstep_pair(monkeypatch, _forward_worker, thread_prefix="ord_s1_r")
        for err in step1_errs:
            if err is not None:
                raise err
        step1_syncs = list(sync_counts)

        if not pin_cpu_memory:
            for _pipe, backend in pair:
                scratch = backend._all_hook_groups[0][0]._restore_status_scratch
                assert scratch is not None and scratch.any_mmap is False

        sync_counts[0] = 0
        sync_counts[1] = 0
        step2_calls, step2_errs = _run_lockstep_pair(monkeypatch, _forward_worker, thread_prefix="ord_s2_r")
        for err in step2_errs:
            if err is not None:
                raise err
        step2_syncs = list(sync_counts)

        _run_lockstep_disable(monkeypatch, [b for _p, b in pair])
        for pipe, _backend in pair:
            for name, expected_tensor in expected_state.items():
                assert torch.equal(pipe.state_dict()[name], expected_tensor)
        return step1_calls, step2_calls, step1_syncs, step2_syncs

    pinned_s1, pinned_s2, pinned_sync1, pinned_sync2 = _measure_two_steps(pin_cpu_memory=True)
    unpinned_s1, unpinned_s2, unpinned_sync1, unpinned_sync2 = _measure_two_steps(pin_cpu_memory=False)

    assert pinned_sync1 == [0, 0] and pinned_sync2 == [0, 0]
    assert unpinned_s1 == [pinned_s1[0] + 1, pinned_s1[1] + 1]
    assert unpinned_sync1 == [1, 1]
    assert unpinned_s2 == pinned_s2
    assert unpinned_sync2 == [0, 0]
