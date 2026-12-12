# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise stage residency with real two-rank AllGather and shared rings."""

from dataclasses import dataclass
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.offloader import distributed_layerwise_backend as backend_module
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Transformer(nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(self, count: int):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(2, 2) for _ in range(count)])

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            value = block(value)
        return value


class _Pipeline(nn.Module):
    _dit_modules = ["transformer", "transformer_2"]

    def __init__(self, count: int):
        super().__init__()
        self.transformer = _Transformer(count)
        self.transformer_2 = _Transformer(count + 1)
        self._offload_plan = OffloadPlan(
            block_attrs={name: ("blocks",) for name in self._dit_modules},
            resident_dit_paths=frozenset(self._dit_modules),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.transformer_2(self.transformer(value))


def _init_group(backend: backend_module.DistributedLayerwiseOffloadBackend) -> None:
    backend.dp_group = dist.group.WORLD
    backend._resident_cpu_group = dist.group.WORLD
    backend.dp_size = dist.get_world_size()
    backend.rank = dist.get_rank()


def _run_resident_lifecycle(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        with pytest.MonkeyPatch.context() as patch, torch.no_grad():
            patch_offload_runtime(patch, backend_module.current_omni_platform, synchronize=True)
            patch.setattr(backend_module.DistributedLayerwiseOffloadBackend, "_init_dp_group", _init_group)
            for count, residents in ((1, 0), (3, 0), (3, 1), (3, 2), (3, 3), (4, 9)):
                torch.manual_seed(2101)
                pipeline = _Pipeline(count)
                expected_state = {name: value.clone() for name, value in pipeline.state_dict().items()}
                value = torch.ones(1, 2)
                expected = pipeline(value)
                backend = backend_module.DistributedLayerwiseOffloadBackend(
                    OffloadConfig(
                        strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
                        components=None if count == 1 else frozenset({"dit"}),
                        pin_cpu_memory=False,
                        dp_size=2,
                        dlo_use_allgather=True,
                        dlo_resident_layers=residents,
                        chunk_size_bytes=16,
                    ),
                    torch.device("cpu"),
                )
                backend.enable(pipeline)
                hooks = backend._allgather_resident_hooks
                assert len(hooks) == min(count, residents) + min(count + 1, residents)

                for _request in range(2):
                    backend.load_resident_layers()
                    owners = [hook._resident_weights for hook in hooks]
                    for _step in range(3):
                        assert torch.equal(pipeline(value), expected)
                        assert all(hook._resident_weights is owner for hook, owner in zip(hooks, owners, strict=True))
                    backend.offload_resident_layers()
                    assert all(hook._resident_weights is None and hook._resident_ready is None for hook in hooks)
                    assert all(parameter.numel() == 0 for hook in hooks for parameter in hook.next_block.parameters())

                if hooks:
                    original_empty = torch.empty
                    allocations = 0

                    def fail_second_allocation(*args, **kwargs):
                        nonlocal allocations
                        if rank == 1 and args and isinstance(args[0], int) and kwargs.get("device") == backend.device:
                            allocations += 1
                            if allocations == 2:
                                raise torch.OutOfMemoryError("injected resident allocation failure")
                        return original_empty(*args, **kwargs)

                    with pytest.MonkeyPatch.context() as fault:
                        fault.setattr(torch, "empty", fail_second_allocation)
                        with pytest.raises(torch.OutOfMemoryError, match="resident allocation failure|another rank"):
                            backend.load_resident_layers()
                    assert all(hook._resident_weights is None for hook in hooks)
                    backend.load_resident_layers()
                    original_gather = backend_module._all_gather_shard

                    def fail_after_gather(*args, **kwargs):
                        original_gather(*args, **kwargs)
                        raise RuntimeError("injected prefetch failure after collective")

                    with pytest.MonkeyPatch.context() as fault:
                        fault.setattr(backend_module, "_all_gather_shard", fail_after_gather)
                        with pytest.raises(RuntimeError, match="prefetch failure"):
                            pipeline(value)
                    with pytest.raises(RuntimeError, match="release the stage"):
                        hooks[0].prefetch_layer(0)
                    backend.offload_resident_layers()
                    backend.load_resident_layers()
                    assert torch.equal(pipeline(value), expected)

                    def fail_sync():
                        raise RuntimeError("injected stream drain failure")

                    owners = [hook._resident_weights for hook in hooks]
                    with pytest.MonkeyPatch.context() as fault:
                        fault.setattr(backend_module.current_omni_platform, "synchronize", fail_sync)
                        with pytest.raises(RuntimeError, match="stream drain"):
                            backend.offload_resident_layers()
                    assert all(hook._resident_weights is owner for hook, owner in zip(hooks, owners, strict=True))
                    backend.offload_resident_layers()

                    for shard in hooks[0].cpu_shards.values():
                        shard.zero_()
                    reference = _Pipeline(count)
                    reference.load_state_dict(expected_state)
                    for parameter in reference.transformer.blocks[0].parameters():
                        parameter.zero_()
                    backend.load_resident_layers()
                    assert torch.equal(pipeline(value), reference(value))
                    backend.offload_resident_layers()
                backend.disable()
                assert not backend._allgather_resident_hooks
                if residents:
                    assert pipeline._dlo_residency_controller is None
    finally:
        dist.destroy_process_group()


def test_allgather_resident_lifecycle(tmp_path):
    torch.multiprocessing.spawn(_run_resident_lifecycle, args=(str(tmp_path / "rendezvous"),), nprocs=2)


@dataclass
class _Coordinator:
    device_group: dist.ProcessGroup
    cpu_group: dist.ProcessGroup
    rank: int
    rank_in_group: int
    world_size: int
    ranks: list[int]


def _run_cross_group_allocation_failure(rank: int, rendezvous: str, sharding: str) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        for ranks in ([0, 2], [1, 3]):
            group = dist.new_group(ranks)
            if rank in ranks:
                coordinator = _Coordinator(
                    device_group=group,
                    cpu_group=group,
                    rank=rank,
                    rank_in_group=ranks.index(rank),
                    world_size=2,
                    ranks=ranks,
                )
        with pytest.MonkeyPatch.context() as patch, torch.no_grad():
            patch_offload_runtime(patch, backend_module.current_omni_platform, synchronize=True)
            patch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 2 if sharding == "dp" else 1)
            patch.setattr(parallel_state, "get_dp_group", lambda: coordinator)
            patch.setattr(parallel_state, "get_sp_group", lambda: coordinator)
            world = _Coordinator(dist.group.WORLD, dist.group.WORLD, rank, rank, 4, list(range(4)))
            patch.setattr(parallel_state, "get_world_group", lambda: world)
            torch.manual_seed(2101)
            pipeline = _Pipeline(3)
            value = torch.ones(1, 2)
            expected = pipeline(value)
            backend = backend_module.DistributedLayerwiseOffloadBackend(
                OffloadConfig(
                    strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
                    components=frozenset({"dit"}),
                    pin_cpu_memory=False,
                    dp_size=2,
                    dlo_use_allgather=True,
                    dlo_resident_layers=1,
                    chunk_size_bytes=16,
                ),
                torch.device("cpu"),
            )
            backend.enable(pipeline)
            original_empty = torch.empty

            def fail_allocation(*args, **kwargs):
                if rank == 3 and args and isinstance(args[0], int) and kwargs.get("device") == backend.device:
                    raise torch.OutOfMemoryError("injected cross-group resident OOM")
                return original_empty(*args, **kwargs)

            failed = torch.zeros(4, dtype=torch.int32)
            with pytest.MonkeyPatch.context() as fault:
                fault.setattr(torch, "empty", fail_allocation)
                try:
                    backend.load_resident_layers()
                except torch.OutOfMemoryError:
                    failed[rank] = 1
            dist.all_reduce(failed)
            assert failed.tolist() == [1, 1, 1, 1], f"Ranks escaped allocation failure: {failed.tolist()}"
            assert all(hook._resident_weights is None for hook in backend._allgather_resident_hooks)
            backend.load_resident_layers()
            assert torch.equal(pipeline(value), expected)
            backend.offload_resident_layers()
            backend.disable()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("sharding", ["dp", "sp"])
def test_allgather_resident_failure_reaches_other_parallel_groups(tmp_path, sharding):
    torch.multiprocessing.spawn(
        _run_cross_group_allocation_failure, args=(str(tmp_path / "rendezvous"), sharding), nprocs=4
    )
