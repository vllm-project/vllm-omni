# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Four-rank NCCL reconstruction, subgroup ordering and partial local Units."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.diffusion.weight_management.offload.test_ring_allgather_gpu import nccl_worker, spawn_nccl
from tests.diffusion.weight_management.offload.test_ring_allgather_multiproc import check_forwards, make_case
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.weight_management.components import ShardGroupSpec
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.parallel,
    *hardware_marks(res={"cuda": "L4"}, num_cards=4),
]


def overlap_worker(rank, rendezvous, pin, world_size):
    """Interleave world and disjoint subgroup gathers with odd-rank local Units."""
    torch.set_num_threads(1)
    torch.accelerator.set_device_index(rank)
    device = current_omni_platform.get_torch_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
        device_id=device,
    )
    case = None
    try:
        members = ((0, 2), (1, 3))
        pairs = [dist.new_group(ranks, timeout=timedelta(seconds=30)) for ranks in members]
        groups = {
            "dit": (AllGatherGroup("dit", tuple(range(world_size)), dist.group.WORLD),),
            "other": tuple(
                AllGatherGroup("other", ranks, group if rank in ranks else None) for ranks, group in zip(members, pairs)
            ),
        }
        with pytest.MonkeyPatch.context() as monkeypatch:
            case = make_case(
                monkeypatch,
                rank,
                world_size,
                dist.group.WORLD,
                device=device,
                platform=current_omni_platform,
                groups=groups,
                shard_groups={"other": ShardGroupSpec("other", 2, rank % 2)},
                local=True,
                pin=pin,
            )
            check_forwards(case)
            check_forwards(case, component="other")
            assert hasattr(case.model, "encoder") == bool(rank % 2)
            for order in ((0, 2, 1, 1, 0), (2, 0, 1), (0, 1, 2)):
                with case.runtime.execution(), case.runtime.grad_mode():
                    for index in order:
                        for name in ("dit", "encoder", "other"):
                            if not hasattr(case.model, name):
                                continue
                            block = getattr(case.model, name).blocks[index]
                            expected = case.values[f"{name}.blocks.{index}.weight"]
                            inputs = torch.ones(1, expected.shape[1], device=device)
                            output = block(inputs)
                            assert torch.equal(output.cpu(), torch.nn.functional.linear(inputs.cpu(), expected))
                            for field in ("weight", "extra"):
                                actual = getattr(block, field).detach().cpu().view(torch.uint8)
                                assert torch.equal(
                                    actual, case.values[f"{name}.blocks.{index}.{field}"].view(torch.uint8)
                                )
            case.runtime.before_sleep()
            case.runtime.after_wake()
            check_forwards(case)
            check_forwards(case, component="other")
            case.runtime.close()
            case.runtime.close()
            assert case.storage._phase == "closed"
    finally:
        if case is not None:
            case.runtime.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("pin", [False, True], ids=["pageable", "pinned"])
@pytest.mark.parametrize("worker", [nccl_worker, overlap_worker], ids=["queued-compute", "partial-local-subgroups"])
def test_four_rank_nccl_ring_matches_full_load(tmp_path, pin, worker):
    """Keep the four-card selection separate from the existing two-card tests."""
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 4:
        pytest.skip("requires four allocated CUDA devices")
    spawn_nccl(worker, f"file://{tmp_path / 'nccl'}", pin, 4)
