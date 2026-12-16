# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=2)]


def _compare_exchange(rank: int, rendezvous: str) -> None:
    import torch_npu  # noqa: F401

    from vllm_omni.diffusion.distributed.comm import all_to_all_4D

    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        torch.manual_seed(2101 + rank)
        with pytest.MonkeyPatch.context() as patch:
            for batch, contiguous, sync in (
                (1, True, False),
                (1, True, True),
                (2, True, False),
                (1, False, False),
                (1, rank == 0, False),
                (1, rank == 1, True),
            ):
                value = torch.randn(batch, 32, 7, 256, dtype=torch.bfloat16, device=f"npu:{rank}")[..., ::2]
                if contiguous:
                    value = value.contiguous()
                peers = [torch.empty_like(value) for _ in range(2)]
                dist.all_gather(peers, value.contiguous())
                expected = torch.cat([peer[:, rank * 16 : (rank + 1) * 16] for peer in peers], dim=2)
                for enabled in ("0", "1"):
                    patch.setenv("VLLM_OMNI_NPU_FUSED_H3_LAYOUT", enabled)
                    actual = all_to_all_4D(value, scatter_idx=1, gather_idx=2, group=dist.group.WORLD, use_sync=sync)
                    assert torch.equal(actual, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires two Ascend NPUs")
def test_reverse_all_to_all_preserves_rank_and_head_order(tmp_path):
    torch.multiprocessing.spawn(_compare_exchange, args=(str(tmp_path / "rendezvous"),), nprocs=2)
