# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""All encoder ranks agree on missing or extra task outputs before tensor gather."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.minimax_h3.vae_encode_tiling import _gather_clip_results

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _check_rank_output_counts(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=30))
    try:
        for case in ("no_cls", "with_cls", "missing_moments", "missing_cls", "extra_moments", "extra_cls", "idle_cls"):
            moments = [torch.tensor([rank + 1.0])] if rank < 2 else []
            cls = [torch.tensor([rank + 11.0])] if rank < 2 and case != "no_cls" else []
            if rank == 1:
                if case == "missing_moments":
                    moments = []
                elif case == "missing_cls":
                    cls = []
                elif case == "extra_moments":
                    moments *= 2
                elif case == "extra_cls":
                    cls *= 2
            if rank == 2 and case == "idle_cls":
                cls = [torch.tensor([13.0])]
            if case not in ("no_cls", "with_cls"):
                with pytest.raises(ValueError, match="different per-task tensor layouts"):
                    _gather_clip_results(moments, cls, 1, 2, dist.group.WORLD, torch.device("cpu"))
            else:
                values, tokens = _gather_clip_results(moments, cls, 1, 2, dist.group.WORLD, torch.device("cpu"))
                assert torch.equal(values[0], torch.tensor([1.0, 2.0]))
                if case == "no_cls":
                    assert tokens == []
                else:
                    assert torch.equal(tokens[0], torch.tensor([11.0, 12.0]))
    finally:
        dist.destroy_process_group()


def test_reference_encode_rejects_wrong_task_counts_on_all_ranks(tmp_path):
    mp.spawn(_check_rank_output_counts, args=((tmp_path / "count-group").as_uri(),), nprocs=3)
