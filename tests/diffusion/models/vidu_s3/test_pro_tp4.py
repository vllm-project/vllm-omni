# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the production TP4 upload failure paths on four CPU ranks."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _upload_errors(rank, group):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from vllm_omni.diffusion.models.vidu_s3 import pro_offload

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.accelerator, "current_stream", lambda device: MagicMock())
        patch.setattr(torch.accelerator, "device_index", lambda index: nullcontext())
        patch.setattr(torch, "Stream", lambda device: MagicMock(device_index=0))

        def copy(module, device):
            if rank == 1:
                raise RuntimeError("copy failed")

        patch.setattr(pro_offload, "upload", copy)
        with pytest.raises(RuntimeError, match="copy failed" if rank == 1 else "another TP rank"):
            with pro_offload.overlap_upload(nn.Identity(), torch.device("cpu"), group):
                dist.barrier(group=group)

        patch.setattr(pro_offload, "upload", lambda module, device: None)
        with pytest.raises(RuntimeError, match="preparation failed" if rank == 2 else "another TP rank"):
            with pro_offload.overlap_upload(nn.Identity(), torch.device("cpu"), group):
                dist.barrier(group=group)
                if rank == 2:
                    raise RuntimeError("preparation failed")


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank, timeout=timedelta(seconds=60))
    try:
        _upload_errors(rank, dist.group.WORLD)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp4_collectives(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)
