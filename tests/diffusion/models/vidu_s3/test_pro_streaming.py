# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Vidu S3 TP4 memory policy, without a production checkpoint."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_omni.diffusion.models.vidu_s3 import pro_streaming as offload

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_realtime_reserve_uses_largest_outstanding_upload():
    backbone = nn.Linear(8, 8, bias=False)
    backbone.register_buffer("resident", torch.empty(2048, device="meta"))
    refiner = nn.Linear(8, 9)
    encoder = nn.Linear(10, 12, bias=False)
    assert offload.pending_upload_bytes(backbone, refiner, encoder) == 10 * 12 * 4
    assert offload.pending_upload_bytes(backbone, refiner) == (8 * 9 + 9) * 4


def test_master_restored_on_stage_change_and_abort(monkeypatch):
    monkeypatch.setattr(offload, "MIN_STAGED_BYTES", 8)
    monkeypatch.setattr(offload, "upload", lambda module, device: module.to("meta"))

    def stage():
        module = nn.Module()
        layer = module.proj = nn.Module()
        layer.register_buffer("weight", torch.arange(16))
        return offload.StreamingStage(module, backbone=False)

    backbone, refiner = stage(), stage()
    master = backbone.module.proj.weight
    monkeypatch.setattr(offload.dist, "all_reduce", lambda value, group: None)
    weights = offload.StreamingWeights(nn.Identity(), torch.device("cpu"), backbone, refiner, object())
    with weights.use(backbone):
        assert backbone.module.proj.weight.is_meta
    with weights.encode():
        assert backbone.module.proj.weight is master
        assert not backbone.masters
    with weights.use(backbone):
        pass
    with pytest.raises(RuntimeError, match="abort"):
        with weights.use(refiner):
            assert backbone.module.proj.weight is master
            assert refiner.module.proj.weight.is_meta
            raise RuntimeError("abort")
    weights.close_session()
    assert weights.active is None and not refiner.masters
    assert torch.equal(refiner.module.proj.weight, torch.arange(16))


def _stream_prompt_errors(rank, group):
    from vllm_omni.diffusion.models.vidu_s3.pro_streaming import StreamingStage, StreamingWeights

    encoder = nn.Linear(2, 2)
    backbone = StreamingStage(nn.Identity(), backbone=True)
    refiner = StreamingStage(nn.Identity(), backbone=False)
    weights = StreamingWeights(encoder, torch.device("cpu"), backbone, refiner, group)

    def offload():
        if rank == 3:
            raise RuntimeError("prompt cleanup failed")
        return encoder

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(encoder, "cpu", offload)
        with pytest.raises(RuntimeError, match="prompt cleanup failed" if rank == 3 else "another TP rank"):
            with weights.encode():
                dist.barrier(group=group)
    with weights.encode():
        dist.barrier(group=group)


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank, timeout=timedelta(seconds=60))
    try:
        _stream_prompt_errors(rank, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_stream_prompt_failures(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)
