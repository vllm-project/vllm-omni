# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the production TP4 wire layouts and schedule on four CPU ranks."""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.pro_tp4 import gather_rows, split_experts

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _packets(rank, group):
    for counts, groups in [((3, 3, 2, 2), 1), ((4,) * 4, 2)]:
        width = 128
        codes = torch.arange(sum(counts) * width).view(-1, width).remainder(251).to(torch.int8)
        scales = torch.arange(sum(counts) * groups).float().view(-1, groups) / 17
        audio = torch.full((1, 3, 64), rank, dtype=torch.bfloat16)
        q, s, residual = gather_rows(
            codes.split(counts)[rank], scales.split(counts)[rank], counts, group, audio=audio, source=2
        )
        assert torch.equal(q, codes)
        assert torch.equal(s.view(torch.int32), scales.view(torch.int32))
        assert torch.equal(residual, torch.full_like(audio, 2))


def _moe(rank, group):
    counts = (7, 6, 6, 6)
    audio = torch.arange(sum(counts) * 8).float().view(-1, 8)
    x = torch.arange(24 * 16).float().view(-1, 16)
    weights = torch.arange(24).float()[:, None]
    indices = torch.arange(24).flip(0)[:, None]

    def compute(tokens, w, indices):
        return tokens + w * 5 + indices * 7 + rank

    reference = compute(x, weights, indices)
    dist.all_reduce(reference, group=group)
    for overlap in (False, True):
        side = (audio.split(counts)[rank], counts, lambda full: full + rank) if overlap else None
        local, partial = split_experts(compute, group, x, weights, indices, audio=side)
        assert torch.equal(local, reference.chunk(4)[rank])
        if overlap:
            assert torch.equal(partial, audio + rank)
        else:
            assert partial is None


@torch.no_grad()
def _avatar(rank, group):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as moe
    from vllm_omni.diffusion.models.vidu_s3.utils import split_sequence

    def rope(n):
        return moe.RotaryPhases(torch.ones(n, 8), torch.zeros(n, 8), (16,))

    def local(n):
        return split_sequence(torch.randn(n, 64).bfloat16(), group)

    def experts(x, weights, indices):
        return (x.float() * weights[:, :1] + indices[:, :1] + rank).bfloat16()

    torch.manual_seed(42)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(moe, "Attention", lambda *args, **kwargs: None)
        patch.setattr(moe, "apply_rotary", lambda x, *args, **kwargs: x)
        block = moe.MoEBlock(
            64,
            4,
            ffn=128,
            condition_ffn=128,
            num_experts=8,
            expert_hidden_size=128,
            top_k=8,
            reference_embeddings=2,
            avatar=True,
            first=False,
            last=False,
            tp_group=group,
            quantized=False,
        )
        block.precompute_adaln((torch.randn(1, 64).bfloat16(),))
        block.x_mlp.router.expert_bias.zero_()
        patch.setattr(block.x_mlp, "run_experts", experts)
        pos = moe.AvatarPositions(
            video=rope(24),
            audio=rope(moe.BODY_AUDIO),
            history_video=rope(0),
            history_audio=rope(0),
            references=rope(8),
            reference_sizes=(8,),
            reference_ids=torch.ones(8, dtype=torch.long),
            caption_tokens=9,
        )
        x, a, refs, caption = local(24), local(moe.BODY_AUDIO), local(8), local(9)
        ck: list[moe.AvatarCaptionKV] = []
        rk: list[moe.AvatarReferenceKV] = []
        vx, ax, rx, cx, _ = block.avatar(x, a, refs, caption, 0, pos, (), caption_pending=ck, reference_pending=rk)
        assert (vx.shape, ax.shape, rx.shape, cx.shape) == (x.shape, a.shape, refs.shape, caption.shape)
        pos = pos._replace(references=None)

        def body():
            return block.avatar(x, a, None, None, 0, pos, (), caption_kv=ck[0], reference_kv=rk[0])

        regular = body()
        block.self_attention.tp4_exchange = True
        patch.setattr(block.x_mlp, "can_split", lambda x, counts: counts == (6,) * 4)
        torch.testing.assert_close(body(), regular, rtol=0, atol=0)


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
        _packets(rank, dist.group.WORLD)
        _moe(rank, dist.group.WORLD)
        _avatar(rank, dist.group.WORLD)
        _upload_errors(rank, dist.group.WORLD)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp4_collectives(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)
