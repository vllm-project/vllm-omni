# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _check_exchange(rank: int, rendezvous: str) -> None:
    from vllm_omni.diffusion.models.vidu_s3.refiner_collectives import RefinerAsyncAudioExchange, RefinerPackedAVExchange
    from vllm_omni.diffusion.models.vidu_s3.utils import heads_to_sequence, sequence_counts, sequence_to_heads

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        group = dist.group.WORLD
        exchange = RefinerPackedAVExchange(group, "both")
        overlap = RefinerAsyncAudioExchange(group, "video-qkv")
        for video_tokens, audio_tokens in ((20, 11), (17, 3), (1, 1), (24, 9)):
            video_counts, audio_counts = sequence_counts(video_tokens, group), sequence_counts(audio_tokens, group)
            gen = torch.Generator().manual_seed(271 + rank)

            def local_qkv(counts):
                # Preserve the actual projection layout before the exchange.
                return torch.randn((1, counts[rank], 8, 3, 16), generator=gen).bfloat16().permute(1, 2, 0, 3, 4)

            def output(tokens):
                return torch.randn((1, 2, tokens, 16), generator=gen).bfloat16().permute(2, 1, 0, 3)

            video, audio = local_qkv(video_counts), local_qkv(audio_counts)
            ref_qkv = sequence_to_heads(video, video_counts, group), sequence_to_heads(audio, audio_counts, group)
            got_qkv = exchange.qkv(video, audio, video_counts, audio_counts)
            qk = sequence_to_heads(video[..., :2, :], video_counts, group)
            pending_v = overlap.start_qkv(video[..., 2:, :], video_counts)
            assert torch.equal(qk, ref_qkv[0][..., :2, :])
            assert torch.equal(pending_v.wait(), ref_qkv[0][..., 2:, :])
            # Receive V into the video prefix without writing the subsequent audio slots.
            v_joint = video.new_full((video_tokens + audio_tokens, *ref_qkv[0][..., 2:, :].shape[1:]), -3)
            pending_joint = overlap.start_qkv(video[..., 2:, :], video_counts, out=v_joint[:video_tokens])
            assert torch.equal(pending_joint.wait(), ref_qkv[0][..., 2:, :])
            assert v_joint[:video_tokens].data_ptr() == pending_joint.recv.data_ptr()
            assert (v_joint[video_tokens:] == -3).all()
            assert torch.equal(sequence_to_heads(video, video_counts, group, equal_splits=True), ref_qkv[0])
            video, audio = output(video_tokens), output(audio_tokens)
            ref_out = heads_to_sequence(video, video_counts, group), heads_to_sequence(audio, audio_counts, group)
            got_out = exchange.output(video, audio, video_counts, audio_counts)
            pending_out = overlap.start_output(audio, audio_counts)
            assert torch.equal(overlap.finish_output(pending_out), ref_out[1])
            assert torch.equal(heads_to_sequence(video, video_counts, group, equal_splits=True), ref_out[0])
            # Run another exchange with the same scratch before checking the
            # outputs: none of the values may alias its receive buffer.
            exchange.output(-video, -audio, video_counts, audio_counts)
            for actual, expected in zip((*got_qkv, *got_out), (*ref_qkv, *ref_out), strict=True):
                assert actual.is_contiguous()
                assert torch.equal(actual, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo backend")
def test_refiner_collectives_match_unpacked_on_every_rank(tmp_path):
    mp.spawn(_check_exchange, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)
