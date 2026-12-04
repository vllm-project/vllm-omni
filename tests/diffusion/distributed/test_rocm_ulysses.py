# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Packed RCCL Ulysses versus independently gathered rank/head slices."""

import os

import pytest
import torch
import torch.distributed as dist

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator

pytestmark = [pytest.mark.local_model, *hardware_marks(res={"rocm": "MI325"}, num_cards=4)]


def _reference(tensor, rank, scatter, gather):
    peers = [torch.empty_like(tensor.contiguous()) for _ in range(4)]
    dist.all_gather(peers, tensor.contiguous())
    return torch.cat([x.chunk(4, dim=scatter)[rank] for x in peers], dim=gather)


def _worker(rank, rendezvous):
    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=4)
    try:
        group = object.__new__(SequenceParallelGroupCoordinator)
        group.ulysses_group = dist.group.WORLD
        group.ulysses_world_size = 4
        group.ulysses_rank = rank
        group.ring_world_size = group.allgather_world_size = 1
        os.environ["VLLM_OMNI_PACKED_QKV"] = "1"
        os.environ["VLLM_OMNI_ROCM_H3_PACKED_QKV"] = "1"
        strategy = UlyssesParallelAttention(group, 2, 1, False)
        torch.manual_seed(10 + rank)
        with torch.inference_mode():
            for rows in (17, 33, 9440):
                q, k, v = torch.randn((1, rows, 3, 56, 128), device=device, dtype=torch.bfloat16).unbind(2)
                if rank == 1:
                    storage = q.new_empty(q.numel() + 1)
                    v = storage[1:].view_as(q).copy_(v)
                strided = rank % 2 == 0
                metadata = AttentionMetadata(extra={"accepts_strided_ulysses_qkv": strided})
                Q, K, V, _, ctx = strategy.pre_attention(q, k, v, metadata)
                assert ctx.rocm_h3_packed
                for received, tensor in zip((Q, K, V), (q, k, v)):
                    torch.testing.assert_close(received, _reference(tensor, rank, 2, 1), rtol=0, atol=0)
                    assert received.is_contiguous() == (not strided)
                    if strided:
                        assert received.stride()[1:] == (3 * 14 * 128, 128, 1)
                out = torch.randn(1, 4 * rows, 14, 256, device=device, dtype=q.dtype)[..., ::2]
                actual = strategy.post_attention(out, ctx)
                assert actual.is_contiguous()
                torch.testing.assert_close(actual, _reference(out, rank, 1, 2), rtol=0, atol=0)
                torch.testing.assert_close(strategy.post_attention(Q, ctx), q, rtol=0, atol=0)

            def round_trip():
                received, _, _, _, context = strategy.pre_attention(q, k, v, metadata)
                return received, strategy.post_attention(received, context)

            device_module = torch.get_device_module(device)
            stream = device_module.Stream(device=device)
            stream.wait_stream(device_module.current_stream())
            with device_module.stream(stream):
                round_trip()
            device_module.current_stream().wait_stream(stream)
            dist.barrier()
            graph = device_module.CUDAGraph()
            with device_module.graph(graph, stream=stream):
                captured, restored = round_trip()
            q.add_(1)
            graph.replay()
            torch.testing.assert_close(captured, _reference(q, rank, 2, 1), rtol=0, atol=0)
            torch.testing.assert_close(restored, q, rtol=0, atol=0)
            graph.reset()
            q = q[:, :, :8]
            Q, _, _, _, ctx = strategy.pre_attention(q, q, q, None)
            assert not ctx.rocm_h3_packed
            torch.testing.assert_close(strategy.post_attention(Q, ctx), q, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_packed_rocm_ulysses(tmp_path):
    if torch.version.hip is None or torch.accelerator.device_count() < 4:
        pytest.skip("Requires four ROCm GPUs")
    torch.multiprocessing.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=4)
