# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.helpers.distributed import start_collective_workers
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D, all_to_all_5D
from vllm_omni.diffusion.models.taomate_h3.qkv_pack import (
    HAS_TRITON,
    exchange_packed_output,
    exchange_packed_qkv,
    try_pack_qkv,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
_REQUIRES_CUDA = pytest.mark.skipif(
    not current_omni_platform.is_cuda() or not HAS_TRITON, reason="requires NVIDIA CUDA and Triton"
)


def _qkv_inputs(tokens: int, device: torch.device, rank: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = (tokens, 3, 56, 128)
    bits = torch.arange(tokens * 3 * 56 * 128, device=device, dtype=torch.int32) + rank * 1009
    q, k, v = bits.to(torch.int16).view(torch.bfloat16).view(shape).unbind(1)
    # Q is contiguous, K has a strided feature dimension, and V keeps the
    # projection's original token stride and storage offset.
    strided_key = torch.empty((tokens, 56, 256), device=device, dtype=k.dtype)[..., ::2]
    strided_key.copy_(k)
    return q.contiguous(), strided_key, v


@pytest.mark.cpu
def test_qkv_pack_falls_back_on_cpu() -> None:
    qkv = _qkv_inputs(7, torch.device("cpu"))
    assert try_pack_qkv(*qkv, 2) is None


@_REQUIRES_CUDA
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("tokens", [37, 2112])
def test_qkv_pack_matches_legacy_send(world_size: int, tokens: int) -> None:
    qkv = _qkv_inputs(tokens, torch.device("cuda"))
    expected = torch.stack(qkv, dim=1).view(1, tokens, 3, world_size, 56 // world_size, 128)
    expected = expected.transpose(0, 3).contiguous()
    send = try_pack_qkv(*qkv, world_size)
    assert send is not None
    assert send.shape == expected.shape
    assert send.is_contiguous()
    assert torch.equal(send.view(torch.int16), expected.view(torch.int16))


def _compare_qkv_exchange(rank: int, port: int) -> None:
    world_size = 2
    tokens = 37
    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=60),
    )
    try:
        qkv = _qkv_inputs(tokens, device, rank)
        expected = all_to_all_5D(torch.stack(qkv, dim=1).unsqueeze(0))
        send = try_pack_qkv(*qkv, world_size)
        assert send is not None
        actual = exchange_packed_qkv(send, dist.group.WORLD)
        assert actual.shape == (1, world_size * tokens, 3, 28, 128)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        for actual_part, expected_part in zip(actual[0].unbind(1), expected[0].unbind(1)):
            assert actual_part.shape == (world_size * tokens, 28, 128)
            assert actual_part.stride() == expected_part.stride()
    finally:
        dist.destroy_process_group()


@_REQUIRES_CUDA
@hardware_test(res={"cuda": "H100"}, num_cards=2)
def test_qkv_pack_matches_legacy_nccl() -> None:
    start_collective_workers(_compare_qkv_exchange, args=(get_open_port(),), nprocs=2, device_kind="cuda")


def _compare_output_exchange(rank: int, world_size: int, port: int) -> None:
    tokens, heads, head_dim = 11, 56 // world_size, 128
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        generator = torch.Generator().manual_seed(9111 + rank)
        shape = (tokens * world_size, heads, head_dim)
        output = torch.randint(-32768, 32768, shape, generator=generator, dtype=torch.int16).view(torch.bfloat16)
        for padding in (0, 3):
            if padding:
                output[-padding:].zero_()
            group = dist.group.WORLD
            baseline = SeqAllToAll4D.apply(group, output.unsqueeze(0), 1, 2, False)[0]
            actual = exchange_packed_output(output, world_size, group)
            assert actual.shape == (tokens, 56, head_dim)
            assert actual.is_contiguous()
            assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))
            if padding and rank == world_size - 1:
                assert torch.count_nonzero(actual[-padding:]).item() == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_direct_output_exchange_matches_legacy_gloo(world_size: int) -> None:
    start_collective_workers(
        _compare_output_exchange, args=(world_size, get_open_port()), nprocs=world_size, device_kind="cpu"
    )
