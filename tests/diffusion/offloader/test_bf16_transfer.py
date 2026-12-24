# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.bf16_transfer import BLOCK, HOST_CHUNK, pack_bf16, restore_bf16, unpack_bf16
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _test_weights(count: int) -> torch.Tensor:
    weights = torch.randn(count, generator=torch.Generator().manual_seed(17)).to(torch.bfloat16)
    bits = weights.view(torch.int16)
    bits[:4] = torch.tensor([0, -32768, 1, -32767], dtype=torch.int16)
    bits[256:260] = torch.tensor([0x7FC1, 0x7F80, -128, 0x7F81], dtype=torch.int16)
    return weights


@pytest.mark.cpu
@pytest.mark.parametrize("count", [8193, HOST_CHUNK * BLOCK + 17])
def test_packed_bf16_restores_special_words_and_a_partial_block(count):
    weights = _test_weights(count)
    packed = pack_bf16(weights, pin_memory=False)
    assert packed is not None
    assert packed.numel() < weights.numel() * weights.element_size()
    assert torch.equal(restore_bf16(packed, weights.numel()).view(torch.int16), weights.view(torch.int16))


@pytest.mark.cpu
def test_bf16_transfer_keeps_incompressible_blocks_raw():
    pattern = torch.tensor([0x0400, 0x5000, 0x7F80, 0x7FC1], dtype=torch.int16)
    alternating = pattern.repeat(256)
    assert pack_bf16(alternating.view(torch.bfloat16), pin_memory=False) is None


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_cuda_bf16_transfer_restores_exact_bits():
    weights = _test_weights(4 * 8192 + 17)
    packed = pack_bf16(weights)
    assert packed is not None
    packed_device = packed.to("cuda")
    output = torch.empty(weights.numel(), dtype=torch.bfloat16, device="cuda")
    unpack_bf16(packed_device, output, weights.numel())
    assert torch.equal(output.cpu().view(torch.int16), weights.view(torch.int16))


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.no_grad()
def test_rank_local_packing_restores_cpu_weights_and_can_be_reenabled():
    device = current_omni_platform.get_torch_device()
    pipeline = nn.Module()
    pipeline._offload_plan = OffloadPlan(block_attrs={"transformer": ("blocks",)}, pack_rank_local_bf16=True)
    pipeline.transformer = nn.Module()
    blocks = nn.ModuleList(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16) for _ in range(2))
    pipeline.transformer.blocks = blocks

    weights = []
    for index, block in enumerate(blocks):
        weight = (torch.arange(4096).remainder(31) + 1 + index).to(torch.bfloat16).reshape(64, 64).T
        block.weight = nn.Parameter(weight.clone(), requires_grad=False)
        weights.append(weight)

    inputs = torch.ones((1, 64), dtype=torch.bfloat16, device=device)
    expected = F.linear(F.linear(inputs, weights[0].to(device)), weights[1].to(device))
    backend = DistributedLayerwiseOffloadBackend(
        OffloadConfig(strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE, dlo_use_allgather=False), device
    )

    for _ in range(2):
        backend.enable(pipeline)
        hooks = backend._all_hook_groups[0]
        assert all(hook.packed_bf16 is not None for hook in hooks)
        assert hooks[0].packed_bf16_scratch is hooks[1].packed_bf16_scratch
        actual = blocks[1](blocks[0](inputs))
        assert torch.equal(actual, expected)

        backend.disable()
        for block, expected_weight in zip(blocks, weights, strict=True):
            assert block.weight.device.type == "cpu"
            assert block.weight.stride() == expected_weight.stride()
            assert torch.equal(block.weight, expected_weight)
