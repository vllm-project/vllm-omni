# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Byte-level checks of the optional MAGI-2 TurboVAED normalization."""

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.cuda.turbo_vae_norm import try_rmsnorm_activation
from vllm_omni.diffusion.models.magi2.turbo_vae import _RMSNorm

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]

_CUDA = {"cuda": ["B200", "H100", "H200", "L4"]}


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("channels", [64, 128, 256, 512])
@pytest.mark.parametrize("transposed", [False, True])
@torch.inference_mode()
def test_turbo_norm_matches_bf16_rounding(channels, transposed):
    data = torch.randn((1, channels, 5, 21, 20), dtype=torch.bfloat16, device="cuda")
    x = data.transpose(1, 2).contiguous().transpose(1, 2) if transposed else data
    for activation in (None, nn.SiLU(), nn.ReLU()):
        norm = _RMSNorm(1e-6 if activation is None else 1e-8)
        expected = norm(x, activation)
        actual = try_rmsnorm_activation(x, norm.eps, activation)
        assert actual is not None and actual.stride() == expected.stride()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_turbo_norm_split_reduction():
    """The expanded FP32 tensor exceeds ATen's signed 32-bit indexing range."""
    x = torch.randn((1, 128, 17, 512, 512), dtype=torch.bfloat16, device="cuda")
    norm = _RMSNorm()
    expected = norm(x, nn.SiLU())
    norm.fused_rms_norm = True
    actual = norm(x, nn.SiLU())
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_turbo_norm_unsupported_inputs():
    x = torch.randn((1, 64, 3, 20, 20), dtype=torch.bfloat16, device="cuda")
    assert try_rmsnorm_activation(x, 1e-8, nn.GELU()) is None
    for value in (x.float(), x.transpose(3, 4), x[:, :32], x[:, :, :, :0, :]):
        assert try_rmsnorm_activation(value, 1e-8, nn.ReLU()) is None


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("transposed", [False, True])
@torch.inference_mode()
def test_turbo_norm_chunked_bit_parity_and_bounded_memory(transposed):
    """Chunking the FP32 squares workspace keeps bit-exact parity and bounds peak VRAM."""
    data = torch.randn((1, 256, 9, 128, 224), dtype=torch.bfloat16, device="cuda")
    x = data.transpose(1, 2).contiguous().transpose(1, 2) if transposed else data
    del data
    norm = _RMSNorm(1e-8)
    expected = norm(x, nn.SiLU())

    torch.accelerator.synchronize()
    base_mem = torch.accelerator.memory_allocated()
    torch.accelerator.reset_peak_memory_stats()
    actual = try_rmsnorm_activation(x, norm.eps, nn.SiLU())
    torch.accelerator.synchronize()
    peak_delta = torch.accelerator.max_memory_allocated() - base_mem

    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    # Full unchunked FP32 squares alone is 264 MiB (+ 132 MiB output = 396 MiB).
    # Single bounded <= 64 MiB workspace keeps peak delta well under output + 80 MiB.
    output_bytes = x.numel() * x.element_size()
    assert peak_delta < output_bytes + (80 << 20)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 256, 3, 149, 149),  # pixels % 4 != 0 (odd spatial count)
        (1, 512, 1, 64, 513),  # pixels % p_chunk == 64 < 128 (small tail rebalance)
    ],
)
@torch.inference_mode()
def test_turbo_norm_chunked_edge_shapes_bit_parity(shape):
    """Non-vec4 pixel counts and small-tail BCTHW shapes stay bit-exact with eager."""
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    norm = _RMSNorm(1e-8)
    expected = norm(x, nn.SiLU())
    actual = try_rmsnorm_activation(x, norm.eps, nn.SiLU())
    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
