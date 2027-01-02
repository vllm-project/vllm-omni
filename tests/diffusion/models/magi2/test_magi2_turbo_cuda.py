# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Byte-level checks of the optional MAGI-2 TurboVAED normalization."""

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.cuda import turbo_vae_norm
from vllm_omni.diffusion.models.magi2.layers.cuda.turbo_vae_norm import (
    _MIN_CHUNK_PIXELS,
    _pixel_chunk_lengths,
    try_rmsnorm_activation,
)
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
@pytest.mark.parametrize(
    ("shape", "transposed", "max_squares_bytes"),
    [
        ((1, 256, 9, 128, 224), False, 64 << 20),
        ((1, 256, 9, 128, 224), True, 64 << 20),
        ((1, 256, 9, 128, 224), False, 8 << 20),
        ((1, 256, 9, 128, 224), True, 8 << 20),
        ((1, 128, 17, 512, 512), True, 64 << 20),
    ],
)
@torch.inference_mode()
def test_turbo_norm_chunked_bit_parity_and_bounded_memory(shape, transposed, max_squares_bytes):
    data = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    x = data.transpose(1, 2).contiguous().transpose(1, 2) if transposed else data
    del data
    norm = _RMSNorm(1e-8)
    expected = norm(x, nn.SiLU())

    torch.accelerator.synchronize()
    base_mem = torch.accelerator.memory_allocated()
    torch.accelerator.reset_peak_memory_stats()
    actual = try_rmsnorm_activation(x, norm.eps, nn.SiLU(), max_squares_bytes=max_squares_bytes)
    torch.accelerator.synchronize()
    peak_delta = torch.accelerator.max_memory_allocated() - base_mem

    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    output_bytes = x.numel() * x.element_size()
    assert peak_delta <= output_bytes + max_squares_bytes + (16 << 20)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("shape", [(1, 256, 3, 149, 149), (1, 512, 1, 64, 513)])
@torch.inference_mode()
def test_turbo_norm_chunked_edge_shapes_bit_parity(shape, transposed):
    data = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    x = data.transpose(1, 2).contiguous().transpose(1, 2) if transposed else data
    norm = _RMSNorm(1e-8)
    expected = norm(x, nn.SiLU())
    actual = try_rmsnorm_activation(x, norm.eps, nn.SiLU())
    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.cpu
def test_turbo_norm_pixel_chunk_planner_invariants():
    assert _pixel_chunk_lengths(260, 128, 64 << 10) is None
    assert _pixel_chunk_lengths(256, 128, 64 << 10) == [128, 128]
    for channels in (64, 128, 256, 512):
        for cap in (64 << 10, 128 << 10, 1 << 20, 8 << 20, 64 << 20):
            for pixels in (256, 260, 384, 516, 1024, 32832, 262144):
                lengths = _pixel_chunk_lengths(pixels, channels, cap)
                if lengths is not None:
                    assert sum(lengths) == pixels
                    assert all(
                        cur_p >= _MIN_CHUNK_PIXELS and cur_p % 4 == 0 and cur_p * channels * 4 <= cap
                        for cur_p in lengths
                    )


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize(
    ("shape", "transposed", "expected_chunk_calls"),
    [
        ((1, 128, 2, 16, 16), False, 1),
        ((1, 128, 2, 16, 16), True, 2),
        ((1, 128, 2, 10, 26), False, 0),
        ((1, 128, 2, 10, 26), True, 0),
    ],
)
@torch.inference_mode()
def test_turbo_norm_tiny_cap_parity_and_fallback(monkeypatch, shape, transposed, expected_chunk_calls):
    data = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    x = data.transpose(1, 2).contiguous().transpose(1, 2) if transposed else data
    assert x.is_contiguous() is (not transposed)
    norm = _RMSNorm(1e-8)
    expected = norm(x, nn.SiLU())
    calls = []
    orig = turbo_vae_norm._run_pixel_chunked

    def spy(*args):
        calls.append(len(args[3]))
        return orig(*args)

    monkeypatch.setattr(turbo_vae_norm, "_run_pixel_chunked", spy)
    actual = try_rmsnorm_activation(x, norm.eps, nn.SiLU(), max_squares_bytes=64 << 10)
    assert len(calls) == expected_chunk_calls
    assert actual is not None and actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
