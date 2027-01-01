# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the rotations used by one real AITER FP8 attention call on partial tiles."""

import math

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _hadamard_128(device: torch.device) -> torch.Tensor:
    base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32)
    matrix = base
    for _ in range(6):
        matrix = torch.kron(matrix, base)
    return matrix / math.sqrt(128)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("seq", [1, 3, 5])
@torch.inference_mode()
def test_fp8_hadamard_normalization_and_input_ownership_rocm(monkeypatch, seq: int) -> None:
    from aiter.ops import mha_v4_quant
    from aiter.ops.mha_v4 import mha_v4, native_fp8_format

    assert torch.version.hip is not None
    torch.manual_seed(12)
    projected = torch.randn(1, seq, 3, 2, 128, device="cuda", dtype=torch.bfloat16)
    original = projected.clone()
    query, key, value = (view.contiguous() for view in projected.unbind(dim=2))
    rotations = []
    rotate = mha_v4_quant.rotate_activation_hd128

    def capture(out, input, mean=None, partial_amax=None):
        rotate(out, input, mean, partial_amax)
        rotations.append((out.float(), mean))

    monkeypatch.setattr(mha_v4_quant, "rotate_activation_hd128", capture)
    fmt = native_fp8_format()
    output = mha_v4(query, key, value, fmt, fmt, fmt, softmax_scale=128**-0.5)
    assert output.shape == query.shape and output.dtype == query.dtype
    assert torch.isfinite(output).all()
    torch.testing.assert_close(projected, original, rtol=0, atol=0)
    for actual, expected in zip((query, key, value), original.unbind(dim=2), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert len(rotations) == 2
    (rotated_q, q_mean), (rotated_k, k_mean) = rotations
    assert q_mean is None
    mean = key.float().mean(dim=1)
    power = key.float().square().sum(dim=-1).mean(dim=1)
    center = mean.square().sum(dim=-1) > 0.85**2 * power
    torch.testing.assert_close(k_mean, mean * center.unsqueeze(-1), rtol=1e-5, atol=1e-5)

    matrix = _hadamard_128(query.device)
    for observed, source in ((rotated_q, query.float()), (rotated_k, key.float() - k_mean[:, None])):
        reference = (source @ matrix).bfloat16().float()
        torch.testing.assert_close(observed, reference, rtol=torch.finfo(torch.bfloat16).eps, atol=1e-6)

    restored_k = rotated_k + k_mean[:, None] @ matrix
    actual_scores = torch.einsum("bqhd,bkhd->bhqk", rotated_q, restored_k)
    reference_scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float())
    assert (actual_scores - reference_scores).norm() / (query.float().norm() * key.float().norm()) < 0.005
    for actual, source in ((rotated_q, query), (restored_k, key)):
        torch.testing.assert_close(actual.norm(dim=-1), source.float().norm(dim=-1), rtol=0.005, atol=0)
