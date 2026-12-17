# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.layers import indexed_modulation as im

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture(
    params=[
        pytest.param("cpu", marks=pytest.mark.cpu),
        pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
    ]
)
def device(request):
    return request.param


@pytest.fixture(params=[0, 5], ids=["empty", "repeated_indices"])
def modulation_inputs(request):
    rows = request.param
    generator = torch.Generator(device="cpu").manual_seed(1578)
    x, branch = (torch.randn(5, 256, generator=generator, device="cpu").bfloat16()[:rows] for _ in range(2))
    shift, scale, gate = (torch.randn(3, 256, generator=generator, device="cpu").bfloat16() for _ in range(3))
    weight = torch.randn(256, generator=generator, device="cpu").bfloat16()
    indices = torch.tensor([2, 0, 2, 1, 0], dtype=torch.long, device="cpu")[:rows]
    return x, branch, weight, shift, scale, gate, indices


def _assert_matches_cpu(actual: torch.Tensor, expected: torch.Tensor, device: str) -> None:
    assert actual.device.type == device
    torch.testing.assert_close(actual.cpu(), expected)


def _rms_norm_affine_fp32_reference(x, weight, shift, scale, indices, eps):
    x_fp32 = x.float()
    normalized = x_fp32 * torch.rsqrt(x_fp32.square().mean(-1, keepdim=True) + eps) * weight.float()
    return (normalized * (1.0 + scale.float()[indices]) + shift.float()[indices]).to(x.dtype)


def test_indexed_scale_shift_in_place(device, modulation_inputs):
    x, _, _, shift, scale, _, indices = modulation_inputs
    expected = im.indexed_scale_shift_(x.clone(), shift, scale, indices)
    target = x.to(device, copy=True)
    actual = im.indexed_scale_shift_(target, shift.to(device), scale.to(device), indices.to(device))
    assert actual is target
    _assert_matches_cpu(actual, expected, device)


def test_indexed_gate(device, modulation_inputs):
    x, branch, _, _, _, gate, indices = modulation_inputs
    args = (x, gate, branch, indices)
    expected = im.indexed_gate(*args)
    actual = im.indexed_gate(*(tensor.to(device) for tensor in args))
    _assert_matches_cpu(actual, expected, device)


def test_rms_norm_indexed_scale_shift(device, modulation_inputs):
    x, _, weight, shift, scale, _, indices = modulation_inputs
    args = (x, weight, shift, scale, indices)
    if device == "mps":
        expected = _rms_norm_affine_fp32_reference(*args, eps=1e-5)
    else:
        expected = im.rms_norm_indexed_scale_shift(*args, eps=1e-5)
    actual = im.rms_norm_indexed_scale_shift(*(tensor.to(device) for tensor in args), eps=1e-5)
    _assert_matches_cpu(actual, expected, device)


def test_indexed_gate_rms_norm_scale_shift(device, modulation_inputs):
    x, branch, weight, shift, scale, gate, indices = modulation_inputs
    args = (x, gate, branch, weight, shift, scale, indices)
    if device == "mps":
        expected_residual = (x.float() + gate.float()[indices] * branch.float()).to(x.dtype)
        expected_modulated = _rms_norm_affine_fp32_reference(expected_residual, weight, shift, scale, indices, eps=1e-5)
    else:
        expected_residual, expected_modulated = im.indexed_gate_rms_norm_scale_shift(*args, eps=1e-5)

    residual, modulated = im.indexed_gate_rms_norm_scale_shift(*(tensor.to(device) for tensor in args), eps=1e-5)
    assert residual.device.type == device
    torch.testing.assert_close(residual.cpu(), expected_residual, rtol=0, atol=0)
    _assert_matches_cpu(modulated, expected_modulated, device)


@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32], ids=["bf16_table", "fp32_table"])
@pytest.mark.parametrize("fused_gate", [False, True], ids=["standalone", "fused_gate"])
def test_rms_norm_affine_rounding_boundary(device, table_dtype, fused_gate):
    x = torch.ones((2, 5376), dtype=torch.bfloat16, device=device)
    weight = torch.full((x.shape[1],), 1.125, dtype=x.dtype, device=device)
    shift = torch.zeros((1, x.shape[1]), dtype=table_dtype, device=device)
    scale = torch.full_like(shift, 0.09375)
    indices = torch.zeros(x.shape[0], dtype=torch.long, device=device)
    if fused_gate:
        _, actual = im.indexed_gate_rms_norm_scale_shift(
            x, torch.zeros_like(shift), x, weight, shift, scale, indices, eps=1e-6
        )
    else:
        actual = im.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps=1e-6)

    expected_value = 1.2265625 if device == "mps" else 1.234375
    expected = torch.full(x.shape, expected_value, dtype=x.dtype, device="cpu")
    assert actual.device == x.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
