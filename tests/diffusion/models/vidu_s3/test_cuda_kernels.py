# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 kernels on CUDA against their eager expressions."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.fixture(autouse=True)
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")


def _eager_swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swiglu_matches_the_eager_expression_bit_for_bit(dtype):
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu

    generator = torch.Generator().manual_seed(0)
    x = (torch.randn((3, 257, 2 * 96), generator=generator) * 6).to("cuda", dtype)
    assert torch.equal(swiglu(x), _eager_swiglu(x))


def test_swiglu_matches_the_eager_expression_for_every_finite_bf16_gate():
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu

    gate = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[gate.float().isfinite()].to("cuda")
    generator = torch.Generator().manual_seed(1)
    for _ in range(4):
        up = torch.randn(gate.shape, generator=generator).to("cuda", torch.bfloat16)
        x = torch.cat((gate[:, None], up[:, None]), dim=-1)
        actual, expected = swiglu(x), _eager_swiglu(x)
        assert torch.equal(actual.isnan(), expected.isnan())
        assert torch.equal(actual.nan_to_num(), expected.nan_to_num())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_int8_linear_does_not_depend_on_the_tile(monkeypatch, dtype, group_size):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(0)
    m, k, n = 300, 512, 384
    x = torch.randn((m, k), generator=generator).to("cuda", dtype)
    weight = torch.randint(-64, 64, (n, k), generator=generator, dtype=torch.int8).to("cuda")
    scale = (torch.rand((n, k // group_size), generator=generator) * 0.02 + 1e-3).to("cuda")
    outputs = []
    for tile in ((16, 64, 2), (64, 128, 2), (64, 128, 3), (128, 128, 2)):
        monkeypatch.setattr(
            gemm, "_int8_tile", lambda m, n, group, device, tile=tile: (tile[0], tile[1], max(32, group), 4, tile[2])
        )
        outputs.append(gemm.int8_linear(x, weight, scale))
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])
    assert outputs[0].float().abs().mean().item() > 0.05


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("with_selector", [False, True])
@pytest.mark.parametrize("width", [256, 200])
def test_rms_scale_stays_within_one_bf16_step_of_the_eager_expression(with_residual, with_selector, width):
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import refiner_affine
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import rms_scale

    generator = torch.Generator().manual_seed(0)
    x = torch.randn((2, 131, width), generator=generator).to("cuda", torch.bfloat16)
    residual = torch.randn((2, 131, width), generator=generator).to("cuda", torch.bfloat16) if with_residual else None
    if with_selector:
        scale = torch.randn((width, 3), generator=generator).to("cuda").T
        selector = torch.randint(0, 3, (2, 131), generator=generator).to("cuda")
    else:
        scale, selector = torch.randn((width,), generator=generator).to("cuda"), None
    actual = rms_scale(x, scale, residual, selector=selector).float()
    expected = refiner_affine(x, scale, residual, selector=selector).float()
    step = expected.abs().clamp_min(1e-3) * 2.0**-7
    assert bool(((actual - expected).abs() <= step).all())
    assert (actual != expected).float().mean().item() < 1e-3


def test_rms_scale_rejects_fp32_activations():
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import rms_scale

    with pytest.raises(ValueError, match="BF16 or FP16"):
        rms_scale(torch.zeros((2, 8), device="cuda"), torch.ones(8, device="cuda"))
