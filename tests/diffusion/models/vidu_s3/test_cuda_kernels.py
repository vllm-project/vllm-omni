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
