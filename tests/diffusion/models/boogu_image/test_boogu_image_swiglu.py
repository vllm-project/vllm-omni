# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.boogu_image.boogu_image_transformer import (
    _use_native_bf16_silu,
    swiglu,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("device_type", "x_dtype", "y_dtype", "expected"),
    [
        ("npu", torch.bfloat16, torch.bfloat16, True),
        ("npu", torch.bfloat16, torch.float32, False),
        ("npu", torch.float16, torch.float16, False),
        ("cuda", torch.bfloat16, torch.bfloat16, False),
        ("cpu", torch.bfloat16, torch.bfloat16, False),
    ],
)
def test_native_bf16_silu_selection(
    device_type: str, x_dtype: torch.dtype, y_dtype: torch.dtype, expected: bool
) -> None:
    assert _use_native_bf16_silu(device_type, x_dtype, y_dtype) is expected


def _chunked_gate_up(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Mirror the caller: a merged projection output of shape (tokens, 2 * inner)
    # split with `chunk(2, dim=-1)`, so both halves are strided last-dim views.
    halves = torch.cat((gate, up), dim=-1).chunk(2, dim=-1)
    return halves[0], halves[1]


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("up_value", [-0.625, 0.5, 3.0])
def test_native_bf16_swiglu_matches_fp32_activation(up_value: float) -> None:
    pytest.importorskip("torch_npu")
    # Cover every finite BF16 bit pattern, including subnormals and signed zero
    # (65280 finite values out of the 65536 patterns).
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    finite = bits.view(torch.bfloat16)
    finite = finite[torch.isfinite(finite)].reshape(255, 256)
    gate, up = _chunked_gate_up(finite, torch.full_like(finite, up_value))
    assert gate.shape == finite.shape
    assert not gate.is_contiguous()
    gate, up = gate.to("npu"), up.to("npu")

    # The BF16 intermediate itself must match the FP32 round trip bit for bit;
    # comparing only the product can hide a 1-ulp difference in SiLU.
    native_activation = F.silu(gate)
    fp32_activation = F.silu(gate.float()).to(gate.dtype)
    assert torch.equal(native_activation.cpu().view(torch.int16), fp32_activation.cpu().view(torch.int16))

    actual = swiglu(gate, up)
    expected = fp32_activation * up
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_swiglu_cpu_keeps_fp32_activation(dtype: torch.dtype) -> None:
    gate = torch.tensor([[-10, -1, 0, 0.25, 10]], dtype=dtype)
    up = torch.tensor([[2, -3, 4, 0.125, 0.5]], dtype=dtype)
    h1, h2 = _chunked_gate_up(gate, up)
    expected = F.silu(h1.float()).to(dtype) * h2

    torch.testing.assert_close(swiglu(h1, h2), expected, rtol=0, atol=0)
