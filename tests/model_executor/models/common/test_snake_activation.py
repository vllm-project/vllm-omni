# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the SnakeBeta Triton kernel's flat offsets (issue #12298).

The kernel computed pointer offsets in int32; once the flat offset passed
2**31 it wrapped negative while the mask still compared the wrapped value,
reading out-of-bounds memory (silent corruption or an illegal-address fault).
These tests drive both grid branches past that boundary. The workspaces are a
few GiB, so the tests skip when the accelerator cannot hold them.
"""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.common.snake_activation import SnakeBeta

B, C, T = 33, 64, 1 << 20  # 2,214,592,352 flat elements: offsets pass 2**31

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only Triton SnakeBeta path"),
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "H100"}, num_cards=1),
]


def _skip_if_not_enough_memory() -> None:
    free, _ = torch.cuda.mem_get_info()
    input_bytes = B * C * T * torch.empty((), dtype=torch.bfloat16).element_size()
    # Input and output plus headroom for the CUDA test process and Triton runtime.
    needed = 2 * input_bytes + (1 << 30)
    if needed > free:
        pytest.skip(f"needs {needed / 2**30:.1f} GiB of free device memory, only {free / 2**30:.1f} GiB available")


@pytest.mark.parametrize("channels_last", [False, True])
@torch.inference_mode()
def test_snake_beta_triton_offsets_past_int32_wrap(channels_last: bool) -> None:
    """Outputs just past the 2**31 flat-offset boundary must match the eager math."""
    _skip_if_not_enough_memory()
    torch.manual_seed(1101)
    snake = SnakeBeta(C).cuda()
    snake.preserve_channels_last = channels_last

    if channels_last:
        # This view has channels-last storage without allocating a second input copy.
        x = torch.randn(B, T, C, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    else:
        x = torch.randn(B, C, T, dtype=torch.bfloat16, device="cuda")

    out = snake(x)
    assert SnakeBeta._triton_kernel is not False, "Triton SnakeBeta unavailable"
    assert SnakeBeta._triton_kernel is not None
    assert out.dtype == x.dtype
    assert out.shape == x.shape

    # Batch 32 starts exactly at flat offset 2**31. Check only a small window
    # there so the reference never materializes a full multi-GiB fp32 tensor.
    actual = out[B - 1, :, :256]
    values = x[B - 1, :, :256]
    if channels_last:
        actual = actual.transpose(0, 1)
        values = values.transpose(0, 1)
        exp_alpha = snake._exp_alpha.view(1, C)
        inv_beta = snake._inv_beta.view(1, C)
    else:
        exp_alpha = snake._exp_alpha.view(C, 1)
        inv_beta = snake._inv_beta.view(C, 1)

    expected = values + (inv_beta * torch.sin(values.float() * exp_alpha).square()).to(values.dtype)
    assert torch.isfinite(actual).all(), "int32-wrapped offsets produced non-finite values"
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
