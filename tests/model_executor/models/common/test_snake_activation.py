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

from vllm_omni.model_executor.models.common.snake_activation import SnakeBeta

B, C, T = 33, 64, 1 << 20  # 2,214,592,352 flat elements: offsets pass 2**31

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only Triton SnakeBeta path"),
]


def _skip_if_not_enough_memory(x: torch.Tensor) -> None:
    free, _ = torch.cuda.mem_get_info()
    # x + output + a fp32 comparison buffer + eager-path temporaries
    needed = x.numel() * x.element_size() * 2 + x.numel() * 4 + (2**30)
    if needed > free:
        pytest.skip(f"needs {needed / 2**30:.1f} GiB of device memory, only {free / 2**30:.1f} GiB free")


@pytest.mark.parametrize("channels_last", [False, True])
def test_snake_beta_triton_offsets_past_int32_wrap(channels_last: bool):
    """Outputs past the 2**31 flat-offset boundary must match the eager math."""
    torch.manual_seed(1101)
    snake = SnakeBeta(C).cuda()
    snake.preserve_channels_last = channels_last

    x = torch.randn(B, C, T, dtype=torch.bfloat16, device="cuda")
    if channels_last:
        # channels-last storage drives the kernel's packed grid branch
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    _skip_if_not_enough_memory(x)
    assert not torch.is_grad_enabled()

    out = snake(x)
    assert SnakeBeta._triton_kernel is not False, "Triton SnakeBeta unavailable"
    assert SnakeBeta._triton_kernel is not None

    assert out.dtype == x.dtype
    assert out.shape == x.shape
    assert not torch.isnan(out).any(), "int32-wrapped offsets read out-of-bounds memory"

    ea = snake._exp_alpha.view(1, -1, 1)
    ib = snake._inv_beta.view(1, -1, 1)
    ref = x + (ib * torch.sin(x.float() * ea) ** 2).to(x.dtype)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
