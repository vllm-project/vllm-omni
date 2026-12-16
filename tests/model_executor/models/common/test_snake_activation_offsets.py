# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Index-width and parity check for the fused SnakeBeta Triton kernel."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.common.snake_activation import SnakeBeta

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


def _require_cuda():
    if not HAS_TRITON:
        pytest.skip("triton not available")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")


def _assert_no_32bit_offset_mul(ir):
    bad = [line.strip() for line in ir.splitlines() if "arith.muli" in line and "i32" in line]
    assert not bad, "32-bit pointer-offset multiply:\n" + "\n".join(bad[:5])


def test_snake_beta_strided_layout_offsets_are_64bit():
    _require_cuda()
    B, C, T = 4, 64, 1024
    with torch.no_grad():
        m = SnakeBeta(C).cuda()
        assert m._init_triton()
        m.precompute_exp_cache()
        x = torch.randn(B, C, T, dtype=torch.bfloat16, device="cuda")
        out = m._triton_forward(x)
        ref = m._eager_forward(x)
        torch.accelerator.synchronize()

    torch.testing.assert_close(out.float(), ref.float(), atol=0.05, rtol=0.02)
    for cache in SnakeBeta._triton_kernel.device_caches.values():
        for ck in cache[0].values():
            _assert_no_32bit_offset_mul(ck.asm["ttir"])


def test_snake_beta_packed_layout_offsets_are_64bit():
    _require_cuda()
    B, C, T = 4, 64, 1024
    with torch.no_grad():
        m = SnakeBeta(C).cuda()
        m.preserve_channels_last = True
        assert m._init_triton()
        m.precompute_exp_cache()
        base = torch.randn(B, T, C, dtype=torch.bfloat16, device="cuda")
        x = base.transpose(1, 2)
        assert x.transpose(1, 2).is_contiguous() and not x.is_contiguous()
        out = m._triton_forward(x)
        ref = m._eager_forward(x)
        torch.accelerator.synchronize()

    torch.testing.assert_close(out.float(), ref.float(), atol=0.05, rtol=0.02)
    for cache in SnakeBeta._triton_kernel.device_caches.values():
        for ck in cache[0].values():
            _assert_no_32bit_offset_mul(ck.asm["ttir"])
