# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the RDNA4 dispatch decision and actual Triton launches on ROCm."""

from unittest.mock import Mock

import pytest
import torch
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.layers import fused_qk_norm_rope as ops

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"rocm": "MI325"}, num_cards=1),
    pytest.mark.skipif(not current_platform.is_rocm() or not ops.HAS_TRITON, reason="ROCm and Triton required"),
]


@pytest.mark.parametrize("interleaved", [False, True])
def test_rdna4_dispatch_on_rocm(monkeypatch, interleaved):
    from vllm.platforms import rocm

    # MI325 is CDNA. Check its native fallback first, then simulate only the
    # architecture predicate so the public op must launch a real GPU kernel.
    torch.manual_seed(17)
    q, k = torch.randn(2, 17, 7, 128, device="cuda", dtype=torch.bfloat16).unbind()
    weight = torch.ones(128, device=q.device, dtype=q.dtype)
    theta = torch.randn(17, 48, device=q.device)
    table = torch.cat((theta.cos(), theta.sin()), dim=-1)
    if not interleaved:
        table = table.to(q.dtype)
    args = (q, k, weight, weight, table, 1e-5)
    expected = ops._eager_qk_norm_rope(*args, 128, 96, interleaved)
    launcher = "_launch_fused_qk_norm_rope" if interleaved else "_launch_token_qk_norm_rope"
    launch = Mock(wraps=getattr(ops, launcher))
    monkeypatch.setattr(ops, launcher, launch)
    if not rocm.on_rdna4():
        assert not ops._fused_cuda_supported(q, k, 128, 96, interleaved)
        assert not ops.fused_qk_norm_rope_available(q.device, q.dtype, 128, 96, interleaved)
        monkeypatch.setattr(rocm, "on_rdna4", lambda: True)
    assert ops.fused_qk_norm_rope_available(q.device, q.dtype, 128, 96, interleaved)
    actual = ops.fused_qk_norm_rope(*args, interleaved=interleaved)
    launch.assert_called_once()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=0.0625, rtol=0.02)
