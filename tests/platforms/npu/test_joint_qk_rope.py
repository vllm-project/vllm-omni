# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contract checks and real-device comparison with the existing NPU primitives."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.platforms.npu.layers.qk_norm_rope import _addressable, try_joint

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_addressability_preserves_packed_views():
    packed = torch.randn(129, 8, 128, dtype=torch.bfloat16)
    assert _addressable(packed[:, :4], 160)
    assert _addressable(packed[:, 4:6], 160)
    assert _addressable(torch.ones(128, dtype=torch.bfloat16))


@pytest.mark.cpu
def test_cpu_input_declines_without_optional_device_libraries():
    q = torch.zeros(129, 4, 128, dtype=torch.bfloat16)
    weight = torch.ones(128, dtype=q.dtype)
    table = torch.zeros(129, 96, dtype=q.dtype)
    assert try_joint(q, q, weight, weight, table, 1e-5) is None


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("tokens", [128, 129, 513, 4096])
def test_joint_npu_matches_existing_primitives(tokens):
    pytest.importorskip("torch_npu")
    from vllm.triton_utils import HAS_TRITON

    from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope

    if not HAS_TRITON:
        pytest.skip("Triton-Ascend is required")
    generator = torch.Generator().manual_seed(tokens)
    packed = torch.randn(tokens, 8, 128, generator=generator).to("npu", dtype=torch.bfloat16)
    q, k = packed[:, :4], packed[:, 4:6]
    qw, kw = [torch.randn(128, generator=generator).to("npu", dtype=torch.bfloat16) for _ in range(2)]
    angles = torch.randn(tokens, 48, generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), -1).to("npu", dtype=torch.bfloat16)
    expected = _npu_qk_norm_rope(q, k, qw, kw, table, 1e-5, 96)
    result = try_joint(q, k, qw, kw, table, 1e-5)
    assert result is not None
    for actual, reference in zip(result, expected):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, reference, atol=1e-2, rtol=1e-2)
    assert try_joint(q, k, qw, kw, table.float(), 1e-5) is None
    assert try_joint(q[..., ::2], k, qw, kw, table, 1e-5) is None
    assert try_joint(q[:127], k[:127], qw, kw, table[:127], 1e-5) is None
