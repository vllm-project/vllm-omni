# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.vdnh3 import _delta_factors

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_batched_vdn_inverse_matches_cpu_solve():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "910B" not in torch.npu.get_device_name():
        pytest.skip("requires Ascend 910B")

    rng = torch.Generator().manual_seed(13)
    k = torch.randn(3, 2, 32, 128, generator=rng) / 128**0.5
    beta = torch.rand(k.shape[:-1], generator=rng)
    a = k.transpose(-1, -2) @ (k * beta.unsqueeze(-1))
    a = (a + a.transpose(-1, -2)) * 0.5
    b = torch.randn(a.shape, generator=rng)
    alpha = torch.rand(a.shape[:-1], generator=rng)
    state = torch.randn(a.shape, generator=rng)
    expected = torch.linalg.solve(
        a + torch.eye(a.shape[-1]), (state * alpha.unsqueeze(-2) + b).transpose(-1, -2)
    ).transpose(-1, -2)

    with torch.inference_mode():
        transition, injection = _delta_factors(a.to("npu"), b.to("npu"), alpha.to("npu"))
        assert transition.device.type == injection.device.type == "npu"
        actual = state.to("npu") @ transition + injection
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
