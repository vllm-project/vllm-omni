# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.bagel.mot.mot_layernorm import MoTRMSNorm

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion] + hardware_marks(res={"npu": "A2"}, num_cards=1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("head_norm", [False, True])
def test_mot_rms_norm_routed_npu_matches_native(dtype: torch.dtype, head_norm: bool):
    torch.manual_seed(0)
    tokens, heads, head_dim = 16, 2, 8
    hidden = head_dim if head_norm else 32
    layer = MoTRMSNorm(hidden_size=hidden, head_norm=head_norm).npu()

    if head_norm:
        x = torch.randn(tokens, heads, head_dim, device="npu", dtype=dtype)
    else:
        x = torch.randn(tokens, hidden, device="npu", dtype=dtype)

    text_indices = torch.arange(0, 4, device="npu")
    vae_indices = torch.arange(4, tokens, device="npu")

    expected = layer.forward_native(x, text_indices, vae_indices)
    actual = layer.forward_npu(x, text_indices, vae_indices)

    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
