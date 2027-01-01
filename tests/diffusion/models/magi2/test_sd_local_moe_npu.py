# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend multi-head MoE local kernels against the native expert oracle."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoE as NativeMoE,
)
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoEConfig, swiglu7_pair
from vllm_omni.diffusion.models.magi2.layers.npu.preview_mh_moe import Magi2MultiHeadMoE

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


def _shared_reference(x, fc1, fc2):
    gate_up = (x.float() @ fc1.float().T).bfloat16()
    hidden = swiglu7_pair(gate_up[:, 0::2], gate_up[:, 1::2])
    return hidden.float() @ fc2.float().T


@pytest.mark.parametrize("bias_source", ["main", "ema"])
@torch.no_grad()
def test_bf16_local_moe_ffn_fused(mocker, monkeypatch, bias_source):
    """Exercise the public d256 operator with unequal routed/shared token counts and an empty modality."""
    from mindiesd.layers import mhmoe as sd

    spy = mocker.spy(sd, "local_moe_ffn_bf16")
    monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", bias_source)
    torch.manual_seed(430)
    config = Magi2MultiHeadMoEConfig(512, 2, 8, 6, 1280, torch.bfloat16, route_scale=4.9)
    reference = NativeMoE(config)
    for param in reference.parameters():
        param.normal_(std=0.02)
    reference.router.expert_bias.view(2, 8)[:, :6] = 2
    reference.router.expert_bias_ema.view(2, 8)[:, 2:] = 2
    layer = Magi2MultiHeadMoE(config)
    layer.load_state_dict(reference.state_dict())
    layer.to("npu")

    def pair(dim_in, dim_out):
        banks = tuple(Magi2GroupedLinear(dim_in, dim_out, num_experts=n, dtype=torch.bfloat16) for n in (1, 3))
        for bank in banks:
            bank.weight.normal_(std=0.01)
        return banks

    fc1, fc2 = pair(3072, 2560), pair(1280, 3072)
    x = torch.randn(33, 512, dtype=torch.bfloat16)
    shared = torch.randn(17, 3072, dtype=torch.bfloat16)
    ref_shared = _shared_reference(shared, fc1[0].weight, fc2[0].weight)
    for idx, span in [(0, slice(0, 7)), (2, slice(7, 17))]:
        ref_shared[span] += _shared_reference(
            shared[span], fc1[1].weight.view(3, 2560, 3072)[idx], fc2[1].weight.view(3, 3072, 1280)[idx]
        )
    for bank in (*fc1, *fc2):
        bank.to("npu")
    routed, actual_shared = layer(x.npu(), x_shared=shared.npu(), shared_group_sizes=[7, 0, 10], fc1=fc1, fc2=fc2)
    spy.assert_called_once()
    assert "fused" not in spy.call_args.kwargs
    assert routed.dtype == actual_shared.dtype == torch.bfloat16
    torch.testing.assert_close(routed.cpu(), reference(x), rtol=0.03, atol=0.03)
    torch.testing.assert_close(actual_shared.cpu(), ref_shared.bfloat16(), rtol=0.03, atol=0.03)
