# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import vllm_omni.diffusion.models.bagel.bagel_transformer as bagel_transformer
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.layers.activation import SiluAndMul

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion] + hardware_marks(res={"npu": "A2"}, num_cards=1)


class _DummyLinear(nn.Module):
    def __init__(self, input_size, output_sizes=None, output_size=None, **kwargs):
        super().__init__()
        out = sum(output_sizes) if output_sizes is not None else output_size
        self.weight = nn.Parameter(torch.randn(out, input_size))

    def forward(self, x):
        return F.linear(x, self.weight), None


def test_bagel_mlp_uses_omni_silu_and_mul(monkeypatch):
    monkeypatch.setattr(bagel_transformer, "MergedColumnParallelLinear", _DummyLinear)
    monkeypatch.setattr(bagel_transformer, "RowParallelLinear", _DummyLinear)
    torch.manual_seed(0)

    hidden, intermediate = 16, 32
    mlp = bagel_transformer.BagelMLP(
        hidden_size=hidden,
        intermediate_size=intermediate,
        prefix="test",
    ).npu()
    assert isinstance(mlp.act_fn, SiluAndMul)

    x = torch.randn(3, hidden, device="npu")
    out = mlp(x)

    gate_up = F.linear(x, mlp.gate_up_proj.weight)
    gate, up = gate_up.chunk(2, dim=-1)
    expected = F.linear(F.silu(gate) * up, mlp.down_proj.weight)
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
