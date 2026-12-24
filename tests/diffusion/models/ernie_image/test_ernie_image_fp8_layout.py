# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod

from vllm_omni.diffusion.models.ernie_image import ernie_image_transformer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Projection(nn.Module):
    def __init__(self, online_fp8):
        super().__init__()
        self.quant_method = object.__new__(Fp8PerTensorOnlineLinearMethod) if online_fp8 else UnquantizedLinearMethod()

    def forward(self, hidden_states):
        self.input = hidden_states
        if isinstance(self.quant_method, Fp8PerTensorOnlineLinearMethod):
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1]).view_as(hidden_states)
        return hidden_states, None


class _Attention(nn.Module):
    def forward(self, query, key, value, metadata):
        return query


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("fp8_projections", [(), (0, 1, 2), (1,)], ids=["bf16", "online-fp8", "online-fp8-k-only"])
def test_qkv_input_layout(monkeypatch, batch_size, fp8_projections):
    projections = [_Projection(index in fp8_projections) for index in range(3)]
    projection_iterator = iter(projections)
    monkeypatch.setattr(ernie_image_transformer, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ernie_image_transformer, "ColumnParallelLinear", lambda **kwargs: next(projection_iterator))
    monkeypatch.setattr(ernie_image_transformer, "RowParallelLinear", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(ernie_image_transformer, "Attention", lambda **kwargs: _Attention())
    attention = ernie_image_transformer.ErnieImageAttention(
        parallel_config=None, query_dim=8, heads=2, dim_head=4, qk_norm=None
    )

    seq_major_states = torch.randn(5, batch_size, 8, dtype=torch.bfloat16)
    hidden_states = seq_major_states.transpose(0, 1)
    assert hidden_states.is_contiguous() == (batch_size == 1)
    torch.testing.assert_close(attention(hidden_states), hidden_states)

    qkv_input = projections[0].input
    assert all(projection.input is qkv_input for projection in projections)
    if fp8_projections and batch_size > 1:
        assert qkv_input.is_contiguous()
        assert qkv_input is not hidden_states
    else:
        assert qkv_input is hidden_states
