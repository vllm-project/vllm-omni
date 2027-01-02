# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The deferred FFN residual is used only with a usable fused add + LayerNorm + MXFP8 consumer."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.models.wan2_2.wan2_2_transformer as wan
from vllm_omni.diffusion.layers.norm import LayerNorm

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _model(num_blocks: int = 2) -> wan.WanTransformer3DModel:
    model = object.__new__(wan.WanTransformer3DModel)
    nn.Module.__init__(model)
    blocks = []
    for _ in range(num_blocks):
        block = object.__new__(wan.WanTransformerBlock)
        nn.Module.__init__(block)
        block.attn1 = SimpleNamespace(to_gate_compress=None, to_qkv=nn.Linear(4, 12))
        block.norm2 = LayerNorm(4)
        blocks.append(block)
    model.blocks = nn.ModuleList(blocks)
    model.start_layer, model.end_layer = 0, num_blocks
    return model


@pytest.fixture
def forward_context(monkeypatch):
    ctx = SimpleNamespace(omni_diffusion_config=SimpleNamespace(cache_backend=None))
    monkeypatch.setattr(wan, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(wan, "get_forward_context", lambda: ctx)


def test_original_block_path_without_fused_consumer(monkeypatch, forward_context):
    # Other platforms, a build without the kernel, or a to_qkv that does not take MXFP8 input.
    monkeypatch.setattr(wan, "has_fused_add_layernorm_consumer", lambda linear: False)
    assert not _model()._defer_ffn_residual()


def test_deferral_with_fused_consumer(monkeypatch, forward_context):
    monkeypatch.setattr(wan, "has_fused_add_layernorm_consumer", lambda linear: True)
    model = _model()
    assert isinstance(model.blocks[0].norm2, nn.LayerNorm)
    assert model._defer_ffn_residual()


def test_bf16_linear_is_not_a_fused_consumer():
    from vllm_omni.diffusion.layers import fused_add_norm_quant

    assert not fused_add_norm_quant.has_fused_add_layernorm_consumer(torch.nn.Linear(128, 128))
