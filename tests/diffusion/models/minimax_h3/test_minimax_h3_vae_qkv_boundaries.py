# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression cases for native fallback and operator metadata limits."""

from unittest.mock import Mock, patch

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.ops.vae import _optimized_attention
from vllm_omni.diffusion.models.minimax_h3.ops.vae import qkv_norm_rope_npu as op
from vllm_omni.diffusion.models.minimax_h3.vae_npu_qkv import _unsupported_reason

from .test_minimax_h3_vae_npu_qkv import _FakeAttention, _FakeBlock, _NpuTensor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("eps", [None, 0.0, 1e-300, 1e300])
def test_invalid_norm_epsilon_keeps_native(eps):
    attn = _FakeAttention()
    attn.norm_q.eps = attn.norm_k.eps = eps
    assert _unsupported_reason([_FakeBlock(attn)]) is not None


def test_norm_dimension_keeps_native():
    attn = _FakeAttention()
    attn.norm_q.normalized_shape = (32,)
    assert _unsupported_reason([_FakeBlock(attn)]) is not None


def test_token_limit_rejects_before_operator():
    qkv = torch.empty((1, 262145, 32, 192), dtype=torch.float16, device="meta").as_subclass(_NpuTensor)
    rope = torch.empty((1, 262145, 1, 48), dtype=torch.float16, device="meta").as_subclass(_NpuTensor)
    with torch.inference_mode():
        assert not op._supported_inputs(qkv, (rope, rope), 1e-5)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_gradient_input_does_not_project_twice(requires_grad):
    attn = _FakeAttention()
    attn._omni_qkv_norm_rope = Mock(return_value=None)
    hidden = torch.ones(1, 2, 64, requires_grad=requires_grad).as_subclass(_NpuTensor)
    rotary = (torch.ones(1, 2, 1, 48), torch.zeros(1, 2, 1, 48))
    with patch.object(attn.to_qkv, "forward", side_effect=AssertionError("unexpected speculative projection")):
        assert _optimized_attention(attn, hidden, rotary) is hidden
    attn._omni_qkv_norm_rope.assert_not_called()


def test_a5_capability_rejects_before_import(monkeypatch):
    monkeypatch.setattr(op, "is_a5", lambda device: True)
    monkeypatch.setattr(op, "_load_operator", Mock(side_effect=AssertionError("unexpected import")))
    assert "A5" in op.h3_vae_npu_qkv_unavailable_reason(Mock(spec=torch.device, type="npu"))
