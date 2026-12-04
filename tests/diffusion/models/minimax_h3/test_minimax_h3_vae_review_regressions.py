# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Behavior regressions from the QKV and prerequisite FIA reviews."""

from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import vae_npu_fia
from vllm_omni.diffusion.models.minimax_h3.ops.vae import _optimized_attention
from vllm_omni.diffusion.models.minimax_h3.ops.vae import qkv_norm_rope_npu as op

from .test_minimax_h3_vae_npu_qkv import _FakeAttention, _FakeBlock, _NpuTensor, _vit_norm_input

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def apply_rotary_pos_emb(x, rotary):
    cos, sin = (table.to(x.dtype) for table in rotary)
    rotating, tail = x[..., :48], x[..., 48:]
    partner = torch.cat((-rotating[..., 24:], rotating[..., :24]), dim=-1)
    return torch.cat((rotating * cos + partner * sin, tail), dim=-1)


class _NativeAttention(_FakeAttention):
    def forward(self, hidden_states, rotary_pos_emb=None, pack_info=None):
        batch, sequence, _ = hidden_states.shape
        query, key, value = self.to_qkv(hidden_states).view(batch, sequence, 32, 192).chunk(3, -1)
        query = self.norm_q(_vit_norm_input(self.norm_q, query)).to(query.dtype)
        key = self.norm_k(_vit_norm_input(self.norm_k, key)).to(key.dtype)
        query = apply_rotary_pos_emb(query, rotary_pos_emb)
        key = apply_rotary_pos_emb(key, rotary_pos_emb)
        return self.to_out(self.perform_attention(query, key, value, pack_info).reshape(batch, sequence, -1))


@pytest.mark.parametrize("rejection", ["bf16", "strided-rope"])
def test_rejected_fusion_reuses_projection_and_native_math(rejection, monkeypatch):
    dtype = torch.bfloat16 if rejection == "bf16" else torch.float16
    attention = _NativeAttention().to(dtype=dtype)
    hidden = torch.randn(1, 3, 64, dtype=dtype).as_subclass(_NpuTensor)
    table = torch.randn(1, 3, 1, 96, dtype=dtype)
    table = table[..., ::2] if rejection == "strided-rope" else table[..., :48].contiguous()
    rotary = tuple(table.as_subclass(_NpuTensor) for _ in range(2))
    attention._omni_qkv_norm_rope = op.try_fused_qkv_norm_rope_npu
    operator = Mock(side_effect=AssertionError("unsupported fusion must not execute"))
    monkeypatch.setattr(op, "_operator", operator)
    monkeypatch.setattr(op, "_load_attempted", True)
    with torch.inference_mode():
        expected = attention.forward(hidden, rotary, {})
        with patch.object(attention.to_qkv, "forward", wraps=attention.to_qkv.forward) as projection:
            actual = _optimized_attention(attention, hidden, rotary, {})
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
        assert projection.call_count == 1
    operator.assert_not_called()


def test_real_fused_wrapper_does_not_retry_rejected_input(monkeypatch):
    guard = Mock(return_value=False)
    monkeypatch.setattr(op, "_supported_inputs", guard)
    monkeypatch.setattr(op, "_operator", Mock())
    monkeypatch.setattr(op, "_load_attempted", True)
    assert op.try_fused_qkv_norm_rope_npu(torch.empty(0), (torch.empty(0), torch.empty(0)), 1e-5) is None
    assert guard.call_count == 1


def test_shared_attention_is_wrapped_once(monkeypatch):
    attention = _FakeAttention()
    original = Mock(return_value=torch.tensor(7.0))
    setattr(attention, "perform_attention", original)
    decoder = nn.Module()
    decoder.transformer_blocks = nn.ModuleList([_FakeBlock(attention), _FakeBlock(attention)])
    monkeypatch.setattr(vae_npu_fia, "supports_h3_vae_npu_fia", lambda device: True)
    vae_npu_fia.install_vae_npu_fia(decoder, torch.device("cpu"), Mock(), enabled=True)
    qkv = torch.ones(1, 2, 32, 64)
    assert attention.perform_attention(qkv, qkv, qkv, {}).item() == 7.0
    assert decoder._h3_npu_fia_stats == {"calls": 0, "fallbacks": 1}
    original.assert_called_once()
