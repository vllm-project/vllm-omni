# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run the rejected-fusion attention preparation path on actual NPU tensors."""

from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.ops.vae import _optimized_attention
from vllm_omni.diffusion.models.minimax_h3.ops.vae import qkv_norm_rope_npu as op

from .test_minimax_h3_vae_review_regressions import _NativeAttention

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


@pytest.mark.parametrize("rejection", ["bf16", "strided-rope", "grad-enabled"])
def test_npu_rejection_preserves_native_bits_with_one_projection(rejection, monkeypatch):
    device = torch.device("npu:0")
    dtype = torch.bfloat16 if rejection == "bf16" else torch.float16
    torch.manual_seed(120303)
    attention = _NativeAttention().to(device=device, dtype=dtype)
    hidden = torch.randn(1, 3, 64, device=device, dtype=dtype)
    table = torch.randn(1, 3, 1, 96, device=device, dtype=dtype)
    table = table[..., ::2] if rejection == "strided-rope" else table[..., :48].contiguous()
    rotary = (table, table)
    operator = Mock(side_effect=AssertionError("unsupported fusion must not execute"))
    monkeypatch.setattr(op, "_operator", operator)
    monkeypatch.setattr(op, "_load_attempted", True)
    attention._omni_qkv_norm_rope = op.try_fused_qkv_norm_rope_npu
    context = torch.enable_grad() if rejection == "grad-enabled" else torch.inference_mode()
    with context:
        expected = attention.forward(hidden, rotary, {})
        calls = []
        handle = attention.to_qkv.register_forward_hook(lambda *args: calls.append(1))
        try:
            actual = _optimized_attention(attention, hidden, rotary, {})
        finally:
            handle.remove()
        assert torch.equal(
            actual.detach().contiguous().view(torch.int16), expected.detach().contiguous().view(torch.int16)
        )
        assert len(calls) == 1
    operator.assert_not_called()
