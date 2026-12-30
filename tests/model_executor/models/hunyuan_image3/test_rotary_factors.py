# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HunyuanImage-3.0 shares the same interleaved RoPE factors across decoder layers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.hunyuan_image3 import _hunyuan_v1_vendored as vendored
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import (
    HunyuanImage3ForConditionalGeneration,
    HunyuanImage3RotaryEmbedding,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("two_dimensional", [False, True])
def test_shared_rotary_factors(dtype, two_dimensional):
    dim, length = 128, 17
    rope = HunyuanImage3RotaryEmbedding(dim)
    indices = torch.arange(length)
    positions = torch.stack((indices, indices * 2, indices // 3)) if two_dimensional else indices
    gen = torch.Generator().manual_seed(17)
    projected = torch.randn(length, 12 * dim, generator=gen, dtype=dtype)

    factors = rope.cos_sin(positions)
    for offset in (0, 1):
        q, k, _ = (projected + offset).split((8 * dim, 2 * dim, 2 * dim), dim=-1)
        assert not q.is_contiguous() and not k.is_contiguous()
        actual = rope(factors, q, k)
        expected = rope(positions, q, k)
        for out, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_interleaved_factors_match_checkpoint_reference():
    rope = HunyuanImage3RotaryEmbedding(head_dim=4, rope_theta=16)
    positions = torch.tensor([[7], [1], [2]])
    cos, sin = rope.cos_sin(positions)
    expected_cos = torch.tensor([[[0.5403023, 0.87758256, 0.5403023, 0.87758256]]])
    expected_sin = torch.tensor([[[0.84147098, 0.47942554, 0.84147098, 0.47942554]]])
    torch.testing.assert_close(cos, expected_cos, rtol=0, atol=1e-7)
    torch.testing.assert_close(sin, expected_sin, rtol=0, atol=1e-7)


def test_model_prepares_factors_once_for_all_local_layers(monkeypatch):
    positions = torch.arange(3)
    hidden = torch.zeros(3, 4)
    layers = [Mock(return_value=(hidden, hidden, None)) for _ in range(2)]
    model = SimpleNamespace(
        config=SimpleNamespace(),
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        norm=lambda x, residual: (x, residual),
        _maybe_add_hidden_state=lambda *args: [],
    )
    wrapper = SimpleNamespace(model=model, config=SimpleNamespace(hidden_size=4, num_attention_heads=1))
    HunyuanImage3ForConditionalGeneration._replace_rotary_embeddings(wrapper)
    rope = model.shared_rotary_emb
    assert all(layer.self_attn.rotary_emb is rope for layer in layers)
    prepare = Mock(wraps=rope.prepare_factors)
    monkeypatch.setattr(rope, "prepare_factors", prepare)
    monkeypatch.setattr(vendored, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    vendored.HunYuanModel.forward(model, None, positions, None, inputs_embeds=hidden)
    prepare.assert_called_once_with(positions, hidden.dtype)
    factors = layers[0].call_args.args[0]
    assert factors.positions is positions
    assert factors.cos.dtype == hidden.dtype
    assert layers[1].call_args.args[0] is factors
