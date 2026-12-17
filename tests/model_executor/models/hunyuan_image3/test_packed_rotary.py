# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import HunyuanImage3RotaryEmbedding

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("tokens", [1, 13])
@pytest.mark.parametrize("query_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("factor_mode", ["raw", "prepared", "mixed"])
def test_packed_rotary_matches_separate_query_and_key(tokens, query_dtype, factor_mode):
    head_dim = 128
    query_width, kv_width = 8 * head_dim, 2 * head_dim
    rope = HunyuanImage3RotaryEmbedding(head_dim)
    pos = torch.arange(tokens)
    positions = torch.stack([pos, pos * 2 - 5, pos // 3 + 9])
    generator = torch.Generator().manual_seed(17)
    qkv = torch.randn(tokens, query_width + 2 * kv_width, generator=generator).to(query_dtype)
    q, k, v = qkv.split((query_width, kv_width, kv_width), dim=-1)
    expected_q, expected_k = rope(positions, q, k)
    hidden_dtype = torch.float16 if factor_mode == "mixed" else query_dtype
    factors = positions if factor_mode == "raw" else rope.prepare_factors(positions, hidden_dtype)
    plain_q, plain_k = rope(factors, q, k)
    torch.testing.assert_close(plain_q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(plain_k, expected_k, rtol=0, atol=0)
    actual_q, actual_k, actual_v = rope.apply_packed(factors, qkv, query_width, kv_width)

    for actual, expected in ((actual_q, expected_q), (actual_k, expected_k)):
        assert actual.is_contiguous()
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert actual_v.data_ptr() == v.data_ptr()
    assert actual_v.stride() == v.stride()


@pytest.mark.parametrize("packed", [False, True])
def test_attention_dispatches_rotary_before_attention(packed):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.model_executor.models.hunyuan_image3._hunyuan_v1_vendored import HunYuanAttention

    rope = HunyuanImage3RotaryEmbedding(128)
    q_size, kv_size = 512, 128
    qkv = torch.randn(3, q_size + 2 * kv_size, generator=torch.Generator().manual_seed(8))
    positions = rope.prepare_factors(torch.arange(3).expand(3, -1), qkv.dtype)
    q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
    expected_q, expected_k = rope(positions, q, k)
    rotary = Mock(spec=[], side_effect=rope)
    if packed:
        rotary.apply_packed = Mock(wraps=rope.apply_packed)
    layer = SimpleNamespace(
        qkv_proj=lambda x: (x, None),
        q_size=q_size,
        kv_size=kv_size,
        rotary_emb=rotary,
        use_qk_norm=False,
        attn=Mock(side_effect=lambda q, k, v: q),
        o_proj=lambda x: (x, None),
    )

    output, (key, value) = HunYuanAttention.forward(layer, positions, qkv)

    if packed:
        rotary.apply_packed.assert_called_once_with(positions, qkv, q_size, kv_size)
        rotary.assert_not_called()
    else:
        rotary.assert_called_once()
    layer.attn.assert_called_once()
    for actual, expected in zip(layer.attn.call_args.args, (expected_q, expected_k, v), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(output, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(key, expected_k, rtol=0, atol=0)
    assert value.data_ptr() == v.data_ptr()
    assert value.stride() == v.stride()
