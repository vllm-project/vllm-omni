# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.utils import default_unquantized_gemm

from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer as qwen

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _single_rank(monkeypatch):
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(qwen.envs, "VLLM_BATCH_INVARIANT", False)


class _PlainAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self._schedule_configured = False

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: qwen.AttentionMetadata | None = None,
    ) -> torch.Tensor:
        mask = None
        if attn_metadata is not None and attn_metadata.attn_mask is not None:
            mask = attn_metadata.attn_mask[:, None, None, :]
        output = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=mask,
        )
        return output.transpose(1, 2)


def test_split_qkv_projection_omits_unused_query_gemm(monkeypatch, mocker) -> None:
    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda _backend: default_unquantized_gemm)
    layer = linear.QKVParallelLinear(
        hidden_size=8,
        head_size=4,
        total_num_heads=2,
        params_dtype=torch.float32,
        disable_tp=True,
    )
    generator = torch.Generator().manual_seed(17)
    layer.weight.data.copy_(torch.randn(layer.weight.shape, generator=generator))
    layer.bias.data.copy_(torch.randn(layer.bias.shape, generator=generator))
    hidden_states = torch.randn(1, 5, 8, generator=generator)
    packed, _ = layer(hidden_states)
    expected_query, expected_key, expected_value = packed.split(layer.output_partition_sizes, dim=-1)

    gemm = mocker.patch.object(layer.quant_method, "_gemm_impl", wraps=layer.quant_method._gemm_impl)
    query, key, value = qwen._split_qkv_projection(layer, hidden_states, query_tokens=2)

    assert query is not None
    assert gemm.call_count == 3
    torch.testing.assert_close(query, expected_query[:, :2])
    torch.testing.assert_close(key, expected_key)
    torch.testing.assert_close(value, expected_value)

    gemm.reset_mock()
    query, key, value = qwen._split_qkv_projection(layer, hidden_states, query_tokens=None)
    assert query is None
    assert gemm.call_count == 2
    torch.testing.assert_close(key, expected_key)
    torch.testing.assert_close(value, expected_value)


def test_cross_attention_prefix_matches_dense_target_rows(monkeypatch) -> None:
    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda _backend: default_unquantized_gemm)
    attention = qwen.QwenImageCrossAttention.__new__(qwen.QwenImageCrossAttention)
    nn.Module.__init__(attention)
    attention.head_dim = 4
    attention.to_qkv = linear.QKVParallelLinear(
        hidden_size=8,
        head_size=attention.head_dim,
        total_num_heads=2,
        params_dtype=torch.float32,
        disable_tp=True,
    )
    attention.add_kv_proj = linear.QKVParallelLinear(
        hidden_size=8,
        head_size=attention.head_dim,
        total_num_heads=2,
        params_dtype=torch.float32,
        disable_tp=True,
    )
    attention.query_num_heads = attention.to_qkv.num_heads
    attention.kv_num_heads = attention.to_qkv.num_kv_heads
    attention.add_query_num_heads = attention.add_kv_proj.num_heads
    attention.add_kv_num_heads = attention.add_kv_proj.num_kv_heads
    attention.norm_q = nn.RMSNorm(attention.head_dim)
    attention.norm_k = nn.RMSNorm(attention.head_dim)
    attention.norm_added_q = nn.RMSNorm(attention.head_dim)
    attention.norm_added_k = nn.RMSNorm(attention.head_dim)
    attention.to_out = nn.Identity()
    attention.to_add_out = nn.Identity()
    attention.attn = _PlainAttention()
    attention.rope = qwen.RotaryEmbedding(is_neox_style=False)
    attention.rope._forward_method = attention.rope.forward_native
    attention.reference_precision = False
    attention.qk_norm = True
    attention.eps = 1e-6
    attention.parallel_config = None

    generator = torch.Generator().manual_seed(19)
    for projection in (attention.to_qkv, attention.add_kv_proj):
        projection.weight.data.copy_(torch.randn(projection.weight.shape, generator=generator))
        projection.bias.data.copy_(torch.randn(projection.bias.shape, generator=generator))
    hidden_states = torch.randn(1, 5, 8, generator=generator)
    encoder_hidden_states = torch.randn(1, 3, 8, generator=generator)
    vid_freqs = torch.polar(torch.ones(5, 2), torch.randn(5, 2, generator=generator))
    txt_freqs = torch.polar(torch.ones(3, 2), torch.randn(3, 2, generator=generator))
    hidden_mask = torch.tensor([[True, True, True, False, True]])
    text_mask = torch.tensor([[True, True, False]])

    dense_image, dense_text = attention(
        hidden_states,
        encoder_hidden_states,
        vid_freqs,
        txt_freqs,
        hidden_states_mask=hidden_mask,
        encoder_hidden_states_mask=text_mask,
    )
    prefix_image, prefix_text = attention(
        hidden_states,
        encoder_hidden_states,
        vid_freqs,
        txt_freqs,
        hidden_states_mask=hidden_mask,
        encoder_hidden_states_mask=text_mask,
        output_hidden_states_slice=2,
    )

    assert dense_text is not None
    assert prefix_text is None
    torch.testing.assert_close(prefix_image, dense_image[:, :2])


def test_cross_attention_rejects_invalid_prefix(monkeypatch) -> None:
    attention = qwen.QwenImageCrossAttention.__new__(qwen.QwenImageCrossAttention)
    nn.Module.__init__(attention)
    attention.to_qkv = nn.Identity()
    attention.add_kv_proj = nn.Identity()
    monkeypatch.setattr(qwen, "_can_split_qkv_projection", lambda _layer: True)

    with pytest.raises(ValueError, match="must be in"):
        attention(
            hidden_states=torch.zeros(1, 3, 4),
            encoder_hidden_states=torch.zeros(1, 2, 4),
            vid_freqs=torch.zeros(3, 2),
            txt_freqs=torch.zeros(2, 2),
            output_hidden_states_slice=4,
        )


def test_transformer_rejects_invalid_slice_before_preprocessing() -> None:
    transformer = qwen.QwenImageTransformer2DModel.__new__(qwen.QwenImageTransformer2DModel)
    nn.Module.__init__(transformer)

    with pytest.raises(ValueError, match="must be in"):
        transformer(
            hidden_states=torch.zeros(1, 3, 4),
            output_hidden_states_slice=4,
        )


def test_split_fast_path_rejects_wrapped_or_batch_invariant_layers(monkeypatch) -> None:
    layer = linear.QKVParallelLinear.__new__(linear.QKVParallelLinear)
    nn.Module.__init__(layer)
    layer.quant_method = qwen.UnquantizedLinearMethod()
    assert qwen._can_split_qkv_projection(layer)

    class _WrappedQKV(linear.QKVParallelLinear):
        pass

    wrapped = _WrappedQKV.__new__(_WrappedQKV)
    nn.Module.__init__(wrapped)
    wrapped.quant_method = qwen.UnquantizedLinearMethod()
    assert not qwen._can_split_qkv_projection(wrapped)

    class _WrappedMethod(qwen.UnquantizedLinearMethod):
        pass

    layer.quant_method = _WrappedMethod()
    assert not qwen._can_split_qkv_projection(layer)
    layer.quant_method = qwen.UnquantizedLinearMethod()

    monkeypatch.setattr(qwen.envs, "VLLM_BATCH_INVARIANT", True)
    assert not qwen._can_split_qkv_projection(layer)


class _Modulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        output = temb.new_zeros((temb.shape[0], 6 * self.dim))
        output[:, 2 * self.dim : 3 * self.dim] = 1
        output[:, 5 * self.dim :] = 1
        return output


class _IdentityAdaNorm(nn.Module):
    def forward(self, value: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        del scale, shift
        return value


class _TargetOnlyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_slice = None
        self.image_tokens = None
        self.text_tokens = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        output_hidden_states_slice: int | None = None,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, None]:
        assert output_hidden_states_slice is not None
        self.output_slice = output_hidden_states_slice
        self.image_tokens = hidden_states.shape[1]
        self.text_tokens = encoder_hidden_states.shape[1]
        return torch.zeros_like(hidden_states[:, :output_hidden_states_slice]), None


class _DenseFallbackAttention(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros_like(hidden_states), torch.zeros_like(encoder_hidden_states)


class _CountingZeroMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls: list[torch.Tensor] = []

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.calls.append(value)
        return torch.zeros_like(value)


def _make_block(dim: int, attention: nn.Module, *, zero_cond_t: bool = False) -> qwen.QwenImageTransformerBlock:
    block = qwen.QwenImageTransformerBlock.__new__(qwen.QwenImageTransformerBlock)
    nn.Module.__init__(block)
    block.reference_precision = False
    block.zero_cond_t = zero_cond_t
    block._modulation_cache = None
    block.img_mod = _Modulation(dim)
    block.txt_mod = _Modulation(dim)
    block.img_norm1 = _IdentityAdaNorm()
    block.img_norm2 = _IdentityAdaNorm()
    block.txt_norm1 = _IdentityAdaNorm()
    block.txt_norm2 = _IdentityAdaNorm()
    block.attn = attention
    block.img_mlp = _CountingZeroMLP()
    block.txt_mlp = _CountingZeroMLP()
    return block


def test_final_block_slice_skips_reference_and_text_updates() -> None:
    dim = 4
    block = _make_block(dim, _TargetOnlyAttention())

    generator = torch.Generator().manual_seed(23)
    hidden_states = torch.randn(1, 5, dim, generator=generator)
    encoder_hidden_states = torch.randn(1, 3, dim, generator=generator)
    returned_text, returned_hidden = block(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_mask=torch.ones(1, 3, dtype=torch.bool),
        temb=torch.zeros(1, dim),
        image_rotary_emb=(torch.empty(0), torch.empty(0)),
        output_hidden_states_slice=2,
    )

    assert block.attn.output_slice == 2
    assert block.attn.image_tokens == 5
    assert block.attn.text_tokens == 3
    assert len(block.img_mlp.calls) == 1
    assert block.img_mlp.calls[0].shape == (1, 2, dim)
    assert block.txt_mlp.calls == []
    assert returned_text is encoder_hidden_states
    torch.testing.assert_close(returned_hidden, hidden_states[:, :2])


def test_final_block_slice_handles_zero_condition_modulation() -> None:
    dim = 4
    block = _make_block(dim, _TargetOnlyAttention(), zero_cond_t=True)
    generator = torch.Generator().manual_seed(29)
    hidden_states = torch.randn(1, 5, dim, generator=generator)
    encoder_hidden_states = torch.randn(1, 3, dim, generator=generator)

    returned_text, returned_hidden = block(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_mask=torch.ones(1, 3, dtype=torch.bool),
        temb=torch.zeros(2, dim),
        image_rotary_emb=(torch.empty(0), torch.empty(0)),
        modulate_index=torch.tensor([[0, 0, 1, 1, 1]]),
        output_hidden_states_slice=2,
    )

    assert block.img_mlp.calls[0].shape == (1, 2, dim)
    assert block.txt_mlp.calls == []
    assert returned_text is encoder_hidden_states
    torch.testing.assert_close(returned_hidden, hidden_states[:, :2])


def test_final_block_slice_fallback_preserves_full_block_updates() -> None:
    dim = 4
    block = _make_block(dim, _DenseFallbackAttention())
    hidden_states = torch.zeros(1, 5, dim)
    encoder_hidden_states = torch.zeros(1, 3, dim)

    returned_text, returned_hidden = block(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        encoder_hidden_states_mask=torch.ones(1, 3, dtype=torch.bool),
        temb=torch.zeros(1, dim),
        image_rotary_emb=(torch.empty(0), torch.empty(0)),
        output_hidden_states_slice=2,
    )

    assert block.img_mlp.calls[0].shape == (1, 5, dim)
    assert block.txt_mlp.calls[0].shape == (1, 3, dim)
    assert returned_hidden.shape == hidden_states.shape
    assert returned_text.shape == encoder_hidden_states.shape
