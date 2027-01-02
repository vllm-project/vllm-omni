# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _force_torch_sdpa():
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig

    od_config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"),
        parallel_config=SimpleNamespace(ring_degree=1),
    )
    with set_current_diffusion_config(od_config):
        yield


def _tiny_block():
    from vllm_omni.diffusion.models.lingbot_video import lingbot_video_transformer as module

    torch.manual_seed(0)
    block = module.LingBotVideoBlock(
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        norm_eps=1e-6,
        qkv_bias=False,
        out_bias=True,
        num_experts=0,
        num_experts_per_tok=1,
        moe_intermediate_size=8,
        decoder_sparse_step=1,
        mlp_only_layers=(),
        n_shared_experts=None,
        score_func="sigmoid",
        norm_topk_prob=True,
        n_group=None,
        topk_group=None,
        routed_scaling_factor=1.0,
        layer_idx=0,
    ).eval()
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(std=0.05)
    return block


def _tiny_transformer(**overrides):
    from vllm_omni.diffusion.models.lingbot_video import LingBotVideoTransformer3DModel

    config = {
        "patch_size": (1, 1, 1),
        "in_channels": 2,
        "out_channels": 2,
        "hidden_size": 16,
        "num_attention_heads": 2,
        "depth": 1,
        "intermediate_size": 32,
        "text_dim": 8,
        "freq_dim": 8,
        "axes_dims": (2, 2, 4),
        "axes_lens": (32, 32, 32),
    }
    config.update(overrides)
    model = LingBotVideoTransformer3DModel(**config).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.05)
    return model


def _capture_block_temb6(model):
    seen = []
    block = model.blocks[0]

    def fake_forward(x, temb6, *args, **kwargs):
        seen.append((tuple(x.shape), temb6.shape, temb6.dtype, temb6.detach().clone()))
        return x

    block.forward = fake_forward
    return seen


def _inputs(batch=1, text_len=3):
    hidden_states = torch.randn(batch, 2, 1, 2, 2)
    timestep = torch.tensor([300.0] * batch)
    encoder_hidden_states = torch.randn(batch, text_len, 8)
    encoder_attention_mask = torch.ones(batch, text_len, dtype=torch.long)
    return hidden_states, timestep, encoder_hidden_states, encoder_attention_mask


def test_block_row_broadcast_temb6_matches_token_wise():
    block = _tiny_block()
    B, S = 1, 7
    x = torch.randn(B, S, 16)
    temb6_row = torch.randn(B, 1, 6 * 16)
    temb6_tokens = temb6_row.expand(B, S, -1).reshape(B * S, -1)
    rotary = torch.ones(B, S, 4, dtype=torch.complex64)

    with torch.no_grad():
        out_row = block(x, temb6_row, rotary)
        out_tokens = block(x, temb6_tokens, rotary)

    assert out_row.shape == out_tokens.shape == x.shape
    torch.testing.assert_close(out_row, out_tokens, atol=1e-6, rtol=1e-5)


def test_block_row_broadcast_matches_token_wise_bf16():
    block = _tiny_block().to(torch.bfloat16)
    B, S = 1, 7
    x = torch.randn(B, S, 16, dtype=torch.bfloat16)
    temb6_row = torch.randn(B, 1, 6 * 16)
    temb6_tokens = temb6_row.expand(B, S, -1).reshape(B * S, -1)
    rotary = torch.ones(B, S, 4, dtype=torch.complex64)

    with torch.no_grad():
        out_row = block(x, temb6_row, rotary)
        out_tokens = block(x, temb6_tokens, rotary)

    assert out_row.dtype == torch.bfloat16
    assert torch.isfinite(out_row).all()
    torch.testing.assert_close(out_row.float(), out_tokens.float(), atol=1e-2, rtol=2e-2)


def test_block_rejects_mismatched_temb6_shape():
    block = _tiny_block()
    B, S = 1, 7
    x = torch.randn(B, S, 16)
    rotary = torch.ones(B, S, 4, dtype=torch.complex64)

    for bad in (
        torch.randn(B, 2, 6 * 16),
        torch.randn(B, 1, 1),
        torch.randn(B, 1, 6 * 16 - 1),
        torch.randn(B, 6, 6 * 16),
        torch.randn(B * S, 6 * 16 - 1),
        torch.randn(B * S + 1, 6 * 16),
    ):
        with pytest.raises(ValueError, match="temb6"):
            block(x, bad, rotary)


def test_transformer_row_broadcast_sends_row_to_blocks():
    model = _tiny_transformer()
    seen = _capture_block_temb6(model)
    h, t, e, m = _inputs()

    with torch.no_grad():
        out = model(h, t, e, encoder_attention_mask=m, return_dict=False)[0]

    assert out.shape == h.shape and torch.isfinite(out).all()
    assert len(seen) == 1
    x_shape, temb6_shape, temb6_dtype, _ = seen[0]
    assert temb6_shape == (1, 1, 6 * 16)
    assert temb6_dtype == torch.float32


def test_transformer_packed_batch_keeps_token_wise():
    model = _tiny_transformer()
    seen = _capture_block_temb6(model)
    h, t, e, m = _inputs(batch=2, text_len=3)
    t = torch.tensor([100.0, 900.0])

    with torch.no_grad():
        out = model(h, t, e, encoder_attention_mask=m, return_dict=False)[0]

    assert out.shape == h.shape
    _, temb6_shape, _, temb6 = seen[0]
    assert temb6_shape == (2 * (4 + 3), 6 * 16)
    rows = temb6.reshape(2, 7, -1)
    assert not torch.allclose(rows[0], rows[1])


def test_transformer_masked_encoder_padding_keeps_row_broadcast():
    model = _tiny_transformer()
    seen = _capture_block_temb6(model)
    h, t, e, m = _inputs()
    m = torch.tensor([[1, 1, 0]], dtype=torch.long)

    with torch.no_grad():
        out = model(h, t, e, encoder_attention_mask=m, return_dict=False)[0]

    assert out.shape == h.shape
    assert seen[0][1] == (1, 1, 6 * 16)


def test_transformer_cp_padding_keeps_token_wise():
    model = _tiny_transformer()
    seen = _capture_block_temb6(model)

    class _CP:
        ulysses_degree = 2

        class _Mesh:
            def get_group(self):
                return None

        _ulysses_mesh = _Mesh()

    class _PC:
        context_parallel_config = _CP()

    model._parallel_config = _PC()
    h, t, e, m = _inputs()

    with torch.no_grad():
        model(h, t, e, encoder_attention_mask=m, return_dict=False)

    assert seen[0][1] == (8, 6 * 16)


def _cp_parallel_config(ulysses_degree=2):
    """Minimal CP config: group is None, padding arithmetic uses ulysses_degree."""

    class _CP:
        pass

    _CP.ulysses_degree = ulysses_degree

    class _Mesh:
        def get_group(self):
            return None

    _CP._ulysses_mesh = _Mesh()

    class _PC:
        context_parallel_config = _CP()

    return _PC()


def test_transformer_cp_zero_padding_keeps_row_broadcast():
    """CP enabled + joint_seq_len divisible by ulysses_degree -> padding_size == 0.

    The zero-padding case takes the row-broadcast branch (temb6 (B, 1, 6D)) while
    still carrying packed_indices / parallel_config, unlike the padding case above.
    """
    model = _tiny_transformer()
    seen = _capture_block_temb6(model)
    model._parallel_config = _cp_parallel_config()

    # n_video=4, text_len=4 -> joint_seq_len=8, divisible by ulysses_degree=2 -> no padding.
    h, t, e, m = _inputs(text_len=4)

    with torch.no_grad():
        out = model(h, t, e, encoder_attention_mask=m, return_dict=False)[0]

    assert out.shape == h.shape
    assert torch.isfinite(out).all()
    assert seen[0][1] == (1, 1, 6 * 16)


def test_transformer_cp_zero_padding_row_broadcast_runs_packed_attention(monkeypatch):
    """Real block + packed Ulysses attention branch with row-broadcast temb6.

    A single-rank stand-in for the all-to-all / varlen-attention calls keeps this
    runnable on CPU while still exercising the block and attention shape checks
    under use_packed_attention + row broadcast.
    """
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.lingbot_video import lingbot_video_transformer as module

    model = _tiny_transformer()
    model._parallel_config = _cp_parallel_config()

    monkeypatch.setattr(module, "dist", SimpleNamespace(get_world_size=lambda group=None: 1))
    monkeypatch.setattr(module, "_all_to_all_split_cat", lambda x, scatter_dim, gather_dim, group: x)
    calls = []

    def fake_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal=False):
        calls.append(int(cu_seqlens_q[-1]))
        out = torch.empty_like(q)
        for i in range(cu_seqlens_q.numel() - 1):
            qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
            ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
            out[qs:qe] = torch.nn.functional.scaled_dot_product_attention(
                q[qs:qe].transpose(0, 1).unsqueeze(0),
                k[ks:ke].transpose(0, 1).unsqueeze(0),
                v[ks:ke].transpose(0, 1).unsqueeze(0),
            ).squeeze(0).transpose(0, 1)
        return out

    monkeypatch.setattr(module, "flash_attn_varlen_func_v3", fake_varlen)

    h, t, e, m = _inputs(text_len=4)
    with torch.no_grad():
        out = model(h, t, e, encoder_attention_mask=m, return_dict=False)[0]

    assert calls, "packed attention path was not reached"
    assert out.shape == h.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("use_mask", [True, False])
def test_transformer_end_to_end_row_broadcast_matches_token_wise(use_mask):
    torch.manual_seed(1234)
    model = _tiny_transformer()
    h1, t1, e1, m1 = _inputs(batch=1, text_len=3)
    if not use_mask:
        m1 = None
    h2 = h1.repeat(2, 1, 1, 1, 1)
    t2 = t1.repeat(2)
    e2 = e1.repeat(2, 1, 1)
    m2 = torch.ones(2, 3, dtype=torch.long)
    with torch.no_grad():
        single = model(h1, t1, e1, encoder_attention_mask=m1, return_dict=False)[0]
        packed = model(h2, t2, e2, encoder_attention_mask=m2, return_dict=False)[0]
    torch.testing.assert_close(packed[0], single[0], atol=1e-5, rtol=1e-4)


def test_transformer_end_to_end_masked_text_matches_token_wise():
    torch.manual_seed(1234)
    model = _tiny_transformer()
    h0, _, _, _ = _inputs(batch=1, text_len=3)
    h2 = h0.repeat(2, 1, 1, 1, 1)
    t2 = torch.tensor([300.0, 700.0])
    e2 = torch.randn(2, 3, 8)
    m2 = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        packed = model(h2, t2, e2, encoder_attention_mask=m2, return_dict=False)[0]
        for i, text_len in enumerate((2, 3)):
            m1 = torch.ones(1, text_len, dtype=torch.long)
            single = model(h0, t2[i : i + 1], e2[i : i + 1, :text_len], encoder_attention_mask=m1, return_dict=False)[0]
            torch.testing.assert_close(packed[i], single[0], atol=1e-5, rtol=1e-4)
