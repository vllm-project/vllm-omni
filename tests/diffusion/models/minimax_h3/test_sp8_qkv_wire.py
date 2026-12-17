# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _Projection(nn.Module):
    def __init__(self, result: torch.Tensor):
        super().__init__()
        self.result = result
        self.calls = 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.calls += 1
        return self.result, None


class _Attention(nn.Module):
    def prepared_qkv_world_size(self) -> int:
        return 8


@pytest.mark.parametrize("enabled,supported", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("compiling", [False, True])
def test_qkv_projection_once_and_authoritative_wire_handoff(monkeypatch, enabled, supported, compiling):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    tokens, heads, width = 2, 56, 128
    qkv = torch.randn(tokens, 3 * heads * width, dtype=torch.bfloat16)
    wire = torch.empty(8, 1, tokens, heads // 8, 3, width, dtype=qkv.dtype)
    attention = object.__new__(blocks.MiniMaxH3Attention)
    nn.Module.__init__(attention)
    attention._fuse_qkv_wire = enabled
    attention._prefix = "test"
    attention.num_heads = attention.num_kv_heads = heads
    attention.head_dim = width
    attention.vdn = attention.to_gate_compress = None
    attention.q_norm = RMSNorm(width, dtype=torch.bfloat16)
    attention.k_norm = RMSNorm(width, dtype=torch.bfloat16)
    attention.qkv_proj = _Projection(qkv)
    attention.out_proj = _Projection(torch.zeros(tokens, heads * width, dtype=qkv.dtype))
    attention.attention = _Attention()
    normalized = []

    def normalize(projected, *args):
        assert projected is qkv
        normalized.append(True)
        q, k, v = qkv.unflatten(-1, (-1, width)).split([heads] * 3, dim=1)
        return q, k, v, q, k

    monkeypatch.setattr(attention, "_normalize_qkv", normalize)
    monkeypatch.setattr(blocks, "fused_qkv_norm_rope_wire_supported", lambda *args: supported)
    monkeypatch.setattr(blocks, "fused_qkv_norm_rope_wire", lambda *args: wire)
    seen = []

    def packed(q, k, v, **kwargs):
        seen.append(kwargs["prepared_qkv_wire"])
        return torch.zeros(tokens, heads, width, dtype=qkv.dtype)

    monkeypatch.setattr(attention, "_run_packed_attention", packed)
    attention(
        torch.empty(tokens, heads * width, dtype=qkv.dtype),
        rope_table=torch.empty(tokens, 96, dtype=qkv.dtype),
        cu_seqlens=torch.tensor([0, tokens, tokens], dtype=torch.int32),
        max_seqlen=tokens,
    )
    assert attention.qkv_proj.calls == 1
    assert attention.out_proj.calls == 1
    assert normalized == ([] if compiling and enabled and supported else [True])
    assert seen[0] is (wire if compiling and enabled and supported else None)


@pytest.mark.parametrize("fast", [False, True])
def test_model_publishes_packed_padding_for_the_opt_in_implementation(monkeypatch, fast):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

    implementation = object.__new__(blocks.MiniMaxH3SP8FlashAttentionImpl if fast else FlashAttentionImpl)

    class CaptureAttention(nn.Module):
        def effective_attention(self):
            return implementation, FlashAttentionBackend, None

        def forward(self, q, k, v, metadata: AttentionMetadata):
            assert (metadata.attn_mask is None) is fast
            assert (metadata.packed_padding is not None) is fast
            if fast:
                assert metadata.packed_padding.q_length == 37750
                assert metadata.packed_padding.cu_seqlens_q.data_ptr() == bounds.data_ptr()
                assert metadata.extra["cu_seqlens_q"] is bounds
            return q

    attention = object.__new__(blocks.MiniMaxH3Attention)
    nn.Module.__init__(attention)
    attention.attention = CaptureAttention()
    monkeypatch.setattr(FlashAttentionBackend, "supports_packed_mask_free", lambda: False)
    q = torch.empty(2, 56, 128, dtype=torch.bfloat16)
    bounds = torch.tensor([0, 37750, 37760], dtype=torch.int32)
    attention._run_packed_attention(q, q, q, cu_seqlens=bounds, max_seqlen=37750, packed_total=37760)
