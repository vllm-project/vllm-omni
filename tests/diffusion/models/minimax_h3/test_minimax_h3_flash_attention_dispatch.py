# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, QueryRange
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.models.minimax_h3.attention import flash_h3

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "mode",
    ["fused", "default", "laser", "causal", "masked", "compact", "gqa", "unresolved", "short", "piecewise", "ranges"],
)
def test_h3_prefix_dispatch_preserves_unselected_paths(monkeypatch, mode):
    query = torch.arange(4099 * 4, dtype=torch.float32).to(torch.bfloat16).reshape(1, 4099, 2, 2)
    key, value = query + 10, query + 20
    calls = []

    def parent(self, q, k, v, attn_metadata=None):
        calls.append("parent")
        return torch.zeros_like(q)

    def prefix(q, k, v, scale):
        calls.append("prefix")
        assert torch.equal(q, query)
        assert torch.equal(k, key[:, :4096]) and torch.equal(v, value[:, :4096])
        assert scale == 0.17
        return torch.ones_like(q)

    monkeypatch.setattr(FlashAttentionImpl, "forward_fa_npu", parent)
    monkeypatch.setattr(flash_h3, "_prefix_bnsd", prefix)
    impl = object.__new__(flash_h3.MiniMaxH3FlashAttentionImpl)
    impl.causal, impl.softmax_scale = mode == "causal", 0.17

    def resolve(q, k, extra):
        if mode == "unresolved":
            return None
        if mode == "short":
            return ([128, 128], [128, 128])
        return ([4096, 4099], [4096, 4099])

    monkeypatch.setattr(impl, "_resolve_packed_seq_npu", resolve)
    extra: dict[str, bool | int] = {"npu_attn_varlen": True}
    if mode == "compact":
        extra["minimax_h3_compact_reference_rows"] = 2
    mask = torch.ones(1, 4099, dtype=torch.bool) if mode == "masked" else None
    metadata = AttentionMetadata(
        attn_mask=mask,
        extra=extra,
        full_attn_spans=[[(0, 4096)]] if mode == "piecewise" else None,
        query_ranges=(QueryRange(0, 4096, 0),) if mode == "ranges" else None,
    )
    if mode == "default":
        monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    else:
        monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention" if mode == "laser" else "fused_attn_score")
    actual_query, actual_key, actual_value = query, key[:, :, :1] if mode == "gqa" else key, value
    if mode == "short":
        actual_query, actual_key, actual_value = (tensor[:, :128] for tensor in (query, key, value))
    output = impl.forward_fa_npu(actual_query, actual_key, actual_value, metadata)
    assert calls == ["prefix" if mode == "fused" else "parent"]
    assert torch.equal(output, torch.ones_like(actual_query) if mode == "fused" else torch.zeros_like(actual_query))


def test_h3_prefix_dispatch_uses_the_real_document_length(monkeypatch):
    """A padded batch of 4099 rows with 4093 real rows is still a short refiner."""
    query = torch.arange(4099 * 4, dtype=torch.float32).to(torch.bfloat16).reshape(1, 4099, 2, 2)
    key, value = query + 10, query + 20
    calls = []

    def parent(self, q, k, v, attn_metadata=None):
        calls.append("parent")
        return torch.zeros_like(q)

    def prefix(q, k, v, scale):
        calls.append("prefix")
        return torch.ones_like(q)

    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "fused_attn_score")
    monkeypatch.setattr(FlashAttentionImpl, "forward_fa_npu", parent)
    monkeypatch.setattr(flash_h3, "_prefix_bnsd", prefix)
    impl = object.__new__(flash_h3.MiniMaxH3FlashAttentionImpl)
    impl.causal, impl.softmax_scale = False, 0.17
    monkeypatch.setattr(impl, "_resolve_packed_seq_npu", lambda q, k, extra: ([4093, 4099], [4093, 4099]))
    metadata = AttentionMetadata(extra={"npu_attn_varlen": True})

    output = impl.forward_fa_npu(query, key, value, metadata)

    assert calls == ["parent"]
    assert torch.equal(output, torch.zeros_like(query))
