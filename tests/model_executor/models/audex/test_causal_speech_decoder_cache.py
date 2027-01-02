# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Audex streaming decoder cache (#5964).

The cache used ``torch.cat`` per layer per chunk (quadratic copy traffic) and
RoPE read ``input_pos.max()`` back from the device once per layer. These tests
pin the three fixes: growable per-request buffers, a host-side position, and one
causal mask per chunk instead of one per layer.
"""

from __future__ import annotations

import pytest
import torch

from vllm_omni.model_executor.models.audex.speech_decoder.modeling_audex_causal_speech_decoder import (
    Attention,
    CausalCodecDecoderCache,
    CausalVocosBackbone,
    RotaryPositionalEmbeddings,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _backbone(depth: int = 3) -> CausalVocosBackbone:
    torch.manual_seed(0)
    return CausalVocosBackbone(hidden_dim=32, depth=depth, heads=4, pos_meb_dim=8).eval()


def test_chunked_decode_matches_full_prefill() -> None:
    backbone = _backbone()
    x = torch.randn(1, 7, 32)

    with torch.no_grad():
        full = backbone(x)
        cache = CausalCodecDecoderCache()
        chunked = torch.cat([backbone(x[:, :3], cache=cache), backbone(x[:, 3:], cache=cache)], dim=1)

    assert torch.allclose(full, chunked, atol=1e-5)


def test_token_wise_decode_matches_full_prefill() -> None:
    backbone = _backbone()
    x = torch.randn(1, 6, 32)

    with torch.no_grad():
        full = backbone(x)
        cache = CausalCodecDecoderCache()
        stepwise = torch.cat([backbone(x[:, i : i + 1], cache=cache) for i in range(x.size(1))], dim=1)

    assert torch.allclose(full, stepwise, atol=1e-5)


def test_cache_grows_geometrically_and_keeps_values() -> None:
    cache = CausalCodecDecoderCache()
    keys = [torch.randn(1, 2, 2, 4) for _ in range(8)]

    for key in keys:
        cache.update(0, key, key)

    buffer, _, used = cache.key_values[0]
    assert used == 16
    # Geometric growth: an append that fits must reuse the same buffer. A
    # capacity bound alone would also pass for exact-fit growth, which
    # reallocates on every chunk.
    assert buffer.size(2) > used
    cache.update(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
    reused, _, used_after = cache.key_values[0]
    assert reused.data_ptr() == buffer.data_ptr()
    assert used_after == 18
    # Only the used prefix is exposed, and it matches the concatenation.
    returned_k, returned_v = cache.update(0, torch.zeros(1, 2, 0, 4), torch.zeros(1, 2, 0, 4))
    # ``used_after``, not ``used``: the two appends above moved the live prefix
    # to 18, and an empty chunk must expose exactly that.
    assert returned_k.size(2) == used_after == returned_v.size(2)
    assert torch.allclose(returned_k[:, :, :16], torch.cat(keys, dim=2))


def test_cached_decode_does_not_read_back_from_device(monkeypatch) -> None:
    """``input_pos.max().item()`` was a per-layer device sync in the decode path."""
    backbone = _backbone()
    x = torch.randn(1, 4, 32)

    def _no_readback(_self):
        raise AssertionError("device readback (.item()) on the cached decode path")

    monkeypatch.setattr(torch.Tensor, "item", _no_readback)

    cache = CausalCodecDecoderCache()
    with torch.no_grad():
        backbone(x[:, :2], cache=cache)
        backbone(x[:, 2:], cache=cache)


def test_one_causal_mask_per_chunk_regardless_of_depth(monkeypatch) -> None:
    """The mask is depth-independent, so arange calls must not scale with layers."""
    backbone = _backbone(depth=4)
    x = torch.randn(1, 5, 32)
    cache = CausalCodecDecoderCache()

    # Warm up RoPE: its first forward lazily builds theta and the cos/sin table,
    # which costs two arange calls that are not per-chunk work.
    with torch.no_grad():
        backbone(torch.randn(1, 1, 32), cache=CausalCodecDecoderCache())

    calls = {"n": 0}
    original_arange = torch.arange

    def _counting_arange(*args, **kwargs):
        calls["n"] += 1
        return original_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", _counting_arange)
    with torch.no_grad():
        backbone(x, cache=cache)
    monkeypatch.setattr(torch, "arange", original_arange)

    # input_positions + the shared key_pos, independent of the 4 layers.
    assert calls["n"] == 2


def test_attention_accepts_an_externally_built_mask() -> None:
    """Passing the shared mask must not change what attention computes."""
    torch.manual_seed(0)
    rotary = RotaryPositionalEmbeddings(dim=8)
    attn = Attention(dim=16, n_heads=2, rotary_embed=rotary, layer_idx=0)
    earlier = torch.randn(1, 2, 16)
    x = torch.randn(1, 3, 16)
    earlier_pos = torch.arange(0, 2).unsqueeze(0)
    input_pos = torch.arange(2, 5).unsqueeze(0)

    def _run(shared_mask: bool) -> torch.Tensor:
        cache = CausalCodecDecoderCache()
        with torch.no_grad():
            # An external mask describes the whole cache, so fill the two earlier
            # positions the way the backbone would have.
            attn(earlier, cache=cache, input_pos=earlier_pos)
            if not shared_mask:
                return attn(x, cache=cache, input_pos=input_pos)
            key_pos = torch.arange(5).view(1, 1, 1, -1)
            return attn(
                x,
                cache=cache,
                input_pos=input_pos,
                attn_mask=key_pos <= input_pos.view(1, 1, -1, 1),
                needed_len=5,
            )

    assert torch.allclose(_run(False), _run(True), atol=1e-5)


def test_attention_rejects_a_narrow_shared_mask_without_appending() -> None:
    """The width guard must fire before the cache absorbs the chunk.

    Raising after ``update()`` would leave a chunk in the cache that the caller
    appends again on retry, desynchronising that request's positions.
    """
    torch.manual_seed(0)
    rotary = RotaryPositionalEmbeddings(dim=8)
    attn = Attention(dim=16, n_heads=2, rotary_embed=rotary, layer_idx=0)
    cache = CausalCodecDecoderCache()
    with torch.no_grad():
        attn(torch.randn(1, 2, 16), cache=cache, input_pos=torch.arange(0, 2).unsqueeze(0))
        assert cache.current_length(0) == 2

        narrow = torch.ones(1, 1, 2, 2, dtype=torch.bool)  # 2 keys, but 2 + 2 are live
        with pytest.raises(ValueError, match="the cache would hold 4"):
            attn(
                torch.randn(1, 2, 16),
                cache=cache,
                input_pos=torch.arange(2, 4).unsqueeze(0),
                attn_mask=narrow,
            )

    assert cache.current_length(0) == 2
