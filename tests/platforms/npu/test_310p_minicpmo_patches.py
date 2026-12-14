# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for the MiniCPM-o 4.5 310P patches.

The patch modules are loaded from source with fake vllm-ascend / torch_npu
dependencies, so the numerical and wiring contracts are checked without an
NPU: the chunked SDPA fallback is compared against torch on CPU, and the RoPE
cache expansion is compared against the layout vllm-ascend prepares.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _repo_root() -> Path:
    marker = Path("vllm_omni") / "platforms" / "npu" / "_310p" / "patch"
    for parent in Path(__file__).resolve().parents:
        if (parent / marker).is_dir():
            return parent
    raise FileNotFoundError(f"could not locate repo root containing {marker}")


def _load_source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_attention_patch():
    path = _repo_root() / "vllm_omni" / "platforms" / "npu" / "_310p" / "patch" / "attention.py"
    return _load_source_module("vllm_omni_test_310p_minicpmo_attention", path)


def _load_minicpmo_patch():
    path = _repo_root() / "vllm_omni" / "platforms" / "npu" / "_310p" / "patch" / "minicpmo_4_5.py"
    return _load_source_module("vllm_omni_test_310p_minicpmo_patch", path)


def _install_fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Chunked attention evaluates the same math in fp32, so it can only differ
    # by the order of the accumulations.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.fixture
def attention_patch():
    module = _load_attention_patch()
    original = F.scaled_dot_product_attention
    try:
        yield module
    finally:
        F.scaled_dot_product_attention = original
        torch.nn.functional.scaled_dot_product_attention = original


def test_chunked_attention_matches_sdpa_causal(attention_patch) -> None:
    torch.manual_seed(0)
    query = torch.randn(2, 4, 300, 16)
    key = torch.randn(2, 4, 300, 16)
    value = torch.randn(2, 4, 300, 16)

    expected = F.scaled_dot_product_attention(query, key, value, is_causal=True)
    actual = attention_patch.chunked_attention(query, key, value, scale=16**-0.5, causal=True)
    _assert_close(actual, expected)


def test_chunked_attention_matches_sdpa_additive_mask(attention_patch) -> None:
    torch.manual_seed(1)
    query = torch.randn(1, 2, 300, 8)
    key = torch.randn(1, 2, 300, 8)
    value = torch.randn(1, 2, 300, 8)
    mask = torch.zeros(1, 1, 300, 300)
    # Valid keys only inside a causal band; SDPA treats -inf as masked out.
    band = torch.ones(300, 300, dtype=torch.bool).tril()
    mask = mask.masked_fill(~band, float("-inf"))

    expected = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    actual = attention_patch.chunked_attention(query, key, value, scale=8**-0.5, causal=False, attn_mask=mask)
    _assert_close(actual, expected)


def test_chunked_attention_matches_sdpa_bool_mask(attention_patch) -> None:
    torch.manual_seed(2)
    query = torch.randn(1, 2, 12, 8)
    key = torch.randn(1, 2, 12, 8)
    value = torch.randn(1, 2, 12, 8)
    mask = torch.ones(1, 1, 12, 12, dtype=torch.bool).triu()

    expected = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    actual = attention_patch.chunked_attention(query, key, value, scale=8**-0.5, causal=False, attn_mask=mask)
    _assert_close(actual, expected)


def test_chunked_attention_accepts_a_query_broadcast_mask(attention_patch) -> None:
    """A [B, 1, 1, Sk] key-padding mask must survive every query chunk."""
    torch.manual_seed(4)
    seq = 300  # More than one _QUERY_CHUNK, so later chunks slice the query axis.
    query = torch.randn(1, 2, seq, 8)
    key = torch.randn(1, 2, seq, 8)
    value = torch.randn(1, 2, seq, 8)
    mask = torch.ones(1, 1, 1, seq, dtype=torch.bool)
    mask[..., ::7] = False

    expected = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    actual = attention_patch.chunked_attention(query, key, value, scale=8**-0.5, causal=False, attn_mask=mask)
    _assert_close(actual, expected)


def test_chunked_attention_expands_gqa(attention_patch) -> None:
    torch.manual_seed(3)
    query = torch.randn(1, 4, 20, 8)
    key = torch.randn(1, 2, 20, 8)
    value = torch.randn(1, 2, 20, 8)

    expected = F.scaled_dot_product_attention(query, key, value, enable_gqa=True)
    expanded_key, expanded_value = attention_patch._expand_gqa(key, value, 4)
    actual = attention_patch.chunked_attention(query, expanded_key, expanded_value, scale=8**-0.5, causal=False)
    _assert_close(actual, expected)


def test_sdpa_patch_passes_cpu_calls_through(attention_patch, monkeypatch) -> None:
    calls = []
    original = F.scaled_dot_product_attention

    def _recording(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", _recording)
    attention_patch.apply_attention_patches()

    query = torch.randn(1, 2, 4, 8)
    out = F.scaled_dot_product_attention(query, query, query)
    assert out.shape == query.shape
    assert len(calls) == 1


def test_attention_patch_is_idempotent(attention_patch) -> None:
    attention_patch.apply_attention_patches()
    installed = F.scaled_dot_product_attention
    attention_patch.apply_attention_patches()
    assert F.scaled_dot_product_attention is installed
    assert torch.nn.functional.scaled_dot_product_attention is installed


def test_cos_sin_cache_expansion_matches_runner_layout(attention_patch) -> None:
    module = _load_minicpmo_patch()
    torch.manual_seed(4)
    cache = torch.randn(8, 16)
    positions = torch.tensor([3, 1])

    cos, sin = module._cos_sin_from_cache(cache, positions, torch.float32)

    # vllm-ascend prepares the runner-owned slices as
    # index_select -> view(T, 2, half) -> repeat -> chunk(2, dim=-2).
    expanded = cache.index_select(0, positions).view(2, 2, 8).repeat(1, 1, 2)
    expected_cos, expected_sin = expanded.chunk(2, dim=-2)
    assert cos.shape == (1, 2, 1, 16)
    assert sin.shape == (1, 2, 1, 16)
    torch.testing.assert_close(cos[0, :, 0], expected_cos[:, 0])
    torch.testing.assert_close(sin[0, :, 0], expected_sin[:, 0])
    # Both halves of a full-dim row carry the same rotation values.
    torch.testing.assert_close(cos[0, :, 0, :8], cos[0, :, 0, 8:])


def test_minicpmo_patch_installs_rope_fallback_and_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"attention": 0}

    class FakeRotaryEmbedding310:
        def forward_oot(self, *args, **kwargs):
            return "original"

    _install_fake_module(
        monkeypatch,
        "vllm_ascend",
    )
    _install_fake_module(monkeypatch, "vllm_ascend._310p")
    _install_fake_module(monkeypatch, "vllm_ascend._310p.ops")
    _install_fake_module(
        monkeypatch,
        "vllm_ascend._310p.ops.rotary_embedding",
        AscendRotaryEmbedding310=FakeRotaryEmbedding310,
    )
    _install_fake_module(
        monkeypatch,
        "vllm_omni.platforms.npu._310p.patch.attention",
        apply_attention_patches=lambda: calls.__setitem__("attention", calls["attention"] + 1),
    )

    module = _load_minicpmo_patch()
    module.apply_minicpmo_4_5_patches()
    module.apply_minicpmo_4_5_patches()

    assert FakeRotaryEmbedding310.forward_oot is module._forward_oot_with_cache_fallback
    assert calls["attention"] == 1
