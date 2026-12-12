# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Z-Image attention pads its heads for strict Ulysses and drops the padding after attention."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _set_forward_context(monkeypatch, z_image, ulysses_degree, sp_active=True, ulysses_mode="strict"):
    config = SimpleNamespace(parallel_config=SimpleNamespace(ulysses_degree=ulysses_degree, ulysses_mode=ulysses_mode))
    ctx = SimpleNamespace(omni_diffusion_config=config, sp_active=sp_active)
    monkeypatch.setattr(z_image, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(z_image, "get_forward_context", lambda: ctx)


@pytest.mark.parametrize(
    ("num_heads", "ulysses_degree", "expected"),
    [(30, 8, 2), (30, 4, 2), (30, 6, 0), (30, 1, 0), (32, 8, 0)],
)
def test_head_padding_makes_the_ulysses_degree_divide_the_heads(monkeypatch, num_heads, ulysses_degree, expected):
    from vllm_omni.diffusion.models.z_image import z_image_transformer as z_image

    _set_forward_context(monkeypatch, z_image, ulysses_degree)

    assert z_image._ulysses_head_padding(num_heads) == expected


def test_no_head_padding_outside_the_sequence_parallel_region(monkeypatch):
    from vllm_omni.diffusion.models.z_image import z_image_transformer as z_image

    _set_forward_context(monkeypatch, z_image, 8, sp_active=False)

    assert z_image._ulysses_head_padding(30) == 0


def test_no_head_padding_in_advanced_uaa_mode(monkeypatch):
    from vllm_omni.diffusion.models.z_image import z_image_transformer as z_image

    _set_forward_context(monkeypatch, z_image, 8, ulysses_mode="advanced_uaa")

    assert z_image._ulysses_head_padding(30) == 0


def test_no_head_padding_without_a_forward_context(monkeypatch):
    from vllm_omni.diffusion.models.z_image import z_image_transformer as z_image

    monkeypatch.setattr(z_image, "is_forward_context_available", lambda: False)

    assert z_image._ulysses_head_padding(30) == 0


def _sdpa(query, key, value):
    out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
    return out.transpose(1, 2)


def _attention(z_image, num_heads, head_dim):
    attention = object.__new__(z_image.ZImageAttention)
    nn.Module.__init__(attention)
    attention.head_dim = head_dim
    attention.to_qkv = Mock(side_effect=lambda x: (x, None), num_heads=num_heads, num_kv_heads=num_heads)
    attention.norm_q = nn.Identity()
    attention.norm_k = nn.Identity()
    attention.rope = None
    attention.attn = Mock(side_effect=_sdpa)
    attention.to_out = nn.ModuleList([nn.Identity()])
    return attention


def test_padded_attention_matches_the_unpadded_attention(monkeypatch):
    from vllm_omni.diffusion.models.z_image import z_image_transformer as z_image

    num_heads, head_dim = 30, 16
    monkeypatch.setattr(z_image, "apply_rope_to_qk", lambda rope, query, key, cos_sin: (query, key))
    hidden_states = torch.randn(2, 12, 3 * num_heads * head_dim)

    _set_forward_context(monkeypatch, z_image, 1)
    unpadded = _attention(z_image, num_heads, head_dim)
    expected = unpadded(hidden_states, None, None, None)

    _set_forward_context(monkeypatch, z_image, 8)
    padded = _attention(z_image, num_heads, head_dim)
    actual = padded(hidden_states, None, None, None)

    padded_query = padded.attn.call_args.args[0]
    assert padded_query.shape[2] == 32
    assert torch.count_nonzero(padded_query[:, :, num_heads:]) == 0
    assert unpadded.attn.call_args.args[0].shape[2] == num_heads
    assert actual.shape == expected.shape == (2, 12, num_heads * head_dim)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
