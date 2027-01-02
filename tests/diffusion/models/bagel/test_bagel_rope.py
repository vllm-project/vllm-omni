# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for BAGEL RoPE frequency precision under BF16 autocast."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.bagel.bagel_transformer import BagelRotaryEmbedding

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_rope(rope_scaling=None):
    config = SimpleNamespace(
        rope_theta=1e6,
        hidden_size=3584,
        num_attention_heads=28,
        rope_scaling=rope_scaling,
    )
    return BagelRotaryEmbedding(config)


def test_1d_rope_frequencies_are_fp32_under_bf16_autocast():
    rope = _make_rope()
    x = torch.empty(1, dtype=torch.bfloat16)
    position_ids = torch.arange(4096)[None, :]

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual_cos, actual_sin = rope(x, position_ids)
    expected_cos, expected_sin = rope(x, position_ids)

    assert actual_cos.dtype == torch.bfloat16
    assert actual_sin.dtype == torch.bfloat16
    torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)
    rows = torch.cat((actual_cos[0], actual_sin[0]), dim=-1)
    assert not (rows[1:] == rows[:-1]).all(dim=-1).any()


def test_mrope_frequencies_are_fp32_under_bf16_autocast():
    rope = _make_rope({"rope_type": "mrope", "mrope_section": [16, 24, 24]})
    x = torch.empty(1, dtype=torch.bfloat16)
    base = torch.arange(4096)
    position_ids = torch.stack((base, base + 8192, base + 16384))[None, :, :]

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual_cos, actual_sin = rope(x, position_ids)
    expected_cos, expected_sin = rope(x, position_ids)

    assert actual_cos.dtype == torch.bfloat16
    assert actual_sin.dtype == torch.bfloat16
    torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)
    rows = torch.cat((actual_cos[0], actual_sin[0]), dim=-1)
    assert not (rows[1:] == rows[:-1]).all(dim=-1).any()

    # Distinct (t, h, w) positions catch axis-mixing mistakes in the section assembly.
    sections = (
        (0, slice(0, 16)),
        (1, slice(16, 40)),
        (2, slice(40, 64)),
        (0, slice(64, 80)),
        (1, slice(80, 104)),
        (2, slice(104, 128)),
    )
    for axis, section in sections:
        axis_cos, axis_sin = rope(x, position_ids[0, axis][None, :])
        torch.testing.assert_close(actual_cos[0][:, section], axis_cos[0][:, section], rtol=0, atol=0)
        torch.testing.assert_close(actual_sin[0][:, section], axis_sin[0][:, section], rtol=0, atol=0)
