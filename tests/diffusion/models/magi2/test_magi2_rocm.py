# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""AITER attention of the released MAGI-2 transformer on ROCm, and its fallbacks."""

from __future__ import annotations

import pytest
import torch

import vllm_omni.diffusion.models.magi2.modeling as modeling_module
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.rocm import attention_ops

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _qkv(rows: int, keys: int, heads: int, groups: int, dim: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)

    def bf16(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    return bf16(rows, heads, dim), bf16(keys, groups, dim), bf16(keys, groups, dim)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("found", "gfx942"),
    [(False, True), (True, False)],
    ids=["aiter_missing", "unsupported_arch"],
)
def test_attention_declines_without_supported_aiter(monkeypatch, found, gfx942):
    monkeypatch.setattr("vllm._aiter_ops.is_aiter_found_and_supported", lambda: found)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx942", lambda: gfx942)
    q, k, v = _qkv(4, 4, 8, 2, 64)
    assert attention_ops.attention_with_lse(q, k, v, deterministic=False) is None


@pytest.mark.cpu
def test_attention_declines_fp32_queries():
    q, k, v = _qkv(4, 4, 8, 2, 64)
    assert attention_ops.attention_with_lse(q.float(), k.float(), v.float(), deterministic=False) is None


@hardware_test(res={"rocm": "MI300"}, num_cards=1)
@pytest.mark.parametrize(("rows", "keys", "heads", "groups"), [(1301, 1301, 24, 3), (700, 2113, 8, 1)])
def test_aiter_attention_matches_the_reference(rows, keys, heads, groups):
    q, k, v = (tensor.cuda() for tensor in _qkv(rows, keys, heads, groups, 128))
    result = attention_ops.attention_with_lse(q, k, v, deterministic=False)
    assert result is not None
    out, lse = result
    expected_out, expected_lse = modeling_module._torch_attention_with_lse(q, k, v)
    assert out.shape == expected_out.shape and out.dtype == q.dtype
    torch.testing.assert_close(out.float(), expected_out.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse.float(), expected_lse, atol=2e-2, rtol=2e-2)


@hardware_test(res={"rocm": "MI300"}, num_cards=1)
def test_attention_with_sinks_matches_the_reference_block():
    rows, valid, heads = 800, 777, 8
    q, k, v = (tensor.cuda() for tensor in _qkv(rows, rows, heads, 2, 128, seed=1))
    sinks = torch.linspace(-2.0, 8.0, heads).cuda()
    fused = modeling_module.attention_with_sinks(q, k, v, sinks, valid)
    reference = modeling_module.attention_with_sinks(
        q, k, v, sinks, valid, block=modeling_module._torch_attention_with_lse
    )
    torch.testing.assert_close(fused.float(), reference.float(), atol=2e-2, rtol=2e-2)
    assert not fused[valid:].any()
