# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for packed pooling and explicit MindIE-SD provider selection."""

import sys

import pytest
import torch

from vllm_omni.diffusion.attention.ops.block_sparse import (
    block_sparse_attn_bshd,
    mean_pool_tiles,
    resolve_block_sparse_provider,
)
from vllm_omni.diffusion.attention.ops.mindiesd_bsa import mindiesd_block_sparse_attention
from vllm_omni.platforms import npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("length", [1, 127, 128, 129, 4680])
def test_packed_pooling_matches_padded_tiles(length):
    x = torch.randn(2, length, 3, 4, dtype=torch.bfloat16)
    sizes = (length - torch.arange(0, length, 128)).clamp_max(128)
    padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, -length % 128))
    expected = torch.stack([chunk.float().mean(1) for chunk in x.split(128, dim=1)], dim=2)
    torch.testing.assert_close(mean_pool_tiles(x, None, 128), expected)
    torch.testing.assert_close(mean_pool_tiles(padded, sizes, 128), expected)


@pytest.mark.parametrize(
    "precision,dtype,dim,tile",
    [
        ("sage", torch.bfloat16, 128, 128),
        ("bf16", torch.float16, 128, 128),
        ("bf16", torch.bfloat16, 64, 128),
        ("bf16", torch.bfloat16, 128, 64),
    ],
)
def test_unsupported_mindiesd_formats_fail_before_import(precision, dtype, dim, tile):
    with pytest.raises(ValueError, match="BF16.*128"):
        resolve_block_sparse_provider("mindiesd", precision, torch.device("cpu"), dtype, dim, tile)


def test_explicit_mindiesd_checks_device_and_dependency(monkeypatch):
    args = ("mindiesd", "bf16", torch.device("cpu"), torch.bfloat16, 128, 128)
    with pytest.raises(ValueError, match="A5"):
        resolve_block_sparse_provider(*args)
    monkeypatch.setattr(npu, "is_a5", lambda device: True)
    monkeypatch.setitem(sys.modules, "mindiesd.layers", None)
    with pytest.raises(ImportError, match="block_sparse_attention"):
        resolve_block_sparse_provider(*args)


def test_mindiesd_rejects_invalid_packed_metadata(monkeypatch):
    from vllm_omni.diffusion.attention.ops import block_sparse

    monkeypatch.setattr(block_sparse, "resolve_block_sparse_provider", lambda *args: "mindiesd")
    q = torch.ones(1, 128, 1, 128, dtype=torch.bfloat16)
    mask = torch.ones(1, 1, 1, 1, dtype=torch.int8)
    with pytest.raises(ValueError, match="per-block"):
        block_sparse_attn_bshd(q, q, q, mask, torch.tensor([5]), 0.1, provider="mindiesd", block_size=128)
    with pytest.raises(ValueError, match="int8"):
        block_sparse_attn_bshd(q, q, q, mask.bool(), None, 0.1, provider="mindiesd", block_size=128)
    q = torch.ones(1, 256, 1, 128, dtype=torch.bfloat16)
    strided = torch.ones(1, 1, 2, 4, dtype=torch.int8)[..., ::2]
    with pytest.raises(ValueError, match="contiguous"):
        block_sparse_attn_bshd(q, q, q, strided, None, 0.1, provider="mindiesd", block_size=128)


@pytest.mark.parametrize("fused_qkv", [False, True])
def test_mindiesd_tnd_preserves_packed_storage(monkeypatch, fused_qkv):
    q = torch.randn(1, 129, 3, 5, 128, dtype=torch.bfloat16).unbind(2)[0]
    if not fused_qkv:
        q = q.contiguous()
    k, v = torch.randn(2, 1, 513, 5, 128, dtype=torch.bfloat16).unbind(0)
    mask = torch.ones(1, 5, 2, 5, dtype=torch.int8)
    result = torch.randn(129, 5, 128, dtype=torch.bfloat16)

    def kernel(*, query, key, value, **kwargs):
        assert kwargs["q_input_layout"] == kwargs["kv_input_layout"] == "TND"
        assert kwargs["actual_seq_lengths"] == [129]
        assert kwargs["actual_seq_lengths_kv"] == [513]
        assert kwargs["num_key_value_heads"] == 5
        assert kwargs["block_sparse_mask"] is mask
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        torch.testing.assert_close(query, q[0])
        torch.testing.assert_close(key, k[0])
        torch.testing.assert_close(value, v[0])
        if not fused_qkv:
            assert query.data_ptr() == q.data_ptr()
        assert key.data_ptr() == k.data_ptr() and value.data_ptr() == v.data_ptr()
        return result, None

    monkeypatch.setattr(torch.ops.mindiesd, "block_sparse_attention", kernel, raising=False)
    out = mindiesd_block_sparse_attention(q, k, v, mask, None, 128**-0.5)
    torch.testing.assert_close(out, result.unsqueeze(0))
    assert out.data_ptr() == result.data_ptr()
