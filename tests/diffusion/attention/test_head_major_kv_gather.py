# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for head-major paged K/V gather."""

import pytest
import torch

from vllm_omni.platforms.npu.attention.head_major_kv_gather import (
    gather_kv_bnsd,
    gather_kv_bnsd_reference,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "block_ids",
    [
        [5, 1, 7, 0, 3, 6, 2, 4],
        [0, 1, 2, 3, 4, 5, 6, 7],
        [7, 6, 5, 4, 3, 2, 1, 0],
        [3, 0, 6, 8, 1, 7],
    ],
)
@pytest.mark.parametrize("length", [1, 15, 16, 17, 64, 95])
def test_head_major_reference_matches_legacy_gather(block_ids, length):
    torch.manual_seed(0)
    pages, page_size, heads, dim = 9, 16, 3, 128
    key_cache = torch.randn(pages, page_size, heads, dim, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    ids = torch.tensor(block_ids, dtype=torch.long)
    if length > ids.numel() * page_size:
        pytest.skip("length exceeds table capacity")
    legacy_k = key_cache.index_select(0, ids).flatten(0, 1)[:length]
    legacy_v = value_cache.index_select(0, ids).flatten(0, 1)[:length]
    key, value = gather_kv_bnsd_reference(key_cache, value_cache, ids, length)
    assert key.shape == value.shape == (1, heads, length, dim)
    assert key.is_contiguous() and value.is_contiguous()
    assert torch.equal(key[0], legacy_k.transpose(0, 1))
    assert torch.equal(value[0], legacy_v.transpose(0, 1))


def test_head_major_reference_rejects_invalid_inputs():
    pages, page_size, heads, dim = 2, 16, 2, 128
    key_cache = torch.randn(pages, page_size, heads, dim, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    ids = torch.tensor([1, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="BF16"):
        gather_kv_bnsd_reference(key_cache.float(), value_cache.float(), ids, 16)
    with pytest.raises(ValueError, match="matching K/V cache shapes"):
        gather_kv_bnsd_reference(key_cache, torch.randn_like(key_cache)[:, :1], ids, 16)
    noncontiguous = torch.randn(pages, page_size * 2, heads, dim, dtype=torch.bfloat16)[:, ::2]
    assert noncontiguous.shape == key_cache.shape and not noncontiguous.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        gather_kv_bnsd_reference(noncontiguous, value_cache, ids, 16)
    with pytest.raises(ValueError, match="length"):
        gather_kv_bnsd_reference(key_cache, value_cache, ids, 0)
    with pytest.raises(ValueError, match="length"):
        gather_kv_bnsd_reference(key_cache, value_cache, ids, pages * page_size + 1)
    with pytest.raises(ValueError, match="one-dimensional block table"):
        gather_kv_bnsd_reference(key_cache, value_cache, ids.unsqueeze(0), 16)


def test_head_major_kernel_dispatch_requires_npu_cache():
    key_cache = torch.randn(2, 16, 2, 128, dtype=torch.bfloat16)
    value_cache = torch.randn_like(key_cache)
    ids = torch.tensor([1, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="requires an NPU cache"):
        gather_kv_bnsd(key_cache, value_cache, ids, 16)
