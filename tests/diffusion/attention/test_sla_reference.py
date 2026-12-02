# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

from tests.diffusion.attention.sla_reference import linear_reference, sparse_reference

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_sparse_reference_matches_dense_mask_with_partial_blocks():
    generator = torch.Generator().manual_seed(42)
    q, k, v = (torch.randn(1, 2, 11, 4, generator=generator) for _ in range(3))
    blocks = torch.tensor([[[[1, 0, 1], [0, 1, 0], [0, 0, 1]], [[0, 1, 0], [1, 0, 1], [1, 0, 0]]]])
    mask = blocks.repeat_interleave(4, -2).repeat_interleave(4, -1)[..., :11, :11].bool()
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    actual = sparse_reference(q, k, v, blocks, 4, 4)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    wrong = sparse_reference(q, k, v, torch.ones_like(blocks), 4, 4)
    assert (actual - wrong).abs().max() > 0.1


def test_sparse_reference_rejects_empty_selection():
    q = torch.ones(1, 1, 4, 4)
    with pytest.raises(ValueError, match="selected KV block"):
        sparse_reference(q, q, q, torch.zeros(1, 1, 1, 1), 4, 4)


def test_linear_reference_uniform_features_and_nonsymmetric_projection():
    q = torch.zeros(1, 1, 4, 4, dtype=torch.bfloat16)
    v = torch.arange(16, dtype=torch.bfloat16).reshape(1, 1, 4, 4)
    weight = torch.tensor([[1, 2, 0, 0], [0, -1, 0, 3], [2, 0, 1, 0], [0, 0, 2, 1]], dtype=torch.bfloat16)
    bias = torch.tensor([0.5, -0.5, 1, -1], dtype=torch.bfloat16)
    # Uniform Q/K features make the linear branch the token mean. At this
    # shape 1 + epsilon rounds to 1 in BF16, matching the branch boundary.
    mean = torch.tensor([6, 7, 8, 9], dtype=torch.bfloat16)
    expected = F.linear(mean, weight, bias).expand_as(q).float()
    torch.testing.assert_close(linear_reference(q, q, v, weight, bias), expected, atol=0, rtol=0)
