# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch
import torch.nn.functional as F

from tests.diffusion.attention.sla_reference import fixpipe_scale_reference, linear_reference, sparse_reference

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


@pytest.mark.parametrize("precision,numerator", [("bf16", 0.97265625), ("fp8", 1.0)])
def test_a5_sparse_reference_preserves_score_and_exponent_rounding(precision, numerator):
    q = torch.tensor([[[[2.0, 0.0], [2.0, 0.0]]]])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[0.0, 2.0], [4.0, 0.0]]]])
    mask = torch.ones(1, 1, 1, 1)
    # BF16(1/sqrt(2)) = 0.70703125, so the scores are [1.4140625, 0].
    # exp(-1.4140625) rounds to 0.2431640625 in BF16, or to 112/448
    # in the FP8 PV input. The denominator retains the unrounded exponent.
    denominator = 1.0 + math.exp(-1.4140625)
    expected = torch.tensor([numerator, 2.0]).div(denominator).expand_as(q)
    scales = tuple(torch.ones(1, 1, 1) for _ in range(3)) if precision == "fp8" else None
    actual = sparse_reference(q, k, v, mask, 2, 2, precision=precision, dequant_scales=scales)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    ideal = sparse_reference(q, k, v, mask, 2, 2)
    assert (actual - ideal).abs().max() > 1e-5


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


def test_fixpipe_scale_truncates_low_mantissa_bits():
    # FP32 1.0009 has low mantissa bits that QUANT_PRE ignores. The next
    # retained increment at this exponent is 2**-10, not BF16's 2**-7.
    scale = torch.tensor([1.0009, 1.0019, 0.50045])
    expected = torch.tensor([1.0, 1.0009765625, 0.5])
    torch.testing.assert_close(fixpipe_scale_reference(scale), expected, atol=0, rtol=0)


def test_fp8_sparse_reference_applies_fixpipe_to_pv_scale():
    # Equal scores give a uniform distribution independently of QK rounding.
    # V's 1.0009 scale must be truncated before PV; BF16 input-only QDQ
    # or applying the full FP32 scale produces a different answer.
    q = torch.ones(1, 1, 2, 2)
    v = torch.tensor([[[[2.0, 4.0], [6.0, 8.0]]]])
    scales = (torch.ones(1, 1, 1), torch.ones(1, 1, 1), torch.full((1, 1, 1), 1.0009))
    actual = sparse_reference(q, q, v, torch.ones(1, 1, 1, 1), 2, 2, precision="fp8", dequant_scales=scales)
    expected = torch.tensor([4.0, 6.0]).expand_as(q)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_fp8_sparse_reference_applies_fixpipe_before_qk_bf16_storage():
    q = torch.tensor([[[[2.0, 0.0], [2.0, 0.0]]]])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[0.0, 2.0], [4.0, 0.0]]]])
    scales = (torch.full((1, 1, 1), 1.00395), torch.ones(1, 1, 1), torch.ones(1, 1, 1))
    # Fixpipe truncates 1.00395 to 1.00390625. Twice that is the midpoint
    # between BF16 2 and 2.015625 and rounds to 2 (ties to even). Retaining
    # all FP32 scale bits would round upward and change the denominator.
    expected = torch.tensor([1.0, 2.0]).div(1.0 + math.exp(-1.4140625)).expand_as(q)
    actual = sparse_reference(q, k, v, torch.ones(1, 1, 1, 1), 2, 2, precision="fp8", dequant_scales=scales)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
