# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Vidu S3 async collective helpers and Refiner USP chunking."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
from vllm_omni.diffusion.models.vidu_s3.utils import (
    heads_to_sequence_async,
    sequence_to_heads_async,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("counts", [(8, 8, 8, 8), (7, 6, 6, 6), (11, 11, 10, 10)])
def test_refiner_chunked_s2h_and_h2s_exact_order(counts: tuple[int, ...]) -> None:
    """Chunked 2-way USP split/merge must preserve exact token order for equal and uneven ranks."""
    c0 = tuple(c // 2 for c in counts)
    c1 = tuple(c - a for c, a in zip(counts, c0, strict=True))
    total = sum(counts)
    full = torch.arange(total * 4 * 3, dtype=torch.float32).reshape(total, 4, 3)

    p0, p1 = RefinerAttention._split_for_h2s(full, counts, c0, c1)
    assert p0.shape[0] == sum(c0)
    assert p1.shape[0] == sum(c1)

    rebuilt = RefinerAttention._merge_chunked_s2h(p0, p1, counts, c0, c1)
    assert torch.equal(rebuilt, full)


def test_async_collectives_noop_when_group_none() -> None:
    x = torch.randn(10, 4, 8)
    assert torch.equal(sequence_to_heads_async(x, (10,), None).wait(), x)
    assert torch.equal(heads_to_sequence_async(x, (10,), None).wait(), x)
