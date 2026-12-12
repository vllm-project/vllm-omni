# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Vidu S3 async collective helpers, Refiner USP chunking, and W4A8 tile pruning."""

from __future__ import annotations

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import W4A8_TILES, _prune_w4a8_tiles, expand_w4a8_weight
from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import (
    GROUPED_TILES,
    _prune_grouped_tiles,
    expert_tile_rows,
    expert_tuning_rows,
)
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


def _tile(config) -> tuple[int, ...]:
    kwargs = config.kwargs
    return (kwargs.get("BLOCK_M", 0), kwargs["BLOCK_N"], kwargs["BLOCK_K"], config.num_warps, config.num_stages)


needs_triton = pytest.mark.skipif(not HAS_TRITON, reason="tile candidates are triton.Config objects")


@needs_triton
@pytest.mark.parametrize(
    ("rows", "padded_k", "previous"),
    [
        (4096, 4096, (64, 128, 128, 8, 3)),
        (1024, 4096, (64, 128, 128, 8, 3)),
        (64, 1024, (64, 64, 128, 4, 3)),
        (64, 4096, (32, 64, 128, 4, 3)),
        (32, 4096, (16, 64, 128, 4, 3)),
        (256, 128, (64, 128, 64, 8, 3)),
    ],
)
def test_w4a8_tiles_keep_the_previous_choice(rows: int, padded_k: int, previous: tuple[int, ...]) -> None:
    """Tuning starts from the old hand-written tile and never offers an invalid one."""
    kept = [_tile(config) for config in _prune_w4a8_tiles(W4A8_TILES, {"ROW_BUCKET": rows, "PADDED_K": padded_k})]
    assert previous in kept
    for block_m, _, block_k, _, _ in kept:
        assert block_m <= max(16, rows)
        assert block_k <= padded_k
        assert not block_k == padded_k == 128


@needs_triton
@pytest.mark.parametrize("padded_k", [128, 512, 4096])
def test_grouped_tiles_skip_the_single_step_k_loop(padded_k: int) -> None:
    kept = [_tile(config) for config in _prune_grouped_tiles(GROUPED_TILES, {"PADDED_K": padded_k})]
    assert (0, 64, 64, 4, 3) in kept
    if padded_k > 128:
        assert (0, 64, 128, 4, 3) in kept
    else:
        assert all(block_k == 64 for _, _, block_k, _, _ in kept)


def _grouped_key(rows: int, experts: int) -> tuple[int, int]:
    return 1 << (rows - 1).bit_length(), expert_tile_rows(rows, experts)


@pytest.mark.parametrize(("limit", "experts"), [(1, 8), (100, 8), (4608 * 8, 256), (20000, 256)])
def test_expert_tuning_rows_reach_every_autotune_key(limit: int, experts: int) -> None:
    """Warm-up rows must cover the (row bucket, BLOCK_M) key of every routed row count up to the limit."""
    tuned = expert_tuning_rows(limit, experts)
    tuned_keys = {_grouped_key(rows, experts) for rows in tuned}
    assert len(tuned_keys) == len(tuned)
    assert {_grouped_key(rows, experts) for rows in range(1, limit + 1)} <= tuned_keys


def test_expand_w4a8_weight_follows_the_packed_kernel_addressing() -> None:
    """Each INT8 value is the nibble the packed kernel reads for (n, k), signed and scaled by its group."""
    n, padded_k = 5, 256
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(0, 256, (n, padded_k // 2), generator=generator, dtype=torch.uint8)
    group_scale = torch.randint(0, 256, (n, padded_k // 16), generator=generator, dtype=torch.uint8)
    expected = torch.empty((n, padded_k), dtype=torch.int8)
    for row in range(n):
        for k in range(padded_k):
            byte = int(weight[row, (k // 128) * 64 + k % 64])
            nibble = (byte >> (((k % 128) // 64) * 4)) & 15
            magnitude = (nibble & 7) * int(group_scale[row, k // 16])
            value = -magnitude if nibble & 8 else magnitude
            # Narrowing keeps the low byte, like the kernel's int32 -> int8 cast.
            expected[row, k] = (value + 128) % 256 - 128
    assert torch.equal(expand_w4a8_weight(weight, group_scale), expected)
