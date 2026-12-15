# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host-side contract checks for the Ascend FC1 + SwiGLU benchmark."""

import pytest
import torch

from benchmarks.kernels.minimax_h3_ascend.bench import (
    CUT,
    TILE,
    WIDTH,
    errors,
    pack_weights,
    slow_rank_median,
    validate_rows,
)

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


@pytest.mark.parametrize(("width", "cut"), [(3 * TILE, TILE), (WIDTH, CUT)])
def test_packed_weight_matches_gate_up_order(width, cut):
    k = 32
    generator = torch.Generator().manual_seed(613)
    weight = torch.randn((2 * width, k), generator=generator, dtype=torch.bfloat16)
    head, packed = pack_weights(weight, cut)
    assert head.shape == (2 * cut, k)
    assert packed.shape == (k // 16, 2 * (width - cut), 16)
    gate, up = weight.chunk(2)
    assert torch.equal(head, torch.cat([gate[:cut], up[:cut]]))
    tiles = packed.transpose(0, 1).reshape(-1, 2 * TILE, k)
    for index, tile in enumerate(tiles):
        start = cut + index * TILE
        assert torch.equal(tile[:TILE], gate[start : start + TILE])
        assert torch.equal(tile[TILE:], up[start : start + TILE])


@pytest.mark.parametrize(
    ("rows", "k", "cut"), [(255, 16, 128), (512, 15, 128), (512, 16, 0), (512, 16, 127), (512, 16, 256)]
)
def test_bad_projection(rows, k, cut):
    with pytest.raises(ValueError):
        pack_weights(torch.empty((rows, k), dtype=torch.bfloat16), cut)


@pytest.mark.parametrize("rows", [-16, 0, 8, 65536])
def test_row_bounds(rows):
    with pytest.raises(ValueError):
        validate_rows(rows)
    assert validate_rows(16) == 16
    assert validate_rows(65520) == 65520


def test_error_checks_each_range_separately():
    ref = torch.ones((2, WIDTH))
    result = ref.clone()
    result[:, CUT:] *= 3
    assert errors(ref, result) == pytest.approx([0, 2])


def test_straggler_can_change_rank_between_rounds():
    assert slow_rank_median([[8, 1, 1], [1, 9, 1]]) == 8


@pytest.mark.parametrize("trace", [[], [[], []], [[1], [1, 2]], [[float("nan")], [1]], [[1], [0]]])
def test_invalid_rank_trace(trace):
    with pytest.raises(ValueError):
        slow_rank_median(trace)
