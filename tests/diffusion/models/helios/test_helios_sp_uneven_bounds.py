# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the uneven SP shard bounds used by Helios under UAA."""

import pytest

from vllm_omni.diffusion.models.helios.helios_transformer import _uneven_shard_bounds

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("total", [0, 1, 5, 7, 12, 15, 33])
def test_uneven_shard_bounds_cover_every_token(total: int, world_size: int):
    """Bounds must partition ``total`` exactly: no duplicate, no gap, balanced."""
    bounds = [_uneven_shard_bounds(total, world_size, rank) for rank in range(world_size)]
    assert bounds[0][0] == 0
    assert bounds[-1][1] == total
    for (_, end), (start, _) in zip(bounds, bounds[1:]):
        assert end == start, f"gap/overlap at {bounds}"
    sizes = [end - start for start, end in bounds]
    assert max(sizes) - min(sizes) <= 1, f"unbalanced shards {sizes}"
    if total >= world_size:
        assert min(sizes) >= 1, f"empty shard for total={total}, world_size={world_size}: {sizes}"
