# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ulysses QKV for the Pro backbone: joined checkpoint shards and bitwise row/column equivalence."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.layers import W4A8Linear
from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Holder(nn.Module):
    def __init__(self, partition: str, out_features: int) -> None:
        super().__init__()
        self.proj = W4A8Linear(256, out_features)
        self.proj.tp_partition = partition


def _shards(tp_size: int, rows: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "proj.weight": torch.randint(0, 256, (tp_size, rows, 128), dtype=torch.uint8, generator=generator),
        "proj.group_scale": torch.randint(0, 256, (tp_size, rows, 16), dtype=torch.uint8, generator=generator),
        "proj.channel_scale": torch.rand((tp_size, rows), generator=generator),
        "proj.inv_smooth": torch.rand(256, generator=generator),
    }


def test_column_replicated_joins_rank_shards_in_order(tmp_path) -> None:
    """A replicated column projection holds every rank's shard, in rank order."""
    tp_size, rows = 4, 6
    shards = _shards(tp_size, rows)
    path = tmp_path / "model.safetensors"
    save_file(shards, str(path))

    joined = _Holder("column_replicated", tp_size * rows)
    load_weights(joined, path, tp_rank=2, tp_size=tp_size)
    for name in ("weight", "group_scale", "channel_scale"):
        stored = shards[f"proj.{name}"]
        assert torch.equal(getattr(joined.proj, name), stored.reshape(tp_size * rows, *stored.shape[2:]))
    assert torch.equal(joined.proj.inv_smooth, shards["proj.inv_smooth"])

    # Each rank's column shard is the matching band of the joined projection.
    for rank in range(tp_size):
        sharded = _Holder("column", rows)
        load_weights(sharded, path, tp_rank=rank, tp_size=tp_size)
        band = slice(rank * rows, (rank + 1) * rows)
        assert torch.equal(sharded.proj.weight, joined.proj.weight[band])
        assert torch.equal(sharded.proj.group_scale, joined.proj.group_scale[band])
        assert torch.equal(sharded.proj.channel_scale, joined.proj.channel_scale[band])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="W4A8 kernels need CUDA")
@pytest.mark.parametrize(("rows", "counts"), [(3096, (774, 774, 774, 774)), (37, (10, 9, 9, 9))])
def test_local_rows_with_all_columns_match_gathered_rows_with_a_band(rows: int, counts: tuple[int, ...]) -> None:
    """Ulysses (own rows, every column) and column TP (every row, own band) give the same bits."""
    k, n_per_rank = 4096, 3072
    tp_size = len(counts)
    n = tp_size * n_per_rank
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=generator).cuda()
    group_scale = torch.randint(1, 16, (n, k // 16), dtype=torch.uint8, generator=generator).cuda()
    channel_scale = (torch.rand(n, generator=generator) * 1e-3).cuda()
    inv_smooth = (torch.rand(k, generator=generator) + 0.5).cuda()
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)

    starts = [sum(counts[:rank]) for rank in range(tp_size)]
    for rank in range(tp_size):
        band = slice(rank * n_per_rank, (rank + 1) * n_per_rank)
        column_tp = w4a8_linear(x, weight[band], group_scale[band], channel_scale[band], inv_smooth)
        for source in range(tp_size):
            local = x[starts[source] : starts[source] + counts[source]]
            ulysses = w4a8_linear(local, weight, group_scale, channel_scale, inv_smooth)[:, band]
            assert torch.equal(ulysses, column_tp[starts[source] : starts[source] + counts[source]])
