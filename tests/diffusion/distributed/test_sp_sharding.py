# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_omni.diffusion.distributed import sp_sharding

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


class _FakeSPGroup:
    """CPU stand-in for GroupCoordinator.all_gather with the real shape contract."""

    def __init__(self, shards: list[torch.Tensor], dim: int, rank: int) -> None:
        self.dim = dim
        self.rank = rank
        self.shard_sizes = [shard.size(dim) for shard in shards]
        max_size = max(self.shard_sizes)
        padded = []
        for shard in shards:
            if shard.size(dim) == max_size:
                padded.append(shard)
                continue
            shape = list(shard.shape)
            shape[dim] = max_size - shard.size(dim)
            padded.append(torch.cat((shard, torch.zeros(shape, dtype=shard.dtype)), dim=dim))
        self.padded_shards = padded
        self.calls = 0

    def all_gather(self, tensor: torch.Tensor, dim: int = 0, separate_tensors: bool = False):
        assert not separate_tensors
        if self.calls == 0:
            # sp_gather first exchanges the per-rank shard lengths.
            assert dim == 0 and tensor.numel() == 1
            self.calls += 1
            return torch.tensor(self.shard_sizes, dtype=tensor.dtype, device=tensor.device)
        # all_gather_into_tensor requires every rank to contribute the same shape.
        assert dim == self.dim
        assert all(shard.size(self.dim) == tensor.size(self.dim) for shard in self.padded_shards)
        assert torch.equal(tensor, self.padded_shards[self.rank])
        self.calls += 1
        return torch.cat(self.padded_shards, dim=self.dim)


def _shards_for_all_ranks(
    monkeypatch: pytest.MonkeyPatch, tensor: torch.Tensor, world_size: int, dim: int
) -> list[torch.Tensor]:
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: world_size)
    shards = []
    for rank in range(world_size):
        monkeypatch.setattr(sp_sharding, "get_sequence_parallel_rank", lambda rank=rank: rank)
        shards.append(sp_sharding.sp_shard(tensor, dim=dim, validate=False))
    return shards


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dim", [0, 1])
def test_sp_shard_gather_round_trip_uneven(monkeypatch, world_size, dim):
    for seq_len in range(world_size, 18):
        shape = (seq_len, 5) if dim == 0 else (2, seq_len, 3)
        full = torch.arange(seq_len * (5 if dim == 0 else 6), dtype=torch.float32).reshape(shape)
        expected = torch.tensor_split(full, world_size, dim=dim)

        shards = _shards_for_all_ranks(monkeypatch, full, world_size, dim)
        assert [shard.size(dim) for shard in shards] == [shard.size(dim) for shard in expected]
        assert torch.equal(torch.cat(shards, dim=dim), full)

        for rank, shard in enumerate(shards):
            group = _FakeSPGroup(shards, dim, rank)
            monkeypatch.setattr(sp_sharding, "get_sp_group", lambda group=group: group)
            gathered = sp_sharding.sp_gather(shard, dim=dim, validate=False)
            assert torch.equal(gathered, full)
            assert group.calls == 2


def test_sp_shard_strict_still_rejects_non_divisible(monkeypatch):
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: 4)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_rank", lambda: 0)
    with pytest.raises(ValueError, match="divisible"):
        sp_sharding.sp_shard(torch.zeros(1, 5), dim=1, validate=True)


def test_sp_gather_default_keeps_equal_size_fast_path(monkeypatch):
    full = torch.arange(8.0).reshape(1, 8)
    shards = torch.tensor_split(full, 2, dim=1)

    class EqualSizeGroup:
        def all_gather(self, tensor: torch.Tensor, dim: int = 0, separate_tensors: bool = False):
            assert not separate_tensors
            assert dim == 1
            return torch.cat(shards, dim=dim)

    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sp_sharding, "get_sp_group", lambda: EqualSizeGroup())
    assert torch.equal(sp_sharding.sp_gather(shards[0], dim=1), full)
