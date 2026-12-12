# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OmniPlatform.supports_strided_sp_shards() and the SP split hook."""

from types import SimpleNamespace

import pytest
import torch

import vllm_omni.platforms as platforms_mod
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, SequenceParallelInput
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import SequenceParallelSplitHook
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DefaultPlatform(OmniPlatform):
    pass


@pytest.fixture
def sp_state(monkeypatch):
    from vllm_omni.diffusion.distributed import parallel_state, sp_sharding

    def configure(size=4, rank=0, strided_ok=True):
        monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: size)
        monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: rank)
        monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: size)
        monkeypatch.setattr(sp_sharding, "get_sequence_parallel_rank", lambda: rank)
        platform = _DefaultPlatform if strided_ok else SimpleNamespace(supports_strided_sp_shards=lambda: False)
        monkeypatch.setitem(vars(platforms_mod), "current_omni_platform", platform)

    return configure


def _shard(tensor, clone_shard=False):
    hook = SequenceParallelSplitHook({}, SequenceParallelConfig(ulysses_degree=4))
    with set_forward_context():
        return hook._prepare_sp_input(tensor, SequenceParallelInput(split_dim=1, clone_shard=clone_shard))


def _shares_storage(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def test_default_platform_supports_strided_shards():
    assert OmniPlatform.supports_strided_sp_shards() is True


def test_default_platform_keeps_strided_view(sp_state):
    """Rank 0's chunk view keeps the full tensor's batch stride."""
    sp_state(rank=0)
    tensor = torch.arange(1 * 16 * 8, dtype=torch.float32).reshape(1, 16, 8)
    shard = _shard(tensor)
    assert _shares_storage(shard, tensor)
    assert shard.storage_offset() == 0
    assert shard.stride() == (128, 8, 1)
    torch.testing.assert_close(shard, tensor.chunk(4, dim=1)[0])


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_platform_without_strided_shards_gets_contiguous_storage(sp_state, rank):
    sp_state(rank=rank, strided_ok=False)
    tensor = torch.arange(1 * 16 * 8, dtype=torch.float32).reshape(1, 16, 8)
    shard = _shard(tensor)
    assert not _shares_storage(shard, tensor)
    assert shard.storage_offset() == 0
    assert shard.stride() == (32, 8, 1)
    assert shard.untyped_storage().nbytes() == shard.numel() * shard.element_size()
    torch.testing.assert_close(shard, tensor.chunk(4, dim=1)[rank], rtol=0, atol=0)


@pytest.mark.parametrize("strided_ok", [True, False])
def test_clone_shard_still_clones(sp_state, strided_ok):
    sp_state(rank=0, strided_ok=strided_ok)
    tensor = torch.arange(1 * 16 * 8, dtype=torch.float32).reshape(1, 16, 8)
    shard = _shard(tensor, clone_shard=True)
    assert not _shares_storage(shard, tensor)
    assert shard.stride() == (32, 8, 1)
    torch.testing.assert_close(shard, tensor.chunk(4, dim=1)[0], rtol=0, atol=0)


@pytest.mark.parametrize("clone_shard", [False, True])
def test_single_rank_never_clones(sp_state, clone_shard):
    sp_state(size=1, rank=0, strided_ok=False)
    tensor = torch.arange(1 * 16 * 8, dtype=torch.float32).reshape(1, 16, 8)
    shard = _shard(tensor, clone_shard=clone_shard)
    assert shard is tensor
