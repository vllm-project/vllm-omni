# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed import parallel_state, sp_sharding
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelConfig,
    SequenceParallelInput,
    SequenceParallelOutput,
)
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import (
    SequenceParallelGatherHook,
    SequenceParallelSplitHook,
)
from vllm_omni.diffusion.models.wan2_2.wan2_2_s2v_transformer import WanS2VTransformer3DModel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


class _FakeSPGroup:
    """CPU stand-in for GroupCoordinator.all_gather with the real shape contract."""

    def __init__(
        self,
        shards: list[torch.Tensor],
        dim: int,
        rank: int,
        *,
        expect_length_exchange: bool = True,
    ) -> None:
        self.dim = dim
        self.rank = rank
        self.expect_length_exchange = expect_length_exchange
        self.shard_sizes = [shard.size(dim) for shard in shards]
        max_size = max(self.shard_sizes)
        padded = []
        for shard in shards:
            if shard.size(dim) == max_size:
                padded.append(shard)
                continue
            shape = list(shard.shape)
            shape[dim] = max_size - shard.size(dim)
            padded.append(torch.cat((shard, shard.new_zeros(shape)), dim=dim))
        self.padded_shards = padded
        self.calls = 0

    def all_gather(self, tensor: torch.Tensor, dim: int = 0, separate_tensors: bool = False):
        assert not separate_tensors
        if self.expect_length_exchange and self.calls == 0:
            assert dim == 0 and tensor.numel() == 1
            self.calls += 1
            return torch.tensor(self.shard_sizes, dtype=tensor.dtype, device=tensor.device)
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


def _make_od_config(world_size: int, ulysses_mode: str) -> OmniDiffusionConfig:
    parallel_config = DiffusionParallelConfig(
        pipeline_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        sequence_parallel_size=world_size,
        ulysses_degree=world_size,
        ring_degree=1,
        cfg_parallel_size=1,
        ulysses_mode=ulysses_mode,
    )
    return OmniDiffusionConfig(model="", dtype=torch.float32, parallel_config=parallel_config)


def _patch_sp_rank(monkeypatch: pytest.MonkeyPatch, world_size: int, rank: int) -> None:
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_rank", lambda: rank)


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
            group = _FakeSPGroup(shards, dim, rank, expect_length_exchange=True)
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
    shards = list(torch.tensor_split(full, 2, dim=1))
    group = _FakeSPGroup(shards, dim=1, rank=0, expect_length_exchange=False)

    monkeypatch.setattr(sp_sharding, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sp_sharding, "get_sp_group", lambda: group)
    assert torch.equal(sp_sharding.sp_gather(shards[0], dim=1), full)
    assert group.calls == 1


def test_wan_s2v_audio_injection_uses_single_collective_per_block(monkeypatch):
    world_size = 2
    default_inject_layers = [0, 4, 8, 12, 16, 20, 24, 27]
    full_padded = torch.arange(16.0).reshape(1, 8, 2)
    shards = list(torch.chunk(full_padded, world_size, dim=1))

    model = object.__new__(WanS2VTransformer3DModel)
    nn.Module.__init__(model)
    model.audio_injector = SimpleNamespace(
        injected_block_id={layer: idx for idx, layer in enumerate(default_inject_layers)},
        injector_pre_norm_feat=[None] * len(default_inject_layers),
        injector=[None] * len(default_inject_layers),
    )
    model.merged_audio_emb = torch.zeros(1, 2, 1, 2)
    model.enable_adain = False
    model.adain_mode = "default"
    model.original_seq_len = 7
    model.audio_inject_layer = lambda hidden, *_args: torch.zeros_like(hidden)

    od_config = _make_od_config(world_size, "advanced_uaa")
    for rank in range(world_size):
        _patch_sp_rank(monkeypatch, world_size, rank)
        total_calls = 0
        with set_forward_context(omni_diffusion_config=od_config):
            get_forward_context()._sp_shard_depth = 1
            shard = shards[rank].clone()
            for block_idx in default_inject_layers:
                group = _FakeSPGroup(shards, dim=1, rank=rank, expect_length_exchange=False)
                monkeypatch.setattr(sp_sharding, "get_sp_group", lambda group=group: group)
                shard = model.after_transformer_block(block_idx, shard)
                assert group.calls == 1
                total_calls += group.calls
            assert torch.equal(shard, shards[rank])
        assert total_calls == len(default_inject_layers)


class TestSequenceParallelGatherHookCollectives:
    """Check collective counts and exact reconstruction for known and ambiguous boundaries."""

    def _make_split_hook(self, world_size: int, *, auto_pad: bool) -> SequenceParallelSplitHook:
        sp_config = SequenceParallelConfig(ulysses_degree=world_size, ring_degree=1)
        split_hook = SequenceParallelSplitHook(
            {
                0: SequenceParallelInput(
                    split_dim=1,
                    expected_dims=3,
                    split_output=True,
                    auto_pad=auto_pad,
                    mask_free_padding=auto_pad,
                )
            },
            sp_config,
        )
        split_hook.initialize_hook(nn.Identity())
        return split_hook

    def _run_hook_round_trip(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        full: torch.Tensor,
        world_size: int,
        ulysses_mode: str,
        auto_pad: bool,
        expect_length_exchange: bool,
    ) -> list[int]:
        sp_config = SequenceParallelConfig(ulysses_degree=world_size, ring_degree=1)
        split_hook = self._make_split_hook(world_size, auto_pad=auto_pad)
        gather_hook = SequenceParallelGatherHook(
            SequenceParallelOutput(gather_dim=1, expected_dims=3),
            sp_config,
        )
        od_config = _make_od_config(world_size, ulysses_mode)

        shards: list[torch.Tensor] = []
        for rank in range(world_size):
            _patch_sp_rank(monkeypatch, world_size, rank)
            with set_forward_context(omni_diffusion_config=od_config):
                split_hook.pre_forward(nn.Identity())
                shards.append(split_hook.post_forward(nn.Identity(), full))

        call_counts: list[int] = []
        for rank in range(world_size):
            _patch_sp_rank(monkeypatch, world_size, rank)
            group = _FakeSPGroup(
                shards,
                dim=1,
                rank=rank,
                expect_length_exchange=expect_length_exchange,
            )
            monkeypatch.setattr(sp_sharding, "get_sp_group", lambda group=group: group)
            with set_forward_context(omni_diffusion_config=od_config):
                split_hook.pre_forward(nn.Identity())
                local_shard = split_hook.post_forward(nn.Identity(), full)
                gathered = gather_hook.post_forward(nn.Identity(), local_shard)
                assert torch.equal(gathered, full)
                ctx = get_forward_context()
                assert ctx._sp_shard_depth == 0
                assert ctx._sp_equal_pad_stack == []
                assert ctx._sp_padding_stack == []
                assert ctx._sp_plain_seq_len_stack == []
                assert ctx.sp_original_seq_len is None
                assert ctx.sp_padding_size == 0
            call_counts.append(group.calls)
        return call_counts

    def test_strict_mode_hook_uses_single_collective(self, monkeypatch):
        full = torch.arange(24.0).reshape(1, 8, 3)
        counts = self._run_hook_round_trip(
            monkeypatch,
            full=full,
            world_size=4,
            ulysses_mode="strict",
            auto_pad=False,
            expect_length_exchange=False,
        )
        assert counts == [1, 1, 1, 1]

    def test_auto_pad_hook_under_advanced_uaa_uses_single_collective(self, monkeypatch):
        full = torch.arange(15.0).reshape(1, 5, 3)
        counts = self._run_hook_round_trip(
            monkeypatch,
            full=full,
            world_size=4,
            ulysses_mode="advanced_uaa",
            auto_pad=True,
            expect_length_exchange=False,
        )
        assert counts == [1, 1, 1, 1]

    @pytest.mark.parametrize("seq_len", [5, 8])
    def test_plain_uaa_hook_uses_single_collective(self, monkeypatch, seq_len):
        full = torch.arange(seq_len * 3.0).reshape(1, seq_len, 3)
        counts = self._run_hook_round_trip(
            monkeypatch,
            full=full,
            world_size=4,
            ulysses_mode="advanced_uaa",
            auto_pad=False,
            expect_length_exchange=False,
        )
        assert counts == [1, 1, 1, 1]

    @pytest.mark.parametrize("other_len", [5, 7])
    def test_list_input_uses_known_length_only_when_unambiguous(self, monkeypatch, other_len):
        config = SequenceParallelConfig(ulysses_degree=2, ring_degree=1)
        spec = SequenceParallelInput(split_dim=1, expected_dims=3, auto_pad=False)
        split = SequenceParallelSplitHook({"input": [spec, spec]}, config)
        module = nn.Identity()
        split.initialize_hook(module)
        gather = SequenceParallelGatherHook(SequenceParallelOutput(gather_dim=1, expected_dims=3), config)
        full = torch.arange(15.0).reshape(1, 5, 3)
        other = torch.zeros(1, other_len, 3)
        shards = list(full.tensor_split(2, dim=1))
        exchange = other_len != full.size(1)
        for rank in range(2):
            _patch_sp_rank(monkeypatch, 2, rank)
            group = _FakeSPGroup(shards, dim=1, rank=rank, expect_length_exchange=exchange)
            monkeypatch.setattr(sp_sharding, "get_sp_group", lambda group=group: group)
            with set_forward_context(omni_diffusion_config=_make_od_config(2, "advanced_uaa")):
                args, _ = split.pre_forward(module, [full, other])
                assert torch.equal(gather.post_forward(module, args[0][0]), full)
                assert group.calls == (2 if exchange else 1)
                assert get_forward_context()._sp_plain_seq_len_stack == []

    @pytest.mark.parametrize("world_size", [2, 3, 4])
    @pytest.mark.parametrize("outer_auto_pad", [False, True])
    def test_nested_auto_pad_inside_outer_split_preserves_each_boundary(self, monkeypatch, world_size, outer_auto_pad):
        od_config = _make_od_config(world_size, "advanced_uaa")
        sp_config = SequenceParallelConfig(ulysses_degree=world_size, ring_degree=1)
        outer_split = self._make_split_hook(world_size, auto_pad=outer_auto_pad)
        inner_split = self._make_split_hook(world_size, auto_pad=True)
        gather_hook = SequenceParallelGatherHook(
            SequenceParallelOutput(gather_dim=1, expected_dims=3),
            sp_config,
        )

        outer_full = torch.arange(9.0).reshape(1, 9, 1)
        inner_full = torch.arange(5.0).reshape(1, 5, 1)

        outer_shards: list[torch.Tensor] = []
        inner_shards: list[torch.Tensor] = []
        for rank in range(world_size):
            _patch_sp_rank(monkeypatch, world_size, rank)
            with set_forward_context(omni_diffusion_config=od_config):
                outer_split.pre_forward(nn.Identity())
                outer_shards.append(outer_split.post_forward(nn.Identity(), outer_full))
                inner_split.pre_forward(nn.Identity())
                inner_shards.append(inner_split.post_forward(nn.Identity(), inner_full))

        for rank in range(world_size):
            _patch_sp_rank(monkeypatch, world_size, rank)
            with set_forward_context(omni_diffusion_config=od_config):
                ctx = get_forward_context()
                outer_split.pre_forward(nn.Identity())
                outer_local = outer_split.post_forward(nn.Identity(), outer_full)
                expected_outer_orig = 9 if (outer_auto_pad and 9 % world_size != 0) else None
                expected_outer_pad = (world_size - 9 % world_size) if expected_outer_orig is not None else 0
                assert ctx.sp_original_seq_len == expected_outer_orig
                assert ctx.sp_padding_size == expected_outer_pad

                inner_split.pre_forward(nn.Identity())
                inner_local = inner_split.post_forward(nn.Identity(), inner_full)
                assert ctx._sp_shard_depth == 2
                assert ctx._sp_equal_pad_stack == [outer_auto_pad, True]
                assert ctx.sp_original_seq_len == 5
                assert ctx.sp_padding_size == world_size - (5 % world_size)

                inner_group = _FakeSPGroup(inner_shards, dim=1, rank=rank, expect_length_exchange=False)
                monkeypatch.setattr(sp_sharding, "get_sp_group", lambda: inner_group)
                inner_gathered = gather_hook.post_forward(nn.Identity(), inner_local)
                assert torch.equal(inner_gathered, inner_full)
                assert inner_group.calls == 1
                assert ctx._sp_equal_pad_stack == [outer_auto_pad]
                assert ctx.sp_original_seq_len == expected_outer_orig
                assert ctx.sp_padding_size == expected_outer_pad

                outer_group = _FakeSPGroup(
                    outer_shards,
                    dim=1,
                    rank=rank,
                    expect_length_exchange=False,
                )
                monkeypatch.setattr(sp_sharding, "get_sp_group", lambda: outer_group)
                outer_gathered = gather_hook.post_forward(nn.Identity(), outer_local)
                assert torch.equal(outer_gathered, outer_full)
                assert outer_group.calls == 1
                assert ctx._sp_shard_depth == 0
                assert ctx._sp_equal_pad_stack == []
                assert ctx._sp_padding_stack == []
                assert ctx._sp_plain_seq_len_stack == []
                assert ctx.sp_original_seq_len is None
                assert ctx.sp_padding_size == 0
