# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gloo parity between native single-rank MoE and cross-card expert shards.

Four ranks shard one head group's expert weights by position (the cut crosses
head boundaries), rebuild the unsharded weights with a real allgather, and
exchange tokens by row. Each rank's output must match the single-rank oracle's
slice for its tokens within atol=1e-6.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm_omni.diffusion.models.magi2.layers.native.mh_moe as mh_moe_module
from vllm_omni.diffusion.distributed import mh_moe_head_groups as mhg
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
)
from vllm_omni.platforms import current_omni_platform

_WORLD_SIZE = 4
_NUM_MOE_HEADS = 4
_EXPERTS_PER_HEAD = 3  # unsharded rows 6, rows per card 3: the cut crosses head 1.
_HEAD_DIM = 3
_EXPERT_DIM = 5
_TOKENS = 8

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


class _FakeStream:
    def wait_stream(self, other: object) -> None:
        pass

    def wait_event(self, event: object) -> None:
        pass


class _FakeEvent:
    def record(self, stream: object) -> None:
        pass


class _FakeStreamContext:
    def __init__(self, stream: object) -> None:
        self.stream = stream

    def __enter__(self) -> object:
        return self.stream

    def __exit__(self, *exc: object) -> None:
        return None


def _patched_platform(stack: ExitStack) -> None:
    stack.enter_context(patch.object(current_omni_platform, "Stream", _FakeStream))
    stack.enter_context(patch.object(current_omni_platform, "Event", _FakeEvent))
    stack.enter_context(patch.object(current_omni_platform, "current_stream", _FakeStream))
    stack.enter_context(patch.object(current_omni_platform, "stream", _FakeStreamContext))


def _config() -> Magi2MultiHeadMoEConfig:
    return Magi2MultiHeadMoEConfig(
        hidden_size=_NUM_MOE_HEADS * _HEAD_DIM,
        num_heads=_NUM_MOE_HEADS,
        num_experts=_EXPERTS_PER_HEAD,
        top_k=2,
        expert_intermediate_size=_EXPERT_DIM,
        params_dtype=torch.float32,
    )


def _fill_weights(module: Magi2MultiHeadMoE, generator: torch.Generator) -> None:
    with torch.no_grad():
        for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
            parameter = mhg._resolve_parameter(module, name)
            flat = parameter.data.view(-1)
            flat.copy_(torch.randn(flat.numel(), generator=generator) * 0.05)
        module.router.expert_bias.zero_()
        module.router.expert_bias_ema.zero_()


class _Block(torch.nn.Module):
    def __init__(self, moe: Magi2MultiHeadMoE) -> None:
        super().__init__()
        self.moe = moe

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.moe(hidden_states)


class _Model(torch.nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(self, moe: Magi2MultiHeadMoE) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(moe)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


def _distributed_worker(rank: int, rendezvous: str, sp_group_ranks: list[int] | None) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=_WORLD_SIZE)
    try:
        generator = torch.Generator(device="cpu").manual_seed(71)
        singleton = mhg.MoEParallelGroup(group=None, world_size=1, rank=0)
        with ExitStack() as stack:
            # The oracle uses the plain native module; the cross-card module
            # reads its grid rank from the head-group processes context.
            stack.enter_context(patch.object(mh_moe_module, "get_magi2_ep_group", return_value=singleton))
            _patched_platform(stack)

            with torch.no_grad():
                oracle = Magi2MultiHeadMoE(_config())
                _fill_weights(oracle, generator)
                inputs = torch.randn(_TOKENS, _NUM_MOE_HEADS * _HEAD_DIM, generator=generator) * 0.2
                expected = oracle(inputs)

                layout = mhg.resolve_layout(_NUM_MOE_HEADS, _EXPERTS_PER_HEAD, _WORLD_SIZE, 2)
                assert layout.experts_per_card == 3
                processes = mhg.create_head_group_processes(layout, sp_group_ranks)
                mhg._head_group_processes = processes
                # Set the module-level deployment state so the MoE constructor
                # reads it directly (same pattern as parallel_state._TP / _SP).
                exchange_rank = dist.get_rank(processes.exchange_group)
                exchange_moe_group = mhg.MoEParallelGroup(
                    group=processes.exchange_group,
                    world_size=layout.head_group_size,
                    rank=exchange_rank,
                )
                mhg.set_head_group_context(layout, exchange_moe_group)
                scheduler = mhg.GatherScheduler(layout, processes)
                moe = Magi2MultiHeadMoE(_config())
                model = _Model(moe)
                scheduler.install(model)
                # Each rank stores its position slice of the oracle weights.
                start, end = moe.expert_range
                for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
                    source = mhg._resolve_parameter(oracle, name).data
                    mhg._resolve_parameter(moe, name).data.copy_(source[start:end])

                tokens_per_rank = _TOKENS // _WORLD_SIZE
                local = inputs[rank * tokens_per_rank : (rank + 1) * tokens_per_rank]
                output = model(local)
                # Not bit-exact: the oracle batches all four heads into one
                # einsum while each group batches two, so BLAS may accumulate
                # in a different order (observed ~2e-10 on float32).
                assert torch.allclose(
                    output,
                    expected[rank * tokens_per_rank : (rank + 1) * tokens_per_rank],
                    atol=1e-6,
                    rtol=0.0,
                )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
@pytest.mark.parametrize("sp_group_ranks", [None, [0, 1, 2, 3]])
def test_cross_card_experts_match_single_rank_oracle(sp_group_ranks: list[int] | None) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        rendezvous = f"file://{os.path.join(temp_dir, 'gloo-rendezvous')}"
        mp.spawn(_distributed_worker, args=(rendezvous, sp_group_ranks), nprocs=_WORLD_SIZE, join=True)


def _unordered_ranks_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=_WORLD_SIZE)
    try:
        layout = mhg.resolve_layout(_NUM_MOE_HEADS, _EXPERTS_PER_HEAD, _WORLD_SIZE, 2)
        with pytest.raises(ValueError, match="ascending order"):
            mhg.create_head_group_processes(layout, [1, 0, 3, 2])
    finally:
        dist.destroy_process_group()


def test_cross_card_experts_reject_unordered_sp_group_ranks() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        rendezvous = f"file://{os.path.join(temp_dir, 'gloo-rendezvous-unordered')}"
        mp.spawn(_unordered_ranks_worker, args=(rendezvous,), nprocs=_WORLD_SIZE, join=True)
