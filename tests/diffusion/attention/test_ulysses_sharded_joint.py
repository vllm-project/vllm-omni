# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ulysses exchange for a sequence-sharded joint (prefill prefix).

When ``AttentionMetadata.joint_sharded`` is set, the joint q/k/v hold only this
rank's rows and take the same seq->head all-to-all as the target query; the
joint output then returns through the reverse exchange instead of an all-gather
over heads. The padding that made every rank's joint chunk equal is dropped
after the forward exchange and restored before the reverse one.

These tests simulate a two-rank Ulysses group in one process: the fake
all-to-all computes the mathematically correct permutation from the global
tensors, so the round trip pins the exchange contract (shapes, slice points,
padding placement) without an accelerator.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel import ulysses

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

WORLD = 2
HEADS = 4
HEAD_DIM = 8
TARGET_LEN = 3  # per rank
JOINT_VALID = 5  # real prefix rows, not divisible by WORLD
JOINT_CHUNK = 3  # ceil(JOINT_VALID / WORLD)
JOINT_PADDED = JOINT_CHUNK * WORLD


class _SimulatedGroup:
    """Two-rank Ulysses exchange over global q/k/v tensors."""

    def __init__(self, joint: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> None:
        self.joint = joint
        self.target = target
        self.rank = 0
        self.queue: list[str] = []

    def start(self, rank: int, phase: str) -> None:
        self.rank = rank
        self.queue = (
            ["joint_q", "joint_k", "joint_v", "target_q", "target_k", "target_v"]
            if phase == "forward"
            else ["target_out", "joint_out"]
        )

    def apply(self, x: torch.Tensor, scatter: int, gather: int) -> torch.Tensor:
        role = self.queue.pop(0)
        rank = self.rank
        heads_per_rank = HEADS // WORLD
        if (scatter, gather) == (2, 1):
            if role.startswith("joint"):
                full = self.joint[role[-1]]
                assert x.shape == (1, JOINT_CHUNK, HEADS, HEAD_DIM)
            else:
                full = self.target[role[-1]]
                assert x.shape == (1, TARGET_LEN, HEADS, HEAD_DIM)
            # (B, S_global, H/P, D): every rank sees the full sequence for its head slice.
            return full[:, :, rank * heads_per_rank : (rank + 1) * heads_per_rank].clone()
        assert (scatter, gather) == (1, 2)
        if role == "target_out":
            assert x.shape == (1, TARGET_LEN * WORLD, heads_per_rank, HEAD_DIM)
            return self.target["q"][:, rank * TARGET_LEN : (rank + 1) * TARGET_LEN].clone()
        assert role == "joint_out"
        # post_attention restores the equal chunk length before the reverse exchange.
        assert x.shape == (1, JOINT_PADDED, heads_per_rank, HEAD_DIM)
        return self.joint["q"][:, rank * JOINT_CHUNK : (rank + 1) * JOINT_CHUNK].clone()


def _globals() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    joint = {role: torch.randn(1, JOINT_PADDED, HEADS, HEAD_DIM) for role in ("q", "k", "v")}
    for tensor in joint.values():
        tensor[:, JOINT_VALID:] = 0.0  # the last rank's equal-chunk padding
    target = {role: torch.randn(1, TARGET_LEN * WORLD, HEADS, HEAD_DIM) for role in ("q", "k", "v")}
    return joint, target


def _strategy(ring_world_size: int = 1) -> ulysses.UlyssesParallelAttention:
    sp = SimpleNamespace(
        ulysses_group=object(),
        ulysses_world_size=WORLD,
        ring_world_size=ring_world_size,
        allgather_world_size=1,
        ulysses_rank=0,
    )
    return ulysses.UlyssesParallelAttention(sp, 2, 1, False)


@pytest.fixture
def simulated(monkeypatch):
    joint, target = _globals()
    sim = _SimulatedGroup(joint, target)
    monkeypatch.setattr(ulysses, "get_ulysses_mode", lambda default: "strict")
    monkeypatch.setattr(ulysses.dist, "get_world_size", lambda pg: WORLD)
    monkeypatch.setattr(
        ulysses.SeqAllToAll4D,
        "apply",
        lambda pg, x, scatter, gather, sync: sim.apply(x, scatter, gather),
    )
    return sim


def _local(global_tensor: torch.Tensor, rank: int, chunk: int) -> torch.Tensor:
    return global_tensor[:, rank * chunk : (rank + 1) * chunk].clone()


@pytest.mark.parametrize("rank", [0, 1], ids=["owner_of_real_rows", "owner_of_padding"])
def test_sharded_joint_round_trip_returns_this_ranks_rows(simulated, rank):
    strategy = _strategy()
    joint = {role: _local(tensor, rank, JOINT_CHUNK) for role, tensor in simulated.joint.items()}
    target = {role: _local(tensor, rank, TARGET_LEN) for role, tensor in simulated.target.items()}

    metadata = AttentionMetadata(
        joint_query=joint["q"],
        joint_key=joint["k"],
        joint_value=joint["v"],
        joint_strategy="front",
        joint_sharded=True,
        joint_valid_len=JOINT_VALID,
    )
    simulated.start(rank, "forward")
    query, key, value, metadata, ctx = strategy.pre_attention(target["q"], target["k"], target["v"], metadata)

    # Padding is stripped: attention sees exactly [valid joint rows | target rows].
    assert (
        query.shape
        == key.shape
        == value.shape
        == (
            1,
            JOINT_VALID + TARGET_LEN * WORLD,
            HEADS // WORLD,
            HEAD_DIM,
        )
    )
    assert ctx.joint_sharded is True
    assert ctx.joint_len == JOINT_VALID
    assert ctx.joint_valid_len == JOINT_VALID
    assert ctx.joint_padded_len == JOINT_PADDED

    simulated.start(rank, "reverse")
    output = strategy.post_attention(query, ctx)

    # Identity attention: the exchange round trip must return this rank's own rows.
    expected = torch.cat([joint["q"], target["q"]], dim=1)
    torch.testing.assert_close(output, expected)


def test_sharded_joint_rejects_topologies_without_a_reverse_exchange(simulated):
    strategy = _strategy(ring_world_size=2)
    joint = {role: _local(tensor, 0, JOINT_CHUNK) for role, tensor in simulated.joint.items()}
    metadata = AttentionMetadata(
        joint_query=joint["q"],
        joint_key=joint["k"],
        joint_value=joint["v"],
        joint_sharded=True,
        joint_valid_len=JOINT_VALID,
    )
    simulated.start(0, "forward")
    with pytest.raises(NotImplementedError, match="strict"):
        strategy.pre_attention(joint["q"], joint["k"], joint["v"], metadata)
