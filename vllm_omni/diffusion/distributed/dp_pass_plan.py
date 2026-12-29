# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pass-plan agreement for coupled diffusion data-parallel engines."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

import torch
from torch.distributed import ProcessGroup


@dataclass(frozen=True, slots=True)
class DenoiserPass:
    """A rank's pass over a half-open range of blocks in the shared denoiser."""

    start_block: int
    end_block: int
    num_tokens: int

    def __post_init__(self) -> None:
        if not 0 <= self.start_block < self.end_block:
            raise ValueError("A denoiser pass must cover a nonempty, nonnegative block range")
        if self.num_tokens < 0:
            raise ValueError("A denoiser pass cannot have a negative token count")


@dataclass(frozen=True, slots=True)
class PassSlot:
    """A pass position shared by all ranks, with metadata in group rank order."""

    block_ranges: tuple[tuple[int, int], ...]
    rank_passes: tuple[DenoiserPass | None, ...]

    def token_counts_at(self, block: int) -> tuple[int, ...]:
        """Return the collective token counts for a block in group rank order.

        Zero represents both dummy participation and a real pass with zero
        tokens. Use the entry in rank_passes and its block range to determine
        whether a rank owns the pass at this block.
        """
        return tuple(
            p.num_tokens if p is not None and p.start_block <= block < p.end_block else 0 for p in self.rank_passes
        )


def build_pass_plan(rank_plans: Sequence[Sequence[DenoiserPass]]) -> tuple[PassSlot, ...]:
    """Align each rank's kth pass with slot k and take the union of its blocks.

    Each rank supplies passes in execution order. Ranks can cover different
    blocks in the same slot. Each rank runs its own blocks in the shared
    block order and joins the remaining blocks' collectives with zero tokens.
    The block numbers must refer to the same denoiser on every rank.
    """
    slots = []
    for rank_passes in zip_longest(*rank_plans):
        ranges: list[tuple[int, int]] = []
        for start, end in sorted((p.start_block, p.end_block) for p in rank_passes if p is not None):
            if ranges and start <= ranges[-1][1]:
                previous_start, previous_end = ranges[-1]
                ranges[-1] = (previous_start, max(previous_end, end))
            else:
                ranges.append((start, end))
        slots.append(PassSlot(tuple(ranges), rank_passes))
    return tuple(slots)


def agree_pass_plan(local_plan: Sequence[DenoiserPass], group: ProcessGroup) -> tuple[PassSlot, ...]:
    """Exchange per-step metadata on the engines' CPU group.

    All group members must call this for the same step, passing an empty plan
    on idle ranks. Exchange lengths before the padded payload so Gloo can
    gather equal-size CPU tensors even when ranks have different pass counts.
    Group methods also work with a stateless group and no default process group.
    """
    world_size = group.size()
    if world_size == 1:
        return build_pass_plan((local_plan,))

    local_count = torch.tensor([len(local_plan)], dtype=torch.int64, device="cpu")
    counts = [torch.empty_like(local_count) for _ in range(world_size)]
    group.allgather([counts], [local_count]).wait()
    pass_counts = [int(count.item()) for count in counts]
    max_passes = max(pass_counts)
    if max_passes == 0:
        return ()

    payload = torch.zeros((max_passes, 3), dtype=torch.int64, device="cpu")
    if local_plan:
        payload[: len(local_plan)] = torch.tensor(
            [(p.start_block, p.end_block, p.num_tokens) for p in local_plan], dtype=torch.int64, device="cpu"
        )

    gathered = [torch.empty_like(payload) for _ in pass_counts]
    group.allgather([gathered], [payload]).wait()
    return build_pass_plan(
        [tuple(DenoiserPass(*row) for row in data[:count].tolist()) for data, count in zip(gathered, pass_counts)]
    )
