# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pure-Python startup validation for MAGI-2 MHMoE HEAD parallelism (T4).

The parameter ``mhmoe_head_parallel_size`` is defined by vllm-omni only and
does not overlap with the existing TP/SP/DP parallel knobs.  MindIE-SD never
reads it: the NPU adapter converts the validated value into
``mindiesd.MHMoEParallelConfig(head_groups=G, ...)``.

``None`` and ``1`` mean "HEAD parallelism disabled" and keep the original
EP path unchanged.  An explicit value ``G > 1`` must satisfy the P x G grid
and keep the per-call flattened expert groups inside the Ascend
grouped-matmul cap of 1024: ``(num_heads / G) * num_experts <= 1024``.
"""

from __future__ import annotations

from typing import Any

MAX_GROUPED_MATMUL_EXPERTS = 1024


def legal_head_groups(num_heads: int, num_experts: int, world_size: int) -> tuple[int, ...]:
    """Return every ``G`` satisfying H % G == 0, W % G == 0 and ((H/G)*E) % (W/G) == 0."""

    if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads < 1:
        raise ValueError(f"num_heads must be an integer >= 1, got {num_heads!r}")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
        raise ValueError(f"num_experts must be an integer >= 1, got {num_experts!r}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"world_size must be an integer >= 1, got {world_size!r}")
    valid: list[int] = []
    for head_groups in range(1, world_size + 1):
        if world_size % head_groups:
            continue
        if num_heads % head_groups:
            continue
        position_size = world_size // head_groups
        if ((num_heads // head_groups) * num_experts) % position_size:
            continue
        valid.append(head_groups)
    return tuple(valid)


def legal_head_parallel_values(num_heads: int, num_experts: int, world_size: int) -> tuple[int, ...]:
    """Return legal ``mhmoe_head_parallel_size`` values, including ``1`` (disabled).

    Values above one must pass the P x G grid and keep
    ``(num_heads / G) * num_experts`` within the 1024-group Ascend
    grouped-matmul per-call limit.
    """

    legal = legal_head_groups(num_heads, num_experts, world_size)
    return tuple(
        head_groups
        for head_groups in legal
        if head_groups == 1 or (num_heads // head_groups) * num_experts <= MAX_GROUPED_MATMUL_EXPERTS
    )


def validate_mhmoe_head_parallel_size(
    value: Any,
    *,
    num_heads: int,
    num_experts: int,
    world_size: int,
) -> int:
    """Validate ``mhmoe_head_parallel_size`` and return ``G``.

    ``None`` and ``1`` select ``1`` (HEAD parallelism disabled; original EP
    path).  Any non-integer, value below one, value violating the grid
    constraints or an explicit ``G > 1`` whose local flattened expert count
    exceeds the 1024-group Ascend grouped-matmul limit raises a startup
    ``ValueError`` that lists every legal value for the current topology.
    """

    grid_legal = legal_head_groups(num_heads, num_experts, world_size)
    legal = legal_head_parallel_values(num_heads, num_experts, world_size)
    if value is None:
        value = 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "mhmoe_head_parallel_size must be an integer >= 1 satisfying "
            "num_heads % G == 0, world_size % G == 0, "
            "((num_heads / G) * num_experts) % (world_size / G) == 0 and "
            f"(num_heads / G) * num_experts <= {MAX_GROUPED_MATMUL_EXPERTS} (G > 1); "
            f"legal values for num_heads={num_heads}, num_experts={num_experts}, "
            f"world_size={world_size}: {list(legal)} (1 disables HEAD parallel); got {value!r}"
        )
    if value < 1 or value not in grid_legal:
        raise ValueError(
            f"mhmoe_head_parallel_size={value} is invalid for num_heads={num_heads}, "
            f"num_experts={num_experts}, world_size={world_size}; requires G >= 1, "
            "num_heads % G == 0, world_size % G == 0 and "
            "((num_heads / G) * num_experts) % (world_size / G) == 0; "
            f"legal values: {list(legal)} (1 disables HEAD parallel)"
        )
    if value > 1:
        local_experts = (num_heads // value) * num_experts
        if local_experts > MAX_GROUPED_MATMUL_EXPERTS:
            raise ValueError(
                f"mhmoe_head_parallel_size={value} gives {num_heads // value} heads x "
                f"{num_experts} experts = {local_experts} local expert groups, exceeding "
                f"the Ascend grouped-matmul limit of {MAX_GROUPED_MATMUL_EXPERTS} groups per call; "
                f"legal values for num_heads={num_heads}, num_experts={num_experts}, "
                f"world_size={world_size}: {list(legal)} (1 disables HEAD parallel)"
            )
    return value


def validate_head_parallel_sequence_parallelism(
    head_parallel_size: int,
    *,
    sp_size: int,
    world_size: int,
) -> None:
    """Reject HEAD parallel when sequence parallelism does not span the world."""

    if head_parallel_size > 1 and sp_size != world_size:
        raise ValueError(
            "mhmoe_head_parallel_size > 1 requires sequence parallelism over the whole world "
            f"(SP == world_size); got mhmoe_head_parallel_size={head_parallel_size}, "
            f"SP={sp_size}, world_size={world_size}"
        )


__all__ = [
    "MAX_GROUPED_MATMUL_EXPERTS",
    "legal_head_groups",
    "legal_head_parallel_values",
    "validate_mhmoe_head_parallel_size",
    "validate_head_parallel_sequence_parallelism",
]
