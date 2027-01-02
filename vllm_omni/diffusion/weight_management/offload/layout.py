# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure device padding and ring estimates using the host's canonical flattening."""

from collections.abc import Mapping, Sequence

from ..components import TensorDecl
from .plan import ComponentPlacement, RingPlan, Transport, Trigger, Unit

ENCODERS = frozenset({"text_encoder", "image_encoder", "audio_encoder"})


def service_use_bytes(units: Mapping[str, Unit], components: Mapping[str, ComponentPlacement]) -> int:
    """Bound use-triggered residency at both initial and final admission."""
    sizes = dict.fromkeys(components, 0)
    for unit in units.values():
        if unit.trigger is Trigger.USE:
            sizes[unit.component] += unit.device_bytes
    dit = max((size for name, size in sizes.items() if components[name].role == "dit"), default=0)
    vae = max((size for name, size in sizes.items() if components[name].role == "vae"), default=0)
    encoders = sum(size for name, size in sizes.items() if components[name].role in ENCODERS)
    return max(dit, encoders + vae)


def shard_layout(tensors: Sequence[TensorDecl], group_size: int) -> tuple[int, int]:
    """Return aligned assembled and one-slot bytes for canonical tensor extents."""
    from ..host.layout import flatten_shard_unit

    flat = flatten_shard_unit(tensors, group_size)
    return (
        sum((group.padded_bytes + 255) // 256 * 256 for group in flat.groups),
        sum((group.segment_bytes + 255) // 256 * 256 for group in flat.groups),
    )


def plan_rings(units: Mapping[str, Unit], shard_bytes: Mapping[str, int]) -> dict[Transport, RingPlan]:
    """Size each present streaming Transport for its largest two Units and successors."""
    rings = {}
    for transport in Transport:
        members = [unit for unit in units.values() if unit.trigger is Trigger.RING and unit.transport is transport]
        if not members:
            continue
        successors: dict[str, str | None] = {}
        for component in dict.fromkeys(unit.component for unit in members):
            sequence = [unit.unit_id for unit in members if unit.component == component]
            last = sequence[0] if transport is Transport.RANK_LOCAL else None
            successors.update(zip(sequence, [*sequence[1:], last]))
        rings[transport] = RingPlan(
            transport,
            sum(sorted((unit.device_bytes for unit in members), reverse=True)[:2]),
            tuple(unit.unit_id for unit in members),
            successors,
            max((shard_bytes.get(unit.unit_id, 0) for unit in members), default=0),
        )
    return rings
