# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-position Transport rings with actual-order successor learning."""

from functools import partial

from vllm_omni.platforms import current_omni_platform

from ..errors import RuntimeFault
from .plan import PlacementPlan, Transport
from .transfer import UnitTransfer, complete
from .transport import load_unit


class BlockRing:
    """Schedule two end-packed positions without owning physical allocations."""

    def __init__(self, plan: PlacementPlan, transport: Transport, transfer: UnitTransfer) -> None:
        """Snapshot successor predictions and reference the transaction's fixed resources."""
        self._plan = plan
        self._transport = transport
        self._transfer = transfer
        self._resources = transfer.ring(transport)
        self._successors = dict(plan.rings[transport].successors)
        self._residents: list[str | None] = [None, None]
        self._done = [False, False]
        self._previous: str | None = None
        self._previous_position: int | None = None

    def position(self, unit_id: str) -> int | None:
        """Return a resident Unit's position, including an unbound prefetched Unit."""
        return next((index for index, resident in enumerate(self._residents) if resident == unit_id), None)

    def _load(self, unit_id: str, position: int) -> None:
        """Detach displaced aliases before submitting a copy protected by compute-done."""
        displaced = self._residents[position]
        if displaced is not None:
            self._transfer.detach(displaced)
        self._residents[position] = None
        load_unit(self._transfer, unit_id, position, wait_done=self._done[position])
        self._done[position] = False
        self._residents[position] = unit_id

    def at_boundary(self) -> bool:
        """All peers restart after a terminal block, even if only one uses a VAE."""
        return self._previous is None or self._successors[self._previous] is None

    def enter(self, unit_id: str) -> None:
        """Wait for actual Unit bytes, bind its prepared views, and prefetch its successor.

        A miss occupies the side opposite the preceding Unit. The caller rejects
        nested streaming Units and drains/clears this ring if submission fails.
        """
        if self._transport is Transport.ALLGATHER and self._previous is not None and self.at_boundary():
            self.clear(keep_done=True)
        position = self.position(unit_id)
        if position is None:
            position = 0 if self._previous_position is None else 1 - self._previous_position
            self._load(unit_id, position)
        events = self._resources.done if self._done[position] else self._resources.ready
        current_omni_platform.current_stream().wait_event(events[position])
        self._transfer.activate(unit_id, self._transfer.record(unit_id).positions[position])
        previous = self._previous
        if previous is not None and previous != unit_id:
            if (
                self._transport is Transport.RANK_LOCAL
                or self._plan.units[previous].component == self._plan.units[unit_id].component
            ):
                self._successors[previous] = unit_id
        self._previous, self._previous_position = unit_id, position
        successor = self._successors[unit_id]
        if (
            successor is not None
            and self.position(successor) is None
            and (
                self._transport is Transport.RANK_LOCAL
                or self._plan.units[successor].component == self._plan.units[unit_id].component
            )
        ):
            self._load(successor, 1 - position)

    def exit(self, unit_id: str) -> None:
        """Publish compute completion after the outermost owner of this Unit returns."""
        position = self.position(unit_id)
        if position is None:
            raise RuntimeFault("active streaming Unit is no longer resident", where=unit_id)
        self._resources.done[position].record(current_omni_platform.current_stream())
        self._done[position] = True

    def clear(self, *, keep_done: bool = False) -> None:
        """Detach aliases before the next head write, which can overlap the previous tail."""
        try:
            complete(partial(self._transfer.detach, key) for key in self._residents if key is not None)
            if keep_done and self._done[1]:
                stream = self._transfer.assembly_stream
                assert stream is not None
                stream.wait_event(self._resources.done[1])
                self._done[1] = False
        finally:
            self._residents[:] = [None, None]
            if not keep_done:
                self._done[:] = [False, False]
            self._previous = None
            self._previous_position = None
