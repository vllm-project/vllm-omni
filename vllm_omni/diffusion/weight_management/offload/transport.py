# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Submit Unit copies into prepared ring positions and publish readiness."""

from .plan import Transport
from .transfer import UnitTransfer


def load_unit(transfer: UnitTransfer, unit_id: str, position: int, *, wait_done: bool) -> None:
    """Fill one fixed position after its previous compute, then record ready.

    Rank-local copies use the prepared copy stream. AllGather uses alternating
    shard inputs and ordered assembly on its separate prepared stream.
    Native copy errors propagate; the runtime owns exceptional stream recovery.
    """
    unit = transfer.record(unit_id).unit
    if unit.transport is Transport.ALLGATHER:
        transfer.gather_into(unit_id, position, wait_done=wait_done)
        return
    resources = transfer.ring(unit.transport)
    assert resources.buffer is not None and resources.copy_stream is not None
    if wait_done:
        if transfer.shard_slots:
            resources.done[position].synchronize()
        else:
            resources.copy_stream.wait_event(resources.done[position])
    start = 0 if position == 0 else resources.buffer.numel() - unit.device_bytes
    transfer.copy_into(unit_id, resources.buffer.narrow(0, start, unit.device_bytes), stream=resources.copy_stream)
    resources.ready[position].record(resources.copy_stream)
