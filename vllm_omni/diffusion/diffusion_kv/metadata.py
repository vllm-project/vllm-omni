# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Scheduler-to-Worker allocation payloads for diffusion KV.

Like native vLLM's SchedulerOutput DTOs, these classes carry trusted internal
Scheduler results. Cache geometry and block-table validation stay with the
native cache builders and Worker installation path.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DiffusionKVContextMetadata:
    """Request-scoped Worker allocation for an independent K/V context.

    ``context_id`` identifies this allocation within the enclosing
    :class:`DiffusionKVMetadata`.
    """

    context_id: str
    cache_role: str
    num_tokens: int
    block_ids: tuple[list[int], ...]


@dataclass
class DiffusionKVSequenceMetadata:
    """Worker allocation for one Scheduler-owned diffusion sequence.

    ``context_ids`` reference request-scoped context allocations from the
    enclosing :class:`DiffusionKVMetadata`.
    """

    sequence_id: int
    prefix_len: int
    target_len: int
    seq_len: int
    block_ids: tuple[list[int], ...]
    cached_prefix_len: int = 0
    context_ids: tuple[str, ...] = ()
    num_computed_tokens: int = 0


@dataclass
class DiffusionKVMetadata:
    """Scheduler allocation sent with a newly scheduled public request.

    Independent contexts live once at request scope so multiple sequences can
    reference the same allocation.
    """

    request_id: str
    allocation_generation: int
    sequences: tuple[DiffusionKVSequenceMetadata, ...]
    contexts: tuple[DiffusionKVContextMetadata, ...] = ()
    owner_id: str | None = None
    retained_block_ids: tuple[int, ...] = ()
    retiring_owner: str | None = None


@dataclass(frozen=True)
class DiffusionKVBatchMetadata:
    """One dispatch. Shared rows travel with their request in DP envelopes."""

    shared: dict[str, DiffusionKVMetadata] = field(default_factory=dict)
    by_rank: tuple[dict[str, DiffusionKVMetadata], ...] = ()

    def for_rank(self, rank: int) -> dict[str, DiffusionKVMetadata]:
        if self.by_rank:
            if self.shared:
                raise ValueError("Ambiguous shared and rank-local KV metadata")
            if not 0 <= rank < len(self.by_rank):
                raise ValueError(f"Missing KV metadata for rank {rank}")
            return self.by_rank[rank]
        return self.shared


@dataclass(frozen=True)
class DiffusionKVCommit:
    """Rank-local pages still referenced after the Worker has drained a dispatch."""

    request_id: str
    allocation_generation: int
    owner_id: str
    block_ids: tuple[int, ...]
    admitted: bool = True
    keep_owner: bool = False
