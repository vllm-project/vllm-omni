# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-owned admission and write tracking for local prefix caching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler


class SchedulerPrefixPolicy(Protocol):
    def prepare_lookup(self, scheduler: OmniARScheduler, request: Request) -> None:
        """Prepare cache keys and limits for a new request."""
        ...

    def lookup_limit(self, scheduler: OmniARScheduler, request: Request, bound: int | None) -> int:
        """Bound a local lookup, including retries before admission."""
        ...

    def validate_lookup(
        self, scheduler: OmniARScheduler, request: Request, result: tuple[KVCacheBlocks, int, int, bool]
    ) -> int:
        """Accept the hit and attach its evidence, or return a strictly shorter lookup bound."""
        ...

    def book(self, scheduler: OmniARScheduler, step: SchedulerOutput) -> None:
        """Track writes after the scheduler books the final token counts."""
        ...

    def confirm(self, req_id: str) -> None:
        """Confirm the next successful worker result in scheduling order."""
        ...

    def discard(self, scheduler: OmniARScheduler, req_id: str) -> None:
        """Invalidate outstanding writes before the request releases its blocks."""
        ...
