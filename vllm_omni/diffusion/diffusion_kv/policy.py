# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, TypeAlias, cast

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request

from vllm_omni.core.sched.utils import free_kv_blocks_in_physical_order
from vllm_omni.diffusion.diffusion_kv.lifecycle import KVCacheLifecycle
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest

if TYPE_CHECKING:
    from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVCacheManager
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

DiffusionKVHistory: TypeAlias = KVCacheLifecycle[str]
BlockTable: TypeAlias = tuple[list[int], ...]


class DiffusionKVAdmissionError(ValueError):
    """A request-specific KV admission failure safe to return to the caller."""


class DiffusionKVPolicy(ABC):
    """Scheduler dispatch and completion over one native block pool."""

    is_streaming = False

    @abstractmethod
    def schedule(self, manager: DiffusionKVCacheManager, output: DiffusionSchedulerOutput) -> None: ...

    @abstractmethod
    def update(
        self,
        manager: DiffusionKVCacheManager,
        output: DiffusionSchedulerOutput,
        results: BaseRunnerOutput,
        completed: Iterable[str],
    ) -> None: ...

    @abstractmethod
    def release_history(self, manager: DiffusionKVCacheManager, owner: str) -> None: ...

    def allocate(
        self,
        cache: KVCacheManager,
        owner: DiffusionKVRequest,
        computed_blocks: KVCacheBlocks,
        cached_tokens: int,
    ) -> bool:
        blocks = cache.allocate_slots(
            cast(Request, owner),
            num_new_tokens=owner.seq_len - cached_tokens,
            num_new_computed_tokens=cached_tokens,
            new_computed_blocks=computed_blocks,
            delay_cache_blocks=True,
            full_sequence_must_fit=True,
        )
        return blocks is not None

    def block_ids(self, cache: KVCacheManager, owner: DiffusionKVRequest) -> BlockTable:
        return cache.get_block_ids(owner.request_id)

    def reserve_blocks(self, cache: KVCacheManager, count: int) -> list[KVCacheBlock]:
        """Reserve a span with no prefix or sequence lifetime."""
        if not 0 <= count <= cache.block_pool.get_num_free_blocks():
            raise DiffusionKVAdmissionError(f"Insufficient KV pages for a reservation of {count} blocks")
        return cache.block_pool.get_new_blocks(count) if count else []

    def retain_blocks(self, cache: KVCacheManager, blocks: Sequence[KVCacheBlock]) -> None:
        cache.block_pool.touch(blocks)

    def release_blocks(self, cache: KVCacheManager, blocks: Iterable[KVCacheBlock]) -> None:
        cache.block_pool.free_blocks(blocks)

    def release(self, cache: KVCacheManager, owner: DiffusionKVRequest) -> None:
        free_kv_blocks_in_physical_order(cache, cast(Request, owner))
        owner.num_computed_tokens = 0
        owner.shared_prefix_boundary = 0


class MoTKVPolicy(DiffusionKVPolicy):
    """Dispatch pre-admitted CFG rows and publish successful prefixes."""

    def schedule(self, manager: DiffusionKVCacheManager, output: DiffusionSchedulerOutput) -> None:
        for item in output.scheduled_new_reqs:
            item.diffusion_kv_metadata = manager.get_metadata(item.request_id)

    def update(
        self,
        manager: DiffusionKVCacheManager,
        output: DiffusionSchedulerOutput,
        results: BaseRunnerOutput,
        completed: Iterable[str],
    ) -> None:
        for request_id in completed:
            manager.finish_request(request_id)

    def release_history(self, manager: DiffusionKVCacheManager, owner: str) -> None:
        manager.free_request(owner)
