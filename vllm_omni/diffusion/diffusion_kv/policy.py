# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request

from vllm_omni.core.sched.utils import free_kv_blocks_in_physical_order
from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest

if TYPE_CHECKING:
    from vllm_omni.diffusion.diffusion_kv.manager import DiffusionKVCacheManager
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput


class DiffusionKVPolicy(ABC):
    """Scheduler lifecycle and shared operations on the manager's native block pool."""

    @abstractmethod
    def schedule(self, manager: DiffusionKVCacheManager, output: DiffusionSchedulerOutput) -> None: ...

    @abstractmethod
    def update(self, cache: KVCacheManager, requests: Sequence[DiffusionKVRequest]) -> None: ...

    @abstractmethod
    def release_history(self, cache: KVCacheManager, requests: Sequence[DiffusionKVRequest]) -> None: ...

    def allocate(
        self,
        cache: KVCacheManager,
        request: DiffusionKVRequest,
        computed_blocks: KVCacheBlocks,
        cached_tokens: int,
    ) -> bool:
        blocks = cache.allocate_slots(
            cast(Request, request),
            num_new_tokens=request.seq_len - cached_tokens,
            num_new_computed_tokens=cached_tokens,
            new_computed_blocks=computed_blocks,
            delay_cache_blocks=True,
            full_sequence_must_fit=True,
        )
        return blocks is not None

    def block_ids(self, cache: KVCacheManager, request: DiffusionKVRequest) -> tuple[list[int], ...]:
        return cache.get_block_ids(request.request_id)

    def retain_blocks(self, cache: KVCacheManager, blocks: Sequence[KVCacheBlock]) -> None:
        cache.block_pool.touch(blocks)

    def release_blocks(self, cache: KVCacheManager, blocks: Iterable[KVCacheBlock]) -> None:
        cache.block_pool.free_blocks(blocks)

    def release(self, cache: KVCacheManager, request: DiffusionKVRequest) -> None:
        free_kv_blocks_in_physical_order(cache, cast(Request, request))
        request.num_computed_tokens = 0
        request.shared_prefix_boundary = 0


class MoTKVPolicy(DiffusionKVPolicy):
    """Dispatch pre-admitted CFG rows and publish their stable prefixes on success."""

    def schedule(self, manager: DiffusionKVCacheManager, output: DiffusionSchedulerOutput) -> None:
        for item in output.scheduled_new_reqs:
            item.diffusion_kv_metadata = manager.get_metadata(item.request_id)

    def update(self, cache: KVCacheManager, requests: Sequence[DiffusionKVRequest]) -> None:
        block_size = cache.block_pool.hash_block_size
        for request in requests:
            full_blocks = min(request.prefix_len // block_size, len(request.block_hashes))
            if full_blocks:
                cache.cache_blocks(cast(Request, request), full_blocks * block_size)

    def release_history(self, cache: KVCacheManager, requests: Sequence[DiffusionKVRequest]) -> None:
        for request in reversed(requests):
            self.release(cache, request)
