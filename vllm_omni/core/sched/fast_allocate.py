# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Skip no-op decode allocations for full attention and uncached Mamba.

Only requests that already own all required slots and have no pending block
changes can reuse the manager's empty result. Admission, reclamation and
block-table updates stay with vLLM.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager

logger = init_logger(__name__)


def install_decode_allocate_fast_path(kv_cache_manager: KVCacheManager) -> bool:
    """Wrap ``kv_cache_manager.allocate_slots`` on this instance when the fast path is exact."""
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager

    coordinator = getattr(kv_cache_manager, "coordinator", None)
    managers = getattr(coordinator, "single_type_managers", None)
    if (
        getattr(kv_cache_manager, "enable_caching", True)
        or type(coordinator) is not KVCacheCoordinatorNoPrefixCache
        or not managers
        or "allocate_slots" in vars(kv_cache_manager)
    ):
        return False

    for manager in managers:
        if type(manager) not in (FullAttentionManager, MambaManager) or manager._partial_hit_reqs:
            return False
        if type(manager) is MambaManager and (
            manager.prefix_caching
            or manager.keep_decode_resume_state
            or manager.has_prefill_checkpoint_blocks
            or manager.num_speculative_blocks
        ):
            return False

    block_pool = kv_cache_manager.block_pool
    get_num_free_blocks = block_pool.get_num_free_blocks
    empty = kv_cache_manager.empty_kv_cache_blocks
    original = kv_cache_manager.allocate_slots
    try:
        orig_params = inspect.signature(original).parameters
    except (TypeError, ValueError):
        return False
    has_decode_step_tokens = "num_decode_step_tokens" in orig_params
    running = RequestStatus.RUNNING
    waiting = RequestStatus.WAITING
    group_specs = tuple(
        (
            group.block_size,
            type(group) is MambaManager,
            group.req_to_blocks,
            group._partial_hit_reqs,
            group._null_block,
        )
        for group in managers
    )

    def allocate_slots(
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        delay_cache_blocks=False,
        num_encoder_tokens=0,
        full_sequence_must_fit=False,
        reserved_blocks=0,
        has_scheduled_reqs=True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        num_decode_step_tokens: int = 0,
        **kwargs,
    ):
        status = request.status
        if (
            not kwargs
            and (has_decode_step_tokens or not num_decode_step_tokens)
            and num_new_tokens > 0
            and (status == running or status == waiting)
            and (new_computed_blocks is None or new_computed_blocks is empty)
            and not (num_new_computed_tokens or num_external_computed_tokens or num_encoder_tokens)
            and not delay_cache_blocks
            and reserved_blocks >= 0
        ):
            watermark = kv_cache_manager.watermark_blocks if has_scheduled_reqs and status == waiting else 0
            if get_num_free_blocks() >= reserved_blocks + watermark:
                req_id = request.request_id
                limit = kv_cache_manager.max_model_len
                computed = request.num_computed_tokens
                if computed > limit:
                    computed = limit
                need = computed + num_new_tokens + num_lookahead_tokens
                if need > limit:
                    need = limit
                if full_sequence_must_fit:
                    full_need = request.num_tokens + num_decode_step_tokens
                    if full_need > limit:
                        full_need = limit
                    if full_need > need:
                        need = full_need
                processed = computed - request.num_in_flight_tokens
                if processed < 0:
                    processed = 0
                for block_size, is_mamba, req_to_blocks, partial_hit_reqs, null_block in group_specs:
                    blocks = req_to_blocks.get(req_id)
                    if (
                        not blocks
                        or len(blocks) * block_size < need
                        or (partial_hit_reqs and req_id in partial_hit_reqs)
                    ):
                        break
                    if is_mamba and processed > block_size:
                        # vLLM walks backwards and stops at the first null block.
                        skipped = min((processed - 1) // block_size, len(blocks))
                        if blocks[skipped - 1] != null_block:
                            break
                else:
                    return empty
        if has_decode_step_tokens or num_decode_step_tokens:
            kwargs["num_decode_step_tokens"] = num_decode_step_tokens
        return original(
            request,
            num_new_tokens,
            num_new_computed_tokens=num_new_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_lookahead_tokens=num_lookahead_tokens,
            num_external_computed_tokens=num_external_computed_tokens,
            delay_cache_blocks=delay_cache_blocks,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=full_sequence_must_fit,
            reserved_blocks=reserved_blocks,
            has_scheduled_reqs=has_scheduled_reqs,
            skip_zeroing_group_ids=skip_zeroing_group_ids,
            **kwargs,
        )

    # A missing parameter would break every fallback, and reordered positional
    # arguments could silently change admission. Only the decode-step option varies.
    expected = dict(inspect.signature(allocate_slots).parameters)
    del expected["kwargs"]
    if not has_decode_step_tokens:
        del expected["num_decode_step_tokens"]
    if orig_params.keys() != expected.keys():
        return False
    positional = []
    for name, param in orig_params.items():
        if param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            positional.append(name)
        elif param.kind != inspect.Parameter.KEYWORD_ONLY:
            return False
    if len(positional) < 2 or positional != list(expected)[: len(positional)]:
        return False
    kv_cache_manager.allocate_slots = allocate_slots
    logger.info(
        "Decode allocate_slots %sfast path enabled (groups=%d, block_sizes=%s)",
        "multi-group " if len(managers) > 1 else "",
        len(managers),
        [group.block_size for group in managers],
    )
    return True
