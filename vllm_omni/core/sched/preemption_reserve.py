# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reserve KV capacity on stages that cannot replay a preempted request.

``install_preemption_reserve`` adds the outstanding demand tracked by
``PreemptionReserve`` to the allocator's existing admission check. Growth
estimates are best effort. Resumable sessions are exempt until terminal
cleanup, even if the input ends while the request is still running.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

logger = init_logger(__name__)

_NORMAL_FINISH = (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
_LOG_INTERVAL_S = 30.0


class _Admission(NamedTuple):
    request: Request
    prompt_tokens: int
    growth_floor: int


class PreemptionReserve:
    """Track outstanding KV demand for one stage.

    Each request keeps its initial growth estimate as a floor so the first
    short completion cannot give away capacity reserved for running requests.
    Read the manager's block lists because computed token counts lag allocations
    made earlier in the step. Cache one sum per step, add new admissions to it,
    and invalidate it on repeat allocations and frees.
    """

    def __init__(
        self,
        block_size: int,
        max_model_len: int,
        req_to_blocks: dict[str, list[KVCacheBlock]],
        scheduler_reserved: Callable[[Request], int],
        decode_headroom: int = 0,
    ):
        self.block_size = block_size
        self.max_model_len = max_model_len
        self.req_to_blocks = req_to_blocks
        self.scheduler_reserved = scheduler_reserved
        self.decode_headroom = decode_headroom
        self.admitted: dict[str, _Admission] = {}
        self.sessions: set[str] = set()
        self.max_growth: int | None = None
        self._total_need: int | None = None
        self._last_log = 0.0

    def begin_step(self) -> None:
        """Forget the cached total; token counts change between scheduling steps."""
        self._total_need = None

    def on_reset(self, running: Iterable[Request]) -> None:
        """Requeued requests must compete for admission again after their KV is released."""
        for request in running:
            self.admitted.pop(request.request_id, None)
        self._total_need = None

    def blocks(self, tokens: int) -> int:
        return -(-max(0, tokens) // self.block_size)

    def growth(self, request: Request) -> int:
        """Use the output cap until the first normal completion sets a stage high-water mark."""
        return request.max_tokens if self.max_growth is None else min(request.max_tokens, self.max_growth)

    def final_blocks(self, request: Request, prompt_tokens: int, growth_floor: int = 0) -> int:
        """Peak expected blocks, including draft tokens and the drafter's lookahead slots."""
        growth = max(growth_floor, self.growth(request))
        target = max(prompt_tokens + growth, request.num_tokens)
        return self.blocks(min(target + self.decode_headroom, self.max_model_len))

    def _need(self, entry: _Admission) -> int:
        """Blocks an admitted request may still need beyond what it holds."""
        target = self.final_blocks(entry.request, entry.prompt_tokens, entry.growth_floor)
        return max(0, target - len(self.req_to_blocks.get(entry.request.request_id, ())))

    def reserved_blocks(self, caller_reserved: int = 0) -> int:
        """Blocks the admitted requests may still need beyond what they hold, on top of ``caller_reserved``.

        For an async KV load the caller's reservation covers the unfinished prefill
        of every in-flight request (plus speculative-decode headroom). Requests that
        are also admitted here count once, at the larger of the two estimates; the
        rest of the caller's reservation stays on top.
        """
        if not caller_reserved:
            if self._total_need is None:
                self._total_need = sum(self._need(entry) for entry in self.admitted.values())
            return self._total_need
        total = overlap = 0
        for entry in self.admitted.values():
            need = self._need(entry)
            total += need
            overlap += min(need, self.scheduler_reserved(entry.request))
        return total - min(overlap, caller_reserved)

    def on_free(self, request: Request) -> None:
        """Forget terminal requests and learn growth only from normal completions."""
        self.sessions.discard(request.request_id)
        entry = self.admitted.pop(request.request_id, None)
        if entry is None:
            return
        self._total_need = None
        if request.status in _NORMAL_FINISH:
            grown = request.num_tokens - entry.prompt_tokens
            self.max_growth = grown if self.max_growth is None else max(self.max_growth, grown)

    def admission_blocks(self, request: Request, covered_tokens: int, caller_reserved: int) -> int:
        """Blocks to reserve on top of ``caller_reserved`` before ``request`` gets blocks.

        Zero for requests that are not held back: admitted ones, resumable sessions
        (also once their input has ended) and the first admission into an empty
        stage. ``covered_tokens`` are the tokens the allocator itself makes room for.
        """
        rid = request.request_id
        if rid in self.admitted or rid in self.sessions or request.resumable or not self.admitted:
            return 0
        own = self.final_blocks(request, request.num_prompt_tokens) - self.blocks(covered_tokens)
        return self.reserved_blocks(caller_reserved) + max(0, own)

    def record(self, request: Request, allocated: bool, held: int) -> None:
        """Track a newly admitted request, or log (rate-limited) that ``held`` blocks kept it waiting."""
        if allocated:
            rid = request.request_id
            if rid in self.admitted:
                self._total_need = None
            elif rid in self.sessions:
                return
            elif request.resumable:
                self.sessions.add(rid)
            else:
                entry = _Admission(request, request.num_prompt_tokens, self.growth(request))
                self.admitted[rid] = entry
                if self._total_need is not None:
                    self._total_need += self._need(entry)
            return
        now = time.monotonic()
        if held and now - self._last_log >= _LOG_INTERVAL_S:
            self._last_log = now
            logger.info(
                "Preemption reserve: admission held; %d admitted request(s) and the next waiting request "
                "may still need %d block(s) beyond the scheduler's own reservation",
                len(self.admitted),
                held,
            )


def install_preemption_reserve(scheduler: OmniARScheduler) -> PreemptionReserve | None:
    """Wrap the stage allocator only when one full-attention group owns all tokens."""
    kv_cache_manager = scheduler.kv_cache_manager
    managers = getattr(getattr(kv_cache_manager, "coordinator", None), "single_type_managers", None)
    if managers is None or len(managers) != 1 or type(managers[0]) is not FullAttentionManager:
        logger.warning("Preemption reserve not enabled: it supports a single full-attention KV cache group only")
        return None
    reserve = PreemptionReserve(
        int(managers[0].block_size),
        int(kv_cache_manager.max_model_len),
        managers[0].req_to_blocks,
        scheduler._scheduler_reserved_blocks,
        scheduler.num_spec_tokens + scheduler.num_lookahead_tokens,
    )
    original = kv_cache_manager.allocate_slots

    def allocate_slots(
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        num_decode_step_tokens: int = 0,
    ) -> KVCacheBlocks | None:
        covered = (
            request.num_computed_tokens
            + num_new_computed_tokens
            + num_external_computed_tokens
            + num_new_tokens
            + num_lookahead_tokens
        )
        if full_sequence_must_fit:
            # The allocator also fits the full sequence and its first decode step
            # beside ``reserved_blocks``, so only growth past them is still uncovered.
            covered = max(covered, request.num_tokens + num_decode_step_tokens)
        held = reserve.admission_blocks(request, covered, reserved_blocks)
        result = original(
            request,
            num_new_tokens,
            num_new_computed_tokens=num_new_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_lookahead_tokens=num_lookahead_tokens,
            num_external_computed_tokens=num_external_computed_tokens,
            delay_cache_blocks=delay_cache_blocks,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=full_sequence_must_fit,
            reserved_blocks=reserved_blocks + held,
            has_scheduled_reqs=has_scheduled_reqs,
            skip_zeroing_group_ids=skip_zeroing_group_ids,
            num_decode_step_tokens=num_decode_step_tokens,
        )
        reserve.record(request, result is not None, held)
        return result

    kv_cache_manager.allocate_slots = allocate_slots  # type: ignore[method-assign]
    logger.info("Preemption reserve enabled: admissions keep the expected growth of running requests in reserve")
    return reserve
