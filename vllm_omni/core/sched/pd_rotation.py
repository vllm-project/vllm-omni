# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local prefill/decode phase rotation for MiniCPM-o duplex Thinkers."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.request_queue import RequestQueue

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

logger = init_logger(__name__)

# A held request is never decode-eligible during that schedule() call.
_HELD_DECODE_STEP = sys.maxsize
_ROTATION_CONFIG_KEY = "minicpmo_duplex_split_prefill_decode"
_ADMISSION_CONFIG_KEY = "minicpmo_duplex_max_prefill_admissions"


class LocalPDRotator:
    """Alternate ready prefill and decode steps inside one local Thinker scheduler.

    Keeps all phase state, waiting-admission probes, and temporary hold cleanup
    out of ``OmniARScheduler``. While enabled, ordinary chat requests in either
    the running list or any waiting queue bypass rotation for that step.
    """

    def __init__(self, *, decode_next: bool = True, max_prefill_admissions: int | None = None) -> None:
        self.decode_next = decode_next
        self.max_prefill_admissions = max_prefill_admissions

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> LocalPDRotator | None:
        """Create a rotator when opted in on an eligible stage, else return None."""
        split_prefill_decode = (getattr(vllm_config, "additional_config", None) or {}).get(_ROTATION_CONFIG_KEY, False)
        if not isinstance(split_prefill_decode, bool):
            raise ValueError(f"{_ROTATION_CONFIG_KEY} must be a boolean")
        if not split_prefill_decode:
            return None
        model = getattr(vllm_config, "model_config", None)
        supports_rotation = getattr(model, "supports_local_pd_rotation", None)
        if supports_rotation is None:
            from vllm_omni.config.pipeline_registry import legacy_pipeline_capabilities

            supports_rotation = legacy_pipeline_capabilities(getattr(model, "model_arch", None)).local_pd_rotation
        eligible = (
            supports_rotation
            and getattr(model, "model_stage", None) == "llm"
            and getattr(model, "session_mode", None) == "duplex"
        )
        if not eligible:
            logger.warning_once(
                "%s applies only to the MiniCPM-o 4.5 or 5.5 native-duplex Thinker "
                "(model_stage='llm', session_mode='duplex'); ignoring option.",
                _ROTATION_CONFIG_KEY,
            )
            return None
        limit = vllm_config.additional_config.get(_ADMISSION_CONFIG_KEY)
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"{_ADMISSION_CONFIG_KEY} must be a positive integer")
        return cls(max_prefill_admissions=limit)

    def _first_prefill_chunk_size(self, scheduler: OmniARScheduler, request: Request) -> int | None:
        """Match the upstream waiting budget when the running decodes are held.

        Returns ``None`` when upstream stops scanning the waiting queue (budget
        exhausted or unchunked prompt too large), ``0`` when upstream skips this
        request and continues to the next one, or the positive chunk size.
        """
        config = scheduler.scheduler_config
        spec = scheduler.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        budget = scheduler.max_num_scheduled_tokens
        if scheduler.pp_microbatch_cap is not None:
            budget = scheduler.pp_microbatch_cap.apply(budget)
        budget = min(budget, config.max_num_batched_tokens - draft_slots)
        if budget <= 0:
            return None
        computed = request.num_computed_tokens
        remaining = request.num_tokens - computed
        if remaining <= 0:
            return 0
        num_new_tokens = remaining
        if (
            scheduler.num_spec_tokens > 0
            and scheduler.dynamic_sd_lookup is None
            and scheduler.num_sampled_tokens_per_step > 0
            and num_new_tokens == 1
            and computed > 0
        ):
            padded = 1 + scheduler.num_spec_tokens
            if computed + padded + scheduler.num_sampled_tokens_per_step <= scheduler.max_model_len:
                if padded > budget:
                    return None
                num_new_tokens = padded
        num_eligible_reqs = sum(scheduler.get_request_counts())
        threshold = (
            config.long_prefill_token_threshold if config.enable_chunked_prefill and num_eligible_reqs > 1 else 0
        )
        if threshold > 0:
            if scheduler.adaptive_long_prefill_threshold:
                threshold = max(threshold, config.max_num_batched_tokens // num_eligible_reqs)
            num_new_tokens = min(num_new_tokens, threshold)
        if not config.enable_chunked_prefill and num_new_tokens > budget:
            return None
        return max(0, scheduler._clip_prefill_chunk_end(request, computed, min(num_new_tokens, budget)))

    @staticmethod
    def _has_free_slot(scheduler: OmniARScheduler) -> bool:
        return len(scheduler.running) + scheduler.num_waiting_for_streaming_input < scheduler.max_num_active_reqs

    def _waiting_prefill_fits(self, scheduler: OmniARScheduler, request: Request, chunk: int) -> bool:
        """Probe local KV admission without allocating blocks or starting transfers."""
        cache = scheduler.kv_cache_manager
        computed = request.num_computed_tokens
        total_computed = min(computed, scheduler.max_model_len)
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)

        def blocks_needed(num_tokens: int, num_tokens_main_model: int, *, apply_admission_cap: bool) -> int:
            return cache.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=num_tokens,
                new_computed_blocks=cache.empty_kv_cache_blocks.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=total_computed,
                num_local_computed_tokens=computed,
                num_tokens_main_model=num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
            )

        main_tokens = computed + chunk
        slot_tokens = min(main_tokens + scheduler.num_lookahead_tokens, scheduler.max_model_len)
        required = blocks_needed(slot_tokens, main_tokens, apply_admission_cap=False)
        if scheduler.scheduler_reserve_full_isl:
            full_tokens = min(request.num_tokens, scheduler.max_model_len)
            required = max(required, blocks_needed(full_tokens, full_tokens, apply_admission_cap=True))
        watermark = cache.watermark_blocks if scheduler.running else 0
        return required + watermark <= cache.block_pool.get_num_free_blocks()

    def _queues_prefill_for_rotation(
        self,
        scheduler: OmniARScheduler,
        queues: Iterable[RequestQueue],
        *,
        allow_encoder_defer: bool = False,
    ) -> tuple[bool, bool]:
        hold_admission = False
        for queue in queues:
            for request in queue:
                if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
                    structured = request.structured_output_request
                    grammar = structured.grammar if structured is not None else None
                    if grammar is None:
                        hold_admission = True
                        continue
                    if isinstance(grammar, Exception):
                        continue
                elif request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    if request.request_id not in scheduler.finished_recving_kv_req_ids:
                        continue
                elif request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                    continue
                if request.num_stale_output_tokens and not request.drop_stale_output:
                    continue
                if allow_encoder_defer and not scheduler._encoder_input_ready_for_admission(request):
                    hold_admission = True
                    continue
                if scheduler.connector is not None:
                    return True, hold_admission
                chunk = self._first_prefill_chunk_size(scheduler, request)
                if chunk is None:
                    return False, hold_admission
                if chunk == 0:
                    continue
                return self._waiting_prefill_fits(scheduler, request, chunk), hold_admission
        return False, hold_admission

    def _waiting_prefill_for_rotation(
        self,
        scheduler: OmniARScheduler,
        *,
        allow_encoder_defer: bool = False,
    ) -> tuple[bool, bool]:
        """Check admission, skipping blocked/failed heads and flagging pending-grammar races.

        Returns ``(ready, hold_admission)``. Failed grammars are skipped
        just like upstream ``_handle_blocked_waiting_request`` so a ready prompt
        behind a failed grammar is still separated from decode, while a failed
        grammar with no ready follower leaves admission open so upstream records
        its compile error while decode runs. When ``allow_encoder_defer`` is set,
        waiting requests still awaiting a local encoder within their deferral
        bound are skipped and hold admission for this decode step so decode runs
        instead of taking an empty prefill step.
        """
        queues = [scheduler.kv_holding_waiting]
        if scheduler._pause_state == PauseState.UNPAUSED:
            queues.extend((scheduler.waiting, scheduler.async_kv_waiting))
        return self._queues_prefill_for_rotation(scheduler, queues, allow_encoder_defer=allow_encoder_defer)

    def select_phase(
        self,
        scheduler: OmniARScheduler,
        throttle_prefills: bool,
    ) -> tuple[list[Request], bool, bool | None]:
        """Return ``(deferred_running, admit_prefills, next_decode)`` without mutating state.

        Admission and replay after preemption start with a prefill. On a
        persistent running request, an append extends the prompt boundary,
        even if only one prompt token remains. A pending output placeholder
        can make an async decode runnable before its sampled ID returns. A
        decode step closes admission when holding back a ready prefill or when
        a pending grammar could finish during booking. Admission is shared, so
        any running or queued chat request bypasses rotation for this step.
        """
        if scheduler._pause_state == PauseState.PAUSED_ALL:
            return [], True, None
        prefill: list[Request] = []
        decode: list[Request] = []
        for request in scheduler.running:
            if not scheduler._uses_native_duplex_sampler(request):
                return [], True, None
            if request.next_decode_eligible_step > scheduler.current_step + 1:
                continue
            if request.num_computed_tokens >= request.num_tokens_with_spec + request.num_output_placeholders:
                continue
            if scheduler._needs_no_more_steps(request):
                continue
            if request.num_computed_tokens + scheduler.num_sampled_tokens_per_step >= scheduler.max_model_len:
                continue
            if request.num_computed_tokens < request.num_prompt_tokens or request.is_prefill_chunk:
                prefill.append(request)
            else:
                decode.append(request)
        queues = (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting)
        if any(not scheduler._uses_native_duplex_sampler(request) for queue in queues for request in queue):
            return [], True, None
        if not decode:
            if prefill or (self._has_free_slot(scheduler) and self._waiting_prefill_for_rotation(scheduler)[0]):
                return [], True, True
            return [], True, None
        if not prefill:
            if not self._has_free_slot(scheduler):
                return [], True, False
            ready, hold_admission = self._waiting_prefill_for_rotation(scheduler, allow_encoder_defer=True)
            if not ready:
                return [], not hold_admission, False
        prefill_throttled = throttle_prefills and not scheduler.prefill_capacity_bound
        decode_burst = (
            getattr(scheduler, "_prioritize_streaming_turns", False)
            and getattr(scheduler, "_decode_burst", 0) > 0
            and not prefill
            and getattr(scheduler, "_decode_steps", 0) < getattr(scheduler, "_decode_burst", 0)
            and scheduler._prefer_decode(len(decode))
        )
        serve_decode = self.decode_next or prefill_throttled or decode_burst
        logger.info_once("MiniCPM-o duplex scheduling ready prefill and decode in separate steps")
        if serve_decode:
            return prefill, False, False
        return decode, True, True

    @contextmanager
    def step(self, scheduler: OmniARScheduler, throttle_prefills: bool) -> Iterator[None]:
        """Temporarily hold the inactive phase around ``VLLMScheduler.schedule()``.

        Restores request eligibility, admission limit, and ``prefill_capacity_bound``
        in ``finally``, and updates ``decode_next`` only if scheduling succeeds.
        """
        deferred_running, admit_prefills, next_decode = self.select_phase(scheduler, throttle_prefills)
        held_steps: list[tuple[Request, int]] = []
        for request in deferred_running:
            held_steps.append((request, request.next_decode_eligible_step))
            request.next_decode_eligible_step = _HELD_DECODE_STEP
        saved_max_num_active_reqs: int | None = None
        saved_prefill_capacity_bound: bool | None = None
        saved_wait_queues = None
        if not admit_prefills and self._has_free_slot(scheduler):
            saved_max_num_active_reqs = scheduler.max_num_active_reqs
            saved_prefill_capacity_bound = scheduler.prefill_capacity_bound
            scheduler.max_num_active_reqs = 0
        elif admit_prefills and next_decode is True:
            active = len(scheduler.running) + scheduler.num_waiting_for_streaming_input
            cap = self.max_prefill_admissions
            if cap is None:
                max_rows = getattr(scheduler, "_max_prefill_rows", 0)
                cap = max_rows or None
            if cap is not None:
                limit = active + cap
                if limit < scheduler.max_num_active_reqs:
                    saved_max_num_active_reqs = scheduler.max_num_active_reqs
                    saved_prefill_capacity_bound = scheduler.prefill_capacity_bound
                    scheduler.max_num_active_reqs = limit
            slots = scheduler.max_num_active_reqs - active
            if slots > 0:
                if cap is not None and hasattr(scheduler, "_maybe_prefer_waiting_queue"):
                    waiting_ready: bool | None = None
                    if (
                        scheduler.waiting
                        and scheduler.kv_holding_waiting
                        and (
                            scheduler.connector is not None
                            or hasattr(getattr(scheduler, "kv_cache_manager", None), "coordinator")
                        )
                    ):
                        waiting_ready = self._queues_prefill_for_rotation(
                            scheduler,
                            (scheduler.waiting,),
                            allow_encoder_defer=bool(deferred_running),
                        )[0]
                    saved_wait_queues = scheduler._maybe_prefer_waiting_queue(
                        active,
                        scheduler.max_num_active_reqs,
                        waiting_ready=waiting_ready,
                    )
                if getattr(scheduler, "_prioritize_streaming_turns", False):
                    scheduler._prioritize_continuations(slots)
        try:
            yield
            if next_decode is not None:
                self.decode_next = next_decode
                if getattr(scheduler, "_decode_burst", 0) > 0:
                    scheduler._decode_steps = 0 if next_decode else getattr(scheduler, "_decode_steps", 0) + 1
        finally:
            for request, eligible_step in held_steps:
                if request.next_decode_eligible_step == _HELD_DECODE_STEP:
                    request.next_decode_eligible_step = eligible_step
            if saved_wait_queues is not None:
                scheduler._restore_preferred_waiting_queues(saved_wait_queues)
            if saved_prefill_capacity_bound is not None:
                scheduler.prefill_capacity_bound = saved_prefill_capacity_bound
            if saved_max_num_active_reqs is not None:
                scheduler.max_num_active_reqs = saved_max_num_active_reqs
