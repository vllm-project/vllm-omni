# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Modular streaming-session KV continuation pipeline for ``OmniARScheduler``.

Breaks ``OmniARScheduler._update_request_as_session`` into explicit, ordered
continuation stages so the lifecycle invariants are visible at a glance:

1. ``prepare_streaming_update_fence`` — capture the confirmed output boundary,
   fence in-flight async frames, discard stale drafts, and account for ordered
   control barriers.
2. ``try_hybrid_checkpoint_update`` — handle quiescent-barrier hybrid
   (Attention KV + GDN/Mamba) pause/restore/save directives.
3. ``try_window_policy_update`` — run stage-owned sliding-window / tail-rollback
   compaction *before* extending the prompt (or replace the prompt on fallback).
4. ``try_native_downstream_prompt_update`` — apply downstream native streaming
   prompt growth or capacity-bounded rollover (e.g. MiniCPM-o Talker).
5. ``extend_streaming_session_upstream`` — guard ``max_model_len`` and the
   upstream ``num_tokens - 1`` truncation contract, delegate to
   ``Scheduler._update_request_as_session``, and roll back provisional state if
   upstream drops the update.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from vllm.v1.request import Request, RequestStatus, StreamingUpdate

from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer
from vllm_omni.core.sched.hybrid_checkpoint import (
    ORDERED_CONTROL_BARRIER_KEY,
    DeferredCheckpointRestore,
    extract_checkpoint_directive,
)


@dataclass(slots=True)
class StreamingUpdateFence:
    """Snapshot of the confirmed segment boundary and update metadata."""

    req_id: str
    perf_chunk: Any
    prior_prompt_len_snapshot: int | None
    segment_output_ids: list[int]
    completed_terminator: int | None
    update_infos: tuple[Any, Any]


def prepare_streaming_update_fence(
    scheduler: Any,
    session: Request,
    update: StreamingUpdate,
) -> StreamingUpdateFence:
    """Fence in-flight async work and capture the confirmed pre-append boundary."""
    req_id = session.request_id
    perf_chunk = perf_chunk_from_buffer(getattr(update, "model_intermediate_buffer", None))
    # Kept so an update upstream drops can hand the snapshot back to the turn it interrupted.
    prior_prompt_len_snapshot = scheduler._new_prompt_len_snapshot.get(req_id)
    scheduler._new_prompt_len_snapshot[req_id] = len(update.prompt_token_ids)

    outstanding_async_tokens = getattr(session, "num_output_placeholders", 0)
    # Use the same confirmed span that upstream preserves when extending a
    # session. The segment output list is cleared on a resumable stop, and, for
    # an already queued append, can still include its terminator.
    confirmed_end = session.num_computed_tokens - outstanding_async_tokens
    segment_output_ids = list(session._all_token_ids[session.num_prompt_tokens : confirmed_end])
    completed_terminator = (
        session._all_token_ids[confirmed_end]
        if session.num_prompt_tokens <= confirmed_end < len(session._all_token_ids)
        else None
    )

    # Seed the stale share in SCHEDULED-token units: num_in_flight_tokens
    # matches what each pre-replacement frame will drain, so the counter
    # reaches exactly zero and the new segment's frames are never swallowed.
    # Assign, never accumulate: update_from_output fences the same in-flight
    # tokens when a resumable stop applies a queued update through this path.
    in_flight_tokens = int(getattr(session, "num_in_flight_tokens", 0) or 0)
    if in_flight_tokens > 0:
        session.drop_stale_output = True
        session.num_stale_output_tokens = in_flight_tokens
    if outstanding_async_tokens > 0:
        # Async scheduling may already have sampled the previous segment's next
        # token. Drop that late token instead of appending it to the new segment.
        session.async_tokens_to_discard = 1
        session.num_computed_tokens -= session.num_output_placeholders
        session.num_output_placeholders = 0
        session.num_output_placeholder_steps = 0

    # Clear stale drafts unconditionally, not only under async scheduling. With
    # async off (required by Talker K-step), a draft proposed before the segment
    # boundary would survive into the next segment's prefill and stall/underflow.
    session.spec_token_ids = []

    update_infos = (
        getattr(update, "model_intermediate_buffer", None),
        getattr(update, "additional_information", None),
    )
    upd_buf = update_infos[0]
    is_upd_interruption = isinstance(upd_buf, dict) and upd_buf.get(ORDERED_CONTROL_BARRIER_KEY) is True
    session._is_interruption_barrier = is_upd_interruption
    if is_upd_interruption:
        queued_barriers = int(getattr(session, "_queued_interruption_barriers", 0) or 0)
        session._queued_interruption_barriers = max(0, queued_barriers - 1)

    return StreamingUpdateFence(
        req_id=req_id,
        perf_chunk=perf_chunk,
        prior_prompt_len_snapshot=prior_prompt_len_snapshot,
        segment_output_ids=segment_output_ids,
        completed_terminator=completed_terminator,
        update_infos=update_infos,
    )


def try_hybrid_checkpoint_update(
    scheduler: Any,
    session: Request,
    update: StreamingUpdate,
    fence: StreamingUpdateFence,
) -> tuple[bool | None, tuple[Any, int] | None]:
    """Process hybrid (KV + GDN/Mamba) checkpoint directives on a streaming update.

    Returns ``(handled_result, pending_save)``. When ``handled_result`` is not
    ``None``, the caller must return it immediately; otherwise ``pending_save``
    (if any) should be armed once the upstream prompt extension succeeds.
    """
    ckpt_coord = getattr(scheduler, "_hybrid_checkpoint_coordinator", None)
    if ckpt_coord is None:
        return None, None

    for info in fence.update_infos:
        save_tag, restore_tag, expected_gen, enc_cursor, pause_park = extract_checkpoint_directive(info)
        if save_tag is None and restore_tag is None and not pause_park:
            continue
        update_mm_features = getattr(update, "mm_features", None)
        caller_owns_free = RequestStatus.is_finished(session.status)
        parked_by_update = False
        if pause_park:
            was_parked = session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
            quiescent_now = ckpt_coord.request_pause_and_park(session, discard_uncommitted=True)
            if quiescent_now:
                if not was_parked:
                    scheduler.num_waiting_for_streaming_input += 1
                    parked_by_update = True
            elif restore_tag is not None:
                # Tick 1 of 2-tick protocol: let the <=1 in-flight step drain
                # in update_from_output() before atomically restoring on Tick 2.
                ckpt_coord.defer_restore(
                    fence.req_id,
                    DeferredCheckpointRestore(
                        tag=restore_tag,
                        expected_generation=expected_gen,
                        save_tag_after=save_tag,
                        encoder_cursor=enc_cursor,
                        new_prompt_token_ids=list(update.prompt_token_ids),
                        new_mm_features=list(update_mm_features) if update_mm_features else None,
                        arrival_time=update.arrival_time,
                        sampling_params=update.sampling_params,
                        perf_chunk=fence.perf_chunk,
                    ),
                )
                return False, None
        if restore_tag is not None:
            restored = scheduler._apply_hybrid_checkpoint_restore(
                session,
                restore_tag=restore_tag,
                expected_gen=expected_gen,
                save_tag=save_tag,
                enc_cursor=enc_cursor,
                new_prompt_token_ids=update.prompt_token_ids,
                new_mm_features=update_mm_features,
                arrival_time=update.arrival_time,
                sampling_params=update.sampling_params,
                perf_chunk=fence.perf_chunk,
                caller_owns_free=caller_owns_free,
                undo_park_count=parked_by_update,
            )
            return restored, None
        if save_tag is not None:
            return None, (save_tag, enc_cursor)
        return None, None
    return None, None


def try_window_policy_update(
    scheduler: Any,
    session: Request,
    update: StreamingUpdate,
    fence: StreamingUpdateFence,
) -> bool | None:
    """Apply stage-owned sliding-window / tail-rollback policy prior to extension.

    In-place compaction updates the block table and computed frontier and
    returns ``None`` so the caller proceeds to append the new unit. Prompt
    replacement returns ``True`` (or ``False`` if the rebuilt prompt overflows).
    """
    window_policy = getattr(scheduler, "_window_policy", None)
    if window_policy is None:
        return None
    replacement_len = window_policy.prepare_append(
        scheduler,
        session,
        update,
        segment_output_ids=fence.segment_output_ids,
        completed_terminator=fence.completed_terminator,
    )
    if replacement_len is None:
        return None
    # The rebuilt prompt is bounded by the client's window settings, not by the
    # model, so it needs the same max_model_len check as a plain extension.
    if scheduler._streaming_update_overflows(session, update, projected_len=replacement_len):
        return False
    scheduler._release_replaced_streaming_prompt_cache(session)
    scheduler._replace_streaming_session(session, update)
    return True


def try_native_downstream_prompt_update(
    scheduler: Any,
    session: Request,
    update: StreamingUpdate,
    fence: StreamingUpdateFence,
) -> bool | None:
    """Apply downstream native streaming prompt growth or capacity rollover."""
    stage_id = scheduler.vllm_config.model_config.stage_id
    if stage_id == 0 or not getattr(scheduler, "_native_data_plane", False):
        return None
    streaming_prompt_payload = next(
        (
            info
            for info in fence.update_infos
            if isinstance(info, dict) and isinstance(info.get("meta"), dict) and "next_stage_prompt_len" in info["meta"]
        ),
        None,
    )
    if streaming_prompt_payload is None:
        return None

    mm_feature_base = session.num_computed_tokens
    try:
        replaced = scheduler._update_native_streaming_prompt(session, streaming_prompt_payload)
    except ValueError as exc:
        # This streaming update has already been dequeued. Report the permanent
        # contract failure so the next scheduling pass finishes only this
        # request instead of crashing EngineCore.
        scheduler._streaming_context_overflow[fence.req_id] = (session.client_index, str(exc))
        if not session.is_finished():
            scheduler.finish_requests((fence.req_id,), RequestStatus.FINISHED_ERROR)
        # Discard pending turns so upstream's drain loop cannot resume a failed session.
        pending_updates = getattr(session, "streaming_queue", None)
        if pending_updates is not None:
            pending_updates.clear()
        return False

    if replaced is None:
        return None

    if replaced:
        # The window recipe needs the old prompt and confirmed codec ids, so it
        # runs before their KV/encoder state is released. The rebuilt prompt is
        # then admitted from zero.
        scheduler._release_replaced_streaming_prompt_cache(session)
        scheduler._reset_streaming_session_replacement_state(session)
    else:
        _bump_segment_generation(session)
        if update.mm_features:
            # Match upstream streaming-session extension semantics using the
            # pre-append confirmed length as the MM offset base.
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position,
                    offset=mm_feature.mm_position.offset + mm_feature_base,
                )
            session.mm_features.extend(update.mm_features)
    scheduler._finish_streaming_session_update(session, update)
    # A ready duplex session no longer reserves a parked row and can
    # wait behind a peer before the runner adds it again.
    if scheduler.vllm_config.model_config.session_mode == "duplex":
        scheduler.reset_preempted_req_ids.add(fence.req_id)
    return True


def _bump_segment_generation(session: Request) -> None:
    session._omni_segment_generation = int(getattr(session, "_omni_segment_generation", 0) or 0) + 1


def extend_streaming_session_upstream(
    scheduler: Any,
    session: Request,
    update: StreamingUpdate,
    fence: StreamingUpdateFence,
    super_update: Callable[[Request, StreamingUpdate], bool],
    *,
    pending_save: tuple[Any, int] | None = None,
) -> bool:
    """Extend a resumable session via upstream ``Scheduler._update_request_as_session``."""
    if scheduler._streaming_update_overflows(session, update):
        return False

    _bump_segment_generation(session)
    # The pinned upstream truncates at ``num_tokens - 1`` and asserts that
    # ``num_computed_tokens`` does not pass that index. Omni still keeps every
    # computed token: when the computed span already includes the final token,
    # append a sentinel so the truncation drops the copy and the
    # ``hash_block_size`` slice stays in range.
    prior_num_computed_tokens = session.num_computed_tokens
    sentinel_appended = False
    if session.num_computed_tokens >= session.num_tokens and session._all_token_ids:
        session._all_token_ids.append(session._all_token_ids[-1])
        sentinel_appended = True
    if session.num_tokens > 0 and session.num_computed_tokens > session.num_tokens - 1:
        session.num_computed_tokens = session.num_tokens - 1

    applied = super_update(session, update)
    if not applied:
        # Dropped by upstream, session kept alive. Undo provisional token state
        # so the sentinel does not survive as a phantom output token.
        if sentinel_appended:
            session._all_token_ids.pop()
        session.num_computed_tokens = prior_num_computed_tokens
        if fence.prior_prompt_len_snapshot is None:
            scheduler._new_prompt_len_snapshot.pop(fence.req_id, None)
        else:
            scheduler._new_prompt_len_snapshot[fence.req_id] = fence.prior_prompt_len_snapshot
        scheduler._snapshot_dropped_streaming_update_reply(session)
        return False

    ckpt_coord = getattr(scheduler, "_hybrid_checkpoint_coordinator", None)
    if pending_save is not None and ckpt_coord is not None:
        ckpt_coord.arm_save(fence.req_id, tag=pending_save[0], encoder_cursor=pending_save[1])
    if hasattr(update, "model_intermediate_buffer"):
        session.model_intermediate_buffer = update.model_intermediate_buffer
    return True


__all__ = [
    "StreamingUpdateFence",
    "extend_streaming_session_upstream",
    "prepare_streaming_update_fence",
    "try_hybrid_checkpoint_update",
    "try_native_downstream_prompt_update",
    "try_window_policy_update",
]
