# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Python duplex decision policy for ``DuplexOrchestrator``.

``PythonDuplexPolicy`` is selected when the Python control backend is active.
Its methods have the names, arguments and results of the
``_omni_control.DuplexControl`` methods, so the orchestrator performs one set
of effects for either backend.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import TYPE_CHECKING

from vllm_omni.engine.duplex.contracts import duplex_is_auxiliary_request, duplex_is_turn_controller_request

if TYPE_CHECKING:
    from vllm_omni.engine.orchestrator import OrchestratorRequestState


class PythonDuplexPolicy:
    """Stateless duplex session decisions."""

    @staticmethod
    def failure_may_close_session(request_id: str | None) -> bool:
        return not duplex_is_auxiliary_request(request_id)

    @staticmethod
    def draining_logical_id(worker_id: str) -> str | None:
        head, sep, _ = worker_id.rpartition(".g.")
        return head if sep and head.startswith("duplex-s.") else None

    @staticmethod
    def data_plane_request_ids(request_ids: list[str], *, dedup: bool) -> list[str]:
        candidates = dict.fromkeys(request_ids) if dedup else request_ids
        return [rid for rid in candidates if not duplex_is_turn_controller_request(rid)]

    @staticmethod
    def cleanup_request_ids(requested: list[str], closed_session_request_ids: list[str]) -> list[str]:
        return list(dict.fromkeys([*requested, *closed_session_request_ids]))

    @staticmethod
    def window_sessions_on_retire(stage_id: int, replica_id: int, owners: list[tuple[str, int]]) -> list[str]:
        return [sid for sid, index in owners if stage_id == 0 and index == replica_id]

    @staticmethod
    def intercept_stage_output(
        *,
        request_id: str | None,
        stage_id: int,
        fenced: bool,
        runner_present: bool,
        control_plane: bool,
        streaming_enabled: bool,
        poll_segment_finished: bool | None,
        segment_finished: bool,
        output_finished: bool,
    ) -> tuple[str, bool, bool, bool]:
        """Return ``(action, clear_output_finished, segment_finished, attach_model_turn_id)``."""
        if not fenced:
            return "not_session_owned", False, False, False
        if not runner_present:
            return "drop", False, False, False
        if control_plane or duplex_is_turn_controller_request(request_id):
            return "turn_controller", False, False, False
        # A codec segment stop is not the utterance. Clear RequestOutput.finished
        # only when THIS poll is a segment park. Leave it for a real request-end
        # (is_segment_finished is false on that poll), including when
        # streaming.segments still holds a leftover True from an earlier sentence.
        if poll_segment_finished is None:
            poll_segment_finished = streaming_enabled and segment_finished
        clear_output_finished = streaming_enabled and poll_segment_finished and output_finished
        finished = (output_finished and not clear_output_finished) or (streaming_enabled and poll_segment_finished)
        return "stage_output", clear_output_finished, finished, stage_id == 0

    @staticmethod
    def stamp_poll(records: list[tuple[str, bool, object, bool]]) -> dict[str, tuple[bool, int | None, bool]]:
        """Return each request's ``(segment_finished, segment_generation, request_end)`` stamp."""
        poll_is_segment_finished: dict[str, bool] = {}
        poll_segment_generation: dict[str, int] = {}
        poll_request_end: set[str] = set()
        for rid, segment_finished, generation, has_finish_reason in records:
            poll_is_segment_finished[rid] = segment_finished
            if not isinstance(generation, bool) and isinstance(generation, int):
                poll_segment_generation[rid] = generation
            if has_finish_reason and not segment_finished:
                poll_request_end.add(rid)
        return {
            rid: (
                segment_finished and rid not in poll_request_end,
                poll_segment_generation.get(rid),
                rid in poll_request_end,
            )
            for rid, segment_finished in poll_is_segment_finished.items()
        }

    @staticmethod
    def session_request_error(
        *, session_owned: bool, error_finish: bool, segment_finished: bool, stop_reason: object
    ) -> str | None:
        # Segment boundaries do not terminate a resumable request. Context
        # overflow emits a separate terminal ERROR with is_segment_finished=False.
        if not session_owned or not error_finish or segment_finished:
            return None
        return stop_reason if isinstance(stop_reason, str) and stop_reason else "duplex session request failed"

    @staticmethod
    def routes_final_finished(req_state: OrchestratorRequestState, *, stage_id: int, output_finished: bool) -> bool:
        final_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        return bool(req_state.session_owned and stage_id in final_ids and output_finished)

    @staticmethod
    def routes_raw_terminal(req_state: OrchestratorRequestState, *, pool_final_output: bool) -> bool:
        final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        return (
            not req_state.routed_final_finished
            and pool_final_output
            and final_output_stage_ids.issubset(req_state.finished_final_output_stage_ids)
        )

    @staticmethod
    def model_turn_catch_up(current_model_turn_id: int | None, epoch_matches: bool, fence_turn_id: int) -> bool:
        return current_model_turn_id is None or not epoch_matches or current_model_turn_id < fence_turn_id

    @staticmethod
    def may_prewarm_downstream(
        *, already_submitted: bool, async_chunk: bool, stage_id: int, entry_stage_id: int, final_stage_id: int
    ) -> bool:
        return not already_submitted and async_chunk and stage_id == entry_stage_id and final_stage_id > stage_id

    @staticmethod
    def plan_partial_forward(
        stage_id: int, source_stage_id: int | None, is_final_update: bool, queue_close_after: bool
    ) -> tuple[int, bool, bool]:
        source = stage_id if source_stage_id is None else source_stage_id
        return source, source != stage_id, is_final_update and not queue_close_after

    @staticmethod
    def partial_forward_restart(
        req_state: OrchestratorRequestState,
        *,
        target_stage_id: int,
        async_chunk: bool,
        downstream_stage_ids: Iterable[int],
        receives_async_chunks: Callable[[int], bool],
    ) -> bool:
        return target_stage_id in req_state.finished_stage_ids or (
            async_chunk
            and target_stage_id not in req_state.stage_submit_ts
            and any(
                stage not in req_state.stage_submit_ts and receives_async_chunks(stage)
                for stage in downstream_stage_ids
            )
        )

    @staticmethod
    def turn_scoped_stages(first_stage_id: int, final_stage_id: int, auxiliary_stage_ids: Collection[int]) -> list[int]:
        stages = range(first_stage_id, final_stage_id + 1)
        return [stage_id for stage_id in stages if stage_id not in auxiliary_stage_ids]
