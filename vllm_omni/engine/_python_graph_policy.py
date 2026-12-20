# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Python routing policy for ``OrchestratorBase._route_output``.

``PythonGraphPolicy`` is selected when the Python control backend is active.
Its methods have the names, keyword arguments and results of the
``_omni_control.GraphPolicy`` methods used by the forward and completion path,
so the orchestrator executes one set of effects for either backend. The module
depends only on the standard library.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class StageOutputPlan:
    """Routing plan for one processed stage output.

    ``delivery`` is one of ``none``, ``yield``, ``emit``, ``defer_final`` or
    ``metrics``.
    """

    stage_id: int
    cfg_companion_ready: bool
    mark_stage_finished: bool
    mark_final_output_finished: bool
    delivery: str
    message_finished: bool
    request_finished: bool
    capture_pd_prefill: bool


class PythonGraphPolicy:
    """Stateless routing, forwarding and completion decisions."""

    @staticmethod
    def plan_stage_output(
        req_state: Any,
        *,
        stage_id: int,
        finished: bool,
        segment_finished: bool,
        cfg_companion: bool,
        final_output: bool,
        yield_stage: bool,
        has_stage_metrics: bool,
        async_chunk: bool,
        pd_prefill_stage: int | None = None,
    ) -> StageOutputPlan:
        """Plan the bookkeeping and client delivery of one output.

        A finished CFG companion only becomes ready. Session-owned outputs are
        delivered by the session interceptor. A final-output stage that is also
        the yield stage stores its output and still forwards, so a later stage
        can emit the full response. With direct chunk delivery a decoder can
        finish before the upstream terminal output and metrics are routed; the
        final message is then deferred and the request kept until every
        submitted stage has finished.
        """
        if finished and cfg_companion:
            return StageOutputPlan(stage_id, True, False, False, "none", False, False, False)
        terminal = bool(finished and not segment_finished)
        mark_final_output_finished = terminal and bool(final_output)
        request_finished = False
        if mark_final_output_finished:
            targets = set(req_state.final_output_stage_ids or {req_state.final_stage_id})
            request_finished = targets.issubset({*req_state.finished_final_output_stage_ids, stage_id})
        message_finished = False
        if req_state.session_owned:
            delivery = "none"
        elif final_output and yield_stage:
            delivery = "yield"
        elif final_output:
            message_finished = request_finished
            finished_stages = set(req_state.finished_stage_ids)
            if terminal:
                finished_stages.add(stage_id)
            if (
                request_finished
                and async_chunk
                and not req_state.streaming.enabled
                and not set(req_state.stage_submit_ts).issubset(finished_stages)
            ):
                delivery = "defer_final"
                request_finished = False
            else:
                delivery = "emit"
        elif has_stage_metrics:
            delivery = "metrics"
        else:
            delivery = "none"
        return StageOutputPlan(
            stage_id=stage_id,
            cfg_companion_ready=False,
            mark_stage_finished=terminal,
            mark_final_output_finished=mark_final_output_finished,
            delivery=delivery,
            message_finished=message_finished,
            request_finished=request_finished,
            capture_pd_prefill=bool(finished and pd_prefill_stage == stage_id),
        )

    @staticmethod
    def commit_stage_marks(req_state: Any, plan: StageOutputPlan) -> None:
        """Record the stage marks of ``plan`` on ``req_state``."""
        if plan.mark_stage_finished:
            req_state.finished_stage_ids.add(plan.stage_id)
        if plan.mark_final_output_finished:
            req_state.finished_final_output_stage_ids.add(plan.stage_id)

    @staticmethod
    def forward_decision(
        req_state: Any,
        *,
        next_stage: int,
        num_stages: int,
        finished: bool,
        segment_finished: bool,
        async_chunk: bool,
        receives_async_chunks: Callable[[int], bool],
        cfg_companions_pending: Callable[[], bool],
    ) -> str:
        """Return ``skip``, ``defer_cfg`` or ``forward``.

        ``receives_async_chunks(stage)`` and ``cfg_companions_pending()`` are
        called only when their answer can change the result.
        """
        if not (
            (finished or segment_finished)
            and next_stage <= req_state.final_stage_id
            and next_stage < num_stages
            and not req_state.skip_legacy_stage_forward
        ):
            return "skip"
        if async_chunk and receives_async_chunks(next_stage):
            return "skip"
        if next_stage in req_state.stage_submit_ts and not req_state.streaming.enabled:
            return "skip"
        if finished and cfg_companions_pending():
            return "defer_cfg"
        return "forward"

    @staticmethod
    def first_forward_is_final(req_state: Any, *, finished: bool, final_only: bool) -> bool:
        """Whether the first forward of a streaming output is its final update."""
        return bool(req_state.streaming.enabled and finished and final_only)

    @staticmethod
    def needs_terminal_forward(
        req_state: Any,
        *,
        state_live: bool,
        finished: bool,
        first_update_final: bool,
    ) -> bool:
        """Whether a streaming session needs the separate non-resumable forward."""
        return bool(
            req_state.streaming.enabled
            and state_live
            and finished
            and not first_update_final
            and not req_state.session_owned
        )

    @staticmethod
    def plan_completion(req_state: Any, *, has_pending: bool, request_finished: bool) -> tuple[bool, bool]:
        """Return ``(flush_pending, cleanup)``."""
        flush_pending = bool(has_pending and set(req_state.stage_submit_ts).issubset(req_state.finished_stage_ids))
        cleanup = bool((request_finished or flush_pending) and not req_state.session_owned)
        return flush_pending, cleanup
