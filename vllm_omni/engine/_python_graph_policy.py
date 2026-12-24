# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Python graph decisions for ``OrchestratorBase``.

``PythonGraphPolicy`` is selected when the Python control backend is active.
Its methods have the names, keyword arguments and results of the
``_omni_control.GraphPolicy`` static methods used by the forward, completion,
raw-terminal, abort and cleanup paths, so the orchestrator executes one set of
effects for either backend. The module depends only on the standard library.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_omni.engine.orchestrator import OrchestratorBase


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
    """Read the current topology on demand and plan routing without performing I/O."""

    def __init__(self, host: OrchestratorBase) -> None:
        self._host = host

    def next_stage(self, src_stage_id: int) -> int:
        metadata = getattr(self._host, "stage_metadata", None) or ()
        for candidate in range(src_stage_id + 1, len(metadata)):
            if self._host._is_auxiliary_stage(candidate):
                continue
            sources = getattr(metadata[candidate], "engine_input_source", None)
            if sources and src_stage_id in sources:
                return candidate
        candidate = src_stage_id + 1
        while candidate < len(self._host.stage_pools) and self._host._is_auxiliary_stage(candidate):
            candidate += 1
        return candidate

    def prewarm_stages(self, entry: int, final: int) -> Iterator[int]:
        return (stage for stage in range(entry + 1, final + 1) if not self._host._is_auxiliary_stage(stage))

    def upstream_source(self, stage_id: int) -> int:
        metadata = getattr(self._host, "stage_metadata", None) or ()
        sources = getattr(metadata[stage_id], "engine_input_source", None) if stage_id < len(metadata) else None
        return int(sources[0]) if sources else stage_id - 1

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

    @staticmethod
    def plan_raw_terminal_mark(
        req_state: Any,
        *,
        stage_id: int,
        has_finish_reason: bool,
        segment_finished: bool,
    ) -> tuple[bool, bool, bool]:
        """Return ``(terminal, mark_stage_finished, mark_final_output_finished)``."""
        if not has_finish_reason or segment_finished:
            return False, False, False
        return True, True, PythonGraphPolicy.abort_output_targets(req_state, stage_id=stage_id)

    @staticmethod
    def raw_terminal_action(req_state: Any, *, has_pending: bool, final_output: bool) -> str:
        """Return ``session``, ``flush_pending``, ``await_pending``, ``ignore`` or ``emit_empty``."""
        if req_state.session_owned:
            return "session"
        if has_pending:
            if set(req_state.stage_submit_ts).issubset(req_state.finished_stage_ids):
                return "flush_pending"
            return "await_pending"
        final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        if final_output and final_output_stage_ids.issubset(req_state.finished_final_output_stage_ids):
            return "emit_empty"
        return "ignore"

    @staticmethod
    def collects_abort_outputs(*, final_output: bool, stage_type: str | None) -> bool:
        return final_output and stage_type != "diffusion"

    @staticmethod
    def abort_output_targets(req_state: Any, *, stage_id: int) -> bool:
        return stage_id in (req_state.final_output_stage_ids or {req_state.final_stage_id})

    @staticmethod
    def terminal_abort_flags(request_ids: list[str]) -> list[bool]:
        last_index = {request_id: index for index, request_id in enumerate(request_ids)}
        return [last_index[request_id] == index for index, request_id in enumerate(request_ids)]

    @staticmethod
    def plan_cleanup(
        members: list[tuple[str, str | None, bool]],
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """Return the deduplicated batch and ``(parent_id, companion_id)`` orphan pairs."""
        unique: dict[str, tuple[str, str | None, bool]] = {}
        for member in members:
            unique.setdefault(member[0], member)
        orphaned_parents: dict[str, str] = {}
        for request_id, parent_id, companion_done in unique.values():
            if parent_id is not None and parent_id not in unique and not companion_done:
                orphaned_parents.setdefault(parent_id, request_id)
        return list(unique), list(orphaned_parents.items())

    @staticmethod
    def extend_cleanup_ids(request_ids: list[str], companion_groups: list[list[str]]) -> list[str]:
        extended = list(request_ids)
        batch = set(extended)
        for companions in companion_groups:
            for companion_id in companions:
                if companion_id not in batch:
                    batch.add(companion_id)
                    extended.append(companion_id)
        return extended
