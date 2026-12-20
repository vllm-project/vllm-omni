# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""DuplexOrchestrator: the duplex sibling of ``Orchestrator``.

It hosts the ``DuplexSessionManager`` (admission, leases, session runners) on
the orchestrator loop and implements the ``DuplexStagePort`` the runners use
to submit resumable Stage0 requests. Generic stage forwarding, prewarm and
cleanup stay in ``OrchestratorBase``; this class only fills the template seams
and applies the session-owned policy.
"""

from __future__ import annotations

import asyncio
import time as _time
from collections.abc import Callable, Coroutine, Iterable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vllm.inputs import split_enc_dec_input
from vllm.logger import init_logger
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni._rust_control import native_control
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.core.sched.duplex_stage_work import stage_work_rows
from vllm_omni.core.sched.window_policy import duplex_window_replay_enabled
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreRequest
from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexInputCapacity,
    DuplexOutputContext,
    DuplexRequestIdentity,
    DuplexStagePort,
    DuplexStageRequestContext,
    DuplexStageSubmission,
    DuplexStageSubmissionResult,
    duplex_is_auxiliary_request,
    duplex_is_turn_controller_request,
)
from vllm_omni.engine.duplex.messages import DuplexSessionError
from vllm_omni.engine.duplex.plugin import (
    DuplexInputCapacityError,
    DuplexModelPlugin,
    PartialStageForward,
)
from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement
from vllm_omni.engine.duplex.session.engine_session import DuplexFenceMismatchError
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.engine.duplex.session.perf_ledger import with_perf_chunk
from vllm_omni.engine.messages import EngineQueueMessage, OutputMessage
from vllm_omni.engine.orchestrator import (
    Orchestrator,
    OrchestratorRequestState,
    _build_terminal_empty_output,
    build_engine_core_request_from_tokens,
    stamp_downstream_stage_submit,
    stamp_stage_submit,
)
from vllm_omni.engine.stage_pool import StageUnavailableError
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.tracing import RequestTrace

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.outputs import RequestOutput

    from vllm_omni.engine import OmniEngineCoreOutputs
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.metrics.stats import StageRequestStats

logger = init_logger(__name__)


def _native_duplex_control() -> Any | None:
    """Return the native duplex decision core when ``OMNI_CONTROL_BACKEND=rust``."""
    native = native_control()
    if native is None:
        return None
    control = getattr(native, "DuplexControl", None)
    if control is None:
        raise RuntimeError("OMNI_CONTROL_BACKEND=rust requires DuplexControl in the _omni_control extension")
    return control()


@dataclass
class DuplexOrchestratorRequestState(OrchestratorRequestState):
    """Request bookkeeping for a session-owned (resumable duplex) stage request."""

    session_id: str = ""
    fence: DuplexFence | None = None
    stage_fences: dict[int, DuplexFence] = field(default_factory=dict)
    config_generation: int = -1
    # Session stats (RFC #8325): per stage, the chunks with spans since its last
    # session output, and the chunk of its latest producing step.
    pending_perf_chunks: dict[int, set[tuple[int, int]]] = field(default_factory=dict)
    stage_output_chunks: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Decoupled control-plane sidecar (e.g. Fish ATD): survives data-plane barge-in epoch resets.
    is_control_plane: bool = False
    downstream_worker_ids: dict[int, str] = field(default_factory=dict)


class DuplexOrchestrator(Orchestrator, DuplexStagePort):
    """Stage management for a duplex deployment; owns one ``DuplexSessionManager``.

    Extends the turn-based orchestrator rather than sitting beside it, so one
    engine serves both a duplex session and an ordinary request. The
    dependency runs duplex -> turn-based and never the reverse, which is what
    keeps ``Orchestrator`` free of duplex code.
    """

    _native_duplex: Any = None

    def __new__(cls, *args: Any, **kwargs: Any) -> DuplexOrchestrator:
        if cls is DuplexOrchestrator and native_control() is not None:
            from vllm_omni.engine._native_duplex_orchestrator import RustDuplexOrchestrator

            return object.__new__(RustDuplexOrchestrator)
        return object.__new__(cls)

    def __init__(
        self,
        # Any: ``*args`` / ``**kwargs`` are forwarded verbatim to ``OrchestratorBase.__init__``.
        *args: Any,
        plugin: DuplexModelPlugin,
        duplex_session_config: DuplexSessionRuntimeConfig,
        model_config: ModelConfig | None = None,
        frontend_count: int = 1,
        frontend_index: int = 0,
        **kwargs: Any,
    ) -> None:
        native_duplex = _native_duplex_control()
        super().__init__(*args, **kwargs)
        self._native_duplex = native_duplex
        self.plugin = plugin
        self.duplex_session_config = duplex_session_config
        self.replica_placement: DuplexReplicaPlacement | None = None
        self._window_replicas: dict[str, tuple[int, Any]] = {}
        self._window_releases: dict[str, asyncio.Task] = {}
        admission_limit = None
        if duplex_session_config.replica_policy == "least_sessions":
            stage_replica_counts = [pool.num_replicas for pool in self.stage_pools]
            cap = duplex_session_config.max_sessions_per_replica
            assert cap is not None
            self.replica_placement = DuplexReplicaPlacement(
                stage_replica_counts=stage_replica_counts,
                max_sessions_per_replica=cap,
                replica_groups=duplex_session_config.replica_groups,
                frontend_count=frontend_count,
                frontend_index=frontend_index,
            )
            # Replicas that exited before READY never emit a runtime death notification.
            for stage_id, pool in enumerate(self.stage_pools):
                for replica_id, client in enumerate(pool.clients):
                    if client is None:
                        self.replica_placement.mark_unavailable(stage_id, replica_id)
            if frontend_count > 1:
                admission_limit = self.replica_placement.frontend_session_limit(duplex_session_config.max_sessions)
        self.session_manager = DuplexSessionManager(
            plugin=plugin,
            stage_port=self,
            output_sink=self.output_async_queue,
            result_sink=self.rpc_async_queue,
            runtime_config=self.duplex_session_config,
            model_config=model_config,
            admission_limit=admission_limit,
            log_stats=self.log_stats,
            tracer=self.tracer,
        )

    def duplex_stage_names(self) -> list[str]:
        """Each stage's model role (``thinker``, ``talker``, ...) for session stats."""
        names = []
        for stage_id, pool in enumerate(self.stage_pools):
            model_config = getattr(getattr(pool, "stage_vllm_config", None), "model_config", None)
            name = getattr(model_config, "model_stage", None)
            names.append(name if isinstance(name, str) and name else f"stage{stage_id}")
        return names

    def turn_controller_stage_id(self) -> int | None:
        """Return the stage id with ``duplex_plane_role == 'turn_controller'``, or None."""
        pipeline = getattr(self.plugin, "_pipeline_config", None)
        if pipeline is not None:
            for stage in getattr(pipeline, "stages", ()):
                if getattr(stage, "duplex_plane_role", "data") == "turn_controller":
                    return int(stage.stage_id)
        for stage_id, pool in enumerate(self.stage_pools):
            stage_cfg = getattr(pool, "stage_config", None)
            if getattr(stage_cfg, "duplex_plane_role", "data") == "turn_controller":
                return stage_id
            model_config = getattr(getattr(pool, "stage_vllm_config", None), "model_config", None)
            if getattr(model_config, "model_stage", None) == "turn_controller":
                return stage_id
        return None

    # ------------------------------------------------------------------ #
    # Template seams                                                     #
    # ------------------------------------------------------------------ #

    async def _dispatch_message(self, msg: EngineQueueMessage) -> bool:
        if self.session_manager.accepts(msg):
            self.session_manager.dispatch(msg)
            return True
        # Not a session message: it is an ordinary turn-based request.
        return await super()._dispatch_message(msg)

    # Any: ``Coroutine``'s send/yield parameters, as in the ``OrchestratorBase`` seam.
    def _background_tasks(self) -> list[Coroutine[Any, Any, None]]:
        return [self.session_manager.reaper_loop(self._shutdown_event)]

    async def _shutdown_extensions(self) -> None:
        await self.session_manager.shutdown()

    def _session_route(self, stage_id: int, req_state: OrchestratorRequestState) -> int | None:
        if self.replica_placement is None or not isinstance(req_state, DuplexOrchestratorRequestState):
            return None
        try:
            replica_id = self.replica_placement.route(req_state.session_id, stage_id)
        except DuplexSessionError as exc:
            raise StageUnavailableError(str(exc)) from exc
        if not self.stage_pools[stage_id].is_replica_available(replica_id):
            raise StageUnavailableError(f"stage {stage_id}: pinned duplex replica {replica_id} is unavailable")
        return replica_id

    def _prewarm_downstream_resumable(
        self, stage_id: int, entry_request: Any, req_state: OrchestratorRequestState
    ) -> bool:
        return super()._prewarm_downstream_resumable(stage_id, entry_request, req_state) or (
            req_state.session_owned
            and stage_id in self.plugin.resumable_downstream_stage_ids(stage_count=len(self.stage_pools))
        )

    async def _retire_replica(self, stage_id: int, replica_id: int, reason: str) -> None:
        """Mark a replica unavailable, stop dispatch to it, and fail its sessions.

        Shared by the in-process engine-death path and the membership-detach path so
        both reach the same placement/eviction/session-failure sequence.
        """
        owners = getattr(self, "_window_replicas", {})
        native = self._native_duplex
        if native is None:
            window_sessions = [sid for sid, (index, _) in owners.items() if stage_id == 0 and index == replica_id]
        else:
            window_sessions = native.window_sessions_on_retire(
                stage_id, replica_id, [(sid, index) for sid, (index, _) in owners.items()]
            )
        for sid in window_sessions:
            owners.pop(sid)
            release = self._window_releases.pop(sid, None)
            if release is not None:
                # A timed-out utility call still belongs to the retired client.
                if not release.cancel() and not release.cancelled():
                    release.exception()
        if self.replica_placement is None:
            if window_sessions:
                pool = self.stage_pools[stage_id]
                if 0 <= replica_id < pool.num_replicas and pool.clients[replica_id] is not None:
                    pool.evict_replica(replica_id)
                await self.session_manager.fail_sessions(window_sessions, reason=reason)
            return
        affected = set(self.replica_placement.mark_unavailable(stage_id, replica_id)) | set(window_sessions)
        pool = self.stage_pools[stage_id]
        if 0 <= replica_id < pool.num_replicas and pool.clients[replica_id] is not None:
            # Prevent dispatch before any cleanup await. Preserve request bindings
            # so the generic failure path can still attribute ordinary requests.
            pool.evict_replica(replica_id)
        await self.session_manager.fail_sessions(affected, reason=reason)

    async def _handle_dead_replica(
        self,
        stage_id: int,
        replica_id: int,
        error: EngineDeadError,
        *,
        failed_request_id: str | None = None,
    ) -> None:
        await self._retire_replica(
            stage_id,
            replica_id,
            f"Stage-{stage_id} replica-{replica_id} is unavailable: {error}",
        )
        await super()._handle_dead_replica(stage_id, replica_id, error, failed_request_id=failed_request_id)

    async def _on_replica_removed(self, stage_id: int, replica_id: int) -> None:
        """A replica left the pool (hub-reported detach), not necessarily an engine death."""
        await self._retire_replica(
            stage_id,
            replica_id,
            f"Stage-{stage_id} replica-{replica_id} left the pool",
        )

    def _on_stage_submitted(
        self,
        stage_id: int,
        request_id: str,
        replica_id: int,
        req_state: OrchestratorRequestState,
    ) -> None:
        del replica_id
        session_state, runner = self._session_target(req_state, request_id)
        if session_state is None or runner is None:
            return
        fence = session_state.fence
        assert fence is not None
        session_state.stage_fences[stage_id] = fence
        try:
            runner.session.bind_stage_request(stage_id, request_id, fence=fence)
        except DuplexFenceMismatchError:
            # The session already advanced past this request's epoch (cancel
            # raced the submit); the cancel path aborts the stale request id.
            logger.debug("[DuplexOrchestrator] stale stage binding ignored for %s stage-%s", request_id, stage_id)
            return
        stamp_stage_submit(session_state, stage_id, refresh=False)
        if session_state.request_timestamp <= 0.0:
            session_state.request_timestamp = session_state.stage_submit_ts[stage_id]
        self._register_running_request(session_state)
        self.session_manager.register_request(request_id, session_state.session_id)

    async def _intercept_stage_output(
        self,
        stage_id: int,
        replica_id: int,
        output: RequestOutput,
        req_state: OrchestratorRequestState,
        stage_metrics: StageRequestStats | None,
        submit_ts: float | None,
    ) -> bool:
        del replica_id, submit_ts
        request_id = output.request_id
        session_state, runner = self._session_target(req_state, request_id)
        segment = req_state.streaming.segment(stage_id)
        action, clear_output_finished, finished, attach_model_turn_id = self._intercept_decision(
            stage_id, output, req_state, session_state, runner, segment
        )
        if action == "not_session_owned" or session_state is None:
            return False
        if action == "drop":
            # Session gone: nothing may forward or reach a client.
            return True
        if action == "turn_controller":
            return runner.on_turn_controller_output(stage_id, output, request_id=request_id)
        if clear_output_finished:
            output.finished = False
        transcript = self.plugin.user_transcript(
            stage_id=stage_id,
            output=output,
            prompt=getattr(req_state, "prompt", None),
            finished=finished,
        )
        prompt = getattr(req_state, "prompt", None)
        info = prompt.get("additional_information") if isinstance(prompt, dict) else None
        item_id = info.get("realtime_item_id") if isinstance(info, dict) else None
        duplex_bridge = req_state.streaming.bridge_states.get("duplex", {})
        model_turn_id = duplex_bridge.get("model_turn_id") if isinstance(duplex_bridge, dict) else None
        assert session_state.fence is not None
        context = DuplexOutputContext(
            identity=DuplexRequestIdentity(
                session_id=session_state.session_id,
                fence=session_state.stage_fences.get(stage_id, session_state.fence),
            ),
            final_stage_id=req_state.final_stage_id,
            segment_finished=finished,
            segment_token_ids=tuple(segment.token_ids),
            segment_output_metadata=segment.output_metadata,
            perf_chunks=self._take_perf_chunks(session_state, stage_id),
            model_turn_id=model_turn_id if attach_model_turn_id and isinstance(model_turn_id, int) else None,
        )
        return runner.on_stage_output(
            stage_id,
            output,
            stage_metrics,
            request_id=request_id,
            context=context,
            streaming_context=req_state.streaming,
            input_transcript=transcript,
            input_item_id=item_id if isinstance(item_id, str) else None,
        )

    def _session_target(
        self, req_state: Any, request_id: str | None = None
    ) -> tuple[DuplexOrchestratorRequestState | None, Any]:
        """Return a fenced session request's state and live runner (``None`` when absent).

        ``request_id`` defaults to the state's own id.
        """
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return None, None
        return req_state, self.session_manager.runner_for_request_id(
            req_state.request_id if request_id is None else request_id
        )

    def _intercept_decision(
        self,
        stage_id: int,
        output: RequestOutput,
        req_state: OrchestratorRequestState,
        session_state: DuplexOrchestratorRequestState | None,
        runner: Any,
        segment: Any,
    ) -> tuple[str, bool, bool, bool]:
        """Return ``(action, clear_output_finished, segment_finished, attach_model_turn_id)``.

        ``action`` is ``not_session_owned``, ``drop`` (the session is gone),
        ``turn_controller`` or ``stage_output``.
        """
        streaming = req_state.streaming.enabled
        poll_segment_finished = getattr(output, "is_segment_finished", None)
        output_finished = getattr(output, "finished", False)
        native = self._native_duplex
        if native is not None:
            return native.intercept_stage_output(
                request_id=output.request_id,
                stage_id=stage_id,
                fenced=session_state is not None,
                runner_present=runner is not None,
                control_plane=session_state is not None and bool(session_state.is_control_plane),
                streaming_enabled=bool(streaming),
                poll_segment_finished=None if poll_segment_finished is None else bool(poll_segment_finished),
                segment_finished=bool(segment.finished),
                output_finished=bool(output_finished),
            )
        if session_state is None:
            return "not_session_owned", False, False, False
        if runner is None:
            return "drop", False, False, False
        if session_state.is_control_plane or duplex_is_turn_controller_request(output.request_id):
            return "turn_controller", False, False, False
        # A codec segment stop is not the utterance. Clear RequestOutput.finished
        # only when THIS poll is a segment park. Leave it for a real request-end
        # (is_segment_finished is false on that poll), including when
        # streaming.segments still holds a leftover True from an earlier sentence.
        if poll_segment_finished is None:
            poll_segment_finished = bool(streaming and segment.finished)
        else:
            poll_segment_finished = bool(poll_segment_finished)
        clear_output_finished = bool(streaming and poll_segment_finished and output_finished)
        finished = bool(output_finished and not clear_output_finished) or (streaming and poll_segment_finished)
        return "stage_output", clear_output_finished, finished, stage_id == 0

    def _collect_duplex_stage_work(
        self,
        stage_id: int,
        eco: Any,
        req_state: OrchestratorRequestState,
    ) -> None:
        if not isinstance(req_state, DuplexOrchestratorRequestState):
            return
        rows = stage_work_rows(eco.stage_work)
        if not rows:
            return
        runner = self.session_manager.runners.get(req_state.session_id)
        if runner is not None:
            # Now, not with a later session output: the step may never produce one.
            runner.on_stage_work([(stage_id, *row) for row in rows])
        req_state.pending_perf_chunks.setdefault(stage_id, set()).update((row[0], row[1]) for row in rows)
        # The recorder puts the producing step's chunk last.
        req_state.stage_output_chunks[stage_id] = (rows[-1][0], rows[-1][1])

    @staticmethod
    def _take_perf_chunks(req_state: DuplexOrchestratorRequestState, stage_id: int) -> frozenset[tuple[int, int]]:
        """The chunks a session output of ``stage_id`` finishes handling for.

        Those with spans since the stage's last output, plus its producing chunk:
        outputs and raw outputs need not pair one to one.
        """
        chunks = req_state.pending_perf_chunks.pop(stage_id, set())
        output_chunk = req_state.stage_output_chunks.get(stage_id)
        if output_chunk is not None:
            chunks.add(output_chunk)
        return frozenset(chunks)

    def _annotate_next_stage_inputs(
        self,
        src_stage_id: int,
        req_state: OrchestratorRequestState,
        next_inputs: list[Any],
    ) -> None:
        """Carry the source step's chunk id into the forwarded duplex envelope (RFC #8325)."""
        if not isinstance(req_state, DuplexOrchestratorRequestState):
            return
        chunk = req_state.stage_output_chunks.get(src_stage_id)
        if chunk is None:
            return
        for index, next_input in enumerate(next_inputs):
            if isinstance(next_input, dict):
                next_inputs[index] = with_perf_chunk(next_input, chunk)

    async def _report_duplex_session_request_error(
        self,
        stage_id: int,
        replica_id: int | None,
        eco: OmniEngineCoreOutput,
        req_state: OrchestratorRequestState,
    ) -> bool:
        native = self._native_duplex
        if native is not None:
            error = native.session_request_error(
                session_owned=bool(req_state.session_owned),
                error_finish=getattr(eco, "finish_reason", None) == FinishReason.ERROR,
                segment_finished=bool(getattr(eco, "is_segment_finished", False)),
                stop_reason=getattr(eco, "stop_reason", None),
            )
        elif (
            not req_state.session_owned
            or getattr(eco, "finish_reason", None) != FinishReason.ERROR
            # Segment boundaries do not terminate a resumable request. Context
            # overflow emits a separate terminal ERROR with is_segment_finished=False.
            or getattr(eco, "is_segment_finished", False)
        ):
            error = None
        else:
            reason = getattr(eco, "stop_reason", None)
            error = reason if isinstance(reason, str) and reason else "duplex session request failed"
        if error is None:
            return False
        # Duplex sessions receive session events, not the ordinary request queue's
        # ErrorMessage. Close a resident session before another append can recreate
        # its finished stage request without the model's voice/persona prefill.
        return await self._handle_forward_failure(req_state.request_id, stage_id, req_state, RuntimeError(error))

    def _stamp_poll_segment_finished(
        self, stage_id: int, raw_outputs: OmniEngineCoreOutputs, processed: list[RequestOutput]
    ) -> None:
        """Bind this poll's ``is_segment_finished`` onto processed outputs.

        Also copies ``segment_generation`` so sentence-TTS park can tell a
        leftover 2150 from the next utterance. Intercept must not read a leftover
        ``streaming.segments[stage].finished`` from an earlier sentence park. A
        real request-end eco (``finish_reason`` set, ``is_segment_finished=False``)
        wins over a later eco in the same poll so ``RequestOutput.finished`` is
        not stripped before ``response.done``.
        """
        records = [
            (
                eco.request_id,
                bool(getattr(eco, "is_segment_finished", False)),
                getattr(eco, "segment_generation", None),
                getattr(eco, "finish_reason", None) is not None,
            )
            for eco in getattr(raw_outputs, "outputs", ()) or ()
            if isinstance(getattr(eco, "request_id", None), str)
        ]
        stamps = self._poll_stamps(records)
        for output in processed:
            rid = getattr(output, "request_id", None)
            if not isinstance(rid, str):
                continue
            this_poll_segment, generation, request_end = stamps.get(rid, (False, None, False))
            setattr(output, "is_segment_finished", this_poll_segment)
            if generation is not None:
                setattr(output, "segment_generation", generation)
            if not request_end:
                continue
            req_state = self.request_states.get(rid)
            if req_state is None or not req_state.streaming.enabled:
                continue
            snap = req_state.streaming.segments.get(stage_id)
            if snap is not None:
                snap.finished = False

    def _poll_stamps(self, records: list[tuple[str, bool, Any, bool]]) -> dict[str, tuple[bool, int | None, bool]]:
        """Return each request's ``(segment_finished, segment_generation, request_end)`` stamp.

        ``records`` are one poll's ``(request_id, segment_finished, segment_generation,
        has_finish_reason)`` in order.
        """
        native = self._native_duplex
        if native is not None:
            return native.stamp_poll(records)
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

    def _note_routed_stage_output(
        self,
        stage_id: int,
        output: object,
        req_state: OrchestratorRequestState,
    ) -> None:
        native = self._native_duplex
        if native is not None:
            routed = native.routes_final_finished(
                req_state, stage_id=stage_id, output_finished=bool(getattr(output, "finished", False))
            )
        else:
            final_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
            routed = req_state.session_owned and stage_id in final_ids and getattr(output, "finished", False)
        if routed:
            req_state.routed_final_finished = True

    async def _finish_session_owned_raw_terminal(
        self,
        stage_id: int,
        replica_id: int,
        request_id: str,
        req_state: OrchestratorRequestState,
        pool: StagePool,
    ) -> None:
        """Route a swallowed duplex request-end through the session interceptor.

        Segment parks never reach ``_finish_raw_terminal_requests``. Skip when a
        processed final output already kept ``finished=True``. Do not put the
        empty fallback on the client queue and do not cleanup here: the mailbox
        still has to project ``response.done``.
        """
        native = self._native_duplex
        if native is not None:
            routes = native.routes_raw_terminal(req_state, pool_final_output=bool(pool.final_output))
        else:
            final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
            routes = (
                not req_state.routed_final_finished
                and bool(pool.final_output)
                and final_output_stage_ids.issubset(req_state.finished_final_output_stage_ids)
            )
        if not routes:
            return
        final_output_type = getattr(pool.stage_client, "final_output_type", None)
        logger.info(
            "[Orchestrator] req=%s stage-%s session raw terminal produced no processed "
            "terminal; routing empty %s output through intercept",
            request_id,
            stage_id,
            final_output_type or "text",
        )
        terminal_output = OmniRequestOutput.from_stage_output(
            _build_terminal_empty_output(
                request_id,
                final_output_type=final_output_type,
                audio_sample_rate=pool._infer_audio_sample_rate(),
            ),
            request_id=request_id,
            finished=True,
            stage_id=stage_id,
            final_output_type=final_output_type if isinstance(final_output_type, str) else "audio",
        )
        completion = next(iter(terminal_output.outputs or ()), None)
        mm = getattr(completion, "multimodal_output", None)
        if mm:
            terminal_output._multimodal_output = mm
        setattr(terminal_output, "is_segment_finished", False)
        await self._route_output(stage_id, replica_id, terminal_output, req_state, None)

    async def _handle_forward_failure(
        self,
        req_id: str,
        next_stage_id: int,
        req_state: OrchestratorRequestState,
        exc: BaseException,
    ) -> bool:
        if not req_state.session_owned:
            return False
        # Resumable resident Stage0: stage failure closes the session.
        # Ephemeral turn-commit: free this turn's stages without tearing down WS.
        native = self._native_duplex
        may_close_session = (
            not duplex_is_auxiliary_request(req_id) if native is None else native.failure_may_close_session(req_id)
        )
        close_session = (
            may_close_session
            and self.plugin.capabilities(
                max_sessions=self.duplex_session_config.max_sessions
            ).supports_core_resumable_request
        )
        runner = self.session_manager.runner_for_request_id(req_id)
        if runner is not None:
            runner.on_stage_failure(next_stage_id, exc, request_id=req_id)
        await self._cleanup_request_ids(
            [req_id, *self._cfg_tracker.cleanup_parent(req_id)],
            abort=True,
            release_owners=close_session,
            trace_error=type(exc).__name__,
        )
        return True

    async def _cleanup_request_ids(
        self,
        request_ids: list[str],
        *,
        abort: bool = False,
        release_owners: bool = False,
        trace_error: str | None = None,
    ) -> list[OutputMessage]:
        if not request_ids:
            return []
        cleanup_ids = self._cleanup_order(request_ids)
        closing_session_ids: list[str] = []
        if release_owners:
            closed_sessions = self.session_manager.close_sessions_for_request_ids(
                cleanup_ids,
                abort=abort,
                cleanup_in_progress=True,
            )
            closing_session_ids.extend(closed_sessions)
            stale_ids: list[str] = []
            for session_id, stale_request_ids in closed_sessions.items():
                logger.info(
                    "[DuplexOrchestrator] closed duplex session %s while cleaning failed request ids %s",
                    session_id,
                    stale_request_ids,
                )
                stale_ids.extend(stale_request_ids)
            cleanup_ids = self._cleanup_order(cleanup_ids, stale_ids)
        try:
            outputs = await super()._cleanup_request_ids(
                cleanup_ids, abort=abort, release_owners=release_owners, trace_error=trace_error
            )
            if closing_session_ids:
                await self.session_manager.finalize_closed_sessions(closing_session_ids)
        except BaseException:
            if closing_session_ids:
                self.session_manager.defer_request_cleanups(closing_session_ids)
            raise
        for request_id in cleanup_ids:
            if self._native_registry is None or request_id not in self._native_registry:
                self.session_manager.unregister_request(request_id)
        return outputs

    def _cleanup_order(self, request_ids: Iterable[str], stale_request_ids: Iterable[str] = ()) -> list[str]:
        """First-seen order of ``request_ids`` followed by closed sessions' stale ids."""
        native = self._native_duplex
        if native is not None:
            return native.cleanup_request_ids(list(request_ids), list(stale_request_ids))
        return list(dict.fromkeys([*request_ids, *stale_request_ids]))

    def _data_plane_request_ids(self, request_ids: Iterable[str], *, dedup: bool) -> list[str]:
        """Request ids a data-plane cleanup or abort may touch; control-plane sidecars stay alive."""
        native = self._native_duplex
        if native is not None:
            return native.data_plane_request_ids(list(request_ids), dedup=dedup)
        candidates = dict.fromkeys(request_ids) if dedup else request_ids
        return [rid for rid in candidates if not duplex_is_turn_controller_request(rid)]

    # ------------------------------------------------------------------ #
    # DuplexStagePort                                                    #
    # ------------------------------------------------------------------ #

    @property
    def stage_count(self) -> int:
        return len(self.stage_pools)

    def check_session_availability(self, session_id: str) -> None:
        if self.replica_placement is not None:
            self.replica_placement.check_session_availability(session_id)

    def reserve_session(self, session_id: str) -> None:
        if self.replica_placement is None:
            return
        try:
            reservation = self.replica_placement.reserve(session_id)
        except DuplexSessionError as exc:
            if exc.code == "resource_exhausted":
                self.reject_session("replica_capacity_exhausted")
            raise
        try:
            snapshot = self.replica_placement.snapshot()
            occupancy = {
                stage: snapshot["reserved"][(stage, replica)] for stage, replica in reservation.replicas.items()
            }
            logger.info(
                "duplex_session_placement session_id=%s group=%s replicas=%s reserved=%s",
                session_id,
                reservation.group_id,
                dict(reservation.replicas),
                occupancy,
            )
            self._update_placement_metrics()
        except BaseException:
            self.replica_placement.release(session_id)
            raise

    async def release_session_window(self, session_id: str) -> None:
        # Session expiry and runtime failure can bypass graceful runner.close.
        # Sidecars outlive data-plane epochs, never the session admission.
        # An exception leaves ownership with the manager's cleanup retry.
        if self._native_registry is None:
            sidecars = [
                rid
                for rid, state in self.request_states.items()
                if isinstance(state, DuplexOrchestratorRequestState)
                and state.is_control_plane
                and state.session_id == session_id
            ]
        else:
            sidecars = self._native_registry.session_sidecars(session_id)
        for rid in sidecars:
            await self.close_turn_controller(rid, abort=True)
        owners = getattr(self, "_window_replicas", {})
        owner = owners.get(session_id)
        if owner is None:
            return
        replica, client = owner
        pool = self.stage_pools[0]
        if replica < len(pool.clients) and pool.clients[replica] is client:
            release = self._window_releases.get(session_id)
            if release is None:
                release = asyncio.create_task(client.call_utility_async("omni_release_session_window", session_id))
                self._window_releases[session_id] = release
            try:
                done, _ = await asyncio.wait((release,), timeout=pool.RELEASE_RPC_TIMEOUT_S)
                if owners.get(session_id) is owner:
                    if not done:
                        raise TimeoutError(f"Timed out releasing the Stage-0 window for {session_id}")
                    release.result()
            finally:
                if release.done() and self._window_releases.get(session_id) is release:
                    self._window_releases.pop(session_id)
        if owners.get(session_id) is owner:
            owners.pop(session_id)

    def release_session(self, session_id: str) -> None:
        if self.replica_placement is not None:
            self.replica_placement.release(session_id)
            self._update_placement_metrics()

    def reject_session(self, reason: str) -> None:
        if self.replica_placement is not None and self._prom_metrics is not None:
            self._prom_metrics.inc_duplex_admission_rejected(reason)

    def _update_placement_metrics(self) -> None:
        if self.replica_placement is not None and self._prom_metrics is not None:
            for (stage, replica), reserved in self.replica_placement.snapshot()["reserved"].items():
                self._prom_metrics.set_duplex_reserved_sessions(stage, replica, reserved)

    def sampling_defaults(self) -> tuple[object, ...]:
        defaults = []
        for pool in self.stage_pools:
            client = pool.stage_client
            if client is None:
                # Every replica of this stage was evicted (engine core died); a
                # session cannot be admitted until the deployment is restarted.
                raise RuntimeError(f"stage {pool.stage_id} has no live replica")
            defaults.append(client.default_sampling_params)
        return tuple(defaults)

    def _stage_receives_async_chunks(self, stage_id: int) -> bool:
        """Whether a stage's connector supplies its runtime inputs.

        Stages with a custom orchestrator input processor must be fed via
        process_engine_inputs, not zero-prewarm + connector chunks. Codec edges
        without a custom processor still use async chunk transport.
        """
        pool = self.stage_pools[stage_id]
        client = getattr(pool, "stage_client", None)
        if client is not None and getattr(client, "custom_process_input_func", None) is not None:
            return False
        return super()._stage_receives_async_chunks(stage_id)

    @staticmethod
    def _sync_bridge_state(
        request_state: OrchestratorRequestState,
        context: DuplexStageRequestContext,
        *,
        native: Any = None,
    ) -> None:
        duplex_state = request_state.streaming.bridge_states.setdefault("duplex", {})
        if not isinstance(duplex_state, dict):
            duplex_state = {}
            request_state.streaming.bridge_states["duplex"] = duplex_state
        previous_epoch = duplex_state.get("epoch")
        current_model_turn_id = duplex_state.get("model_turn_id")
        if native is not None:
            catch_up = native.model_turn_catch_up(
                current_model_turn_id if isinstance(current_model_turn_id, int) else None,
                previous_epoch == context.fence.epoch,
                context.fence.turn_id,
            )
        else:
            catch_up = (
                not isinstance(current_model_turn_id, int)
                or previous_epoch != context.fence.epoch
                or current_model_turn_id < context.fence.turn_id
            )
        if catch_up:
            # A safety boundary can close a response before the model emits
            # its normal turn_eos. Catch up the engine-owned identity when the
            # next fenced append starts.
            duplex_state["model_turn_id"] = context.fence.turn_id
        duplex_state.update(
            {
                "session_id": context.session_id,
                "fence": context.fence,
                "epoch": context.fence.epoch,
                "turn_id": context.fence.turn_id,
                "session_config": dict(context.session_config),
                "runtime_config": dict(context.runtime_config),
            }
        )

    def ensure_request(self, context: DuplexStageRequestContext) -> None:
        if self.replica_placement is not None:
            replica_id = self.replica_placement.route(context.session_id, context.stage_id)
            if not self.stage_pools[context.stage_id].is_replica_available(replica_id):
                raise StageUnavailableError(f"stage {context.stage_id}: pinned duplex replica is unavailable")
        request_state = self.request_states.get(context.request_id)
        if request_state is None:
            session_trace = self.session_manager.session_traces.get(context.session_id)
            request_state = DuplexOrchestratorRequestState(
                request_id=context.request_id,
                prompt=None,
                sampling_params_list=list(context.sampling_params),
                final_stage_id=context.final_stage_id,
                entry_stage_id=context.stage_id,
                request_timestamp=_time.time(),
                session_owned=True,
                session_id=context.session_id,
                fence=context.fence,
                config_generation=context.config_generation,
                # Resumable stage resources survive turns, so their parent is the session.
                trace=RequestTrace(self.tracer, context.request_id, session_trace.headers())
                if self.tracer is not None and session_trace is not None
                else None,
            )
            self.request_states[context.request_id] = request_state
        elif isinstance(request_state, DuplexOrchestratorRequestState):
            if request_state.config_generation != context.config_generation:
                request_state.sampling_params_list = list(context.sampling_params)
                request_state.config_generation = context.config_generation
            request_state.session_id = context.session_id
            request_state.fence = context.fence
            if self._native_registry is not None:
                self._native_registry.refresh(context.request_id)
            if request_state.request_timestamp <= 0.0:
                request_state.request_timestamp = _time.time()
        else:
            raise RuntimeError(f"request {context.request_id} is not session-owned")
        self._sync_bridge_state(request_state, context, native=self._native_duplex)
        self.session_manager.register_request(context.request_id, context.session_id)

    def _upgrade_processed_stage_request(self, request, raw_prompt):
        request = super()._upgrade_processed_stage_request(request, raw_prompt)
        if not self.plugin.capabilities(
            max_sessions=self.duplex_session_config.max_sessions
        ).supports_core_resumable_request and not isinstance(request, OmniEngineCoreRequest):
            request = OmniEngineCoreRequest.from_request(request)
        return request

    async def _build_next_stage_request(self, req_id, next_stage_id, next_input, params, **kwargs):
        state = self.request_states.get(req_id)
        if (
            self.replica_placement is not None
            and isinstance(state, DuplexOrchestratorRequestState)
            and isinstance(next_input, dict)
            and next_input.get("multi_modal_data")
            and not self._next_stage_input_is_tokens(next_input)
        ):
            # Keep the shared sender cache scoped to the session's pinned receiver.
            # The base builder performs scoping off-loop before input processing.
            replica_id = self.stage_pools[next_stage_id].get_bound_replica_id(req_id)
            if replica_id is None:
                raise StageUnavailableError(f"stage {next_stage_id}: duplex input has no pinned replica")
            kwargs["replica_id"] = replica_id
        return await super()._build_next_stage_request(req_id, next_stage_id, next_input, params, **kwargs)

    def _process_stage_inputs_in_worker(
        self, stage_id: int, *, validate_input_tokens: Callable[[int], None] | None = None, **kwargs: Any
    ) -> EngineCoreRequest:
        """Own duplex renderer adaptation inside the shared, joined worker.

        Render once before backend length admission, preserving exact recoverable
        capacity errors and reusing the engine input's multimodal features.
        """
        if validate_input_tokens is None:
            return super()._process_stage_inputs_in_worker(stage_id, **kwargs)
        processor = self._get_stage_input_processor(stage_id)
        prompt = kwargs["prompt"]
        if isinstance(prompt, dict) and "type" in prompt:
            engine_input = prompt
        else:
            parsed = parse_model_prompt(processor.model_config, prompt)
            params = processor.renderer.default_cmpl_tok_params.with_kwargs(**(kwargs.get("tokenization_kwargs") or {}))
            # The renderer's early length check would hide our
            # recoverable error (and can truncate counting at cap+1).
            # Change only this request; the callback checks the full
            # expanded count before normal backend validation.
            params = replace(params, max_total_tokens=None)
            (engine_input,) = processor.renderer.render_cmpl([parsed], params)
        _, decoder = split_enc_dec_input(engine_input)
        validate_input_tokens(
            length_from_prompt_token_ids_or_embeds(decoder.get("prompt_token_ids"), decoder.get("prompt_embeds"))
        )
        return processor.process_inputs(**{**kwargs, "prompt": engine_input})

    @staticmethod
    def _input_capacity_validator(capacity: DuplexInputCapacity) -> Callable[[int], None]:
        """Enforce model-supplied limits on already expanded engine input."""

        def validate(input_tokens: int) -> None:
            if input_tokens + capacity.reserved_output_tokens > capacity.max_context_tokens:
                raise DuplexInputCapacityError(
                    f"History context needs {input_tokens} input tokens and "
                    f"{capacity.reserved_output_tokens} reserved output tokens; "
                    f"the context limit is {capacity.max_context_tokens}. "
                    "Delete source items or select an explicit history policy."
                )

        return validate

    async def submit(self, submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
        context = submission.context
        input_guard = nullcontext() if submission.resumable else self._stage_input_submission(context.stage_id)
        async with input_guard as mark_submitting:
            request_state = self.request_states.get(context.request_id)
            if not isinstance(request_state, DuplexOrchestratorRequestState):
                raise RuntimeError(f"duplex request was not preregistered: {context.request_id}")
            pinned_replica_id = self._session_route(context.stage_id, request_state)
            pool = self.stage_pools[context.stage_id]
            model_config = getattr(getattr(pool, "stage_vllm_config", None), "model_config", None)
            keeps_window = (
                context.stage_id == 0
                and submission.resumable
                and isinstance(getattr(model_config, "scheduler_window_policy", None), str)
                and duplex_window_replay_enabled(submission.prompt.get("model_intermediate_buffer"))
            )
            if keeps_window:
                owner = self._window_replicas.get(context.session_id)
                if owner is not None:
                    pinned_replica_id, client = owner
                    if pool.clients[pinned_replica_id] is not client or not pool.is_replica_available(
                        pinned_replica_id
                    ):
                        raise StageUnavailableError(f"duplex window owner for {context.session_id} is unavailable")
                else:
                    if pinned_replica_id is None:
                        pinned_replica_id = await pool.pick(context.request_id)
                    client = pool.clients[pinned_replica_id]
                    # Independently managed workers may outlive a detached client.
                    # Only a process this deployment owns can hold a durable lease.
                    if getattr(getattr(client, "resources", None), "engine_manager", None) is not None:
                        self._window_replicas[context.session_id] = (pinned_replica_id, client)
            if pinned_replica_id is not None:
                pool.bind_request_to_replica(context.request_id, pinned_replica_id)
            route_kwargs: dict[str, Any] = {} if pinned_replica_id is None else {"pinned_replica_id": pinned_replica_id}
            request_state.streaming.enabled = submission.resumable
            if submission.resumable:
                prompt_dict = dict(submission.prompt)
                has_precomputed = (
                    prompt_dict.get("prompt_token_ids") is not None or prompt_dict.get("prompt_embeds") is not None
                )
                if has_precomputed:
                    request = build_engine_core_request_from_tokens(
                        request_id=context.request_id,
                        prompt=prompt_dict,
                        params=context.stage_sampling_params,
                        model_config=self.stage_pools[context.stage_id].stage_vllm_config.model_config,
                        resumable=True,
                    )
                else:
                    # Preserve additional_information (e.g. TTS speaker/model metadata)
                    # without leaking Stage0's model_intermediate_buffer downstream.
                    addl_info = prompt_dict.get("additional_information")
                    if isinstance(addl_info, dict):
                        request_state.prompt = {"additional_information": dict(addl_info)}
                    validation = (
                        {}
                        if submission.input_capacity is None
                        else {"validate_input_tokens": self._input_capacity_validator(submission.input_capacity)}
                    )
                    request = await self._build_next_stage_request(
                        context.request_id,
                        context.stage_id,
                        prompt_dict,
                        context.stage_sampling_params,
                        resumable=True,
                        **validation,
                    )
                    if self.request_states.get(context.request_id) is not request_state:
                        raise RuntimeError("duplex request cancelled during input preprocessing")
                if keeps_window and isinstance(request.model_intermediate_buffer, dict):
                    duplex = request.model_intermediate_buffer.get("duplex")
                    if isinstance(duplex, dict):
                        duplex["session_window_owned"] = context.session_id in self._window_replicas
                if has_precomputed and submission.input_capacity is not None:
                    self._input_capacity_validator(submission.input_capacity)(
                        length_from_prompt_token_ids_or_embeds(request.prompt_token_ids, request.prompt_embeds)
                    )
            else:
                # Keep raw Stage0 prompt (additional_information / multi_modal_data) for
                # stage input processors via process_engine_inputs. Resumable requests
                # leave it unset: their prompt is one append with Stage0's duplex
                # buffer, which the async-chunk prewarm would copy downstream.
                request_state.prompt = dict(submission.prompt)
                # Use the ordinary multimodal input processor for turn-model plugins.
                # Its CPU preprocessing runs off the session/orchestrator event loop.
                validation = (
                    {}
                    if submission.input_capacity is None
                    else {"validate_input_tokens": self._input_capacity_validator(submission.input_capacity)}
                )
                request = await self._build_next_stage_request(
                    context.request_id,
                    context.stage_id,
                    dict(submission.prompt),
                    context.stage_sampling_params,
                    resumable=False,
                    **validation,
                )
                if self.request_states.get(context.request_id) is not request_state:
                    raise RuntimeError("duplex request cancelled during input preprocessing")
            request.external_req_id = request.request_id
            mm_features = getattr(request, "mm_features", None)
            if mm_features is not None:
                request_state.mm_features = mm_features
            pool = self.stage_pools[context.stage_id]
            if mark_submitting is not None:
                mark_submitting()
            stamp_downstream_stage_submit(
                request_state,
                context.stage_id,
                pool,
                already_submitted=submission.already_submitted,
                after_submit=False,
            )
            try:
                if submission.already_submitted:
                    if not submission.resumable:
                        raise RuntimeError(f"ephemeral duplex request cannot submit_update: {context.request_id}")
                    replica_id = await pool.submit_update(context.request_id, request_state, request, **route_kwargs)
                else:
                    replica_id = await pool.submit_initial(
                        context.request_id,
                        request_state,
                        request,
                        prompt_text=None,
                        **route_kwargs,
                    )
            except EngineDeadError as exc:
                if pinned_replica_id is not None:
                    await self._handle_dead_replica(context.stage_id, pinned_replica_id, exc)
                raise
            stamp_downstream_stage_submit(
                request_state,
                context.stage_id,
                pool,
                already_submitted=submission.already_submitted,
                after_submit=True,
            )

        # The current-stage send has completed. Downstream prewarm
        # must not hold up another session's use of this stage's sender cache.
        native = self._native_duplex
        if native is None:
            may_prewarm = (
                not submission.already_submitted
                and self.async_chunk
                and context.stage_id == request_state.entry_stage_id
                and request_state.final_stage_id > context.stage_id
            )
        else:
            may_prewarm = native.may_prewarm_downstream(
                already_submitted=bool(submission.already_submitted),
                async_chunk=bool(self.async_chunk),
                stage_id=context.stage_id,
                entry_stage_id=request_state.entry_stage_id,
                final_stage_id=request_state.final_stage_id,
            )
        if may_prewarm and self.plugin.prewarms_downstream_stages(context.request_id):
            if self._isolates_draining_requests():
                draining = self.plugin.draining_stage_ids(stage_count=len(self.stage_pools))
                draining_ids = [sid for sid in draining if isinstance(sid, int)] if draining else []
                if draining_ids:
                    self._bind_downstream_workers(request_state, min(draining_ids))
            prewarmed = await self._prewarm_async_chunk_stages(context.request_id, request, request_state)
            if not prewarmed:
                # The prewarm already failed the request, aborted it and
                # popped its state; the runner turns this into an append
                # error instead of writing onto an orphaned object.
                raise RuntimeError(
                    f"async-chunk prewarm failed for duplex request {context.request_id}; the request was aborted"
                )
        request_state.stage_fences[context.stage_id] = context.fence
        now = _time.time()
        request_state.request_timestamp = now
        self._register_running_request(request_state)
        return DuplexStageSubmissionResult(
            request_id=context.request_id,
            stage_id=context.stage_id,
            replica_id=replica_id,
        )

    def _isolates_draining_requests(self) -> bool:
        """Whether the active plugin explicitly opts into per-turn downstream worker IDs."""
        return getattr(self.plugin, "isolate_draining_requests", False) is True

    def _is_auxiliary_stage(self, stage_id: int) -> bool:
        """Return whether ``stage_id`` is a duplex control-plane sidecar stage (e.g. turn controller)."""
        if stage_id < 0 or stage_id >= len(self.stage_pools):
            return False
        pool = self.stage_pools[stage_id]
        stage_cfg = getattr(pool, "stage_config", None)
        if getattr(stage_cfg, "duplex_plane_role", "data") == "turn_controller":
            return True
        model_config = getattr(getattr(pool, "stage_vllm_config", None), "model_config", None)
        return getattr(model_config, "model_stage", None) == "turn_controller"

    def _turn_scoped_stages(self, first_stage_id: int, final_stage_id: int) -> list[int]:
        """Non-auxiliary stages from ``first_stage_id`` through ``final_stage_id``, in order."""
        native = self._native_duplex
        if native is not None:
            auxiliary = {stage_id for stage_id in range(len(self.stage_pools)) if self._is_auxiliary_stage(stage_id)}
            return native.turn_scoped_stages(first_stage_id, final_stage_id, auxiliary)
        return [
            stage_id for stage_id in range(first_stage_id, final_stage_id + 1) if not self._is_auxiliary_stage(stage_id)
        ]

    def _plan_partial_forward(
        self, stage_id: int, plan: PartialStageForward, *, queue_close_after: bool
    ) -> tuple[int, bool, bool]:
        """Return ``(source_stage_id, deferred, is_final_update)`` of ``plan`` produced at ``stage_id``.

        A ``None`` plan source is the producing stage. A deferred plan forwards
        from another stage after this poll is routed. A queued close follow-up
        carries the end of the stream.
        """
        native = self._native_duplex
        if native is not None:
            return native.plan_partial_forward(
                stage_id, plan.source_stage_id, bool(plan.is_final_update), bool(queue_close_after)
            )
        source_stage_id = stage_id if plan.source_stage_id is None else plan.source_stage_id
        return source_stage_id, source_stage_id != stage_id, plan.is_final_update and not queue_close_after

    def _partial_forward_restarts(self, target_stage: int, req_state: OrchestratorRequestState) -> bool:
        """Whether turn-scoped downstream stages restart before a partial forward to ``target_stage``."""
        native = self._native_duplex
        if native is not None:
            return native.partial_forward_restart(
                req_state,
                target_stage_id=target_stage,
                async_chunk=bool(self.async_chunk),
                downstream_stage_ids=self._native_graph_policy().prewarm_stages(target_stage, req_state.final_stage_id),
                receives_async_chunks=self._stage_receives_async_chunks,
            )
        return target_stage in req_state.finished_stage_ids or (
            self.async_chunk
            and target_stage not in req_state.stage_submit_ts
            and any(
                self._stage_receives_async_chunks(stage_idx)
                and stage_idx not in req_state.stage_submit_ts
                and not self._is_auxiliary_stage(stage_idx)
                for stage_idx in range(target_stage + 1, req_state.final_stage_id + 1)
            )
        )

    def _partial_forward_source_replica(
        self,
        source_stage_id: int,
        req_state: OrchestratorRequestState,
        poll_replica_id: int,
    ) -> int:
        """Replica of ``source_stage_id``. The poll replica may belong to another stage."""
        bound = self.stage_pools[source_stage_id].get_bound_replica_id(req_state.request_id)
        return poll_replica_id if bound is None else bound

    def _bind_downstream_workers(self, req_state: DuplexOrchestratorRequestState, first_stage: int) -> None:
        """Share one physical ID across a freshly admitted connector chain."""
        worker_id = f"{req_state.request_id}.g.{uuid4().hex}"
        for stage_id in self._turn_scoped_stages(first_stage, req_state.final_stage_id):
            self.stage_pools[stage_id].bind_worker_request_id(req_state.request_id, worker_id)
            req_state.downstream_worker_ids[stage_id] = worker_id

    async def _process_llm_stage_outputs(
        self, stage_id: int, replica_id: int, raw_outputs: Any, raw_terminal_request_ids: set[str]
    ) -> list[Any]:
        # Check at dispatch, not read time: an old batch may have been sitting
        # in the event-driven ready queue when the previous turn was aborted.
        if not self._isolates_draining_requests():
            return await super()._process_llm_stage_outputs(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        native = self._native_duplex
        live = []
        for eco in raw_outputs.outputs:
            worker_id = eco.request_id
            if native is not None:
                logical_id = native.draining_logical_id(worker_id)
            else:
                head, sep, _ = worker_id.rpartition(".g.")
                logical_id = head if sep and head.startswith("duplex-s.") else None
            if logical_id is not None:
                state = self.request_states.get(logical_id)
                if not isinstance(state, DuplexOrchestratorRequestState):
                    continue
                if state.downstream_worker_ids.get(stage_id) != worker_id:
                    continue
                eco.request_id = logical_id
            live.append(eco)
        raw_outputs.outputs = live
        return await super()._process_llm_stage_outputs(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)

    def _partial_forward_guard(self, state: OrchestratorRequestState) -> tuple[object, object]:
        registry = self._native_registry
        rid = state.request_id
        token = registry.generation(rid) if registry is not None else self.request_states.get(rid)
        return token, getattr(state, "fence", None)

    def _partial_forward_current(self, state: OrchestratorRequestState, guard: tuple[object, object]) -> bool:
        """Check both registration and turn after an awaited stage operation."""
        token, fence = guard
        if self._native_registry is not None and fence != getattr(state, "fence", None):
            return False
        current = self.request_states.get(state.request_id)
        if current is None:
            return token is None
        if current is not state:
            return False
        registry = self._native_registry
        return token is current if registry is None else bool(registry.is_current(state.request_id, token))

    async def _submit_partial_stage_forward(
        self,
        plan: PartialStageForward,
        *,
        source_stage_id: int,
        is_final_update: bool,
        replica_id: int,
        req_state: OrchestratorRequestState,
    ) -> None:
        """Submit ``plan`` (and an optional close follow-up) from ``source_stage_id``.

        The orchestrator owns this await so abort cancels the submit with the
        poll, and a failed submit surfaces instead of a fire-and-forget task.
        Steps after an await run only while ``req_state`` is still current, so a
        failed or rebound request is neither prewarmed nor submitted again.
        """
        guard = self._partial_forward_guard(req_state)
        target_stage = self._resolve_next_stage_id(source_stage_id, plan.target_stage_id)
        if self._partial_forward_restarts(target_stage, req_state):
            # Resumable upstream stage (e.g. Fish Thinker) starting a new turn after
            # non-resumable downstream TTS/DAC stages finished or were cancelled on a
            # prior turn: abort any still-open downstream stage, clear stale markers,
            # and freshly prewarm downstream async-chunk stages.
            await self.abort_downstream_stages(req_state.request_id, from_stage_id=target_stage)
            if self.async_chunk and self._partial_forward_current(req_state, guard):
                from types import SimpleNamespace as _SimpleNamespace

                if self._isolates_draining_requests() and isinstance(req_state, DuplexOrchestratorRequestState):
                    self._bind_downstream_workers(req_state, target_stage)
                prewarmed = await self._prewarm_async_chunk_stages(
                    req_state.request_id,
                    _SimpleNamespace(prompt_token_ids=[0]),
                    req_state,
                )
                if not prewarmed:
                    return
        if not self._partial_forward_current(req_state, guard):
            return
        await self._forward_to_next_stage(
            req_state.request_id,
            source_stage_id,
            plan.output,
            req_state,
            src_replica_id=self._partial_forward_source_replica(source_stage_id, req_state, replica_id),
            is_streaming_session=True,
            is_final_update=is_final_update,
            target_stage_id=plan.target_stage_id,
        )
        if not self._partial_forward_current(req_state, guard):
            return
        followup = self.plugin.partial_stage_followup(plan, req_state)
        if followup is None:
            return
        followup_source, _, followup_final = self._plan_partial_forward(
            source_stage_id, followup, queue_close_after=False
        )
        await self._forward_to_next_stage(
            req_state.request_id,
            followup_source,
            followup.output,
            req_state,
            src_replica_id=self._partial_forward_source_replica(followup_source, req_state, replica_id),
            is_streaming_session=True,
            is_final_update=followup_final,
            target_stage_id=followup.target_stage_id,
        )

    async def _route_capture_step(self, stage_id: int, eco: Any, req_state: Any, segment_finished: bool) -> None:
        _, runner = self._session_target(req_state)
        if runner is None:
            return
        payload = getattr(eco, "action_capture_payload", None)
        runner.submit_capture_step(
            stage_id,
            req_state.request_id,
            DuplexOutputContext(
                identity=DuplexRequestIdentity(
                    session_id=req_state.session_id,
                    fence=req_state.stage_fences.get(stage_id, req_state.fence),
                ),
                final_stage_id=req_state.final_stage_id,
                segment_finished=segment_finished,
                segment_capture_payload=bytes(payload) if payload is not None else None,
                segment_unit_bearing=bool(getattr(eco, "action_capture_expected", False)),
            ),
        )

    async def _route_output(
        self,
        stage_id: int,
        replica_id: int,
        output: Any,
        req_state: OrchestratorRequestState,
        stage_metrics: Any,
    ) -> None:
        plan = self.plugin.plan_partial_stage_output(self, stage_id, replica_id, output, req_state)
        deferred: tuple[PartialStageForward, int, bool] | None = None
        if plan is not None:
            guard = self._partial_forward_guard(req_state)
            source_stage_id, defer, is_final_update = self._plan_partial_forward(
                stage_id, plan, queue_close_after=plan.queue_close_after
            )
            if not defer:
                # This stage's output is the sentence itself. Submit it now
                # and skip the legacy full-text forward.
                await self._submit_partial_stage_forward(
                    plan,
                    source_stage_id=source_stage_id,
                    is_final_update=is_final_update,
                    replica_id=replica_id,
                    req_state=req_state,
                )
                if not self._partial_forward_current(req_state, guard):
                    return
                # Sentence TTS already handed this Stage1 result to Talker. The
                # legacy path below would run aura2tts on the original full text
                # again when the next stage is not connector-fed (AURA Talker is
                # a sender: Stage1→2 is orchestrator-fed).
                req_state.skip_legacy_stage_forward = True
            else:
                # Talker-park follow-up: keep routing this poll to Code2Wav,
                # then submit the next sentence from the thinker stage.
                deferred = (plan, source_stage_id, is_final_update)
        try:
            await super()._route_output(stage_id, replica_id, output, req_state, stage_metrics)
        finally:
            req_state.skip_legacy_stage_forward = False
        if deferred is not None and self._partial_forward_current(req_state, guard):
            plan, source_stage_id, is_final_update = deferred
            await self._submit_partial_stage_forward(
                plan,
                source_stage_id=source_stage_id,
                is_final_update=is_final_update,
                replica_id=replica_id,
                req_state=req_state,
            )

    async def submit_turn_controller(
        self,
        context: DuplexStageRequestContext,
        prompt: Any,
        *,
        already_submitted: bool,
    ) -> DuplexStageSubmissionResult:
        """Submit one chunk to the persistent control-plane sidecar stage.

        Control-plane requests are epoch-independent (``is_control_plane=True``),
        bypass downstream data-plane prewarm, and survive data-plane barge-in cancels.
        """
        request_state = self.request_states.get(context.request_id)
        if request_state is None:
            request_state = DuplexOrchestratorRequestState(
                request_id=context.request_id,
                prompt=dict(prompt),
                sampling_params_list=list(context.sampling_params),
                final_stage_id=context.stage_id,
                entry_stage_id=context.stage_id,
                request_timestamp=_time.time(),
                session_owned=True,
                session_id=context.session_id,
                fence=context.fence,
                config_generation=context.config_generation,
                is_control_plane=True,
            )
            request_state.streaming.enabled = True
            self.request_states[context.request_id] = request_state
            self.session_manager.register_request(context.request_id, context.session_id)
        elif isinstance(request_state, DuplexOrchestratorRequestState):
            request_state.is_control_plane = True
            if self._native_registry is not None:
                self._native_registry.refresh(context.request_id)
            request_state.prompt = dict(prompt)
        else:
            raise RuntimeError(f"control-plane request {context.request_id} collides with non-duplex state")

        pool = self.stage_pools[context.stage_id]
        pinned_replica_id = self._session_route(context.stage_id, request_state)
        if pinned_replica_id is not None:
            pool.bind_request_to_replica(context.request_id, pinned_replica_id)
        route_kwargs: dict[str, Any] = {} if pinned_replica_id is None else {"pinned_replica_id": pinned_replica_id}

        request = await self._build_next_stage_request(
            context.request_id,
            context.stage_id,
            dict(prompt),
            context.stage_sampling_params,
            resumable=True,
        )
        request.external_req_id = request.request_id
        if already_submitted:
            replica_id = await pool.submit_update(context.request_id, request_state, request, **route_kwargs)
        else:
            replica_id = await pool.submit_initial(
                context.request_id,
                request_state,
                request,
                prompt_text=None,
                **route_kwargs,
            )
        self._register_running_request(request_state)
        return DuplexStageSubmissionResult(
            request_id=context.request_id,
            stage_id=context.stage_id,
            replica_id=replica_id,
        )

    async def close_turn_controller(self, request_id: str, *, abort: bool = True) -> None:
        """Explicitly tear down a session's persistent control-plane sidecar request."""
        if request_id:
            await self._cleanup_request_ids([request_id], abort=abort)

    async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
        # Data-plane epoch resets / barge-ins must never tear down control-plane sidecars.
        data_plane_ids = self._data_plane_request_ids(request_ids, dedup=False)
        if data_plane_ids:
            await self._cleanup_request_ids(data_plane_ids, abort=abort)

    async def abort_downstream_stages(self, request_id: str, *, from_stage_id: int) -> None:
        """Abort and reset turn-scoped downstream stages (e.g. Talker/DAC) without touching Thinker/ATD."""
        req_state = self.request_states.get(request_id)
        if req_state is None:
            return
        failure: Exception | None = None
        for stage_idx in self._turn_scoped_stages(max(0, int(from_stage_id)), req_state.final_stage_id):
            was_submitted = stage_idx in req_state.stage_submit_ts
            if stage_idx < len(self.stage_pools):
                pool = self.stage_pools[stage_idx]
                try:
                    if was_submitted:
                        # A finished segment may still own a parked worker.
                        await pool.abort_requests([request_id])
                    out_proc = getattr(pool, "output_processor", None)
                    if out_proc is not None and (
                        request_id in getattr(out_proc, "external_req_ids", ())
                        or request_id in getattr(out_proc, "request_states", ())
                    ):
                        out_proc.abort_requests([request_id], internal=False)
                except Exception as exc:
                    # Keep the failed binding for a retry. Still stop every
                    # peer, then fail the turn before admitting a replacement.
                    logger.exception("Downstream abort failed for %s stage-%d", request_id, stage_idx)
                    failure = failure or exc
                    continue
            req_state.stage_submit_ts.pop(stage_idx, None)
            req_state.finished_stage_ids.discard(stage_idx)
            req_state.streaming.segments.pop(stage_idx, None)
            if isinstance(req_state, DuplexOrchestratorRequestState):
                if req_state.downstream_worker_ids.pop(stage_idx, None) is not None:
                    self.stage_pools[stage_idx].retire_worker_request_id(request_id)
                req_state.stage_submit_perf.pop(stage_idx, None)
                req_state.finished_final_output_stage_ids.discard(stage_idx)
                req_state.routed_final_finished = False
                req_state.pending_perf_chunks.pop(stage_idx, None)
                req_state.stage_output_chunks.pop(stage_idx, None)
                req_state.stage_fences.pop(stage_idx, None)
        if failure is not None:
            raise failure

    async def abort_requests(self, request_ids: list[str]) -> None:
        data_plane_ids = self._data_plane_request_ids(request_ids, dedup=True)
        if data_plane_ids:
            await self._abort_request_ids(data_plane_ids)


__all__ = ["DuplexOrchestrator", "DuplexOrchestratorRequestState"]
