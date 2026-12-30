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
from collections.abc import Callable, Coroutine
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from vllm.inputs import split_enc_dec_input
from vllm.logger import init_logger
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.core.sched.duplex_stage_work import stage_work_rows
from vllm_omni.core.sched.window_policy import duplex_window_replay_enabled
from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreRequest
from vllm_omni.engine.duplex import model_sessions as _ms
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
    parent_request_id: str | None = None
    active_child_request_id: str | None = None
    model_state_session_key: str | None = None
    retiring_model_state: bool = False


class DuplexOrchestrator(Orchestrator, DuplexStagePort):
    """Stage management for a duplex deployment; owns one ``DuplexSessionManager``.

    Extends the turn-based orchestrator rather than sitting beside it, so one
    engine serves both a duplex session and an ordinary request. The
    dependency runs duplex -> turn-based and never the reverse, which is what
    keeps ``Orchestrator`` free of duplex code.
    """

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
        super().__init__(*args, **kwargs)
        self.plugin = plugin
        self.duplex_session_config = duplex_session_config
        self.replica_placement: DuplexReplicaPlacement | None = None
        self._window_replicas: dict[str, tuple[int, Any]] = {}
        self._window_releases: dict[str, asyncio.Task] = {}
        self._model_sessions: _ms.DuplexModelSessionCoordinator | None = None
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
        for feature in getattr(getattr(msg, "prompt", None), "mm_features", None) or ():
            feature.skip_mm_cache = feature.data is not None
        return await super()._dispatch_message(msg)

    # Any: ``Coroutine``'s send/yield parameters, as in the ``OrchestratorBase`` seam.
    def _ensure_model_sessions(self) -> _ms.DuplexModelSessionCoordinator | None:
        if not self.plugin.model_state_stage_ids():
            return None
        if self._model_sessions is None:
            cap = getattr(self.session_manager, "admission_limit", None)
            if cap is None:
                cap = getattr(self.duplex_session_config, "max_sessions", None)
            lim = cap if type(cap) is int and cap >= 0 else None
            self._model_sessions = _ms.DuplexModelSessionCoordinator(max_sessions=lim)
        return self._model_sessions

    def _background_tasks(self) -> list[Coroutine[Any, Any, None]]:
        return [self.session_manager.reaper_loop(self._shutdown_event)]

    async def _shutdown_extensions(self) -> None:
        if self._model_sessions is not None:
            self._model_sessions.stop_admission()
        try:
            await self.session_manager.shutdown()
        finally:
            if self._model_sessions is not None and not (rep := await self._model_sessions.drain(deadline_s=30.0)).ok:
                logger.error("[DuplexOrchestrator] drain left %d/%d", len(rep.unresolved), len(rep.quarantined))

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
        window_sessions = [sid for sid, (index, _) in owners.items() if stage_id == 0 and index == replica_id]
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

    async def _cleanup_dead_replica(
        self,
        stage_id: int,
        replica_id: int,
        error: EngineDeadError,
        *,
        failed_request_id: str | None = None,
    ) -> None:
        pool = self.stage_pools[stage_id]
        dead_client = pool.clients[replica_id] if 0 <= replica_id < len(pool.clients) else None
        if self._model_sessions is not None and dead_client is not None:
            self._model_sessions.mark_generation_unavailable(id(dead_client))
        await self._retire_replica(
            stage_id,
            replica_id,
            f"Stage-{stage_id} replica-{replica_id} is unavailable: {error}",
        )
        await super()._cleanup_dead_replica(stage_id, replica_id, error, failed_request_id=failed_request_id)
        if (
            self._model_sessions is not None
            and dead_client is not None
            and getattr(dead_client, "_shutdown_complete", False) is True
        ):
            await self._model_sessions.mark_worker_destroyed(id(dead_client))

    async def _on_replica_removed(self, stage_id: int, replica_id: int) -> None:
        """A replica left the pool (hub-reported detach), not necessarily an engine death."""
        pool = self.stage_pools[stage_id]
        detached = pool.clients[replica_id] if 0 <= replica_id < len(pool.clients) else None
        if self._model_sessions is not None and detached is not None:
            self._model_sessions.mark_generation_unavailable(id(detached))
        await self._retire_replica(
            stage_id,
            replica_id,
            f"Stage-{stage_id} replica-{replica_id} left the pool",
        )

    async def notify_worker_destroyed(self, client_gen: int) -> int:
        if self._model_sessions is None:
            return 0
        return await self._model_sessions.mark_worker_destroyed(client_gen)

    def _on_stage_submitted(
        self,
        stage_id: int,
        request_id: str,
        replica_id: int,
        req_state: OrchestratorRequestState,
    ) -> None:
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return
        runner = self.session_manager.runner_for_request_id(request_id)
        if runner is None:
            return
        fence = req_state.fence
        req_state.stage_fences[stage_id] = fence
        try:
            runner.session.bind_stage_request(stage_id, request_id, fence=fence)
            if req_state.parent_request_id is not None:
                ps = self.request_states.get(req_state.parent_request_id)
                if isinstance(ps, DuplexOrchestratorRequestState) and ps.fence and ps.fence.epoch == fence.epoch:
                    self.stage_pools[stage_id].bind_request_to_replica(req_state.parent_request_id, replica_id)
                    runner.session.bind_stage_request(stage_id, req_state.parent_request_id, fence=fence)
        except DuplexFenceMismatchError:
            # The session already advanced past this request's epoch (cancel
            # raced the submit); the cancel path aborts the stale request id.
            logger.debug("[DuplexOrchestrator] stale stage binding ignored for %s stage-%s", request_id, stage_id)
            return
        stamp_stage_submit(req_state, stage_id, refresh=False)
        if req_state.request_timestamp <= 0.0:
            req_state.request_timestamp = req_state.stage_submit_ts[stage_id]
        self._register_running_request(req_state)
        self.session_manager.register_request(request_id, req_state.session_id)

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
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return False
        request_id = output.request_id
        runner = self.session_manager.runner_for_request_id(request_id)
        if runner is None:
            # Session gone: nothing may forward or reach a client.
            return True
        if req_state.is_control_plane or duplex_is_turn_controller_request(request_id):
            return runner.on_turn_controller_output(stage_id, output, request_id=request_id)
        segment = req_state.streaming.segment(stage_id)
        # A codec segment stop is not the utterance. Clear RequestOutput.finished
        # only when THIS poll is a segment park. Leave it for a real request-end
        # (is_segment_finished is false on that poll), including when
        # streaming.segments still holds a leftover True from an earlier sentence.
        poll_segment_finished = getattr(output, "is_segment_finished", None)
        if poll_segment_finished is None:
            poll_segment_finished = bool(req_state.streaming.enabled and segment.finished)
        else:
            poll_segment_finished = bool(poll_segment_finished)
        if req_state.streaming.enabled and poll_segment_finished and getattr(output, "finished", False):
            output.finished = False
        finished = bool(getattr(output, "finished", False)) or (req_state.streaming.enabled and poll_segment_finished)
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
        context = DuplexOutputContext(
            identity=DuplexRequestIdentity(
                session_id=req_state.session_id,
                fence=req_state.stage_fences.get(stage_id, req_state.fence),
            ),
            final_stage_id=req_state.final_stage_id,
            segment_finished=finished,
            segment_token_ids=tuple(segment.token_ids),
            segment_output_metadata=segment.output_metadata,
            perf_chunks=self._take_perf_chunks(req_state, stage_id),
            model_turn_id=model_turn_id if stage_id == 0 and isinstance(model_turn_id, int) else None,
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
        if not req_state.session_owned or getattr(eco, "finish_reason", None) != FinishReason.ERROR:
            return False
        # Segment boundaries do not terminate a resumable request. Context
        # overflow emits a separate terminal ERROR with is_segment_finished=False.
        if getattr(eco, "is_segment_finished", False):
            return False
        reason = getattr(eco, "stop_reason", None)
        error = reason if isinstance(reason, str) and reason else "duplex session request failed"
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
        poll_is_segment_finished: dict[str, bool] = {}
        poll_segment_generation: dict[str, int] = {}
        poll_request_end: set[str] = set()
        for eco in getattr(raw_outputs, "outputs", ()) or ():
            rid = getattr(eco, "request_id", None)
            if not isinstance(rid, str):
                continue
            segment_finished = bool(getattr(eco, "is_segment_finished", False))
            poll_is_segment_finished[rid] = segment_finished
            generation = getattr(eco, "segment_generation", None)
            if not isinstance(generation, bool) and isinstance(generation, int):
                poll_segment_generation[rid] = generation
            if getattr(eco, "finish_reason", None) is not None and not segment_finished:
                poll_request_end.add(rid)

        for output in processed:
            rid = getattr(output, "request_id", None)
            if not isinstance(rid, str):
                continue
            this_poll_segment = bool(poll_is_segment_finished.get(rid)) and rid not in poll_request_end
            setattr(output, "is_segment_finished", this_poll_segment)
            generation = poll_segment_generation.get(rid)
            if generation is not None:
                setattr(output, "segment_generation", generation)
            if rid not in poll_request_end:
                continue
            req_state = self.request_states.get(rid)
            if req_state is None or not req_state.streaming.enabled:
                continue
            snap = req_state.streaming.segments.get(stage_id)
            if snap is not None:
                snap.finished = False

    def _note_routed_stage_output(
        self,
        stage_id: int,
        output: object,
        req_state: OrchestratorRequestState,
    ) -> None:
        final_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        if req_state.session_owned and stage_id in final_ids and getattr(output, "finished", False):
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
        if req_state.routed_final_finished:
            return
        if not pool.final_output:
            return
        final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        if not final_output_stage_ids.issubset(req_state.finished_final_output_stage_ids):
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
        close_session = (
            not duplex_is_auxiliary_request(req_id)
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
        cleanup_ids = list(dict.fromkeys(request_ids))
        closing_session_ids: list[str] = []
        if release_owners:
            closed_sessions = self.session_manager.close_sessions_for_request_ids(
                cleanup_ids,
                abort=abort,
                cleanup_in_progress=True,
            )
            closing_session_ids.extend(closed_sessions)
            for session_id, stale_request_ids in closed_sessions.items():
                logger.info(
                    "[DuplexOrchestrator] closed duplex session %s while cleaning failed request ids %s",
                    session_id,
                    stale_request_ids,
                )
                cleanup_ids.extend(stale_request_ids)
            cleanup_ids = list(dict.fromkeys(cleanup_ids))
        has_ms = self._model_sessions is not None or bool(self.plugin.model_state_stage_ids())
        retire_keys: list[str] = []
        if has_ms and (abort or release_owners):
            cleanup_ids, keys = self._expand_owned_children(cleanup_ids, mark_retiring=True)
            if not abort:
                retire_keys = keys
        elif has_ms and not abort:
            _, retire_keys = self._expand_owned_children(cleanup_ids, mark_retiring=False, include_children=False)
        try:
            outputs = await super()._cleanup_request_ids(
                cleanup_ids, abort=abort, release_owners=release_owners, trace_error=trace_error
            )
            if retire_keys:
                await self._retire_model_sessions(retire_keys)
            if closing_session_ids:
                await self.session_manager.finalize_closed_sessions(closing_session_ids)
        except BaseException:
            if closing_session_ids:
                self.session_manager.defer_request_cleanups(closing_session_ids)
            raise
        for request_id in cleanup_ids:
            self.session_manager.unregister_request(request_id)
        return outputs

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
        sidecars = [
            rid
            for rid, state in self.request_states.items()
            if isinstance(state, DuplexOrchestratorRequestState)
            and state.is_control_plane
            and state.session_id == session_id
        ]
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
    ) -> None:
        duplex_state = request_state.streaming.bridge_states.setdefault("duplex", {})
        if not isinstance(duplex_state, dict):
            duplex_state = {}
            request_state.streaming.bridge_states["duplex"] = duplex_state
        previous_epoch = duplex_state.get("epoch")
        current_model_turn_id = duplex_state.get("model_turn_id")
        if (
            not isinstance(current_model_turn_id, int)
            or previous_epoch != context.fence.epoch
            or current_model_turn_id < context.fence.turn_id
        ):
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
            if request_state.request_timestamp <= 0.0:
                request_state.request_timestamp = _time.time()
        else:
            raise RuntimeError(f"request {context.request_id} is not session-owned")
        self._sync_bridge_state(request_state, context)
        self.session_manager.register_request(context.request_id, context.session_id)

    def _fork_stage_request(
        self, parent: DuplexOrchestratorRequestState, req_id: str, stage_id: int, *, session_key: str | None = None
    ) -> DuplexOrchestratorRequestState:
        b = parent.streaming.bridge_states["duplex"]
        runner = self.session_manager.runner_for_request_id(parent.request_id)
        if runner is None or parent.fence is None or parent.retiring_model_state:
            raise _ms.ModelSessionError(f"Cannot fork child {req_id}: parent {parent.request_id} is retiring/missing")
        key = session_key or parent.model_state_session_key
        if not isinstance(key, str) or not key:
            raise _ms.ModelSessionError(f"Resident child {req_id} requires an explicit model_state_session_key")
        if parent.model_state_session_key is not None and parent.model_state_session_key != key:
            raise _ms.ModelSessionError(f"Child {req_id} session key changed within epoch")
        ctx = DuplexStageRequestContext(
            req_id,
            parent.session_id,
            parent.fence,
            stage_id,
            parent.final_stage_id,
            parent.config_generation,
            tuple(parent.sampling_params_list),
            b["session_config"],
            b["runtime_config"],
        )
        self.ensure_request(ctx)
        runner.session.reserve_stage_request(stage_id, req_id, fence=ctx.fence)
        child = cast(DuplexOrchestratorRequestState, self.request_states[req_id])
        child.parent_request_id = parent.request_id
        child.model_state_session_key = parent.model_state_session_key = key
        parent.active_child_request_id = req_id
        child.stage_output_chunks.update(parent.stage_output_chunks)
        return child

    def _upgrade_processed_stage_request(self, request, raw_prompt):
        request = super()._upgrade_processed_stage_request(request, raw_prompt)
        if not self.plugin.capabilities(
            max_sessions=self.duplex_session_config.max_sessions
        ).supports_core_resumable_request and not isinstance(request, OmniEngineCoreRequest):
            request = OmniEngineCoreRequest.from_request(request)
        return request

    async def _build_next_stage_request(
        self, req_id, next_stage_id, next_input, params, *, force_preprocess: bool = False, **kwargs
    ):
        state = self.request_states.get(req_id)
        if (
            self.replica_placement is not None
            and isinstance(state, DuplexOrchestratorRequestState)
            and isinstance(next_input, dict)
            and next_input.get("multi_modal_data")
            and (force_preprocess or not self._next_stage_input_is_tokens(next_input))
        ):
            # Keep the shared sender cache scoped to the session's pinned receiver.
            # The base builder performs scoping off-loop before input processing.
            replica_id = self.stage_pools[next_stage_id].get_bound_replica_id(req_id)
            if replica_id is None:
                raise StageUnavailableError(f"stage {next_stage_id}: duplex input has no pinned replica")
            kwargs["replica_id"] = replica_id
        kwargs["force_preprocess"] = force_preprocess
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
        mm_pre = self.plugin.uses_resumable_mm_preprocessing and bool(submission.prompt.get("multi_modal_data"))
        resumable_mm = submission.resumable and mm_pre
        skip_guard = submission.resumable and not resumable_mm
        input_guard = nullcontext() if skip_guard else self._stage_input_submission(context.stage_id)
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
                has_precomputed = not resumable_mm and (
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
                        force_preprocess=resumable_mm,
                        **validation,
                    )
                    if (
                        self.request_states.get(context.request_id) is not request_state
                        or request_state.fence != context.fence
                    ):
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
                validate_tokens = (
                    None
                    if submission.input_capacity is None
                    else self._input_capacity_validator(submission.input_capacity)
                )
                request = await self._build_next_stage_request(
                    context.request_id,
                    context.stage_id,
                    dict(submission.prompt),
                    context.stage_sampling_params,
                    resumable=False,
                    validate_input_tokens=validate_tokens,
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
        if (
            not submission.already_submitted
            and self.async_chunk
            and context.stage_id == request_state.entry_stage_id
            and request_state.final_stage_id > context.stage_id
            and self.plugin.prewarms_downstream_stages(context.request_id)
        ):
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

    @staticmethod
    def _partial_forward_source_stage(plan: PartialStageForward, stage_id: int) -> int:
        """Stage to forward from. ``None`` means the producing stage."""
        source = plan.source_stage_id
        return stage_id if source is None else source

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
        for stage_id in range(first_stage, req_state.final_stage_id + 1):
            if self._is_auxiliary_stage(stage_id):
                continue
            self.stage_pools[stage_id].bind_worker_request_id(req_state.request_id, worker_id)
            req_state.downstream_worker_ids[stage_id] = worker_id

    async def _process_llm_stage_outputs(
        self, stage_id: int, replica_id: int, raw_outputs: Any, raw_terminal_request_ids: set[str]
    ) -> list[Any]:
        # Check at dispatch, not read time: an old batch may have been sitting
        # in the event-driven ready queue when the previous turn was aborted.
        if not self._isolates_draining_requests():
            return await super()._process_llm_stage_outputs(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)
        live = []
        for eco in raw_outputs.outputs:
            worker_id = eco.request_id
            logical_id, sep, _ = worker_id.rpartition(".g.")
            if sep and logical_id.startswith("duplex-s."):
                state = self.request_states.get(logical_id)
                if not isinstance(state, DuplexOrchestratorRequestState):
                    continue
                if state.downstream_worker_ids.get(stage_id) != worker_id:
                    continue
                eco.request_id = logical_id
            live.append(eco)
        raw_outputs.outputs = live
        return await super()._process_llm_stage_outputs(stage_id, replica_id, raw_outputs, raw_terminal_request_ids)

    async def _submit_partial_stage_forward(
        self,
        plan: PartialStageForward,
        *,
        source_stage_id: int,
        replica_id: int,
        req_state: OrchestratorRequestState,
    ) -> None:
        """Submit ``plan`` (and an optional close follow-up) from ``source_stage_id``.

        The orchestrator owns this await so abort cancels the submit with the
        poll, and a failed submit surfaces instead of a fire-and-forget task.
        """
        if not plan.forward:
            return
        target_stage = self._resolve_next_stage_id(source_stage_id, plan.target_stage_id)
        if plan.child_request_id is not None:
            try:
                req_state = self._fork_stage_request(
                    cast(DuplexOrchestratorRequestState, req_state),
                    plan.child_request_id,
                    target_stage,
                    session_key=plan.model_state_session_key,
                )
            except Exception as exc:
                if await self._handle_forward_failure(req_state.request_id, target_stage, req_state, exc):
                    return
                raise
        needs_downstream_restart = target_stage in req_state.finished_stage_ids or (
            self.async_chunk
            and target_stage not in req_state.stage_submit_ts
            and any(
                self._stage_receives_async_chunks(stage_idx)
                and stage_idx not in req_state.stage_submit_ts
                and not self._is_auxiliary_stage(stage_idx)
                for stage_idx in range(target_stage + 1, req_state.final_stage_id + 1)
            )
        )
        if needs_downstream_restart:
            # Resumable upstream stage (e.g. Fish Thinker) starting a new turn after
            # non-resumable downstream TTS/DAC stages finished or were cancelled on a
            # prior turn: abort any still-open downstream stage, clear stale markers,
            # and freshly prewarm downstream async-chunk stages.
            await self.abort_downstream_stages(req_state.request_id, from_stage_id=target_stage)
            if self.async_chunk:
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
        is_resident_target = (
            isinstance(req_state, DuplexOrchestratorRequestState)
            and req_state.session_owned
            and target_stage in self.plugin.model_state_stage_ids()
        )
        if is_resident_target and not await self._admit_model_session(
            cast(DuplexOrchestratorRequestState, req_state), target_stage, plan.model_state_session_key
        ):
            return
        try:
            await self._forward_to_next_stage(
                req_state.request_id,
                source_stage_id,
                plan.output,
                req_state,
                src_replica_id=self._partial_forward_source_replica(source_stage_id, req_state, replica_id),
                is_streaming_session=True,
                is_final_update=plan.is_final_update and not plan.queue_close_after,
                target_stage_id=plan.target_stage_id,
            )
        except ValueError as exc:
            if is_resident_target and await self._handle_forward_failure(
                req_state.request_id, target_stage, req_state, exc
            ):
                return
            raise
        followup = self.plugin.partial_stage_followup(plan, req_state)
        if followup is None:
            return
        followup_source = self._partial_forward_source_stage(followup, source_stage_id)
        await self._forward_to_next_stage(
            req_state.request_id,
            followup_source,
            followup.output,
            req_state,
            src_replica_id=self._partial_forward_source_replica(followup_source, req_state, replica_id),
            is_streaming_session=True,
            is_final_update=followup.is_final_update,
            target_stage_id=followup.target_stage_id,
        )

    async def _route_capture_step(self, stage_id: int, eco: Any, req_state: Any, segment_finished: bool) -> None:
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return
        runner = self.session_manager.runner_for_request_id(req_state.request_id)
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
        is_resident = (
            isinstance(req_state, DuplexOrchestratorRequestState)
            and req_state.session_owned
            and bool(self.plugin.model_state_stage_ids())
        )
        if is_resident:
            from vllm_omni.diffusion.data import is_diffusion_request_started_output

            if is_diffusion_request_started_output(output):
                return
        try:
            plan = self.plugin.plan_partial_stage_output(self, stage_id, replica_id, output, req_state)
        except Exception as exc:
            if is_resident and await self._handle_forward_failure(req_state.request_id, stage_id, req_state, exc):
                return
            raise
        deferred: PartialStageForward | None = None
        if plan is not None:
            source_stage_id = self._partial_forward_source_stage(plan, stage_id)
            if source_stage_id == stage_id:
                # This stage's output is the sentence itself. Submit it now
                # and skip the legacy full-text forward.
                await self._submit_partial_stage_forward(
                    plan,
                    source_stage_id=source_stage_id,
                    replica_id=replica_id,
                    req_state=req_state,
                )
                # Sentence TTS already handed this Stage1 result to Talker. The
                # legacy path below would run aura2tts on the original full text
                # again when the next stage is not connector-fed (AURA Talker is
                # a sender: Stage1→2 is orchestrator-fed).
                req_state.skip_legacy_stage_forward = True
            else:
                # Talker-park follow-up: keep routing this poll to Code2Wav,
                # then submit the next sentence from the thinker stage.
                deferred = plan
        try:
            await super()._route_output(stage_id, replica_id, output, req_state, stage_metrics)
        finally:
            req_state.skip_legacy_stage_forward = False
        if deferred is not None:
            await self._submit_partial_stage_forward(
                deferred,
                source_stage_id=self._partial_forward_source_stage(deferred, stage_id),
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
        data_plane_ids = [rid for rid in request_ids if not duplex_is_turn_controller_request(rid)]
        if data_plane_ids:
            await self._cleanup_request_ids(data_plane_ids, abort=abort)

    async def abort_downstream_stages(self, request_id: str, *, from_stage_id: int) -> None:
        """Abort and reset turn-scoped downstream stages (e.g. Talker/DAC) without touching Thinker/ATD."""
        req_state = self.request_states.get(request_id)
        if req_state is None:
            return
        failure: Exception | None = None
        for stage_idx in range(max(0, int(from_stage_id)), req_state.final_stage_id + 1):
            if self._is_auxiliary_stage(stage_idx):
                continue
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

    def _expand_owned_children(
        self, ids: list[str], *, mark_retiring: bool, include_children: bool = True
    ) -> tuple[list[str], list[str]]:
        expanded, keys = list(ids), []
        for rid in ids:
            if not isinstance(st := self.request_states.get(rid), DuplexOrchestratorRequestState):
                continue
            if mark_retiring:
                st.retiring_model_state = True
            if include_children and st.active_child_request_id:
                expanded.append(st.active_child_request_id)
            if st.model_state_session_key and (include_children or st.parent_request_id is None):
                keys.append(st.model_state_session_key)
        return list(dict.fromkeys(expanded)), list(dict.fromkeys(keys))

    async def _admit_model_session(
        self, req: DuplexOrchestratorRequestState, stage_id: int, plan_key: str | None
    ) -> bool:
        async def _open() -> None:
            parent = self.request_states.get(req.parent_request_id or req.request_id)
            if (
                not isinstance(parent, DuplexOrchestratorRequestState)
                or req.fence is None
                or parent.retiring_model_state
            ):
                raise _ms.ModelSessionError("Model session admission lost its parent request")
            runner = self.session_manager.runner_for_request_id(parent.request_id)
            if runner is None:
                raise _ms.ModelSessionError("Model session admission lost its parent request")
            if runner.session.epoch != req.fence.epoch:
                raise DuplexFenceMismatchError(runner.session.fence, req.fence)
            key = req.model_state_session_key or plan_key or parent.model_state_session_key
            if not isinstance(key, str) or not key or parent.model_state_session_key not in (None, key):
                raise _ms.ModelSessionError("Resident stage requires an immutable explicit model_state_session_key")
            req.model_state_session_key = parent.model_state_session_key = key
            pool = self.stage_pools[stage_id]
            if (pinned := self._session_route(stage_id, req)) is not None:
                pool.bind_request_to_replica(req.request_id, pinned)
            pool.bind_request_to_replica(
                parent.request_id, pool.select_replica_id(req.request_id, affinity_request_id=parent.request_id)
            )
            if (client := pool.get_bound_client(req.request_id)) is None:
                raise StageUnavailableError(f"stage {stage_id}: bound replica client is unavailable")
            cfgs = (getattr(client, "od_config", None), getattr(pool, "stage_vllm_config", None))
            ranks = next(
                (
                    v
                    for c in cfgs
                    if type(v := getattr(getattr(c, "parallel_config", None), "world_size", None)) is int and v > 0
                ),
                1,
            )
            coord = self._ensure_model_sessions()
            assert coord is not None
            await coord.open(
                session_key=key,
                stage_id=stage_id,
                client=client,
                client_gen=id(client),
                expected_ranks=ranks,
                aggregate_ack=_ms.uses_aggregate_ack(client),
            )
            valid = (
                self.request_states.get(req.request_id) is req
                and self.request_states.get(parent.request_id) is parent
                and not parent.retiring_model_state
                and runner.session.epoch == req.fence.epoch
                and pool.get_bound_client(req.request_id) is client
            )
            if not valid:
                raise DuplexFenceMismatchError(runner.session.fence, req.fence)

        try:
            ok = await self._dispatch_or_fail_request(
                _open, req_id=req.request_id, stage_id=stage_id, operation="model session admission"
            )
        except DuplexFenceMismatchError:
            return False
        except _ms.ModelSessionError as exc:
            if await self._handle_forward_failure(req.request_id, stage_id, req, exc):
                return False
            raise
        return ok and req.request_id in self.request_states

    async def _retire_model_sessions(self, keys: list[str]) -> None:
        for key in keys if self._model_sessions is not None else ():
            try:
                await self._model_sessions.retire(session_key=key)  # type: ignore[union-attr]
            except Exception:
                logger.warning("Model session close for %s remains pending retry", key, exc_info=True)

    async def _abort_request_ids(self, request_ids: list[str]) -> list[OutputMessage]:
        if self._model_sessions is None and not self.plugin.model_state_stage_ids():
            return await super()._abort_request_ids(request_ids)
        expanded, keys = self._expand_owned_children(request_ids, mark_retiring=True)
        outputs = await super()._abort_request_ids(expanded)
        await self._retire_model_sessions(keys)
        return outputs

    async def abort_requests(self, request_ids: list[str]) -> None:
        data_plane_ids = [rid for rid in dict.fromkeys(request_ids) if not duplex_is_turn_controller_request(rid)]
        if data_plane_ids:
            await self._abort_request_ids(data_plane_ids)


__all__ = ["DuplexOrchestrator", "DuplexOrchestratorRequestState"]
