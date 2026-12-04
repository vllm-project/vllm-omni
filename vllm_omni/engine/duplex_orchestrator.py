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
import copy
import time as _time
from collections.abc import Callable, Coroutine
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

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
)
from vllm_omni.engine.duplex.messages import DuplexSessionError
from vllm_omni.engine.duplex.plugin import (
    DuplexInputCapacityError,
    DuplexModelPlugin,
    DuplexTurnContinuation,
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
    turn_prompt_tokenizer: DuplexTurnContinuation | None = None
    # Set only while a submission owns the stage's input-processing guard.
    input_history_revision: int | None = None
    turn_entry_finished: bool = False
    turn_resources_released: bool = False
    pending_turn_terminal: tuple[int, int, RequestOutput, StageRequestStats | None, float | None] | None = None
    # Session stats (RFC #8325): per stage, the chunks with spans since its last
    # session output, and the chunk of its latest producing step.
    pending_perf_chunks: dict[int, set[tuple[int, int]]] = field(default_factory=dict)
    stage_output_chunks: dict[int, tuple[int, int]] = field(default_factory=dict)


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
        capabilities = plugin.capabilities(max_sessions=duplex_session_config.max_sessions)
        if capabilities.resident_turn_entry:
            config = self.stage_pools[0].stage_vllm_config
            unsupported = [
                reason
                for active, reason in (
                    (not config.model_config.use_v2_model_runner, "Model Runner V2 required"),
                    (not config.cache_config.enable_prefix_caching, "prefix caching disabled"),
                    (not self.async_chunk, "async_chunk disabled"),
                    (config.speculative_config is not None, "speculative decoding"),
                )
                if active
            ]
            if unsupported:
                # Resolve the model's capability once for this deployment.
                # Session admission and frontend discovery use the same value.
                plugin.supports_core_resumable_request = False
                logger.warning(
                    "Thinker KV continuation unavailable (%s); using per-turn requests",
                    ", ".join(unsupported),
                )
            else:
                # Upstream counts WAITING_FOR_STREAMING_REQ against active
                # slots even after a turn ends. Admission must not promise
                # more resident sessions than one replica can keep alive.
                scheduler = config.scheduler_config
                capacity = scheduler.max_num_active_seqs or scheduler.max_num_seqs
                sessions_per_replica = min(
                    duplex_session_config.max_sessions, duplex_session_config.worker_max_sessions
                )
                if sessions_per_replica > capacity:
                    raise ValueError(
                        f"resident Thinker session limit ({sessions_per_replica} per replica) exceeds "
                        f"stage-0 active-request capacity ({capacity}); lower duplex_session.max_sessions "
                        "or max_sessions_per_replica, or increase stage-0 max_num_seqs/max_num_active_seqs"
                    )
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
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return
        runner = self.session_manager.runner_for_request_id(request_id)
        if runner is None:
            return
        fence = req_state.fence
        req_state.stage_fences[stage_id] = fence
        try:
            runner.session.bind_stage_request(stage_id, request_id, fence=fence)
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
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return False
        request_id = output.request_id
        runner = self.session_manager.runner_for_request_id(request_id)
        if runner is None:
            # Session gone: nothing may forward or reach a client.
            return True
        capabilities = self.plugin.capabilities(max_sessions=self.duplex_session_config.max_sessions)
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
        if (
            capabilities.resident_turn_entry
            and stage_id > 0
            and stage_id == req_state.final_stage_id
            and finished
            and not req_state.turn_entry_finished
        ):
            # A downstream token limit can end audio before Thinker stops.
            # Keep the final packet until its last text has entered the session
            # mailbox; otherwise response.done reopens a still-running ID.
            req_state.pending_turn_terminal = (stage_id, replica_id, output, stage_metrics, submit_ts)
            return True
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
        consumed = runner.on_stage_output(
            stage_id,
            output,
            stage_metrics,
            request_id=request_id,
            context=context,
            streaming_context=req_state.streaming,
            input_transcript=transcript,
            input_item_id=item_id if isinstance(item_id, str) else None,
        )
        if capabilities.resident_turn_entry and stage_id == 0 and finished:
            req_state.turn_entry_finished = True
            pending = req_state.pending_turn_terminal
            req_state.pending_turn_terminal = None
            if pending is not None:
                sid, replica, terminal, metrics, submitted = pending
                await self._intercept_stage_output(sid, replica, terminal, req_state, metrics, submitted)
        return consumed

    async def can_append_turn(self, request_id: str, assistant_text: str) -> bool:
        state = self.request_states.get(request_id)
        if not isinstance(state, DuplexOrchestratorRequestState):
            return False
        continuation = state.turn_prompt_tokenizer
        if continuation is None:
            return False

        def check() -> bool:
            with self._prompt_processing_lock:
                return continuation.can_append_turn(assistant_text)

        return await asyncio.to_thread(check)

    def _observe_stage_tokens(self, stage_id: int, eco: Any, req_state: OrchestratorRequestState) -> None:
        if stage_id == 0 and isinstance(req_state, DuplexOrchestratorRequestState):
            continuation = req_state.turn_prompt_tokenizer
            if continuation is not None:
                continuation.record_output(eco.new_token_ids, bool(eco.is_segment_finished))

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
        """Report a terminal session error and tell the base loop it was consumed."""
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
        # Resumable resident Stage0: stage failure closes the session. A resident
        # Qwen Thinker shares its ID with every downstream stage of the turn, so
        # even a Talker/Code2Wav failure aborts its KV and closes the session.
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

    def _upgrade_processed_stage_request(self, request, raw_prompt):
        request = super()._upgrade_processed_stage_request(request, raw_prompt)
        capabilities = self.plugin.capabilities(max_sessions=self.duplex_session_config.max_sessions)
        if capabilities.commits_turns and not isinstance(request, OmniEngineCoreRequest):
            request = OmniEngineCoreRequest.from_request(request)
        return request

    def _validate_turn_history(self, state: DuplexOrchestratorRequestState, revision: int | None) -> None:
        """Reject a stale delta before committing its ledger or sending input."""
        if revision is None:
            return
        session = self.session_manager.get(state.session_id) if state.session_id is not None else None
        if session is None or session.history_revision != revision:
            raise DuplexInputCapacityError("Conversation changed during turn preparation; retry the response")

    async def _process_stage_inputs(self, stage_id: int, **kwargs: Any) -> Any:
        request_id = kwargs.get("request_id")
        state = self.request_states.get(request_id) if isinstance(request_id, str) else None
        prompt = kwargs.get("prompt")
        complete_turn = None
        prepare_prompt = None
        prefix = None
        capabilities = self.plugin.capabilities(max_sessions=self.duplex_session_config.max_sessions)
        if (
            stage_id == 0
            and capabilities.resident_turn_entry
            and isinstance(state, DuplexOrchestratorRequestState)
            and isinstance(prompt, dict)
            and isinstance(prompt.get("prompt"), str)
            and "prompt_token_ids" not in prompt
            and not kwargs.get("tokenization_kwargs")
            # Capacity-checked snapshots must reach the renderer unchanged so
            # it counts the full expanded input before backend truncation.
            and kwargs.get("validate_input_tokens") is None
        ):
            processor = self._get_stage_input_processor(stage_id)
            tokenizer = getattr(processor, "tokenizer", None)
            renderer = getattr(processor, "renderer", None)
            defaults = getattr(renderer, "default_cmpl_tok_params", None)
            if state.turn_prompt_tokenizer is None:
                if (
                    tokenizer is not None
                    and not getattr(defaults, "do_lower_case", False)
                    and getattr(defaults, "add_special_tokens", True)
                ):
                    state.turn_prompt_tokenizer = self.plugin.create_turn_prompt_tokenizer(tokenizer)
            if state.turn_prompt_tokenizer is not None:
                prompt_tokenizer = state.turn_prompt_tokenizer
                complete_turn = prompt_tokenizer.complete_turn

                def tokenize() -> dict:
                    # The base worker owns the shared tokenizer lock and joins
                    # both tokenization and multimodal processing on cancellation.
                    nonlocal prefix
                    prefix = prompt_tokenizer.prepare_turn(prompt)
                    prepared = dict(prompt)
                    text = prepared.pop("prompt")
                    if defaults is not None:
                        # Preserve upstream's character-length validation
                        # and pre-truncation before replacing text with IDs.
                        text = defaults.apply_pre_tokenization(tokenizer, {"prompt": text})["prompt"]
                    prepared["prompt_token_ids"] = prompt_tokenizer.tokenize(text)
                    return prepared

                prepare_prompt = tokenize
        request = await super()._process_stage_inputs(stage_id, prepare_prompt=prepare_prompt, **kwargs)
        if stage_id == 0 and isinstance(state, DuplexOrchestratorRequestState):
            self._validate_turn_history(state, state.input_history_revision)
        if complete_turn is not None:
            request = OmniEngineCoreRequest.from_request(request)
            complete_turn(request, prefix)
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
        self,
        stage_id: int,
        *,
        prepare_prompt: Callable[[], dict] | None = None,
        validate_input_tokens: Callable[[int], None] | None = None,
        **kwargs: Any,
    ) -> EngineCoreRequest:
        """Own duplex renderer adaptation inside the shared, joined worker.

        Run optional turn tokenization under the same lock as preprocessing.
        Capacity-checked snapshots render once before backend length admission,
        preserving recoverable errors and reusing the input's multimodal features.
        """
        if prepare_prompt is not None:
            kwargs["prompt"] = prepare_prompt()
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
        input_guard = (
            nullcontext()
            if submission.resumable and not submission.resume_from_full_prompt
            else self._stage_input_submission(context.stage_id)
        )
        async with input_guard as mark_submitting:
            request_state = self.request_states.get(context.request_id)
            if not isinstance(request_state, DuplexOrchestratorRequestState):
                raise RuntimeError(f"duplex request was not preregistered: {context.request_id}")
            if submission.resume_from_full_prompt:
                if submission.already_submitted and not request_state.turn_resources_released:
                    raise DuplexInputCapacityError("Previous Thinker turn has not finished retiring its transport")
            self._validate_turn_history(request_state, submission.history_revision)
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
            # Record core segment boundaries even when downstream stages use
            # fresh, non-resumable requests for each committed turn.
            request_state.streaming.enabled = submission.resumable
            if submission.resumable and not submission.resume_from_full_prompt:
                request = build_engine_core_request_from_tokens(
                    request_id=context.request_id,
                    prompt=dict(submission.prompt),
                    params=context.stage_sampling_params,
                    model_config=self.stage_pools[context.stage_id].stage_vllm_config.model_config,
                    resumable=True,
                )
                if keeps_window and isinstance(request.model_intermediate_buffer, dict):
                    duplex = request.model_intermediate_buffer.get("duplex")
                    if isinstance(duplex, dict):
                        duplex["session_window_owned"] = context.session_id in self._window_replicas
                if submission.input_capacity is not None:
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
                request_state.input_history_revision = submission.history_revision
                try:
                    request = await self._build_next_stage_request(
                        context.request_id,
                        context.stage_id,
                        dict(submission.prompt),
                        context.stage_sampling_params,
                        resumable=submission.resumable,
                        **validation,
                    )
                finally:
                    request_state.input_history_revision = None
                if self.request_states.get(context.request_id) is not request_state:
                    raise RuntimeError("duplex request cancelled during input preprocessing")
            if submission.resume_from_full_prompt:
                # A rejected delta leaves the completed turn retryable.
                request_state.turn_entry_finished = False
                request_state.turn_resources_released = False
            request.external_req_id = request.request_id
            request.resume_from_full_prompt = submission.resume_from_full_prompt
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
                    if submission.resume_from_full_prompt:
                        # A complete prompt snapshot starts a fresh detokenizer
                        # turn while the EngineCore request and its KV stay live.
                        pool.output_processor.remove_request(context.request_id)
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
            (not submission.already_submitted or submission.resume_from_full_prompt)
            and self.async_chunk
            and context.stage_id == request_state.entry_stage_id
            and request_state.final_stage_id > context.stage_id
            and self.plugin.prewarms_downstream_stages(context.request_id)
        ):
            downstream_entry = request
            if submission.resume_from_full_prompt:
                downstream_entry = copy.copy(request)
                downstream_entry.resumable = False
            prewarmed = await self._prewarm_async_chunk_stages(context.request_id, downstream_entry, request_state)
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
        await self._forward_to_next_stage(
            req_state.request_id,
            source_stage_id,
            plan.output,
            req_state,
            src_replica_id=self._partial_forward_source_replica(source_stage_id, req_state, replica_id),
            is_streaming_session=True,
            is_final_update=plan.is_final_update and not plan.queue_close_after,
        )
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
        plan = self.plugin.plan_partial_stage_output(self, stage_id, replica_id, output, req_state)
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

    async def finish_turn(self, request_id: str) -> None:
        """Retire this turn's transport before allowing the resident ID to reopen."""
        state = self.request_states.get(request_id)
        if not isinstance(state, DuplexOrchestratorRequestState):
            return
        state.turn_resources_released = False
        try:
            for stage_id, pool in enumerate(self.stage_pools[1:], 1):
                await pool.abort_requests([request_id])
                pool.output_processor.remove_request(request_id)
            # Unlike final request cleanup, this must be acknowledged: a delayed
            # best-effort prefix release could unlink the next turn's same-ID chunks.
            for pool in self.stage_pools:
                await pool.finish_turn(request_id)
        except Exception as exc:
            # The resident ID can never be reused safely after an unacknowledged
            # retirement. Fail closed through the resident-stage failure path.
            logger.warning("Resident turn retirement failed for %s: %s", request_id, exc)
            if self.request_states.get(request_id) is state:
                await self._handle_forward_failure(request_id, 0, state, exc)
            return
        if self.request_states.get(request_id) is not state:
            return
        for stage_id, pool in enumerate(self.stage_pools[1:], 1):
            pool.release_binding(request_id)
            state.stage_submit_ts.pop(stage_id, None)
        state.finished_stage_ids.clear()
        state.finished_final_output_stage_ids.clear()
        state.pending_final_output = None
        state.upstream_first_audio = False
        state.pending_upstream_first_audio = None
        state.pending_first_audio_outputs.clear()
        state.streaming.segments.clear()
        state.streaming.bridge_states.clear()
        state.yield_stage_output = None
        state.turn_resources_released = True

    async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
        await self._cleanup_request_ids(request_ids, abort=abort)

    async def abort_requests(self, request_ids: list[str]) -> None:
        if request_ids:
            await self._abort_request_ids(list(dict.fromkeys(request_ids)))


__all__ = ["DuplexOrchestrator", "DuplexOrchestratorRequestState"]
