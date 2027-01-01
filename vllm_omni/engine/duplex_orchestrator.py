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
from collections import deque
from collections.abc import Callable, Coroutine, Iterable, Mapping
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
    stage0_submit_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)
    stage0_closed: bool = False
    stage0_flushing: bool = False
    stage0_retired_units: int = 0
    stage0_has_video: bool = False


def _mapping_has_video_frames(container: Any) -> bool:
    if not isinstance(container, Mapping):
        return False
    duplex = container.get("duplex")
    if not isinstance(duplex, Mapping):
        return False
    payload = duplex.get("payload")
    if not isinstance(payload, Mapping):
        return False
    frames = payload.get("video_frames")
    return isinstance(frames, (list, tuple)) and bool(frames)


def _duplex_has_video(prompt: Any, request: Any = None) -> bool:
    """Whether a Stage-0 duplex submission carries camera frames (benefits from +1 lookahead depth)."""
    if isinstance(prompt, Mapping) and _mapping_has_video_frames(prompt.get("model_intermediate_buffer")):
        return True
    return _mapping_has_video_frames(getattr(request, "model_intermediate_buffer", None))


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
        # Checkpoint rollback can supersede a running generation without a segment stop.
        # Keep those controls on the direct path so a missing park cannot stall the session.
        capabilities = plugin.capabilities(max_sessions=duplex_session_config.max_sessions)
        self._stage0_max_inflight_units = (
            2
            if (
                not capabilities.supports_rollback_to_checkpoint
                and getattr(plugin, "prefers_stage0_unit_pacing", False) is True
            )
            else 0
        )
        self._stage0_inflight_units: dict[str, int] = {}
        self._stage0_bound_replicas: dict[str, int] = {}
        self._stage0_pending_updates: dict[str, deque[tuple[EngineCoreRequest, int, Any]]] = {}
        self._stage0_pending_bytes: dict[str, int] = {}
        self._stage0_pump_tasks: dict[str, asyncio.Task[None]] = {}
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
    def _background_tasks(self) -> list[Coroutine[Any, Any, None]]:
        return [self.session_manager.reaper_loop(self._shutdown_event)]

    async def _shutdown_extensions(self) -> None:
        inflight = getattr(self, "_stage0_inflight_units", None)
        req_ids = self.request_states.keys() | inflight.keys() if inflight else self.request_states.keys()
        await self._stop_stage0_pumps(req_ids)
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
        if stage_id == 0:
            inflight = getattr(self, "_stage0_inflight_units", None)
            bound_replicas = getattr(self, "_stage0_bound_replicas", None) or {}
            for rid in list(inflight) if inflight else ():
                bound = bound_replicas.get(rid)
                if bound is None:
                    bound = self.stage_pools[0].get_bound_replica_id(rid)
                if bound == replica_id:
                    self._drop_stage0_pacing(rid)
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
        await self._retire_replica(
            stage_id,
            replica_id,
            f"Stage-{stage_id} replica-{replica_id} is unavailable: {error}",
        )
        await super()._cleanup_dead_replica(stage_id, replica_id, error, failed_request_id=failed_request_id)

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
        del replica_id, submit_ts
        if not isinstance(req_state, DuplexOrchestratorRequestState) or req_state.fence is None:
            return False
        request_id = output.request_id
        runner = self.session_manager.runner_for_request_id(request_id)
        if runner is None:
            # Session gone: nothing may forward or reach a client.
            if stage_id == 0 and self.request_states.get(request_id) is req_state:
                self._drop_stage0_pacing(request_id)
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
        inflight = getattr(self, "_stage0_inflight_units", None)
        streaming = req_state.streaming.enabled or (stage_id == 0 and inflight is not None and request_id in inflight)
        if streaming and poll_segment_finished and getattr(output, "finished", False):
            output.finished = False
        finished = bool(getattr(output, "finished", False)) or (streaming and poll_segment_finished)
        if stage_id == 0 and self.request_states.get(request_id) is req_state:
            if poll_segment_finished:
                if not getattr(output, "_stage0_park_counted", False):
                    self._on_stage0_segment_finished(request_id)
            elif finished:
                self._drop_stage0_pacing(request_id)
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

    async def _apply_raw_terminal_stage_finish(
        self, stage_id: int, eco: OmniEngineCoreOutput, req_state: OrchestratorRequestState
    ) -> bool:
        """Account for each raw park once, even if the processor withholds or merges outputs."""
        terminal = await super()._apply_raw_terminal_stage_finish(stage_id, eco, req_state)
        rid = req_state.request_id
        inflight = getattr(self, "_stage0_inflight_units", None)
        if stage_id == 0 and inflight is not None and rid in inflight and self.request_states.get(rid) is req_state:
            if terminal or self.session_manager.runner_for_request_id(rid) is None:
                self._drop_stage0_pacing(rid)
            elif getattr(eco, "is_segment_finished", False):
                self._on_stage0_segment_finished(rid)
        return terminal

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
            if stage_id == 0 and this_poll_segment:
                setattr(output, "_stage0_park_counted", True)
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
        try:
            await self._stop_stage0_pumps(cleanup_ids)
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
    def _is_stage0_interruption_update(submission: DuplexStageSubmission, request: EngineCoreRequest) -> bool:
        """Recognize the shared append envelope and direct control prompts."""
        mib = getattr(request, "model_intermediate_buffer", None)
        duplex = mib.get("duplex") if isinstance(mib, Mapping) else None
        payload = duplex.get("payload") if isinstance(duplex, Mapping) else None
        return any(
            isinstance(item, Mapping) and (item.get("duplex_interruption") is True or item.get("interruption") is True)
            for item in (submission.prompt, duplex, payload)
        )

    def _check_stage0_owner(self, state: DuplexOrchestratorRequestState) -> None:
        """Reject stale continuations even while abort still owns the request binding."""
        if state.stage0_closed or self.request_states.get(state.request_id) is not state:
            raise RuntimeError(f"duplex Stage-0 request is no longer active: {state.request_id}")

    async def _stop_stage0_pumps(self, request_ids: Iterable[str]) -> None:
        """Fence the whole batch before waiting for senders to unwind and releasing pool bindings."""
        tasks = [task for rid in request_ids if (task := self._drop_stage0_pacing(rid)) is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _estimate_payload_bytes(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, (bytes, bytearray, memoryview)):
            return len(value)
        if isinstance(value, str):
            return len(value)
        nbytes = getattr(value, "nbytes", None)
        if isinstance(nbytes, int):
            return nbytes
        if isinstance(value, Mapping):
            return sum(DuplexOrchestrator._estimate_payload_bytes(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(DuplexOrchestrator._estimate_payload_bytes(v) for v in value)
        return 0

    @classmethod
    def _stage0_request_queued_bytes(cls, submission: DuplexStageSubmission, request: EngineCoreRequest) -> int:
        total = cls._estimate_payload_bytes(getattr(request, "model_intermediate_buffer", None))
        total += cls._estimate_payload_bytes(getattr(request, "prompt_embeds", None))
        if total <= 0:
            total = cls._estimate_payload_bytes(submission.prompt)
        return max(1, total)

    def _stage0_pending_bytes_limit(self) -> int:
        runtime_config = getattr(getattr(self, "session_manager", None), "runtime_config", None)
        limit = int(getattr(runtime_config, "max_pending_input_bytes_per_session", 8 * 1024 * 1024))
        return max(1, limit)

    def _release_stage0_queued_bytes(self, request_id: str, queued_bytes: int, session: Any) -> None:
        remaining = self._stage0_pending_bytes.get(request_id, 0) - queued_bytes
        if remaining > 0:
            self._stage0_pending_bytes[request_id] = remaining
        else:
            self._stage0_pending_bytes.pop(request_id, None)
        release = getattr(session, "release_staged_input_bytes", None)
        if callable(release):
            release(queued_bytes)

    def _drop_stage0_pacing(self, request_id: str) -> asyncio.Task[None] | None:
        """Fence this request before cleanup can yield or its ID can be reused."""
        state = self.request_states.get(request_id)
        if isinstance(state, DuplexOrchestratorRequestState):
            state.stage0_closed = True
            state.stage0_retired_units = 0
            state.stage0_has_video = False
        pending_updates = getattr(self, "_stage0_pending_updates", None)
        pending = pending_updates.pop(request_id, None) if pending_updates is not None else None
        if pending:
            for _req, queued_bytes, session in pending:
                release = getattr(session, "release_staged_input_bytes", None)
                if callable(release):
                    release(queued_bytes)
        if (pending_bytes := getattr(self, "_stage0_pending_bytes", None)) is not None:
            pending_bytes.pop(request_id, None)
        if (inflight := getattr(self, "_stage0_inflight_units", None)) is not None:
            inflight.pop(request_id, None)
        if (bound := getattr(self, "_stage0_bound_replicas", None)) is not None:
            bound.pop(request_id, None)
        pump_tasks = getattr(self, "_stage0_pump_tasks", None)
        task = pump_tasks.pop(request_id, None) if pump_tasks is not None else None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            return task
        return None

    def _stage0_inflight_limit(self, state: DuplexOrchestratorRequestState) -> int:
        """Bound per-session Stage-0 in-flight units (3 for AV so shadow vision lookahead stays full)."""
        limit = getattr(self, "_stage0_max_inflight_units", 0)
        if limit < 2:
            return 0
        return limit + 1 if state.stage0_has_video else limit

    def _on_stage0_segment_finished(self, request_id: str) -> None:
        """Consume parks in send order, including units retired by an interruption."""
        state = self.request_states.get(request_id)
        if not isinstance(state, DuplexOrchestratorRequestState) or state.stage0_closed:
            return
        if state.stage0_retired_units:
            state.stage0_retired_units -= 1
            return
        inflight_map = getattr(self, "_stage0_inflight_units", None)
        if inflight_map is None:
            return
        inflight = inflight_map.get(request_id, 0)
        if inflight:
            inflight_map[request_id] = inflight - 1
            pending_updates = getattr(self, "_stage0_pending_updates", None)
            if (
                pending_updates is not None
                and pending_updates.get(request_id)
                and inflight <= self._stage0_inflight_limit(state)
            ):
                self._schedule_stage0_update_pump(state)

    def _schedule_stage0_update_pump(self, state: DuplexOrchestratorRequestState) -> asyncio.Task[None]:
        """Keep one sender per request, including during interruption flushes."""
        rid = state.request_id
        task = self._stage0_pump_tasks.get(rid)
        if task is None or task.done():
            task = asyncio.create_task(self._pump_stage0_pending_updates(state))
            self._stage0_pump_tasks[rid] = task
        return task

    async def _pump_stage0_pending_updates(self, state: DuplexOrchestratorRequestState) -> None:
        """Send accepted updates FIFO. A rejected unit invalidates the entire suffix."""
        rid = state.request_id
        pool = self.stage_pools[0]
        pending = self._stage0_pending_updates[rid]
        replica_id = self._stage0_bound_replicas[rid]
        try:
            while pending and (
                state.stage0_flushing or self._stage0_inflight_units[rid] < self._stage0_inflight_limit(state)
            ):
                self._check_stage0_owner(state)
                if state.session_owned and self.session_manager.runner_for_request_id(rid) is None:
                    self._drop_stage0_pacing(rid)
                    return
                request, queued_bytes, charged_session = pending.popleft()
                self._release_stage0_queued_bytes(rid, queued_bytes, charged_session)
                self._stage0_inflight_units[rid] += 1
                stamp_downstream_stage_submit(state, 0, pool, already_submitted=True, after_submit=False)
                await pool.submit_update(rid, state, request, pinned_replica_id=replica_id)
                self._check_stage0_owner(state)
                stamp_downstream_stage_submit(state, 0, pool, already_submitted=True, after_submit=True)
        except Exception as exc:
            if state.stage0_closed or self.request_states.get(rid) is not state:
                return
            self._drop_stage0_pacing(rid)
            try:
                if isinstance(exc, EngineDeadError):
                    await self._handle_dead_replica(0, replica_id, exc, failed_request_id=rid)
                else:
                    await self._handle_forward_failure(rid, 0, state, exc)
            except Exception:
                logger.exception("[DuplexOrchestrator] Stage-0 failure cleanup failed for %s", rid)
            if state.stage0_flushing:
                raise
        finally:
            if self._stage0_pump_tasks.get(rid) is asyncio.current_task():
                self._stage0_pump_tasks.pop(rid)
                if not pending:
                    self._stage0_pending_updates.pop(rid, None)

    async def _flush_stage0_pending_updates_for_interruption(self, state: DuplexOrchestratorRequestState) -> None:
        """Drain the same FIFO without a capacity limit while later submits wait on the request lock."""
        rid = state.request_id
        if rid not in self._stage0_pending_updates:
            return
        state.stage0_flushing = True
        try:
            await asyncio.shield(self._schedule_stage0_update_pump(state))
        except asyncio.CancelledError:
            if self.request_states.get(rid) is state and not state.stage0_closed:
                self._drop_stage0_pacing(rid)
            raise
        finally:
            state.stage0_flushing = False
        self._check_stage0_owner(state)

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
        """Serialize admission for one Stage-0 request without waiting for ordinary queued sends."""
        context = submission.context
        if context.stage_id == 0:
            state = self.request_states.get(context.request_id)
            if not isinstance(state, DuplexOrchestratorRequestState):
                raise RuntimeError(f"duplex request was not preregistered: {context.request_id}")
            async with state.stage0_submit_lock:
                self._check_stage0_owner(state)
                inflight_units = getattr(self, "_stage0_inflight_units", None)
                if not submission.resumable and inflight_units is not None and context.request_id in inflight_units:
                    raise RuntimeError(f"cannot change an active Stage-0 request to ephemeral: {context.request_id}")
                return await self._submit_stage(submission)
        return await self._submit_stage(submission)

    async def _submit_stage(self, submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
        """Build and admit one stage request, retaining the normal direct path for idle sessions."""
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
                        self._check_stage0_owner(request_state)
                    client = pool.clients[pinned_replica_id]
                    # Independently managed workers may outlive a detached client.
                    # Only a process this deployment owns can hold a durable lease.
                    if getattr(getattr(client, "resources", None), "engine_manager", None) is not None:
                        self._window_replicas[context.session_id] = (pinned_replica_id, client)
            if pinned_replica_id is not None:
                pool.bind_request_to_replica(context.request_id, pinned_replica_id)
            route_kwargs: dict[str, Any] = {} if pinned_replica_id is None else {"pinned_replica_id": pinned_replica_id}
            request_state.streaming.enabled = submission.resumable
            prompt_dict = dict(submission.prompt)
            has_precomputed = submission.resumable and (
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
                if submission.resumable:
                    # Preserve additional_information without leaking Stage0's model_intermediate_buffer downstream.
                    addl_info = prompt_dict.get("additional_information")
                    if isinstance(addl_info, dict):
                        request_state.prompt = {"additional_information": dict(addl_info)}
                else:
                    request_state.prompt = dict(submission.prompt)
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
                    resumable=submission.resumable,
                    **validation,
                )
                if self.request_states.get(context.request_id) is not request_state:
                    raise RuntimeError("duplex request cancelled during input preprocessing")
            if submission.resumable:
                if keeps_window and isinstance(request.model_intermediate_buffer, dict):
                    duplex = request.model_intermediate_buffer.get("duplex")
                    if isinstance(duplex, dict):
                        duplex["session_window_owned"] = context.session_id in self._window_replicas
                if has_precomputed and submission.input_capacity is not None:
                    self._input_capacity_validator(submission.input_capacity)(
                        length_from_prompt_token_ids_or_embeds(request.prompt_token_ids, request.prompt_embeds)
                    )
            request.external_req_id = request.request_id
            mm_features = getattr(request, "mm_features", None)
            if mm_features is not None:
                request_state.mm_features = mm_features
            pool = self.stage_pools[context.stage_id]
            if mark_submitting is not None:
                mark_submitting()
            rid = context.request_id
            pace_stage0 = (
                context.stage_id == 0 and submission.resumable and getattr(self, "_stage0_max_inflight_units", 0) >= 2
            )
            is_interruption = False
            if pace_stage0:
                self._check_stage0_owner(request_state)
                has_video = request_state.stage0_has_video or _duplex_has_video(submission.prompt, request)
                inflight = self._stage0_inflight_units.get(rid, 0)
                if not submission.already_submitted:
                    if rid in self._stage0_inflight_units:
                        raise RuntimeError(f"duplex Stage-0 request already submitted: {rid}")
                elif rid not in self._stage0_bound_replicas:
                    raise RuntimeError(f"duplex Stage-0 request has no successful initial submission: {rid}")
                elif self._is_stage0_interruption_update(submission, request):
                    is_interruption = True
                    await self._flush_stage0_pending_updates_for_interruption(request_state)
                elif inflight or rid in self._stage0_pending_updates:
                    replica_id = self._stage0_bound_replicas[rid]
                    queued_bytes = self._stage0_request_queued_bytes(submission, request)
                    limit = self._stage0_pending_bytes_limit()
                    current_staged = self._stage0_pending_bytes.get(rid, 0)
                    session = None
                    if getattr(self, "session_manager", None) is not None:
                        runner = self.session_manager.runner_for_request_id(rid)
                        session = getattr(runner, "session", None)
                    mailbox_queued = int(getattr(getattr(session, "_input", None), "queued_input_bytes", 0))
                    if current_staged + mailbox_queued + queued_bytes > limit:
                        raise DuplexInputCapacityError(
                            "Duplex session has too many pending Stage-0 input bytes",
                            code="input_backpressure",
                        )
                    pending_queue = self._stage0_pending_updates.setdefault(rid, deque())
                    pending_queue.append((request, queued_bytes, session))
                    self._stage0_pending_bytes[rid] = current_staged + queued_bytes
                    charge = getattr(session, "charge_staged_input_bytes", None)
                    if callable(charge):
                        charge(queued_bytes)
                    request_state.stage0_has_video = has_video
                    if inflight < self._stage0_inflight_limit(request_state):
                        self._schedule_stage0_update_pump(request_state)
                    return self._record_stage_admission(request_state, context, replica_id)
                self._stage0_inflight_units[rid] = self._stage0_inflight_units.get(rid, 0) + 1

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
                replica = pinned_replica_id
                if pace_stage0:
                    if self.request_states.get(rid) is not request_state or request_state.stage0_closed:
                        raise
                    if replica is None:
                        replica = self._stage0_bound_replicas.get(rid)
                    self._drop_stage0_pacing(rid)
                if replica is not None:
                    await self._handle_dead_replica(context.stage_id, replica, exc)
                raise
            except BaseException:
                if pace_stage0 and self.request_states.get(rid) is request_state and not request_state.stage0_closed:
                    if not submission.already_submitted:
                        self._stage0_inflight_units.pop(rid, None)
                    elif is_interruption:
                        self._drop_stage0_pacing(rid)
                    else:
                        self._stage0_inflight_units[rid] = 0
                raise
            if pace_stage0:
                self._check_stage0_owner(request_state)
                request_state.stage0_has_video = has_video
                self._stage0_bound_replicas[rid] = replica_id
                if is_interruption:
                    request_state.stage0_retired_units += self._stage0_inflight_units[rid]
                    self._stage0_inflight_units[rid] = 0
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
            if pace_stage0:
                self._check_stage0_owner(request_state)
        return self._record_stage_admission(request_state, context, replica_id)

    def _record_stage_admission(
        self, request_state: DuplexOrchestratorRequestState, context: DuplexStageRequestContext, replica_id: int
    ) -> DuplexStageSubmissionResult:
        """Record logical admission separately from the actual stage send clock."""
        request_state.stage_fences[context.stage_id] = context.fence
        request_state.request_timestamp = _time.time()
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
        target_stage = self._resolve_next_stage_id(source_stage_id, plan.target_stage_id)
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

    async def abort_requests(self, request_ids: list[str]) -> None:
        data_plane_ids = [rid for rid in dict.fromkeys(request_ids) if not duplex_is_turn_controller_request(rid)]
        if data_plane_ids:
            await self._stop_stage0_pumps(data_plane_ids)
            await self._abort_request_ids(data_plane_ids)


__all__ = ["DuplexOrchestrator", "DuplexOrchestratorRequestState"]
