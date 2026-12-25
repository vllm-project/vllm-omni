# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""AsyncOmniBase: the asyncio-side foundation shared by ``AsyncOmni`` and ``DuplexOmni``.

Owns the engine output pump (one consumer of the engine output queue that
routes messages to per-request queues, ACK resolvers, or a subclass hook),
engine-dead fan-out, health/shutdown, and the config accessors. Turn-based
request handling lives in ``AsyncOmni``; duplex sessions in ``DuplexOmni``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import os
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.outputs import CompletionOutput
from vllm.plugins.io_processors import get_io_processor
from vllm.utils import random_uuid
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.data import OmniACK
from vllm_omni.engine.messages import EngineQueueMessage, ErrorMessage, OutputMessage
from vllm_omni.entrypoints.omni_base import (
    OmniBase,
    OmniEngineDeadError,
    OmniServerShuttingDownError,
)
from vllm_omni.metrics.stats import OrchestratorAggregator as OrchestratorMetrics
from vllm_omni.outputs import OmniRequestOutput

if TYPE_CHECKING:
    from vllm_omni.entrypoints.client_request_state import ClientRequestState

logger = init_logger(__name__)
# A queued output wakes the final-output loop immediately; this wait only
# bounds how often the orchestrator liveness check runs while idle.
_FINAL_OUTPUT_WAIT_S = 1.0
_SHUTDOWN_REASON = "server is shutting down"
# Interval at which executor shutdown waits check whether the serving loop stopped.
_EXECUTOR_LOOP_LIVENESS_POLL_S = 0.1
# Longest the final-output loop dispatches a batch before yielding the loop.
_FINAL_OUTPUT_YIELD_INTERVAL_S = 0.001
# Shared DELETE / generate() cleanup abort bound. Env is the documented knob.
ABORT_TIMEOUT_S = float(os.environ.get("VLLM_OMNI_ABORT_TIMEOUT", 2.0))
# How long request cleanup waits for interaction-rejection callbacks.
INTERACTION_ERROR_DRAIN_TIMEOUT_S = 0.5


class AsyncEventResolver:
    """
    A generic signal aggregator designed for synchronized handshakes in
    distributed or multi-stage environments. Supports waiting for a specified
    number (expected_count) of worker signals in both inline and multiprocess modes.
    """

    def __init__(self, orchestrator=None):
        self._pending_tasks: dict[str, dict] = {}
        self.orchestrator = orchestrator
        self._lock = asyncio.Lock()

    def watch_task(self, task_id: str, expected_count: int = 1) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._pending_tasks[task_id] = {
            "future": fut,
            "expected_count": expected_count,
            "received": [],
            "start_time": time.time(),
        }
        return fut

    async def resolve(self, ack: object):
        tid = getattr(ack, "task_id", None)

        if tid is None and isinstance(ack, dict):
            tid = ack.get("task_id")
        if tid is None:
            logger.warning("Received ACK without a task_id")
            return

        async with self._lock:
            task_info = self._pending_tasks.get(tid)
            if task_info is None:
                logger.warning(f"Received stray ACK for task_id {tid}. Task might have timed out.")
                return

            task_info["received"].append(ack)
            current_count = len(task_info["received"])
            expected = task_info["expected_count"]

            orchestrator = self.orchestrator
            if orchestrator and hasattr(orchestrator, "metrics") and orchestrator.metrics:
                freed = getattr(ack, "freed_bytes", 0)
                if freed == 0 and isinstance(ack, dict):
                    freed = ack.get("freed_bytes", 0)
                orchestrator.metrics.record_vram_reclaimed(freed)

            logger.info(f"[Resolver] Task {tid} progress: {current_count}/{expected} ACKs received.")

            if current_count >= expected:
                self._pending_tasks.pop(tid)
                fut = task_info["future"]
                if not fut.done():
                    elapsed = time.time() - task_info["start_time"]
                    logger.info(f"[Resolver] Task {tid} completed successfully in {elapsed:.2f}s.")
                    fut.set_result(task_info["received"])


def _log_interaction_error_handler_failure(task: asyncio.Future) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("Interaction error callback failed", exc_info=task.exception())


def _wake_shutdown_waiter(waiter: asyncio.Future[None]) -> None:
    if not waiter.done():
        waiter.set_result(None)


class AsyncOmniBase(OmniBase):
    """Shared asyncio foundation of the async entrypoints (see module docstring)."""

    _frontend_shutting_down: bool = False
    _shutdown_owner: int | None = None
    _shutdown_owner_task: asyncio.Task[Any] | None = None
    _shutdown_done: threading.Event | None = None
    _shutdown_async_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] | None = None
    _draining: bool = False
    _in_flight: int = 0
    _drain_idle_event: asyncio.Event | None = None

    def __init__(self, *args: Any, model: str = "", **kwargs: Any) -> None:
        OmniBase.__init__(self, model=model, **kwargs)
        self._initialize_async_frontend()

        stage_index = self._get_comprehension_stage_index()
        if stage_index is None:
            self.io_processor = None
        else:
            vllm_config = self.engine.stage_vllm_configs[stage_index]
            io_processor_plugin = vllm_config.model_config.io_processor_plugin
            renderer = self.renderer
            if renderer is None:
                from vllm.renderers import renderer_from_config

                renderer = renderer_from_config(vllm_config)
            self.io_processor = get_io_processor(vllm_config, renderer, io_processor_plugin)

    def _initialize_async_frontend(self) -> None:
        """Attach engine metadata and the shared output pump without renderers."""
        self.final_output_task: asyncio.Task | None = None
        self._output_loop: asyncio.AbstractEventLoop | None = None
        self._output_loop_lock = threading.Lock()
        self._shutdown_owner = None
        self._shutdown_owner_task = None
        self._shutdown_done = threading.Event()
        self._shutdown_async_waiters = []
        self._frontend_shutting_down = False
        self._draining = False
        self._in_flight = 0
        self._drain_idle_event = None
        self.event_resolver = AsyncEventResolver(orchestrator=self)
        self.config_path = self.engine.config_path
        self.input_processor = self.engine.input_processor
        self.endpoint_restrictions = self.engine.endpoint_restrictions
        self.io_processor = None

    # ==================== Subclass seam ====================

    def _route_engine_message(self, msg: Any) -> bool:
        """Consume an engine output message the subclass owns (return True when consumed)."""
        del msg
        return False

    def _on_engine_dead(self, error: str) -> None:
        """Seam: the output pump is ending because the engine died (default: nothing).

        ``DuplexOmni`` ends every session handle here; turn-based requests are
        already failed through their per-request queues.
        """
        del error

    async def _release_rejected_interaction(self, request_id: str, event_id: str) -> None:
        """Seam: drop engine-side state held for a rejected interaction (default: nothing)."""
        del request_id, event_id

    def _dispatch_interaction_error(self, req_state: ClientRequestState, msg: ErrorMessage) -> None:
        """Report a rejected mid-stream interaction without failing its request.

        The orchestrator reports a rejected interaction as a non-fatal error
        tagged with the event_id. The generation keeps running, so the error
        goes to the request's ``on_error`` callback instead of its output
        queue, where ``generate()`` would raise on it.
        """
        assert msg.request_id is not None and msg.event_id is not None
        if req_state.interaction_errors_closed:
            # The request is already cleaning up, and a callback started now
            # would outlive both the drain and the request state.
            logger.warning(
                "[%s] Interaction %s rejected while req %s was finishing: %s",
                self._name,
                msg.event_id,
                msg.request_id,
                msg.error,
            )
            return
        task = asyncio.ensure_future(
            self._report_interaction_rejection(req_state, msg.request_id, msg.event_id, msg.error)
        )
        req_state.interaction_error_tasks.add(task)
        task.add_done_callback(req_state.interaction_error_tasks.discard)
        task.add_done_callback(_log_interaction_error_handler_failure)

    async def _report_interaction_rejection(
        self, req_state: ClientRequestState, request_id: str, event_id: str, error: str
    ) -> None:
        # Release before notifying: the caller may reuse the event_id at once,
        # and a later release would drop that new reservation.
        await self._release_rejected_interaction(request_id, event_id)
        handler = req_state.interaction_error_handler
        if handler is None:
            logger.warning("[%s] Interaction %s rejected for req %s: %s", self._name, event_id, request_id, error)
            return
        await handler(event_id, error)

    async def _drain_interaction_error_tasks(self, req_state: ClientRequestState) -> None:
        """Let pending rejection callbacks finish briefly, then cancel the rest.

        Admission closes first, so the output loop cannot add a callback
        while the wait below is suspended.
        """
        req_state.interaction_errors_closed = True
        tasks = set(req_state.interaction_error_tasks)
        if tasks:
            await asyncio.wait(tasks, timeout=INTERACTION_ERROR_DRAIN_TIMEOUT_S)
        for task in list(req_state.interaction_error_tasks):
            task.cancel()

    def _resolve_transfer_replica(self, stage_id: int, request_id: str) -> int | None:
        """Look up the sticky-routed replica for (stage_id, request_id).

        Used as the ``replica_resolver`` callback by ``OrchestratorAggregator``
        to label transfer_* metrics without plumbing replica ids through
        ``TransferEdgeStats`` / ``StageRequestStats`` / connector adapters.
        Returns None when stage_id is out of range or the request hasn't been
        bound to a replica yet — the metric emit then defensive-skips.
        """
        pools = getattr(self.engine, "stage_pools", None)
        if pools is None or not (0 <= stage_id < len(pools)):
            return None
        return pools[stage_id].get_bound_replica_id(request_id)

    def _get_comprehension_stage_index(self) -> int | None:
        fallback_idx: int | None = None
        for idx, stage_config in enumerate(self.engine.stage_configs):
            stage_vllm_config = self.engine.stage_vllm_configs[idx]
            if stage_vllm_config is None:
                continue
            if fallback_idx is None:
                fallback_idx = idx
            if stage_config.is_comprehension:
                return idx
        return fallback_idx

    @property
    def renderer(self):
        """Return the renderer from the engine input processor when available."""
        if self.input_processor is None:
            return None
        return self.input_processor.renderer

    def resolve_entry_stage_id(self, input_modalities: Iterable[str]) -> int:
        """Return the stage a request with ``input_modalities`` enters at: 1 when stage 0 declares
        ``bypass_without_modalities`` and the request carries none of them, else 0."""
        stage_configs = self.engine.stage_configs
        bypass_without = set(getattr(stage_configs[0], "bypass_without_modalities", ())) if stage_configs else set()
        return 1 if bypass_without and bypass_without.isdisjoint(input_modalities) else 0

    def get_stage_renderer(self, stage_id: int):
        """Return the renderer for chat requests that bypass stage 0 and enter at ``stage_id``."""
        return self.engine.get_stage_renderer(stage_id)

    @property
    def vllm_config(self):
        """Return engine-provided frontend config, or select a local stage's config."""
        get_config = getattr(self.engine, "get_frontend_vllm_config", None)
        if get_config is not None:
            return get_config()
        stage_index = self._get_comprehension_stage_index()
        if stage_index is None:
            return None
        return self.engine.stage_vllm_configs[stage_index]

    async def get_vllm_config(self) -> Any:
        """Compatibility helper for call sites expecting async vllm config access."""
        return self.vllm_config

    def get_diffusion_od_config(self) -> Any | None:
        """Return engine-provided frontend config, or inspect local diffusion clients."""
        get_config = getattr(self.engine, "get_frontend_diffusion_od_config", None)
        if get_config is not None:
            return get_config()
        saw_diffusion_stage = any(stage_config.stage_type == "diffusion" for stage_config in self.engine.stage_configs)
        for stage_client in self.engine.stage_clients:
            if getattr(stage_client, "stage_type", None) != "diffusion":
                continue

            od_config = getattr(stage_client, "od_config", None)
            if od_config is not None:
                return od_config

            inner_engine = getattr(stage_client, "_engine", None)
            od_config = getattr(inner_engine, "od_config", None)
            if od_config is not None:
                return od_config

        # Out-of-process diffusion clients don't carry od_config (it lives in the
        # worker); fall back to the engine's model_class_name resolution.
        if saw_diffusion_stage:
            return self.engine.get_diffusion_od_config()

        return None

    @property
    def model_config(self):
        """Return the model config for the comprehension stage when present."""
        vllm_config = self.vllm_config
        if vllm_config is None:
            return None
        return vllm_config.model_config

    @staticmethod
    def _get_unique_request_id(external_request_id: str):
        """Get a random new request ID for this request; at the server level,
        this is usually set by the calling entrypoint, but in direct calls, we
        need to set it explicitly since we do not allow empty IDs.

        NOTE: in the upstream vLLM, this is done in the InputProcessor's
        `assign_request_id`.
        """
        uuid = random_uuid()
        prefix = "" if not external_request_id else f"{external_request_id}-"
        return f"{prefix}{uuid:.8}"

    # ==================== Processing Methods ====================

    async def _process_orchestrator_results(
        self,
        request_id: str,
        metrics: OrchestratorMetrics,
        final_stage_id_for_e2e: int,
        req_start_ts: dict[str, float],
        wall_start_ts: float,
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        """Read results from the Orchestrator (via the request's asyncio.Queue)
        and yield OmniRequestOutput objects.

        The Orchestrator handles all stage-to-stage transfers. This method
        only processes final outputs that arrive on the per-request queue.
        """
        req_state = self.request_states.get(request_id)
        if req_state is None:
            return

        while True:
            result = await req_state.queue.get()

            if isinstance(result, ErrorMessage):
                self._raise_error_message(result, request_id=request_id)

            if not isinstance(result, OutputMessage):
                logger.warning("[AsyncOmni] Dropping unexpected per-request message %r", result)
                continue
            req_state.started = True

            stage_id = result.stage_id

            self._check_engine_output_error(result, request_id, stage_id)

            # Process the result (constructs OmniRequestOutput)
            output_to_yield = self._process_single_result(
                result,
                stage_id,
                metrics,
                req_start_ts,
                wall_start_ts,
                final_stage_id_for_e2e,
            )

            if output_to_yield:
                # Set the external request ID back to the user yielded input
                output_to_yield.request_id = req_state.external_request_id or output_to_yield.request_id
                logger.debug(
                    "[AsyncOmni] req=%s stage-%s yielding final_output_type=%s",
                    request_id,
                    stage_id,
                    getattr(output_to_yield, "final_output_type", None),
                )
                yield output_to_yield

            # The Orchestrator sets "finished" when the final stage is done
            if result.finished:
                break

    # ==================== Output Handler ====================

    def _check_frontend_admission(self) -> None:
        """Bind the serving loop before a request can park or register."""
        # Serialize the first admission check with shutdown before any loop
        # has been bound, even when no output pump has started.
        if self._output_loop is None:
            with self._output_loop_lock:
                self._output_loop = asyncio.get_running_loop()
        if self.is_shutting_down:
            raise OmniServerShuttingDownError(_SHUTDOWN_REASON)

    @property
    def is_shutting_down(self) -> bool:
        """True once shutdown starts draining or closing the frontend."""
        return self._frontend_shutting_down or self._draining

    @contextlib.asynccontextmanager
    async def in_flight(self) -> AsyncIterator[None]:
        """Count post-generation API work (encoding, saving) that a shutdown drain waits for."""
        if self._output_loop is None:
            with self._output_loop_lock, contextlib.suppress(RuntimeError):
                self._output_loop = asyncio.get_running_loop()
        self._in_flight += 1
        try:
            yield
        finally:
            self._in_flight -= 1
            self._notify_drain_if_idle()

    def _has_active_work(self) -> bool:
        return bool(self.request_states) or self._in_flight > 0

    def _notify_drain_if_idle(self) -> None:
        event = self._drain_idle_event
        if event is not None and not self._has_active_work():
            event.set()

    def _log_summary_and_cleanup(self, request_id: str, reason: str = "stage_error") -> None:
        super()._log_summary_and_cleanup(request_id, reason=reason)
        self._notify_drain_if_idle()

    def _final_output_handler(self) -> None:
        """Start the final output handler if not already running.

        This handler reads messages from the Orchestrator output queue and
        routes them to per-request asyncio.Queues.
        """
        self._check_frontend_admission()
        if self.final_output_task is not None:
            return

        engine = self.engine

        async def _final_output_loop():
            """Background coroutine that dispatches final outputs to request queues."""
            try:
                last_yield = time.monotonic()
                while True:
                    msgs: list[EngineQueueMessage] = await engine.get_outputs_async(timeout=_FINAL_OUTPUT_WAIT_S)
                    if not msgs:
                        # Timed out with the orchestrator alive; loop for the
                        # periodic liveness check.
                        continue

                    for msg in msgs:
                        if time.monotonic() - last_yield >= _FINAL_OUTPUT_YIELD_INTERVAL_S:
                            await asyncio.sleep(0)
                            last_yield = time.monotonic()
                        if self._route_engine_message(msg):
                            continue

                        if isinstance(msg, dict) and msg.get("type") == "ack":
                            ack_data = msg.get("ack")
                            tid = getattr(ack_data, "task_id", "unknown")
                            logger.info(f"[{self._name}] Intercepted wrapped ACK for task {tid}")
                            await self.event_resolver.resolve(ack_data)
                            continue
                        if isinstance(msg, OmniACK):
                            logger.info(f"[{self._name}] Intercepted raw ACK object: {msg.task_id}")
                            await self.event_resolver.resolve(msg)
                            continue
                        if hasattr(msg, "task_id"):
                            tid = getattr(msg, "task_id")
                            logger.info(f"[{self._name}] Intercepted task-ID object: {tid}")
                            await self.event_resolver.resolve(msg)
                            continue

                        if isinstance(msg, ErrorMessage):
                            # Route request-scoped errors to that request's queue and
                            # keep the loop alive. A request whose stage replica died
                            # and was evicted gets a fatal error delivered here; only
                            # that request fails (its consumer raises), the server
                            # stays up for other stages/requests (#4285). A fatal
                            # error without a request_id is a genuine engine-wide
                            # death and falls through to the except handler below.
                            if msg.request_id is not None:
                                req_state = self.request_states.get(msg.request_id)
                                if req_state is not None and not msg.fatal and msg.event_id is not None:
                                    # A rejected mid-stream interaction is scoped to
                                    # its event: report it, keep the generation running.
                                    self._dispatch_interaction_error(req_state, msg)
                                elif req_state is not None:
                                    await req_state.queue.put(msg)
                                else:
                                    logger.warning(
                                        "[%s] dropping error for unknown req %s",
                                        self._name,
                                        msg.request_id,
                                    )
                                continue
                            if not msg.fatal:
                                continue

                        should_continue, _, stage_id, req_state = self._handle_output_message(msg)
                        if should_continue:
                            continue

                        assert req_state is not None
                        req_state.stage_id = stage_id

                        # Route to the per-request queue
                        await req_state.queue.put(msg)

                    await asyncio.sleep(0)
                    last_yield = time.monotonic()

            except asyncio.CancelledError:
                raise
            except OmniEngineDeadError as e:
                logger.error("[%s] Engine dead: %s", self._name, e)
                for req_state in list(self.request_states.values()):
                    error_msg = ErrorMessage(
                        error=str(e),
                        fatal=True,
                        request_id=req_state.request_id,
                        stage_id=e.error_stage_id,
                    )
                    await req_state.queue.put(error_msg)
                self._on_engine_dead(str(e))
            except EngineDeadError as e:
                logger.error("[%s] Engine dead: %s", self._name, e)
                for req_state in list(self.request_states.values()):
                    error_msg = ErrorMessage(
                        error=str(e),
                        fatal=True,
                        request_id=req_state.request_id,
                    )
                    await req_state.queue.put(error_msg)
                self._on_engine_dead(str(e))
            except Exception as e:
                logger.exception("[%s] final_output_loop failed.", self._name)
                for req_state in list(self.request_states.values()):
                    error_msg = ErrorMessage(
                        request_id=req_state.request_id,
                        error=str(e),
                    )
                    await req_state.queue.put(error_msg)
                self.final_output_task = None
                self._on_engine_dead(str(e))

        self.final_output_task = asyncio.create_task(_final_output_loop())
        logger.debug("[AsyncOmni] Final output handler started")

    async def _settle_pending_submits(self, request_ids: list[str]) -> None:
        """Cancel and drain queue-parked submits for the given internal ids.

        A request suspended on a full request queue is not yet known to the
        Orchestrator, so its abort cannot be delegated: cancelling the submit
        task unwinds the queue put before the item is admitted, and draining
        the task guarantees no insertion lands after abort() returns.
        Already-admitted requests keep their Orchestrator-side abort path.
        """
        pending = getattr(self, "_pending_submits", None)
        if not pending:
            return
        tasks = [pending.pop(rid) for rid in request_ids if rid in pending]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _abort_internal_requests(
        self,
        request_id: str | Iterable[str],
        *,
        timeout: float = ABORT_TIMEOUT_S,
    ):
        """Abort request(s) via the Orchestrator given internal request IDs,
        which take the format <external_request_id>-<UUID>.
        """
        request_ids = [request_id] if isinstance(request_id, str) else list(request_id)
        # Request IDs are already internal, so we just need to get the matching states.
        internal_req_ids = [rid for rid in request_ids if rid in self.request_states]
        # A submit parked on a full request queue would be admitted after this
        # abort returned; revoke it before delegating to the Orchestrator.
        await self._settle_pending_submits(internal_req_ids)
        try:
            # Unbind generate() if abort_async blocks in the executor.
            await asyncio.wait_for(self._abort(internal_req_ids, timeout=timeout), timeout=timeout)
        except TimeoutError:
            logger.warning(
                "[AsyncOmni] Timed out aborting %s after %.1fs; "
                "engine abort is best-effort until the current batch drains",
                ",".join(internal_req_ids),
                timeout,
            )
        except Exception:
            logger.exception("[AsyncOmni] Cleanup abort failed for %s", ",".join(internal_req_ids))

    async def _enqueue_synthetic_abort(self, request_id: str) -> None:
        """Enqueue a finished abort output so generate() can end cleanly.

        Used when the Orchestrator returned no abort output for a request
        (OP not registered yet, unbound replica, orchestrator id drop, or the
        request was revoked before admission) — without it generate() would
        hang on ``queue.get``.
        """
        state = self.request_states.get(request_id)
        queue = getattr(state, "queue", None)
        if queue is None:
            return
        final_stage_id = getattr(state, "final_stage_id", None)
        if final_stage_id is None:
            final_stage_id = 0
        stage_metadata = getattr(self, "_stage_meta_list", ())
        final_output_type = (
            getattr(stage_metadata[final_stage_id], "final_output_type", None)
            if final_stage_id < len(stage_metadata)
            else None
        ) or "text"
        await queue.put(
            self._synthetic_abort_output_message(
                request_id,
                stage_id=final_stage_id,
                final_output_type=final_output_type,
            )
        )

    async def _abort(self, request_ids: list[str], *, timeout: float | None = None) -> None:
        """Abort request IDs via the engine and enqueue terminal abort outputs.

        Waits for orchestrator abort acknowledgment, enqueues any AR terminal
        abort outputs (partial tokens) into each request's asyncio queue, then
        cancels the input pump. Frontend ``request_states`` stay registered so
        ``generate()`` can consume the terminal message in
        ``_process_orchestrator_results`` and run normal cleanup.

        When ``abort_async`` returns no output for an active request (OP not
        registered yet, unbound replica, or orchestrator id drop), enqueue a
        synthetic finished abort so ``generate()`` cannot hang on ``queue.get``.
        """
        abort_outputs = await self.engine.abort_async(request_ids, timeout=timeout) or []
        delivered: set[str] = set()
        for output_msg in abort_outputs:
            req_id = getattr(output_msg, "request_id", None)
            if req_id is None:
                continue
            state = self.request_states.get(req_id)
            if state is None:
                logger.debug("[AsyncOmni] Dropping abort output for unknown req %s", req_id)
                continue
            await state.queue.put(output_msg)
            delivered.add(req_id)
        for rid in request_ids:
            state = self.request_states.get(rid)
            if state is not None and rid not in delivered:
                await self._enqueue_synthetic_abort(rid)
                delivered.add(rid)
        for rid in request_ids:
            self._record_request_failure_once(rid, reason="client_abort")
            state = self.request_states.get(rid)
            self._cancel_input_pump(getattr(state, "input_stream_task", None))
        if self.log_stats:
            logger.info("[AsyncOmni] Aborted request(s) %s", ",".join(request_ids))

    @staticmethod
    def _cancel_input_pump(task: asyncio.Task | None) -> None:
        # A second cancel interrupts async cleanup inside the input iterator.
        if task is not None and not task.done() and not task.cancelling():  # type: ignore[attr-defined]
            task.cancel()

    @staticmethod
    def _synthetic_abort_output_message(
        request_id: str,
        *,
        stage_id: int,
        final_output_type: str,
    ) -> OutputMessage:
        """Terminal abort OutputMessage used when the engine returned none."""
        engine_output = OmniRequestOutput(
            request_id=request_id,
            finished=True,
            stage_id=stage_id,
            final_output_type=final_output_type,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="",
                    token_ids=[],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="abort",
                    stop_reason=None,
                )
            ],
        )
        return OutputMessage(
            request_id=request_id,
            stage_id=stage_id,
            replica_id=None,
            engine_outputs=engine_output,
            metrics=None,
            finished=True,
            stage_submit_ts=None,
        )

    @property
    def is_running(self) -> bool:
        """Check if the engine is running."""
        orchestrator_alive = self.engine.is_alive()
        task_alive = self.final_output_task is not None and not self.final_output_task.done()
        return orchestrator_alive and task_alive

    @property
    def _name(self) -> str:
        return type(self).__name__

    @property
    def is_stopped(self) -> bool:
        """EngineClient abstract property implementation."""
        return self.errored

    @property
    def dead_error(self) -> BaseException:
        """EngineClient abstract property implementation."""
        return OmniEngineDeadError()

    # ==================== EngineClient Interface ====================

    # The async entrypoints expose the synchronous base health check as an awaitable.
    async def check_health(self) -> None:  # type: ignore[override]
        """Use an engine's async health check, or inspect its local stage pools."""
        check_health = getattr(self.engine, "check_health_async", None)
        if check_health is not None:
            await check_health()
        else:
            OmniBase.check_health(self)

    # ==================== Shutdown ====================

    def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown the engine and release the frontend's request waiters.

        With a positive timeout (vLLM's ``--shutdown-timeout``), drain first:
        refuse new requests with 503, end unstarted requests that report their
        start, and wait up to ``timeout`` for accepted requests and in-flight
        API post-processing before closing remaining requests with 503.
        """
        if self._claim_shutdown(timeout):
            self._shutdown_owned(timeout)
        elif not self._on_serving_loop():
            # The owner may be waiting for callbacks on the serving loop.
            done = self._shutdown_wait_event()
            if done is not None:
                done.wait()

    def _shutdown_wait_event(self) -> threading.Event | None:
        done = self._shutdown_done
        if self._shutdown_owner == threading.get_ident() or done is None or done.is_set():
            return None
        return done

    async def _wait_for_shutdown_async(self) -> None:
        loop = asyncio.get_running_loop()
        current_task = asyncio.current_task()
        with self._output_loop_lock:
            if self._shutdown_done is None or self._shutdown_done.is_set():
                return
            if current_task is not None and current_task is self._shutdown_owner_task:
                return
            if self._shutdown_async_waiters is None:
                self._shutdown_async_waiters = []
            waiter: asyncio.Future[None] = loop.create_future()
            entry = (loop, waiter)
            self._shutdown_async_waiters.append(entry)
        try:
            await waiter
        finally:
            with self._output_loop_lock:
                if self._shutdown_async_waiters is not None:
                    self._shutdown_async_waiters.remove(entry)

    def _on_serving_loop(self) -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        return loop is self._output_loop or loop is getattr(self, "_idle_loop", None)

    def _claim_shutdown(self, timeout: float | None = None, *, owner_task: asyncio.Task[Any] | None = None) -> bool:
        with self._output_loop_lock:
            if self._shutdown_done is None:
                self._shutdown_done = threading.Event()
            if self._shutdown_owner is not None:
                return False
            if timeout is not None and timeout > 0 and self._on_serving_loop() and self._has_active_work():
                raise RuntimeError(
                    "Call shutdown with a positive timeout from outside the serving event loop "
                    "(for example, via await asyncio.to_thread(...))."
                )
            self._shutdown_owner = threading.get_ident()
            self._shutdown_owner_task = owner_task
            return True

    def _shutdown_owned(self, timeout: float | None = None) -> None:
        assert self._shutdown_done is not None
        try:
            if timeout is not None and timeout > 0:
                self._drain_from_executor(timeout)
            self._on_drain_end()
            self._close_async_frontend()
            self._shutdown_engine(timeout)
        finally:
            with self._output_loop_lock:
                self._shutdown_done.set()
                self._shutdown_owner_task = None
                waiters, self._shutdown_async_waiters = self._shutdown_async_waiters, None
                for loop, waiter in waiters or ():
                    # The waiting loop may have closed since registration.
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_wake_shutdown_waiter, waiter)

    def _shutdown_engine(self, timeout: float | None) -> None:
        OmniBase.shutdown(self, timeout)

    def _drain_from_executor(self, timeout: float) -> None:
        """Run the request drain on the serving loop from an external caller thread."""
        with self._output_loop_lock:
            loop = self._output_loop
            if loop is None:
                self._draining = True
                return
        if self._on_serving_loop() or not loop.is_running():
            self._draining = True
            return
        drain = self._drain(timeout)
        try:
            drain_future = asyncio.run_coroutine_threadsafe(drain, loop)
        except RuntimeError:
            drain.close()
            if not loop.is_closed():
                raise
            self._draining = True
            return
        # As in _shutdown_frontend_from_executor: a loop that stops concurrently
        # cannot run callbacks and must not wedge engine cleanup.
        while loop.is_running():
            try:
                drain_future.result(timeout=_EXECUTOR_LOOP_LIVENESS_POLL_S)
            except concurrent.futures.TimeoutError:
                continue
            except Exception:
                logger.exception("Shutdown drain failed; closing remaining requests with 503")
            return

    async def _drain(self, timeout: float) -> None:
        """Refuse new requests, end unstarted queued work, and wait up to ``timeout``."""
        self._draining = True
        self._on_drain_start()
        for req_state in list(self.request_states.values()):
            if req_state.reports_start and not req_state.started:
                self._end_request_for_shutdown(req_state)
        if self._has_active_work():
            idle_event = asyncio.Event()
            self._drain_idle_event = idle_event
            try:
                logger.info(
                    "Waiting up to %s seconds for %d requests and %d API tasks to finish",
                    timeout,
                    len(self.request_states),
                    self._in_flight,
                )
                try:
                    await asyncio.wait_for(idle_event.wait(), timeout=timeout)
                except TimeoutError:
                    remaining_ids = list(self.request_states)
                    logger.warning(
                        "Shutdown drain timed out after %s seconds; aborting %d requests (%d API tasks in flight)",
                        timeout,
                        len(remaining_ids),
                        self._in_flight,
                    )
                    self._shutdown_frontend()
                    await self._abort_engine_for_shutdown(remaining_ids)
                    return
            finally:
                self._drain_idle_event = None
        logger.info("Shutdown drain finished")

    async def _abort_engine_for_shutdown(self, request_ids: list[str]) -> None:
        """Best-effort engine abort for requests that outlived the drain budget."""
        if not request_ids:
            return
        await self._settle_pending_submits(request_ids)
        abort_async = getattr(self.engine, "abort_async", None)
        if abort_async is None:
            return
        try:
            await asyncio.wait_for(abort_async(request_ids, timeout=ABORT_TIMEOUT_S), timeout=ABORT_TIMEOUT_S)
        except TimeoutError:
            logger.warning(
                "[AsyncOmni] Timed out aborting %s during shutdown after %.1fs",
                ",".join(request_ids),
                ABORT_TIMEOUT_S,
            )
        except Exception:
            logger.exception("[AsyncOmni] Engine abort during shutdown failed for %s", ",".join(request_ids))

    def _on_drain_start(self) -> None:
        """Wake any subclass-owned admission waiters when draining begins."""

    def _on_drain_end(self) -> None:
        """Release subclass resources after draining or on immediate shutdown."""

    def _close_async_frontend(self) -> None:
        """Close admission and finish loop-owned cleanup before engine teardown."""
        with self._output_loop_lock:
            loop = self._output_loop
            if loop is None:
                # No output task or request can register before observing this.
                self._frontend_shutting_down = True

        if loop is not None and not self._frontend_shutting_down:
            try:
                caller_loop = asyncio.get_running_loop()
            except RuntimeError:
                caller_loop = None
            if loop.is_running() and caller_loop is not loop:
                self._shutdown_frontend_from_executor(loop)
            else:
                self._shutdown_frontend()

    def _shutdown_frontend_from_executor(self, loop: asyncio.AbstractEventLoop) -> None:
        """Wait for the serving loop callback before engine teardown."""
        finished = threading.Event()

        def stop_frontend() -> None:
            try:
                self._shutdown_frontend()
            finally:
                finished.set()

        try:
            loop.call_soon_threadsafe(stop_frontend)
        except RuntimeError:
            if not loop.is_closed():
                raise
            return
        # The launcher awaits this executor call, leaving the serving loop free
        # to deliver the errors. If the loop stops concurrently, no callback
        # can run and the executor must still be able to release the engine.
        while not finished.wait(timeout=_EXECUTOR_LOOP_LIVENESS_POLL_S) and loop.is_running():
            pass

    def _shutdown_frontend(self) -> None:
        """Close admission and stop the output pump on its owning loop."""
        if self._frontend_shutting_down:
            return
        self._frontend_shutting_down = True

        # No coroutine can register a request between this fan-out and
        # cancellation. Each registered request can drain its own terminal error.
        for req_state in list(self.request_states.values()):
            self._end_request_for_shutdown(req_state)
        if self.final_output_task is not None:
            self.final_output_task.cancel()
            self.final_output_task = None
        self._on_frontend_shutdown()

    def _end_request_for_shutdown(self, req_state: ClientRequestState) -> None:
        """Deliver a terminal shutdown error to one registered request on the serving loop."""
        req_state.queue.put_nowait(
            ErrorMessage(
                error=_SHUTDOWN_REASON,
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                error_type="ServiceUnavailableError",
                fatal=True,
                request_id=req_state.request_id,
            )
        )
        # generate() can be waiting for its first input before it starts
        # reading the output queue. The pump may not have run yet.
        first_chunk_submitted = req_state.first_chunk_submitted
        if first_chunk_submitted is not None and not first_chunk_submitted.done():
            first_chunk_submitted.set_result(None)
        self._cancel_input_pump(req_state.input_stream_task)
        for task in list(req_state.interaction_error_tasks):
            task.cancel()

    def _on_frontend_shutdown(self) -> None:
        """Wake any subclass-owned frontend waiters."""
