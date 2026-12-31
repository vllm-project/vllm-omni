# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Subprocess entry point for the diffusion engine.

StageDiffusionProc runs DiffusionEngine in a child process,
communicating with StageDiffusionClient via ZMQ (PUSH/PULL).
"""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing.connection
import signal
from collections.abc import AsyncGenerator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import msgspec
import zmq
import zmq.asyncio
from vllm.logger import init_logger
from vllm.utils.network_utils import get_open_zmq_ipc_path, zmq_socket_ctx
from vllm.utils.system_utils import get_mp_context
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.utils import (
    CoreEngine,
    CoreEngineLaunch,
    EngineZmqAddresses,
)
from vllm.v1.utils import shutdown

from vllm_omni.diffusion.data import (
    DiffusionRequestAbortedError,
    is_diffusion_request_started_output,
)
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.distributed.omni_connectors.utils.serialization import (
    OmniMsgpackDecoder,
    OmniMsgpackEncoder,
)
from vllm_omni.distributed.omni_coordinator import OmniCoordClientForStage
from vllm_omni.engine.stage_init_deadline import wait_for_engine_startup_with_deadline
from vllm_omni.engine.stage_init_utils import set_death_signal
from vllm_omni.errors import client_error_metadata
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.metrics.utils import diffusion_exception_metrics, diffusion_scheduler_waiting_metrics
from vllm_omni.outputs import OmniRequestOutput

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)


_SIGNAL_EXIT_BASE = 128


def _signal_exit_code(signum: int) -> int:
    """Return the conventional process exit code for signal-driven exits."""
    return _SIGNAL_EXIT_BASE + signum


class StageDiffusionProc:
    """Subprocess entry point for diffusion inference.

    Manages DiffusionEngine lifecycle, async request processing,
    and ZMQ-based communication with StageDiffusionClient.
    """

    DIFFUSION_PROC_DEAD = b"DIFFUSION_PROC_DEAD"
    _DEAD_SENTINEL_SEND_TIMEOUT_S = 5.0
    _sharing_quiesced = False

    def __init__(self, model: str, od_config: OmniDiffusionConfig) -> None:
        self._model = model
        self._od_config = od_config
        self._engine: DiffusionEngine | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False
        self._sharing_quiesced = False
        # Set by ``_run_loop`` to the live dispatch task dict so
        # :attr:`queue_length` can report in-flight requests for the
        # OmniCoordinator heartbeat hook.
        self._active_tasks: dict[str, asyncio.Task] | None = None
        # Set when a request-handler detects that the engine's multiproc
        # executor has died (e.g. a worker process crashed and the executor's
        # monitor thread closed it). Once set, ``_run_loop`` raises and its
        # ``except`` sends ``DIFFUSION_PROC_DEAD`` *before* its ``finally``
        # drains ``rpc_task`` (which may wait on a blocked executor RPC
        # thread); ``run_loop`` then releases the sockets and the subprocess
        # exits non-zero. Keep that notify-before-drain order. Without
        # this, the run_loop would swallow per-request errors and keep
        # serving 500s indefinitely while heartbeats still report UP.
        self._fatal_event: asyncio.Event | None = None

    @property
    def queue_length(self) -> int:
        """Number of in-flight diffusion requests.

        Returns 0 before :meth:`run_loop` starts and after it exits.
        """
        tasks = self._active_tasks
        return 0 if tasks is None else len(tasks)

    def _is_executor_dead(self) -> bool:
        """True iff the multiproc executor has been closed or marked failed.

        requests" case: ``MultiprocDiffusionExecutor`` sets ``is_dead`` from its
        worker-monitor thread the moment any worker process exits; every
        subsequent ``execute_request`` / ``collective_rpc`` then raises
        ``RuntimeError("DiffusionExecutor is closed.")`` inside the engine.
        Callers in ``run_loop`` use this to decide whether a per-request
        failure is recoverable or fatal.
        """
        if self._engine is None:
            return False
        executor: DiffusionExecutor | None = getattr(self._engine, "executor", None)
        if executor is None:
            return False
        return executor.is_dead

    def _signal_fatal_engine_failure(self, reason: str) -> None:
        """Idempotently signal ``run_loop`` to tear down on a fatal engine error."""
        if self._fatal_event is None or self._fatal_event.is_set():
            return
        logger.error(
            "[StageDiffusionProc] fatal engine failure detected (%s); "
            "signaling run_loop to send DIFFUSION_PROC_DEAD and exit.",
            reason,
        )
        self._fatal_event.set()

    def _watch_executor_failure(self, loop: asyncio.AbstractEventLoop) -> None:
        """Tear down when the executor fails between requests.

        Executor monitors fire failure callbacks from their own threads, so
        the signal is marshalled onto ``run_loop``'s event loop.
        """
        executor: DiffusionExecutor | None = getattr(self._engine, "executor", None)
        if executor is None:
            return

        def _on_executor_failure() -> None:
            # The loop is closed once run_loop has exited; nothing to signal.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._signal_fatal_engine_failure, "diffusion executor failed")

        executor.register_failure_callback(_on_executor_failure)
        if executor.is_dead:
            self._signal_fatal_engine_failure("diffusion executor failed before run_loop started")

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Enrich config, create DiffusionEngine and thread pool."""
        self._enrich_config()
        self._engine = DiffusionEngine.make_engine(self._od_config)
        self._executor = ThreadPoolExecutor(max_workers=1)
        logger.info("StageDiffusionProc initialized with model: %s", self._model)

    def _enrich_config(self) -> None:
        """Load model metadata from HuggingFace and populate od_config fields."""
        self._od_config.enrich_config()

    def _require_engine(self) -> DiffusionEngine:
        engine = self._engine
        if engine is None:
            raise RuntimeError("StageDiffusionProc engine is not initialized")
        return engine

    # ------------------------------------------------------------------
    # Request processing
    # ------------------------------------------------------------------

    async def _process_request(
        self,
        request_id: str,
        prompt: Any,
        sampling_params_dict: dict,
        kv_sender_info: dict[str, Any] | None = None,
        on_request_started: Callable[[OmniRequestOutput], Awaitable[None]] | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
        payload_sender_info: dict[str, Any] | None = None,
    ) -> OmniRequestOutput:
        """Build a diffusion request and consume DiffusionEngine.step_streaming() to completion."""
        engine = self._require_engine()
        sampling_params = OmniDiffusionSamplingParams.from_dict(sampling_params_dict)

        request = OmniDiffusionRequest(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            kv_sender_info=kv_sender_info,
            kv_transfer_params=kv_transfer_params,
            payload_sender_info=payload_sender_info,
        )

        # Non-streaming callers share the streaming engine path but only
        # return the final output.
        result = None
        async for results in engine.step_streaming(request):
            output = results[0]
            if is_diffusion_request_started_output(output) and on_request_started is not None:
                if not output.request_id:
                    output.request_id = request_id
                await on_request_started(output)
                continue
            result = output
        if result is None:
            raise RuntimeError("Diffusion execution finished without output.")
        if not result.request_id:
            result.request_id = request_id
        return result

    async def _process_streaming_request(
        self,
        request_id: str,
        prompt: Any,
        sampling_params_dict: dict,
        kv_sender_info: dict[str, Any] | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
        payload_sender_info: dict[str, Any] | None = None,
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        """Process a streaming diffusion request and yield the results from DiffusionEngine.step_streaming()."""
        engine = self._require_engine()
        sampling_params = OmniDiffusionSamplingParams.from_dict(sampling_params_dict)

        request = OmniDiffusionRequest(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            kv_sender_info=kv_sender_info,
            kv_transfer_params=kv_transfer_params,
            payload_sender_info=payload_sender_info,
        )

        async for results in engine.step_streaming(request):
            result = results[0]
            if not result.request_id:
                result.request_id = request_id
            yield result

    # ------------------------------------------------------------------
    # Collective RPC dispatch
    # ------------------------------------------------------------------

    async def _handle_collective_rpc(
        self,
        method: str,
        timeout: float | None,
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """Dispatch collective RPC calls to DiffusionEngine.

        LoRA methods remap arguments and post-process results to match
        the contract that ``AsyncOmni`` provides.
        """
        engine = self._require_engine()
        if method in ("weight_sharing_quiesce", "weight_sharing_drain"):
            if method == "weight_sharing_quiesce":
                self._sharing_quiesced = True
            else:
                for request_id in list(self._active_tasks or {}):
                    engine.abort(request_id)
            active = list((self._active_tasks or {}).values())
            if active:
                await asyncio.gather(*active)
            return True
        # Feedback only changes condition-protected host state and must not
        # wait behind an executor RPC for the current GPU chunk.
        if method in ("update_streaming_playback", "track_streaming_interaction", "release_streaming_output"):
            return getattr(engine, method)(*args, **(kwargs or {}))

        loop = asyncio.get_running_loop()

        async def run_executor(method: Callable[..., Any], *method_args: Any) -> Any:
            """Finish a worker-thread RPC before propagating task cancellation."""
            future = loop.run_in_executor(self._executor, method, *method_args)
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                # Cancelling the asyncio wrapper does not cancel the thread.
                # Drain the shielded future before run_loop closes the engine
                # and executor, so teardown cannot race a live collective RPC.
                try:
                    await asyncio.shield(future)
                except BaseException:
                    pass
                raise

        if method == "profile":
            is_start = args[0] if args else True
            profile_prefix = args[1] if len(args) > 1 else None
            return await run_executor(partial(engine.profile, is_start, profile_prefix, **(kwargs or {})))

        if method == "add_lora":
            # Reconstruct LoRARequest after IPC if needed.
            lora_request = args[0] if args else kwargs.get("lora_request")
            if lora_request is not None:
                from vllm.lora.request import LoRARequest

                if not isinstance(lora_request, LoRARequest):
                    lora_request = msgspec.convert(lora_request, LoRARequest)
            results = await run_executor(
                engine.collective_rpc,
                "add_lora",
                timeout,
                (),
                {"lora_request": lora_request},
                None,
            )
            return all(results) if isinstance(results, list) else results

        if method == "remove_lora":
            results = await run_executor(
                engine.collective_rpc,
                "remove_lora",
                timeout,
                args,
                kwargs or {},
                None,
            )
            return all(results) if isinstance(results, list) else results

        if method == "list_loras":
            results = await run_executor(
                engine.collective_rpc,
                "list_loras",
                timeout,
                (),
                {},
                None,
            )
            if not isinstance(results, list):
                return results or []
            merged: set[int] = set()
            for part in results:
                merged.update(part or [])
            return sorted(merged)

        if method == "pin_lora":
            lora_id = args[0] if args else kwargs.get("adapter_id")
            results = await run_executor(
                engine.collective_rpc,
                "pin_lora",
                timeout,
                (),
                {"adapter_id": lora_id},
                None,
            )
            return all(results) if isinstance(results, list) else results

        # Fall back to DiffusionEngine.collective_rpc for all other methods
        # (e.g. worker extension RPCs like "test_extension_name").
        return await run_executor(
            engine.collective_rpc,
            method,
            timeout,
            args,
            kwargs or {},
            None,
        )

    # ------------------------------------------------------------------
    # ZMQ event loop
    # ------------------------------------------------------------------

    async def run_loop(
        self,
        request_address: str,
        response_address: str,
    ) -> None:
        """Async event loop handling ZMQ messages from StageDiffusionClient."""
        ctx = zmq.asyncio.Context()
        request_socket: zmq.asyncio.Socket | None = None
        response_socket: zmq.asyncio.Socket | None = None
        response_connected = False
        dead_notified = False

        async def notify_client_dead() -> None:
            # Send the death sentinel so the client can detect the fatal
            # failure promptly (mirrors EngineCoreProc._send_engine_dead).
            # A PUSH socket without a connected peer blocks on send, so skip
            # the sentinel in that case and bound the send so a stuck client
            # cannot hang teardown.
            nonlocal dead_notified
            if dead_notified or not response_connected or response_socket is None:
                return
            dead_notified = True
            try:
                response_socket.setsockopt(zmq.LINGER, 4000)
                await asyncio.wait_for(
                    response_socket.send(StageDiffusionProc.DIFFUSION_PROC_DEAD),
                    timeout=StageDiffusionProc._DEAD_SENTINEL_SEND_TIMEOUT_S,
                )
            except Exception:
                logger.warning("Failed to send DIFFUSION_PROC_DEAD sentinel to client.")
                # The client is not draining responses; do not let close()
                # linger flushing queued messages past the send timeout.
                response_socket.setsockopt(zmq.LINGER, 0)

        try:
            request_socket = ctx.socket(zmq.PULL)
            response_socket = ctx.socket(zmq.PUSH)
            # Connect the response side first so a request-side connect
            # failure can still be reported to the client.
            response_socket.connect(response_address)
            response_connected = True
            request_socket.connect(request_address)
            await self._run_loop(request_socket, response_socket, notify_client_dead)
        except Exception:
            # Covers connect and loop initialization failures; dispatch
            # failures have already notified the client inside _run_loop.
            await notify_client_dead()
            raise
        finally:
            self._active_tasks = None
            self._fatal_event = None
            if request_socket is not None:
                request_socket.close()
            if response_socket is not None:
                response_socket.close()
            ctx.term()

    async def _run_loop(
        self,
        request_socket: zmq.asyncio.Socket,
        response_socket: zmq.asyncio.Socket,
        notify_client_dead: Callable[[], Awaitable[None]],
    ) -> None:
        """Initialize and dispatch requests within the transport lifetime."""

        encoder = OmniMsgpackEncoder()
        decoder = OmniMsgpackDecoder()
        engine = self._require_engine()

        tasks: dict[str, asyncio.Task] = {}
        # Expose the live task dict so :attr:`queue_length` (used by the
        # OmniCoordinator heartbeat hook) can read the in-flight count.
        self._active_tasks = tasks
        # Wakes the main recv loop when a request-handler detects a fatal
        # engine failure so we tear down promptly instead of swallowing
        # "DiffusionExecutor is closed" on every subsequent request.
        fatal_event = asyncio.Event()
        self._fatal_event = fatal_event
        self._watch_executor_failure(asyncio.get_running_loop())

        async def _dispatch_request(
            request_id: str,
            prompt: Any,
            sampling_params_dict: dict,
            kv_sender_info: dict[str, Any] | None = None,
            kv_transfer_params: dict[str, Any] | None = None,
            payload_sender_info: dict[str, Any] | None = None,
        ) -> None:
            """Process a single diffusion request and send the response."""
            try:
                if not self._od_config.streaming_output:

                    async def _send_request_started(output: OmniRequestOutput) -> None:
                        await response_socket.send(encoder.encode({"type": "result", "output": output}))

                    result = await self._process_request(
                        request_id,
                        prompt,
                        sampling_params_dict,
                        kv_sender_info=kv_sender_info,
                        on_request_started=_send_request_started,
                        kv_transfer_params=kv_transfer_params,
                        payload_sender_info=payload_sender_info,
                    )
                    await response_socket.send(encoder.encode({"type": "result", "output": result}))
                else:
                    async for result in self._process_streaming_request(
                        request_id,
                        prompt,
                        sampling_params_dict,
                        kv_sender_info=kv_sender_info,
                        kv_transfer_params=kv_transfer_params,
                        payload_sender_info=payload_sender_info,
                    ):
                        await response_socket.send(encoder.encode({"type": "result", "output": result}))
            except DiffusionRequestAbortedError as e:
                logger.info(
                    "request_id: %s aborted: %s",
                    request_id,
                    str(e),
                )
                metrics = diffusion_exception_metrics(e)
                if metrics:
                    await response_socket.send(
                        encoder.encode(
                            {
                                "type": "metrics",
                                "metrics": metrics,
                            }
                        )
                    )
            except Exception as e:
                logger.exception("Diffusion request %s failed: %s", request_id, e)
                status_code, error_type = client_error_metadata(e)
                await response_socket.send(
                    encoder.encode(
                        {
                            "type": "error",
                            "request_id": request_id,
                            "error": str(e),
                            "status_code": status_code,
                            "error_type": error_type,
                            "metrics": diffusion_exception_metrics(e),
                        }
                    )
                )
                # Per-request errors are usually recoverable, but a closed
                # executor means every future request will get the same
                # "DiffusionExecutor is closed" error. Signal the main loop
                # to send DIFFUSION_PROC_DEAD and exit so the head's hub
                # demotes this replica instead of waiting on the heartbeat
                # timeout (~30 s by default).
                if self._is_executor_dead():
                    self._signal_fatal_engine_failure(f"add_request {request_id}: {e!s}")
            finally:
                tasks.pop(request_id, None)

        async def _dispatch_rpc(msg: dict[str, Any]) -> None:
            rpc_id = msg["rpc_id"]
            try:
                result = await self._handle_collective_rpc(
                    msg["method"],
                    msg.get("timeout"),
                    tuple(msg.get("args", ())),
                    msg.get("kwargs", {}),
                )
                await response_socket.send(
                    encoder.encode(
                        {
                            "type": "rpc_result",
                            "rpc_id": rpc_id,
                            "result": result,
                        }
                    )
                )
            except Exception as e:
                logger.exception("Collective RPC %s failed: %s", msg["method"], e)
                await response_socket.send(
                    encoder.encode(
                        {
                            "type": "error",
                            "rpc_id": rpc_id,
                            "error": str(e),
                        }
                    )
                )
                # Collective RPCs run through the same multiproc
                # executor — a closed executor means every future
                # RPC fails the same way, so tear down promptly.
                if self._is_executor_dead():
                    self._signal_fatal_engine_failure(f"collective_rpc {msg['method']} (rpc_id={rpc_id}): {e!s}")

        rpc_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)

        scheduler_metrics_queue: asyncio.Queue[int] = asyncio.Queue(maxsize=1)

        def _queue_scheduler_metrics(n_waiting: int) -> None:
            try:
                scheduler_metrics_queue.put_nowait(n_waiting)
            except asyncio.QueueFull:
                scheduler_metrics_queue.get_nowait()
                scheduler_metrics_queue.put_nowait(n_waiting)

        engine.set_scheduler_waiting_callback(_queue_scheduler_metrics)

        async def _scheduler_metrics_worker() -> None:
            while True:
                n_waiting = await scheduler_metrics_queue.get()
                await response_socket.send(
                    encoder.encode(
                        {
                            "type": "metrics",
                            "metrics": diffusion_scheduler_waiting_metrics(n_waiting),
                        }
                    )
                )

        async def _rpc_worker() -> None:
            while True:
                await _dispatch_rpc(await rpc_queue.get())

        # Preserve ordinary RPC order while recv handles playback and aborts.
        rpc_task = asyncio.create_task(_rpc_worker(), name="diffusion-rpc-worker")
        metrics_task = asyncio.create_task(_scheduler_metrics_worker(), name="diffusion-scheduler-metrics")

        try:
            while True:
                # Await recv and fatal_event concurrently so the loop wakes
                # up immediately when a per-request handler signals a fatal
                # engine failure — even if no fresh ZMQ frame arrives.
                recv_task: asyncio.Task = asyncio.ensure_future(request_socket.recv())
                fatal_task: asyncio.Task = asyncio.ensure_future(fatal_event.wait())
                try:
                    done, pending = await asyncio.wait(
                        [recv_task, fatal_task, rpc_task, metrics_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for waiter in (recv_task, fatal_task):
                        if not waiter.done():
                            waiter.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await waiter
                if rpc_task in done:
                    await rpc_task
                if metrics_task in done:
                    await metrics_task
                if fatal_event.is_set():
                    raise RuntimeError(
                        "StageDiffusionProc executor reported permanent failure; tearing down the diffusion subprocess."
                    )
                raw = recv_task.result()
                msg = decoder.decode(raw)
                msg_type = msg.get("type")

                if msg_type == "add_request":
                    if self._sharing_quiesced:
                        raise RuntimeError("request received after sharing stage quiescence")
                    request_id = msg["request_id"]
                    task = asyncio.create_task(
                        _dispatch_request(
                            request_id,
                            msg["prompt"],
                            msg["sampling_params"],
                            msg.get("kv_sender_info"),
                            kv_transfer_params=msg.get("kv_transfer_params"),
                            payload_sender_info=msg.get("payload_sender_info"),
                        )
                    )
                    tasks[request_id] = task

                elif msg_type == "abort":
                    for rid in msg.get("request_ids", []):
                        # Let the request task consume the terminal abort
                        # output so it can publish the scheduler snapshot.
                        engine.abort(rid)

                elif msg_type == "collective_rpc":
                    if msg["method"] in (
                        "update_streaming_playback",
                        "track_streaming_interaction",
                        "release_streaming_output",
                    ):
                        await _dispatch_rpc(msg)
                    else:
                        try:
                            rpc_queue.put_nowait(msg)
                        except asyncio.QueueFull:
                            await response_socket.send(
                                encoder.encode(
                                    {
                                        "type": "error",
                                        "rpc_id": msg["rpc_id"],
                                        "error": "Too many pending collective RPCs",
                                    }
                                )
                            )

                elif msg_type == "get_load":
                    try:
                        sched = getattr(engine, "scheduler", None)
                        if sched is None:
                            waiting, running = 0, 0
                            waiting_ids: list[str] = []
                            running_ids: list[str] = []
                        else:
                            waiting = len(getattr(sched, "_waiting", ()) or ())
                            running = len(getattr(sched, "_running", ()) or ())
                            waiting_ids = list(getattr(sched, "_waiting", ()) or [])
                            running_ids = list(getattr(sched, "_running", ()) or [])
                    except Exception:
                        logger.debug("get_load: failed to read scheduler state", exc_info=True)
                        waiting, running = 0, 0
                        waiting_ids, running_ids = [], []
                    await response_socket.send(
                        encoder.encode(
                            {
                                "type": "load_result",
                                "waiting": int(waiting),
                                "running": int(running),
                                "waiting_ids": waiting_ids,
                                "running_ids": running_ids,
                            }
                        )
                    )

                elif msg_type == "shutdown":
                    break

        except Exception:
            # Notify before draining rpc_task: cancelling it waits for any
            # in-flight executor RPC thread, which may block for a long time.
            await notify_client_dead()
            raise

        finally:
            engine.set_scheduler_waiting_callback(None)
            rpc_task.cancel()
            metrics_task.cancel()
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(rpc_task, metrics_task, *tasks.values(), return_exceptions=True)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release engine and thread pool resources."""
        if self._closed:
            return
        self._closed = True

        if self._engine is not None:
            try:
                self._engine.close()
            except Exception as e:
                logger.warning("Error closing diffusion engine: %s", e)

        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False)
            except Exception as e:
                logger.warning("Error shutting down executor: %s", e)

    # ------------------------------------------------------------------
    # Subprocess entry point
    # ------------------------------------------------------------------

    @staticmethod
    def _open_startup_handshake(
        handshake_address: str,
        *,
        local_client: bool,
        headless: bool,
    ) -> tuple[zmq.Context, zmq.Socket, EngineZmqAddresses]:
        ctx = zmq.Context()
        socket = ctx.socket(zmq.DEALER)
        socket.setsockopt(zmq.IDENTITY, (0).to_bytes(2, "little"))
        socket.connect(handshake_address)
        addresses = EngineCoreProc.startup_handshake(
            socket,
            local_client=local_client,
            headless=headless,
            parallel_config=None,
        )
        return ctx, socket, addresses

    @staticmethod
    def _send_startup_ready(
        handshake_socket: zmq.Socket,
        *,
        local_client: bool,
        headless: bool,
    ) -> None:
        handshake_socket.send(
            msgspec.msgpack.encode(
                {
                    "status": "READY",
                    "local": local_client,
                    "headless": headless,
                }
            )
        )

    @classmethod
    def run_diffusion_proc(
        cls,
        model: str,
        od_config: OmniDiffusionConfig,
        handshake_address: str,
        *,
        local_client: bool,
        headless: bool,
        omni_coordinator_address: str | None = None,
        omni_stage_id: int | None = None,
        omni_replica_id: int = 0,
    ) -> None:
        """Entry point for the diffusion subprocess.

        Omni-specific kwargs (mirroring :meth:`StageEngineCoreProc.run_stage_core`):
          - ``omni_coordinator_address``: ROUTER address of the head-side
            OmniCoordinator. When set, a :class:`OmniCoordClientForStage`
            reports the diffusion replica's status + queue length.
          - ``omni_stage_id``: logical stage id; required when
            ``omni_coordinator_address`` is set.
          - ``omni_replica_id``: cluster-unique replica id within the
            stage (logging / metrics only).
        """
        from vllm_omni.plugins import load_omni_general_plugins

        shutdown_requested = False

        set_death_signal(signal.SIGTERM)

        def signal_handler(signum: int, frame: Any) -> None:
            nonlocal shutdown_requested
            if not shutdown_requested:
                shutdown_requested = True
                raise SystemExit(_signal_exit_code(signum))

        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        # ``spawn`` starts this process with a fresh interpreter, so plugin
        # side effects (for example, custom diffusion loader hooks) must be
        # applied again before the engine is constructed.
        load_omni_general_plugins()

        proc = cls(model, od_config)
        coord_client: OmniCoordClientForStage | None = None
        handshake_ctx: zmq.Context | None = None
        handshake_socket: zmq.Socket | None = None
        try:
            handshake_ctx, handshake_socket, addresses = cls._open_startup_handshake(
                handshake_address,
                local_client=local_client,
                headless=headless,
            )
            request_address = addresses.inputs[0]
            response_address = addresses.outputs[0]

            proc.initialize()

            cls._send_startup_ready(
                handshake_socket,
                local_client=local_client,
                headless=headless,
            )
            handshake_socket.close()
            handshake_ctx.term()
            handshake_socket = None
            handshake_ctx = None

            # Wire OmniCoordClientForStage *after* READY. The address pair is
            # owned by the frontend client; this proc connects to it as the
            # backend runtime.
            if omni_coordinator_address is not None:
                if omni_stage_id is None:
                    raise ValueError("omni_stage_id must be provided when omni_coordinator_address is set")
                coord_client = OmniCoordClientForStage(
                    coord_zmq_addr=omni_coordinator_address,
                    input_addr=request_address,
                    output_addr=response_address,
                    stage_id=int(omni_stage_id),
                )

                def _refresh_queue_length() -> None:
                    coord_client._queue_length = proc.queue_length  # type: ignore[union-attr]

                coord_client._on_heartbeat = _refresh_queue_length

                logger.info(
                    "StageDiffusionProc registered with OmniCoordinator (stage_id=%d replica_id=%d coord=%s)",
                    omni_stage_id,
                    omni_replica_id,
                    omni_coordinator_address,
                )

            asyncio.run(proc.run_loop(request_address, response_address))

        except SystemExit:
            logger.debug("StageDiffusionProc exiting.")
            raise
        except Exception:
            logger.exception("StageDiffusionProc encountered a fatal error.")
            raise
        finally:
            if handshake_socket is not None:
                handshake_socket.close(linger=0)
            if handshake_ctx is not None:
                handshake_ctx.term()
            if coord_client is not None:
                with contextlib.suppress(RuntimeError):
                    coord_client.close()
            proc.close()


class StageDiffusionProcManager:
    """Owns a StageDiffusionProc subprocess.

    Mirrors the small process-lifecycle surface used by vLLM's
    CoreEngineProcManager while keeping diffusion's custom wire protocol.
    """

    def __init__(
        self,
        *,
        model: str,
        od_config: OmniDiffusionConfig,
        stage_init_timeout: int,
        handshake_address: str | None = None,
        addresses: EngineZmqAddresses | None = None,
        omni_coordinator_address: str | None = None,
        omni_stage_id: int | None = None,
        omni_replica_id: int = 0,
    ) -> None:
        self.uses_multiproc = DiffusionExecutor.get_class(od_config).uses_multiproc
        handshake_address = handshake_address or get_open_zmq_ipc_path()
        addresses = addresses or EngineZmqAddresses(
            inputs=[get_open_zmq_ipc_path()],
            outputs=[get_open_zmq_ipc_path()],
        )

        ctx = get_mp_context()
        from vllm_omni.distributed.weight_sharing.runtime import CONFIG_KEY
        from vllm_omni.distributed.weight_sharing.worker_registry import ConsumerWorkerRegistry

        self.sharing_workers = getattr(od_config, "_sharing_worker_registry", None)
        if CONFIG_KEY in od_config.additional_config and not isinstance(self.sharing_workers, ConsumerWorkerRegistry):
            raise RuntimeError("shared consumer startup requires the owner's worker registry")
        proc = ctx.Process(
            target=StageDiffusionProc.run_diffusion_proc,
            name="StageDiffusionProc",
            kwargs={
                "model": model,
                "od_config": od_config,
                "handshake_address": handshake_address,
                "local_client": True,
                "headless": False,
                "omni_coordinator_address": omni_coordinator_address,
                "omni_stage_id": omni_stage_id,
                "omni_replica_id": omni_replica_id,
            },
        )
        self.proc = proc
        self.distributed_executor_backend = od_config.distributed_executor_backend
        self.addresses = addresses
        self.manager_stopped = False
        self.failed_proc_name: str | None = None

        try:
            proc.start()
            self._wait_until_started(handshake_address, stage_init_timeout)
        except Exception as exc:
            if self.sharing_workers is None:
                raise
            from vllm_omni.distributed.weight_sharing.worker_registry import ConsumerStartupError

            try:
                self.sharing_workers.terminate(timeout=10.0)
            except Exception:
                logger.exception("Shared consumer startup cleanup is unconfirmed")
            raise ConsumerStartupError(str(exc), registry=self.sharing_workers) from exc

    @classmethod
    def launch_headless(
        cls,
        *,
        model: str,
        od_config: OmniDiffusionConfig,
        handshake_address: str,
        addresses: EngineZmqAddresses,
        omni_coordinator_address: str | None,
        omni_stage_id: int,
        omni_replica_id: int,
    ) -> StageDiffusionProcManager:
        """Launch a headless diffusion backend that connects to head-owned sockets."""
        self = cls.__new__(cls)
        self.uses_multiproc = DiffusionExecutor.get_class(od_config).uses_multiproc
        ctx = get_mp_context()
        proc = ctx.Process(
            target=StageDiffusionProc.run_diffusion_proc,
            name="StageDiffusionProc",
            kwargs={
                "model": model,
                "od_config": od_config,
                "handshake_address": handshake_address,
                "local_client": False,
                "headless": True,
                "omni_coordinator_address": omni_coordinator_address,
                "omni_stage_id": omni_stage_id,
                "omni_replica_id": omni_replica_id,
            },
        )
        proc.start()
        self.proc = proc
        self.distributed_executor_backend = od_config.distributed_executor_backend
        self.addresses = addresses
        self.manager_stopped = False
        self.failed_proc_name = None
        return self

    def _wait_until_started(self, handshake_address: str, stage_init_timeout: int) -> None:
        try:
            with zmq_socket_ctx(handshake_address, zmq.ROUTER, bind=True) as handshake_socket:
                wait_for_engine_startup_with_deadline(
                    handshake_socket,
                    [CoreEngine(index=0, local=True)],
                    SimpleNamespace(
                        data_parallel_size_local=1,
                        data_parallel_hybrid_lb=False,
                        data_parallel_external_lb=False,
                    ),
                    False,
                    None,
                    CoreEngineLaunch(
                        engine_manager=self,
                        coordinator=None,
                        addresses=self.addresses,
                        tensor_queue=None,
                        # StageDiffusionProcManager is not a CoreEngineProcManager,
                        # so upstream's isinstance-gated sentinel registration would
                        # be skipped; watch the subprocess directly so a proc death
                        # during handshake is still detected.
                        watched_frontend_processes=[self.proc],
                    ),
                    timeout=stage_init_timeout,
                    kill_processes=lambda: shutdown([self.proc]),
                    stage_label=f"Diffusion stage process {self.proc.name}",
                )
        except Exception:
            shutdown([self.proc])
            raise

    def shutdown(self, timeout: float | None = None) -> None:
        self.manager_stopped = True
        shutdown([self.proc], timeout=timeout)

    def wait_for_shutdown(self, timeout: float | None = None) -> bool:
        """Wait for subprocess cleanup without sending a termination signal."""
        self.manager_stopped = True
        self.proc.join(timeout)
        return not self.proc.is_alive()

    def sentinels(self) -> list[int]:
        return [self.proc.sentinel]

    def finished_procs(self) -> dict[str, int]:
        if self.proc.exitcode is None:
            return {}
        return {self.proc.name: self.proc.exitcode}

    def monitor_engine_liveness(self) -> None:
        try:
            multiprocessing.connection.wait([self.proc.sentinel])
        except Exception:
            return
        if self.proc.exitcode not in (None, 0) and not self.manager_stopped:
            self.failed_proc_name = self.proc.name
        self.shutdown()
