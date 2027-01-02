# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import multiprocessing.connection
import os
import queue
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from typing import TYPE_CHECKING, Any, cast

import zmq
from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.executor.multiproc_executor import set_multiprocessing_worker_envs

from vllm_omni.diffusion.data import (
    SHUTDOWN_MESSAGE,
    AsyncDiffusionOutput,
    AsyncOutputKind,
    DiffusionOutput,
    uses_rank_local_dp_concurrency,
)
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor, PipelineStepFutures
from vllm_omni.diffusion.executor.async_output_cache import AsyncOutputFutureMixin
from vllm_omni.diffusion.ipc import DIFFUSION_RPC_RESULT_ENVELOPE, unpack_diffusion_output_shm
from vllm_omni.diffusion.sched.request_scheduler import (
    build_rank_local_dp_extra_args_signature,
    build_request_batch_sampling_params_key,
    is_empty_dp_prompt,
    text_encoder_input_signature,
    uses_text_encoder_allgather,
)
from vllm_omni.diffusion.utils.future_utils import try_set_exception, try_set_result
from vllm_omni.diffusion.utils.pipeline_utils import validate_custom_pipeline_config
from vllm_omni.diffusion.worker import WorkerProc
from vllm_omni.platforms import OMNI_PLATFORM_ENV, current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

logger = init_logger(__name__)


@contextmanager
def _worker_platform_env(od_config: Any) -> Iterator[None]:
    """Make spawned workers of a CPU stage resolve the host-CPU OmniPlatform.

    The environment is only changed around ``Process.start()`` so other
    stages launched from this process keep their accelerator platform.
    """
    if getattr(od_config, "execution_device", None) != "cpu":
        yield
        return
    previous = os.environ.get(OMNI_PLATFORM_ENV)
    os.environ[OMNI_PLATFORM_ENV] = "cpu"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(OMNI_PLATFORM_ENV, None)
        else:
            os.environ[OMNI_PLATFORM_ENV] = previous


_DEQUEUE_TIMEOUT_S = 5.0
_DLO_DP_WAVE_TIMEOUT_S = float(os.environ.get("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", 600.0))
_WORKER_SHUTDOWN_GRACE_S = 15.0
# TorchNPU runtime finalization can outlast application-level worker cleanup.
_NPU_WORKER_SHUTDOWN_GRACE_S = 60.0
_WORKER_TERMINATE_GRACE_S = 5.0
_WORKER_KILL_GRACE_S = 5.0
_RESULT_PUMP_JOIN_TIMEOUT_S = 2.0
_RESULT_PUMP_IDLE_TIMEOUT_S = 1.0
_RESULT_PUMP_RECHECK_S = 0.005
_BROADCAST_ENQUEUE_POLL_INTERVAL_S = 0.05


@dataclass
class _ExecutorShutdownCleaner:
    """Finalizer that shuts down executor worker processes."""

    broadcast_mq: MessageQueue | None = None
    num_workers: int = 0
    processes: list[BaseProcess] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __call__(self, *, wait: bool = False) -> None:
        """Clean up background resources."""
        # The worker monitor and an explicit shutdown may race. A retry must
        # not signal/join the same Process objects while cleanup is in flight.
        if not self._lock.acquire(blocking=wait):
            return
        try:
            self._cleanup()
        finally:
            self._lock.release()

    def _cleanup(self) -> None:
        if self.broadcast_mq is not None:
            try:
                for _ in range(self.num_workers):
                    self.broadcast_mq.enqueue(SHUTDOWN_MESSAGE, timeout=1.0)

            except Exception as exc:
                logger.warning("Failed to send shutdown signal: %s", exc)
            finally:
                self.broadcast_mq = None

        if self.processes:
            alive = [proc for proc in self.processes if proc.is_alive()]
            shutdown_grace = (
                _NPU_WORKER_SHUTDOWN_GRACE_S if current_omni_platform.is_npu() else _WORKER_SHUTDOWN_GRACE_S
            )
            for action, grace in (
                (None, shutdown_grace),
                ("terminate", _WORKER_TERMINATE_GRACE_S),
                ("kill", _WORKER_KILL_GRACE_S),
            ):
                if not alive:
                    break
                if action is not None:
                    for proc in alive:
                        try:
                            logger.warning("Calling %s on diffusion worker %s (pid=%s)", action, proc.name, proc.pid)
                            getattr(proc, action)()
                        except OSError:
                            logger.exception("Failed to %s diffusion worker %s (pid=%s)", action, proc.name, proc.pid)

                deadline = time.monotonic() + grace
                for proc in alive:
                    try:
                        proc.join(max(0.0, deadline - time.monotonic()))
                    except OSError:
                        logger.exception("Failed to join diffusion worker %s (pid=%s)", proc.name, proc.pid)
                alive = [proc for proc in alive if proc.is_alive()]

            logger.info("Diffusion worker exit codes: %s", [(proc.pid, proc.exitcode) for proc in self.processes])
            self.processes = alive
            if alive:
                logger.error(
                    "Diffusion worker cleanup incomplete after kill: %s; retaining processes for shutdown retry",
                    [(proc.name, proc.pid) for proc in alive],
                )


class MultiprocDiffusionExecutor(AsyncOutputFutureMixin, DiffusionExecutor):
    uses_multiproc: bool = True
    supports_async_step_pp: bool = True

    # Class-level defaults so tests using object.__new__ (without _init_executor)
    # don't hit AttributeError when collective_rpc accesses these.
    _rpc_wave_id: int = 0
    _failure_notified: bool = False

    def _init_executor(self) -> None:
        self._processes: list[BaseProcess] = []
        self._closed = False
        self._is_failed = False
        self._failure_notified = False
        self._failure_callbacks: list[Callable[[], None]] = []
        # The executor pins a spawn context instead of relying on the global
        # start method: wake_events below are created here, in _init_executor,
        # while _launch_workers only switches the global start method to spawn
        # later. mp.Event() would therefore come from the default (fork)
        # context and then be pickled into spawn-Process args, which is
        # unsupported — sync primitives must come from the same context as the
        # processes that consume them.
        self._mp_context = mp.get_context("spawn")
        self._result_mq: MessageQueue | None = None
        self._result_mqs: list[MessageQueue] = []
        self._rpc_wave_id: int = 0

        num_workers = cast(int, self.od_config.num_gpus)
        validate_custom_pipeline_config(
            getattr(self.od_config, "custom_pipeline_args", None),
            getattr(self.od_config, "worker_extension_cls", None),
        )
        self.wake_events = [self._mp_context.Event() for _ in range(num_workers)]

        self._broadcast_mq = self._init_broadcast_queue(num_workers)
        broadcast_handle = self._broadcast_mq.export_handle()

        # Launch workers
        processes, result_handles = self._launch_workers(broadcast_handle, self.wake_events)
        self._processes = processes

        shutdown_cleaner = _ExecutorShutdownCleaner(
            broadcast_mq=self._broadcast_mq,
            num_workers=num_workers,
            processes=self._processes,
        )
        self._shutdown_cleaner: _ExecutorShutdownCleaner | None = shutdown_cleaner
        self._finalizer = weakref.finalize(self, shutdown_cleaner)

        try:
            self._result_mqs = [self._init_result_queue(handle) for handle in result_handles]
            self._result_mq = self._result_mqs[0]
        except Exception:
            self.shutdown()
            raise

        # Async output: result pump thread for dispatching AsyncDiffusionOutput
        # messages in request-mode (step_execution=False).
        self._rpc_id_counter = 0
        self._rpc_id_lock = threading.Lock()
        self._rpc_futures: dict[str, concurrent.futures.Future[AsyncDiffusionOutput]] = {}
        self._output_futures: dict[str, concurrent.futures.Future[DiffusionOutput]] = {}
        self._completed_outputs: dict[str, concurrent.futures.Future[DiffusionOutput]] = {}
        self._batch_split_map: dict[str, dict[str, str]] = {}  # batch_id -> {per_req_id: request_id}
        # Bounded memory of ids drained by drop_output() so a late
        # wait_output_ready() fails fast instead of hanging on a new Future.
        self._dropped_output_ids: OrderedDict[str, None] = OrderedDict()
        self._futures_lock = threading.RLock()
        self._chunk_ready_handler: Callable[..., None] | None = None
        self._pump_running = False
        self._pump_stop = threading.Event()
        # When pumps are active they are the sole readers of the worker result
        # queues; non-async messages are placed here for collective_rpc().
        self._sync_result_buffer: queue.Queue = queue.Queue()
        if (
            not self.od_config.step_execution
            or getattr(self.od_config.parallel_config, "pipeline_parallel_size", 1) > 1
        ):
            self._start_result_pump()

        self._start_worker_monitor()

    def _init_broadcast_queue(self, num_workers: int) -> MessageQueue:
        return MessageQueue(
            n_reader=num_workers,
            n_local_reader=num_workers,
            local_reader_ranks=list(range(num_workers)),
        )

    def _init_result_queue(self, result_handle: Handle | None) -> MessageQueue:
        if result_handle is None:
            raise RuntimeError("Failed to get result queue handle from workers")
        result_mq = MessageQueue.create_from_handle(result_handle, 0)
        if (
            self.od_config.step_execution
            and getattr(self.od_config.parallel_config, "pipeline_parallel_size", 1) > 1
            and result_mq._spin_condition is not None
        ):
            result_mq._spin_condition.busy_loop_s = 0.0
        return result_mq

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("DiffusionExecutor is closed.")
        if self._result_mq is None:
            raise RuntimeError("Result queue is closed")
        if self._broadcast_mq is None:
            raise RuntimeError("Broadcast queue is closed")

    def _dequeue_one_with_failure_polling(
        self,
        deadline: float | None,
        method: str,
        result_mq: MessageQueue | None = None,
    ) -> Any:
        """Block until one result message, polling ``_is_failed`` between chunk timeouts.

        When async output is enabled, the pumps are the sole readers of the
        worker result queues; non-async messages are placed in
        _sync_result_buffer, so this method reads from there instead.
        """
        while True:
            if deadline is None:
                chunk_timeout = _DEQUEUE_TIMEOUT_S
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"RPC call to {method} timed out.")
                chunk_timeout = min(_DEQUEUE_TIMEOUT_S, remaining)
            if self._pump_running:
                try:
                    return self._sync_result_buffer.get(timeout=chunk_timeout)
                except queue.Empty:
                    if self._is_failed or self._closed:
                        raise EngineDeadError()
                    continue
            else:
                queue_to_read = result_mq if result_mq is not None else self._result_mq
                if queue_to_read is None:
                    raise RuntimeError("Result queue is closed")
                try:
                    return queue_to_read.dequeue(timeout=chunk_timeout)
                except (TimeoutError, zmq.error.Again):
                    if self._is_failed:
                        raise EngineDeadError()
                    continue

    @staticmethod
    def _raise_for_rpc_error_dict(response: Any) -> None:
        if isinstance(response, dict) and response.get("status") == "error":
            raise RuntimeError(
                f"Worker failed with error '{response.get('error')}', "
                "please check the stack trace above for the root cause"
            )

    @staticmethod
    def _unwrap_rpc_result_envelope(response: Any, *, expected_num_ranks: int | None = None) -> Any:
        if not (isinstance(response, dict) and response.get("type") == DIFFUSION_RPC_RESULT_ENVELOPE):
            return response

        method = response.get("method", "<unknown>")
        rank_statuses = response.get("rank_statuses")
        if not isinstance(rank_statuses, list):
            rank_statuses = []
        failed = [status for status in rank_statuses if not (isinstance(status, dict) and status.get("ok") is True)]
        if failed:
            details = "; ".join(
                f"rank {status.get('rank')}: {status.get('error_type') or 'Error'}: {status.get('error')}"
                if isinstance(status, dict)
                else repr(status)
                for status in failed
            )
            tracebacks = "\n\n".join(
                f"rank {status.get('rank')} traceback:\n{status['traceback']}"
                for status in failed
                if isinstance(status, dict) and status.get("traceback")
            )
            if tracebacks:
                details = f"{details}\n\n{tracebacks}"
            raise RuntimeError(f"RPC '{method}' failed on worker rank(s): {details}")
        if expected_num_ranks is not None:
            ranks = {
                rank
                for status in rank_statuses
                if isinstance(status, dict)
                and isinstance((rank := status.get("rank")), int)
                and not isinstance(rank, bool)
            }
            expected_ranks = set(range(expected_num_ranks))
            if len(rank_statuses) != expected_num_ranks or ranks != expected_ranks:
                raise RuntimeError(
                    f"RPC '{method}' returned incomplete rank statuses: "
                    f"got {len(rank_statuses)} entries (ranks={sorted(ranks)}), "
                    f"expected ranks 0..{expected_num_ranks - 1}."
                )

        result = response.get("result")
        if isinstance(result, bool):
            # Only bool-returning RPCs participate in the all-rank AND.
            # Non-bool results leave bool_result unset and are ignored here.
            bool_results = [
                status.get("bool_result") for status in rank_statuses if status.get("bool_result") is not None
            ]
            if bool_results and not all(bool_results):
                return False
        return result

    @staticmethod
    def _handle_rpc_response(response: Any, *, expected_num_ranks: int | None = None) -> Any:
        MultiprocDiffusionExecutor._raise_for_rpc_error_dict(response)
        response = MultiprocDiffusionExecutor._unwrap_rpc_result_envelope(
            response, expected_num_ranks=expected_num_ranks
        )
        # After unwrapping, a worker method result may itself be the same
        # {"status": "error"} shape produced by worker_busy_loop transport
        # failures. Preserve the pre-envelope error handling for that case.
        MultiprocDiffusionExecutor._raise_for_rpc_error_dict(response)
        return response

    _MAX_STALE_DISCARDS = 16

    def _validate_wave_id(
        self,
        response: Any,
        expected_wave_id: int,
        deadline: float | None,
        method: str,
        result_mq: MessageQueue | None = None,
        *,
        require_envelope: bool = False,
    ) -> Any:
        """Discard stale RPC responses from a previous wave."""
        discards = 0
        while discards < self._MAX_STALE_DISCARDS:
            if require_envelope:
                if isinstance(response, dict) and response.get("wave_id") == expected_wave_id:
                    self._raise_for_rpc_error_dict(response)
                if (
                    isinstance(response, dict)
                    and response.get("type") == DIFFUSION_RPC_RESULT_ENVELOPE
                    and response.get("wave_id") == expected_wave_id
                    and response.get("method") == method
                ):
                    return response
                logger.warning(
                    "Discarding unexpected RPC response while awaiting envelope "
                    "(type=%s, wave_id=%s, expected=%s, method=%s)",
                    response.get("type") if isinstance(response, dict) else type(response).__name__,
                    response.get("wave_id") if isinstance(response, dict) else None,
                    expected_wave_id,
                    method,
                )
            else:
                if not isinstance(response, dict):
                    return response
                resp_wave_id = response.get("wave_id")
                if resp_wave_id is None or resp_wave_id == expected_wave_id:
                    return response
                logger.warning(
                    "Discarding stale RPC response (wave_id=%s, expected=%s, method=%s)",
                    resp_wave_id,
                    expected_wave_id,
                    method,
                )
            discards += 1
            response = self._dequeue_one_with_failure_polling(deadline, method, result_mq)
        raise TimeoutError(
            f"Discarded {self._MAX_STALE_DISCARDS} stale RPC responses "
            f"without finding wave_id={expected_wave_id} for method={method}."
        )

    def _launch_workers(
        self,
        broadcast_handle: Handle,
        wake_events: list[Event],
    ) -> tuple[list[BaseProcess], list[Handle]]:
        od_config = self.od_config
        # The shared registry is only valid as a spawn argument. Request RPCs
        # serialize od_config with ordinary pickle, which cannot carry it.
        sharing_registry = vars(od_config).pop("_sharing_worker_registry", None)
        logger.info("Starting server...")

        num_gpus = cast(int, od_config.num_gpus)
        # Without this, every worker inherits one Torch thread per core, so an
        # N-GPU run oversubscribes the host by N x core_count. Honours a
        # user-provided OMP_NUM_THREADS.
        # Fix the per-worker thread count: core_count -> core_count / N.
        set_multiprocessing_worker_envs(local_world_size=num_gpus)
        mp.set_start_method("spawn", force=True)
        mp_context = getattr(self, "_mp_context", mp.get_context("spawn"))
        processes: list[BaseProcess] = []

        # Extract worker_extension_cls and custom_pipeline_args from od_config
        worker_extension_cls = od_config.worker_extension_cls
        custom_pipeline_args = getattr(od_config, "custom_pipeline_args", None)

        # Launch all worker processes
        scheduler_pipe_readers = []
        scheduler_pipe_writers = []

        for i in range(num_gpus):
            reader, writer = mp_context.Pipe(duplex=False)
            scheduler_pipe_writers.append(writer)
            process = mp_context.Process(
                target=WorkerProc.worker_main,
                args=(
                    i,  # rank
                    od_config,
                    writer,
                    broadcast_handle,
                    wake_events[i],
                    worker_extension_cls,
                    custom_pipeline_args,
                ),
                kwargs={"sharing_registry": sharing_registry, "parent_pid": os.getpid()},
                name=f"DiffusionWorker-{i}",
                daemon=True,
            )
            scheduler_pipe_readers.append(reader)
            if getattr(od_config, "execution_device", None) == "cpu":
                with _worker_platform_env(od_config):
                    process.start()
            else:
                process.start()
            processes.append(process)

        # Wait for all workers to be ready
        result_handles: list[Handle] = []
        for writer in scheduler_pipe_writers:
            writer.close()

        for i, reader in enumerate(scheduler_pipe_readers):
            try:
                data = reader.recv()
            except EOFError:
                logger.error(f"Rank {i} scheduler is dead. Please check if there are relevant logs.")
                processes[i].join()
                logger.error(f"Exit code: {processes[i].exitcode}")
                raise

            if data["status"] != "ready":
                raise RuntimeError("Initialization failed. Please see the error messages above.")

            result_handle = data.get("result_handle")
            if result_handle is None:
                raise RuntimeError(f"Rank {i} did not provide a result queue handle")
            result_handles.append(result_handle)

            reader.close()

        logger.debug("All workers are ready")

        return processes, result_handles

    @property
    def is_dead(self) -> bool:
        """Whether the executor is shut down or a worker has failed fatally."""
        return self._closed or self._is_failed

    def _start_worker_monitor(self) -> None:
        # Monitors worker process liveness. If any die unexpectedly,
        # logs an error, shuts down the executor and invokes the failure
        # callback to inform the engine.
        sentinels = [p.sentinel for p in self._processes]
        if not sentinels:
            return

        def _monitor() -> None:
            try:
                finished = multiprocessing.connection.wait(sentinels)
            except OSError:
                return

            if self._closed:
                return

            dead = [p for p in self._processes if p.sentinel in finished]
            if dead:
                details = []
                for p in dead:
                    code = p.exitcode
                    # Negative exitcode == killed by signal N (-9 = SIGKILL/OOM,
                    # -11 = SIGSEGV). Surface this so callers don't only see
                    # "died unexpectedly" with no root cause.
                    if code is not None and code < 0:
                        try:
                            import signal as _signal

                            sig = _signal.Signals(-code).name
                        except (ValueError, ImportError):
                            sig = f"signal {-code}"
                        details.append(f"{p.name}(exitcode={code}, {sig})")
                    else:
                        details.append(f"{p.name}(exitcode={code})")
                logger.error(
                    "Diffusion worker(s) died unexpectedly: %s",
                    details,
                )
                self._is_failed = True

            self.shutdown()
            self._notify_failure_callbacks()

        t = threading.Thread(target=_monitor, daemon=True, name="diffusion-worker-monitor")
        t.start()

    def _notify_failure_callbacks(self) -> None:
        lock = getattr(self, "_futures_lock", None)
        if lock is not None:
            with lock:
                if self._failure_notified:
                    return
                self._failure_notified = True
                callbacks = list(getattr(self, "_failure_callbacks", ()))
        else:
            if self._failure_notified:
                return
            self._failure_notified = True
            callbacks = list(getattr(self, "_failure_callbacks", ()))
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.exception("failure_callback raised")

    def _fail_closed_on_dp_wave_timeout(self, exc: TimeoutError) -> None:
        """Shut down every rank after a partial DP wave times out.

        Once one rank is stuck in a DLO AllGather, that process group cannot be
        reused safely. Shutting down the executor converts an otherwise
        permanent request hang into a bounded engine failure and lets the
        caller restart.
        """
        logger.error(
            "DLO DP collective wave timed out after %.1fs; shutting down the worker group: %s",
            _DLO_DP_WAVE_TIMEOUT_S,
            exc,
        )
        self._is_failed = True
        self.shutdown()
        self._notify_failure_callbacks()

    def _fail_closed_on_step_timeout(self, exc: TimeoutError) -> None:
        """Shut down every rank after a Step-PP submission or step times out."""
        logger.error(
            "Step-PP execution timed out; shutting down the worker group: %s",
            exc,
        )
        self._is_failed = True
        self.shutdown()
        self._notify_failure_callbacks()

    def register_failure_callback(
        self,
        callback: Callable[[], None],
    ) -> None:
        """Register a callback invoked when a worker process dies."""
        self._failure_callbacks.append(callback)

    def mark_failed(self) -> None:
        """Ensure shutdown notifies clients that this worker group is unusable."""
        with self._futures_lock:
            self._is_failed = True

    def register_chunk_ready_handler(
        self,
        handler: Callable[[str, int, DiffusionOutput | None, str | None], None] | None,
    ) -> None:
        """Register the engine callback for in-flight ``CHUNK_READY`` media.

        The result pump unpacks shared memory, caches the payload for
        ``wait_output_ready``, then calls ``handler`` without holding
        ``_futures_lock`` and without resolving the execute RPC future.
        """
        self._chunk_ready_handler = handler

    def execute_request(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Adapt request-mode scheduler output to worker execute_model RPCs.

        Returns a BatchRunnerOutput with one RunnerOutput per scheduled request.
        In async mode the result may carry async_output_id instead of the final output.
        """
        from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

        self._ensure_open()
        new_reqs = scheduler_output.scheduled_new_reqs
        runner_outputs: list[RunnerOutput] = []

        # Validate every envelope before selecting a dispatch path. In
        # particular, keep identity errors outside the RPC error wrapper so an
        # invalid request cannot be forwarded or converted into a worker output.
        from vllm_omni.diffusion.sched.interface import validate_new_request_data_identity

        for new_req in new_reqs:
            validate_new_request_data_identity(new_req)

        # Rank-local DP concurrency: when a supported sharded-weight mode is
        # active and multiple requests are scheduled, send every complete
        # NewRequestData envelope in one broadcast RPC. Each rank picks one
        # envelope, keeping its request and Diffusion KV metadata inseparable.
        # All ranks reply (unique_reply_rank=None) so we collect dp_size
        # responses and match by dp_rank.
        if len(new_reqs) > 1 and uses_rank_local_dp_concurrency(self.od_config):
            # Reuse the request scheduler's complete compatibility key.
            # Sharded-weight collectives require every DP rank to execute the
            # same collective schedule, including shape, CFG, denoise steps,
            # output count, and LoRA settings. Two default (None) step counts
            # are valid and resolve identically inside the same pipeline.
            # add_request() already resolved each attention schedule against
            # this service config and rejected invalid ones at submission.
            attention_schedule_config = self.od_config.diffusion_attention_schedule
            compatibility_keys = [
                build_request_batch_sampling_params_key(nr.req, attention_schedule_config) for nr in new_reqs
            ]
            if any(key != compatibility_keys[0] for key in compatibility_keys[1:]):
                raise ValueError(
                    "Rank-local DP concurrency requires compatible shape, CFG, "
                    "denoise schedule, output count, and LoRA settings for all "
                    "requests in one collective wave."
                )
            extra_args_signatures = {build_rank_local_dp_extra_args_signature(nr.req) for nr in new_reqs}
            if len(extra_args_signatures) > 1:
                raise ValueError(
                    "DP multi-concurrency requires all concurrent requests to "
                    "share identical extra_args. Different extra_args can change "
                    "the forward schedule and cause AllGather deadlock."
                )
            if uses_text_encoder_allgather(self.od_config):
                encoder_signatures = {text_encoder_input_signature(nr.req.prompt) for nr in new_reqs}
                if len(encoder_signatures) > 1:
                    raise ValueError(
                        "DLO text_encoder AllGather requires every concurrent request "
                        "to provide the same positive/negative prompt embedding fields."
                    )
            empty_prompt_ids = [nr.request_id for nr in new_reqs if is_empty_dp_prompt(nr.req.prompt)]
            if empty_prompt_ids:
                raise ValueError(
                    "DP multi-concurrency requires a non-empty prompt for every request; "
                    f"empty prompt request IDs: {empty_prompt_ids}."
                )

            try:
                results = self.collective_rpc(
                    "execute_model",
                    timeout=_DLO_DP_WAVE_TIMEOUT_S,
                    args=(new_reqs, self.od_config, scheduler_output.kv_prefetch_job),
                    unique_reply_rank=None,
                    exec_all_ranks=True,
                )
                results = results if isinstance(results, list) else [results]
                for i, new_req in enumerate(new_reqs):
                    res = results[i] if i < len(results) else results[0]
                    if isinstance(res, DiffusionOutput):
                        runner_outputs.append(
                            RunnerOutput(
                                request_id=new_req.request_id,
                                step_index=None,
                                finished=True,
                                result=res,
                            )
                        )
                    else:
                        raise RuntimeError(f"Unexpected response type [{i}]: {type(res)!r}")
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    self._fail_closed_on_dp_wave_timeout(exc)
                for new_req in new_reqs:
                    runner_outputs.append(
                        RunnerOutput(
                            request_id=new_req.request_id,
                            step_index=None,
                            finished=True,
                            result=DiffusionOutput.from_exception(exc),
                        )
                    )
            return BatchRunnerOutput.from_list(runner_outputs)

        for new_req in new_reqs:
            req = new_req.req
            try:
                args: tuple = (req, self.od_config, scheduler_output.kv_prefetch_job)
                if new_req.diffusion_kv_metadata is not None:
                    args += (new_req.diffusion_kv_metadata,)
                timeout_options: dict[str, Any] = {"timeout": _DLO_DP_WAVE_TIMEOUT_S}
                result = self.collective_rpc(
                    "execute_model",
                    args=args,
                    unique_reply_rank=0,
                    exec_all_ranks=True,
                    **timeout_options,
                )
                if isinstance(result, AsyncDiffusionOutput) and result.kind == AsyncOutputKind.COMPUTE_DONE:
                    runner_outputs.append(
                        RunnerOutput(
                            request_id=new_req.request_id,
                            step_index=None,
                            finished=True,
                            result=None,
                            async_output_id=result.async_output_id,
                        )
                    )
                elif isinstance(result, DiffusionOutput):
                    runner_outputs.append(
                        RunnerOutput(
                            request_id=new_req.request_id,
                            step_index=None,
                            finished=True,
                            result=result,
                        )
                    )
                else:
                    raise RuntimeError(f"Unexpected response type: {type(result)!r}")
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    self._fail_closed_on_dp_wave_timeout(exc)
                runner_outputs.append(
                    RunnerOutput(
                        request_id=new_req.request_id,
                        step_index=None,
                        finished=True,
                        result=DiffusionOutput.from_exception(exc),
                    )
                )

        return BatchRunnerOutput.from_list(runner_outputs)

    def execute_batch(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Execute request-mode work through the unified request-batch path.

        A scheduler wave with one request is the conservative serial case and
        uses the single-request worker RPC. Waves with multiple requests use the
        fused request-batch RPC and require pipeline request-batch support.

        When async output is enabled, per-request async_output_ids are
        propagated through RunnerOutput so the engine waits in
        step_streaming() instead of blocking the busy loop here.
        """
        from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

        self._ensure_open()
        if len(scheduler_output.scheduled_new_reqs) <= 1:
            return self.execute_request(scheduler_output)

        parallel_config = getattr(self.od_config, "parallel_config", None)
        dp_size = getattr(parallel_config, "data_parallel_size", 1)
        if dp_size > 1 and uses_rank_local_dp_concurrency(self.od_config):
            # Each rank runs one request; fused pipeline batching is unnecessary.
            return self.execute_request(scheduler_output)

        try:
            result = self.collective_rpc(
                "execute_model_batch",
                args=(scheduler_output, self.od_config),
                unique_reply_rank=0,
                exec_all_ranks=True,
                timeout=_DLO_DP_WAVE_TIMEOUT_S,
            )
        except TimeoutError as exc:
            # A rank that never replied leaves the process group unusable, so
            # tear the worker group down instead of letting the next wave hang
            # on it too. Mirrors the execute_request() contract.
            self._fail_closed_on_dp_wave_timeout(exc)
            raise
        if isinstance(result, AsyncDiffusionOutput) and result.kind == AsyncOutputKind.COMPUTE_DONE:
            # Propagate async_output_id to per-request RunnerOutputs so the
            # engine waits in step_streaming() instead of blocking here.
            batch_id = result.async_output_id
            if not batch_id:
                raise RuntimeError("Batch COMPUTE_DONE requires an async_output_id")
            per_req_map: dict[str, str] = {}
            runner_outputs: list[RunnerOutput] = []
            for new_req in scheduler_output.scheduled_new_reqs:
                per_req_id = f"{batch_id}/{new_req.request_id}"
                per_req_map[per_req_id] = new_req.request_id
                runner_outputs.append(
                    RunnerOutput(
                        request_id=new_req.request_id,
                        step_index=None,
                        finished=True,
                        result=None,
                        async_output_id=per_req_id,
                    )
                )
            # The worker's background D2H/SHM thread can publish OUTPUT_READY
            # before this call returns. In that case the pump found no split
            # map and cached the whole batch output under batch_id, so adopt it
            # here instead of registering a map nothing will ever consume.
            with self._futures_lock:
                early = self._completed_outputs.pop(batch_id, None)
                if early is None:
                    self._batch_split_map[batch_id] = per_req_map
            if early is not None:
                logger.debug("Batch %s output arrived before split map; splitting now", batch_id)
                try:
                    batch_output = early.result()
                    error = None
                except Exception as exc:
                    batch_output = None
                    error = str(exc)
                self._deliver_batch_split(per_req_map, batch_output, error)
            return BatchRunnerOutput.from_list(runner_outputs)
        if not isinstance(result, BatchRunnerOutput):
            raise RuntimeError(f"Unexpected response type for execute_batch: {type(result)!r}")
        return result

    def execute_step(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> BaseRunnerOutput:
        """Forward step-mode scheduler output to worker execute_stepwise RPC."""
        from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

        self._ensure_open()
        parallel_config = getattr(self.od_config, "parallel_config", None)
        pipeline_parallel_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))
        step_pp = getattr(self.od_config, "step_execution", False) and pipeline_parallel_size > 1
        effective_timeout = _DLO_DP_WAVE_TIMEOUT_S if timeout is None else timeout
        try:
            if step_pp:
                deadline = time.monotonic() + effective_timeout
                step_done = self.submit_step(
                    scheduler_output, timeout=effective_timeout, stop_event=stop_event
                ).step_done
                remaining = max(0.0, deadline - time.monotonic())
                result = step_done.result(timeout=remaining)
            else:
                result = self.collective_rpc(
                    "execute_stepwise",
                    args=(scheduler_output,),
                    unique_reply_rank=0,
                    exec_all_ranks=True,
                    timeout=effective_timeout,
                    stop_event=stop_event,
                )
        except TimeoutError as exc:
            if step_pp:
                self._fail_closed_on_step_timeout(exc)
            else:
                self._fail_closed_on_dp_wave_timeout(exc)
            raise

        if isinstance(result, BaseRunnerOutput):
            return result
        raise RuntimeError(f"Unexpected response type for execute_step: {type(result)!r}")

    def _enqueue_broadcast_bounded(
        self,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            self._ensure_open()
            if self._is_failed:
                raise EngineDeadError("DiffusionExecutor has failed.")
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("DiffusionEngine is shutting down.")
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out enqueuing Step-PP batch to broadcast queue.")
                slice_timeout = min(_BROADCAST_ENQUEUE_POLL_INTERVAL_S, remaining)
            else:
                slice_timeout = _BROADCAST_ENQUEUE_POLL_INTERVAL_S
            broadcast_mq = self._broadcast_mq
            if broadcast_mq is None:
                raise RuntimeError("Broadcast queue is closed")
            try:
                broadcast_mq.enqueue(payload, timeout=slice_timeout)
                return
            except TimeoutError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Timed out enqueuing Step-PP batch to broadcast queue.") from None

    def submit_step(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> PipelineStepFutures:
        """Asynchronously submit one step-mode batch for two-phase PP completion.

        Returns independent futures:
        * ``pp0_done``: PP0 (first stage) finishes local compute, can accept next batch.
        * ``step_done``: Last stage finishes device execution and produces ``BaseRunnerOutput``.

        When PP=1, both complete together (fallback to synchronous execute_step).
        """
        self._ensure_open()
        if self._is_failed:
            raise EngineDeadError("DiffusionExecutor has failed.")

        parallel_config = getattr(self.od_config, "parallel_config", None)
        pipeline_parallel_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))
        if pipeline_parallel_size <= 1:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("DiffusionEngine is shutting down.")
            if timeout is not None and timeout <= 0:
                raise TimeoutError("Timed out submitting step batch.")
            result = self.execute_step(scheduler_output, timeout=timeout, stop_event=stop_event)
            pp0_done: concurrent.futures.Future = concurrent.futures.Future()  # type: ignore[type-arg]
            step_done: concurrent.futures.Future = concurrent.futures.Future()  # type: ignore[type-arg]
            pp0_done.set_result(None)
            step_done.set_result(result)
            return PipelineStepFutures(pp0_done=pp0_done, step_done=step_done)

        ids = {"entry": self._next_rpc_id(), "result": self._next_rpc_id()}
        futs: dict[str, concurrent.futures.Future] = {  # type: ignore[type-arg]
            role_id: concurrent.futures.Future() for role_id in ids.values()
        }

        with self._futures_lock:
            for rpc_id, fut in futs.items():
                self._rpc_futures[rpc_id] = fut

        try:
            self._enqueue_broadcast_bounded(
                {
                    "type": "rpc",
                    "method": "execute_stepwise",
                    "args": (scheduler_output,),
                    "kwargs": {},
                    "exec_all_ranks": True,
                    "reply_roles": ids,
                },
                timeout=timeout,
                stop_event=stop_event,
            )
        except BaseException as exc:
            with self._futures_lock:
                for rpc_id in ids.values():
                    self._rpc_futures.pop(rpc_id, None)
            if isinstance(exc, TimeoutError):
                self._is_failed = True
            raise

        def _chain_completion(f: concurrent.futures.Future) -> None:  # type: ignore[type-arg]
            entry_fut = futs[ids["entry"]]
            if not entry_fut.done():
                exc = concurrent.futures.CancelledError() if f.cancelled() else f.exception()
                if exc is not None:
                    try_set_exception(entry_fut, exc)
                else:
                    try_set_result(entry_fut, None)

        step_done = futs[ids["result"]]
        step_done.add_done_callback(_chain_completion)

        return PipelineStepFutures(pp0_done=futs[ids["entry"]], step_done=step_done)

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
        exec_all_ranks: bool = False,
        *,
        stop_event: threading.Event | None = None,
    ) -> Any:
        self._ensure_open()

        deadline = None if timeout is None else time.monotonic() + timeout
        kwargs = kwargs or {}

        multi_rank_reply = unique_reply_rank is None and exec_all_ranks
        execute_all_ranks = unique_reply_rank is None or exec_all_ranks
        # Status aggregation is for control-plane RPCs, where rank 0 sends
        # one envelope representing every rank. DP request concurrency needs
        # one independent reply per DP primary instead.
        collect_rank_status = unique_reply_rank is None and not multi_rank_reply
        rpc_request = {
            "type": "rpc",
            "method": method,
            "args": args,
            "kwargs": kwargs,
            "output_rank": None if multi_rank_reply else (unique_reply_rank if unique_reply_rank is not None else 0),
            "exec_all_ranks": execute_all_ranks,
            "collect_rank_status": collect_rank_status,
        }

        # ── Path 1: async execute_model / execute_model_batch ──
        # Request-mode methods use the compute_done/output_ready split
        # so the D2H copy runs on a side stream in the worker background
        # thread while the default stream is free for the next forward.
        # pump routes the result back to a Future via rpc_id.
        if (
            not self.od_config.step_execution
            and method in ("execute_model", "execute_model_batch")
            and not multi_rank_reply
        ):
            rpc_id = self._next_rpc_id()
            rpc_request["rpc_id"] = rpc_id
            fut: concurrent.futures.Future = concurrent.futures.Future()
            with self._futures_lock:
                self._rpc_futures[rpc_id] = fut
            self._broadcast_mq.enqueue(rpc_request)  # pyright: ignore[reportOptionalMemberAccess] MQ is not None before shutdown
            try:
                return fut.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                with self._futures_lock:
                    self._rpc_futures.pop(rpc_id, None)
                raise TimeoutError(f"RPC call to {rpc_request.get('method')} timed out.")

        # ── Path 2: step-execution or other non-execute_model RPCs ──
        # _dequeue_one_with_failure_polling reads from _sync_result_buffer
        # when pump is active (request-mode), or result_mq directly otherwise.
        self._rpc_wave_id += 1
        wave_id = self._rpc_wave_id
        rpc_request["wave_id"] = wave_id

        try:
            # Broadcast RPC request to all workers via unified message queue
            parallel_config = getattr(self.od_config, "parallel_config", None)
            pipeline_parallel_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))
            if (
                deadline is not None
                and getattr(self.od_config, "step_execution", False)
                and (pipeline_parallel_size > 1 or method == "execute_stepwise")
            ):
                self._enqueue_broadcast_bounded(
                    rpc_request,
                    timeout=max(0.0, deadline - time.monotonic()),
                    stop_event=stop_event,
                )
            else:
                self._broadcast_mq.enqueue(rpc_request)  # pyright: ignore[reportOptionalMemberAccess] MQ is not None before shutdown

            # Determine number of responses to collect:
            # - unique_reply_rank=None + exec_all_ranks=True: all DP ranks reply
            #   (N responses, one per DP worker).
            # - Otherwise: 1 response (only rank 0 or specified rank)
            if unique_reply_rank is None and exec_all_ranks:
                dp_size = getattr(self.od_config.parallel_config, "data_parallel_size", 1)
                num_responses = max(1, dp_size)
            else:
                num_responses = 1

            responses: list = []
            if unique_reply_rank is None and exec_all_ranks and num_responses > 1:
                # DP multi-concurrency: collect num_responses replies, sort by dp_rank.
                result_mqs: list[MessageQueue | None] = [None] * num_responses
                if self.od_config.step_execution:
                    parallel_config = self.od_config.parallel_config
                    replica_size = (
                        getattr(parallel_config, "tensor_parallel_size", 1)
                        * getattr(parallel_config, "sequence_parallel_size", 1)
                        * getattr(parallel_config, "pipeline_parallel_size", 1)
                        * getattr(parallel_config, "cfg_parallel_size", 1)
                    )
                    primary_ranks = [dp_rank * replica_size for dp_rank in range(num_responses)]
                    all_result_mqs = getattr(self, "_result_mqs", [])
                    if not all_result_mqs or primary_ranks[-1] >= len(all_result_mqs):
                        raise RuntimeError(
                            "Missing result queues for DP primary ranks "
                            f"{primary_ranks}; available queues: {len(all_result_mqs)}"
                        )
                    result_mqs = [all_result_mqs[rank] for rank in primary_ranks]
                tagged: list[tuple[int, Any]] = []
                collected_errors: list[str] = []
                for result_mq in result_mqs:
                    response = self._dequeue_one_with_failure_polling(deadline, method, result_mq)
                    response = self._validate_wave_id(response, wave_id, deadline, method, result_mq)
                    try:
                        unpack_diffusion_output_shm(response)
                    except Exception as e:
                        logger.warning("SHM unpack failed (data may already be inline): %s", e)
                    if isinstance(response, dict) and response.get("status") == "error":
                        collected_errors.append(str(response.get("error", "unknown")))
                    else:
                        response = MultiprocDiffusionExecutor._handle_rpc_response(response)
                        if isinstance(response, dict) and "dp_rank" in response:
                            tagged.append((response["dp_rank"], response["output"]))
                        else:
                            tagged.append((len(tagged), response))
                if collected_errors:
                    raise RuntimeError(f"Worker error: {collected_errors[0]}")
                tagged.sort(key=lambda x: x[0])
                responses = [r for _, r in tagged]
            else:
                require_envelope = (
                    collect_rank_status
                    and getattr(self.od_config, "step_execution", False)
                    and pipeline_parallel_size > 1
                )
                expected_num_ranks = (
                    max(1, int(getattr(self.od_config, "num_gpus", 1) or 1)) if require_envelope else None
                )
                for _ in range(num_responses):
                    response = self._dequeue_one_with_failure_polling(deadline, method)
                    response = self._validate_wave_id(
                        response, wave_id, deadline, method, require_envelope=require_envelope
                    )

                    try:
                        unpack_diffusion_output_shm(response)
                    except Exception as e:
                        logger.warning("SHM unpack failed (data may already be inline): %s", e)

                    response = MultiprocDiffusionExecutor._handle_rpc_response(
                        response, expected_num_ranks=expected_num_ranks
                    )

                    responses.append(response)

            return responses[0] if unique_reply_rank is not None else responses
        except Exception as e:
            logger.error(f"RPC call failed: {e}")
            raise

    # ------------------------------------------------------------------
    # Async output: result pump
    # ------------------------------------------------------------------

    def _start_result_pump(self) -> None:
        self._pump_running = True
        self._pump_stop.clear()
        result_mqs = self._result_mqs or ([self._result_mq] if self._result_mq is not None else [])
        self._result_pump_threads = [
            threading.Thread(
                target=self._result_pump,
                args=(result_mq,),
                daemon=True,
                name=f"DiffusionResultPump-{rank}",
            )
            for rank, result_mq in enumerate(result_mqs)
        ]
        for thread in self._result_pump_threads:
            thread.start()
        self._result_pump_thread = self._result_pump_threads[0] if self._result_pump_threads else None
        logger.info("Async result pump started for %d worker queue(s)", len(self._result_pump_threads))

    def _result_pump(self, result_mq: MessageQueue | None = None) -> None:
        """Sole reader of one worker result queue when async output is enabled.

        Dispatches AsyncDiffusionOutput messages to the appropriate future:
        * RPC_RESULT / COMPUTE_DONE → _rpc_futures[rpc_id]
        * OUTPUT_READY → _output_futures[async_output_id]
        * CHUNK_READY → wait_output_ready cache, then the chunk handler.
          The execute RPC future stays pending.
        """
        result_mq = result_mq or self._result_mq
        if result_mq is None:
            return

        spin = getattr(result_mq, "_spin_condition", None)
        after_read_timeout = _RESULT_PUMP_IDLE_TIMEOUT_S
        if spin is not None and hasattr(spin, "busy_loop_s"):
            spin.busy_loop_s = 0.0
            after_read_timeout = _RESULT_PUMP_RECHECK_S

        timeout = _RESULT_PUMP_IDLE_TIMEOUT_S
        while not self._pump_stop.is_set():
            try:
                msg = result_mq.dequeue(timeout=timeout)
                timeout = after_read_timeout
            except TimeoutError:
                timeout = _RESULT_PUMP_IDLE_TIMEOUT_S
                if self._is_failed:
                    break
                continue
            except Exception:
                timeout = _RESULT_PUMP_IDLE_TIMEOUT_S
                if self._pump_stop.is_set():
                    break
                logger.exception("Result pump dequeue failed")
                if self._is_failed:
                    break
                continue

            from vllm_omni.diffusion.data import RpcReply

            if isinstance(msg, RpcReply):
                from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

                if isinstance(msg.result, BaseRunnerOutput):
                    try:
                        unpack_diffusion_output_shm(msg.result)
                    except Exception:
                        logger.exception("SHM unpack failed for RpcReply rpc_id=%s", msg.rpc_id)
                        msg = RpcReply(rpc_id=msg.rpc_id, error="SHM unpack failed")

                with self._futures_lock:
                    fut = self._rpc_futures.pop(msg.rpc_id, None)

                if fut is not None and not fut.done():
                    if msg.error is not None:
                        try_set_exception(
                            fut, RuntimeError(msg.error or "Worker RPC failed with an empty error message")
                        )
                    else:
                        try_set_result(fut, msg.result)
                elif msg.error is not None and fut is None:
                    logger.error(
                        "RpcReply error for unknown/completed rpc_id=%s: %s. Marking executor as failed.",
                        msg.rpc_id,
                        msg.error,
                    )
                    self._is_failed = True
                    self._notify_failure_callbacks()
                continue

            if not isinstance(msg, AsyncDiffusionOutput):
                # Non-async message: place into the sync buffer for
                # collective_rpc() to consume via Path 2.
                self._sync_result_buffer.put(msg)
                continue

            # If shutdown started while we were dequeuing, drop this delivery
            # so it cannot repopulate _completed_outputs after shutdown()
            # cleared it (issue #6413 / #6439 review). OUTPUT_READY must still
            # flow through the dispatch below: unpack_diffusion_output_shm()
            # is the only receive-side path that unlinks named SHM segments,
            # and the closed-time re-checks under _futures_lock already
            # prevent any cache write after unpack.
            if self._closed and msg.kind not in (
                AsyncOutputKind.OUTPUT_READY,
                AsyncOutputKind.CHUNK_READY,
            ):
                continue

            if msg.kind in (AsyncOutputKind.RPC_RESULT, AsyncOutputKind.COMPUTE_DONE):
                with self._futures_lock:
                    fut = self._rpc_futures.pop(msg.rpc_id, None) if msg.rpc_id else None
                if fut is not None and not fut.done():
                    if msg.error:
                        try_set_exception(fut, RuntimeError(msg.error))
                    else:
                        try_set_result(fut, msg)
            elif msg.kind == AsyncOutputKind.CHUNK_READY:
                self._deliver_chunk_ready(msg)
            elif msg.kind == AsyncOutputKind.OUTPUT_READY:
                batch_id = msg.async_output_id
                with self._futures_lock:
                    per_req_map = self._batch_split_map.pop(batch_id, None) if batch_id else None
                if per_req_map is not None:
                    # Batch result: split into per-request DiffusionOutputs.
                    try:
                        unpack_diffusion_output_shm(msg.output)
                    except Exception:
                        logger.exception("SHM unpack failed for batch %s", batch_id)
                    self._deliver_batch_split(per_req_map, msg.output, msg.error)
                else:
                    # Single-request result: unpack SHM first, then resolve or cache atomically.
                    output_result: DiffusionOutput | None = None
                    exc: Exception | None = None
                    if msg.error:
                        exc = RuntimeError(msg.error)
                    else:
                        try:
                            unpack_diffusion_output_shm(msg.output)
                            output_result = msg.output
                        except Exception as e:
                            logger.exception("SHM unpack failed in result pump")
                            exc = e

                    if batch_id:
                        with self._futures_lock:
                            if self._closed:
                                # shutdown() cleared _completed_outputs while
                                # we were unpacking; drop this delivery.
                                continue
                            self._finish_output(batch_id, output_result, exc)

    def _deliver_chunk_ready(self, msg: AsyncDiffusionOutput) -> None:
        """Unpack one in-flight chunk and notify the engine.

        ``CHUNK_READY`` does not resolve ``_rpc_futures``. A successful payload
        is cached like ``OUTPUT_READY`` so ``wait_output_ready`` can materialize
        it. The handler runs without ``_futures_lock``. A closed executor still
        unpacks so named SHM segments are unlinked, then drops the payload.
        """
        output_result: DiffusionOutput | None = None
        exc: Exception | None = None
        if msg.output is not None and not msg.error:
            try:
                unpack_diffusion_output_shm(msg.output)
                output_result = msg.output
            except Exception as e:
                logger.exception("SHM unpack failed for chunk %s", msg.async_output_id)
                exc = e
        elif msg.error:
            exc = RuntimeError(msg.error)
            if msg.output is not None:
                try:
                    unpack_diffusion_output_shm(msg.output)
                except Exception:
                    logger.exception("SHM reclaim failed for chunk %s", msg.async_output_id)

        if self._closed:
            return

        async_output_id = msg.async_output_id
        if output_result is not None and async_output_id and output_result.async_output_id is None:
            output_result.async_output_id = async_output_id

        if async_output_id and output_result is not None and exc is None:
            with self._futures_lock:
                if self._closed:
                    return
                self._finish_output(async_output_id, output_result, None)

        handler = getattr(self, "_chunk_ready_handler", None)
        if handler is None:
            return
        error = None if exc is None else str(exc)
        try:
            handler(
                msg.request_id or "",
                -1 if msg.chunk_index is None else msg.chunk_index,
                output_result,
                error,
            )
        except Exception:
            logger.exception("CHUNK_READY handler failed for %s", async_output_id)

    def _deliver_batch_split(
        self,
        per_req_map: dict[str, str],
        batch_output: Any,
        error: str | None = None,
    ) -> None:
        """Resolve per-request futures from one batch-level output."""
        if self._closed:
            # shutdown() has taken over; do not touch _completed_outputs.
            return
        for per_req_id, req_id in per_req_map.items():
            req_output = batch_output.get_request_output(req_id) if batch_output is not None else None
            per_req_result: DiffusionOutput
            if req_output is not None and req_output.result is not None:
                per_req_result = req_output.result
            elif error:
                per_req_result = DiffusionOutput(error=error)
            else:
                per_req_result = DiffusionOutput(error="No output result for batch request")
            with self._futures_lock:
                if self._closed:
                    # Belt-and-braces: re-check under the lock so a shutdown
                    # that started mid-loop cannot repopulate the cleared dict.
                    return
                self._finish_output(per_req_id, per_req_result, None)

    def describe_pending_state(self, async_output_id: str | None = None) -> str:
        """Summarize async-output bookkeeping for diagnosing stuck waits."""
        with self._futures_lock:
            waiting = list(self._output_futures)
            cached = list(self._completed_outputs)
            batches = list(self._batch_split_map)
            rpcs = list(self._rpc_futures)
        return (
            f"async_output_id={async_output_id} "
            f"waiting={len(waiting)}{waiting[:5]} "
            f"cached={len(cached)}{cached[:5]} "
            f"unsplit_batches={len(batches)}{batches[:5]} "
            f"pending_rpcs={len(rpcs)}{rpcs[:5]}"
        )

    def _next_rpc_id(self) -> str:
        with self._rpc_id_lock:
            self._rpc_id_counter += 1
            return str(self._rpc_id_counter)

    def check_health(self) -> None:
        if self._is_failed:
            raise EngineDeadError()
        self._ensure_open()
        for p in self._processes:
            if not p.is_alive():
                self._is_failed = True
                raise EngineDeadError(f"Worker process {p.name} is dead")

    @staticmethod
    def _cleanup_result_mq_shm(
        processes: list[BaseProcess],
        result_mqs: list[MessageQueue],
    ) -> None:
        for idx, mq in enumerate(result_mqs):
            buffer = getattr(mq, "buffer", None)
            shm = getattr(buffer, "shared_memory", None)
            if not isinstance(shm, shared_memory.SharedMemory):
                continue
            try:
                shm.close()
            except Exception:
                logger.debug("Failed to close result queue shared memory", exc_info=True)
            proc = processes[idx] if idx < len(processes) else None
            if proc is None:
                continue
            try:
                exitcode = getattr(proc, "exitcode", None)
                alive = proc.is_alive()
            except ValueError:
                continue
            if not alive and isinstance(exitcode, int) and exitcode != 0:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    logger.debug("Failed to unlink crashed worker shared memory", exc_info=True)

    @property
    def has_pending_shutdown(self) -> bool:
        return self._closed and bool(self._processes)

    def shutdown(self) -> None:
        self._closed = True
        self._pump_stop.set()
        cleaner = self._shutdown_cleaner
        initial_processes = list(getattr(self, "_processes", []))
        result_mqs = list(getattr(self, "_result_mqs", []))
        if not result_mqs:
            result_mq = getattr(self, "_result_mq", None)
            if result_mq is not None:
                result_mqs = [result_mq]
        try:
            if cleaner is not None:
                if self._finalizer.alive:
                    self._finalizer.detach()
                cleaner(wait=True)
            elif self._finalizer.alive:
                self._finalizer()
        finally:
            for mq in result_mqs:
                shutdown_mq = getattr(mq, "shutdown", None)
                if callable(shutdown_mq):
                    try:
                        shutdown_mq()
                    except Exception:
                        logger.debug("Failed to signal result queue shutdown", exc_info=True)
            pump_threads = getattr(self, "_result_pump_threads", [])
            for thread in pump_threads:
                if thread is threading.current_thread():
                    continue
                thread.join(timeout=_RESULT_PUMP_JOIN_TIMEOUT_S)
                if thread.is_alive():
                    logger.warning("Result pump thread %s did not stop before shutdown", thread.name)
            self._pump_running = False
            pumps_stopped = all(
                thread is threading.current_thread() or not thread.is_alive() for thread in pump_threads
            )
            if pumps_stopped:
                self._cleanup_result_mq_shm(initial_processes, result_mqs)
            broadcast_mq = getattr(self, "_broadcast_mq", None)
            shutdown_broadcast = getattr(broadcast_mq, "shutdown", None)
            if callable(shutdown_broadcast):
                try:
                    shutdown_broadcast()
                except Exception:
                    logger.debug("Failed to signal broadcast queue shutdown", exc_info=True)
            self._broadcast_mq = None
            self._result_mq = None
            self._result_mqs = []
            self._result_pump_threads = []
            with self._futures_lock:
                pending_futures: list[concurrent.futures.Future[Any]] = [
                    *self._rpc_futures.values(),
                    *self._output_futures.values(),
                ]
                self._rpc_futures.clear()
                self._output_futures.clear()
                self._batch_split_map.clear()
                # Cached async outputs hold unpacked tensors; drop them so they
                # do not survive shutdown (issue #6413).
                self._completed_outputs.clear()
                self._dropped_output_ids.clear()
            for fut in pending_futures:
                if not fut.done():
                    try_set_exception(fut, RuntimeError("Executor shut down"))
            self._processes = (cleaner.processes or []) if cleaner is not None else []
            if not self._processes:
                self._shutdown_cleaner = None
            if getattr(self, "_is_failed", False):
                self._notify_failure_callbacks()
