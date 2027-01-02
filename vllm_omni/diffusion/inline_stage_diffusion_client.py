# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Inline Stage Diffusion Client for vLLM-Omni multi-stage runtime.

Runs DiffusionEngine in a ThreadPoolExecutor inside the Orchestrator process
instead of spawning a separate StageDiffusionProc subprocess, eliminating ZMQ
IPC overhead. Used when there is only a single diffusion stage.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion.data import (
    DiffusionRequestAbortedError,
    is_diffusion_request_started_output,
)
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.engine.stage_client import StageClientBase
from vllm_omni.engine.stage_init_utils import StageMetadata
from vllm_omni.errors import client_error_metadata
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniInteractionPrompt
from vllm_omni.metrics.utils import DIFFUSION_METRICS_ONLY_REQUEST_ID, diffusion_exception_metrics
from vllm_omni.outputs import OmniRequestOutput

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.inputs.data import OmniPromptType

logger = init_logger(__name__)


class InlineStageDiffusionClient(StageClientBase):
    """Runs DiffusionEngine in a thread executor inside the Orchestrator."""

    stage_type: str = "diffusion"
    replica_id: int = 0
    is_comprehension: bool = False

    def __init__(
        self,
        model: str,
        od_config: OmniDiffusionConfig,
        metadata: StageMetadata,
    ) -> None:
        self.model = model
        self.od_config = od_config
        self.stage_id = metadata.stage_id
        self.replica_id = metadata.replica_id
        self.final_output = metadata.final_output
        self.final_output_type = metadata.final_output_type
        self.model_stage = getattr(metadata, "model_stage", None)
        self.default_sampling_params = metadata.default_sampling_params
        self.requires_multimodal_data = metadata.requires_multimodal_data
        self.custom_process_input_func = metadata.custom_process_input_func
        self.prompt_transform_func = None
        self.prompt_expand_func = None
        self.engine_input_source = metadata.engine_input_source

        self._enrich_config()
        self._engine = DiffusionEngine.make_engine(self.od_config)
        self.shutdown_grace_s = self._engine.executor.shutdown_grace_s
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inline-diffusion")

        self._output_queue: asyncio.Queue[OmniRequestOutput] = asyncio.Queue()
        self._tasks: dict[str, set[asyncio.Task]] = {}
        self._started_tasks: set[asyncio.Task] = set()
        self._engine_dead = False
        self._shutting_down = False
        self._shutdown_complete = False
        self._executor_stopped = False
        self._shutdown_lock = threading.Lock()
        from vllm_omni.diffusion.weight_management.observability import MemoryReportCollector

        self._weight_memory_collector = MemoryReportCollector()
        self._weight_memory_task: asyncio.Task | None = None

        self._engine.executor.register_failure_callback(self._mark_engine_dead)

        logger.info(
            "[InlineStageDiffusionClient] stage-%s [rep-%s] initialized inline (max_num_seqs=%d)",
            self.stage_id,
            self.replica_id,
            self.od_config.max_num_seqs,
        )
        self._schedule_weight_memory_collection()

    def _enrich_config(self) -> None:
        """Load model metadata from HuggingFace and populate od_config fields."""
        self.od_config.enrich_config()

    def _mark_engine_dead(self) -> None:
        if self._engine_dead:
            return
        self._engine_dead = True
        logger.error(
            "[InlineStageDiffusionClient] stage-%s [rep-%s] diffusion executor died unexpectedly.",
            self.stage_id,
            self.replica_id,
        )

    # ------------------------------------------------------------------
    # Request processing
    # ------------------------------------------------------------------

    async def add_request_async(
        self,
        request_id: str,
        prompt: OmniPromptType,
        sampling_params: OmniDiffusionSamplingParams,
        kv_sender_info: dict[int, dict[str, Any]] | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
        payload_sender_info: dict[str, Any] | None = None,
    ) -> None:
        # Each request mutates its sampling state while it is normalized and
        # executed. Callers commonly reuse one params object for concurrent
        # requests, so take the copy synchronously before either task starts.
        sampling_params = sampling_params.clone()
        logger.debug(
            "[InlineStageDiffusionClient] stage-%s [rep-%s] add request: %s",
            self.stage_id,
            self.replica_id,
            request_id,
        )
        dispatch = self._dispatch_request(
            request_id,
            prompt,
            sampling_params,
            kv_sender_info,
            kv_transfer_params=kv_transfer_params,
            payload_sender_info=payload_sender_info,
        )
        try:
            task = asyncio.create_task(dispatch)
        except BaseException:
            dispatch.close()
            raise
        self._tasks.setdefault(request_id, set()).add(task)
        task.add_done_callback(partial(self._retire_dispatch, request_id, task))

    def _retire_dispatch(self, request_id: str, task: asyncio.Task, _done: asyncio.Task | None = None) -> None:
        self._started_tasks.discard(task)
        group = self._tasks.get(request_id)
        if group is not None:
            group.discard(task)
            if not group:
                del self._tasks[request_id]

    async def _dispatch_request(
        self,
        request_id: str,
        prompt: Any,
        sampling_params: OmniDiffusionSamplingParams,
        kv_sender_info: dict[int, dict[str, Any]] | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
        payload_sender_info: dict[str, Any] | None = None,
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._started_tasks.add(task)
        try:
            request = OmniDiffusionRequest(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id=request_id,
                kv_sender_info=kv_sender_info,
                kv_transfer_params=kv_transfer_params,
                payload_sender_info=payload_sender_info,
            )

            if self.od_config.streaming_output:
                async for results in self._engine.step_streaming(request):
                    result = results[0]
                    if not result.request_id:
                        result.request_id = request_id
                    self._output_queue.put_nowait(result)
            else:
                # Non-streaming callers share the streaming engine path but
                # only publish the final output.
                result = None
                async for results in self._engine.step_streaming(request):
                    output = results[0]
                    if is_diffusion_request_started_output(output):
                        if not output.request_id:
                            output.request_id = request_id
                        self._output_queue.put_nowait(output)
                        continue
                    result = output
                if result is None:
                    raise RuntimeError("Diffusion execution finished without output.")
                if not result.request_id:
                    result.request_id = request_id
                self._output_queue.put_nowait(result)
        except DiffusionRequestAbortedError as e:
            logger.info("request_id: %s aborted: %s", request_id, str(e))
            metrics = diffusion_exception_metrics(e)
            if metrics:
                self._output_queue.put_nowait(
                    OmniRequestOutput(
                        request_id=DIFFUSION_METRICS_ONLY_REQUEST_ID,
                        finished=True,
                        metrics=metrics,
                    )
                )
        except Exception as e:
            logger.exception("Diffusion request %s failed: %s", request_id, e)
            status_code, error_type = client_error_metadata(e)
            error_output = OmniRequestOutput.from_error(
                request_id=request_id,
                error_message=str(e),
                status_code=status_code,
                error_type=error_type,
            )
            error_output.metrics.update(diffusion_exception_metrics(e))
            self._output_queue.put_nowait(error_output)
        finally:
            self._retire_dispatch(request_id, task)

    async def _collect_weight_memory(self) -> None:
        reports = await self._weight_memory_collector.collect(
            partial(self._engine.collective_rpc, "weight_memory_report"), self._executor, logger
        )
        if reports is not None:
            self._output_queue.put_nowait(
                OmniRequestOutput(
                    request_id=DIFFUSION_METRICS_ONLY_REQUEST_ID,
                    finished=True,
                    metrics={"weight_memory": reports},
                )
            )

    def _schedule_weight_memory_collection(self) -> None:
        from vllm_omni.diffusion.weight_management.startup import is_unified

        if (
            not is_unified(self.od_config)
            or self._shutting_down
            or self._engine_dead
            or not self._weight_memory_collector.due
            or (self._weight_memory_task is not None and not self._weight_memory_task.done())
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._weight_memory_task = loop.create_task(self._collect_weight_memory())

    def get_diffusion_output_nowait(self) -> OmniRequestOutput | None:
        self._schedule_weight_memory_collection()
        try:
            return self._output_queue.get_nowait()
        except asyncio.QueueEmpty:
            if self._engine_dead:
                raise EngineDeadError(f"Stage-{self.stage_id} inline diffusion engine is dead")
            return None

    async def get_dit_load_async(self) -> tuple[int, int, list[str], list[str]] | None:
        """Return ``(num_waiting, num_running, waiting_ids, running_ids)``.

        the Orchestrator polls each DiT replica's queue depth +
        request-id sets every loop tick and feeds them to the shared
        :class:`DitLoadState`, which the AR scheduler's DTPS component reads to
        decide whether the DiT stage is idle (feed t2i/it2i) or busy (let i2t
        interleave). The ids let the AR scheduler de-duplicate its blind
        in-flight set (requests that finished AR but haven't surfaced in a DiT
        poll yet).
        """
        try:
            engine = getattr(self, "_engine", None)
            if engine is None:
                return (0, 0, [], [])
            scheduler = getattr(engine, "scheduler", None)
            if scheduler is None:
                return (0, 0, [], [])
            waiting = len(getattr(scheduler, "_waiting", ()) or ())
            running = len(getattr(scheduler, "_running", ()) or ())
            waiting_ids = list(getattr(scheduler, "_waiting", ()) or [])
            running_ids = list(getattr(scheduler, "_running", ()) or [])
            return (int(waiting), int(running), waiting_ids, running_ids)
        except Exception:
            logger.debug(
                "[InlineStageDiffusionClient] get_dit_load_async failed on stage-%s rep-%s",
                self.stage_id,
                self.replica_id,
                exc_info=True,
            )
            return None

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        for rid in request_ids:
            group = self._tasks.get(rid)
            if group:
                for task in group:
                    if task not in self._started_tasks:
                        task.cancel()
                if not any(task in self._started_tasks for task in group):
                    continue
            # Keep the consumer alive until the engine emits its terminal
            # abort output. That path carries the refreshed scheduler gauge.
            self._engine.abort(rid)

    async def submit_interaction_async(
        self,
        request_id: str,
        interaction: OmniInteractionPrompt,
        timeout: float | None = None,
    ) -> Any:
        """Apply a midway interaction to an active streaming request."""
        logger.debug(
            "[InlineStageDiffusionClient] stage-%s [rep-%s] interaction: %s",
            self.stage_id,
            self.replica_id,
            request_id,
        )
        return await self.collective_rpc_async(
            "submit_interaction",
            timeout=timeout,
            args=(request_id, interaction),
        )

    async def collective_rpc_async(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        # Playback only updates condition-protected host state. A worker RPC
        # may occupy the single executor thread for a whole GPU chunk.
        if method in ("update_streaming_playback", "track_streaming_interaction", "release_streaming_output"):
            return getattr(self._engine, method)(*args, **(kwargs or {}))

        loop = asyncio.get_running_loop()

        if method == "profile":
            is_start = args[0] if args else True
            profile_prefix = args[1] if len(args) > 1 else None
            if is_start and profile_prefix is None:
                profile_prefix = f"stage_{self.stage_id}_rep_{self.replica_id}_diffusion_{int(time.time())}"
            return await loop.run_in_executor(
                self._executor,
                partial(self._engine.profile, is_start, profile_prefix, **(kwargs or {})),
            )

        kwargs = kwargs or {}

        # LoRA methods
        if method == "add_lora":
            lora_request = args[0] if args else kwargs.get("lora_request")
            results = await loop.run_in_executor(
                self._executor,
                self._engine.collective_rpc,
                "add_lora",
                timeout,
                (),
                {"lora_request": lora_request},
                None,
            )
            return all(results) if isinstance(results, list) else results

        if method == "remove_lora":
            results = await loop.run_in_executor(
                self._executor,
                self._engine.collective_rpc,
                "remove_lora",
                timeout,
                args,
                kwargs,
                None,
            )
            return all(results) if isinstance(results, list) else results

        if method == "list_loras":
            results = await loop.run_in_executor(
                self._executor,
                self._engine.collective_rpc,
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
            results = await loop.run_in_executor(
                self._executor,
                self._engine.collective_rpc,
                "pin_lora",
                timeout,
                (),
                {"adapter_id": lora_id},
                None,
            )
            return all(results) if isinstance(results, list) else results

        return await loop.run_in_executor(
            self._executor,
            self._engine.collective_rpc,
            method,
            timeout,
            args,
            kwargs,
            None,
        )

    def check_health(self) -> None:
        """Check if the inline diffusion engine and its workers are healthy."""
        if self._shutting_down:
            raise EngineDeadError("InlineStageDiffusionClient is shutting down")
        try:
            self._engine.executor.check_health()
        except EngineDeadError:
            self._mark_engine_dead()
            raise

    def shutdown(self) -> None:
        memory_task = getattr(self, "_weight_memory_task", None)
        if memory_task is not None:
            memory_task.cancel()
        with self._shutdown_lock:
            if self._shutdown_complete:
                return
            self._shutting_down = True

            # Cancel all pending tasks
            for group in self._tasks.values():
                for task in group:
                    task.cancel()

            try:
                # Stop the engine first so any control RPC running in the thread
                # pool can observe shutdown instead of keeping stage teardown
                # blocked while the executor waits for that RPC.
                self._engine.close()
            finally:
                if not self._executor_stopped:
                    try:
                        self._executor.shutdown(wait=True, cancel_futures=True)
                    except Exception:
                        logger.exception("Inline diffusion thread pool shutdown encountered an error")
                    self._executor_stopped = True

            self._shutdown_complete = self._engine.shutdown_complete
