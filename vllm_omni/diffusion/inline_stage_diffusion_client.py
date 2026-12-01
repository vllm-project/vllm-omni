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
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, aclosing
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
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inline-diffusion")

        self._output_queue: asyncio.Queue[OmniRequestOutput] = asyncio.Queue()
        self._tasks: dict[str, asyncio.Task] = {}
        self._engine_dead = False
        self._shutting_down = False
        self._shutdown_complete = False
        self._shutdown_lock = threading.Lock()

        self._engine.executor.register_failure_callback(self._mark_engine_dead)

        logger.info(
            "[InlineStageDiffusionClient] stage-%s [rep-%s] initialized inline (max_num_seqs=%d)",
            self.stage_id,
            self.replica_id,
            self.od_config.max_num_seqs,
        )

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

        def open_stream() -> AbstractAsyncContextManager[AsyncIterator[list[OmniRequestOutput]]]:
            request = OmniDiffusionRequest(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id=request_id,
                kv_sender_info=kv_sender_info,
                kv_transfer_params=kv_transfer_params,
                payload_sender_info=payload_sender_info,
            )
            return aclosing(self._engine.step_streaming(request))

        self._tasks[request_id] = asyncio.create_task(self._dispatch_request(request_id, open_stream))

    async def restore_step_request_async(
        self,
        request_id: str,
        snapshots: list[dict[str, bytes]],
        *,
        policy_ref: str,
        max_bytes: int,
        timeout: float,
    ) -> None:
        """Stage a saved request on the paused worker and own its output task."""
        if request_id in self._tasks:
            raise ValueError(f"Diffusion request {request_id} already has an output task")
        if not snapshots or snapshots[0].keys() != {request_id}:
            raise ValueError("Restored diffusion request ID must match its snapshot key")

        ready = asyncio.get_running_loop().create_future()
        open_stream = partial(
            self._engine.restore_step_streaming, snapshots, policy_ref=policy_ref, max_bytes=max_bytes, timeout=timeout
        )
        task = asyncio.create_task(self._dispatch_request(request_id, open_stream, ready))
        self._tasks[request_id] = task
        task.add_done_callback(lambda _: ready.cancel())
        try:
            await ready
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self._tasks.get(request_id) is task:
                self._tasks.pop(request_id)
            raise

    async def _dispatch_request(
        self,
        request_id: str,
        open_stream: Callable[[], AbstractAsyncContextManager[AsyncIterator[list[OmniRequestOutput]]]],
        ready: asyncio.Future[None] | None = None,
    ) -> None:
        try:
            async with open_stream() as stream:
                if ready is not None:
                    if ready.cancelled():
                        return
                    ready.set_result(None)
                await self._publish_request_outputs(request_id, stream)
        except Exception as e:
            if ready is not None:
                if ready.cancelled():
                    return
                if not ready.done():
                    ready.set_exception(e)
                    return
            if isinstance(e, DiffusionRequestAbortedError):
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
                return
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
            self._tasks.pop(request_id, None)

    async def _publish_request_outputs(self, request_id: str, stream: AsyncIterator[list[OmniRequestOutput]]) -> None:
        streaming = self.od_config.streaming_output
        final = None
        async for results in stream:
            output = results[0]
            if not streaming and not is_diffusion_request_started_output(output):
                final = output
                continue
            if not output.request_id:
                output.request_id = request_id
            self._output_queue.put_nowait(output)
        if not streaming:
            if final is None:
                raise RuntimeError("Diffusion execution finished without output.")
            if not final.request_id:
                final.request_id = request_id
            self._output_queue.put_nowait(final)

    def get_diffusion_output_nowait(self) -> OmniRequestOutput | None:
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
        if method == "weight_sharing_drain":
            request_ids = (kwargs or {}).get("request_ids")
            active = (
                tuple(self._tasks.items())
                if request_ids is None
                else tuple((rid, self._tasks[rid]) for rid in request_ids if rid in self._tasks)
            )
            for request_id, _ in active:
                self._engine.abort(request_id)
            if active:
                done, pending = await asyncio.wait([task for _, task in active], timeout=timeout)
                if pending:
                    raise TimeoutError("Inline diffusion requests did not drain")
                for task in done:
                    if not task.cancelled():
                        task.result()
            return True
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
        with self._shutdown_lock:
            if self._shutdown_complete:
                return
            self._shutting_down = True

            # Cancel all pending tasks
            for task in self._tasks.values():
                task.cancel()

            try:
                # Stop the engine first so any control RPC running in the thread
                # pool can observe shutdown instead of keeping stage teardown
                # blocked while the executor waits for that RPC.
                self._engine.close()
            except Exception:
                pass

            try:
                self._executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            self._shutdown_complete = True
