# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import inspect
import math
import os
import queue
import threading
import time
import weakref
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from types import AsyncGeneratorType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import PIL.Image
import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_omni.diffusion.cancellation import RequestCancellationRegistry
from vllm_omni.diffusion.data import (
    DIFFUSION_REQUEST_LIFECYCLE_KEY,
    DIFFUSION_REQUEST_STARTED,
    DiffusionOutput,
    DiffusionRequestAbortedError,
    OmniDiffusionConfig,
    uses_rank_local_dp_concurrency,
)
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode, is_scheduler_paged_kv_mode
from vllm_omni.diffusion.diffusion_kv.initialization import initialize_diffusion_kv_control_plane
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor, PipelineStepFutures
from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor
from vllm_omni.diffusion.interaction.types import MAX_PENDING_INTERACTION_EVENTS, InteractionBoundaryContext
from vllm_omni.diffusion.io_support import (
    get_dummy_run_num_frames,
    get_dummy_run_num_image_inputs,
    image_color_format,
    supports_audio_output,
    supports_multimodal_input,
)
from vllm_omni.diffusion.mixfusion.setup import validate_mixfusion_config
from vllm_omni.diffusion.models.interface import supports_step_execution
from vllm_omni.diffusion.output_formatter import (
    format_diffusion_outputs,
    format_empty_diffusion_outputs,
    normalize_diffusion_postprocess_output,
)
from vllm_omni.diffusion.postprocess.media import finalize_diffusion_media
from vllm_omni.diffusion.registry import (
    get_diffusion_post_process_func,
    get_diffusion_pre_process_func,
    get_diffusion_prefix_cache_func,
    supports_mixfusion,
)
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.request_streaming import RequestStreamState
from vllm_omni.diffusion.sched import BaseScheduler, RequestScheduler, StepScheduler
from vllm_omni.diffusion.sched.interface import (
    CachedRequestData,
    DiffusionRequestStatus,
    DiffusionSchedulerOutput,
    SchedulerRequestState,
)
from vllm_omni.diffusion.utils.future_utils import try_set_exception, try_set_result
from vllm_omni.diffusion.utils.pipeline_utils import (
    pipeline_supports,
    resolve_pipeline_cls,
    supports_pre_tokenized_prompt_ids,
    validate_custom_pipeline_config,
)
from vllm_omni.diffusion.utils.prompt_utils import pre_tokenized_prompt_keys
from vllm_omni.diffusion.worker.utils import BaseRunnerOutput, BatchRunnerOutput, RunnerOutput
from vllm_omni.errors import OmniClientError, client_error_from_metadata, is_client_error_status
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt
from vllm_omni.metrics.definitions import SCHEDULER_QUEUE_WAIT_MS
from vllm_omni.metrics.execution import EXECUTION_METRICS_KEY, engine_runtime, execution_facts, num_tensor_frames
from vllm_omni.metrics.utils import (
    diffusion_scheduler_waiting_metrics,
    extract_diffusion_denoise_ms,
    extract_diffusion_vae_decode_ms,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.mixfusion.scheduling import MixFusionCapability
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.outputs import OmniRequestOutput

logger = init_logger(__name__)

_ASYNC_OUTPUT_TIMEOUT_ENV = "VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT"
_ASYNC_OUTPUT_TIMEOUT_DEFAULT = 600.0  # seconds
_PIPELINE_STEP_TIMEOUT_ENV = "VLLM_OMNI_PIPELINE_STEP_TIMEOUT"
_PIPELINE_STEP_TIMEOUT_FALLBACK_ENV = "VLLM_OMNI_DLO_DP_WAVE_TIMEOUT"
_PIPELINE_STEP_TIMEOUT_DEFAULT = 600.0
_PIPELINE_CLOSE_DRAIN_TIMEOUT_S = 5.0


def _pipeline_step_timeout() -> float:
    """Resolve the finite positive Step-PP batch completion timeout in seconds."""
    for env_name in (_PIPELINE_STEP_TIMEOUT_ENV, _PIPELINE_STEP_TIMEOUT_FALLBACK_ENV):
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        try:
            timeout = float(raw)
        except ValueError:
            logger.warning_once(
                "Ignoring %s=%r: not a finite positive number. Using the default %.1fs.",
                env_name,
                raw,
                _PIPELINE_STEP_TIMEOUT_DEFAULT,
            )
            return _PIPELINE_STEP_TIMEOUT_DEFAULT
        if not math.isfinite(timeout) or timeout <= 0 or timeout > threading.TIMEOUT_MAX:
            logger.warning_once(
                "Ignoring %s=%r: must be finite, positive, and <= %.1fs. Using the default %.1fs.",
                env_name,
                raw,
                threading.TIMEOUT_MAX,
                _PIPELINE_STEP_TIMEOUT_DEFAULT,
            )
            return _PIPELINE_STEP_TIMEOUT_DEFAULT
        return timeout
    return _PIPELINE_STEP_TIMEOUT_DEFAULT


@dataclass(slots=True)
class _PendingPipelineBatch:
    sched_output: DiffusionSchedulerOutput
    futures: PipelineStepFutures
    deadline: float


def _async_output_timeout() -> float:
    """Seconds to wait for one step's background D2H/SHM copy.

    The copy itself finishes in milliseconds, but it is queued behind the GPU
    work for that step, so the wall-clock wait tracks step time — a single-GPU
    box legitimately runs tens of seconds per step on large shapes. A tight
    bound therefore does not catch a hung engine (worker death and a dead
    result pump are surfaced by the worker monitor and ``check_health``); it
    only aborts renders that are still making progress, throwing away the
    denoise that already completed. The default matches
    ``_DLO_DP_WAVE_TIMEOUT_S`` in the same subsystem.

    Resolved here rather than at import so a malformed value degrades to the
    default instead of raising on the request path: this runs inside
    ``step_streaming``/``add_req_and_wait_for_response``, where a typo in the
    environment must not start failing generations.
    """
    raw = os.environ.get(_ASYNC_OUTPUT_TIMEOUT_ENV)
    if raw is None:
        return _ASYNC_OUTPUT_TIMEOUT_DEFAULT
    try:
        timeout = float(raw)
    except ValueError:
        logger.warning_once(
            "Ignoring %s=%r: not a number. Using the default %.1fs.",
            _ASYNC_OUTPUT_TIMEOUT_ENV,
            raw,
            _ASYNC_OUTPUT_TIMEOUT_DEFAULT,
        )
        return _ASYNC_OUTPUT_TIMEOUT_DEFAULT
    if timeout <= 0:
        logger.warning_once(
            "Ignoring %s=%r: must be positive. Using the default %.1fs.",
            _ASYNC_OUTPUT_TIMEOUT_ENV,
            raw,
            _ASYNC_OUTPUT_TIMEOUT_DEFAULT,
        )
        return _ASYNC_OUTPUT_TIMEOUT_DEFAULT
    return timeout


__all__ = [
    "DiffusionEngine",
    "DiffusionExecutionMode",
    "_RpcTask",
    "_move_tensor_tree_to_cpu",
    "get_dummy_run_num_frames",
    "image_color_format",
    "supports_audio_output",
    "supports_multimodal_input",
]


def _func_accepts_parameter(func: object | None, parameter_name: str) -> bool:
    if not callable(func):
        return False
    parameters = inspect.signature(func).parameters
    return parameter_name in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def supports_request_batch(od_config: OmniDiffusionConfig) -> bool:
    return pipeline_supports(od_config, "supports_request_batch")


def _max_num_seqs(od_config: OmniDiffusionConfig) -> int:
    try:
        return max(1, int(getattr(od_config, "max_num_seqs", 1)))
    except (TypeError, ValueError):
        return 1


def supports_request_cancellation(od_config: OmniDiffusionConfig) -> bool:
    """Whether the local pipeline checks cooperative cancellation boundaries."""
    model_cls = resolve_pipeline_cls(od_config)
    return getattr(model_cls, "supports_request_cancellation", False) is True


def _move_tensor_tree_to_cpu(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.cpu() if value.device.type != "cpu" else value
    if isinstance(value, dict):
        return {key: _move_tensor_tree_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_tensor_tree_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tensor_tree_to_cpu(item) for item in value)
    return value


@dataclass
class _RpcTask:
    """A pending collective_rpc invocation queued for the busy loop."""

    method: str
    args: tuple
    kwargs: dict | None
    deadline: float | None
    unique_reply_rank: int | None
    future: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)
    interaction_state: SchedulerRequestState | None = None


@dataclass
class _StreamingPlayback:
    buffer_seconds: float
    generated_seconds: float = 0.0
    played_seconds: float = 0.0
    boundary_at: float | None = None
    next_ready_at: float = 0.0
    pending_boundary: bool = True
    pending_actions: dict[str, float] = field(default_factory=dict)
    next_media_duration: float = 0.0
    max_output_bytes: int = 64 * 1024 * 1024
    idle_timeout_s: float = 30.0
    output_ack: bool = False
    outstanding_chunk: int | None = None
    retained_bytes: int = 0
    finished: bool = False
    idle_since: float | None = None
    wait_started_at: float | None = None
    wait_seconds: float = 0.0


class DiffusionExecutionMode(str, Enum):
    REQUEST_BATCH = "request_batch"
    STEP_BATCH = "step_batch"


class _ClosingOutputStream(AsyncGenerator[DiffusionOutput, None]):
    """Close queue registration even if the underlying generator never starts."""

    def __init__(self, stream: AsyncGenerator[DiffusionOutput, None], on_close: Callable[[], None]) -> None:
        self._stream = stream
        self._on_close: Callable[[], None] | None = on_close

    def _release_if_closed(self) -> None:
        # Distinguish a closed native generator from rejected concurrent use.
        if cast(AsyncGeneratorType, self._stream).ag_frame is None and self._on_close is not None:
            on_close, self._on_close = self._on_close, None
            on_close()

    async def asend(self, value: None) -> DiffusionOutput:
        try:
            return await self._stream.asend(value)
        finally:
            self._release_if_closed()

    async def athrow(self, *args: Any) -> DiffusionOutput:
        try:
            return await self._stream.athrow(*args)
        finally:
            self._release_if_closed()

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            self._release_if_closed()


class DiffusionEngine:
    """The diffusion engine for vLLM-Omni diffusion models."""

    #: Import path of the model runner this engine's workers should build, or
    #: ``None`` for the platform default. Subclasses declare their runner here
    #: (e.g. the AR-Diffusion engine), the worker resolves it through
    #: :meth:`resolve_engine_class` — so engine->runner routing lives on the
    #: engine class itself, and ``od_config.diffusion_model_runner_cls``
    #: remains a pure explicit user override (never mutated by engines).
    default_diffusion_model_runner_cls: str | None = None
    mixfusion_capability: MixFusionCapability

    # Class-level defaults so tests using object.__new__ (without __init__)
    # don't hit AttributeError when _busy_loop accesses them.
    dp_concurrent: bool = False
    _scheduling_paused: bool = False
    _pipeline_async_enabled: bool = False
    _close_owner: threading.Thread | None = None
    _executor_stopped: bool = False
    _shutting_down: bool = False
    # Disabled until runtime initialization resolves the pipeline capability.
    _request_cancellations: RequestCancellationRegistry | None = None
    _streaming_playback: dict[str, _StreamingPlayback] | None = None

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        scheduler: BaseScheduler | None = None,
    ):
        """Initialize the diffusion engine.

        Args:
            od_config: The configuration for the diffusion engine.
            scheduler: Optional scheduler override for tests or custom engine
                integrations. When omitted, the engine selects a scheduler
                from the resolved execution mode.
        """
        self.od_config = od_config
        validate_custom_pipeline_config(
            getattr(od_config, "custom_pipeline_args", None),
            getattr(od_config, "worker_extension_cls", None),
        )
        graph_profiles = (getattr(od_config, "additional_config", None) or {}).get("diffusion_graph_warmup_profiles")
        if graph_profiles is not None:
            # Reject an unusable profile before the workers load weights.
            self._validate_denoise_graph_profiles(od_config, graph_profiles)
        # Whether admitted requests may carry OmniCustomPrompt.prompt_ids. Read
        # once from the pipeline class so admission does not touch the registry.
        self._supports_pre_tokenized_prompt_ids: bool | None = supports_pre_tokenized_prompt_ids(od_config)
        # Set after the paged-KV profile request has gone through model-owned
        # preprocessing. Real requests are admitted only within this measured
        # activation envelope: (max execution sequences, max seq_len,
        # max target_len).
        self._diffusion_kv_profile_limits: tuple[int, int, int] | None = None

        self._init_process_hooks(od_config)
        self.execution_mode = self._resolve_execution_mode(od_config)
        self._init_executor(od_config)
        try:
            from vllm_omni.diffusion.mixfusion.setup import initialize_mixfusion_admission

            initialize_mixfusion_admission(self)
            profile_requests = self._prepare_diffusion_kv_profile_requests()
            kv_control_plane = initialize_diffusion_kv_control_plane(
                self.executor,
                od_config,
                profile_requests=profile_requests,
            )
            if kv_control_plane is None:
                self._init_scheduler(od_config, scheduler)
            else:
                (
                    kv_cache_config,
                    scheduler_block_size,
                    hash_block_size,
                    kv_vllm_config,
                ) = kv_control_plane
                self._init_scheduler(
                    od_config,
                    scheduler,
                    kv_cache_config,
                    scheduler_block_size=scheduler_block_size,
                    hash_block_size=hash_block_size,
                    kv_vllm_config=kv_vllm_config,
                )
            self._init_runtime_state()
            self._init_execute_fn()
            self._log_execution_mode(od_config)
            self._execution_runtime = (
                engine_runtime(od_config) if getattr(od_config, "enable_execution_summary", False) is True else None
            )
        except Exception:
            # close() cannot be used because runtime synchronization state may not exist yet.
            scheduler_to_close = getattr(self, "scheduler", None)
            if scheduler_to_close is not None:
                try:
                    scheduler_to_close.close()
                except Exception:
                    logger.exception("Failed to close Scheduler after DiffusionEngine initialization failed")
            try:
                self.executor.shutdown()
            except Exception:
                logger.exception("Failed to shut down Executor after DiffusionEngine initialization failed")
            raise

    def _init_process_hooks(self, od_config: OmniDiffusionConfig) -> None:
        self.post_process_func = get_diffusion_post_process_func(od_config)
        self.pre_process_func = get_diffusion_pre_process_func(od_config)
        self.prefix_cache_func = get_diffusion_prefix_cache_func(od_config) if self._prefix_cache_enabled() else None
        if self._prefix_cache_enabled() and self.prefix_cache_func is None:
            raise ValueError(
                "enable_prefix_caching=True requires a registered prefix-cache hook for "
                f"{od_config.model_class_name!r}; "
                "disable enable_prefix_caching or use a supported native pipeline such as HunyuanImage3ForCausalMM"
            )
        # Cache whether the model-specific postprocess accepts request-level
        # sampling params so step() can support both legacy and extended hooks.
        self._post_process_accepts_sampling_params = _func_accepts_parameter(self.post_process_func, "sampling_params")

    def _resolve_execution_mode(self, od_config: OmniDiffusionConfig) -> DiffusionExecutionMode:
        if getattr(getattr(od_config, "parallel_config", None), "hsdp_data_parallel", False) and getattr(
            od_config, "model_class_name", None
        ) in {"MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"}:
            # H3 shares conditioning across WORLD and assumes one output owner.
            raise ValueError(
                "hsdp_data_parallel is unsupported for MiniMax-H3: "
                "conditioning and output ownership are not request-local."
            )
        mixfusion_needs_steps = validate_mixfusion_config(od_config, supported=supports_mixfusion)

        self.step_execution = bool(getattr(od_config, "step_execution", False))
        if mixfusion_needs_steps and not self.step_execution:
            logger.warning("enable_mixfusion=True requires step_execution=True; enabling step execution.")
            od_config.step_execution = True
            self.step_execution = True
        if od_config.streaming_output and not self.step_execution:
            if supports_step_execution(resolve_pipeline_cls(od_config)):
                logger.warning("streaming_output=True enables step execution for a step-capable pipeline.")
                od_config.step_execution = True
                self.step_execution = True
            else:
                # Request-only pipelines keep Request execution. Intermediate
                # CHUNK_READY media requires the pipeline to bind the request
                # chunk emitter (CausVid today); otherwise the client only sees
                # a single final result.
                logger.warning_once(
                    "streaming_output=True on a request-only pipeline keeps Request "
                    "execution. Intermediate CHUNK_READY media is emitted only when "
                    "the pipeline binds the request chunk emitter (currently CausVid); "
                    "other request pipelines still return a single final output."
                )

        if self.step_execution:
            if getattr(getattr(od_config, "parallel_config", None), "hsdp_data_parallel", False):
                raise ValueError("hsdp_data_parallel currently supports request execution only, not step execution")
            self.supports_request_batch = False
            return DiffusionExecutionMode.STEP_BATCH

        self.supports_request_batch = supports_request_batch(od_config)
        if (
            not self.supports_request_batch
            and _max_num_seqs(od_config) > 1
            and not uses_rank_local_dp_concurrency(od_config)
        ):
            raise ValueError(
                f"{getattr(od_config, 'model_class_name', None)!r} does not support request-level batching. "
                "Use max_num_seqs=1 for serial request execution, or choose a pipeline with "
                "supports_request_batch=True."
            )
        return DiffusionExecutionMode.REQUEST_BATCH

    def _resolve_pipeline_async_enabled(
        self,
        od_config: OmniDiffusionConfig,
        executor_class_or_inst: type[DiffusionExecutor] | DiffusionExecutor,
    ) -> bool:
        parallel_config = getattr(od_config, "parallel_config", None)
        pipeline_parallel_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))
        step_pp_requested = self.execution_mode == DiffusionExecutionMode.STEP_BATCH and pipeline_parallel_size > 1
        if not step_pp_requested:
            return False

        pipeline_cls = resolve_pipeline_cls(od_config)
        supports_executor = bool(getattr(executor_class_or_inst, "supports_async_step_pp", False))
        supports_model = bool(getattr(pipeline_cls, "supports_step_pipeline_parallel", False))
        if not supports_executor or not supports_model:
            raise ValueError(
                "Step execution with pipeline_parallel_size > 1 requires "
                "an executor and a model with asynchronous Step-PP support."
            )

        vae_patch_parallel_size = max(1, int(getattr(parallel_config, "vae_patch_parallel_size", 1) or 1))
        if vae_patch_parallel_size > 1:
            raise ValueError(
                "Asynchronous Step-PP requires vae_patch_parallel_size=1 "
                "because only the last PP stage decodes the output."
            )

        data_parallel_size = max(1, int(getattr(parallel_config, "data_parallel_size", 1) or 1))
        if data_parallel_size > 1:
            raise ValueError(
                "Asynchronous Step-PP requires data_parallel_size=1; "
                "use stage-level replicas for multi-replica data parallelism."
            )
        return True

    def _init_executor(self, od_config: OmniDiffusionConfig) -> None:
        executor_class = DiffusionExecutor.get_class(od_config)
        self._pipeline_async_enabled = self._resolve_pipeline_async_enabled(od_config, executor_class)
        self.executor = executor_class(od_config)
        if od_config.streaming_output and not self.step_execution:
            self.executor.register_chunk_ready_handler(self._on_request_chunk_ready)

    def _init_scheduler(
        self,
        od_config: OmniDiffusionConfig,
        scheduler: BaseScheduler | None = None,
        kv_cache_config: KVCacheConfig | None = None,
        *,
        scheduler_block_size: int | None = None,
        hash_block_size: int | None = None,
        kv_vllm_config: VllmConfig | None = None,
    ) -> None:
        if scheduler is not None:
            self.scheduler = scheduler
        elif self.execution_mode == DiffusionExecutionMode.STEP_BATCH:
            self.scheduler = StepScheduler()
        else:
            self.scheduler = RequestScheduler()
        if kv_cache_config is None:
            self.scheduler.initialize(od_config)
        else:
            self.scheduler.initialize(
                od_config,
                kv_cache_config=kv_cache_config,
                scheduler_block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                kv_vllm_config=kv_vllm_config,
            )

    def _init_runtime_state(self) -> None:
        # Rank-local DP concurrency: allow batching dp_size compatible
        # requests so each worker processes a different request while all
        # ranks follow the same sharded-weight collective schedule.
        dp_size = getattr(getattr(self.od_config, "parallel_config", None), "data_parallel_size", 1)
        if uses_rank_local_dp_concurrency(self.od_config):
            self.scheduler.max_num_running_reqs = dp_size
            self.dp_concurrent = True
            mode = (
                "HSDP rank-local requests"
                if getattr(getattr(self.od_config, "parallel_config", None), "hsdp_data_parallel", False)
                else "distributed layerwise offload"
            )
            logger.info(
                "Rank-local DP concurrency enabled (%s): max_num_running_reqs=%d, batch_wait=%sms",
                mode,
                dp_size,
                self.od_config.request_batch_max_wait_ms,
            )
        else:
            self.dp_concurrent = False
        parallel_config = getattr(self.od_config, "parallel_config", None)
        pipeline_parallel_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))
        if self._pipeline_async_enabled:
            max_concurrent_batches = getattr(self.od_config, "max_concurrent_batches", None)
            self._max_concurrent_batches = (
                pipeline_parallel_size if max_concurrent_batches is None else int(max_concurrent_batches)
            )
            self.scheduler.max_num_resident_reqs = self.scheduler.max_num_running_reqs * self._max_concurrent_batches
            if isinstance(self.scheduler, StepScheduler):
                self.scheduler.step_pp_enabled = True
        else:
            self._max_concurrent_batches = pipeline_parallel_size
        self._pending_batches: deque[_PendingPipelineBatch] = deque()
        self._pipeline_step_timeout_s: float = _pipeline_step_timeout()
        self._pipeline_close_drain_timeout_s: float = _PIPELINE_CLOSE_DRAIN_TIMEOUT_S
        self._close_drain_deadline: float | None = None
        self._pp0_ready = True
        self._pipeline_failure: BaseException | None = None
        self._deferred_pipeline_aborts: set[str] = set()
        self._pending_pipeline_cleanup_ids: set[str] = set()
        self.main_loop: asyncio.AbstractEventLoop | None = None
        self.stop_event: threading.Event | None = None
        self.worker_thread: threading.Thread | None = None
        self._loop_started = False
        self._init_lock = asyncio.Lock()
        # _rpc_lock is retained solely as the underlying lock for self._cv,
        # which is used to signal the busy loop. Worker-call serialization is
        # now handled structurally by routing all executor calls through the
        # busy loop rather than via mutual exclusion.
        self._rpc_lock = threading.RLock()
        self._cv = threading.Condition(self._rpc_lock)
        self._out_streams: dict[str, asyncio.Queue[DiffusionOutput]] = {}
        # Track ownership by stream because request IDs can be reused.
        self._unclaimed_async_outputs: dict[asyncio.Queue[DiffusionOutput], set[str]] = {}
        self._shutdown_output_futures: dict[
            asyncio.Queue[DiffusionOutput], dict[str, concurrent.futures.Future[DiffusionOutput]]
        ] = {}
        self._closed = False
        self._shutting_down = False
        self._shutdown_complete = False
        self._failed = False
        self._close_waiting = False
        self.abort_queue: queue.Queue[str] = queue.Queue()
        self._request_cancellations = None
        if supports_request_cancellation(self.od_config):
            create_registry = getattr(self.executor, "create_cancellation_registry", None)
            if callable(create_registry):
                # Ray (and any multi-host executor) must not use POSIX SHM names.
                self._request_cancellations = create_registry()
            else:
                self._request_cancellations = RequestCancellationRegistry()
        self._rpc_queue: queue.Queue[_RpcTask] = queue.Queue()
        # pause_scheduler(mode="keep"): no new batch is scheduled while set.
        self._scheduling_paused = False
        self._streaming_playback = {}
        self._request_chunk_states: dict[str, RequestStreamState] = {}
        # Copied onto the existing output metrics payload so queue monitoring
        # reuses the normal diffusion result path without additional IPC.
        self._scheduler_num_waiting_reqs = 0

    def _init_execute_fn(self) -> None:
        if self.execution_mode == DiffusionExecutionMode.STEP_BATCH:
            self.execute_fn = self.executor.execute_step
        else:
            self.execute_fn = self.executor.execute_batch

    def _log_execution_mode(self, od_config: OmniDiffusionConfig) -> None:
        if self.execution_mode == DiffusionExecutionMode.REQUEST_BATCH:
            logger.info(
                "[RequestBatch] engine init max_num_seqs=%s max_wait_ms=%s",
                getattr(od_config, "max_num_seqs", None),
                getattr(od_config, "request_batch_max_wait_ms", None),
            )

    async def _check_and_start_background_loop(self):
        if self._closed:
            raise self._closed_error()
        if self._loop_started:
            return

        async with self._init_lock:
            # double check, in case of lock queue issue
            if self._closed:
                raise self._closed_error()
            if self._loop_started:
                return

            self.main_loop = asyncio.get_running_loop()
            self.stop_event = threading.Event()
            self.worker_thread = threading.Thread(target=self._busy_loop)
            self.worker_thread.start()
            self._loop_started = True

    async def step_streaming(self, request: OmniDiffusionRequest) -> AsyncGenerator[list[OmniRequestOutput], None]:
        await self._check_and_start_background_loop()

        diffusion_engine_start_time = time.perf_counter()

        preprocess_time = 0.0
        has_preprocessor = getattr(self, "pre_process_func", None) is not None
        preprocess_start_time = time.perf_counter() if has_preprocessor else None
        request = self._prepare_request_for_admission(request)
        if preprocess_start_time is not None:
            preprocess_time = time.perf_counter() - preprocess_start_time
            logger.debug("Pre-processing completed in %.4f seconds", preprocess_time)

        exec_start_time = time.perf_counter()
        request_id = self._add_prepared_request(request)
        generator = self.get_output_stream(request_id)
        log_execution = getattr(getattr(self, "od_config", None), "enable_execution_summary", False) is True
        num_streamed_frames = 0
        async for output in generator:
            output_ready_wait_time = output.output_ready_wait_time
            # The stream now materializes async outputs before yielding. Keep
            # that wait separate from execution time in the timing breakdown.
            exec_total_time = time.perf_counter() - exec_start_time - output_ready_wait_time
            postprocess_start_time = time.perf_counter()
            scheduler_metrics = diffusion_scheduler_waiting_metrics(getattr(self, "_scheduler_num_waiting_reqs", 0))
            try:
                formatted_outputs = self.postprocess_output(request, output)
            except Exception as exc:
                # Preserve the latest scheduler snapshot across terminal
                # abort/error paths, which do not produce formatted outputs.
                setattr(exc, "diffusion_metrics", scheduler_metrics)
                try:
                    await generator.aclose()
                except Exception as close_error:
                    raise exc from close_error
                raise
            execution = None
            if log_execution:
                execution, num_streamed_frames = self._execution_facts(
                    request, output, formatted_outputs, num_streamed_frames
                )
            postprocess_time = time.perf_counter() - postprocess_start_time
            step_total_ms = (time.perf_counter() - diffusion_engine_start_time) * 1000
            logger.debug(
                "DiffusionEngine.step_streaming breakdown: preprocess=%.2f ms, "
                "add_req_and_wait=%.2f ms, output_ready_wait=%.2f ms, "
                "postprocess=%.2f ms, total=%.2f ms",
                preprocess_time * 1000,
                exec_total_time * 1000,
                output_ready_wait_time * 1000,
                postprocess_time * 1000,
                step_total_ms,
            )
            for request_output in formatted_outputs:
                metrics_update: dict[str, float | dict[str, Any]] = {
                    "preprocess_time_ms": preprocess_time * 1000,
                    "diffusion_engine_exec_time_ms": exec_total_time * 1000,
                    "output_ready_wait_time_ms": output_ready_wait_time * 1000,
                    "postprocess_time_ms": postprocess_time * 1000,
                    **scheduler_metrics,
                }
                if request.scheduler_queue_wait_ms is not None:
                    metrics_update[SCHEDULER_QUEUE_WAIT_MS] = request.scheduler_queue_wait_ms
                vae_decode_ms = extract_diffusion_vae_decode_ms(output)
                if vae_decode_ms is not None:
                    metrics_update["vae_decode_time_ms"] = vae_decode_ms
                forward_ms = extract_diffusion_denoise_ms(output)
                if forward_ms is not None:
                    metrics_update["forward_time_ms"] = forward_ms
                kv_recv_ms = getattr(output, "kv_recv_ms", 0.0)
                if kv_recv_ms > 0:
                    metrics_update["kv_recv_time_ms"] = kv_recv_ms
                if execution is not None:
                    metrics_update[EXECUTION_METRICS_KEY] = execution
                request_output.metrics.update(metrics_update)
            yield formatted_outputs

    def _execution_facts(
        self,
        request: OmniDiffusionRequest,
        output: DiffusionOutput,
        formatted_outputs: list[OmniRequestOutput],
        num_streamed_frames: int,
    ) -> tuple[dict[str, Any] | None, int]:
        """Execution summary facts of the final output; never fails the request."""
        try:
            if not output.finished:
                return None, num_streamed_frames + num_tensor_frames(output)
            clip_frames = num_streamed_frames + num_tensor_frames(output) if num_streamed_frames else None
            runtime = getattr(self, "_execution_runtime", None)
            facts = execution_facts(request, output, formatted_outputs, self.od_config, runtime, clip_frames)
            return facts, num_streamed_frames
        except Exception:
            logger.warning("Failed to build the execution summary for %s", request.request_id, exc_info=True)
            return None, num_streamed_frames

    async def step(self, request: OmniDiffusionRequest) -> list[OmniRequestOutput]:
        """Deprecated compatibility wrapper over ``step_streaming()``.

        Use ``step_streaming()`` for new callers. This method drains the
        unified output stream and returns only the final output batch, matching
        the historical non-streaming ``step()`` behavior.
        """
        logger.warning_once(
            "DiffusionEngine.step() is deprecated; use step_streaming() and consume the final output batch instead."
        )
        final_output: list[OmniRequestOutput] | None = None
        async for output in self.step_streaming(request):
            final_output = output
        return final_output or []

    def postprocess_output(
        self,
        request: OmniDiffusionRequest,
        output: DiffusionOutput,
    ) -> list[OmniRequestOutput]:
        """Convert a DiffusionOutput to a list of OmniRequestOutput."""
        if output.aborted:
            raise DiffusionRequestAbortedError(output.abort_message or "Diffusion request aborted.")
        if output.error:
            if is_client_error_status(output.error_status_code):
                raise client_error_from_metadata(
                    output.error,
                    status_code=output.error_status_code,
                    error_type=output.error_type,
                )
            raise RuntimeError(output.error)
        if output.request_started:
            return format_empty_diffusion_outputs(
                request,
                finished=False,
                custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
            )

        if output.media is None and output.output is None:
            # Encode-only stages carry forward prompt embeddings in custom_output
            # even though they do not emit media.
            custom_output = output.custom_output or {}
            if not custom_output:
                logger.warning("Output is None, returning empty OmniRequestOutput")
            return format_empty_diffusion_outputs(
                request,
                finished=output.finished,
                custom_output=custom_output,
            )

        from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

        if output.media is not None:
            if output.output is not None:
                raise ValueError("DiffusionOutput cannot contain both media and legacy output")
            model_level = execution_offload_facts(self.od_config).whole_component_offload
            media = output.media.to_cpu() if model_level else output.media
            output_data = media.video.tensor
            outputs = finalize_diffusion_media(media, sampling_params=request.sampling_params)
        else:
            if output.output is None:
                logger.warning("Output is None, returning empty OmniRequestOutput")
                return format_empty_diffusion_outputs(request, finished=output.finished)

            # When CPU offload is enabled, move output to CPU before
            # post-processing to avoid device OOM — model weights may still
            # reside on the device and leave no headroom for intermediates.
            output_data = output.output
            if execution_offload_facts(self.od_config).whole_component_offload:
                output_data = _move_tensor_tree_to_cpu(output_data)

            if self.post_process_func is not None:
                # Some video pipelines need request-level controls during
                # postprocess (for example worker-side frame interpolation).
                postprocess_kwargs: dict[str, object] = {}
                if self._post_process_accepts_sampling_params:
                    postprocess_kwargs["sampling_params"] = request.sampling_params
                outputs = self.post_process_func(output_data, **postprocess_kwargs)
            else:
                outputs = output_data

        postprocess_output = normalize_diffusion_postprocess_output(outputs)

        return format_diffusion_outputs(
            request=request,
            od_config=self.od_config,
            diffusion_output=output,
            output_data=output_data,
            postprocess_output=postprocess_output,
        )

    def _busy_loop(self):
        assert self.stop_event is not None
        while True:
            if self._pipeline_async_enabled:
                try:
                    self._retire_ready_results()
                except Exception:
                    break

            self._process_aborts_queue()
            self._process_rpc_queue()
            if self._pipeline_async_enabled and self._shutting_down:
                break
            self._expire_streaming_idle()
            if self._scheduling_paused or self._playback_blocked() or not self.scheduler.has_requests():
                # A paused/idle engine has no next wave to deliver an abort.
                # This also covers an abort of the last request when no later
                # scheduler wave exists to surface its terminal output.
                with self._cv:
                    pending_finished = self.scheduler.pending_finished_request_ids()
                    if self._pipeline_async_enabled:
                        pending_finished -= self._pending_pipeline_cleanup_ids
                self._emit_finished_outputs(pending_finished, None)

            with self._cv:
                if self._pipeline_async_enabled and (
                    self._pipeline_failure is not None or self._has_ready_or_expired_pending_batch_locked()
                ):
                    continue
                if self._rpc_queue.empty() and self.abort_queue.empty() and not self.stop_event.is_set():
                    wait_timeout = self._compute_wait_timeout()
                    if wait_timeout != 0:
                        self._cv.wait(timeout=wait_timeout)
                        # Recheck idle expiry, interactions and aborts before scheduling.
                        continue

                if self.stop_event.is_set():
                    if self._pipeline_async_enabled and self._pending_batches:
                        now = time.monotonic()
                        if self._close_drain_deadline is None:
                            self._close_drain_deadline = min(
                                now + self._pipeline_close_drain_timeout_s,
                                self._pending_batches[0].deadline,
                            )
                        remaining = self._close_drain_deadline - now
                        if remaining <= 0:
                            break
                        self._cv.wait(timeout=remaining)
                        continue
                    break

                if (
                    self._scheduling_paused
                    or self._playback_blocked()
                    or not self.scheduler.has_requests()
                    or not self._rpc_queue.empty()
                    or not self.abort_queue.empty()
                ):
                    # Only RPC / abort work pending; loop back to drain it.
                    continue

                if self._pipeline_async_enabled and (
                    not self._can_submit_batch_locked()
                    or self.scheduler.get_execution_wait_timeout(time.monotonic()) != 0.0
                ):
                    continue

                self._wait_for_admission_if_needed_locked()
                if self._scheduling_paused:
                    # The gate closed while the batching wait released the lock.
                    continue

                try:
                    self._drain_abort_queue()
                    if self._pipeline_async_enabled and (
                        self._shutting_down
                        or self.stop_event.is_set()
                        or self._pipeline_failure is not None
                        or not self._rpc_queue.empty()
                        or self._has_ready_or_expired_pending_batch_locked()
                        or not self._can_submit_batch_locked()
                    ):
                        continue
                    sched_output = self.scheduler.schedule()
                    for request_id in sched_output.scheduled_request_ids:
                        playback = (self._streaming_playback or {}).get(request_id)
                        if playback is not None and playback.pending_boundary:
                            now = time.monotonic()
                            sched_output.interaction_boundaries[request_id] = InteractionBoundaryContext(
                                boundary_at=now,
                                window_opened_at=playback.boundary_at,
                                window_end_at=playback.next_ready_at if playback.boundary_at is not None else None,
                            )
                            playback.boundary_at = now
                            playback.next_ready_at = 0.0
                            playback.pending_boundary = False
                except Exception as exc:
                    self._fail_engine(exc)
                    return
                self._scheduler_num_waiting_reqs = max(int(sched_output.num_waiting_reqs), 0)

            self._emit_request_started_outputs(sched_output)

            if sched_output.is_empty:
                finished_ids = {
                    rid
                    for rid in sched_output.finished_req_ids
                    if (state := self.scheduler.get_request_state(rid)) is not None and state.is_finished()
                }
                self._emit_finished_outputs(finished_ids, None)
                continue

            if self._pipeline_async_enabled and sched_output.scheduled_request_ids:
                try:
                    self._submit_pipeline_batch(sched_output)
                except Exception as exc:
                    if self._closed and not isinstance(exc, TimeoutError):
                        break
                    self._fail_engine(exc)
                    return
                continue

            failed_forward = False
            try:
                self._prepare_kv_for_forward(sched_output)
                if sched_output.scheduled_request_ids:
                    try:
                        runner_output: BaseRunnerOutput = self.execute_fn(sched_output)
                    finally:
                        failed_forward = self._uni_executor_unavailable()
                else:
                    runner_output = BatchRunnerOutput.from_list([])
                if not failed_forward:
                    self._poll_native_kv()
                worker_execution_completed = True
            except Exception as exc:
                # Shutdown can interrupt an in-flight executor call. Exit through
                # the loop tail so pending RPCs are failed instead of left waiting.
                if self._closed:
                    break
                worker_execution_completed = False
                logger.error(
                    "Execution failed for diffusion requests %s", sched_output.scheduled_request_ids, exc_info=True
                )
                runner_output = BatchRunnerOutput.from_list(
                    [
                        RunnerOutput(
                            request_id=request_id,
                            step_index=None,
                            finished=True,
                            result=DiffusionOutput.from_exception(exc),
                        )
                        for request_id in sched_output.scheduled_request_ids
                    ]
                )

            if failed_forward:
                failures = {
                    rid: entry.result
                    for rid in sched_output.scheduled_request_ids
                    if (entry := runner_output.get_request_output(rid)) is not None
                    and entry.result is not None
                    and entry.result.error is not None
                }
                self._fail_engine(EngineDeadError(), failed_outputs=failures)
                break

            self._process_aborts_queue()
            try:
                # The runner may already have retired terminal state. Publish
                # that transition before delivering controls queued during execution.
                with self._cv:
                    finished_req_ids = self.scheduler.update_from_output(sched_output, runner_output)
                self._process_rpc_queue()
                self._emit_outputs(
                    finished_req_ids,
                    sched_output.scheduled_request_ids,
                    runner_output,
                    worker_execution_completed=worker_execution_completed,
                )
            except Exception as exc:
                self._fail_engine(exc)
                return
            finally:
                # Streams/async workers own delivered outputs. Keeping this
                # local would also retain the previous video during execute_fn
                # on the next iteration. Do not mutate the shared result.
                del runner_output

            has_pending_kv_drains = getattr(self.scheduler, "has_pending_kv_drains", None)
            if not sched_output.scheduled_request_ids and callable(has_pending_kv_drains) and has_pending_kv_drains():
                with self._cv:
                    if self._rpc_queue.empty() and self.abort_queue.empty() and not self.stop_event.is_set():
                        self._cv.wait(timeout=0.01)

        shutdown_error = RuntimeError("DiffusionEngine is shutting down.")
        self._fail_pending_batches(shutdown_error)
        self._fail_pending_rpcs(shutdown_error)

    def _pipeline_future_done(self, future: concurrent.futures.Future, *, is_pp0: bool = False) -> None:
        try:
            error = future.exception()
        except BaseException as exc:
            error = exc
        with self._cv:
            if error is not None and self._pipeline_failure is None:
                self._pipeline_failure = error
            if is_pp0 and error is None:
                self._pp0_ready = True
            self._cv.notify_all()

    def _can_submit_batch_locked(self) -> bool:
        """Check PP batch submission eligibility. Caller must hold self._cv."""
        return (
            not self._closed
            and not self._scheduling_paused
            and not self._playback_blocked()
            and self._pp0_ready
            and not self._pending_pipeline_cleanup_ids
            and len(self._pending_batches) < self._max_concurrent_batches
        )

    def _has_ready_or_expired_pending_batch_locked(self, now: float | None = None) -> bool:
        if not self._pending_batches:
            return False
        head = self._pending_batches[0]
        if head.futures.step_done.done():
            return True
        if now is None:
            now = time.monotonic()
        return now >= head.deadline

    def _fail_pending_batches(self, exc: BaseException) -> None:
        with self._cv:
            pending_batches = getattr(self, "_pending_batches", None)
            if not pending_batches:
                return
            pending = list(pending_batches)
            pending_batches.clear()
        for item in pending:
            try_set_exception(item.futures.pp0_done, exc)
            try_set_exception(item.futures.step_done, exc)

    def _submit_pipeline_batch(self, sched_output: DiffusionSchedulerOutput) -> None:
        self._prepare_kv_for_forward(sched_output)
        if not sched_output.scheduled_request_ids:
            runner_output = BatchRunnerOutput.from_list([])
            self._poll_native_kv()
            with self._cv:
                finished_ids = self.scheduler.update_from_output(sched_output, runner_output)
            self._emit_outputs(finished_ids, [], runner_output, worker_execution_completed=True)
            return

        now = time.monotonic()
        with self._cv:
            if self._closed or self._shutting_down or (self.stop_event is not None and self.stop_event.is_set()):
                raise RuntimeError("DiffusionEngine is shutting down.")
            if self._pipeline_failure is not None:
                raise self._pipeline_failure
            step_deadline = now + self._pipeline_step_timeout_s
            enqueue_deadline = (
                min(step_deadline, self._pending_batches[0].deadline) if self._pending_batches else step_deadline
            )
            self._pp0_ready = False

        futures = self.executor.submit_step(
            sched_output,
            timeout=max(0.0, enqueue_deadline - time.monotonic()),
            stop_event=self.stop_event,
        )
        with self._cv:
            self._pending_batches.append(_PendingPipelineBatch(sched_output, futures, step_deadline))
            self._cv.notify_all()
        futures.pp0_done.add_done_callback(lambda future: self._pipeline_future_done(future, is_pp0=True))
        futures.step_done.add_done_callback(self._pipeline_future_done)

    def _compute_wait_timeout(self) -> float | None:
        """Compute wait timeout for the busy loop. Caller must hold self._cv."""
        now = time.monotonic()
        timeout: float | None = None

        if self._pipeline_async_enabled:
            if self._can_submit_batch_locked() and self.scheduler.has_requests():
                timeout = self.scheduler.get_execution_wait_timeout(now)
            if self._pending_batches:
                pending_timeout = max(0.0, self._pending_batches[0].deadline - now)
                timeout = pending_timeout if timeout is None else min(timeout, pending_timeout)
        else:
            if self._scheduling_paused or self._playback_blocked() or not self.scheduler.has_requests():
                timeout = 1.0
            else:
                timeout = self.scheduler.get_execution_wait_timeout(now)

        deadlines = [
            state.next_ready_at - now
            for state in (self._streaming_playback or {}).values()
            if state.pending_boundary and state.next_ready_at > now
        ]
        deadlines.extend(
            max(0.0, state.idle_since + state.idle_timeout_s - now)
            for state in (self._streaming_playback or {}).values()
            if state.idle_since is not None
        )
        if deadlines:
            timeout = min(deadlines) if timeout is None else min(timeout, *deadlines)

        if timeout is not None:
            timeout = min(timeout, threading.TIMEOUT_MAX)

        return timeout

    def _retire_ready_results(self) -> None:
        try:
            while True:
                if self._pipeline_failure is not None:
                    raise self._pipeline_failure
                if not self._pending_batches:
                    self._flush_pipeline_cleanup()
                    return
                pending = self._pending_batches[0]
                if not pending.futures.step_done.done():
                    if time.monotonic() >= pending.deadline:
                        raise TimeoutError(
                            f"Pipeline step timed out after {self._pipeline_step_timeout_s:g}s "
                            f"for requests {pending.sched_output.scheduled_request_ids}."
                        )
                    return
                runner_output = pending.futures.step_done.result()
                with self._cv:
                    abort_ids = self._take_abort_ids_locked()
                    for request_id in self._defer_inflight_aborts_locked(abort_ids):
                        self.abort_queue.put(request_id)
                    self._pending_batches.popleft()
                    request_ids = pending.sched_output.scheduled_request_ids
                    deferred_aborts = self._deferred_pipeline_aborts.intersection(request_ids)
                    if deferred_aborts:
                        self.scheduler.finish_requests(list(deferred_aborts), DiffusionRequestStatus.FINISHED_ABORTED)
                        self._deferred_pipeline_aborts.difference_update(deferred_aborts)
                    finished_ids = self.scheduler.update_from_output(pending.sched_output, runner_output)
                self._emit_outputs(finished_ids, request_ids, runner_output, worker_execution_completed=True)
                self._poll_native_kv()
        except BaseException as exc:  # noqa: BLE001
            error = exc if isinstance(exc, Exception) else RuntimeError(f"Pipeline step failed: {exc}")
            self._fail_engine(error)
            if error is exc:
                raise
            raise error from exc

    def _emit_request_started_outputs(self, sched_output: DiffusionSchedulerOutput) -> None:
        """Notify opted-in callers when requests leave the scheduler queue."""
        for new_req in sched_output.scheduled_new_reqs:
            request = getattr(new_req, "req", None)
            sampling_params = getattr(request, "sampling_params", None)
            if getattr(sampling_params, "emit_request_lifecycle", False):
                self._put_output(
                    new_req.request_id,
                    DiffusionOutput(finished=False, request_started=True),
                )

    def _wait_for_admission_if_needed_locked(self) -> None:
        """Apply scheduler admission policy while holding the engine condition.

        Caller must hold ``self._cv``.
        """
        assert self.stop_event is not None
        start = time.monotonic()
        decision = self.scheduler.get_admission_wait_decision(
            now=start,
            dp_concurrent=self.dp_concurrent,
        )
        if not decision.should_wait:
            return

        last_waiting = -1
        stable_since = start

        while not self.stop_event.is_set() and not self._scheduling_paused:
            waiting = self.scheduler.num_waiting_requests()
            now = time.monotonic()

            if waiting > last_waiting:
                stable_since = now
                last_waiting = waiting

            if self.scheduler.should_end_admission_wait(
                decision,
                now=now,
                stable_since=stable_since,
            ):
                break

            remaining = decision.deadline - now if decision.deadline is not None else 0.002
            self._cv.wait(timeout=min(max(remaining, 0.0), 0.002))

        waited_ms = (time.monotonic() - start) * 1000.0
        final_waiting = self.scheduler.num_waiting_requests()
        if final_waiting > 0:
            logger.info(
                "[RequestBatch] admission wait done waiting=%d max_batch=%d waited_ms=%.1f",
                final_waiting,
                decision.max_batch,
                waited_ms,
            )

    def _playback_blocked(self) -> bool:
        # shortcut: one active stream per engine; move this to scheduler admission
        # when concurrent paced streams are supported.
        with self._cv:
            now = time.monotonic()
            blocked = False
            for state in (self._streaming_playback or {}).values():
                waiting = (
                    state.outstanding_chunk is not None
                    or (
                        state.pending_boundary
                        and state.generated_seconds + state.next_media_duration - state.played_seconds
                        > state.buffer_seconds + 1e-9
                    )
                    or (state.pending_boundary and now < state.next_ready_at)
                    or bool(state.pending_actions)
                )
                if waiting:
                    blocked = True
                    if state.wait_started_at is None:
                        state.wait_started_at = now
                    # Only client-controlled progress can expire a request.
                    # A media deadline or ordered control delivery is internal
                    # pacing and must not look like an idle consumer.
                    client_blocked = state.outstanding_chunk is not None or (
                        state.pending_boundary
                        and now >= state.next_ready_at
                        and state.generated_seconds + state.next_media_duration - state.played_seconds
                        > state.buffer_seconds + 1e-9
                    )
                    if client_blocked:
                        if state.idle_since is None:
                            state.idle_since = now
                    else:
                        state.idle_since = None
                else:
                    if state.wait_started_at is not None:
                        state.wait_seconds += now - state.wait_started_at
                        state.wait_started_at = None
                    state.idle_since = None
            return blocked

    def release_streaming_output(self, request_id: str, chunk_index: int) -> None:
        """Release the single output credit only after its downstream consumer resumes."""
        with self._cv:
            chunk_state = self._request_chunk_states.get(request_id)
            if chunk_state is not None:
                chunk_state.release_chunk(chunk_index)
            state = (self._streaming_playback or {}).get(request_id)
            if state is None or state.outstanding_chunk != chunk_index:
                return
            state.outstanding_chunk = None
            state.retained_bytes = 0
            if state.finished:
                assert self._streaming_playback is not None
                self._streaming_playback.pop(request_id, None)
            elif state.idle_since is not None:
                state.idle_since = time.monotonic()
            self._cv.notify_all()

    def _ensure_request_stream_admitable(self, request_id: str) -> None:
        """Caller holds ``_cv``. Block ID reuse until the prior stream is popped."""
        if not getattr(self.od_config, "streaming_output", False) or getattr(self, "step_execution", False):
            return
        existing = getattr(self, "_request_chunk_states", {}).get(request_id)
        if existing is None:
            return
        raise ValueError(
            f"Refusing to re-admit request_id={request_id!r}: previous request "
            f"stream is not retired (cancelled={existing.cancelled}, "
            f"terminal_emitted={existing.terminal_emitted}). Wait until the "
            "in-flight execution finishes and stream state is popped."
        )

    def _init_request_stream(self, request: OmniDiffusionRequest, request_id: str) -> None:
        """Initialize request-mode output state while holding ``_cv``.

        An unretired stream (including a cancelled abort tombstone) must not be
        overwritten: a late CHUNK_READY from the previous forward could otherwise
        bind into the new admission. Retirement is the ``pop`` in
        ``_emit_finished_request`` after the previous execution completes.
        """
        if not getattr(self.od_config, "streaming_output", False) or getattr(self, "step_execution", False):
            return
        # Admission already ran ``_ensure_request_stream_admitable`` under the
        # same ``_cv`` before ``scheduler.add_request``; do not re-check here
        # (a raise would leave a scheduler-only request behind).
        sampling = request.sampling_params
        self._request_chunk_states[request_id] = RequestStreamState(
            max_output_bytes=int(sampling.streaming_max_output_bytes),
            output_ack=bool(sampling.streaming_output_ack),
        )

    def _cancel_request_chunk_states_locked(self, request_ids: Iterable[str] | None = None) -> None:
        """Caller holds ``_cv``. Late CHUNK_READY messages are dropped, not delivered."""
        states = self._request_chunk_states
        selected = states.values() if request_ids is None else (states.get(request_id) for request_id in request_ids)
        for state in selected:
            if state is None:
                continue
            state.cancelled = True

    def _on_request_chunk_ready(
        self,
        request_id: str,
        chunk_index: int,
        output: DiffusionOutput | None,
        error: str | None,
    ) -> None:
        """Deliver one in-order chunk. Does not update the request scheduler."""
        async_output_id = output.async_output_id if output is not None else None
        with self._cv:
            state = self._request_chunk_states.get(request_id)
            decision, payload = (
                ("drop", None)
                if state is None
                else state.accept_chunk(request_id, chunk_index, output, error, async_output_id)
            )
            stream = self._out_streams.get(request_id)
        if decision == "drop":
            if async_output_id is not None:
                self.executor.drop_output(async_output_id)
            return
        if decision == "fail":
            logger.warning("%s", payload)
            if async_output_id is not None:
                self.executor.drop_output(async_output_id)
            self._put_stream_output(stream, DiffusionOutput(finished=True, error=str(payload)))
            # Stop the in-flight forward and retire scheduler state; late packs
            # keep reclaiming via cancelled stream state.
            self.abort(request_id)
            return
        assert isinstance(payload, DiffusionOutput)
        self._put_stream_output(stream, payload)

    def _materialize_async_diffusion_output(self, out: DiffusionOutput) -> DiffusionOutput:
        """Resolve ``async_output_id`` so packing errors are visible before finals."""
        async_output_id = out.async_output_id
        if async_output_id is None:
            return out
        if out.error or out.aborted:
            self.executor.drop_output(async_output_id)
            return out
        try:
            fut = self.executor.wait_output_ready(async_output_id)
            return fut.result(timeout=_async_output_timeout())
        except Exception as exc:
            try:
                self.executor.drop_output(async_output_id)
            except Exception:
                logger.exception("drop_output after async final failure for %s", async_output_id)
            return DiffusionOutput(finished=True, error=f"async final output failed: {exc}")

    def _finish_request_stream(
        self,
        state: RequestStreamState | None,
        out: DiffusionOutput,
    ) -> DiffusionOutput | None:
        """Do not resend a full video after chunks, and do not turn a partial failure into success.

        Returns None when a terminal chunk-stream result was already queued.
        When chunks were streamed, resolve any final ``async_output_id`` first so
        packing failures keep error semantics before suppressing duplicate media.
        """
        if state is None:
            return out
        if state.terminal_emitted:
            if out.async_output_id is not None:
                self.executor.drop_output(out.async_output_id)
            return None
        if state.next_chunk_index > 0 and out.async_output_id is not None:
            out = self._materialize_async_diffusion_output(out)
        return state.finish(out)

    def _expire_streaming_idle(self) -> None:
        with self._cv:
            now = time.monotonic()
            expired = [
                request_id
                for request_id, state in (self._streaming_playback or {}).items()
                if state.idle_since is not None and now - state.idle_since >= state.idle_timeout_s
            ]
            for request_id in expired:
                assert self._streaming_playback is not None
                self._streaming_playback.pop(request_id, None)
                state = self.scheduler.get_request_state(request_id)
                if state is not None:
                    self.scheduler.finish_requests(request_id, DiffusionRequestStatus.FINISHED_ERROR)
                    state.error = "Streaming idle timeout: no playback or output consumption progress"
            if expired:
                self._cv.notify_all()

    def track_streaming_interaction(self, request_id: str, event_id: str, pending: bool = True) -> float | None:
        """Stamp ingress before ordered worker delivery in the engine's clock domain."""
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("interaction event_id must be a non-empty string")
        with self._cv:
            state = (self._streaming_playback or {}).get(request_id)
            if state is None:
                return None
            if pending:
                if event_id in state.pending_actions:
                    return state.pending_actions[event_id]
                if len(state.pending_actions) >= MAX_PENDING_INTERACTION_EVENTS:
                    raise ValueError("Too many pending interactions")
                stamp = time.monotonic()
                state.pending_actions[event_id] = stamp
                return stamp
            state.pending_actions.pop(event_id, None)
            self._cv.notify_all()
            return None

    def update_streaming_playback(self, request_id: str, position_seconds: float) -> None:
        if (
            isinstance(position_seconds, bool)
            or not isinstance(position_seconds, (int, float))
            or not math.isfinite(position_seconds)
            or position_seconds < 0
        ):
            raise ValueError("playback position_seconds must be finite and non-negative")
        with self._cv:
            state = (self._streaming_playback or {}).get(request_id)
            if state is not None:
                # Ignore reordered feedback and never grant credit for media
                # that has not been generated. Late feedback is a harmless no-op.
                played_seconds = max(state.played_seconds, min(position_seconds, state.generated_seconds))
                if played_seconds > state.played_seconds and state.idle_since is not None:
                    state.idle_since = time.monotonic()
                state.played_seconds = played_seconds
                self._cv.notify_all()

    def _process_rpc_queue(self) -> None:
        """Execute pending collective_rpc tasks from the busy-loop thread.

        Running these here means executor calls are naturally serialized
        against execute_fn() without any mutual-exclusion locking.
        """
        while True:
            with self._cv:
                if (
                    getattr(self, "_shutting_down", False)
                    or getattr(self, "_closed", False)
                    or (self.stop_event is not None and self.stop_event.is_set())
                ):
                    return
                try:
                    task = self._rpc_queue.get_nowait()
                except queue.Empty:
                    return

            try:
                self._run_rpc_task(task)
            finally:
                if task.method == "submit_interaction":
                    request_id = task.args[0] if task.args else (task.kwargs or {})["request_id"]
                    interaction = task.args[1] if len(task.args) >= 2 else (task.kwargs or {}).get("interaction")
                    if (
                        isinstance(interaction, dict)
                        and isinstance(interaction.get("event_id"), str)
                        and self.scheduler.get_request_state(request_id) is task.interaction_state
                    ):
                        self.track_streaming_interaction(request_id, interaction["event_id"], pending=False)

            if task.method == "pause_scheduler":
                # A dequeued pause ends this drain whatever became of it, so
                # the batch that just ran is delivered before anything the
                # caller queued behind the pause. The rest of the queue is
                # picked up on the next pass of the busy loop.
                return

    def _ensure_not_closing_for_rpc(self) -> None:
        with self._cv:
            if (
                getattr(self, "_shutting_down", False)
                or getattr(self, "_closed", False)
                or (self.stop_event is not None and self.stop_event.is_set())
            ):
                raise RuntimeError("DiffusionEngine is shutting down.")

    def _run_rpc_task(self, task: _RpcTask) -> None:
        fut = task.future
        if fut.cancelled() or fut.done():
            return

        remaining: float | None = None
        if task.deadline is not None:
            remaining = task.deadline - time.monotonic()
            if remaining <= 0:
                try_set_exception(fut, TimeoutError(f"RPC call to {task.method} timed out before execution."))
                return

        result: object = None
        try:
            state = task.interaction_state
            if state is not None and (
                state.is_finished() or self.scheduler.get_request_state(state.request_id) is not state
            ):
                # Accepted controls expire with their request, even if the ID
                # has since been reused. No worker state remains to update.
                try_set_result(fut, None)
                return
            deadline = task.deadline if self._pipeline_async_enabled else None
            if task.method == "pause_scheduler":
                self._run_pause_barrier(remaining, deadline=deadline)
            elif task.method == "resume_scheduler":
                self._open_scheduling_gate()
            else:
                self._drain_pending_batches(deadline=deadline)
                self._ensure_not_closing_for_rpc()
                rpc_timeout = self._remaining_rpc_timeout(remaining, deadline, task.method)
                result = self.executor.collective_rpc(
                    method=task.method,
                    timeout=rpc_timeout,
                    args=task.args,
                    kwargs=task.kwargs,
                    unique_reply_rank=task.unique_reply_rank,
                )
        except BaseException as exc:  # noqa: BLE001 - propagate to caller
            try_set_exception(fut, exc)
            if isinstance(exc, Exception) and self._uni_executor_unavailable():
                self._fail_engine(exc)
        else:
            if task.method == "submit_interaction":
                request_id = task.args[0] if task.args else (task.kwargs or {})["request_id"]
                with self._cv:
                    self.scheduler.notify_interaction(request_id)
                    self._cv.notify_all()
            try_set_result(fut, result)

    def _drain_pending_batches(self, *, deadline: float | None = None) -> None:
        """Retire all in-flight async PP batches before a synchronous control call."""
        if not self._pipeline_async_enabled:
            return
        while self._pending_batches:
            if self.stop_event is not None and self.stop_event.is_set():
                raise RuntimeError("DiffusionEngine is shutting down.")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Control RPC timed out while draining pipeline batches.")
            self._process_aborts_queue()
            previous_count = len(self._pending_batches)
            self._retire_ready_results()
            if len(self._pending_batches) == previous_count and self._pending_batches:
                with self._cv:
                    if not (
                        (self.stop_event is not None and self.stop_event.is_set())
                        or self._pipeline_failure is not None
                        or not self.abort_queue.empty()
                        or self._has_ready_or_expired_pending_batch_locked()
                    ):
                        wait_deadline = self._pending_batches[0].deadline
                        if deadline is not None:
                            wait_deadline = min(wait_deadline, deadline)
                        remaining = max(0.0, wait_deadline - time.monotonic())
                        if remaining > 0:
                            self._cv.wait(timeout=remaining)

    @staticmethod
    def _remaining_rpc_timeout(timeout: float | None, deadline: float | None, method: str) -> float | None:
        if deadline is None:
            return timeout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"RPC call to {method} timed out while draining pipeline batches.")
        return remaining

    def _fail_pending_rpcs(self, exc: BaseException) -> None:
        while True:
            try:
                task = self._rpc_queue.get_nowait()
            except queue.Empty:
                return
            try_set_exception(task.future, exc)

    def _check_pause_request(self, kwargs: dict | None) -> None:
        mode = (kwargs or {}).get("mode")
        if mode != "keep":
            raise ValueError(f"DiffusionEngine pause supports mode='keep' only, got {mode!r}.")
        if self.execution_mode != DiffusionExecutionMode.REQUEST_BATCH and not self._pipeline_async_enabled:
            raise NotImplementedError(
                "DiffusionEngine pause supports request-level execution and asynchronous Step-PP only."
            )

    def _run_pause_barrier(self, timeout: float | None, *, deadline: float | None = None) -> None:
        """Return once every worker has finished the device work of the batch that ran."""
        self._drain_pending_batches(deadline=deadline)
        self._ensure_not_closing_for_rpc()
        rpc_timeout = self._remaining_rpc_timeout(timeout, deadline, "synchronize_device")
        self.executor.collective_rpc("synchronize_device", timeout=rpc_timeout, kwargs={"timeout": rpc_timeout})

    def _open_scheduling_gate(self) -> None:
        with self._cv:
            self._scheduling_paused = False
            self._cv.notify_all()

    def _run_engine_control(self, method: str, timeout: float | None, kwargs: dict | None) -> None:
        """Bootstrap-path dispatch for engine-local control methods."""
        if method == "pause_scheduler":
            self._check_pause_request(kwargs)
            self._scheduling_paused = True
            return self._run_pause_barrier(timeout)
        return self._open_scheduling_gate()

    def _remove_diffusion_kv_requests(self, request_ids: Iterable[str]) -> None:
        """Clear terminal Worker rows while Scheduler owns the allocations."""

        od_config = getattr(self, "od_config", None)
        if od_config is None or not is_scheduler_paged_kv_mode(
            getattr(od_config, "diffusion_kv_mode", DiffusionKVCacheMode.DENSE_LEGACY)
        ):
            return
        unique_request_ids = list(dict.fromkeys(request_ids))
        if unique_request_ids:
            scheduler = getattr(self, "scheduler", None)
            target_builder = getattr(scheduler, "get_diffusion_kv_cleanup_targets", None)
            cleanup_targets = target_builder(unique_request_ids) if target_builder is not None else unique_request_ids
            try:
                if cleanup_targets:
                    self._drain_pending_batches()
                    self.executor.remove_diffusion_kv_requests(cleanup_targets)
            except Exception as exc:
                self._fail_engine(exc)
                raise

    def _prepare_kv_for_forward(self, sched_output: DiffusionSchedulerOutput) -> None:
        if (
            getattr(sched_output, "kv_connector_metadata", None) is None
            and getattr(sched_output, "kv_prefetch_connector_metadata", None) is None
            and not getattr(sched_output, "kv_required_request_ids", None)
            and not getattr(sched_output, "kv_poll_only", False)
        ):
            return
        try:
            self._drain_pending_batches()
            output = self.executor.prepare_kv_for_forward(sched_output)
            assert output is not None
            self.scheduler.update_kv_connector_output(output)
            if not self.abort_queue.empty():
                self._process_aborts_queue()
            required_ids = sched_output.kv_required_request_ids
            if required_ids is None:
                required_ids = sched_output.kv_transfer_request_ids
            incomplete = required_ids - (output.finished_recving or set())
            sched_output.finished_req_ids.update(self.scheduler.fail_incomplete_kv_loads(incomplete))
            # Timed-out/cancelled requests must never reach model execution.
            terminal = {
                rid
                for rid in sched_output.scheduled_request_ids
                if (state := self.scheduler.get_request_state(rid)) is not None and state.is_finished()
            }
            if terminal:
                sched_output.finished_req_ids.update(terminal)
                sched_output.scheduled_new_reqs = [
                    req for req in sched_output.scheduled_new_reqs if req.request_id not in terminal
                ]
                sched_output.scheduled_cached_reqs.request_ids = [
                    rid for rid in sched_output.scheduled_cached_reqs.request_ids if rid not in terminal
                ]
                # is_empty / started-output handling may have already cached it.
                sched_output.__dict__.pop("scheduled_request_ids", None)
            drained = self.scheduler.completed_kv_drains()
            if drained:
                self._remove_diffusion_kv_requests(drained)
                self.scheduler.release_kv_drains(drained)
        except Exception as exc:
            self._fail_engine(exc)
            raise

    def _poll_native_kv(
        self,
        *,
        drain_request_ids: list[str] | None = None,
        drain_all: bool = False,
    ) -> None:
        poll = getattr(self.scheduler, "native_kv_poll_output", None)
        if poll is None:
            return
        output = poll(drain_all=True) if drain_all else poll(drain_request_ids=drain_request_ids)
        if output is not None:
            self._prepare_kv_for_forward(output)

    def _uni_executor_unavailable(self) -> bool:
        return isinstance(getattr(self, "executor", None), UniProcDiffusionExecutor) and self.executor.is_dead

    def _closed_error(self) -> Exception:
        if getattr(self, "_failed", False):
            return EngineDeadError()
        return RuntimeError("DiffusionEngine is closed.")

    @cached_property
    def _terminal_streams(self) -> weakref.WeakSet[asyncio.Queue[DiffusionOutput]]:
        """Keep a terminal claim while any producer still holds the original queue."""
        return weakref.WeakSet()

    def _claim_pending_stream_items_locked(self) -> list[tuple[str, asyncio.Queue[DiffusionOutput]]]:
        items = [
            (request_id, stream)
            for request_id, stream in self._out_streams.items()
            if stream not in self._terminal_streams
        ]
        self._terminal_streams.update(stream for _, stream in items)
        return items

    def _claim_pending_streams_locked(self) -> list[asyncio.Queue[DiffusionOutput]]:
        return [stream for _, stream in self._claim_pending_stream_items_locked()]

    def _fail_engine(self, exc: Exception, *, failed_outputs: dict[str, DiffusionOutput] | None = None) -> None:
        """Stop the engine, preserving the executing requests' own terminal errors."""
        with self._cv:
            if getattr(self, "_shutdown_complete", False) or getattr(self, "_shutting_down", False):
                return
            if failed_outputs is not None and getattr(self, "_close_waiting", False):
                return
            self._failed = True
            # Mark shutdown before invoking any component callbacks.  A
            # failing shutdown can re-enter this method from another error
            # path, and repeating executor.shutdown() is unsafe.
            self._shutting_down = True
            self._closed = True
            if self._request_cancellations is not None:
                self._request_cancellations.cancel_all()
            if self.stop_event is not None:
                self.stop_event.set()
            self._cancel_request_chunk_states_locked()
            if self._streaming_playback is not None:
                self._streaming_playback.clear()
            while not self.abort_queue.empty():
                self.abort_queue.get_nowait()
            streams = self._claim_pending_stream_items_locked()
            self._cv.notify_all()

        logger.error("Diffusion engine failed; stopping workers before releasing KV pages", exc_info=exc)
        for request_id, stream in streams:
            output = failed_outputs.get(request_id) if failed_outputs is not None else None
            self._put_queue_output(stream, output if output is not None else DiffusionOutput.from_exception(exc))
        self._fail_pending_batches(exc)
        self._fail_pending_rpcs(exc)
        # If Worker shutdown fails, retain the Scheduler reservations. A
        # remote producer may still be writing into those allocations.
        if self._pipeline_async_enabled:
            self.executor.mark_failed()
        self._shutdown_resources()

    def _shutdown_resources(self) -> None:
        """Only release scheduler reservations once workers have stopped writing."""
        if not self._executor_stopped:
            self._shutting_down = True
            self.executor.shutdown()
            if getattr(self.executor, "has_pending_shutdown", False) is True:
                return
            self._executor_stopped = True
        try:
            self.scheduler.close()
        finally:
            # Workers are down, so readers cannot attach or use the signals.
            # Release them even if scheduler cleanup itself fails.
            if self._request_cancellations is not None:
                self._request_cancellations.close()
        self._shutdown_complete = True

    def _flush_pipeline_cleanup(self) -> None:
        """Release retired IDs only after all submitted steps and worker cleanup finish."""
        pending = self._pending_pipeline_cleanup_ids
        if not pending:
            return
        self._cleanup_stepwise_requests(pending)
        self._remove_diffusion_kv_requests(pending)
        with self._cv:
            for request_id in pending:
                self.scheduler.pop_request_state(request_id)
                if self._request_cancellations is not None:
                    self._request_cancellations.finish(request_id)
            pending.clear()

    def _prepare_terminal_cleanup(self, cleanup_ids: set[str]) -> None:
        if self._pipeline_async_enabled:
            with self._cv:
                self._pending_pipeline_cleanup_ids.update(cleanup_ids)
        else:
            self._cleanup_stepwise_requests(cleanup_ids)
            self._remove_diffusion_kv_requests(cleanup_ids)

    def _cleanup_stepwise_requests(self, request_ids: Iterable[str]) -> None:
        finished = set(request_ids)
        if not finished or self.execution_mode != DiffusionExecutionMode.STEP_BATCH:
            return
        # Reuse the scheduler cleanup path on every rank, without a new forward.
        try:
            self._drain_pending_batches()
            rpc_kwargs: dict[str, Any] = {
                "args": (
                    DiffusionSchedulerOutput(
                        step_id=0,
                        scheduled_new_reqs=[],
                        scheduled_cached_reqs=CachedRequestData.make_empty(),
                        finished_req_ids=finished,
                        num_running_reqs=0,
                        num_waiting_reqs=0,
                    ),
                ),
            }
            if self._pipeline_async_enabled:
                rpc_kwargs["timeout"] = self._pipeline_step_timeout_s
            else:
                rpc_kwargs["unique_reply_rank"] = 0
                rpc_kwargs["exec_all_ranks"] = True
            self.executor.collective_rpc("execute_stepwise", **rpc_kwargs)
        except Exception as exc:
            self._fail_engine(exc)
            raise

    def _emit_finished_outputs(
        self,
        finished_ids: set[str],
        runner_output: BaseRunnerOutput | None = None,
        missing_result_error: str = "Diffusion execution finished without a final output",
        worker_cleaned_ids: set[str] | None = None,
    ) -> None:
        self._prepare_terminal_cleanup(finished_ids - (worker_cleaned_ids or set()))
        for rid in finished_ids:
            if runner_output is not None:
                _output = runner_output.get_request_output(rid)
            else:
                _output = None
            self._emit_finished_request(rid, _output, missing_result_error)
        if self._pipeline_async_enabled and not self._pending_batches:
            self._flush_pipeline_cleanup()

    def _emit_finished_request(
        self,
        request_id: str,
        runner_output: RunnerOutput | None,
        missing_result_error: str,
    ) -> None:
        # Capture the old stream before finalization permits ID reuse. Only
        # the busy loop removes request state, so it cannot change in between.
        with self._cv:
            stream = self._out_streams.get(request_id)
            # Detach output state before finalization permits request-id reuse.
            # Waiting on final packing must never pop a newly admitted stream.
            chunk_state = self._request_chunk_states.pop(request_id, None)
        finished = self._finalize_finished_request(request_id, runner_output, missing_result_error)
        out = self._finish_request_stream(chunk_state, finished)
        if out is None:
            return
        self._put_stream_output(stream, out)

    def _emit_outputs(
        self,
        finished_ids: set[str],
        scheduled_request_ids: list[str],
        runner_output: BaseRunnerOutput,
        *,
        worker_execution_completed: bool = False,
    ) -> None:
        """Emit output chunks for every request through the unified output stream."""
        finished_ids = set(finished_ids)
        worker_cleaned_ids = (
            {
                request_id
                for request_id in finished_ids.intersection(scheduled_request_ids)
                if (output := runner_output.get_request_output(request_id)) is not None and output.finished
            }
            if worker_execution_completed
            else set()
        )
        if self.execution_mode != DiffusionExecutionMode.STEP_BATCH:
            self._emit_finished_outputs(
                finished_ids,
                runner_output,
                worker_cleaned_ids=worker_cleaned_ids,
            )
            return

        self._prepare_terminal_cleanup(finished_ids - worker_cleaned_ids)

        delivered_finished_req_ids: set[str] = set()

        # finished_ids may have some requests that are not scheduler in this round.
        # First handle this-round requests.
        for request_id in scheduled_request_ids:
            req_output = runner_output.get_request_output(request_id)
            playback = (self._streaming_playback or {}).get(request_id)
            if playback is not None and req_output is not None and req_output.result is not None:
                result = req_output.result
                if not result.error and not result.aborted:
                    output_bytes = result.output_nbytes()
                    violation = None
                    if output_bytes > playback.max_output_bytes:
                        violation = "Decoded streaming output exceeds streaming_max_output_bytes"
                    elif req_output.streaming_next_media_duration > playback.buffer_seconds:
                        violation = "streaming_buffer_seconds must fit a complete media chunk"
                    if violation is not None:
                        self.scheduler.finish_requests(request_id, DiffusionRequestStatus.FINISHED_ERROR)
                        self._prepare_terminal_cleanup({request_id})
                        req_output.result = DiffusionOutput(error=violation)
                        finished_ids.add(request_id)
                    else:
                        with self._cv:
                            playback.generated_seconds += req_output.streaming_media_duration
                            playback.next_media_duration = req_output.streaming_next_media_duration
                            if req_output.streaming_media_duration > 0 and playback.boundary_at is not None:
                                playback.next_ready_at = playback.boundary_at + req_output.streaming_media_duration
                                playback.pending_boundary = True
                            playback.outstanding_chunk = result.chunk_index
                            playback.retained_bytes = output_bytes
                            playback.finished = request_id in finished_ids
                            result.streaming_metrics = {
                                "lead_seconds": playback.generated_seconds - playback.played_seconds,
                                "wait_seconds": playback.wait_seconds,
                                "retained_bytes": output_bytes,
                            }
            if request_id in finished_ids:
                # This entire request is finished (this is the last chunk)
                self._emit_finished_request(
                    request_id,
                    req_output,
                    missing_result_error="Diffusion step execution finished without a final output.",
                )
                delivered_finished_req_ids.add(request_id)
            elif req_output is not None and req_output.result is not None:
                # This is a non-terminal chunk. It is not in scheduler's
                # finished_ids, but it still belongs on the request stream.
                self._put_output(request_id, req_output.result)

        # Then handle other requests that are finished in this round.
        for request_id in finished_ids - delivered_finished_req_ids:
            self._emit_finished_request(
                request_id,
                None,
                missing_result_error="Diffusion step request finished without execution output.",
            )

    def _has_output_stream(self, request_id: str) -> bool:
        with self._cv:
            return request_id in self._out_streams

    @staticmethod
    def resolve_engine_class(config: OmniDiffusionConfig) -> type[DiffusionEngine]:
        """Resolve the engine class selected by ``config.engine_backend``.

        Mirrors ``DiffusionExecutor.get_class``: accepts ``"default"``, a
        ``DiffusionEngine`` subclass, or an import-path string (e.g. a deploy
        config's ``engine_backend``). Kept separate from :meth:`make_engine` so the
        selection is testable without constructing an engine (which runs a dummy forward).

        Args:
            config: The configuration for the diffusion engine.

        Returns:
            The ``DiffusionEngine`` (sub)class to instantiate.
        """
        return DiffusionEngine._resolve_engine_backend(getattr(config, "engine_backend", "default"))

    @staticmethod
    def _resolve_engine_backend(backend: str | type | None) -> type[DiffusionEngine]:
        backend = backend or "default"
        if isinstance(backend, type):
            if not issubclass(backend, DiffusionEngine):
                raise TypeError(f"engine_backend must be a DiffusionEngine subclass. Got {backend}.")
            return backend
        if backend == "default":
            return DiffusionEngine
        if isinstance(backend, str):
            try:
                engine_class = resolve_obj_by_qualname(backend)
            except (ImportError, ValueError) as e:
                raise ValueError(
                    f"Failed to load engine_backend '{backend}'. Ensure it is a valid python path. Error: {e}"
                ) from e
            if not issubclass(engine_class, DiffusionEngine):
                raise TypeError(f"engine_backend must resolve to a DiffusionEngine subclass. Got {engine_class}.")
            return engine_class
        raise ValueError(f"Unknown engine_backend: {backend!r}")

    @staticmethod
    def resolve_model_runner_class(
        *, engine_backend: str | type | None, diffusion_model_runner_cls: str | None
    ) -> type[DiffusionModelRunner]:
        """Select the runner from the explicit override, engine default, or platform."""
        from vllm_omni.platforms import current_omni_platform

        # Guard against non-string values such as unconfigured test mocks.
        if isinstance(diffusion_model_runner_cls, str) and diffusion_model_runner_cls:
            return resolve_obj_by_qualname(diffusion_model_runner_cls)

        try:
            engine_class = DiffusionEngine._resolve_engine_backend(engine_backend)
        except (ImportError, AttributeError, TypeError, ValueError):
            logger.warning("engine_backend resolution failed; using platform diffusion runner", exc_info=True)
        else:
            engine_runner = engine_class.default_diffusion_model_runner_cls
            if isinstance(engine_runner, str) and engine_runner:
                return resolve_obj_by_qualname(engine_runner)

        return resolve_obj_by_qualname(current_omni_platform.get_diffusion_model_runner_cls())

    @staticmethod
    def make_engine(
        config: OmniDiffusionConfig,
        scheduler: BaseScheduler | None = None,
    ) -> DiffusionEngine:
        """Factory method to create the engine selected by ``config.engine_backend``.

        Args:
            config: The configuration for the diffusion engine.
            scheduler: Optional scheduler override. When omitted, the selected
                engine chooses the scheduler from its execution mode.

        Returns:
            An instance of the resolved ``DiffusionEngine`` (sub)class.
        """
        engine_class = DiffusionEngine.resolve_engine_class(config)
        engine = engine_class(config, scheduler=scheduler)
        engine.run_startup_warmup()
        return engine

    def _prefix_cache_enabled(self) -> bool:
        config = getattr(self, "od_config", None)
        return getattr(config, "diffusion_kv_mode", None) is DiffusionKVCacheMode.PAGED_SCHEDULER and bool(
            getattr(config, "enable_prefix_caching", False)
        )

    def _prepare_request_for_admission(self, request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        """Run model-owned preprocessing once, before entering Engine locks."""

        self._validate_pre_tokenized_prompt(request)
        pre_process_func = getattr(self, "pre_process_func", None)
        if pre_process_func is not None:
            request = pre_process_func(request)
        from vllm_omni.diffusion.mixfusion.setup import prepare_mixfusion_admission

        prepare_mixfusion_admission(self, request)
        self._validate_diffusion_kv_profile_limits(request)
        # Gate cache-input preparation itself: disabled caching must not inspect
        # tensors / RNG state or copy token IDs just to discard their hashes.
        # Both dependency hashing and preprocessing stay outside Engine locks.
        prefix_cache_func = getattr(self, "prefix_cache_func", None)
        if self._prefix_cache_enabled() and prefix_cache_func is not None and request.diffusion_kv_requests:
            prefix_cache_func(request)
        return request

    def _validate_pre_tokenized_prompt(self, request: OmniDiffusionRequest) -> None:
        """Reject caller-tokenized ids that this pipeline would silently ignore (#7855).

        Only pipelines declaring ``supports_pre_tokenized_prompt_ids = True``
        read ``OmniCustomPrompt.prompt_ids``; everywhere else the request would
        be accepted and generate from an empty or text-only condition. Failing
        at admission turns that silent success into an HTTP 400. ``None`` means
        the capability is unknown (undeclared custom pipeline) and is not checked.
        """

        supported = getattr(self, "_supports_pre_tokenized_prompt_ids", None)
        if supported is None or supported:
            return
        populated = pre_tokenized_prompt_keys(request.prompt)
        if populated:
            model_name = getattr(self.od_config, "model_class_name", None) or "This diffusion pipeline"
            raise OmniClientError(
                f"{model_name} does not support pre-tokenized prompt ids; "
                f"request {request.request_id!r} sets {', '.join(populated)}. "
                "Pass text through `prompt`, or use a pipeline that declares "
                "supports_pre_tokenized_prompt_ids = True."
            )

    def _validate_diffusion_kv_profile_limits(self, request: OmniDiffusionRequest) -> None:
        """Keep admitted paged-KV requests within the profiled activation shape."""

        profile_limits = getattr(self, "_diffusion_kv_profile_limits", None)
        if profile_limits is None:
            return
        kv_requests = request.diffusion_kv_requests
        if not kv_requests:
            return

        request_limits = (
            len(kv_requests),
            max(kv_request.seq_len for kv_request in kv_requests),
            max(kv_request.target_len for kv_request in kv_requests),
        )
        if any(actual > profiled for actual, profiled in zip(request_limits, profile_limits, strict=True)):
            request_sequences, request_seq_len, request_target_len = request_limits
            profile_sequences, profile_seq_len, profile_target_len = profile_limits
            raise ValueError(
                f"Diffusion KV request {request.request_id!r} exceeds the startup memory-profile envelope: "
                f"sequences={request_sequences} (profiled={profile_sequences}), "
                f"max_seq_len={request_seq_len} (profiled={profile_seq_len}), "
                f"max_target_len={request_target_len} (profiled={profile_target_len}). "
                "Reduce the request shape or extend the model's paged-KV profile recipe."
            )

    def _add_prepared_request(self, request: OmniDiffusionRequest) -> str:
        """Admit a request whose model-owned preprocessing is complete."""

        buffer_seconds = getattr(request.sampling_params, "streaming_buffer_seconds", None)
        if buffer_seconds is not None:
            if (
                not self.od_config.streaming_output
                or self.execution_mode != DiffusionExecutionMode.STEP_BATCH
                or self.od_config.max_num_seqs != 1
                or not request.use_step_execution
            ):
                raise ValueError("playback feedback requires step execution, streaming_output=True and max_num_seqs=1")
        with self._cv:
            if self._closed:
                raise self._closed_error()
            # Check before scheduler admission so a refused stream cannot leave a
            # scheduler-only request behind.
            self._ensure_request_stream_admitable(request.request_id)
            queue: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
            if self._request_cancellations is not None:
                request.cancellation_signal = self._request_cancellations.create(request.request_id)
            try:
                request_id = self.scheduler.add_request(request)
            except BaseException:
                if self._request_cancellations is not None:
                    self._request_cancellations.finish(request.request_id)
                    request.cancellation_signal = None
                raise
            if buffer_seconds is not None:
                assert self._streaming_playback is not None
                self._streaming_playback[request_id] = _StreamingPlayback(
                    buffer_seconds,
                    max_output_bytes=request.sampling_params.streaming_max_output_bytes,
                    idle_timeout_s=request.sampling_params.streaming_idle_timeout_s,
                    output_ack=request.sampling_params.streaming_output_ack,
                )
            self._out_streams[request_id] = queue
            self._init_request_stream(request, request_id)
            self._cv.notify_all()

        return request_id

    def add_request(self, request: OmniDiffusionRequest) -> str:
        request = self._prepare_request_for_admission(request)
        return self._add_prepared_request(request)

    def get_output_stream(self, request_id: str) -> AsyncGenerator[DiffusionOutput, None]:
        """Bind a closable stream to the currently registered request queue."""
        with self._cv:
            queue = self._out_streams.get(request_id)
        if queue is None:
            raise RuntimeError(f"Request {request_id} not found in output queue.")
        return _ClosingOutputStream(
            self._iterate_output_stream(request_id, queue),
            lambda: self._release_output_stream(request_id, queue),
        )

    async def _iterate_output_stream(
        self, request_id: str, queue: asyncio.Queue[DiffusionOutput]
    ) -> AsyncGenerator[DiffusionOutput, None]:
        finished = False
        try:
            while True:
                output: DiffusionOutput = await queue.get()
                async_output_id = output.async_output_id
                if async_output_id is not None:
                    with self._cv:
                        saved_futures = self._shutdown_output_futures.get(queue, {})
                        fut = saved_futures.pop(async_output_id, None)
                        if not saved_futures:
                            self._shutdown_output_futures.pop(queue, None)
                        if fut is None:
                            fut = self.executor.wait_output_ready(async_output_id)
                        # The consumer now owns this future. Shutdown must not
                        # claim it again after the executor retires delivery.
                        pending_ids = self._unclaimed_async_outputs.get(queue)
                        if pending_ids is not None:
                            pending_ids.discard(async_output_id)
                            if not pending_ids:
                                self._unclaimed_async_outputs.pop(queue, None)
                    timeout = _async_output_timeout()
                    output_ready_wait_start_time = time.perf_counter()
                    try:
                        output = await asyncio.wait_for(asyncio.wrap_future(fut), timeout=timeout)
                        output.output_ready_wait_time = time.perf_counter() - output_ready_wait_start_time
                    except asyncio.CancelledError:
                        # Delivery already retires completed futures; dropping
                        # them again would create an orphaned executor waiter.
                        if not fut.done():
                            self.executor.drop_output(async_output_id)
                        raise
                    except (TimeoutError, asyncio.TimeoutError):
                        if not fut.done():
                            self.executor.drop_output(async_output_id)
                        describe = getattr(self.executor, "describe_pending_state", None)
                        logger.error(
                            "Timed out after %.1fs waiting for async output; set %s to a larger value "
                            "to allow slower steps. Executor state: %s",
                            timeout,
                            _ASYNC_OUTPUT_TIMEOUT_ENV,
                            describe(async_output_id) if describe else "unavailable",
                        )
                        raise
                output._wait_device_ready()
                finished = output.finished
                yield output
                with self._cv:
                    playback = (self._streaming_playback or {}).get(request_id)
                    auto_release = playback is not None and not playback.output_ack
                if auto_release and output.streaming_metrics:
                    self.release_streaming_output(request_id, output.chunk_index)
                chunk_state = self._request_chunk_states.get(request_id)
                if (
                    chunk_state is not None
                    and not chunk_state.output_ack
                    and not output.finished
                    and not output.request_started
                    and output.async_output_id is not None
                ):
                    self.release_streaming_output(request_id, output.chunk_index)
                if output.finished:
                    break
        except Exception as e:
            logger.error(f"Wait for response failed: {e}")
            raise
        finally:
            self._release_output_stream(request_id, queue)
            if not finished:
                self.abort(request_id)

    def _release_output_stream(self, request_id: str, queue: asyncio.Queue[DiffusionOutput]) -> None:
        with self._cv:
            self._terminal_streams.add(queue)
            if self._out_streams.get(request_id) is queue:
                self._out_streams.pop(request_id, None)
            abandoned_ids = self._unclaimed_async_outputs.pop(queue, set())
            self._shutdown_output_futures.pop(queue, None)
        for async_output_id in abandoned_ids:
            self.executor.drop_output(async_output_id)

    def async_add_req_and_stream_response(self, request: OmniDiffusionRequest) -> AsyncGenerator[DiffusionOutput, None]:
        request_id = self.add_request(request)
        return self.get_output_stream(request_id)

    async def async_add_req_and_wait_for_response(self, request: OmniDiffusionRequest) -> DiffusionOutput:
        """Deprecated compatibility wrapper over ``async_add_req_and_stream_response()``.

        Use ``async_add_req_and_stream_response()`` for new callers. This
        method drains the unified output stream and returns only the final
        ``DiffusionOutput``, matching the historical non-streaming behavior.
        """
        logger.warning_once(
            "DiffusionEngine.async_add_req_and_wait_for_response() is deprecated; "
            "use async_add_req_and_stream_response() and consume the final output instead."
        )
        final_output: DiffusionOutput | None = None
        async for output in self.async_add_req_and_stream_response(request):
            final_output = output
        if final_output is None:
            raise RuntimeError("Diffusion execution completed without an output.")
        return final_output

    def add_req_and_wait_for_response(self, request: OmniDiffusionRequest) -> DiffusionOutput:
        request = self._prepare_request_for_admission(request)
        with self._rpc_lock:
            if self._closed:
                raise self._closed_error()
            target_request_id = self.scheduler.add_request(request)

            # keep scheduling and executing until the target request is finished
            while True:
                self._process_aborts_queue()
                try:
                    sched_output = self.scheduler.schedule()
                except Exception as exc:
                    self._fail_engine(exc)
                    raise
                if sched_output.is_empty:
                    state = self.scheduler.get_request_state(target_request_id)
                    if target_request_id in sched_output.finished_req_ids and state is not None and state.is_finished():
                        if not self._uni_executor_unavailable():
                            self._remove_diffusion_kv_requests([target_request_id])
                        return self._finalize_finished_request(target_request_id)
                    if not self.scheduler.has_requests():
                        raise RuntimeError("Diffusion scheduler has no runnable requests.")
                    continue

                # NOTE: add_req_and_wait_for_response() is synchronous, will be only called
                # within _dummy_run, only one request will be scheduled
                request_id = target_request_id
                try:
                    self._prepare_kv_for_forward(sched_output)
                    runner_output: BaseRunnerOutput = (
                        self.execute_fn(sched_output)
                        if sched_output.scheduled_request_ids
                        else BatchRunnerOutput.from_list([])
                    )
                    if not self._uni_executor_unavailable():
                        self._poll_native_kv()
                except EngineDeadError:
                    raise
                except Exception as exc:
                    if self._closed:
                        raise
                    logger.error("Execution failed for diffusion request %s", request_id, exc_info=True)
                    runner_output = RunnerOutput(
                        request_id=request_id,
                        step_index=None,
                        finished=True,
                        result=DiffusionOutput.from_exception(exc),
                    )

                self._process_aborts_queue()

                finished_req_ids = self.scheduler.update_from_output(sched_output, runner_output)

                # sync func should receive one result
                if (
                    sched_output.scheduled_request_ids
                    and isinstance(runner_output, BatchRunnerOutput)
                    and len(runner_output) != 1
                ):
                    raise ValueError("Sync func should receive one result at one time")
                if target_request_id in finished_req_ids:
                    if not self._uni_executor_unavailable():
                        self._remove_diffusion_kv_requests([target_request_id])
                    req_output = runner_output.get_request_output(target_request_id)
                    output = self._finalize_finished_request(
                        target_request_id,
                        runner_output=req_output,
                        missing_result_error="Diffusion execution finished without a final output.",
                    )
                    if output.async_output_id:
                        fut = self.executor.wait_output_ready(output.async_output_id)
                        output = fut.result(timeout=_async_output_timeout())
                    return output

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ) -> None:
        """Start or stop profiling on all diffusion workers.

        Args:
            is_start: True to start profiling, False to stop.
            profile_prefix: Optional prefix for trace filename.
            delay_iterations: Per-session worker steps before profiling starts.
            max_iterations: Per-session limit on profiled worker steps.
            profiler_kwargs: Per-session profiler constructor overrides.
        """
        if is_start:
            if profile_prefix is None:
                profile_prefix = f"diffusion_{int(time.time())}"
            logger.info(f"Starting diffusion profiling with prefix: {profile_prefix}")
        else:
            logger.info("Stopping diffusion profiling...")

        try:
            kwargs: dict[str, Any] = {}
            if delay_iterations is not None:
                kwargs["delay_iterations"] = delay_iterations
            if max_iterations is not None:
                kwargs["max_iterations"] = max_iterations
            if profiler_kwargs is not None:
                kwargs["profiler_kwargs"] = profiler_kwargs
            if kwargs:
                self.collective_rpc(method="profile", args=(is_start, profile_prefix), kwargs=kwargs)
            else:
                self.collective_rpc(method="profile", args=(is_start, profile_prefix))
        except Exception as e:
            action = "start" if is_start else "stop"
            logger.error(f"Failed to {action} profiling on workers", exc_info=True)
            if is_start:
                raise RuntimeError(f"Could not {action} profiler: {e}") from e

    def run_startup_warmup(self) -> None:
        try:
            ran_warmup = self._dummy_run()
            additional_config = getattr(self.od_config, "additional_config", None) or {}
            graph_profiles = additional_config.get("diffusion_graph_warmup_profiles")
            if graph_profiles is not None:
                self._warmup_denoise_graph_profiles(graph_profiles)
                ran_warmup = True

            profiles = additional_config.get("helios_vae_warmup_profiles")
            if profiles is not None and not (
                isinstance(profiles, Sequence) and not isinstance(profiles, (str, bytes, Mapping)) and not profiles
            ):
                self.collective_rpc(method="run_helios_vae_warmup")
                ran_warmup = True

            if ran_warmup:
                self.collective_rpc(method="synchronize_device")
        except Exception:
            logger.exception("Diffusion startup warmup failed")
            self.close()
            raise

    @staticmethod
    def _validate_denoise_graph_profiles(
        od_config: OmniDiffusionConfig, profiles: object
    ) -> list[tuple[int, int, str]]:
        """Return ``(height, width, prompt)`` per startup graph profile, or raise ``ValueError``."""
        if not od_config.diffusion_use_graph or od_config.enforce_eager:
            raise ValueError("diffusion_graph_warmup_profiles requires diffusion_use_graph and non-eager execution")
        if od_config.diffusion_graph_release_after_denoise:
            raise ValueError("diffusion_graph_warmup_profiles cannot retain graphs when release_after_denoise is set")
        if not pipeline_supports(od_config, "supports_graph_warmup_profiles"):
            raise ValueError("The selected pipeline does not support diffusion graph warmup profiles")
        if not isinstance(profiles, list) or not 1 <= len(profiles) <= 2:
            raise ValueError("diffusion_graph_warmup_profiles must contain one or two profiles")
        validated = []
        for profile in profiles:
            if not isinstance(profile, dict) or set(profile) - {"height", "width", "prompt"}:
                raise ValueError("Each graph warmup profile accepts only height, width, and prompt")
            height, width = profile.get("height"), profile.get("width")
            prompt = profile.get("prompt", "a photo")
            if (
                not isinstance(height, int)
                or isinstance(height, bool)
                or height <= 0
                or not isinstance(width, int)
                or isinstance(width, bool)
                or width <= 0
                or not isinstance(prompt, str)
            ):
                raise ValueError("Graph warmup requires positive integer height/width and a string prompt")
            validated.append((height, width, prompt))
        return validated

    def _warmup_denoise_graph_profiles(self, profiles: object) -> None:
        """Run representative text-only requests before serving to capture graphs."""
        validated = self._validate_denoise_graph_profiles(self.od_config, profiles)
        for index, (height, width, prompt) in enumerate(validated):
            request = OmniDiffusionRequest(
                prompt=OmniTextPrompt(prompt=prompt),
                request_id=f"{DUMMY_DIFFUSION_REQUEST_ID}/graph-warmup-{index}",
                sampling_params=OmniDiffusionSamplingParams(
                    height=height,
                    width=width,
                    num_inference_steps=2,
                    seed=0,
                ),
            )
            logger.info("Warming denoise graph profile %d: %dx%d", index, height, width)
            output = self.add_req_and_wait_for_response(request)
            if output.error:
                raise RuntimeError(f"Denoise graph warmup failed: {output.error}")
            statuses = self.collective_rpc(method="get_denoise_graph_warmup_status")
            if not statuses or not all(statuses):
                raise RuntimeError(f"Denoise graph warmup did not leave a graph on every rank: {statuses}")

    def _make_dummy_request(
        self,
        *,
        height: int,
        width: int,
        guidance_scale: float,
        num_image_inputs: int = 1,
        num_inference_steps: int = 1,
        num_frames: int | None = None,
    ) -> OmniDiffusionRequest | None:
        """Build a startup request; explicit frame counts bypass the warmup policy."""
        prompt = OmniTextPrompt(prompt="dummy run")
        model_class_name = self.od_config.model_class_name
        if model_class_name is None:
            raise RuntimeError("Dummy request requires a resolved model_class_name")
        supports_image_input, supports_audio_input = supports_multimodal_input(self.od_config)
        if supports_image_input:
            color_format = image_color_format(model_class_name)
            images = [PIL.Image.new(color_format, (width, height)) for _ in range(num_image_inputs)]
            prompt.setdefault("multi_modal_data", {})["image"] = images[0] if len(images) == 1 else images

        if supports_audio_input:
            audio_sr = 16000
            prompt.setdefault("multi_modal_data", {})["audio"] = np.random.randn(audio_sr * 2).astype(np.float32)

        if num_frames is None:
            num_frames = get_dummy_run_num_frames(model_class_name, supports_audio_input)
        if num_frames <= 0:
            return None
        return OmniDiffusionRequest(
            prompt=prompt,
            request_id=DUMMY_DIFFUSION_REQUEST_ID,
            sampling_params=OmniDiffusionSamplingParams(
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                num_frames=num_frames,
                guidance_scale=guidance_scale,
                num_outputs_per_prompt=1,
                extra_args={"cfg_text_scale": 1.0, "cfg_img_scale": 1.0},
                # Warm up the base attention only. Service step ranges are sized for real requests, not for the
                # fixed short warm-up sequence, and a service sigma window that covers the first step's sigma
                # would select its profile on the warm-up step.
                attention_schedule=(),
                attention_sigma_schedule=(),
            ),
        )

    def _prepare_diffusion_kv_profile_requests(self) -> list[OmniDiffusionRequest] | None:
        """Prepare the per-rank request batch used to profile paged-KV headroom.

        The profile executes directly on each Worker before the Scheduler and
        its KV manager exist. It uses the maximum number of requests that one
        rank can execute together. DLO+DP is the exception because each rank
        executes one request from the collective wave.

        Hunyuan is currently the only model integrated with
        ``paged_scheduler``. The stage's configured default resolution (or
        1024x1024 when absent), enabled CFG, and the maximum advertised
        reference-image count exercise its first-step activation peak.
        Admission compares each preprocessed request's CFG count and tokenized
        sequence/target shape with the resulting per-request profile envelope.
        Future paged model integrations must extend this recipe for their
        serving limits (for example, video frame count) rather than reusing it
        silently.
        """

        if (
            getattr(self.od_config, "diffusion_kv_mode", DiffusionKVCacheMode.DENSE_LEGACY)
            is not DiffusionKVCacheMode.PAGED_SCHEDULER
        ):
            return None
        model_class_name = self.od_config.model_class_name
        if model_class_name is None:
            raise RuntimeError("Diffusion KV profiling requires a resolved model_class_name")
        additional_config = getattr(self.od_config, "additional_config", {}) or {}
        profile_height = additional_config.get("diffusion_kv_profile_height", 1024)
        profile_width = additional_config.get("diffusion_kv_profile_width", 1024)
        request = self._make_dummy_request(
            height=profile_height,
            width=profile_width,
            guidance_scale=5.0,
            num_image_inputs=get_dummy_run_num_image_inputs(model_class_name),
            # Hunyuan skips generic warmup, but paged KV still needs its
            # prepared image request to measure the startup memory envelope.
            num_frames=1,
        )
        if request is None:
            raise RuntimeError("paged_scheduler requires a runnable Diffusion KV memory profile request")
        request = self._prepare_request_for_admission(request)
        kv_requests = request.diffusion_kv_requests
        if not kv_requests:
            raise RuntimeError("paged_scheduler profile preprocessing must produce Diffusion KV requests")
        self._diffusion_kv_profile_limits = (
            len(kv_requests),
            max(kv_request.seq_len for kv_request in kv_requests),
            max(kv_request.target_len for kv_request in kv_requests),
        )
        rank_local_dp_request_mode = (
            self.execution_mode is DiffusionExecutionMode.REQUEST_BATCH
            and uses_rank_local_dp_concurrency(self.od_config)
        )
        profile_batch_size = 1 if rank_local_dp_request_mode else _max_num_seqs(self.od_config)
        profile_requests: list[OmniDiffusionRequest] = []
        for index in range(profile_batch_size):
            profile_request = copy.copy(request)
            profile_request.request_id = f"{DUMMY_DIFFUSION_REQUEST_ID}/kv-profile-{index}"
            profile_request.sampling_params = copy.deepcopy(request.sampling_params)
            # Preprocessing owns request geometry and prepared model inputs,
            # but native KV requests remain Scheduler-only mutable state. The
            # profile bypasses Scheduler admission and must not send them to
            # the Worker.
            profile_request.diffusion_kv_requests = None
            profile_requests.append(profile_request)
        return profile_requests

    def warmup_attention_strategy(self, requests):
        """Warm every layout using representative requests before admitting traffic.

        Warmup covers the supplied request shapes and every reachable layout.
        Call while no other generation requests are being submitted.
        """
        self.collective_rpc(method="attention_strategy_warmup", args=(True,))
        try:
            for request in requests:
                output = self.add_req_and_wait_for_response(request)
                if output.error:
                    raise RuntimeError(f"Attention strategy warmup failed: {output.error}")
        finally:
            unavailable = self._uni_executor_unavailable()
            status = None if unavailable else self.collective_rpc(method="attention_strategy_warmup", args=(False,))
        if unavailable:
            raise EngineDeadError()
        logger.info("Attention strategy warmup evidence: %s", status)
        return status

    def _dummy_run(self) -> bool:
        """Run the generic warmup and report whether a request was submitted."""
        req = self._make_dummy_request(
            height=512,
            width=512,
            guidance_scale=0.0,
            # Dummy warmup must exercise at least one denoising iteration in
            # every execution mode. Some pipelines (for example BAGEL) perform
            # ``num_inference_steps - 1`` scheduler updates and reject an empty
            # one-step schedule.
            num_inference_steps=2,
        )
        if req is None:
            logger.info("Skipping dummy warmup run (num_frames=0)")
            return False
        logger.info("dummy run to warm up the model")
        if getattr(getattr(self.od_config, "diffusion_attention_config", None), "strategy", None) is not None:
            self.warmup_attention_strategy([req])
        else:
            output = self.add_req_and_wait_for_response(req)
            if output.error:
                raise RuntimeError(f"Dummy run failed: {output.error}")
        return True

    def _submit_rpc(
        self,
        method: str,
        timeout: float | None,
        args: tuple,
        kwargs: dict | None,
        unique_reply_rank: int | None,
    ) -> _RpcTask:
        assert isinstance(method, str), "Only string method names are supported for now"
        deadline = None if timeout is None else time.monotonic() + timeout
        task = _RpcTask(
            method=method,
            args=args,
            kwargs=kwargs,
            deadline=deadline,
            unique_reply_rank=unique_reply_rank,
        )
        with self._cv:
            # Feedback changes host-only state and must not wait behind a GPU
            # chunk, otherwise its RPC reply would hold up the control channel.
            if method == "update_streaming_playback":
                self.update_streaming_playback(*args, **(kwargs or {}))
                task.future.set_result(None)
                return task
            if method == "release_streaming_output":
                self.release_streaming_output(*args, **(kwargs or {}))
                task.future.set_result(None)
                return task
            if method == "track_streaming_interaction":
                task.future.set_result(self.track_streaming_interaction(*args, **(kwargs or {})))
                return task
            if self._closed:
                raise self._closed_error()
            if method == "submit_interaction":
                request_id = args[0] if args else (kwargs or {})["request_id"]
                task.interaction_state = self.scheduler.get_request_state(request_id)
                if task.interaction_state is None:
                    task.future.set_exception(ValueError(f"No active request state for interaction: {request_id!r}"))
                    return task
            if method == "pause_scheduler":
                self._check_pause_request(kwargs)
                self._scheduling_paused = True
            self._rpc_queue.put(task)
            self._cv.notify_all()
        return task

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
    ) -> Any:
        """Call a method on worker processes and get results immediately.

        The call is enqueued and executed by the engine's busy loop between
        scheduler steps, so it is naturally serialized against per-request
        execute_fn() invocations without any explicit mutual-exclusion lock.

        Args:
            method: The method name (str) to execute on workers
            timeout: Optional timeout in seconds
            args: Positional arguments for the method
            kwargs: Keyword arguments for the method
            unique_reply_rank: If set, only get reply from this rank

        Returns:
            Single result if unique_reply_rank is provided, otherwise list of results
        """
        assert isinstance(method, str), "Only string method names are supported for now"

        # If the busy loop hasn't started yet (e.g. during _dummy_run in
        # __init__, or before the first async request after construction),
        # there is no busy-loop thread to drain the RPC queue. Fall back to
        # calling the executor directly, but serialize concurrent callers
        # via self._cv's underlying lock so multiple threads in this window
        # cannot race on the shared broadcast_mq / result_mq transport.
        if not self._loop_started:
            with self._cv:
                # Re-check under the lock: the busy loop may have started
                # between the outer check and acquiring the lock, in which
                # case we should use the queued path for proper ordering.
                if not self._loop_started:
                    if method == "update_streaming_playback":
                        return self.update_streaming_playback(*args, **(kwargs or {}))
                    if method == "release_streaming_output":
                        return self.release_streaming_output(*args, **(kwargs or {}))
                    if method == "track_streaming_interaction":
                        return self.track_streaming_interaction(*args, **(kwargs or {}))
                    if self._closed:
                        raise self._closed_error()
                    if method in ("pause_scheduler", "resume_scheduler"):
                        return self._run_engine_control(method, timeout, kwargs)
                    return self.executor.collective_rpc(
                        method=method,
                        timeout=timeout,
                        args=args,
                        kwargs=kwargs,
                        unique_reply_rank=unique_reply_rank,
                    )

        task = self._submit_rpc(method, timeout, args, kwargs, unique_reply_rank)
        try:
            return task.future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            task.future.cancel()
            raise TimeoutError(f"RPC call to {method} timed out.") from exc

    async def async_collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
    ) -> Any:
        """Async variant of :meth:`collective_rpc` for event-loop callers.

        Enqueue a task keyed by a future and ``await`` the result without
        blocking the loop.
        """
        await self._check_and_start_background_loop()
        task = self._submit_rpc(method, timeout, args, kwargs, unique_reply_rank)
        aio_fut = asyncio.wrap_future(task.future)
        try:
            if timeout is None:
                return await aio_fut
            return await asyncio.wait_for(aio_fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            task.future.cancel()
            raise TimeoutError(f"RPC call to {method} timed out.") from exc

    def _put_queue_output(
        self,
        queue: asyncio.Queue[DiffusionOutput],
        output: DiffusionOutput,
    ) -> None:
        loop = self.main_loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(queue.put_nowait, output)
        else:
            queue.put_nowait(output)

    def _put_output(self, request_id: str, output: DiffusionOutput) -> None:
        with self._cv:
            queue = self._out_streams.get(request_id)
            self._put_stream_output(queue, output)

    def _put_stream_output(self, queue: asyncio.Queue[DiffusionOutput] | None, output: DiffusionOutput) -> None:
        """Track async output ownership for the captured request lifecycle."""
        async_output_id = output.async_output_id
        with self._cv:
            if queue is not None and queue not in self._terminal_streams:
                if output.finished:
                    self._terminal_streams.add(queue)
                if async_output_id is not None:
                    self._unclaimed_async_outputs.setdefault(queue, set()).add(async_output_id)
                self._put_queue_output(queue, output)
                return
        if async_output_id is not None:
            self.executor.drop_output(async_output_id)

    @property
    def shutdown_complete(self) -> bool:
        """Return whether executor and scheduler cleanup has finished."""
        return self._shutdown_complete

    def close(self) -> None:
        current = threading.current_thread()
        with self._cv:
            while self._close_owner is not None:
                if self._close_owner is current or self.worker_thread is current:
                    return
                self._cv.wait()
            if self._shutdown_complete:
                return
            self._close_owner = current
        try:
            self._close()
        finally:
            with self._cv:
                self._close_owner = None
                self._cv.notify_all()

    def _close(self) -> None:
        pending_streams: list[asyncio.Queue[DiffusionOutput]] = []
        abandoned_ids: set[str] = set()
        with self._cv:
            if not self._closed:
                self._closed = True
                if self._request_cancellations is not None:
                    self._request_cancellations.cancel_all()
                if self.stop_event is not None:
                    self.stop_event.set()
                pending_streams = self._claim_pending_streams_locked()
                live_streams = set(self._out_streams.values())
                self._out_streams.clear()
                if self._streaming_playback is not None:
                    self._streaming_playback.clear()
                self._cancel_request_chunk_states_locked()
                self._request_chunk_states.clear()
                # Registered streams retain ownership of queued outputs until
                # their consumers finish draining or close their generators.
                for stream in list(self._unclaimed_async_outputs):
                    if stream not in live_streams:
                        abandoned_ids.update(self._unclaimed_async_outputs.pop(stream))
                    else:
                        # Transfer cached results out of the executor before
                        # shutdown clears its cache. Pending futures receive
                        # the executor's shutdown error instead.
                        self._shutdown_output_futures[stream] = {
                            output_id: self.executor.wait_output_ready(output_id)
                            for output_id in self._unclaimed_async_outputs[stream]
                        }
                self._cv.notify_all()

        for async_output_id in abandoned_ids:
            self.executor.drop_output(async_output_id)

        closed_output = DiffusionOutput(error="DiffusionEngine is closed.")
        for stream in pending_streams:
            self._put_queue_output(stream, closed_output)

        # Interrupt remote inference before waiting for the thread blocked on Ray.
        if self.od_config.distributed_executor_backend == "ray" and not self._executor_stopped:
            self.executor.shutdown()
            self._executor_stopped = True

        worker_thread = self.worker_thread
        if worker_thread is not None:
            if worker_thread.is_alive():
                with self._cv:
                    self._close_waiting = True
                try:
                    worker_thread.join(timeout=10)
                finally:
                    with self._cv:
                        self._close_waiting = False
            still_alive = worker_thread.is_alive()
            waited_s = 10
            if still_alive and getattr(self, "_shutting_down", False):
                worker_thread.join(timeout=30.0)
                waited_s += 30
                still_alive = worker_thread.is_alive()
            if still_alive:
                # Keep cancellation names available: an in-flight worker may
                # not have attached its readers yet. A later close releases
                # them after execution and executor shutdown have completed.
                logger.warning(
                    "Worker thread did not terminate within %ds; scheduler and executor shutdown will be deferred.",
                    waited_s,
                )
                return
            else:
                self._loop_started = False
        else:
            self._loop_started = False

        if self._shutdown_complete:
            return

        if (
            not self._executor_stopped
            and not getattr(self, "_shutting_down", False)
            and not self._uni_executor_unavailable()
        ):
            self._poll_native_kv(drain_all=True)
        self._shutdown_resources()

    def abort(self, request_id: str | Iterable[str]) -> None:
        request_ids = [request_id] if isinstance(request_id, str) else list(request_id)

        with self._cv:
            if self._closed:
                return
            if self._request_cancellations is not None:
                # Do not queue this behind the full-forward executor call.
                # Scheduler state is still mutated only by the busy loop.
                self._request_cancellations.cancel(request_ids)
            for req_id in request_ids:
                self.abort_queue.put(req_id)
            self._cv.notify_all()

    def _process_aborts_queue(self) -> None:
        with self._cv:
            try:
                self._drain_abort_queue()
            except Exception as exc:
                self._fail_engine(exc)
                raise

    def _take_abort_ids_locked(self) -> list[str]:
        if self.abort_queue.empty():
            return []

        request_ids: list[str] = []
        while not self.abort_queue.empty():
            ids = self.abort_queue.get_nowait()
            request_ids.extend((ids,) if isinstance(ids, str) else ids)
        return list(dict.fromkeys(request_ids))

    def _defer_inflight_aborts_locked(self, request_ids: Iterable[str]) -> list[str]:
        request_ids_list = list(dict.fromkeys(request_ids))
        if not getattr(self, "_pipeline_async_enabled", False) or not request_ids_list:
            return request_ids_list

        in_flight_ids = {
            request_id for pending in self._pending_batches for request_id in pending.sched_output.scheduled_request_ids
        }
        deferred_ids = set(request_ids_list).intersection(in_flight_ids)
        if deferred_ids:
            self._deferred_pipeline_aborts.update(deferred_ids)
            self._cancel_request_chunk_states_locked(deferred_ids)
            if self._streaming_playback is not None:
                for request_id in deferred_ids:
                    self._streaming_playback.pop(request_id, None)
        return [request_id for request_id in request_ids_list if request_id not in deferred_ids]

    def _drain_abort_queue(self) -> None:
        request_ids = self._take_abort_ids_locked()
        if not request_ids:
            return
        self._abort_requests(request_ids)

    def _abort_requests(self, request_ids: str | Iterable[str]) -> None:
        request_ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
        request_ids = list(dict.fromkeys(request_ids))

        request_ids = self._defer_inflight_aborts_locked(request_ids)
        if not request_ids:
            return

        # Drop late chunks before any further executor wait so a chunk that
        # arrives during KV drain is not delivered as success.
        self._cancel_request_chunk_states_locked(request_ids)
        self._poll_native_kv(drain_request_ids=request_ids)
        for request_id in request_ids:
            if self._streaming_playback is not None:
                self._streaming_playback.pop(request_id, None)
            if self.scheduler.get_request_state(request_id) is not None:
                self.scheduler.finish_requests(request_id, DiffusionRequestStatus.FINISHED_ABORTED)
        if (
            not self._pipeline_async_enabled
            and getattr(self, "execution_mode", None) == DiffusionExecutionMode.STEP_BATCH
            and request_ids
        ):
            # Abort processing is serialized with execution. There may never be
            # another scheduler wave to deliver finished_req_ids to the runner.
            self.executor.collective_rpc("release_step_requests", args=(request_ids,))
        if request_ids:
            self._remove_diffusion_kv_requests(request_ids)

    def _finalize_finished_request(
        self,
        request_id: str,
        runner_output: RunnerOutput | None = None,
        missing_result_error: str = "Diffusion scheduler finished target request without execution output.",
    ) -> DiffusionOutput:
        with self._cv:
            playback = (self._streaming_playback or {}).get(request_id)
            if playback is not None and (not playback.finished or playback.outstanding_chunk is None):
                assert self._streaming_playback is not None
                self._streaming_playback.pop(request_id, None)
            state = self.scheduler.get_request_state(request_id)
            if not self._pipeline_async_enabled or request_id not in self._pending_pipeline_cleanup_ids:
                popped_state = self.scheduler.pop_request_state(request_id)
                state = state or popped_state
                if self._request_cancellations is not None:
                    self._request_cancellations.finish(request_id)

        if state is None:
            raise RuntimeError(f"Diffusion scheduler lost state for request {request_id}.")

        if state.status == DiffusionRequestStatus.FINISHED_ABORTED:
            # An aborted request is never waited on, so a pending async output
            # would be cached forever by the executor result pump (issue #6413).
            # Tell the executor to drop it before returning the aborted result.
            if runner_output is not None and runner_output.async_output_id is not None:
                self.executor.drop_output(runner_output.async_output_id)
            # Preserve runner-provided abort details when available.
            if runner_output is not None and runner_output.result is not None and runner_output.result.aborted:
                return runner_output.result
            return DiffusionOutput(
                aborted=True,
                abort_message=f"Request {request_id} aborted.",
            )

        if runner_output is not None and runner_output.result is not None:
            return runner_output.result

        if runner_output is not None and runner_output.async_output_id is not None:
            return DiffusionOutput(async_output_id=runner_output.async_output_id)

        if state.status == DiffusionRequestStatus.FINISHED_ERROR and state.error:
            return DiffusionOutput(error=state.error)

        return DiffusionOutput(error=missing_result_error)
