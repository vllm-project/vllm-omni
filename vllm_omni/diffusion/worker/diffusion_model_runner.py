# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Diffusion Model Runner for vLLM-Omni.

Handles model loading, compilation, caching, and execution of diffusion model
forward passes. This follows the AR pattern where the Runner handles all
model-related operations.
"""

from __future__ import annotations

import copy
import gc
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
from torch.profiler import record_function
from vllm.config import LoadConfig, VllmConfig
from vllm.logger import init_logger
from vllm.utils.mem_utils import DeviceMemoryProfiler, GiB_bytes, format_gib
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

from vllm_omni.config.stage_config import resolve_diffusion_stage_role
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.attention.schedule import (
    AttentionSchedule,
    AttentionScheduleTrace,
    AttentionSigmaSchedule,
    batch_attention_schedule,
    batch_attention_sigma_schedule,
    require_attention_schedule_pipeline,
    resolve_batch_attention_schedule,
    resolve_batch_attention_sigma_schedule,
    resolve_request_attention_schedule,
    resolve_request_attention_sigma_schedule,
    stage_runs_denoising,
)
from vllm_omni.diffusion.cache.cachedit import CacheDiTBackend, cache_summary, cached_step_count
from vllm_omni.diffusion.cache.prompt_embed_cache import (
    PromptEmbedCacheStats,
    install_prompt_embed_cache,
    new_prompt_embed_cache_stats,
    resolve_prompt_embed_cache_config,
    track_prompt_embed_cache_stats,
)
from vllm_omni.diffusion.cache.selector import get_cache_backend
from vllm_omni.diffusion.cancellation import check_request_cancellation, request_cancellation_scope
from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.data import DiffusionOutput, DiffusionRequestAbortedError, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata
from vllm_omni.diffusion.diffusion_kv.model_runner_backend import DiffusionKVModelRunnerBackend
from vllm_omni.diffusion.diffusion_kv.paged_attention_adapter import (
    DiffusionPagedAttentionMetadata,
    DiffusionPagedAttentionRow,
)
from vllm_omni.diffusion.distributed.member_batch import BatchMember, ExecutionBatch
from vllm_omni.diffusion.distributed.parallel_state import (
    get_classifier_free_guidance_rank,
    get_pipeline_parallel_world_size,
    is_pp_group_initialized,
)
from vllm_omni.diffusion.distributed.pipeline_parallel import AsyncLatents
from vllm_omni.diffusion.forward_context import bind_attention_schedule, set_forward_context
from vllm_omni.diffusion.graph import release_pipeline_denoise_graphs, warn_if_denoise_graph_unsupported
from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
from vllm_omni.diffusion.interaction.types import InteractionPayload
from vllm_omni.diffusion.mixfusion.scheduling import fits_chunk_budget
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import (
    SupportsInteractionApply,
    SupportsSamplingStep,
    adopt_request_scoped_cache_dit,
    is_request_scoped_cache_dit_enabled,
    supports_chunk_step_grouping,
    supports_interaction_apply,
    supports_step_execution,
)
from vllm_omni.diffusion.models.progress_bar import count_denoise_steps
from vllm_omni.diffusion.offloader import enable_offload_backend
from vllm_omni.diffusion.offloader.config import (
    TEXT_ENCODER_COMPONENT,
    offload_enabled,
    resolve_offload,
)
from vllm_omni.diffusion.postprocess.device_reduction import prepare_diffusion_media_for_transport
from vllm_omni.diffusion.registry import _NO_CACHE_ACCELERATION, DiffusionModelRegistry
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.request_streaming import request_chunk_emitter
from vllm_omni.diffusion.sched.interface import (
    CachedRequestData,
    DiffusionSchedulerOutput,
    KVPrefetchJob,
    NewRequestData,
    validate_new_request_data_identity,
)
from vllm_omni.diffusion.worker.chunk_executor import (
    advance_chunk,
    get_chunk_consensus_world_group,
    sync_chunk_step_decision,
)
from vllm_omni.diffusion.worker.input_batch import InputBatch, scatter_latents
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.stage_payload import DiffusionStagePayloadMixin
from vllm_omni.diffusion.worker.utils import (
    BatchRunnerOutput,
    RunnerOutput,
    StepRequestState,
    attach_stage_durations,
    clear_pipeline_stage_durations,
    consume_pipeline_stage_durations,
    merge_stage_durations,
)
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.metrics.execution import worker_runtime
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.weight_management.interfaces import MemoryPools
    from vllm_omni.diffusion.weight_management.startup import WeightRuntime
    from vllm_omni.inputs.data import OmniInteractionPrompt

logger = init_logger(__name__)


def _inference_context(od_config: OmniDiffusionConfig) -> AbstractContextManager[Any]:
    from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

    if od_config.parallel_config.use_hsdp or execution_offload_facts(od_config).requires_version_counters:
        return torch.no_grad()
    return torch.inference_mode()


def _dit_any_rank_failed(local_failed: bool) -> bool:
    """All-reduce a per-request failure flag across the replica's DiT ranks.

    Every DiT rank in the replica must reach this point in lockstep; the caller
    wraps ``pipeline.prepare_encode`` so both the success and the exception
    paths call the helper. In single-rank execution this collapses to the local
    flag with no collectives issued.
    """
    if not torch.distributed.is_initialized():
        return local_failed
    try:
        from vllm_omni.diffusion.distributed import parallel_state

        get_dit_group = getattr(parallel_state, "get_dit_group", None)
        group = get_dit_group() if get_dit_group is not None else None
    except (AssertionError, ImportError):
        group = None
    if group is not None:
        signal = torch.tensor(1 if local_failed else 0, dtype=torch.int32)
        if current_omni_platform.is_available():
            signal = signal.to(device=current_omni_platform.device_type)
        torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MAX, group=group)
        return bool(signal.item())

    coordinators: list[Any] = []
    try:
        from vllm.distributed import parallel_state as vllm_parallel_state

        if getattr(vllm_parallel_state, "_TP", None) is not None:
            coordinators.append(vllm_parallel_state.get_tp_group())
    except (AssertionError, ImportError):
        pass
    try:
        from vllm_omni.diffusion.distributed import parallel_state

        for getter_name in ("get_sp_group", "get_cfg_group", "get_pp_group"):
            getter = getattr(parallel_state, getter_name, None)
            if getter is None:
                continue
            try:
                coord = getter()
            except AssertionError:
                continue
            if getattr(coord, "world_size", 1) > 1:
                coordinators.append(coord)
    except ImportError:
        pass

    active = [coord for coord in coordinators if getattr(coord, "world_size", 1) > 1]
    if not active:
        return local_failed

    failed = 1 if local_failed else 0
    for coord in active:
        cpu_group = getattr(coord, "cpu_group", None)
        if cpu_group is not None:
            signal = torch.tensor(failed, dtype=torch.int32)
            torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MAX, group=cpu_group)
            failed = int(signal.item())
            continue
        device_group = getattr(coord, "device_group", None)
        if device_group is not None:
            signal = torch.tensor(failed, dtype=torch.int32)
            if current_omni_platform.is_available():
                signal = signal.to(device=current_omni_platform.device_type)
            torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MAX, group=device_group)
            failed = int(signal.item())
    return bool(failed)


def _normalize_pipeline_outputs(
    outputs: object,
    *,
    expected_count: int,
    allow_single_output: bool,
    pipeline_name: str,
) -> list[DiffusionOutput]:
    if isinstance(outputs, DiffusionOutput):
        if allow_single_output and expected_count == 1:
            return [outputs]
        raise RuntimeError(
            f"{pipeline_name}.forward returned a single DiffusionOutput; "
            "request-batch forward must return list[DiffusionOutput]."
        )

    if not isinstance(outputs, list):
        raise RuntimeError(
            f"{pipeline_name}.forward returned {type(outputs).__name__}; "
            "expected DiffusionOutput or list[DiffusionOutput]."
        )

    if len(outputs) != expected_count:
        raise RuntimeError(
            f"{pipeline_name}.forward returned {len(outputs)} outputs for {expected_count} requests; "
            "expected exactly one DiffusionOutput per request."
        )

    bad_index = next((idx for idx, output in enumerate(outputs) if not isinstance(output, DiffusionOutput)), None)
    if bad_index is not None:
        raise RuntimeError(
            f"{pipeline_name}.forward returned list item {bad_index} with type "
            f"{type(outputs[bad_index]).__name__}; expected DiffusionOutput."
        )

    return outputs


def _abort_stepwise_prep(
    release_step_requests: Callable[[Sequence[str]], None],
    state: Any,
    error_outputs: list[Any],
    per_req_exc: BaseException | None,
) -> None:
    """Drop a stepwise request whose preparation failed, recording why.

    Called on every DiT rank so a peer failure cannot leave one rank out of the
    following collective.
    """
    release_step_requests([state.request_id])
    if per_req_exc is None:
        per_req_exc = RuntimeError(f"Stepwise preparation failed on another DiT rank for {state.request_id}")
    logger.error(
        "Stepwise request preparation failed for %s: %s",
        state.request_id,
        per_req_exc,
        exc_info=isinstance(per_req_exc, Exception),
    )
    error_outputs.append(
        RunnerOutput(
            request_id=state.request_id,
            step_index=state.step_index,
            finished=True,
            result=DiffusionOutput.from_exception(per_req_exc),
        )
    )


def _attention_schedule_scope(
    schedule: AttentionSchedule,
    sigma_schedule: AttentionSigmaSchedule,
    *,
    from_request: bool = False,
    trace: AttentionScheduleTrace | None = None,
) -> AbstractContextManager[Any]:
    """Bind non-empty step ranges or sigma windows; an unscheduled batch leaves the forward context untouched."""
    if not schedule and not sigma_schedule:
        return nullcontext()
    return bind_attention_schedule(schedule, sigma_schedule, from_request=from_request, trace=trace)


class WorkerMemoryPools:
    """Use ordinary allocations unless the worker owns a sleep allocator."""

    def __init__(self, allocator: Any = None) -> None:
        self.allocator = allocator

    def weights(self) -> AbstractContextManager[None]:
        """Enter the permanent weight pool."""
        return self.allocator.use_memory_pool(tag="weights") if self.allocator is not None else nullcontext()

    def slots(self) -> AbstractContextManager[None]:
        """Enter the fixed slot pool."""
        return self.allocator.use_memory_pool(tag="weight_slots") if self.allocator is not None else nullcontext()


class DiffusionModelRunner(DiffusionStagePayloadMixin):
    """
    Model runner that handles model loading and execution for diffusion models.

    This class follows the AR pattern where the Runner handles all model-related
    operations including loading, compilation, offloading, caching, and execution.
    The Worker only handles infrastructure (device, distributed env).
    """

    _chunk_step_grouping: ClassVar[bool] = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        od_config: OmniDiffusionConfig,
        device: torch.device,
    ):
        """
        Initialize the diffusion model runner.

        Args:
            vllm_config: vLLM configuration.
            od_config: OmniDiffusion configuration.
            device: The device to run on.
        """
        self.vllm_config = vllm_config
        from vllm_omni.diffusion.attention.strategy import validate_strategy_runtime

        validate_strategy_runtime(od_config)
        self.od_config = od_config
        self.device = device
        self.pipeline: Any | None = None
        self.weight_runtime: WeightRuntime | None = None
        self.cache_backend: Any | None = None
        self.offload_backend: Any | None = None
        self.prompt_embed_cache: Any | None = None
        self.input_batch: InputBatch | None = None
        self._interaction_coordinator: InteractionCoordinator | None = None
        self.model_memory_usage = 0
        self.diffusion_kv_backend = DiffusionKVModelRunnerBackend(
            vllm_config=vllm_config,
            od_config=od_config,
            device=device,
        )
        # Compatibility view for callers that inspect the installed config;
        # physical ownership remains in ``diffusion_kv_backend``.
        self.kv_cache_config: KVCacheConfig | None = None

        # Cache for per-request stepwise state.
        self.state_cache: dict[str, StepRequestState] = {}

        # Initialize KV cache manager for connector management.
        payload_transfer_manager = OmniKVTransferManager.from_od_config(od_config)
        self.kv_transfer_manager = payload_transfer_manager if od_config.kv_transfer_config is None else None
        self.init_omni_connectors(od_config, payload_transfer_manager, synchronous=True)  # type: ignore[arg-type]
        connector_config = payload_transfer_manager.config.connector_config or {}
        if connector_config.get("type") == "SharedMemoryConnector" and self.is_data_transfer_rank():
            connector = payload_transfer_manager.connector
            if connector is None or connector.health()["status"] != "healthy":
                payload_transfer_manager.close()
                stage_id = connector_config.get("stage_id", payload_transfer_manager.config.stage_id)
                raise RuntimeError(f"Failed to initialize SharedMemoryConnector for diffusion stage {stage_id}")
        self._kv_connector = None
        # Device-to-host stream owned by the native KV connector, created with
        # it in ``set_kv_cache_config``.
        self._kv_output_copy_stream: torch.Stream | None = None
        from vllm_omni.diffusion.diffusion_kv.kv_connector import KVReceiveProgress, native_prefetch_enabled

        self._kv_receive_progress = KVReceiveProgress() if native_prefetch_enabled(od_config) else None

        # Prefetch covers TP / SP / CFG-Parallel / HSDP.  Disabled when a CFG
        # companion KV collector is set (that KV is not backgrounded).
        has_cfg_companion_kv = od_config.cfg_kv_collect_func is not None

        self._kv_prefetch_enabled = (
            self.kv_transfer_manager is not None
            and bool(self.kv_transfer_manager.config.enable_kv_async_prefetch)
            and not has_cfg_companion_kv
            and self.kv_transfer_manager.config.need_recv_cache
        )

    @property
    def _target_device(self) -> torch.device | None:
        return getattr(self.pipeline, "device", None)

    def _validate_diffusion_kv_metadata(
        self,
        *,
        request_id: str,
        metadata: DiffusionKVMetadata | None,
    ) -> None:
        cache_mode = self.od_config.diffusion_kv_mode
        if cache_mode is DiffusionKVCacheMode.PAGED_SCHEDULER and metadata is None:
            raise ValueError(f"paged_scheduler request {request_id!r} requires Diffusion KV metadata")
        if cache_mode is not DiffusionKVCacheMode.PAGED_SCHEDULER and metadata is not None:
            raise ValueError(f"{cache_mode.value} request {request_id!r} must not carry Diffusion KV metadata")

        if metadata is not None and metadata.request_id != request_id:
            raise ValueError(
                f"Diffusion KV metadata request mismatch: expected={request_id!r}, got={metadata.request_id!r}"
            )

    def _compile_pipeline_transformers(self) -> None:
        """Compile the pipeline's transformer attributes when it has no ``setup_compile()`` hook."""
        transformer_attrs = getattr(self.pipeline, "_dit_modules", None)
        if not transformer_attrs:
            transformer_attrs = ("transformer", "transformer_2")
        if all(getattr(self.pipeline, attr_name, None) is None for attr_name in transformer_attrs):
            logger.debug(
                "Model runner: %s has no setup_compile(), _dit_modules or transformer attribute; "
                "torch.compile is not applied.",
                type(self.pipeline).__name__,
            )
            return
        for attr_name in transformer_attrs:
            self._compile_transformer(attr_name)

    def _compile_transformer(self, attr_name: str) -> None:
        """Compile a transformer attribute on the pipeline with torch.compile.

        A transformer may expose an ``inductor_compile_options`` dict to add
        Inductor options; options set here take precedence.
        """
        model = getattr(self.pipeline, attr_name, None)
        if model is None:
            return

        compile_kwargs: dict[str, Any] = {"dynamic": self.od_config.diffusion_compile_dynamic}
        graph_layer = None
        if getattr(model, "enable_cuda_graph_decode", False):
            graph_layer = "CUDA graph decode"
        elif self.od_config.diffusion_use_graph:
            graph_layer = "denoise graphs"
        if graph_layer is not None:
            # Graph capture records the compiled (fused) kernels. Scope inductor
            # cudagraphs to this compile so the two graph layers never stack,
            # without changing torch.compile for every other model in the process.
            compile_kwargs["options"] = {
                "triton.cudagraphs": False,
                "triton.cudagraph_trees": False,
            }
            logger.info("Model runner: %s combines %s with torch.compile.", attr_name, graph_layer)
        model_options = getattr(model, "inductor_compile_options", None)
        if model_options:
            compile_kwargs["options"] = {**model_options, **compile_kwargs.get("options", {})}

        compile_granularity = self.od_config.diffusion_compile_granularity
        compile_dynamic = self.od_config.diffusion_compile_dynamic
        strategy_runner = getattr(model, "_attention_strategy_runner", None)
        if strategy_runner is not None:
            strategy_runner.compile(dynamic=compile_dynamic, granularity=compile_granularity)
            logger.info(
                "Configured %s compilation for %d attention layouts on %s",
                compile_granularity,
                len(strategy_runner.plan.layout_names),
                attr_name,
            )
            return
        try:
            if compile_granularity == "full":
                model.compile(**compile_kwargs)
                compiled_model = model
            else:
                compiled_model = regionally_compile(model, **compile_kwargs)
            setattr(self.pipeline, attr_name, compiled_model)
        except Exception as e:
            logger.warning(
                "Model runner: %s torch.compile setup for %s failed before activation: %s. "
                "Continuing with the uncompiled model; lazy compilation errors can still "
                "surface on the first request.",
                compile_granularity,
                attr_name,
                e,
            )
            return

        logger.info(
            "Model runner: %s configured for lazy %s torch.compile with dynamic=%s; "
            "compilation errors may surface on the first request.",
            attr_name,
            compile_granularity,
            compile_kwargs["dynamic"],
        )

    def close_weight_runtime(self) -> None:
        """Close the active unified weight runtime locally and clear model references. Idempotent."""
        handle = getattr(self, "weight_runtime", None)
        self.weight_runtime = None
        try:
            if handle is not None:
                handle.close()
        finally:
            self.pipeline = None
            self._interaction_coordinator = None
            self.cache_backend = None
            self.prompt_embed_cache = None

    def _install_runtime_services(self, enable_pec: bool, pec_size: int) -> None:
        """Install cache backend, prompt-embedding cache, and interaction coordinator."""
        self.cache_backend = get_cache_backend(self.od_config.cache_backend, self.od_config.cache_config)

        if self.cache_backend is not None:
            # A pipeline listed as cache-incompatible may still opt into Cache-DiT
            # when it has its own prefix-KV handling across skipped blocks. Other
            # backends (for example TeaCache) stay disabled for that model.
            cache_dit_opt_in = isinstance(self.cache_backend, CacheDiTBackend) and bool(
                getattr(self.pipeline, "supports_cache_dit", False)
            )
            if self.od_config.model_class_name in _NO_CACHE_ACCELERATION and not cache_dit_opt_in:
                logger.warning(
                    "Cache backend '%s' is not supported for %s; disabling cache acceleration.",
                    self.od_config.cache_backend,
                    self.od_config.model_class_name,
                )
                self.cache_backend = None
                self.od_config.cache_backend = None
            else:
                self.cache_backend.enable(self.pipeline)
                if isinstance(self.cache_backend, CacheDiTBackend) and adopt_request_scoped_cache_dit(
                    self.pipeline,
                    self.cache_backend,
                ):
                    logger.info(
                        "Pipeline %s owns request-scoped Cache-DiT transitions.",
                        type(self.pipeline).__name__,
                    )
                    self.cache_backend = None

        if enable_pec:
            self.prompt_embed_cache = install_prompt_embed_cache(
                self.pipeline,
                max_size=pec_size,
                enabled=True,
                model_tag=self.od_config.model_class_name,
            )

        self._interaction_coordinator = InteractionCoordinator.build(self.pipeline, self.od_config)
        if self.pipeline is not None and hasattr(self.pipeline, "_interaction_coordinator"):
            self.pipeline._interaction_coordinator = self._interaction_coordinator

        self._validate_service_attention_schedule()

    def _load_model_unified(
        self,
        memory_pools: MemoryPools | None = None,
        load_format: str = "default",
        custom_pipeline_name: str | None = None,
    ) -> None:
        from vllm_omni.diffusion.weight_management.errors import LifecycleError
        from vllm_omni.diffusion.weight_management.interfaces import StartupContext
        from vllm_omni.diffusion.weight_management.startup import run_unified_startup

        if self.weight_runtime is not None:
            raise LifecycleError(
                "existing unified weight runtime must be closed before reloading",
                where="DiffusionModelRunner._load_model_unified",
            )

        enable_pec = bool(self.od_config.enable_prompt_embed_cache)
        pec_size = int(self.od_config.prompt_embed_cache_size)

        current_omni_platform.init_diffusion_model_runner_runtime(
            vllm_config=self.vllm_config,
            od_config=self.od_config,
            device=self.device,
        )

        if torch.distributed.is_initialized():
            from vllm_omni.diffusion.distributed.parallel_state import get_world_group

            world = get_world_group()
            rank, local_rank, world_size = world.rank_in_group, world.local_rank, world.world_size
        else:
            rank, local_rank, world_size = 0, 0, 1

        if memory_pools is None:
            memory_pools = WorkerMemoryPools()

        ctx = StartupContext(
            od_config=self.od_config,
            vllm_config=self.vllm_config,
            device=self.device,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            load_format=load_format,
            custom_pipeline_name=custom_pipeline_name,
            memory_pools=memory_pools,
            policy=None,
            compile_enabled=not self.od_config.enforce_eager and current_omni_platform.supports_torch_inductor(),
        )

        with DeviceMemoryProfiler() as m:
            handle = run_unified_startup(ctx)

        self.weight_runtime = handle
        self.pipeline = handle.model
        self.offload_backend = None
        self.model_memory_usage = int(m.consumed_memory)

        try:
            if self.od_config.streaming_output and not self.od_config.step_execution and self._supports_step_mode():
                logger.warning("streaming_output=True enables step execution for a step-capable pipeline.")
                self.od_config.step_execution = True

            if self.od_config.step_execution and not self._supports_step_mode():
                raise ValueError(
                    "step_execution=True requires a pipeline implementing "
                    "prepare_encode(), denoise_step(), post_decode(), and either "
                    "step_scheduler() or denoise_step_updates_state=True; "
                    f"{self.od_config.model_class_name} does not support that contract."
                )

            self._install_runtime_services(enable_pec, pec_size)
            handle.mark_in_service()
        except BaseException:
            self.close_weight_runtime()
            raise

        logger.info("Model runner: Unified initialization complete.")

    def load_model(
        self,
        memory_pool_context_fn: Callable[[str], AbstractContextManager[Any]] | None = None,
        load_format: str = "default",
        custom_pipeline_name: str | None = None,
        initialize_lora: Callable[[], None] | None = None,
        memory_pools: MemoryPools | None = None,
    ) -> None:
        """
        Launch the diffusion pipeline, applying compilation, offloading, and caching.

        Args:
            memory_pool_context_fn: Optional function that returns a context manager
                for memory pool allocation (used for sleep mode).
            load_format: Format for loading model weights. Supported formats:
                - "default" (default): Automatically detect and use the default format based on configuration
                - "custom_pipeline": Init model from a custom pipeline class specified by `custom_pipeline_name`
                - "dummy": Skip actual weight loading, useful for testing and custom pipelines that
                    don't require default weights.
            custom_pipeline_name: Optional custom pipeline class name to use.
            memory_pools: Optional unified sleep-mode memory pools supplied by worker.
        """

        if getattr(self, "_weight_share_backend", None) is not None:
            raise RuntimeError(
                "A weight-sharing load was already attempted; tear down the sharing group before retrying."
            )
        shared_group = getattr(self.od_config, "weight_sharing", None)
        if shared_group is not None and load_format not in (None, "default"):
            raise ValueError(f"shared-backbone loading requires load_format='default', got {load_format!r}")
        if load_format == "dummy":
            return

        from vllm_omni.diffusion.weight_management.startup import is_unified

        self._require_attention_schedule_pipeline(load_format)
        if is_unified(self.od_config):
            self._load_model_unified(
                memory_pools=memory_pools,
                load_format=load_format,
                custom_pipeline_name=custom_pipeline_name,
            )
            return

        # Resolve environment overrides before model loading. Rank-local
        # prompt-cache hits cannot safely skip text-encoder collectives.
        enable_pec, pec_size = resolve_prompt_embed_cache_config(
            enable=self.od_config.enable_prompt_embed_cache,
            max_size=self.od_config.prompt_embed_cache_size,
        )
        resolved_offload = resolve_offload(self.od_config)
        data_parallel_size = self.od_config.parallel_config.data_parallel_size
        if data_parallel_size is None:
            raise TypeError("parallel_config.data_parallel_size must be an int, not None")
        dp_size = int(data_parallel_size)
        if (
            enable_pec
            and dp_size > 1
            and resolved_offload.offloads(TEXT_ENCODER_COMPONENT)
            and resolved_offload.uses_allgather(TEXT_ENCODER_COMPONENT)
        ):
            raise ValueError(
                "Prompt embedding cache cannot be combined with text_encoder "
                "AllGather across data-parallel ranks; disable the cache or use "
                "rank-local text_encoder transfer."
            )

        current_omni_platform.init_diffusion_model_runner_runtime(
            vllm_config=self.vllm_config,
            od_config=self.od_config,
            device=self.device,
        )

        load_device = "cpu" if offload_enabled(self.od_config) else str(self.device)

        # Load model within forward context
        weight_sharing_backend = None
        if shared_group is not None:
            if shared_group.role != "consumer":
                raise ValueError("diffusion weight sharing requires role='consumer'")
            from vllm_omni.distributed.weight_sharing import TorchIpcBackend

            weight_sharing_backend = TorchIpcBackend()
            # Own uncertain imports even when the loader never returns a pipeline.
            self._weight_share_backend = weight_sharing_backend
            self._weight_share_session_id = shared_group.session_id
        load_config = LoadConfig()
        model_loader = DiffusersPipelineLoader(load_config, od_config=self.od_config)
        time_before_load = time.perf_counter()

        device = getattr(self, "device", None)
        is_cpu_device = device is not None and getattr(device, "type", str(device).split(":", 1)[0]) == "cpu"
        memory_profiler = DeviceMemoryProfiler() if not is_cpu_device else nullcontext()
        # Built inline: ``load_class_methods`` executes this method with a
        # whitelisted namespace, so module-level helpers are not reachable here.
        with memory_pool_context_fn("weights") if memory_pool_context_fn is not None else nullcontext():
            with memory_profiler as profiler:
                self.pipeline = model_loader.load_model(
                    load_device=load_device,
                    load_format=load_format,
                    custom_pipeline_name=custom_pipeline_name,
                    device=self.device,
                    weight_sharing_backend=weight_sharing_backend,
                )
                if initialize_lora is not None and getattr(self.pipeline, "requires_early_lora_init", False) is True:
                    initialize_lora()
        time_after_load = time.perf_counter()
        consumed_memory = profiler.consumed_memory if profiler is not None else 0

        logger.info(
            "Model loading took %.4f GiB and %.6f seconds",
            consumed_memory / GiB_bytes,
            time_after_load - time_before_load,
        )
        self.model_memory_usage = int(consumed_memory)
        logger.info("Model runner: Model loaded successfully.")
        if self._execution_summary_enabled():
            self._execution_runtime = worker_runtime(self.pipeline)
        warn_if_denoise_graph_unsupported(self.od_config, self.pipeline)

        if self.od_config.streaming_output and not self.od_config.step_execution and self._supports_step_mode():
            logger.warning("streaming_output=True enables step execution for a step-capable pipeline.")
            self.od_config.step_execution = True

        if self.od_config.step_execution and not self._supports_step_mode():
            raise ValueError(
                "step_execution=True requires a pipeline implementing "
                "prepare_encode(), denoise_step(), post_decode(), and either "
                "step_scheduler() or denoise_step_updates_state=True; "
                f"{self.od_config.model_class_name} does not support that contract."
            )
        from vllm_omni.diffusion.attention.strategy import (
            iter_attention_strategy_runners,
            validate_pipeline_attention_strategy,
        )

        validate_pipeline_attention_strategy(self.pipeline, self.od_config)

        # The offloader owns loader-plan handoff and startup recovery. The
        # runner only receives the pipeline/backend pair that is ready to use.
        self.pipeline, self.offload_backend = enable_offload_backend(
            self.od_config,
            self.pipeline,
            device=self.device,
        )

        # A strategy may not silently fall back to eager or a pipeline-specific
        # compilation path that bypasses its immutable forward bank.
        active_strategy = (
            getattr(getattr(self.od_config, "diffusion_attention_config", None), "strategy", None) is not None
        )
        if active_strategy and not self.od_config.enforce_eager:
            if not current_omni_platform.supports_torch_inductor() or hasattr(self.pipeline, "setup_compile"):
                raise ValueError("Attention strategies require the shared transformer compiler")

        # Apply torch.compile if not in eager mode
        if not self.od_config.enforce_eager:
            if current_omni_platform.supports_torch_inductor():
                if hasattr(self.pipeline, "setup_compile"):
                    try:
                        self.pipeline.setup_compile()
                    except Exception as exc:
                        logger.warning(
                            "Model runner: setup_compile() failed (%s); running without compile.",
                            exc,
                        )
                else:
                    if active_strategy:
                        for attr_name in self.pipeline.attention_strategy_components:
                            self._compile_transformer(attr_name)
                    else:
                        self._compile_pipeline_transformers()
            else:
                logger.warning(
                    "Model runner: Platform %s does not support torch inductor, skipping torch.compile.",
                    current_omni_platform.get_torch_device(),
                )

        if active_strategy and not self.od_config.enforce_eager:
            runners = [runner for _, runner in iter_attention_strategy_runners(self.pipeline)]
            if not runners or any(runner is None or not runner.compiled for runner in runners):
                raise ValueError("Every strategy transformer must activate its configured compilation mode")

        self._install_runtime_services(enable_pec, pec_size)
        logger.info("Model runner: Initialization complete.")

    def _require_attention_schedule_pipeline(self, load_format: str) -> None:
        """Fail startup, before any weight is loaded, when configured profiles cannot apply to this stage.

        Only registered pipeline classes known to publish denoise progress on every denoise forward
        are accepted; a custom pipeline is not. A stage that runs no denoising, such as the encode
        stage of a disaggregated deployment, is also rejected: its schedule would never apply.
        """
        if self.od_config.diffusion_attention_schedule is None:
            return
        model_class_name = self.od_config.model_class_name
        pipeline_class_name = None
        if load_format != "custom_pipeline" and model_class_name is not None:
            registered = DiffusionModelRegistry.models.get(model_class_name)
            pipeline_class_name = registered.class_name if registered is not None else None
        require_attention_schedule_pipeline(pipeline_class_name, model_class_name)
        role = resolve_diffusion_stage_role(self.od_config.stage_role, self.od_config.model_stage).value
        if not stage_runs_denoising(model_class_name, role):
            raise ValueError(
                f"diffusion_attention_schedule is set on stage {self.od_config.stage_id} ({model_class_name}, "
                f"role {role!r}), which runs no denoising. Configure the schedule only on the denoising stage; in a "
                "disaggregated deployment, set it on that stage in the deploy YAML or with --stage-overrides, "
                "not with the global --diffusion-attention-schedule flag."
            )

    def _validate_service_attention_schedule(self) -> None:
        """Fail startup when configured profiles meet a cache backend.

        A cache backend reuses or skips transformer evaluations across denoise steps, so a
        scheduled step would not run the attention it selects. Runs after the cache backend is
        final, because a model without cache acceleration clears ``od_config.cache_backend``.
        """
        service = self.od_config.diffusion_attention_schedule
        if service is None:
            return
        cache_backend = self.od_config.cache_backend
        if cache_backend not in (None, "none"):
            raise ValueError(
                f"diffusion_attention_schedule configures profile(s) {', '.join(repr(p) for p in service.profiles)}, "
                f"but cache_backend={cache_backend!r} reuses or skips transformer evaluations across denoise "
                "steps. Disable the cache backend or remove the schedule."
            )

    def run_helios_vae_warmup(self) -> None:
        """Run configured Helios VAE profiles after engine startup dummy work."""
        additional_config = getattr(self.od_config, "additional_config", None) or {}
        if not isinstance(additional_config, Mapping):
            raise TypeError("additional_config must be a mapping to configure Helios VAE warmup")
        if "helios_vae_warmup_profiles" not in additional_config:
            return

        profiles = additional_config["helios_vae_warmup_profiles"]
        if profiles is None or (
            isinstance(profiles, Sequence) and not isinstance(profiles, (str, bytes, Mapping)) and not profiles
        ):
            return

        warmup = getattr(self.pipeline, "warmup_vae_profiles", None)
        if not callable(warmup):
            raise ValueError("additional_config.helios_vae_warmup_profiles is only supported by HeliosPipeline")
        warmup(profiles)

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """Collect native specs from cache-enabled loaded attention modules."""

        if self.od_config.diffusion_kv_mode is not DiffusionKVCacheMode.PAGED_SCHEDULER:
            return {}
        if self.pipeline is None:
            raise RuntimeError("Model must be loaded before collecting Diffusion KV cache specs")

        cache_layers: dict[str, tuple[Attention, KVCacheSpec]] = {}
        for module_path, module in self.pipeline.named_modules():
            if not isinstance(module, Attention):
                continue
            spec = module.get_kv_cache_spec(self.vllm_config)
            if spec is not None:
                layer_name = module.prefix
                if not isinstance(layer_name, str) or not layer_name:
                    raise RuntimeError(
                        "Paged Diffusion Attention must expose a non-empty canonical prefix; "
                        f"module_path={module_path!r}"
                    )
                if layer_name in cache_layers:
                    raise RuntimeError(f"Duplicate canonical paged Diffusion Attention prefix {layer_name!r}")
                cache_layers[layer_name] = (module, spec)
        if not cache_layers:
            raise RuntimeError(
                "paged_scheduler Diffusion KV found no cache-enabled Attention modules "
                f"in {type(self.pipeline).__name__}"
            )
        return self.diffusion_kv_backend.register_kv_cache_layers(cache_layers)

    def set_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Physically initialize the Engine-generated rank-local config."""

        self.diffusion_kv_backend.initialize_kv_cache(kv_cache_config)
        self.kv_cache_config = self.diffusion_kv_backend.kv_cache_config
        if self.od_config.kv_transfer_config is not None:
            from vllm.v1.worker.gpu.async_utils import new_d2h_stream
            from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

            # The connector copies KV checksums off the compute stream, so it
            # owns a dedicated device-to-host stream, as the native GPU runner
            # does. Built once: a re-installed cache keeps the same stream.
            if self._kv_output_copy_stream is None:
                self._kv_output_copy_stream = new_d2h_stream(self.device)
            self._kv_connector = ActiveKVConnector(
                self.vllm_config,
                self.diffusion_kv_backend.kv_cache_config,
                self.diffusion_kv_backend.kv_caches_by_layer,
                self._kv_output_copy_stream,
            )

    def prepare_kv_for_forward(self, scheduler_output: DiffusionSchedulerOutput):
        from vllm_omni.diffusion.diffusion_kv.kv_connector import wait_for_kv_load

        assert self.od_config.kv_transfer_config is not None
        timeout = self.od_config.kv_transfer_config.kv_connector_extra_config.get("transfer_timeout", 60.0)
        if self._kv_receive_progress is not None:
            return self._kv_receive_progress.prepare(self._kv_connector, scheduler_output, timeout)
        return wait_for_kv_load(self._kv_connector, scheduler_output, timeout)

    def install_diffusion_kv_metadata(self, metadata: DiffusionKVMetadata) -> bool:
        return self.diffusion_kv_backend.install_diffusion_kv_metadata(metadata)

    def get_diffusion_kv_row(
        self,
        request_id: str,
        sequence_id: int | None,
        context_id: str | None = None,
    ) -> int:
        return self.diffusion_kv_backend.get_diffusion_kv_row(request_id, sequence_id, context_id)

    def remove_diffusion_kv_requests(self, request_ids: Sequence[str | tuple[str, int]]) -> int:
        return self.diffusion_kv_backend.remove_diffusion_kv_requests(request_ids)

    def refresh_diffusion_kv_block_table_layout(self) -> None:
        self.diffusion_kv_backend.refresh_block_table_layout()

    def _build_paged_attention_metadata(
        self,
        metadata: list[DiffusionKVMetadata],
    ) -> DiffusionPagedAttentionMetadata:
        """Translate Scheduler sequence state into ordered request-level rows."""

        cfg_size = int(self.od_config.parallel_config.cfg_parallel_size or 1)
        cfg_rank = get_classifier_free_guidance_rank() if cfg_size > 1 else None
        prefill_rows: list[DiffusionPagedAttentionRow] = []
        denoise_rows: list[DiffusionPagedAttentionRow] = []
        for request_metadata in metadata:
            sequences = request_metadata.sequences
            if cfg_rank is not None and len(sequences) > 1:
                if len(sequences) != cfg_size:
                    raise ValueError(
                        "Paged CFG parallel execution requires one Scheduler sequence per CFG rank: "
                        f"request={request_metadata.request_id!r}, cfg_size={cfg_size}, rows={len(sequences)}"
                    )
                sequences = (sequences[cfg_rank],)
            for sequence in sequences:
                active_seq_len = sequence.prefix_len + sequence.target_len
                if active_seq_len > sequence.seq_len:
                    raise ValueError(
                        "Paged denoise span exceeds its Scheduler allocation: "
                        f"request={request_metadata.request_id!r}, sequence={sequence.sequence_id}, "
                        f"active={active_seq_len}, allocated={sequence.seq_len}"
                    )
                # Imported AR KV and local hits have separate owners.
                kv_start_pos = (
                    sequence.num_computed_tokens
                    if self.od_config.kv_transfer_config is not None
                    else sequence.cached_prefix_len
                )
                prefill_rows.append(
                    DiffusionPagedAttentionRow(
                        request_id=request_metadata.request_id,
                        sequence_id=sequence.sequence_id,
                        kv_start_pos=kv_start_pos,
                        query_len=sequence.seq_len - kv_start_pos,
                        seq_len=sequence.seq_len,
                    )
                )
                denoise_rows.append(
                    DiffusionPagedAttentionRow(
                        request_id=request_metadata.request_id,
                        sequence_id=sequence.sequence_id,
                        query_len=sequence.target_len,
                        seq_len=active_seq_len,
                        kv_start_pos=sequence.prefix_len,
                    )
                )
        return DiffusionPagedAttentionMetadata(tuple(prefill_rows), tuple(denoise_rows))

    def clear_prompt_embed_cache(self) -> None:
        """Evict all cached text-encoder outputs (e.g. between training epochs).

        Kept primarily for extension purposes.
        """
        if self.prompt_embed_cache is not None:
            self.prompt_embed_cache.clear()

    def release_captured_graphs(self) -> None:
        """Drop this model's graphs after the worker drains and before freeing weights.

        Release the pipeline's standard denoise runner here. Its optional
        ``release_captured_graphs`` hook handles any additional graphs.
        """
        runners = getattr(self, "graph_runners", None)
        if runners is not None:
            runners.clear()
        release_pipeline_denoise_graphs(self.pipeline)
        release = getattr(self.pipeline, "release_captured_graphs", None)
        if callable(release):
            release()

    def get_prompt_embed_cache_stats(self) -> dict | None:
        """Return hit/miss statistics for the prompt-embedding cache, if enabled.

        Kept primarily for extension purposes.
        """
        if self.prompt_embed_cache is None:
            return None
        return self.prompt_embed_cache.stats()

    def _sample_peak_memory_mb(self) -> float:
        """Return peak reserved GPU memory for the current forward pass in MiB.

        Must be called immediately after the measured forward/step work, with
        reset_peak_memory_stats() called just before it, so the measurement
        reflects the current execution slice and not the global historical
        maximum.

        Uses max_memory_reserved (CUDA memory pool high-water mark) rather than
        max_memory_allocated so that allocator fragmentation is also visible.
        See: https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_reserved.html

        Named ``_mb`` to match the public ``peak_memory_mb`` field.
        """
        peak_reserved_bytes = current_omni_platform.max_memory_reserved()
        peak_allocated_bytes = current_omni_platform.max_memory_allocated()

        pool_overhead_bytes = peak_reserved_bytes - peak_allocated_bytes

        peak_memory_mb = peak_reserved_bytes / (1024**2)

        logger.debug(
            "Peak GPU memory (this request): %s GiB reserved, %s GiB allocated, %s GiB pool overhead (%.1f%%)",
            format_gib(peak_reserved_bytes),
            format_gib(peak_allocated_bytes),
            format_gib(pool_overhead_bytes),
            pool_overhead_bytes / peak_reserved_bytes * 100 if peak_reserved_bytes > 0 else 0.0,
        )
        return peak_memory_mb

    def _prepare_request_for_forward(
        self,
        req: OmniDiffusionRequest,
        *,
        od_config: OmniDiffusionConfig,
        kv_prefetch_job: KVPrefetchJob | None = None,
        use_prefetch: bool = False,
    ) -> None:
        # Fetch upstream conditioning before anything else: the pipeline reads
        # it out of the prompt during the forward below.
        self._maybe_recv_stage_payload(req)

        if self.kv_transfer_manager is None:
            self._initialize_generator(req.sampling_params)
            return
        # Receive AR KV. Single-request execution can use the prefetch path:
        # consume prior-forward payload, sync-fallback on miss; request-batch
        # execution keeps the synchronous per-request receive path.
        kv_recv_t0 = time.perf_counter()
        if use_prefetch and self._kv_prefetch_enabled:
            self.kv_transfer_manager.consume_and_distribute_kv_cache(
                req,
                target_device=self._target_device,
            )
        else:
            self.kv_transfer_manager.receive_multi_kv_cache_distributed(
                req,
                cfg_kv_collect_func=od_config.cfg_kv_collect_func,
                target_device=self._target_device if use_prefetch else getattr(self.pipeline, "device", None),
            )
        kv_recv_ms = (time.perf_counter() - kv_recv_t0) * 1000
        req.kv_recv_ms = kv_recv_ms
        logger.debug("KV recv for %s %.1fms", req.request_id, kv_recv_ms)

        # Kick off the next request's prefetch (+ H2D) to overlap this forward.
        if use_prefetch and self._kv_prefetch_enabled and kv_prefetch_job is not None:
            self.kv_transfer_manager.start_prefetch(kv_prefetch_job, self._target_device)

        self._initialize_generator(req.sampling_params)

    def _initialize_generator(self, sampling_params: OmniDiffusionSamplingParams) -> None:
        if sampling_params.generator is None and sampling_params.seed is not None:
            if sampling_params.generator_device is not None:
                gen_device = sampling_params.generator_device
            elif getattr(self.device, "type", str(self.device).split(":", 1)[0]) == "cpu":
                gen_device = "cpu"
            else:
                gen_device = self.device
            sampling_params.generator = torch.Generator(device=gen_device).manual_seed(sampling_params.seed)

    def _refresh_cache_for_requests(
        self,
        reqs: list[OmniDiffusionRequest],
        *,
        od_config: OmniDiffusionConfig,
    ) -> None:
        first_req = reqs[0]
        if self.cache_backend is None or not self.cache_backend.is_enabled():
            return

        # Refresh cache context if needed. Batch admission groups requests by
        # RequestBatchSamplingParamsKey, so the first request's num_inference_steps applies
        # to the whole runner batch.
        num_inference_steps = first_req.sampling_params.num_inference_steps
        if num_inference_steps is None and first_req.sampling_params.timesteps is not None:
            num_inference_steps = len(first_req.sampling_params.timesteps)
        if num_inference_steps is None and first_req.sampling_params.sigmas is not None:
            num_inference_steps = len(first_req.sampling_params.sigmas)
        if num_inference_steps is None:
            num_inference_steps = getattr(self.pipeline, "default_num_inference_steps", None)
        if num_inference_steps is None and od_config.cache_backend in (
            "tea_cache",
            "sea_cache",
            "step_cache",
        ):
            # When num_inference_steps is None, some pipelines defer to their
            # own defaults. These backends use refresh to reset request state;
            # runtime step metadata is either unused or resolved in the
            # pipeline. Use the pipeline default when available to keep refresh
            # behavior aligned with single-request execution.
            num_inference_steps = getattr(self.pipeline, "num_inference_steps", 0) or 0

        if num_inference_steps is not None:
            self.cache_backend.refresh(self.pipeline, num_inference_steps)
        else:
            logger.warning(
                "Failed to refresh the diffusion transformer cache; backend %s "
                "currently requires num_inference_steps to be passed explicitly",
                od_config.cache_backend,
            )

    def _prepare_output_for_transport(
        self,
        output: DiffusionOutput,
        sampling_params: OmniDiffusionSamplingParams,
    ) -> DiffusionOutput:
        if output.media is not None:
            if output.output is not None:
                raise ValueError("DiffusionOutput cannot contain both media and legacy output")
            output.media = prepare_diffusion_media_for_transport(
                output.media,
                od_config=self.od_config,
                sampling_params=sampling_params,
            )
        return output

    def _maybe_empty_cache_before_stage_end(
        self,
        reqs: Sequence[OmniDiffusionRequest | StepRequestState],
        outputs: Sequence[DiffusionOutput],
    ) -> None:
        """Release idle blocks once for a batch or a finished stepwise request.

        Pair each request with its prepared output. A runtime error during
        optional cleanup must not discard a completed output.
        """
        additional_config = getattr(self.od_config, "additional_config", None) or {}
        if additional_config.get("empty_cache_before_stage_end") is not True:
            return
        completed = [
            req.request_id
            for req, output in zip(reqs, outputs, strict=True)
            if not OmniDiffusionRequest.is_dummy_run_request_id(req.request_id)
            and not output.aborted
            and output.error is None
        ]
        if not completed:
            return
        start = time.perf_counter()
        try:
            current_omni_platform.empty_cache()
        except RuntimeError as exc:
            logger.warning(
                "Stage %s cache release failed before handoff for %s: %s", self.od_config.stage_id, completed, exc
            )
            return
        logger.info(
            "Stage %s empty_cache_before_stage_end completed for %s in %.3f ms",
            self.od_config.stage_id,
            completed,
            (time.perf_counter() - start) * 1000,
        )

    def _runner_output_from_outputs(
        self,
        reqs: list[OmniDiffusionRequest],
        outputs: list[DiffusionOutput],
    ) -> BatchRunnerOutput:
        for i in range(len(reqs)):
            # Carry the runner-measured KV-recv timing onto the output so the
            # engine's step_streaming can surface it as diffusion_kv_load_s.
            outputs[i].kv_recv_ms = reqs[i].kv_recv_ms
        return BatchRunnerOutput.from_list(
            [
                RunnerOutput(
                    request_id=reqs[i].request_id,
                    step_index=None,
                    finished=True,
                    result=outputs[i],
                )
                for i in range(len(reqs))
            ]
        )

    def _execute_request_list(
        self,
        reqs: list[OmniDiffusionRequest],
        *,
        od_config: OmniDiffusionConfig,
        allow_single_output: bool,
        require_request_batch_support: bool,
        kv_prefetch_job: KVPrefetchJob | None = None,
        record_name: str,
        record_output_peak_memory: bool = True,
        in_diffusion_kv_memory_profile: bool = False,
        diffusion_kv_metadata: list[DiffusionKVMetadata] | None = None,
    ) -> BatchRunnerOutput:
        assert self.pipeline is not None, "Model not loaded. Call load_model() first."
        if not reqs:
            return BatchRunnerOutput.from_list([])
        for req in reqs:
            if req.prompt is None:
                raise ValueError("Cannot execute model with empty prompt")
        if require_request_batch_support and not getattr(self.pipeline, "supports_request_batch", False):
            raise RuntimeError(f"{type(self.pipeline).__name__} does not support request-batch forward.")
        service = od_config.diffusion_attention_schedule
        sampling_params = [req.sampling_params for req in reqs]
        attention_schedule = resolve_batch_attention_schedule(sampling_params, service)
        sigma_schedule = resolve_batch_attention_sigma_schedule(sampling_params, service)
        summary_enabled = self._execution_summary_enabled()
        prompt_cache_stats = new_prompt_embed_cache_stats() if summary_enabled else None
        attention_schedule_trace = (
            AttentionScheduleTrace() if summary_enabled and (attention_schedule or sigma_schedule) else None
        )

        device = getattr(self, "device", None)
        is_cpu_device = device is not None and getattr(device, "type", str(device).split(":", 1)[0]) == "cpu"
        record_output_peak_memory = record_output_peak_memory and not is_cpu_device

        with _inference_context(od_config):
            for req in reqs:
                self._prepare_request_for_forward(
                    req,
                    od_config=od_config,
                    kv_prefetch_job=kv_prefetch_job,
                    use_prefetch=allow_single_output,
                )

            self._refresh_cache_for_requests(reqs, od_config=od_config)

            batch = DiffusionRequestBatch(requests=reqs)
            is_primary = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
            if is_primary and record_output_peak_memory:
                current_omni_platform.reset_peak_memory_stats()

            paged_kv_runtime = None
            paged_kv_context: AbstractContextManager[Any] = nullcontext()
            if diffusion_kv_metadata is not None:
                if len(diffusion_kv_metadata) != len(reqs):
                    raise ValueError(
                        "Diffusion KV metadata count must match the request batch: "
                        f"metadata={len(diffusion_kv_metadata)}, requests={len(reqs)}"
                    )
                native_kv_transfer = self.od_config.kv_transfer_config is not None
                if native_kv_transfer:
                    for req, metadata in zip(reqs, diffusion_kv_metadata, strict=True):
                        # This field is consumed by Hunyuan only for native
                        # AR->DiT transfer. Local prefix hits must still run
                        # their VAE/ViT conditioning path.
                        req.kv_computed_tokens = tuple(seq.num_computed_tokens for seq in metadata.sequences)
                paged_metadata = self._build_paged_attention_metadata(diffusion_kv_metadata)
                paged_kv_cached_prefix_len = 0
                if not native_kv_transfer:
                    cached_prefix_lens = {row.kv_start_pos for row in paged_metadata.prefill_rows}
                    if len(cached_prefix_lens) != 1:
                        raise ValueError(
                            "One paged request-level forward requires a uniform cached prefix boundary; "
                            f"got {sorted(cached_prefix_lens)}"
                        )
                    paged_kv_cached_prefix_len = next(iter(cached_prefix_lens))
                paged_kv_runtime, paged_kv_context = self.diffusion_kv_backend.activate_paged_attention_metadata(
                    paged_metadata
                )
                if is_primary:
                    # Trace the boundary actually passed to the model, not a
                    # speculative lookup. Useful for warm-cache regressions.
                    for request_metadata in diffusion_kv_metadata:
                        for sequence in request_metadata.sequences:
                            logger.debug(
                                "Diffusion prefix prefill: request_id=%s sequence_id=%d "
                                "cached_prefix_len=%d prefix_len=%d query_len=%d",
                                request_metadata.request_id,
                                sequence.sequence_id,
                                sequence.cached_prefix_len,
                                sequence.prefix_len,
                                sequence.seq_len - sequence.cached_prefix_len,
                            )
            else:
                paged_kv_cached_prefix_len = 0
            with (
                set_forward_context(
                    vllm_config=self.vllm_config,
                    omni_diffusion_config=od_config,
                    paged_kv_runtime=paged_kv_runtime,
                    paged_kv_cached_prefix_len=paged_kv_cached_prefix_len,
                    in_diffusion_kv_memory_profile=in_diffusion_kv_memory_profile,
                ),
                paged_kv_context,
                request_chunk_emitter(
                    reqs,
                    enabled=self.od_config.streaming_output,
                ),
                request_cancellation_scope(
                    [getattr(req, "cancellation_signal", None) for req in reqs],
                    enabled=getattr(self.pipeline, "supports_request_cancellation", False) is True,
                ),
                # Batch keys carry whether each request sent its own schedule, so every request in a batch
                # shares one source and any() equals all(). Only a request's own ranges are checked
                # against the sequence; an inherited default is not.
                _attention_schedule_scope(
                    attention_schedule,
                    sigma_schedule,
                    from_request=any(req.sampling_params.attention_schedule is not None for req in reqs),
                    trace=attention_schedule_trace,
                ),
                count_denoise_steps(enabled=summary_enabled) as denoise_steps,
                track_prompt_embed_cache_stats(prompt_cache_stats),
            ):
                with record_function(record_name):
                    try:
                        check_request_cancellation()
                        run_stage = getattr(self.pipeline, "run_stage", None)
                        if callable(run_stage):
                            raw_outputs = run_stage(batch)
                        else:
                            raw_outputs = self.pipeline.forward(batch)
                        outputs = _normalize_pipeline_outputs(
                            raw_outputs,
                            expected_count=len(reqs),
                            allow_single_output=allow_single_output,
                            pipeline_name=type(self.pipeline).__name__,
                        )
                    except DiffusionRequestAbortedError as exc:
                        # The checkpoint aborts only a fully cancelled wave;
                        # a mixed batch must keep running for its live peers.
                        logger.info(
                            "Stopped cancelled diffusion request(s) %s at a model execution boundary",
                            [req.request_id for req in reqs],
                        )
                        outputs = [DiffusionOutput(aborted=True, abort_message=str(exc)) for _ in reqs]
                if denoise_steps is not None:
                    completed = denoise_steps[0]
                    cached = cached_step_count(self.pipeline) if od_config.cache_backend == "cache_dit" else None
                    if len(reqs) > 1 and prompt_cache_stats is not None and any(prompt_cache_stats.values()):
                        prompt_cache_stats = None
                    runtime = self._request_execution_runtime(attention_schedule_trace, prompt_cache_stats)
                    for output in outputs:
                        output.num_completed_steps = completed
                        output.num_cached_steps = cached
                        output.execution_runtime = runtime
                with record_function("prepare_output_for_transport"):
                    outputs = [
                        self._prepare_output_for_transport(output, req.sampling_params)
                        for req, output in zip(reqs, outputs, strict=True)
                    ]

            if is_primary and outputs and record_output_peak_memory:
                batch_peak_memory_mb = self._sample_peak_memory_mb()
                for output in outputs:
                    output.peak_memory_mb = max(output.peak_memory_mb, batch_peak_memory_mb)

            # Log prompt-embed cache activity; hits/misses accumulate across requests.
            prompt_embed_cache = getattr(self, "prompt_embed_cache", None)
            if is_primary and prompt_embed_cache is not None:
                logger.debug("prompt-embed cache: %s", prompt_embed_cache.stats())

            runner_cache_dit_enabled = self.cache_backend is not None and self.cache_backend.is_enabled()
            if (
                od_config.cache_backend == "cache_dit"
                and od_config.enable_cache_dit_summary
                and (runner_cache_dit_enabled or is_request_scoped_cache_dit_enabled(self.pipeline))
            ):
                cache_summary(self.pipeline, details=True)

        self._maybe_empty_cache_before_stage_end(reqs, outputs)
        self._maybe_send_stage_payload(reqs, outputs)

        return self._runner_output_from_outputs(reqs, outputs)

    def _execution_summary_enabled(self) -> bool:
        return getattr(self.od_config, "enable_execution_summary", False) is True

    def _request_execution_runtime(
        self,
        schedule: AttentionScheduleTrace | None,
        prompt_cache_stats: PromptEmbedCacheStats | None,
    ) -> dict[str, Any]:
        cache = getattr(self, "prompt_embed_cache", None)
        return {
            **(getattr(self, "_execution_runtime", None) or {}),
            "prompt_embed_cache": cache is not None and cache.enabled,
            "prompt_embed_cache_stats": prompt_cache_stats.copy() if prompt_cache_stats is not None else None,
            "attention_schedule": tuple(schedule.ranges) if schedule and schedule.ranges else None,
        }

    def _attach_stepwise_metadata(
        self,
        state: StepRequestState,
        output: DiffusionOutput,
    ) -> None:
        merge_stage_durations(
            state,
            consume_pipeline_stage_durations(self.pipeline),
        )
        attach_stage_durations(state, output)
        if self.od_config.cache_backend == "cache_dit":
            assert self.pipeline is not None
            if self._execution_summary_enabled():
                output.num_cached_steps = cached_step_count(self.pipeline)
            if self.od_config.enable_cache_dit_summary:
                cache_summary(self.pipeline, details=True)
        if self._execution_summary_enabled():
            output.num_completed_steps = state.num_completed_steps
            output.execution_runtime = self._request_execution_runtime(
                state.attention_schedule_trace, state.prompt_embed_cache_stats
            )

        # In streaming output mode with interaction, acknowledge which events are handled in this chunk.
        meta = state.interaction_chunk_metadata
        state.interaction_chunk_metadata = None
        if meta is not None:
            output.started_event_ids = list(meta.started_event_ids)
            output.active_event_ids = list(meta.active_event_ids)
            output.completed_event_ids = list(meta.completed_event_ids)
            output.coalesced_event_ids = list(meta.coalesced_event_ids)

    def execute_model(
        self,
        req: OmniDiffusionRequest,
        kv_prefetch_job: KVPrefetchJob | None = None,
        diffusion_kv_metadata: DiffusionKVMetadata | None = None,
    ) -> DiffusionOutput:
        """
        Execute a forward pass for the given requests.

        Args:
            req: A diffusion request containing a list of prompts to process.

        Returns:
            DiffusionOutput with generated results.

        Note:
            We use torch.no_grad() for HSDP because HSDP2's fully_shard requires access
            to tensor version counters in pre_forward hooks, which inference tensors do
            not track. For non-HSDP inference, we use torch.inference_mode() for better
            performance.
        """
        self._validate_diffusion_kv_metadata(
            request_id=req.request_id,
            metadata=diffusion_kv_metadata,
        )
        installed_request = False
        if diffusion_kv_metadata is not None:
            self.install_diffusion_kv_metadata(diffusion_kv_metadata)
            installed_request = True
        try:
            runner_output = self._execute_request_list(
                [req],
                od_config=self.od_config,
                allow_single_output=True,
                require_request_batch_support=False,
                kv_prefetch_job=kv_prefetch_job,
                record_name="pipeline_forward",
                diffusion_kv_metadata=[diffusion_kv_metadata] if diffusion_kv_metadata is not None else None,
            )
            output = runner_output.runner_outputs[0].result
            assert output is not None
            return output
        except OmniClientError as exc:
            # Preserve request errors before the worker RPC serializes them.
            return DiffusionOutput.from_exception(exc)
        finally:
            if installed_request:
                self.remove_diffusion_kv_requests([req.request_id])

    def profile_run(self, requests: list[OmniDiffusionRequest]) -> None:
        """Run the maximum per-rank request batch for memory profiling.

        This deliberately bypasses Scheduler admission and Diffusion KV
        metadata validation because cache capacity has not been sized yet.
        It otherwise uses the normal execution-mode path so model inputs,
        collective communication, backend workspaces, denoising, and decode
        allocations contribute to the observed peak. Step execution profiles
        one fused ``InputBatch`` instead of sequential single-request forwards.
        """

        if not requests:
            raise ValueError("Diffusion memory profiling requires at least one request.")

        runner_output: BatchRunnerOutput | None = None
        request_ids = [request.request_id for request in requests]
        try:
            if self.od_config.step_execution:
                packed_requests = [info for request in requests if (info := request.mixfusion_info) is not None]
                if packed_requests and (
                    len(packed_requests) != len(requests) or not fits_chunk_budget(packed_requests)
                ):
                    raise ValueError("Memory profile requests must form one valid MixFusion batch")
                scheduler_output = DiffusionSchedulerOutput(
                    step_id=0,
                    scheduled_new_reqs=[
                        NewRequestData(request_id=request.request_id, req=request) for request in requests
                    ],
                    scheduled_cached_reqs=CachedRequestData.make_empty(),
                    finished_req_ids=set(),
                    num_running_reqs=len(requests),
                    num_waiting_reqs=0,
                    use_mixfusion=bool(packed_requests),
                )
                runner_output = self._execute_stepwise(
                    scheduler_output,
                    validate_kv_metadata=False,
                    record_output_peak_memory=False,
                    in_diffusion_kv_memory_profile=True,
                )
            else:
                runner_output = self._execute_request_list(
                    requests,
                    od_config=self.od_config,
                    allow_single_output=len(requests) == 1,
                    require_request_batch_support=len(requests) > 1,
                    record_name="pipeline_memory_profile",
                    # The enclosing native memory_profiling context owns the
                    # peak counters. Resetting them here would discard request
                    # preparation allocations and understate the budget.
                    record_output_peak_memory=False,
                    in_diffusion_kv_memory_profile=True,
                )
            current_omni_platform.synchronize()
        finally:
            self.release_step_requests(request_ids)
            self.input_batch = None
            del runner_output
            gc.collect()

    def execute_model_batch(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        od_config: OmniDiffusionConfig,
    ) -> BatchRunnerOutput:
        """Execute scheduled request-mode requests through the batch forward path.

        Builds a ``DiffusionRequestBatch`` from scheduled new requests, runs
        per-request setup, and calls ``pipeline.forward(batch)``. The pipeline
        must declare ``supports_request_batch = True``.
        """
        for new_req in scheduler_output.scheduled_new_reqs:
            validate_new_request_data_identity(new_req)
            self._validate_diffusion_kv_metadata(
                request_id=new_req.req.request_id,
                metadata=new_req.diffusion_kv_metadata,
            )
        installed_request_ids: list[str] = []
        reqs = [nr.req for nr in scheduler_output.scheduled_new_reqs]
        try:
            for new_req in scheduler_output.scheduled_new_reqs:
                if new_req.diffusion_kv_metadata is not None:
                    self.install_diffusion_kv_metadata(new_req.diffusion_kv_metadata)
                    installed_request_ids.append(new_req.request_id)
            return self._execute_request_list(
                reqs,
                od_config=od_config,
                allow_single_output=False,
                require_request_batch_support=True,
                record_name="pipeline_forward_batch",
                diffusion_kv_metadata=[
                    new_req.diffusion_kv_metadata
                    for new_req in scheduler_output.scheduled_new_reqs
                    if new_req.diffusion_kv_metadata is not None
                ]
                or None,
            )
        except OmniClientError as exc:
            return self._runner_output_from_outputs(reqs, [DiffusionOutput.from_exception(exc) for _ in reqs])
        finally:
            if installed_request_ids:
                self.remove_diffusion_kv_requests(installed_request_ids)

    # ------------------------------------------------------------------
    # Step-wise execution
    # ------------------------------------------------------------------

    def _supports_step_mode(self) -> bool:
        """Return whether current pipeline supports step execution."""
        return self.pipeline is not None and supports_step_execution(self.pipeline)

    def _release_step_state(self, state: StepRequestState) -> None:
        release = getattr(getattr(self, "pipeline", None), "release_step_request", None)
        if callable(release):
            release(state)

    def _drain_and_release_step_state(
        self,
        state: StepRequestState,
        record_error: Callable[[Exception, str, str], None],
    ) -> None:
        try:
            self._drain_pending_latents(state)
        except Exception as exc:  # noqa: BLE001
            record_error(exc, "draining pending latents", state.request_id)
        try:
            self._release_step_state(state)
        except Exception as exc:  # noqa: BLE001
            record_error(exc, "releasing", state.request_id)

    def _pipeline_parallel_world_size(self) -> int:
        if is_pp_group_initialized():
            return get_pipeline_parallel_world_size()
        parallel_config = getattr(getattr(self, "od_config", None), "parallel_config", None)
        return max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))

    def _breaks_pp_feedback_pairing(
        self,
        pipeline: Any,
        req: StepRequestState,
        scheduler_step_completed: bool,
    ) -> bool:
        if scheduler_step_completed or self._pipeline_parallel_world_size() <= 1:
            return False
        feedback_pending = getattr(pipeline, "_pp_feedback_pending", None)
        if feedback_pending is not None:
            return bool(feedback_pending)
        step_pp_async = bool(
            getattr(getattr(self, "od_config", None), "step_execution", False)
            and getattr(pipeline, "supports_step_pipeline_parallel", False)
        )
        return not (step_pp_async and req.total_steps > 0 and req.step_index + 1 >= req.total_steps)

    def release_step_requests(self, request_ids: Sequence[str]) -> None:
        """Drop request-owned state after execution/output preparation has returned.

        The cached batch also owns states, including model-private tensors in
        ``extra``. Invalidate it when its composition contains a retired request;
        surviving requests retain their own state and are repacked on the next step.
        """
        batch = getattr(self, "input_batch", None)
        batch_states = {state.request_id: state for state in getattr(batch, "states", ())}
        first_error: Exception | None = None

        def _record_error(exc: Exception, action: str, request_id: str) -> None:
            nonlocal first_error
            if first_error is None:
                first_error = exc
            else:
                logger.exception("Additional error %s for step request %s", action, request_id)

        for request_id in request_ids:
            cached_state = self.state_cache.pop(request_id, None)
            batch_state = batch_states.pop(request_id, None)
            state = cached_state or batch_state
            if state is None:
                continue
            self._drain_and_release_step_state(state, _record_error)
        if batch is not None and any(request_id in batch.request_ids for request_id in request_ids):
            self.input_batch = None
        if first_error is not None:
            raise first_error

    @staticmethod
    def _drain_pending_latents(state: StepRequestState | None) -> None:
        """Resolve pending feedback before consuming or releasing request latents."""
        latents = getattr(state, "latents", None)
        if state is not None and isinstance(latents, AsyncLatents):
            state.latents = latents.resolve()

    def _remove_paged_kv_requests(self, request_ids: Sequence[str]) -> None:
        """Remove paged-KV rows for retired requests when scheduler-managed KV is active."""
        if self.od_config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER and request_ids:
            self.remove_diffusion_kv_requests(list(request_ids))

    def _cleanup_finished_step_requests(self, scheduler_output: DiffusionSchedulerOutput) -> None:
        """Retire state and paged-KV rows released by the scheduler wave."""
        finished_req_ids = list(scheduler_output.finished_req_ids)
        if not finished_req_ids:
            return
        try:
            self.release_step_requests(finished_req_ids)
        finally:
            self._remove_paged_kv_requests(finished_req_ids)

    def _update_states(self, scheduler_output: DiffusionSchedulerOutput) -> tuple[list[StepRequestState], list[str]]:
        """Resolve cached state and create state for newly admitted requests."""

        resolved: list[StepRequestState] = []
        new_request_ids: list[str] = []
        try:
            # process new requests
            for sched_new_req in scheduler_output.scheduled_new_reqs:
                request_id = sched_new_req.request_id
                new_request_ids.append(request_id)
                if request_id in self.state_cache:
                    raise ValueError(f"Received duplicate new-request payload for cached request {request_id}.")
                self._maybe_recv_stage_payload(sched_new_req.req)
                new_state = StepRequestState(
                    request_id=request_id,
                    sampling=copy.deepcopy(sched_new_req.req.sampling_params),
                    prompt=sched_new_req.req.prompt,
                    cancellation_signal=getattr(sched_new_req.req, "cancellation_signal", None),
                    kv_sender_info=sched_new_req.req.kv_sender_info,
                    prepared_layout=getattr(sched_new_req.req, "prepared_layout", None),
                    external_req_id=getattr(sched_new_req.req, "external_req_id", None),
                    mixfusion_info=sched_new_req.req.mixfusion_info,
                    attention_schedule=resolve_request_attention_schedule(
                        sched_new_req.req.sampling_params, self.od_config.diffusion_attention_schedule
                    ),
                    attention_sigma_schedule=resolve_request_attention_sigma_schedule(
                        sched_new_req.req.sampling_params, self.od_config.diffusion_attention_schedule
                    ),
                )
                if self._execution_summary_enabled():
                    new_state.prompt_embed_cache_stats = new_prompt_embed_cache_stats()
                    if new_state.attention_schedule or new_state.attention_sigma_schedule:
                        new_state.attention_schedule_trace = AttentionScheduleTrace()
                if sched_new_req.diffusion_kv_metadata is not None and self.od_config.kv_transfer_config is not None:
                    new_state.extra["kv_computed_tokens"] = tuple(
                        seq.num_computed_tokens for seq in sched_new_req.diffusion_kv_metadata.sequences
                    )
                if self.kv_transfer_manager is not None:
                    state_req = copy.copy(sched_new_req.req)
                    state_req.sampling_params = new_state.sampling
                    self.kv_transfer_manager.receive_multi_kv_cache_distributed(
                        state_req,
                        cfg_kv_collect_func=getattr(self.od_config, "cfg_kv_collect_func", None),
                        target_device=self._target_device,
                    )
                self.state_cache[request_id] = new_state
                resolved.append(new_state)

            # process cached requests
            for request_id in scheduler_output.scheduled_cached_reqs.request_ids:
                state = self.state_cache.get(request_id)
                if state is None:
                    raise ValueError(f"Missing cached state for request {request_id}.")
                resolved.append(state)
            for state in resolved:
                context = scheduler_output.interaction_boundaries.get(state.request_id)
                if context is not None:
                    state.interaction_boundary = context
        except Exception:
            self.release_step_requests(new_request_ids)
            raise

        return resolved, new_request_ids

    def _prepare_batch_inputs(
        self,
        states: list[StepRequestState],
        new_request_ids: list[str],
        use_mixfusion: bool = False,
    ) -> tuple[list[StepRequestState], InputBatch | None, list[RunnerOutput]]:
        # process new reqs
        pipeline = self.pipeline
        assert pipeline is not None, "Model not loaded. Call load_model() first."
        prepared_states: list[StepRequestState] = []
        error_outputs: list[RunnerOutput] = []
        for state in states:
            self._drain_pending_latents(state)
            if state.request_id in new_request_ids or state.pending_chunk_boundary:
                # Everything that requires rank-synchronization must be called
                # inside a try, record the exception and handle with `_dit_any_rank_failed`.
                # Reason (example): An exception in ``_initialize_generator`` or
                # ``clear_pipeline_stage_durations`` on one rank would skip the
                # all-reduce here while every peer proceeds into it, and the
                # peers then hang on the NCCL collective until timeout.
                def _abort_prep_failure(per_req_exc: BaseException | None) -> None:
                    self._drain_pending_latents(state)
                    _abort_stepwise_prep(self.release_step_requests, state, error_outputs, per_req_exc)

                per_req_exc: BaseException | None = None
                try:
                    clear_pipeline_stage_durations(pipeline)
                    if state.request_id in new_request_ids:
                        if getattr(
                            state.sampling, "streaming_buffer_seconds", None
                        ) is not None and not supports_interaction_apply(pipeline):
                            raise ValueError("playback feedback requires an interactive chunked pipeline")
                        self._initialize_generator(state.sampling)
                        with track_prompt_embed_cache_stats(state.prompt_embed_cache_stats):
                            pipeline.prepare_encode(state)
                except Exception as exc:
                    per_req_exc = exc
                # Pipelines that do rank-0-only work (e.g. MiniMax H3
                # reference-video prep) must broadcast per-request failures
                # internally so downstream collectives stay in step; even so,
                # cross-check that every DiT rank agrees so a rank-local error
                # (or a future pipeline that omits the guard) does not leave
                # the process group half-way through a new request.
                if _dit_any_rank_failed(per_req_exc is not None):
                    _abort_prep_failure(per_req_exc)
                    continue
                # If the pipeline supports interaction, the interaction session initialization also needs to call
                # synchronized_monotonic_time(). Wrap in another try-block to not block on prepare_encode failures.
                try:
                    with track_prompt_embed_cache_stats(state.prompt_embed_cache_stats):
                        if supports_interaction_apply(pipeline):
                            pipe = cast(SupportsInteractionApply, pipeline)
                            if state.pending_chunk_boundary:
                                pipe.apply_interaction_at_chunk_boundary(state)
                                state.pending_chunk_boundary = False
                            elif state.chunk_index == 0:
                                assert self._interaction_coordinator is not None, (
                                    "Model not loaded. Call load_model() first."
                                )
                                state.interaction_chunk_metadata = (
                                    self._interaction_coordinator.maybe_prepare_initial_session(state, pipe)
                                )
                            pipe.prepare_next_chunk(state)
                            buffer_seconds = getattr(state.sampling, "streaming_buffer_seconds", None)
                            if buffer_seconds is not None and pipe.peek_chunk_media(state).duration_s > buffer_seconds:
                                raise ValueError("streaming_buffer_seconds must fit a complete media chunk")
                    merge_stage_durations(
                        state,
                        consume_pipeline_stage_durations(pipeline),
                    )
                except Exception as exc:
                    per_req_exc = exc
                if _dit_any_rank_failed(per_req_exc is not None):
                    _abort_prep_failure(per_req_exc)
                    continue
            prepared_states.append(state)

        if not prepared_states:
            return prepared_states, None, error_outputs
        input_batch = InputBatch.make_batch(
            prepared_states,
            cached_batch=getattr(self, "input_batch", None),
            use_mixfusion=use_mixfusion,
        )
        self.input_batch = input_batch
        return prepared_states, input_batch, error_outputs

    def _update_states_after(
        self,
        states: list[StepRequestState],
        input_batch: InputBatch,
        interrupted: bool = False,
    ) -> None:
        """Step-after update: clear cached state for completed request."""
        if not any(isinstance(state.latents, AsyncLatents) for state in states):
            if isinstance(input_batch.latents, list):
                input_batch.latents = [state.latents for state in states]
            else:
                gathered_latents = torch.cat([state.latents for state in states], dim=0)
                if (
                    input_batch.latents.size() == gathered_latents.size()
                    and input_batch.latents.dtype == gathered_latents.dtype
                    and input_batch.latents.device == gathered_latents.device
                ):
                    input_batch.latents.copy_(gathered_latents)
                else:
                    input_batch.latents = gathered_latents.clone()

            self.input_batch = input_batch
            scatter_latents(states, input_batch)

        batch = getattr(self, "input_batch", None)
        batch_ids = {state.request_id for state in getattr(batch, "states", ())}
        retired: list[str] = []
        orphan_states: list[StepRequestState] = []
        for state in states:
            if state.request_id not in self.state_cache:
                if state.request_id not in batch_ids:
                    orphan_states.append(state)
            elif not (interrupted or state.request_denoise_completed):
                continue
            retired.append(state.request_id)
        first_error: Exception | None = None

        def _record_error(exc: Exception, action: str, request_id: str) -> None:
            nonlocal first_error
            if first_error is None:
                first_error = exc
            else:
                logger.exception("Additional error %s for step request %s", action, request_id)

        for state in orphan_states:
            self._drain_and_release_step_state(state, _record_error)
        try:
            self.release_step_requests(retired)
        except Exception as exc:  # noqa: BLE001
            if first_error is None:
                first_error = exc
            else:
                logger.exception("Additional error releasing retired step requests")
        if first_error is not None:
            raise first_error

    def execute_stepwise(self, scheduler_output: DiffusionSchedulerOutput) -> BatchRunnerOutput:
        """Execute one step for one scheduled request and return runner output."""
        return self._execute_stepwise(
            scheduler_output,
            validate_kv_metadata=True,
            record_output_peak_memory=True,
        )

    def _execute_non_step_requests(self, scheduler_output: DiffusionSchedulerOutput) -> BatchRunnerOutput:
        """Run a complete legacy forward for requests excluded from step mode."""
        if scheduler_output.scheduled_cached_reqs.request_ids:
            raise ValueError("A non-step fallback batch cannot contain cached stepwise requests.")

        runner_outputs: list[RunnerOutput] = []
        for index, new_req in enumerate(scheduler_output.scheduled_new_reqs):
            try:
                result = self.execute_model(
                    new_req.req,
                    kv_prefetch_job=getattr(scheduler_output, "kv_prefetch_job", None) if index == 0 else None,
                    diffusion_kv_metadata=new_req.diffusion_kv_metadata,
                )
            except Exception as exc:
                logger.error(
                    "Non-step fallback execution failed for %s",
                    new_req.request_id,
                    exc_info=True,
                )
                # Keep client-error metadata, matching the stepwise path below.
                result = DiffusionOutput.from_exception(exc)

            step_index = getattr(new_req.req.sampling_params, "step_index", None)
            runner_outputs.append(
                RunnerOutput(
                    request_id=new_req.request_id,
                    step_index=0 if step_index is None else step_index,
                    finished=True,
                    result=result,
                )
            )
        return BatchRunnerOutput.from_list(runner_outputs)

    def _execute_stepwise(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        *,
        validate_kv_metadata: bool,
        record_output_peak_memory: bool,
        in_diffusion_kv_memory_profile: bool = False,
    ) -> BatchRunnerOutput:
        """Execute one step with explicit validation and profiling policy."""

        assert self.pipeline is not None, "Model not loaded. Call load_model() first."
        # A scheduler wave can release a previous stepwise request while it
        # admits a full-forward fallback request. Do this before dispatch so
        # the fallback does not bypass normal state/KV retirement.
        self._cleanup_finished_step_requests(scheduler_output)
        if not scheduler_output.scheduled_request_ids:
            return BatchRunnerOutput.from_list([])
        for new_req in scheduler_output.scheduled_new_reqs:
            validate_new_request_data_identity(new_req)
        non_step_requests = [
            new_req
            for new_req in scheduler_output.scheduled_new_reqs
            if not getattr(new_req.req, "use_step_execution", True)
        ]
        if non_step_requests:
            scheduled_request_count = len(scheduler_output.scheduled_new_reqs) + len(
                scheduler_output.scheduled_cached_reqs.request_ids
            )
            if len(non_step_requests) != scheduled_request_count:
                raise ValueError("Cannot mix stepwise and non-step fallback requests in one scheduler batch.")
            # This wave has no stepwise requests, so the previous batch cannot
            # be reused and must not keep its step tensors alive.
            self.input_batch = None
            return self._execute_non_step_requests(scheduler_output)
        for new_req in scheduler_output.scheduled_new_reqs:
            if validate_kv_metadata:
                self._validate_diffusion_kv_metadata(
                    request_id=new_req.req.request_id,
                    metadata=new_req.diffusion_kv_metadata,
                )
        if not self._supports_step_mode():
            raise ValueError("Current pipeline does not support step execution.")
        if self.od_config.cache_backend not in (None, "none"):
            if not (
                self.od_config.cache_backend == "cache_dit"
                and getattr(self.pipeline, "supports_step_cache_dit", False) is True
                and self.od_config.max_num_seqs == 1
                and len(scheduler_output.scheduled_request_ids) == 1
                and self.cache_backend is not None
                and self.cache_backend.is_enabled()
            ):
                raise ValueError("Step mode does not support cache_backend for this pipeline or batch.")
            if scheduler_output.scheduled_new_reqs:
                self._refresh_cache_for_requests([scheduler_output.scheduled_new_reqs[0].req], od_config=self.od_config)

        # Scheduler metadata is installed only for newly admitted requests;
        # cached requests continue to use the row installed on their first
        # step. Finished-state retirement is shared with full-forward
        # fallback dispatch above.
        installed_request_ids: list[str] = []
        try:
            for new_req in scheduler_output.scheduled_new_reqs:
                if new_req.diffusion_kv_metadata is not None:
                    self.install_diffusion_kv_metadata(new_req.diffusion_kv_metadata)
                    installed_request_ids.append(new_req.request_id)
            self._dispatch_step_resumes(scheduler_output)
            run_step = partial(
                self._execute_stepwise_core,
                record_output_peak_memory=record_output_peak_memory,
                in_diffusion_kv_memory_profile=in_diffusion_kv_memory_profile,
            )
            if self._groups_chunk_steps(scheduler_output):
                output = self._execute_grouped_chunk(scheduler_output, partial(run_step, agree_grouped_step=True))
            else:
                output = run_step(scheduler_output)
            self._apply_step_wait(scheduler_output, output)
            return output
        except Exception as exc:
            cleanup_error: Exception | None = None
            try:
                self.release_step_requests(scheduler_output.scheduled_request_ids)
            except Exception as cleanup_exc:  # noqa: BLE001
                cleanup_error = cleanup_exc
                logger.exception("Error releasing step requests after a failed step")
            if installed_request_ids:
                try:
                    self.remove_diffusion_kv_requests(installed_request_ids)
                except Exception as cleanup_exc:  # noqa: BLE001
                    if cleanup_error is None:
                        cleanup_error = cleanup_exc
                    logger.exception("Error removing diffusion KV after a failed step")
            if (
                isinstance(exc, DiffusionRequestAbortedError)
                and getattr(self.pipeline, "supports_step_cancellation", False) is True
            ):
                if cleanup_error is not None:
                    raise cleanup_error from exc
                logger.info("Stopped cancelled diffusion step for %s", scheduler_output.scheduled_request_ids)
                return BatchRunnerOutput.from_list(
                    [
                        RunnerOutput(
                            request_id=request_id,
                            step_index=None,
                            finished=True,
                            result=DiffusionOutput(aborted=True, abort_message=str(exc)),
                        )
                        for request_id in scheduler_output.scheduled_request_ids
                    ]
                )
            raise

    def _dispatch_step_resumes(self, scheduler_output: DiffusionSchedulerOutput) -> None:
        """Let the pipeline install the input each woken request resumes with.

        The scheduler owns the wait deadline and chooses the wake reason. This
        runs before the step builds its batch and inside any binding a runner
        subclass wraps around the call. A failure propagates to the stepwise
        exception path, which releases the scheduled requests.
        """
        if not scheduler_output.step_resumes:
            return
        resume = getattr(self.pipeline, "ar_diffusion_resume_step", None)
        if not callable(resume):
            raise RuntimeError("Pipeline requested a step wait without a resume hook")
        for request_id, reason in scheduler_output.step_resumes.items():
            resume(self.state_cache[request_id], reason)

    def _apply_step_wait(self, scheduler_output: DiffusionSchedulerOutput, output: BatchRunnerOutput) -> None:
        """Ask the pipeline whether each request that emitted a clean chunk waits before the next one."""
        wait_hook = getattr(self.pipeline, "ar_diffusion_step_wait", None)
        if not callable(wait_hook):
            return
        for request_id in scheduler_output.scheduled_request_ids:
            state = self.state_cache.get(request_id)
            request_output = output.get_request_output(request_id)
            if (
                state is not None
                and request_output is not None
                and not request_output.finished
                and request_output.result is not None
                and not request_output.result.error
            ):
                request_output.wait_for_interaction = wait_hook(state)

    def _groups_chunk_steps(self, scheduler_output: DiffusionSchedulerOutput) -> bool:
        """Policy: does this stepwise call run the scheduled request's chunk to its boundary?

        Only on a runner that opts in, for a lone streaming request of a
        pipeline that declares ``supports_chunk_step_grouping``. The step that
        reaches the chunk boundary is left for a fresh call. This lets the
        scheduler process an interaction that arrived during the grouped work
        before the pipeline applies interactions and prepares the next chunk.

        This can only reduce interaction latency for chunks with at least two
        denoise steps. A one-step chunk has no pre-boundary step at which to
        yield, so it retains the baseline one-call interaction latency.
        """
        return (
            self._chunk_step_grouping
            and bool(self.od_config.streaming_output)
            and len(scheduler_output.scheduled_request_ids) == 1
            and supports_chunk_step_grouping(self.pipeline)
        )

    def _execute_grouped_chunk(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        run_step: Callable[[DiffusionSchedulerOutput], BatchRunnerOutput],
    ) -> BatchRunnerOutput:
        """Run the single-step core once, then repeatedly up to the step before the chunk boundary.

        Further steps of the request's current chunk use a continuation of the
        scheduler output: the request is presented as a cached request, with
        nothing to admit or retire and none of the wave's one-time connector,
        resume or interaction-boundary fields, so every further step is what
        the next scheduler cycle would have asked for. Grouping steps this way
        drops the scheduler/executor round trips between them.

        The final step is deliberately not grouped. Returning at the
        penultimate step gives the scheduler an opportunity to process RPCs
        before the next call reaches the chunk boundary. One-step chunks have
        no penultimate step, so their boundary remains part of the first call.

        The loop stops at the first call that emits a result (a chunk or an
        error), finishes the request, or leaves it without state; the core
        already handles a mid-chunk failure or interrupt by finishing the
        request with an error and dropping its state.
        """
        (request_id,) = scheduler_output.scheduled_request_ids
        initial_state = self.state_cache.get(request_id)
        previous_step_in_chunk = initial_state.step_in_chunk if initial_state is not None else None
        output = run_step(scheduler_output)
        continuation = DiffusionSchedulerOutput(
            step_id=scheduler_output.step_id,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(request_ids=[request_id]),
            finished_req_ids=set(),
            num_running_reqs=scheduler_output.num_running_reqs,
            num_waiting_reqs=scheduler_output.num_waiting_reqs,
            use_mixfusion=scheduler_output.use_mixfusion,
        )

        def _release_grouped_request(req_id: str) -> None:
            self.release_step_requests([req_id])
            if self.od_config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER:
                self.remove_diffusion_kv_requests([req_id])

        return advance_chunk(
            request_id,
            self.state_cache,
            output,
            partial(run_step, continuation),
            previous_step=previous_step_in_chunk,
            release_request=_release_grouped_request,
        )

    def _step_execution_batch(self, states: Sequence[StepRequestState]) -> ExecutionBatch:
        """Describe independent step members before packing model-specific tensors."""
        members = []
        for state in states:
            if state.latents is None:
                raise RuntimeError(f"Stepwise request {state.request_id} has no latent state.")
            members.append(
                BatchMember(
                    request_id=state.request_id,
                    position=(state.chunk_index, state.step_in_chunk, state.step_index),
                    inputs=state,
                    kv_view=None,
                    rows=int(state.latents.shape[0]),
                )
            )
        return ExecutionBatch(tuple(members))

    @staticmethod
    def _is_stepwise_peak_memory_rank() -> bool:
        if not torch.distributed.is_initialized():
            return True
        if is_pp_group_initialized() and get_pipeline_parallel_world_size() > 1:
            from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

            from vllm_omni.diffusion.distributed.parallel_state import (
                get_classifier_free_guidance_rank,
                get_data_parallel_rank,
                get_sequence_parallel_rank,
                is_pipeline_last_stage,
            )

            return (
                is_pipeline_last_stage()
                and get_tensor_model_parallel_rank() == 0
                and get_sequence_parallel_rank() == 0
                and get_classifier_free_guidance_rank() == 0
                and get_data_parallel_rank() == 0
            )
        return torch.distributed.get_rank() == 0

    def _execute_stepwise_core(
        self,
        scheduler_output: DiffusionSchedulerOutput,
        *,
        record_output_peak_memory: bool,
        in_diffusion_kv_memory_profile: bool = False,
        agree_grouped_step: bool = False,
    ) -> BatchRunnerOutput:
        """Run the denoise step after metadata admission and row installation."""

        world_group = get_chunk_consensus_world_group() if agree_grouped_step else None
        with _inference_context(self.od_config), ExitStack() as stack:
            pipeline = self.pipeline
            assert pipeline is not None, "Model not loaded. Call load_model() first."
            had_active_states = bool(self.state_cache)
            states, new_request_ids = self._update_states(scheduler_output)
            check_abort = getattr(pipeline, "supports_step_cancellation", False) is True
            if check_abort:
                stack.enter_context(request_cancellation_scope([state.cancellation_signal for state in states]))
                if new_request_ids:
                    check_request_cancellation()
            attention_schedule = batch_attention_schedule(state.attention_schedule for state in states)
            sigma_schedule = batch_attention_sigma_schedule(state.attention_sigma_schedule for state in states)
            is_primary = self._is_stepwise_peak_memory_rank()
            if (
                record_output_peak_memory
                and new_request_ids
                and not had_active_states
                and is_primary
                and current_omni_platform.is_available()
            ):
                current_omni_platform.reset_peak_memory_stats()
            states, input_batch, runner_output_list = self._prepare_batch_inputs(
                states, new_request_ids, getattr(scheduler_output, "use_mixfusion", False)
            )
            grouped_aborted = False
            if input_batch is None:
                return BatchRunnerOutput.from_list(runner_output_list)
            attn_metadata: dict[str, Any] = {}
            step_cache_stats = states[0].prompt_embed_cache_stats
            if len(states) > 1:
                step_cache_stats = new_prompt_embed_cache_stats() if self._execution_summary_enabled() else None

            kv_backend = getattr(self, "diffusion_kv_backend", None)
            paged_kv_runtime = kv_backend if getattr(kv_backend, "paged_attention_adapter", None) is not None else None
            with set_forward_context(
                vllm_config=self.vllm_config,
                omni_diffusion_config=self.od_config,
                attn_metadata=attn_metadata,
                paged_kv_runtime=paged_kv_runtime,
                in_diffusion_kv_memory_profile=in_diffusion_kv_memory_profile,
            ):
                clear_pipeline_stage_durations(pipeline)
                execution_batch = self._step_execution_batch(states)
                input_batch.execution_batch = execution_batch
                with (
                    _attention_schedule_scope(attention_schedule, sigma_schedule),
                    track_prompt_embed_cache_stats(step_cache_stats),
                ):
                    driver = getattr(pipeline, "mixfusion_driver", None)
                    if getattr(input_batch, "use_mixfusion", False) and driver is None:
                        raise RuntimeError("Scheduler requested MixFusion without an installed driver")
                    sample_results = None
                    if driver is not None:
                        # The driver forwards dense batches to the same
                        # ``denoise_step`` and arms the approved packed path.
                        noise_pred = driver.run(input_batch, states, pipeline.denoise_step)
                    elif isinstance(pipeline, SupportsSamplingStep) and pipeline.denoise_step_updates_state:
                        sample_results = pipeline.denoise_step(input_batch, states=states)
                        if set(sample_results) != {state.request_id for state in states}:
                            raise ValueError("denoise_step must return a result for every active request")
                        noise_pred = None
                    else:
                        noise_pred = pipeline.denoise_step(input_batch, states=states)
                if len(states) > 1 and step_cache_stats is not None and any(step_cache_stats.values()):
                    for state in states:
                        state.prompt_embed_cache_stats = None
                denoise_stage_durations = consume_pipeline_stage_durations(pipeline)
                for state in states:
                    merge_stage_durations(
                        state,
                        denoise_stage_durations,
                    )

                pipeline_interrupted = getattr(pipeline, "interrupt", False)
                if noise_pred is None and pipeline_interrupted:
                    for state in states:
                        runner_output_list.append(
                            RunnerOutput(
                                request_id=state.request_id,
                                step_index=state.step_index,
                                finished=True,
                                result=DiffusionOutput(error="stepwise denoise interrupted"),
                            )
                        )

                else:
                    member_outputs = (
                        execution_batch.split_rows(noise_pred)
                        if noise_pred is not None and not isinstance(noise_pred, list)
                        else None
                    )
                    for req_idx, req in enumerate(states):
                        if req.latents is None:
                            raise RuntimeError(f"Stepwise request {req.request_id} has no latent state.")
                        scheduler_exc: Exception | None = None
                        should_decode = False
                        streaming_media_duration = 0.0
                        streaming_next_media_duration = 0.0
                        if hasattr(pipeline, "_pp_feedback_pending"):
                            pipeline._pp_feedback_pending = None
                        scheduler_step_completed = False
                        try:
                            if sample_results is not None:
                                error = sample_results[req.request_id]
                                if error is not None:
                                    raise error
                            else:
                                if isinstance(noise_pred, list):
                                    req_noise_pred = noise_pred[req_idx] if noise_pred is not None else None
                                else:
                                    req_noise_pred = (
                                        member_outputs[req.request_id] if member_outputs is not None else None
                                    )
                                with track_prompt_embed_cache_stats(req.prompt_embed_cache_stats):
                                    pipeline.step_scheduler(req, req_noise_pred)
                            scheduler_step_completed = True
                            req.num_completed_steps += 1
                            if self.od_config.streaming_output:
                                should_decode = req.chunk_denoise_completed or req.request_denoise_completed
                            else:
                                should_decode = req.denoise_completed

                            if should_decode:
                                if getattr(req.sampling, "streaming_buffer_seconds", None) is not None:
                                    streaming_media_duration = (
                                        cast(SupportsInteractionApply, pipeline).peek_chunk_media(req).duration_s
                                    )
                                clear_pipeline_stage_durations(pipeline)
                        except Exception as exc:
                            if world_group is not None and isinstance(exc, DiffusionRequestAbortedError):
                                raise
                            scheduler_exc = exc

                        if world_group is not None:
                            any_decode, any_skip_decode, any_scheduler_failed = sync_chunk_step_decision(
                                world_group,
                                local_proceed=scheduler_exc is None and should_decode,
                                local_failed=scheduler_exc is not None,
                            )
                            if any_scheduler_failed and scheduler_exc is None:
                                grouped_aborted = True
                                runner_output_list.append(
                                    RunnerOutput(request_id=req.request_id, step_index=req.step_index, finished=True)
                                )
                                continue
                            if not any_scheduler_failed and any_decode and any_skip_decode:
                                scheduler_exc = RuntimeError(
                                    f"Stepwise chunk decode diverged across ranks for request {req.request_id}"
                                )

                        try:
                            if scheduler_exc is not None:
                                raise scheduler_exc
                            result: DiffusionOutput | None = None
                            if should_decode:
                                decode_exc: Exception | None = None
                                try:
                                    with track_prompt_embed_cache_stats(req.prompt_embed_cache_stats):
                                        result = pipeline.post_decode(req)
                                    if result is not None and result.error is None:
                                        result = self._prepare_output_for_transport(result, req.sampling)
                                        self._attach_stepwise_metadata(req, result)
                                except Exception as exc:
                                    if world_group is not None and isinstance(exc, DiffusionRequestAbortedError):
                                        raise
                                    decode_exc = exc

                                local_decode_failed = decode_exc is not None or (
                                    result is not None and result.error is not None
                                )
                                if agree_grouped_step and local_decode_failed:
                                    grouped_aborted = True
                                # Post-decode boundary hooks and stage-payload publishing run collectives,
                                # so every rank must agree that decode succeeded before entering them.
                                if world_group is not None:
                                    _, _, any_decode_failed = sync_chunk_step_decision(
                                        world_group,
                                        local_proceed=not local_decode_failed,
                                        local_failed=local_decode_failed,
                                    )
                                    if any_decode_failed:
                                        grouped_aborted = True
                                        if decode_exc is not None:
                                            raise decode_exc
                                        runner_output_list.append(
                                            RunnerOutput(
                                                request_id=req.request_id,
                                                step_index=req.step_index,
                                                finished=True,
                                                result=result if local_decode_failed else None,
                                            )
                                        )
                                        continue
                                elif decode_exc is not None:
                                    raise decode_exc

                                if result is not None and result.error is None:
                                    if supports_interaction_apply(pipeline) and not req.request_denoise_completed:
                                        if getattr(req.sampling, "streaming_buffer_seconds", None) is not None:
                                            req.pending_chunk_boundary = True
                                            pipe = cast(SupportsInteractionApply, pipeline)
                                            streaming_next_media_duration = pipe.peek_chunk_media(req).duration_s
                                        else:
                                            pipe = cast(SupportsInteractionApply, pipeline)
                                            with track_prompt_embed_cache_stats(req.prompt_embed_cache_stats):
                                                pipe.apply_interaction_at_chunk_boundary(req)
                                                pipe.prepare_next_chunk(req)
                            # finished should be computed after post_decode() advanced chunk_index
                            finished = (
                                req.request_denoise_completed
                                if self.od_config.streaming_output
                                else req.denoise_completed
                            )
                            if finished and result is not None and result.error is None:
                                self._maybe_empty_cache_before_stage_end([req], [result])
                                self._maybe_send_stage_payload([req], [result])  # type: ignore[list-item]
                            runner_output_list.append(
                                RunnerOutput(
                                    request_id=req.request_id,
                                    step_index=req.step_index,
                                    finished=finished,
                                    result=result,
                                    streaming_media_duration=streaming_media_duration,
                                    streaming_next_media_duration=streaming_next_media_duration,
                                )
                            )
                        except Exception as per_req_exc:
                            if (world_group is not None or check_abort) and isinstance(
                                per_req_exc, DiffusionRequestAbortedError
                            ):
                                raise
                            if self._breaks_pp_feedback_pairing(pipeline, req, scheduler_step_completed):
                                raise
                            if agree_grouped_step:
                                grouped_aborted = True
                            else:
                                self._drain_pending_latents(req)
                                self.state_cache.pop(req.request_id, None)
                            logger.error(
                                "Stepwise per-request error for %s: %s",
                                req.request_id,
                                per_req_exc,
                                exc_info=True,
                            )
                            runner_output_list.append(
                                RunnerOutput(
                                    request_id=req.request_id,
                                    step_index=req.step_index,
                                    finished=True,
                                    result=DiffusionOutput.from_exception(per_req_exc),
                                )
                            )

                    if agree_grouped_step and grouped_aborted:
                        return BatchRunnerOutput.from_list(runner_output_list)
                    if isinstance(noise_pred, list):
                        expected = len(states)
                        if len(noise_pred) != expected:
                            raise ValueError(
                                f"Stepwise noise_pred list has {len(noise_pred)} entries, expected {expected}."
                            )
                    # Tensor rows are validated by ``split_rows`` above.
                if is_primary and record_output_peak_memory:
                    batch_peak_memory_mb = self._sample_peak_memory_mb()
                    states_by_id = {state.request_id: state for state in states}
                    for state in states:
                        state.peak_memory_mb = max(state.peak_memory_mb, batch_peak_memory_mb)
                    for runner_output in runner_output_list:
                        if runner_output.result is None:
                            continue
                        matched_state = states_by_id.get(runner_output.request_id)
                        if matched_state is None:
                            continue
                        runner_output.result.peak_memory_mb = max(
                            runner_output.result.peak_memory_mb,
                            matched_state.peak_memory_mb,
                        )

                terminal_request_ids = [
                    runner_output.request_id for runner_output in runner_output_list if runner_output.finished
                ]
                try:
                    self._update_states_after(states, input_batch, pipeline_interrupted)
                finally:
                    self._remove_paged_kv_requests(terminal_request_ids)

                return BatchRunnerOutput.from_list(runner_output_list)

    def submit_interaction(
        self,
        request_id: str,
        interaction: OmniInteractionPrompt,
    ) -> None:
        """Route a midway interaction through the pipeline interaction coordinator."""
        assert self.pipeline is not None and self._interaction_coordinator is not None, (
            "Model not loaded. Call load_model() first."
        )
        if not self.od_config.streaming_output:
            raise ValueError("submit_interaction requires streaming_output=True")
        if not self._supports_step_mode():
            raise ValueError("submit_interaction requires step execution support")

        state = self.state_cache.get(request_id)
        if state is None:
            raise ValueError(f"No active request state for interaction: {request_id!r}")

        event = interaction["event"]
        parts: list[tuple[str, InteractionPayload]] = []
        prompt = event.get("prompt")
        if prompt is not None:
            parts.append(("prompt", {"prompt": prompt}))
        multi_modal_data = event.get("multi_modal_data")
        if multi_modal_data:
            parts.extend(
                (str(modality), cast(InteractionPayload, payload)) for modality, payload in multi_modal_data.items()
            )

        received_at = interaction.get("received_at", time.monotonic())
        if (
            isinstance(received_at, bool)
            or not isinstance(received_at, (int, float))
            or not math.isfinite(received_at)
            or received_at < 0
        ):
            raise ValueError("interaction received_at must be finite and non-negative")
        self._interaction_coordinator.enqueue_parts(
            state,
            parts=parts,
            event_id=interaction["event_id"],
            received_at=float(received_at),
            transition_chunks=interaction.get("transition_chunks"),
        )
