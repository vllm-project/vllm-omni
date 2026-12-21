# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Diffusion Worker for vLLM-Omni.

Handles GPU infrastructure initialization and delegates model operations
to DiffusionModelRunner.
"""

from __future__ import annotations

import errno
import gc
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import traceback
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import zmq
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.logging import LoggingConfig
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.distributed.parallel_state import get_ep_group, get_tp_group
from vllm.logger import configure_logging, init_logger
from vllm.profiler.wrapper import CudaProfilerWrapper, WorkerProfiler
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.utils.mem_utils import GiB_bytes, MemorySnapshot, format_gib, memory_profiling
from vllm.utils.system_utils import decorate_logs, set_process_title
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.worker.utils import request_memory
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_omni.diffusion.data import (
    AsyncDiffusionOutput,
    AsyncOutputKind,
    DiffusionOutput,
    OmniACK,
    OmniDiffusionConfig,
    OmniSleepTask,
    OmniWakeTask,
    RpcReply,
)
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.kv_connector import (
    init_worker_kv_connector,
    shutdown_kv_connector,
)
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata
from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
from vllm_omni.diffusion.distributed.parallel_state import (
    BorrowedWorld,
    destroy_distributed_env,
    destroy_model_parallel,
    get_cfg_group,
    get_dp_group,
    get_fs_group,
    get_hsdp_replicate_group,
    get_pp_group,
    get_sp_group,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
    model_parallel_is_initialized,
    validate_hccl_overlap_config,
    warmup_device_communicators,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.ipc import (
    DIFFUSION_RPC_RESULT_ENVELOPE,
    StreamingVideoSHM,
    pack_diffusion_output_shm,
    payload_carries_typed_media,
    release_pinned_d2h_buffer,
)
from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager, LoRABackend
from vllm_omni.diffusion.registry import get_diffusion_ir_op_priority_func
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.request_streaming import request_chunk_transport
from vllm_omni.diffusion.sched.interface import (
    DiffusionSchedulerOutput,
    KVPrefetchJob,
    NewRequestData,
    validate_new_request_data_identity,
)
from vllm_omni.diffusion.utils.pipeline_utils import validate_custom_pipeline_config
from vllm_omni.diffusion.vae_tile_admission import VaeTileBudget
from vllm_omni.diffusion.vae_tile_runtime import GateClosure, VaeTileDrainTimeoutError
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config, resolve_diffusion_moe_lora_token_capacity
from vllm_omni.diffusion.weight_management.startup import (
    clear_process_weight_backend,
    is_unified,
    parse_weight_backend,
    set_process_weight_backend,
)
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner, WorkerMemoryPools
from vllm_omni.diffusion.worker.utils import (
    BaseRunnerOutput,
    BatchRunnerOutput,
    _close_vae_tile_runtime,
    _leases_vae_tile_submission,
    _resume_vae_tiles,
    _vae_tile_drain_hooks,
    _vae_tile_mutation,
    _vae_tile_runtime_of,
    _vae_tile_submission,
)
from vllm_omni.engine.stage_client import WEIGHT_TRANSFER_RPC_METHODS
from vllm_omni.engine.stage_init_utils import set_death_signal
from vllm_omni.errors import WeightUpdateConflictError
from vllm_omni.inputs.data import OmniInteractionPrompt
from vllm_omni.lora.request import LoRARequest
from vllm_omni.platforms import current_omni_platform
from vllm_omni.profiler import OmniTorchProfilerWrapper, create_omni_profiler
from vllm_omni.worker.gpu_memory_utils import get_process_gpu_memory

if TYPE_CHECKING:
    from multiprocessing.synchronize import Event

    from vllm.config.logging import LogLevel
    from vllm.distributed.weight_transfer.base import WeightTransferEngine

    from vllm_omni.diffusion.mixfusion.scheduling import MixFusionCapability
    from vllm_omni.distributed.weight_sharing.worker_registry import ConsumerWorkerRegistry

logger = init_logger(__name__)

_ASYNC_OUTPUT_THREAD_JOIN_TIMEOUT_S = 10.0
_SIGNAL_ASYNC_OUTPUT_THREAD_JOIN_TIMEOUT_S = 1.0
# Maximum time (in seconds) to wait for pending background D2H / SHM packing
# to drain before the worker executes memory-releasing lifecycle tasks
# (e.g. during sleep/wake transitions). This barrier prevents device tensors
# from being freed while the side CUDA stream is still actively reading them.
_ASYNC_OUTPUT_DRAIN_TIMEOUT_S = 10.0

# Worker entry points that release device memory. Background D2H/SHM packing
# still reads model output tensors, so it must finish before these run.
_MEMORY_RELEASING_METHODS = frozenset({"sleep", "handle_sleep_task"})
_REQUEST_CHUNK_EXECUTE_METHODS = frozenset({"execute_model", "execute_model_batch"})


@dataclass
class _AsyncOutputJob:
    """One background D2H/SHM pack.

    Final outputs stay ``OUTPUT_READY``. ``CHUNK_READY`` jobs are intermediate
    media and must not send ``COMPUTE_DONE``.
    """

    output: Any
    async_output_id: str
    gpu_event: Any = None
    kind: AsyncOutputKind = AsyncOutputKind.OUTPUT_READY
    request_id: str | None = None
    chunk_index: int | None = None


def _coerce_async_output_job(item: Any) -> _AsyncOutputJob:
    """Accept the historical ``(output, async_output_id, gpu_event)`` tuple."""
    if isinstance(item, _AsyncOutputJob):
        return item
    output, async_output_id, gpu_event = item
    return _AsyncOutputJob(output=output, async_output_id=async_output_id, gpu_event=gpu_event)


def _cleanup_after_execution_error(exc: Exception) -> None:
    """Release device tensors retained by a failed execution traceback."""
    exc.__traceback__ = None
    try:
        gc.collect()
        current_omni_platform.empty_cache()
    except Exception:
        logger.warning("Failed to release device memory after an execution error", exc_info=True)


def _all_gather_rank_values(value: Any) -> list[Any]:
    if not dist.is_available() or not dist.is_initialized():
        return [value]
    values: list[Any] = [None] * dist.get_world_size()
    # Object collectives are control-plane traffic. Using the default NCCL
    # group serializes them through temporary CUDA tensors, adding pointless
    # H2D/DtoH copies to every rank-wide status check. Reuse the world
    # coordinator's Gloo group, as vLLM does for CPU metadata collectives.
    dist.all_gather_object(values, value, group=get_world_group().cpu_group)
    return values


def _run_and_gather_rank_values(operation: str, func: Callable[[], Any]) -> list[Any]:
    """Run one rank-local probe without stranding peers on local failure."""

    try:
        local_result = (True, func())
    except Exception as exc:
        logger.exception("%s failed on this Worker rank", operation)
        local_result = (False, f"{type(exc).__name__}: {exc}")

    rank_results = _all_gather_rank_values(local_result)
    failures = [f"rank {rank}: {result}" for rank, (ok, result) in enumerate(rank_results) if not ok]
    if failures:
        raise RuntimeError(f"{operation} failed on " + "; ".join(failures))
    return [result for _, result in rank_results]


def _setup_diffusion_worker_proc_title_and_log_prefix(
    enable_ep: bool,
    use_hsdp: bool,
    hsdp_replicate_size: int = 1,
    set_proc_title: bool = True,
) -> None:
    """Set the worker process title and log prefix from initialized groups.

    ``set_proc_title=False`` keeps the worker log prefix but leaves the current
    process title untouched. The UniProc executor runs the worker inline in the
    engine/API-server process, so renaming it to ``vLLM-Omni::DiffusionWorker``
    would misidentify the serving process (and let process-kill fault injection
    hit the API server itself); only dedicated worker processes (mp/ray) adopt
    the title.
    """
    process_name = "DiffusionWorker"
    if model_parallel_is_initialized():
        dp_group = get_dp_group()
        pp_group = get_pp_group()
        sp_group = get_sp_group()
        cfg_group = get_cfg_group()
        tp_group = get_tp_group()

        if dp_group.world_size > 1:
            process_name += f"_DP{dp_group.rank_in_group}"
        if pp_group.world_size > 1:
            process_name += f"_PP{pp_group.rank_in_group}"
        if sp_group.world_size > 1:
            process_name += f"_SP{sp_group.rank_in_group}"
        if cfg_group.world_size > 1:
            process_name += f"_CFG{cfg_group.rank_in_group}"
        if tp_group.world_size > 1:
            process_name += f"_TP{tp_group.rank_in_group}"
        if use_hsdp:
            fs_group = get_fs_group()
            if fs_group.world_size > 1:
                process_name += f"_FS{fs_group.rank_in_group}"
            if hsdp_replicate_size > 1:
                replicate_group = get_hsdp_replicate_group()
                if replicate_group.world_size > 1:
                    process_name += f"_RP{replicate_group.rank_in_group}"
        if enable_ep:
            ep_group = get_ep_group()
            if ep_group.world_size > 1:
                process_name += f"_EP{ep_group.rank_in_group}"

    if set_proc_title:
        set_process_title(name=process_name, prefix="vLLM-Omni")
    decorate_logs(process_name)


@contextmanager
def _force_cutlass_fp8_linear_kernel(quant_config: object | None) -> Iterator[None]:
    import vllm.model_executor.layers.quantization.modelopt as vllm_modelopt

    # vLLM #49381 replaced the per-format ModelOpt linear methods with the
    # generic ``ModelOptLinearMethod`` and removed the ``LinearMethodCls``
    # attributes this used to match on. The same two formats are identified by
    # the ModelOpt quant-algo string carried on the config
    # (``ModelOptQuantConfigBase.quant_method``): "FP8" used to select
    # ``ModelOptFp8LinearMethod`` and "FP8_PER_CHANNEL_PER_TOKEN" used to select
    # ``ModelOptFp8PcPtLinearMethod``. "FP8_PB_WO" / "NVFP4" / "W4A16_NVFP4"
    # were never matched here and still are not.
    quant_algo = getattr(quant_config, "quant_method", None)
    if quant_algo in ("FP8", "FP8_PER_CHANNEL_PER_TOKEN"):
        from vllm.platforms import current_platform

        if current_platform.is_cuda() and current_platform.has_device_capability(89):
            from vllm.model_executor.kernels.linear.fp8 import CutlassFp8LinearKernel

            original_init_fp8_linear_kernel = vllm_modelopt.init_fp8_linear_kernel

            def init_fp8_linear_kernel_with_cutlass(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("force_kernel", CutlassFp8LinearKernel)
                return original_init_fp8_linear_kernel(*args, **kwargs)

            vllm_modelopt.init_fp8_linear_kernel = init_fp8_linear_kernel_with_cutlass
            logger.info("Using CUTLASS FP8 linear kernels for this ModelOpt FP8 diffusion stage.")
            try:
                yield
            finally:
                vllm_modelopt.init_fp8_linear_kernel = original_init_fp8_linear_kernel
            return

    yield


def _stable_config_repr(value: Any, depth: int = 0) -> str:
    """Process-independent text for a config value (default object reprs embed memory addresses)."""
    import dataclasses

    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if depth > 4:
        return type(value).__qualname__
    if isinstance(value, dict):
        items = sorted((str(k), _stable_config_repr(v, depth + 1)) for k, v in value.items())
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_config_repr(v, depth + 1) for v in value) + "]"
    if isinstance(value, (set, frozenset)):
        return "{" + ",".join(sorted(_stable_config_repr(v, depth + 1) for v in value)) + "}"
    get_name = getattr(value, "get_name", None)
    if callable(get_name):
        # A quantization config: its method and the layers it skips, not runtime state the model load adds to it.
        try:
            name = get_name()
        except Exception:
            name = None
        skipped = next(
            (getattr(value, a) for a in ("ignored_layers", "ignore", "modules_to_not_convert") if hasattr(value, a)),
            None,
        )
        method, skip = _stable_config_repr(name, depth + 1), _stable_config_repr(skipped, depth + 1)
        return f"{type(value).__qualname__}({method},{skip})"
    if dataclasses.is_dataclass(value):
        attrs = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    else:
        attrs = {k: v for k, v in vars(value).items() if not k.startswith("_")} if hasattr(value, "__dict__") else {}
    body = ",".join(f"{k}={_stable_config_repr(v, depth + 1)}" for k, v in sorted(attrs.items()))
    return f"{type(value).__qualname__}({body})"


def _flashinfer_autotune_cache_path(od_config: OmniDiffusionConfig, rank: int) -> str:
    """Per-rank FlashInfer autotune cache file for this diffusion stage.

    The key covers what changes the GEMM shapes and kernels a rank runs: the model, its quantization, the dtype and
    the parallel layout. FlashInfer itself records the GPU and library versions in the file and rejects a file
    written under a different environment; ``_load_flashinfer_autotune_cache`` then moves this worker to an
    environment-specific sibling path, because FlashInfer also refuses to overwrite the other environment's file.
    """
    import hashlib

    import vllm.envs as envs

    key_src = "|".join(
        _stable_config_repr(part)
        for part in (
            od_config.model,
            od_config.quantization_config,
            od_config.dtype,
            od_config.num_gpus,
            od_config.parallel_config,
        )
    )
    key = hashlib.sha256(key_src.encode()).hexdigest()[:16]
    return os.path.join(envs.VLLM_CACHE_ROOT, "flashinfer_autotune", "diffusion", key, f"rank{rank}.json")


def _flashinfer_autotune_env_tag() -> str:
    """Short fingerprint of the GPU and library versions a tuned tactic is only valid for.

    FlashInfer's own metadata is used when it can be read, so the tag changes exactly when FlashInfer
    would reject the cache file; otherwise the library version, the CUDA version and the device name
    stand in for it.
    """
    import hashlib

    try:
        from flashinfer.autotuner.autotuner import _collect_metadata

        fingerprint = _stable_config_repr(dict(_collect_metadata()))
    except Exception:
        import flashinfer
        from vllm.platforms import current_platform

        fingerprint = _stable_config_repr(
            (
                getattr(flashinfer, "__version__", "unknown"),
                getattr(torch.version, "cuda", None),
                current_platform.get_device_name(),
            )
        )
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:8]


def _flashinfer_autotune_env_cache_path(cache_path: str) -> str:
    """Sibling of ``cache_path`` for this GPU / library environment."""
    base, ext = os.path.splitext(cache_path)
    return f"{base}.env-{_flashinfer_autotune_env_tag()}{ext}"


def _device_capability_at_least(capability: int) -> bool:
    from vllm.platforms import current_platform

    return bool(current_platform.has_device_capability(capability))


def _flashinfer_autotune_wanted(od_config: Any) -> bool:
    """Resolve ``diffusion_flashinfer_autotune``: True / False are explicit; None (default) means auto.

    Auto turns it on for CUDA SM100+ with FlashInfer installed. That is where vLLM routes diffusion
    GEMMs through FlashInfer (MXFP8 linears, per-tensor-activation FP8 linears) and where tuned
    tactics measurably beat the heuristic (B200 MXFP8 Wan2.2: 1.19x); on SM90 the heuristic already
    matches. Online per-token FP8 runs on CUTLASS, so auto mode tunes nothing there.
    """
    setting = getattr(od_config, "diffusion_flashinfer_autotune", None)
    if setting is False or not current_omni_platform.is_cuda():
        return False
    from vllm.utils.flashinfer import has_flashinfer

    if not has_flashinfer():
        if setting:
            logger.warning_once("diffusion_flashinfer_autotune is set but FlashInfer is not installed; ignoring it.")
        return False
    if setting is None:
        if not _device_capability_at_least(100):
            return False
        logger.info_once(
            "FlashInfer autotune auto-enabled for this diffusion stage (CUDA SM100+); the first request of each "
            "new shape is slower while it tunes. Disable with --no-diffusion-flashinfer-autotune."
        )
    return True


def _flashinfer_tune_signature(request: Any) -> str:
    """Text for the shapes a request makes the forward run.

    The scheduler's batch-compatibility key already collects everything that has to be homogeneous for
    requests to share a forward -- output geometry, outputs per prompt, CFG, LoRA and the pipeline's own
    condition key (Qwen-Image's reference-image sizes, Wan's image condition) -- which is also what sets
    the GEMM shapes that forward runs.

    Prompt-dependent rows are not part of it: text embeddings are padded to the longest prompt of the
    batch, so no single request's admission data predicts them. GEMMs on those rows keep FlashInfer's
    heuristic tactic (a cache miss falls back, it does not fail).
    """
    try:
        from vllm_omni.diffusion.sched.request_scheduler import build_request_batch_sampling_params_key

        key: Any = build_request_batch_sampling_params_key(request)
    except Exception:
        # Request shapes the key builder does not accept (older callers, test stubs): fall back to the
        # geometry and condition identity that are always readable.
        sampling_params = getattr(request, "sampling_params", request)
        cfg = any((getattr(sampling_params, name, None) or 0) > 1 for name in ("guidance_scale", "true_cfg_scale"))
        key = (
            *(
                getattr(sampling_params, name, None)
                for name in ("height", "width", "num_frames", "resolution", "num_outputs_per_prompt")
            ),
            cfg,
            getattr(request, "batch_compatibility_key", None),
        )
    return _stable_config_repr(key)


def _get_mem_allocator_instance() -> Any:
    from vllm.device_allocator import get_mem_allocator_instance

    return get_mem_allocator_instance()


def _resolve_ir_op_priority(od_config: OmniDiffusionConfig, vllm_config: VllmConfig) -> Any:
    ir_op_priority = current_omni_platform.get_default_ir_op_priority(vllm_config)
    ir_op_priority_func = get_diffusion_ir_op_priority_func(od_config)
    if ir_op_priority_func is not None:
        ir_op_priority = ir_op_priority_func(ir_op_priority, vllm_config=vllm_config)
    return ir_op_priority


class DiffusionWorker:
    """
    A worker that manages GPU infrastructure and delegates to the model runner.

    This class handles infrastructure initialization only:
    - Device setup (CUDA device selection)
    - Distributed environment (NCCL, model parallel)
    - Memory management (sleep/wake)

    All model-related operations (loading, compilation, execution) are
    delegated to DiffusionModelRunner.
    """

    rank_vote_methods = WEIGHT_TRANSFER_RPC_METHODS
    _weight_update_id: str | None = None
    _async_output_drain: Callable[[float | None], bool] | None = None
    _vae_tile_update_closure: GateClosure | None = None
    _vae_tile_sleeping_pools: frozenset[str] = frozenset()
    _vae_tile_restore_pending: bool = False

    def weight_sharing_control(self, operation: str, messages: tuple[bytes, ...] = ()) -> dict[str, object]:
        from vllm_omni.distributed.weight_sharing.worker_session import control_runner

        return control_runner(self.model_runner, operation, messages)

    def __init__(
        self,
        local_rank: int,
        rank: int,
        od_config: OmniDiffusionConfig,
        skip_load_model: bool = False,
        distributed_init_method: str | None = None,
        set_proc_title: bool = True,
    ):
        self.distributed_init_method = distributed_init_method
        self.local_rank = local_rank
        self.rank = rank
        self.od_config = od_config
        self.set_proc_title = set_proc_title
        self.device: torch.device | None = None
        self.vllm_config: VllmConfig | None = None
        self.model_runner: DiffusionModelRunner | None = None
        self.init_snapshot: MemorySnapshot | None = None
        self.requested_memory: int | None = None
        self._sleep_saved_buffers: dict[str, torch.Tensor] = {}
        self._owns_sleep_pool = False
        self.lora_manager: DiffusionLoRAManager | None = None
        # Worker-side cache of (lora_request, lora_scale) per scheduled
        # request id. Used by step mode to recover LoRA identity for cached
        # requests, which only carry their request_id in subsequent ticks.
        self._step_lora_state: dict[str, tuple[LoRARequest | list[LoRARequest] | None, float | list[float]]] = {}
        self._shutdown_complete = False
        self.stage_id = getattr(od_config, "stage_id", 0)
        self.weight_transfer_engine: WeightTransferEngine | None = None
        self._weight_update_active = False
        backend = parse_weight_backend(vars(od_config).get("weight_backend"))
        inherited_group = torch.distributed.is_initialized()
        inherited_parallel = model_parallel_is_initialized()
        first_owner = set_process_weight_backend(backend, owner=self)
        self._owns_world = first_owner and not inherited_group
        self._owns_parallel = first_owner and not inherited_parallel
        self._borrowed_world = BorrowedWorld() if first_owner and inherited_group else None
        device_initialized = False
        try:
            world_context: AbstractContextManager = self._borrowed_world or nullcontext()
            with world_context:
                from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

                self.init_device()
            device_initialized = True

            model_runner_cls = DiffusionEngine.resolve_model_runner_class(
                engine_backend=getattr(self.od_config, "engine_backend", None),
                diffusion_model_runner_cls=getattr(self.od_config, "diffusion_model_runner_cls", None),
            )
            self.model_runner = model_runner_cls(
                vllm_config=self.vllm_config,
                od_config=self.od_config,
                device=self.device,
            )
            self.profiler: WorkerProfiler | None = self._create_profiler()
            if not skip_load_model:
                self.load_model(load_format=self.od_config.diffusion_load_format)
                self._init_weight_transfer_engine()
                # MoE LoRA wrappers are built eagerly here, and constructing a
                # ``CustomOp`` (e.g. ``FusedMoEModularMethod``) dispatches its
                # forward, which reads the compilation config from the current
                # ``VllmConfig``. Publish it for the duration, as the other
                # model-touching init steps do.
                with set_current_vllm_config(self.vllm_config):
                    self.init_lora_manager()
        except BaseException:
            created_group = self._owns_world and torch.distributed.is_initialized()
            created_parallel = self._owns_parallel and model_parallel_is_initialized()
            if created_group or created_parallel or device_initialized or self._borrowed_world is not None:
                try:
                    self.shutdown()
                except Exception:
                    logger.exception("Worker %s: cleanup after initialization failure failed", self.rank)
            else:
                clear_process_weight_backend(owner=self)
            raise
        logger.info(f"Worker {self.rank}: Initialization complete.")

    def _init_weight_transfer_engine(self) -> None:
        """Create the WTE after the current pipeline has been materialized."""
        if self.weight_transfer_engine is not None:
            return
        wt_config = getattr(self.vllm_config, "weight_transfer_config", None)
        if wt_config is None:
            return
        from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory

        if wt_config.backend == "omni_lora_ipc":
            from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine

            with set_current_vllm_config(self.vllm_config):
                self.init_lora_manager()
        pipeline = cast(DiffusionModelRunner, self.model_runner).pipeline
        if not getattr(pipeline, "_omni_weight_reload_prepared", False):
            raise RuntimeError("The active diffusion pipeline has no weight-reload metadata")
        self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
            wt_config, self.vllm_config, self.device, pipeline
        )
        if wt_config.backend == "omni_lora_ipc":
            assert isinstance(self.weight_transfer_engine, MergedLoRAIPCWeightTransferEngine)
            assert self.lora_manager is not None
            self.weight_transfer_engine.lora_manager = self.lora_manager
            if torch.distributed.is_initialized():
                from vllm_omni.diffusion.distributed.parallel_state import get_world_group

                self.weight_transfer_engine.cpu_group = get_world_group().cpu_group

    def init_device(self) -> None:
        """Initialize the device and distributed environment."""
        world_size = self.od_config.num_gpus
        assert world_size is not None, "num_gpus must be resolved before worker initialization"
        rank = self.rank

        # Set environment variables for local distributed initialization.
        if self.distributed_init_method is None:
            os.environ["MASTER_ADDR"] = "localhost"
            os.environ["MASTER_PORT"] = str(self.od_config.master_port)
        os.environ["LOCAL_RANK"] = str(self.local_rank)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        # Setup device
        self.device = current_omni_platform.get_torch_device(self.local_rank)
        current_omni_platform.set_device(self.device)

        hccl_mode = (getattr(self.od_config, "additional_config", None) or {}).get("hccl_expansion_mode")
        if hccl_mode is not None:
            validate_hccl_overlap_config(hccl_mode, self.od_config.parallel_config.ulysses_overlap_chunks, self.device)

        # Create vllm_config for parallel configuration. Pass explicit device_config
        # so DeviceConfig does not rely on current_platform in worker subprocesses.
        vllm_config = create_diffusion_vllm_config(self.device, self.od_config)
        # Since vLLM v0.20.0, IR wraps GPU ops. Set IR op priority preference to enforce GPU op fusion during wrapping.
        # Also need to log, because vLLM internally logs another line in VllmConfig.__post_init__. Avoid confusion.
        vllm_config.kernel_config.ir_op_priority = _resolve_ir_op_priority(self.od_config, vllm_config)
        logger.info(
            "Final IR op priority after setting vLLM-Omni overrides: %s", vllm_config.kernel_config.ir_op_priority
        )
        self.vllm_config = vllm_config
        current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)

        # Initialize distributed environment
        with (
            set_forward_context(vllm_config=self.vllm_config, omni_diffusion_config=self.od_config),
            set_current_vllm_config(self.vllm_config),
        ):
            init_distributed_environment(
                world_size=world_size,
                rank=rank,
                distributed_init_method=self.distributed_init_method or "env://",
                local_rank=self.local_rank,
            )
            logger.info(f"Worker {self.rank}: Initialized device and distributed environment.")

            parallel_config = self.od_config.parallel_config
            initialize_model_parallel(
                data_parallel_size=parallel_config.data_parallel_size,
                cfg_parallel_size=parallel_config.cfg_parallel_size,
                sequence_parallel_size=parallel_config.sequence_parallel_size,
                ulysses_degree=parallel_config.ulysses_degree,
                ring_degree=parallel_config.ring_degree,
                allgather_degree=parallel_config.allgather_degree,
                hccl_expansion_mode=hccl_mode,
                tensor_parallel_size=parallel_config.tensor_parallel_size,
                pipeline_parallel_size=parallel_config.pipeline_parallel_size,
                fully_shard_degree=parallel_config.hsdp_shard_size if parallel_config.use_hsdp else 1,
                enable_expert_parallel=parallel_config.enable_expert_parallel,
                use_hsdp=parallel_config.use_hsdp,
                hsdp_data_parallel=getattr(parallel_config, "hsdp_data_parallel", False),
            )
            if current_omni_platform.eager_device_communicator_init():
                # Lazy communicator creation mid-request hung CFG-parallel runs; see the helper.
                warmup_device_communicators()
            _setup_diffusion_worker_proc_title_and_log_prefix(
                enable_ep=parallel_config.enable_expert_parallel,
                use_hsdp=parallel_config.use_hsdp,
                hsdp_replicate_size=parallel_config.hsdp_replicate_size,
                set_proc_title=self.set_proc_title,
            )
            from vllm_omni.distributed.weight_sharing.worker_session import (
                resolve_worker_sharing,
                sharing_memory_request,
            )

            sharing = resolve_worker_sharing(self.od_config, role="consumer", rank=self.rank)
            sharing_budget = sharing[1] if sharing else None
            if sharing is not None:
                # The diffusion loader consumes this rank-local configuration.
                self.od_config.weight_sharing = sharing[0]
            if (
                getattr(self.od_config, "diffusion_kv_mode", DiffusionKVCacheMode.DENSE_LEGACY)
                is DiffusionKVCacheMode.PAGED_SCHEDULER
            ):
                gc.collect()
                current_omni_platform.empty_cache()
                self.init_snapshot = MemorySnapshot(device=self.device)
                self.requested_memory = sharing_memory_request(
                    sharing_budget,
                    role="consumer",
                    rank=self.rank,
                    kv_cache_bytes=vllm_config.cache_config.kv_cache_memory_bytes,
                    free_bytes=self.init_snapshot.free_memory,
                )
                if self.requested_memory is None:
                    self.requested_memory = request_memory(self.init_snapshot, vllm_config.cache_config)
                logger.debug(
                    "Worker %d: Diffusion KV initial memory snapshot: %r; requested=%s GiB",
                    self.rank,
                    self.init_snapshot,
                    format_gib(self.requested_memory),
                )
            init_workspace_manager(self.device)
            if (
                parallel_config.ulysses_a2a_backend == "copy_engine"
                and parallel_config.ulysses_degree > 1
                and parallel_config.ulysses_mode == "strict"
            ):
                from vllm_omni.diffusion.distributed.a2a_permute import ensure_a2a_permute_available

                ensure_a2a_permute_available()

    def _create_profiler(self) -> WorkerProfiler | None:
        profiler_config = self.od_config.profiler_config
        profiler_type = getattr(profiler_config, "profiler", None)
        if profiler_type == "torch":
            return create_omni_profiler(
                profiler_config=profiler_config,
                worker_name=f"diffusion_rank{self.rank}",
                local_rank=self.local_rank,
            )
        if profiler_type == "cuda":
            return CudaProfilerWrapper(profiler_config)
        if profiler_type is not None:
            logger.warning("Unknown profiler backend %r on diffusion worker %s", profiler_type, self.rank)
        return None

    def _get_profiler(self) -> WorkerProfiler | None:
        return getattr(self, "profiler", None)

    def _flashinfer_autotune_context(
        self,
        requests: list[Any] | None = None,
        *,
        request_ids: list[str] | None = None,
        new_request_ids: list[str] | None = None,
    ) -> AbstractContextManager[Any]:
        """FlashInfer autotune for forwards that run a request shape this worker has not tuned yet.

        On by default on CUDA SM100+ with FlashInfer (``diffusion_flashinfer_autotune=None``), explicit
        True / False override that (see ``_flashinfer_autotune_wanted``).

        vLLM tunes FlashInfer kernels only in its LLM worker warm-up, so without this the diffusion
        stage runs FlashInfer GEMMs (on SM100+: MXFP8 linears and per-tensor-activation FP8 linears;
        online per-token FP8 uses CUTLASS) on the library's heuristic tactic. Tune mode profiles
        only cache misses, but it also adds milliseconds of host time to every FlashInfer call even
        on cache hits, so it is entered only for the first forward of each new batch composition
        (the sorted per-request signatures of ``_flashinfer_tune_signature``, so a batch of two ``S``
        requests differs from one; with step execution: every step of the requests in that batch
        until they finish, since prefill and decode differ). All other forwards run in normal mode,
        which looks the tuned tactics up.
        The per-rank cache file is loaded once and rewritten when new tactics were profiled.
        Graph-captured paths are safe: their eager warm-up runs before capture, so capture only
        sees cache hits.
        """
        od_config = getattr(self, "od_config", None)
        enabled = self.__dict__.get("_flashinfer_autotune_on")
        if enabled is None:
            enabled = self._flashinfer_autotune_on = _flashinfer_autotune_wanted(od_config)
        if not enabled or od_config is None:
            return nullcontext()
        cache_path = self.__dict__.get("_flashinfer_autotune_cache_file") or _flashinfer_autotune_cache_path(
            self.od_config, self.rank
        )
        cache_path = self._load_flashinfer_autotune_cache(cache_path)
        seen: set[tuple[str, ...]] = self.__dict__.setdefault("_flashinfer_tuned_signatures", set())
        pending: dict[tuple[str, ...], set[str]] = self.__dict__.setdefault("_flashinfer_pending_signatures", {})
        tuning_ids: set[str] = self.__dict__.setdefault("_flashinfer_tuning_request_ids", set())
        step_signatures: dict[str, str] = self.__dict__.setdefault("_flashinfer_step_signatures", {})
        signatures = [_flashinfer_tune_signature(request) for request in requests or []]
        if request_ids is not None:
            # Step mode: the forward batches every scheduled request, not only the newly admitted ones.
            step_signatures.update(zip(new_request_ids or [], signatures))
            signatures = [step_signatures[rid] for rid in request_ids if rid in step_signatures]
        # GEMM row counts follow the whole batch (requests x outputs per prompt x CFG), so the batch
        # composition is the key: [S] and [S, S] are different shapes.
        batch_signature = tuple(sorted(signatures))
        # A composition counts as tuned only once a forward of it ran to the end, so a request that
        # fails or is cancelled part way through does not mark the shapes it never reached.
        new_batch = bool(batch_signature) and batch_signature not in seen and batch_signature not in pending
        if new_batch and request_ids is not None:
            pending[batch_signature] = set(request_ids)
            tuning_ids.update(request_ids)
        tune = new_batch or bool(request_ids and tuning_ids.intersection(request_ids))
        if not tune:
            return nullcontext()
        # Step mode commits when the requests finish; a one-shot forward commits when it returns.
        return self._flashinfer_autotune_session(cache_path, None if request_ids is not None else batch_signature)

    def _finish_flashinfer_tuning(self, request_ids: list[str], *, completed: bool) -> None:
        """Retire the tuning state of requests that left the step batch.

        ``completed`` requests commit the compositions they were tuning; cancelled or failed ones drop
        them, so a retry of the same shape tunes the steps the dropped request never reached.
        """
        tuning_ids = self.__dict__.get("_flashinfer_tuning_request_ids")
        if tuning_ids:
            tuning_ids.difference_update(request_ids)
        step_signatures = self.__dict__.get("_flashinfer_step_signatures")
        if step_signatures:
            for request_id in request_ids:
                step_signatures.pop(request_id, None)
        pending = self.__dict__.get("_flashinfer_pending_signatures")
        if not pending:
            return
        seen = self.__dict__.setdefault("_flashinfer_tuned_signatures", set())
        for signature, waiting in list(pending.items()):
            if not waiting.intersection(request_ids):
                continue
            if not completed:
                del pending[signature]
                continue
            waiting.difference_update(request_ids)
            if not waiting:
                del pending[signature]
                seen.add(signature)

    def _load_flashinfer_autotune_cache(self, cache_path: str) -> str:
        """Load this rank's tactic cache once; returns the file the worker should write back to."""
        loaded = self.__dict__.get("_flashinfer_autotune_loaded")
        if loaded is not None and loaded[0] == cache_path:
            return loaded[1]
        from flashinfer.autotuner import AutoTuner

        save_path = cache_path
        if os.path.exists(cache_path) and AutoTuner.get().load_configs(cache_path) is False:
            # The file was tuned under other GPU or library versions, so FlashInfer neither loads it
            # nor overwrites it. Give this environment its own file instead of re-tuning every start.
            save_path = _flashinfer_autotune_env_cache_path(cache_path)
            if os.path.exists(save_path):
                AutoTuner.get().load_configs(save_path)
            logger.info(
                "Worker %d: FlashInfer rejected the autotune cache %s (different environment); using %s",
                self.rank,
                cache_path,
                save_path,
            )
        self._flashinfer_autotune_loaded = (cache_path, save_path)
        logger.info("Worker %d: FlashInfer autotune enabled, cache %s", self.rank, save_path)
        return save_path

    @contextmanager
    def _flashinfer_autotune_session(self, cache_path: str, commit: tuple[str, ...] | None = None) -> Iterator[None]:
        from flashinfer.autotuner import AutoTuner, autotune

        tuner = AutoTuner.get()
        with autotune(tune_mode=True):
            yield
        # The forward returned, so this composition is covered; a raising forward leaves it uncovered.
        if commit is not None:
            self.__dict__.setdefault("_flashinfer_tuned_signatures", set()).add(commit)
        # Only shapes that missed the cache were profiled; persist them for the next start.
        if getattr(tuner, "_dirty", False):
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tuner.save_configs(cache_path)

    def load_model(self, load_format: str = "default", custom_pipeline_name: str | None = None, **kwargs) -> None:
        """Load the diffusion model using DiffusionModelRunner."""
        from vllm_omni.distributed.weight_sharing.worker_session import (
            detach_diffusion_runner,
            install_runner_session,
        )

        assert self.model_runner is not None, "Model runner not initialized"
        self._flashinfer_autotune_on = _flashinfer_autotune_wanted(self.od_config)
        if self._flashinfer_autotune_on:
            # Key the autotune cache before loading: the load attaches runtime state to the quantization config.
            self._flashinfer_autotune_cache_file = _flashinfer_autotune_cache_path(self.od_config, self.rank)
        load_format = kwargs.get("load_format", load_format)
        custom_pipeline_name = kwargs.get("custom_pipeline_name", custom_pipeline_name)
        cutlass_fp8_context = (
            _force_cutlass_fp8_linear_kernel(self.od_config.quantization_config)
            if getattr(self.od_config, "force_cutlass_fp8", False)
            else nullcontext()
        )
        with (
            set_forward_context(vllm_config=self.vllm_config, omni_diffusion_config=self.od_config),
            set_current_vllm_config(self.vllm_config),
            cutlass_fp8_context,
        ):
            if is_unified(self.od_config):
                self.model_runner.load_model(
                    memory_pools=self._build_unified_memory_pools(),
                    load_format=load_format,
                    custom_pipeline_name=custom_pipeline_name,
                    initialize_lora=self.init_lora_manager,
                )
            else:
                self.model_runner.load_model(
                    memory_pool_context_fn=self._maybe_get_memory_pool_context,
                    load_format=load_format,
                    custom_pipeline_name=custom_pipeline_name,
                    initialize_lora=self.init_lora_manager,
                )
            current_omni_platform.synchronize()
            gc.collect()
        process_memory = get_process_gpu_memory(self.local_rank)
        if process_memory is not None:
            logger.info(
                "Worker %d: Process-scoped GPU memory after model loading: %.2f GiB.",
                self.rank,
                process_memory / GiB_bytes,
            )

        # When load_format is "dummy", pipeline will init with custom pipeline later
        if load_format != "dummy":
            assert self.model_runner.pipeline is not None

        def detach_shared_model() -> None:
            # Even without an adapter, the default manager owns the pipeline.
            # close() unbinds its consumers but retains its pipeline reference.
            if self.lora_manager is not None:
                self.lora_manager.close()
                self.lora_manager = None
            detach_diffusion_runner(self.model_runner)

        install_runner_session(
            self.model_runner,
            self.od_config,
            role="consumer",
            rank=self.rank,
            device_index=current_omni_platform.current_device(),
            detach=detach_shared_model,
        )

        if load_format != "dummy":
            from vllm_omni.diffusion.vae_tile_serving import setup_vae_tile_runners

            setup_vae_tile_runners(self)

    def get_mixfusion_capabilities(self) -> list[MixFusionCapability]:
        from vllm_omni.diffusion.mixfusion.setup import inspect_mixfusion_capability

        assert self.model_runner is not None and self.model_runner.pipeline is not None
        pipeline = self.model_runner.pipeline
        return _run_and_gather_rank_values(
            "MixFusion capability discovery", lambda: inspect_mixfusion_capability(pipeline)
        )

    def get_denoise_graph_warmup_status(self) -> bool:
        """Report whether this rank retained a graph after a startup profile."""
        if self.model_runner is None or self.model_runner.pipeline is None:
            raise RuntimeError("Model runner must be initialized before graph warmup")
        runner = getattr(self.model_runner.pipeline, "_denoise_graph_runner", None)
        return bool(runner and runner.enabled and runner.num_graphs > 0)

    def run_helios_vae_warmup(self) -> None:
        """Run the optional, model-owned warmup once startup dummy work completes."""
        if self.model_runner is None:
            raise RuntimeError("Model runner must be initialized before Helios VAE warmup")
        self.model_runner.run_helios_vae_warmup()

    def get_kv_cache_specs(self) -> list[dict[str, KVCacheSpec]]:
        """Return native rank-local specs for every diffusion Worker."""

        assert self.model_runner is not None
        return _run_and_gather_rank_values(
            "Diffusion KV cache spec discovery",
            self.model_runner.get_kv_cache_spec,
        )

    def determine_available_kv_memory(self, profile_requests: list[OmniDiffusionRequest]) -> list[int]:
        """Profile and return each rank's safe Diffusion KV memory budget."""

        def determine_local_memory() -> int:
            assert self.vllm_config is not None
            assert self.model_runner is not None
            if self.init_snapshot is None or self.requested_memory is None:
                raise RuntimeError("Diffusion KV memory snapshot was not captured before model loading")
            override = self.vllm_config.cache_config.kv_cache_memory_bytes
            if override:
                # Post-allocation warmup avoids retaining a second activation arena.
                logger.info(
                    "Worker %d: Initial free memory %s GiB, reserved %s GiB memory for "
                    "Diffusion KV Cache as specified by kv_cache_memory_bytes config and "
                    "skipped automatic memory profiling. This does not respect the "
                    "gpu_memory_utilization config. Model kernels will be initialized by "
                    "the post-allocation startup warmup.",
                    self.rank,
                    format_gib(self.init_snapshot.free_memory),
                    format_gib(int(override)),
                )
                return int(override)

            with memory_profiling(
                self.init_snapshot,
                weights_memory=self.model_runner.model_memory_usage,
            ) as profile_result:
                self.model_runner.profile_run(profile_requests)

            current_omni_platform.empty_cache()

            available_memory = self.requested_memory - profile_result.non_kv_cache_memory
            if available_memory <= 0:
                raise RuntimeError(
                    "No memory remains for Diffusion KV cache after profiling: "
                    f"requested_memory={self.requested_memory} bytes, "
                    f"non_kv_cache_memory={profile_result.non_kv_cache_memory} bytes. "
                    "Increase gpu_memory_utilization or reduce the maximum profile request shape."
                )
            free_gpu_memory = profile_result.after_profile.free_memory
            unrequested_memory = self.init_snapshot.free_memory - self.requested_memory
            logger.debug(
                "Worker %d: Initial free memory: %s GiB; Requested memory: %f (util), %s GiB",
                self.rank,
                format_gib(self.init_snapshot.free_memory),
                self.vllm_config.cache_config.gpu_memory_utilization,
                format_gib(self.requested_memory),
            )
            logger.debug(
                "Worker %d: Free memory after profiling: %s GiB (total), %s GiB (within requested)",
                self.rank,
                format_gib(free_gpu_memory),
                format_gib(free_gpu_memory - unrequested_memory),
            )
            logger.debug("Worker %d: %r", self.rank, profile_result)
            logger.info(
                "Worker %d: Available Diffusion KV cache memory: %s GiB",
                self.rank,
                format_gib(available_memory),
            )
            return int(available_memory)

        return [
            int(value)
            for value in _run_and_gather_rank_values(
                "Diffusion KV memory discovery",
                determine_local_memory,
            )
        ]

    def set_kv_cache_configs(
        self,
        kv_cache_configs: list[KVCacheConfig],
        resolved_max_model_len: int,
    ) -> None:
        """Select this rank's config and initialize its physical KV pages."""

        assert self.model_runner is not None
        assert self.vllm_config is not None
        if len(kv_cache_configs) != self.od_config.num_gpus:
            raise ValueError(
                "Diffusion KVCacheConfig rank count mismatch: "
                f"expected={self.od_config.num_gpus}, got={len(kv_cache_configs)}"
            )
        if not 0 <= self.rank < len(kv_cache_configs):
            raise ValueError(f"Diffusion Worker rank {self.rank} has no rank-local KVCacheConfig")
        if type(resolved_max_model_len) is not int or resolved_max_model_len <= 0:
            raise ValueError("resolved Diffusion KV max_model_len must be a positive integer")

        # Native cache sizing may resolve an explicit ``-1`` model-length
        # sentinel to the capacity that actually fits the profiled pool.
        self.vllm_config.model_config.max_model_len = resolved_max_model_len
        kv_cache_config = kv_cache_configs[self.rank]
        self.vllm_config.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        init_worker_kv_connector(self.vllm_config, kv_cache_config)
        with self._maybe_get_memory_pool_context("kv_cache"):
            self.model_runner.set_kv_cache_config(kv_cache_config)

    def remove_diffusion_kv_requests(self, request_ids: list[str | tuple[str, int]]) -> int:
        """Clear Worker-local rows without freeing Scheduler-owned blocks."""

        assert self.model_runner is not None, "Model runner not initialized"
        return self.model_runner.remove_diffusion_kv_requests(request_ids)

    def prepare_kv_for_forward(self, scheduler_output: DiffusionSchedulerOutput):
        def prepare_local():
            with _vae_tile_submission(self):
                assert self.model_runner is not None, "Model runner not initialized"
                return self.model_runner.prepare_kv_for_forward(scheduler_output)

        return _run_and_gather_rank_values("Diffusion KV receive", prepare_local)

    def init_lora_manager(self) -> None:
        """Initialize the LoRA manager for this worker."""
        assert self.model_runner is not None, "Model runner not initialized"
        pipeline = self.model_runner.pipeline
        if pipeline is None:
            return
        supports_dynamic_lora = getattr(pipeline, "supports_dynamic_lora", True) is not False
        if self.lora_manager is not None:
            if self.lora_manager.pipeline is pipeline and supports_dynamic_lora:
                return
            self.lora_manager.close()
            self.lora_manager = None
        if not supports_dynamic_lora:
            return

        # A release whose weights cannot be expressed as switchable LoRA layers
        # is fused into the checkpoint while the pipeline loads. There is then
        # no adapter left to register, and handing the same path to the manager
        # would only fail on a format it does not accept.
        if getattr(pipeline, "lora_is_fused", False):
            logger.info("LoRA was fused into the checkpoint at load time; skipping the dynamic LoRA manager.")
            return

        if self.od_config.lora_application == "startup-merge":
            raise ValueError("startup-merge requires the native MiniMax-H3 loader")

        lora_path = self.od_config.lora_path
        if isinstance(lora_path, list) and len(lora_path) == 1:
            lora_path = lora_path[0]

        lora_backend = self.od_config.lora_backend
        if lora_backend == LoRABackend.PEFT or getattr(pipeline, "diffusion_lora_fixed_adapter", False) is True:
            lora_scale = self.od_config.lora_scale
            if isinstance(lora_scale, list) and len(lora_scale) == 1:
                lora_scale = lora_scale[0]
            if isinstance(lora_path, list) or isinstance(lora_scale, list):
                raise ValueError("Dynamic PEFT LoRA requires a single adapter path and scale")
            max_cpu_loras = self.od_config.max_cpu_loras
            assert max_cpu_loras is not None, "max_cpu_loras must be resolved before worker initialization"
            max_num_batched_tokens = None
            if getattr(self.od_config, "is_moe", False) is True:
                assert self.vllm_config is not None
                if self.vllm_config.lora_config is not None:
                    max_num_batched_tokens = resolve_diffusion_moe_lora_token_capacity(
                        self.od_config,
                        self.vllm_config,
                    )
            self.lora_manager = DiffusionLoRAManager(
                pipeline=pipeline,
                device=self.device,
                dtype=self.od_config.dtype,
                max_cached_adapters=max_cpu_loras,
                lora_path=lora_path,
                lora_scale=lora_scale,
                max_num_batched_tokens=max_num_batched_tokens,
                lora_application=self.od_config.lora_application,
            )
        elif lora_backend == LoRABackend.DISTILL:
            if hasattr(pipeline, "load_lora_weights"):
                scales = self.od_config.lora_scale
                if any(scale > 1.0 for scale in (scales if isinstance(scales, list) else [scales])):
                    logger.warning("lora_scale > 1.0 may not take any effect when using distilled LoRA backend.")
                pipeline.load_lora_weights(lora_path)
                pipeline.lora_is_fused = True
            else:
                logger.warning("Pipeline does not support loading distilled LoRA weights for now.")
        else:
            raise ValueError(f"Unknown LoRA backend: {lora_backend}. Available choices: {LoRABackend.__members__}")

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ) -> None:
        """Start or stop profiling for this GPU worker.

        Args:
            is_start: True to start profiling, False to stop.
            profile_prefix: Optional prefix for trace filename.
            delay_iterations: Per-session worker steps before profiling starts.
            max_iterations: Per-session limit on profiled worker steps.
            profiler_kwargs: Per-session profiler constructor overrides.
        """
        profiler = self._get_profiler()
        if profiler is None:
            return

        if is_start:
            if isinstance(profiler, OmniTorchProfilerWrapper):
                import time

                filename = profile_prefix or f"diffusion_rank{self.rank}_{int(time.time())}"
                profiler.set_trace_filename(filename)
            profiler.set_profiler_kwargs(profiler_kwargs)
            kwargs: dict[str, int] = {}
            if delay_iterations is not None:
                kwargs["delay_iterations"] = delay_iterations
            if max_iterations is not None:
                kwargs["max_iterations"] = max_iterations
            profiler.start(**kwargs)
        else:
            profiler.stop()

    def _run_ar_diffusion_session_lifecycle(self, method: str, session_id: str) -> bool:
        """Delegate an optional AR session lifecycle call to the model runner."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        assert self.model_runner is not None, "Model runner not initialized"
        lifecycle_method = getattr(self.model_runner, method, None)
        if not callable(lifecycle_method):
            return False
        lifecycle_method(session_id)
        return True

    def reset_ar_diffusion_session(self, session_id: str) -> bool:
        """Reset runner-owned AR state through the collective RPC boundary."""
        return self._run_ar_diffusion_session_lifecycle("reset_session", session_id)

    def close_ar_diffusion_session(self, session_id: str) -> bool:
        """Close runner-owned AR state through the collective RPC boundary."""
        return self._run_ar_diffusion_session_lifecycle("close_session", session_id)

    def undo_last_ar_diffusion_segment(self, session_id: str, expected_chunk_index: int) -> dict[str, int | None]:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if type(expected_chunk_index) is not int or expected_chunk_index < 0:
            raise ValueError("expected_chunk_index must be a non-negative integer.")
        assert self.model_runner is not None, "Model runner not initialized"
        undo = getattr(self.model_runner, "undo_last_segment", None)
        return {"frame_start": undo(session_id, expected_chunk_index) if callable(undo) else None}

    def _get_weight_transfer_engine(self) -> WeightTransferEngine:
        """Return the initialized weight transfer engine, or raise if unset."""
        if self.weight_transfer_engine is None:
            raise RuntimeError("Weight transfer engine not initialized. Set weight_transfer_config in engine args.")
        return self.weight_transfer_engine

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        """Initialize weight transfer mechanism for diffusion stage.

        Args:
            init_info: Dictionary containing backend-specific initialization info
        """
        engine = self._get_weight_transfer_engine()
        if hasattr(init_info, "init_info"):
            init_info = init_info.init_info
        typed_init_info = engine.parse_init_info(init_info)
        engine.init_transfer_engine(typed_init_info)

    def _drain_vae_tile_outputs(self, timeout: float | None) -> None:
        if self._async_output_drain is not None and not self._async_output_drain(timeout):
            raise VaeTileDrainTimeoutError("Diffusion async outputs did not drain before the VAE tile window")

    def register_vae_tile_runner(self, runner: Any, examples: Callable[[], Any]) -> None:
        """Register a ``VaeTileRunner`` with the bounded examples used to prepare it."""
        _vae_tile_runtime_of(self).register(runner, examples)

    def unregister_vae_tile_runners(self, runner_ids: set[str]) -> None:
        """Retire the requested operations in one drain, retaining failures for retry."""
        runtime = vars(self).get("_vae_tile_runtime")
        if runtime is None:
            return
        runtime.unregister_many(runner_ids)
        if not runtime.has_runners:
            _close_vae_tile_runtime(self)

    def prepare_vae_tile_runners(
        self, limit_bytes: int, peak_headroom_bytes: int = 0, timeout: float | None = None
    ) -> dict[str, Any]:
        """Preparation RPC: select batch sizes for every registered runner in an authorized window.

        Must run at startup before ordinary inference is admitted: new
        submissions are blocked first, in-flight work is drained, preparation
        runs, and authorization is revoked before the gate reopens. The caller
        assigns the budget after reserving other resident pipeline work.
        """
        runtime = _vae_tile_runtime_of(self)
        runtime.set_budget(VaeTileBudget(limit_bytes, peak_headroom_bytes))
        if timeout is None:
            return runtime.prepare()
        return runtime.prepare(timeout=timeout)

    def _begin_vae_tile_weight_mutation(self, reason: str) -> None:
        runtime = vars(self).get("_vae_tile_runtime")
        if runtime is not None and runtime.has_runners:
            self._vae_tile_update_closure = runtime.begin_weight_mutation(reason)
            self._vae_tile_restore_pending = False

    def _end_vae_tile_weight_mutation(self, *, committed: bool = False) -> None:
        runtime = vars(self).get("_vae_tile_runtime")
        closure = self._vae_tile_update_closure
        if runtime is None or closure is None:
            return
        self._vae_tile_update_closure = None
        try:
            runtime.end_weight_mutation(closure)
        except Exception:
            logger.exception("Failed to invalidate VAE tile runners after weight transfer")
            return
        if committed:
            self._vae_tile_restore_pending = True
            _resume_vae_tiles(self)

    def _supports_inplace_weight_reload(self, engine: WeightTransferEngine) -> bool:
        """Packed transfers and merged adapters need their engine's full lifecycle."""
        from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine

        if isinstance(engine, MergedLoRAIPCWeightTransferEngine) or getattr(engine, "packed", False) is True:
            return False
        pipeline = getattr(getattr(self, "model_runner", None), "pipeline", None)
        return getattr(pipeline, "supports_inplace_weight_reload", False) is True

    def start_weight_update(self, update_id: str | None = None) -> None:
        """Start a new weight update session for diffusion model."""
        engine = self._get_weight_transfer_engine()
        if self._weight_update_active:
            raise RuntimeError(
                "start_weight_update called while a weight update is already active. Call finish_weight_update first."
            )
        if update_id is not None and (not isinstance(update_id, str) or not update_id.strip()):
            raise ValueError("update_id must be a non-empty string")
        inplace = self._supports_inplace_weight_reload(engine)
        self._begin_vae_tile_weight_mutation("weight_update")
        try:
            if not inplace:
                if update_id is not None:
                    from vllm_omni.lora.weight_transfer import _accepts_update_id

                    if _accepts_update_id(engine.start_weight_update):
                        engine.start_weight_update(update_id=update_id)
                    else:
                        engine.start_weight_update()
                else:
                    engine.start_weight_update()
        except BaseException:
            try:
                engine.reset_weight_update_target()
            except Exception:
                logger.warning(
                    "Failed to reset weight update target while cleaning up a failed start_weight_update.",
                    exc_info=True,
                )
            self._end_vae_tile_weight_mutation()
            raise
        self._weight_update_active = True
        self._weight_update_id = update_id

    def start_weight_update_with_id(self, update_id: str) -> None:
        """Start a weight update session tagged with a caller-supplied ``update_id``."""
        if not isinstance(update_id, str) or not update_id.strip():
            raise ValueError("update_id must be a non-empty string")
        self.start_weight_update(update_id=update_id)

    def update_weights(self, update_info: dict) -> None:
        """Receive one weight update chunk from the trainer.

        Args:
            update_info: Backend-specific update info
        """
        engine = self._get_weight_transfer_engine()
        if not self._weight_update_active:
            raise RuntimeError("start_weight_update must be called before update_weights.")
        try:
            engine.update_weights(update_info)
        except BaseException as exc:
            from vllm_omni.lora.weight_transfer import MergedLoRAUpdateIDMismatchError

            if isinstance(exc, MergedLoRAUpdateIDMismatchError):
                if hasattr(engine, "_skip_next_end_weight_update"):
                    engine._skip_next_end_weight_update = False
                raise
            self._weight_update_active = False
            self._weight_update_id = None
            try:
                engine.reset_weight_update_target()
            except Exception:
                logger.warning(
                    "Failed to reset weight update target while cleaning up a failed update_weights.",
                    exc_info=True,
                )
            self._end_vae_tile_weight_mutation()
            raise

    def finish_weight_update(self) -> None:
        """Finish the current weight update session."""
        engine = self._get_weight_transfer_engine()
        if not self._weight_update_active:
            raise RuntimeError("finish_weight_update called without a matching start_weight_update.")
        committed = False
        inplace = self._supports_inplace_weight_reload(engine)
        try:
            if not inplace:
                engine.finish_weight_update()
            committed = True
        finally:
            self._weight_update_active = False
            self._weight_update_id = None
            try:
                engine.reset_weight_update_target()
            except Exception:
                # Never turn an already-committed finish_weight_update into a
                # false failure, and never mask a pre-existing finish exception.
                logger.warning(
                    "Failed to reset weight update target while finishing a weight update session.",
                    exc_info=True,
                )
            finally:
                self._end_vae_tile_weight_mutation(committed=committed)

    def finish_weight_update_with_id(self, update_id: str) -> None:
        """Validate ownership before touching the worker's active session."""
        if not isinstance(update_id, str) or not update_id.strip():
            raise ValueError("update_id must be a non-empty string")
        if not self._weight_update_active or self._weight_update_id != update_id:
            raise WeightUpdateConflictError("Weight update_id does not match the active session on this worker")
        self.finish_weight_update()

    def abort_weight_update(self, update_id: str | None = None) -> bool | None:
        """Return False on ID conflict, True for untouched weights, None if uncertain."""
        engine = self._get_weight_transfer_engine()
        if update_id is not None and (not isinstance(update_id, str) or not update_id.strip()):
            raise ValueError("update_id must be a non-empty string")
        if not self._weight_update_active:
            return None
        if self._weight_update_id != update_id:
            return False
        self._weight_update_active = False
        self._weight_update_id = None
        abort_fn = getattr(engine, "abort_weight_update", None)
        try:
            if callable(abort_fn):
                return True if abort_fn() is True else None
            engine.reset_weight_update_target()
            return None
        except Exception:
            logger.warning("Failed to abort diffusion weight update.", exc_info=True)
            return None
        finally:
            self._end_vae_tile_weight_mutation()

    def _attention_strategy_runners(self):
        from vllm_omni.diffusion.attention.strategy import iter_attention_strategy_runners

        assert self.model_runner is not None
        return (
            (name, runner)
            for name, runner in iter_attention_strategy_runners(self.model_runner.pipeline)
            if runner is not None
        )

    def attention_strategy_status(self):
        """Read-only evidence; compiled activation alone is not warmup readiness."""
        return {name: runner.warmup_status() for name, runner in self._attention_strategy_runners()}

    def attention_strategy_warmup(self, active: bool):
        """Serialized worker RPC, called before admitting serving requests."""
        for _, runner in self._attention_strategy_runners():
            runner.set_warmup(active)
        return self.attention_strategy_status()

    @_leases_vae_tile_submission
    def execute_model(
        self,
        req: OmniDiffusionRequest | list[NewRequestData],
        od_config: OmniDiffusionConfig,
        kv_prefetch_job: KVPrefetchJob | None = None,
        diffusion_kv_metadata: DiffusionKVMetadata | None = None,
    ) -> DiffusionOutput | dict[str, int | DiffusionOutput]:
        """Execute a forward pass by delegating to the model runner.

        If *req* is a list (rank-local DP concurrency), each rank picks one
        complete NewRequestData envelope based on its distributed rank. Weight
        collectives are request-independent, so ranks can compute different
        activations while remaining synchronized. Selecting the envelope keeps
        Scheduler-issued KV metadata bound to its owning request.

        Each rank returns its OWN DiffusionOutput (no gather). The executor
        collects N responses via the per-worker result queues.
        """
        assert self.model_runner is not None, "Model runner not initialized"

        # DP multi-concurrency: pick one request per DP rank.
        # Use rank_in_group (DP rank) not global rank, so that SP/TP/CFG
        # ranks within the same DP replica select the same request.
        is_batch = isinstance(req, list)
        if isinstance(req, list):
            from vllm_omni.diffusion.distributed.parallel_state import get_data_parallel_rank

            dp_rank = get_data_parallel_rank()
            idx = dp_rank % len(req)
            new_req = req[idx]
            validate_new_request_data_identity(new_req)
            request = new_req.req
            diffusion_kv_metadata = new_req.diffusion_kv_metadata
        else:
            request = req

        if self.lora_manager is not None:
            try:
                self.lora_manager.set_request_adapters(
                    request.sampling_params.lora_request, request.sampling_params.lora_scale
                )
            except Exception as exc:
                if request.sampling_params.lora_request is not None:
                    raise
                logger.warning("LoRA activation skipped: %s", exc)
        profiler = self._get_profiler()
        ctx = profiler.annotate_context_manager("diffusion_forward") if profiler else nullcontext()
        with ctx, self._flashinfer_autotune_context([request]):
            kwargs: dict[str, Any] = {"kv_prefetch_job": kv_prefetch_job}
            if diffusion_kv_metadata is not None:
                kwargs["diffusion_kv_metadata"] = diffusion_kv_metadata
            output = self.model_runner.execute_model(request, **kwargs)
        if profiler:
            profiler.step()

        # Each primary rank returns its own output tagged with its DP rank
        # so the executor can match results to requests by dp_rank.
        # Non-primary ranks (SP/TP > 0) do not reply.
        if is_batch:
            from vllm_omni.diffusion.distributed.parallel_state import get_data_parallel_rank

            return {"dp_rank": get_data_parallel_rank(), "output": output}
        return output

    @_leases_vae_tile_submission
    def execute_model_batch(
        self, scheduler_output: DiffusionSchedulerOutput, od_config: OmniDiffusionConfig
    ) -> BatchRunnerOutput:
        """Batch forward: LoRA activate once, delegate to model runner."""
        assert self.model_runner is not None, "Model runner not initialized"
        # LoRA: same adapter/scale within batch guaranteed by RequestBatchSamplingParamsKey.
        if self.lora_manager is not None and scheduler_output.scheduled_new_reqs:
            sp = scheduler_output.scheduled_new_reqs[0].req.sampling_params
            try:
                self.lora_manager.set_request_adapters(sp.lora_request, sp.lora_scale)
            except Exception as exc:
                if sp.lora_request is not None:
                    raise
                logger.warning("LoRA activation skipped: %s", exc)
        profiler = self._get_profiler()
        ctx = profiler.annotate_context_manager("diffusion_forward_batch") if profiler else nullcontext()
        batch_requests = [new_req.req for new_req in scheduler_output.scheduled_new_reqs]
        with ctx, self._flashinfer_autotune_context(batch_requests):
            output = self.model_runner.execute_model_batch(scheduler_output, od_config)
        if profiler:
            profiler.step()
        return output

    @_leases_vae_tile_submission
    def execute_stepwise(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Execute one diffusion step by delegating to the model runner."""
        assert self.model_runner is not None, "Model runner not initialized"
        self._activate_step_lora(scheduler_output)
        profiler = self._get_profiler()
        ctx = profiler.annotate_context_manager("diffusion_step") if profiler else nullcontext()
        try:
            new_reqs = scheduler_output.scheduled_new_reqs
            tune_ctx = self._flashinfer_autotune_context(
                [new_req.req for new_req in new_reqs],
                request_ids=list(scheduler_output.scheduled_request_ids),
                new_request_ids=[new_req.req.request_id for new_req in new_reqs],
            )
            with ctx, tune_ctx:
                output = self.model_runner.execute_stepwise(scheduler_output)
        except Exception:
            # The engine terminates every scheduled request when execution raises.
            for request_id in scheduler_output.scheduled_request_ids:
                self._step_lora_state.pop(request_id, None)
            self._finish_flashinfer_tuning(list(scheduler_output.scheduled_request_ids), completed=False)
            raise
        # The runner owns model state; retire the worker's metadata before idle.
        finished_ids = []
        for request_id in scheduler_output.scheduled_request_ids:
            request_output = output.get_request_output(request_id)
            if request_output is not None and request_output.finished:
                self._step_lora_state.pop(request_id, None)
                finished_ids.append(request_id)
        self._finish_flashinfer_tuning(finished_ids, completed=True)
        if profiler:
            profiler.step()
        return output

    def release_step_requests(self, request_ids: list[str]) -> None:
        """Retire cancelled step state at the serialized worker-call boundary."""
        assert self.model_runner is not None, "Model runner not initialized"
        try:
            self.model_runner.release_step_requests(request_ids)
        finally:
            for request_id in request_ids:
                self._step_lora_state.pop(request_id, None)
            # These requests did not complete tuning their shapes.
            self._finish_flashinfer_tuning(request_ids, completed=False)

    def _activate_step_lora(self, scheduler_output: DiffusionSchedulerOutput) -> None:
        """Activate the LoRA adapter for the scheduled step batch.

        Newly scheduled requests register their (lora_request, lora_scale)
        in ``_step_lora_state`` so cached requests can resolve to the same
        adapter on later ticks. Finished requests are evicted. Batch
        homogeneity is enforced by the scheduler via ``StepBatchSamplingParamsKey``,
        so any scheduled request id resolves to the active LoRA identity.
        """
        for request_id in scheduler_output.finished_req_ids:
            self._step_lora_state.pop(request_id, None)

        for new_req in scheduler_output.scheduled_new_reqs:
            sampling = new_req.req.sampling_params
            self._step_lora_state[new_req.request_id] = (
                sampling.lora_request,
                sampling.lora_scale,
            )

        if self.lora_manager is None:
            return

        lora_request: LoRARequest | list[LoRARequest] | None = None
        lora_scale: float | list[float] = 1.0
        for request_id in scheduler_output.scheduled_request_ids:
            entry = self._step_lora_state.get(request_id)
            if entry is not None:
                lora_request, lora_scale = entry
                break

        try:
            self.lora_manager.set_request_adapters(lora_request, lora_scale)
        except Exception as exc:
            if lora_request is not None:
                raise
            logger.warning("LoRA activation skipped: %s", exc)

    def remove_lora(self, adapter_id: int) -> bool:
        if self.lora_manager is None:
            return False
        return self.lora_manager.remove_adapter(adapter_id)

    def add_lora(self, lora_request: LoRARequest) -> bool:
        # NOTE (Alex): We have not implemented the API routing
        # for the frontend server yet.
        if self.lora_manager is None:
            return False
        return self.lora_manager.add_adapter(lora_request)

    def submit_interaction(
        self,
        request_id: str,
        interaction: OmniInteractionPrompt,
    ) -> None:
        """Apply a midway interaction to an active stepwise request."""
        assert self.model_runner is not None, "Model runner not initialized"
        self.model_runner.submit_interaction(request_id, interaction)

    def list_loras(self) -> list[int]:
        if self.lora_manager is None:
            return []
        return self.lora_manager.list_adapters()

    def pin_lora(self, adapter_id: int) -> bool:
        if self.lora_manager is None:
            return False
        return self.lora_manager.pin_adapter(adapter_id)

    def sleep(self, level: int = 1) -> int:
        with _vae_tile_mutation(self, "sleep") as mutation:
            freed = self._sleep(level)
            if mutation is not None:
                self._vae_tile_restore_pending = level == 1
                self._vae_tile_sleeping_pools = frozenset({"weights"})
                if (
                    getattr(self.od_config, "enable_sleep_mode", False)
                    and getattr(self.od_config, "diffusion_kv_mode", None) is DiffusionKVCacheMode.PAGED_SCHEDULER
                    and getattr(self.model_runner, "kv_cache_config", None) is not None
                ):
                    self._vae_tile_sleeping_pools |= {"kv_cache"}
            return freed

    def _sleep(self, level: int) -> int:
        """
        Put the worker to sleep, offloading model weights.

        Args:
            level: Sleep level. Level 1 offloads weights, level 2 also saves buffers.
        """
        backend = getattr(getattr(self, "model_runner", None), "offload_backend", None)
        if getattr(backend, "retains_resident_storage", False) is True:
            raise ValueError("Cannot sleep while DLO retains resident layers")
        progress = getattr(getattr(self, "model_runner", None), "_kv_receive_progress", None)
        if progress is not None and progress.submitted:
            raise RuntimeError("Cannot sleep with live native KV prefetch reservations; finish requests first")
        # The config validator rejects sleep for the native paged path. Keep
        # this worker-side guard precise as well: test doubles and legacy
        # configs may expose arbitrary attributes through Mock/getattr.
        if (
            getattr(self.od_config, "diffusion_kv_mode", DiffusionKVCacheMode.DENSE_LEGACY)
            is DiffusionKVCacheMode.PAGED_SCHEDULER
            and getattr(self.od_config, "kv_transfer_config", None) is not None
        ):
            raise ValueError("Cannot sleep while native KV connector memory is registered")
        allocator = _get_mem_allocator_instance()

        usage_before = allocator.get_current_usage()

        if level == 2 and self.model_runner is not None:
            self.model_runner.release_captured_graphs()
            logger.info(f"[Worker {self.rank}] CUDA Graphs cleared.")
            model = self.model_runner.pipeline
            assert model is not None, "Pipeline not initialized"
            self._sleep_saved_buffers = {name: buffer.cpu().clone() for name, buffer in model.named_buffers()}

        if is_unified(self.od_config) and self.model_runner is not None:
            weight_runtime = getattr(self.model_runner, "weight_runtime", None)
            runtime = getattr(weight_runtime, "runtime", None)
            if runtime is not None:
                runtime.before_sleep()

        free_mem_before = current_omni_platform.get_free_memory()

        # Level 1: Offload weights; Level 2: Total Discard
        offload_tags = ("weights",) if level == 1 else tuple()
        self._sleep_discarded_weights = level == 2
        allocator.sleep(offload_tags=offload_tags)

        current_omni_platform.empty_cache()
        current_omni_platform.synchronize()

        free_mem_after = current_omni_platform.get_free_memory()
        try:
            total_mem = current_omni_platform.get_device_total_memory()
        except (NotImplementedError, AttributeError):
            total_mem = torch.cuda.get_device_properties(self.device).total_memory

        phys_freed_bytes = max(0, free_mem_after - free_mem_before)
        phys_used_bytes = total_mem - free_mem_after

        if usage_before > 0:
            logger.info(
                f"[Diffusion Worker {self.rank}] Sleep Level {level}: "
                f"physically freed {phys_freed_bytes / GiB_bytes:.2f} GiB, "
                f"{phys_used_bytes / GiB_bytes:.2f} GiB is still in use."
            )
        else:
            logger.info(f"[Worker {self.rank}] Sleep Level {level} completed (GPU was already empty).")
        logger.info(f"[Worker {self.rank}] Memory usage before sleep: {usage_before / GiB_bytes:.2f} GiB.")
        return usage_before

    def wake_up(self, tags: list[str] | None = None) -> bool:
        runtime = vars(self).get("_vae_tile_runtime")
        if runtime is None or not runtime.has_runners:
            return self._wake_up(tags)
        guard = (
            runtime.gate.closed("wake_up", drain_hooks=_vae_tile_drain_hooks(self))
            if not self._vae_tile_sleeping_pools or (tags and set(tags) == {"kv_cache"})
            else runtime.weight_mutation("wake_up")
        )
        with guard:
            restored = self._wake_up(tags)
            if restored:
                self._vae_tile_sleeping_pools = (
                    frozenset() if tags is None else self._vae_tile_sleeping_pools.difference(tags)
                )
        if restored:
            _resume_vae_tiles(self)
        return restored

    def _wake_up(self, tags: list[str] | None) -> bool:
        """
        Wake up the worker from sleep mode.

        Re-activates the memory allocator for the specified tags and restores
        model buffers from CPU back to GPU if they were saved during Level 2 sleep.

        Args:
            tags: List of memory pool tags to re-activate (e.g., ["weights"]
                  to match Level 1 sleep). If None, all pools are re-activated.
        """
        allocator = _get_mem_allocator_instance()
        wake_tags = tags
        if is_unified(self.od_config):
            if wake_tags is not None and "weights" in wake_tags and "weight_slots" not in wake_tags:
                wake_tags = [*wake_tags, "weight_slots"]
        allocator.wake_up(wake_tags)
        current_omni_platform.synchronize()
        if self.model_runner is not None and (tags is None or "kv_cache" in tags):
            self.model_runner.refresh_diffusion_kv_block_table_layout()
        if len(self._sleep_saved_buffers) and self.model_runner is not None:
            model = self.model_runner.pipeline
            assert model is not None, "Pipeline not initialized"
            for name, buffer in model.named_buffers():
                if name in self._sleep_saved_buffers:
                    buffer.data.copy_(self._sleep_saved_buffers[name].data)
            self._sleep_saved_buffers = {}
            logger.info(f"[Worker {self.rank}] Buffers restored from CPU.")
        if is_unified(self.od_config) and self.model_runner is not None:
            weight_runtime = getattr(self.model_runner, "weight_runtime", None)
            runtime = getattr(weight_runtime, "runtime", None)
            if runtime is not None:
                runtime.after_wake()
        logger.info(f"[Worker {self.rank}] Wake-up complete.")
        return True

    def synchronize_device(self, timeout: float | None = None) -> None:
        """Wait until this rank has no device work left.

        A KV prefetch still receiving on its background thread has queued no
        device work yet, so it is joined first. ``timeout`` bounds that join
        (and the multi-process worker's output drain before this call); the
        device wait itself is unbounded.
        """
        manager = getattr(self.model_runner, "kv_transfer_manager", None)
        if manager is not None and not manager.wait_prefetch(timeout=timeout):
            raise TimeoutError("Diffusion KV prefetch did not finish before pause")
        current_omni_platform.synchronize()

    def handle_sleep_task(self, task: OmniSleepTask | dict) -> OmniACK | None:
        task_id = task.get("task_id", "unknown") if isinstance(task, dict) else task.task_id

        self._sleep_discarded_weights = False
        try:
            request = OmniSleepTask(**task) if isinstance(task, dict) else task
            current_omni_platform.synchronize()
            free_before = current_omni_platform.get_free_memory(self.device)
            allocator_freed = self.sleep(level=request.level)
            current_omni_platform.synchronize()
            free_after = current_omni_platform.get_free_memory(self.device)
            phys_freed = max(0, free_after - free_before)
            freed = max(int(allocator_freed), phys_freed)
            discarded = request.level == 2
            error = None
        except Exception as exc:
            logger.exception("Diffusion sleep failed on this Worker rank")
            freed = 0
            discarded = self._sleep_discarded_weights
            error = f"{type(exc).__name__}: {exc}"

        gathered_outcomes = False
        try:
            outcomes = _all_gather_rank_values((freed, discarded, error))
            gathered_outcomes = True
            discarded = any(dropped for _, dropped, _ in outcomes)
            failures = [f"rank {rank}: {err}" for rank, (_, _, err) in enumerate(outcomes) if err]
            if failures:
                raise RuntimeError("Diffusion sleep failed on " + "; ".join(failures))
            if self.rank != 0:
                return None

            real_freed = sum(size for size, _, _ in outcomes)
            try:
                total_mem = current_omni_platform.get_device_total_memory()
            except (NotImplementedError, AttributeError):
                total_mem = torch.cuda.get_device_properties(self.device).total_memory
            residual_gib = (total_mem - free_after) / GiB_bytes
            ack = OmniACK(
                task_id=task_id,
                status="SUCCESS",
                stage_id=self.stage_id,
                rank=self.rank,
                freed_bytes=real_freed,
                # return RL need metadata
                metadata={
                    "source": f"Platform_{current_omni_platform.get_device_name()}",
                    "total_freed_gib": f"{real_freed / GiB_bytes:.2f}",
                    "allocator_freed_gib": f"{allocator_freed / GiB_bytes:.2f}",
                    "physical_freed_gib": f"{phys_freed / GiB_bytes:.2f}",
                    "rank_residual_gib": f"{residual_gib:.2f}",
                },
            )
            logger.info(f"[Worker {self.rank}] ACK emitted. Freed {real_freed / GiB_bytes:.2f} GiB.")
            return ack
        except Exception as e:
            logger.error(f"Sleep failed: {e}", exc_info=True)
            metadata = {"weights_discarded": discarded} if gathered_outcomes else {}
            return OmniACK(task_id=task_id, status="ERROR", error_msg=str(e), metadata=metadata)

    def handle_wake_task(self, task: OmniWakeTask | dict) -> OmniACK | None:
        task_id = task.get("task_id", "unknown") if isinstance(task, dict) else task.task_id

        def wake_local() -> None:
            request = OmniWakeTask(**task) if isinstance(task, dict) else task
            if not self.wake_up(tags=request.tags):
                raise RuntimeError("Diffusion worker failed to restore memory pools")
            current_omni_platform.synchronize()

        try:
            _run_and_gather_rank_values("Diffusion wake", wake_local)
            if self.rank != 0:
                return None

            free_now = current_omni_platform.get_free_memory(self.device)
            try:
                total_mem = current_omni_platform.get_device_total_memory()
            except (NotImplementedError, AttributeError):
                total_mem = torch.cuda.get_device_properties(self.device).total_memory
            current_used_gib = (total_mem - free_now) / (1024**3)

            return OmniACK(
                task_id=task_id,
                status="SUCCESS",
                stage_id=self.stage_id,
                rank=self.rank,
                metadata={
                    "state": "WARM",
                    "source": f"Platform_{current_omni_platform.get_device_name()}",
                    "current_vram_gib": f"{current_used_gib:.2f}",
                },
            )
        except Exception as e:
            logger.error(f"Wake-up failed on Rank {self.rank}: {e}", exc_info=True)
            return OmniACK(task_id=task_id, status="ERROR", error_msg=str(e))

    def _sleep_allocator(self, tag: str) -> Any:
        if not getattr(self.od_config, "enable_sleep_mode", False):
            return None
        current_omni_platform.synchronize()
        gc.collect()
        allocator = _get_mem_allocator_instance()
        if tag == "weights":
            assert allocator.get_current_usage() == 0, "Sleep mode can only be used for one instance per process."
            self._owns_sleep_pool = True
        return allocator

    def _build_unified_memory_pools(self) -> WorkerMemoryPools:
        return WorkerMemoryPools(self._sleep_allocator("weights"))

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        allocator = self._sleep_allocator(tag)
        if allocator is None:
            return nullcontext()
        logger.info(f"[Worker {self.rank}] Activating Diffusion CuMem pool for tag: {tag}")
        return allocator.use_memory_pool(tag=tag)

    def _shutdown_services(self, owns_parallel: bool) -> Exception | None:
        lora_error = None
        model_runner = getattr(self, "model_runner", None)
        lora_manager = getattr(self, "lora_manager", None)
        self.lora_manager = None
        try:
            if lora_manager is not None:
                lora_manager.close()
        except Exception as exc:
            logger.exception("Failed to close diffusion LoRA manager")
            lora_error = exc.with_traceback(None)
        del lora_manager

        # WTE retains the pipeline independently of model_runner. Close its
        # transport before distributed teardown and drop both references before
        # releasing the model's memory pools.
        weight_transfer_engine = getattr(self, "weight_transfer_engine", None)
        self.weight_transfer_engine = None
        try:
            if weight_transfer_engine is not None:
                weight_transfer_engine.shutdown()
        except Exception:
            logger.exception("Failed to shut down diffusion weight transfer engine")
        finally:
            del weight_transfer_engine

        if model_runner is not None:
            mgr = getattr(model_runner, "kv_transfer_manager", None)
            if mgr is None:
                mgr = getattr(model_runner, "_kv_transfer_manager", None)
            offload_backend = getattr(model_runner, "offload_backend", None)
            del model_runner
            try:
                if offload_backend is not None:
                    offload_backend.shutdown()
            except Exception:
                logger.exception("Failed to shut down diffusion offload backend during shutdown")
            try:
                if mgr is not None:
                    mgr.close()
            except Exception:
                logger.exception("Failed to close diffusion KV transfer manager during shutdown")
            del offload_backend, mgr

        try:
            if owns_parallel:
                shutdown_kv_connector()
        except Exception:
            logger.exception("Failed to shutdown diffusion KV connector")
        return lora_error

    def shutdown(self) -> None:
        """Shutdown the worker and release process-global resources."""
        clear_process_weight_backend(owner=self)
        if getattr(self, "_shutdown_complete", False):
            return
        owns_parallel = getattr(self, "_owns_parallel", True)
        unified_mode = is_unified(getattr(self, "od_config", None))
        lora_error = None
        try:
            _close_vae_tile_runtime(self)
            if unified_mode:
                try:
                    close_weight_runtime = getattr(getattr(self, "model_runner", None), "close_weight_runtime", None)
                    if close_weight_runtime is not None:
                        close_weight_runtime()
                except Exception:
                    logger.exception("Failed to close the unified weight runtime during shutdown")
                finally:
                    close_weight_runtime = None
        finally:
            if not getattr(self, "_services_stopped", False):
                lora_error = self._shutdown_services(owns_parallel)
                self._services_stopped = True

        self._shutdown_complete = True
        model_runner = getattr(self, "model_runner", None)
        self.model_runner = None
        self.profiler = None
        self._sleep_saved_buffers = {}
        self._step_lora_state = {}

        try:
            a2a_permute = sys.modules.get("vllm_omni.diffusion.distributed.a2a_permute")
            if a2a_permute is not None and owns_parallel:
                a2a_permute.clear_a2a_permute_workspaces()
        except Exception:
            logger.exception("Failed to release fused Ulysses symmetric-memory workspaces")

        if unified_mode and owns_parallel:
            try:
                from vllm_omni.diffusion.weight_management.group import destroy_allgather_groups

                destroy_allgather_groups()
            except Exception:
                logger.exception("Failed to destroy diffusion AllGather groups during shutdown")

        try:
            if getattr(self, "_owns_world", True):
                destroy_distributed_env()
            else:
                try:
                    if owns_parallel and model_parallel_is_initialized():
                        destroy_model_parallel()
                finally:
                    if self._borrowed_world is not None:
                        self._borrowed_world.close()
        except Exception:
            logger.exception("Failed to destroy diffusion distributed environment")

        # Drop the local runner only after its background services are stopped.
        # Tensor finalizers must run before release_pools(), otherwise the
        # singleton keeps allocations visible to the next sleep-enabled worker.
        del model_runner
        owns_sleep_pool = getattr(self, "_owns_sleep_pool", False)
        if owns_sleep_pool:
            try:
                current_omni_platform.synchronize()
            except Exception:
                logger.exception("Failed to synchronize diffusion device during shutdown")
        try:
            gc.collect()
        except Exception:
            logger.exception("Failed to collect diffusion model resources during shutdown")
        if owns_sleep_pool:
            try:
                allocator = _get_mem_allocator_instance()
                if allocator.get_current_usage():
                    gc.collect()
                if current_omni_platform.is_cuda() or current_omni_platform.is_rocm():
                    from vllm_omni.patch import release_cumem_allocations_for_shutdown

                    retired_bytes = release_cumem_allocations_for_shutdown(allocator)
                    if retired_bytes:
                        logger.info(
                            "Diffusion shutdown retired %.2f GiB of remaining CuMem allocations",
                            retired_bytes / GiB_bytes,
                        )
                allocator.release_pools()
                self._owns_sleep_pool = False
                # Re-collect after dropping the pool references so their
                # finalizers remove every tracked allocation before the next
                # inline worker checks get_current_usage().
                gc.collect()
                remaining_usage = allocator.get_current_usage()
                if remaining_usage:
                    logger.warning(
                        "Diffusion CuMem allocator still tracks %s bytes after shutdown",
                        remaining_usage,
                    )
            except Exception:
                logger.exception("Failed to release diffusion CuMem pools during shutdown")
        if lora_error is not None:
            raise lora_error


class CustomPipelineWorkerExtension:
    def re_init_pipeline(self, custom_pipeline_args: dict[str, Any]) -> None:
        """
        Re-initialize the pipeline with custom arguments.

        Args:
            custom_pipeline_args: Dictionary of arguments for custom pipeline initialization
        """

        worker = cast(DiffusionWorker, self)
        if worker._weight_update_active:
            raise RuntimeError("Cannot replace the pipeline during an active weight update.")
        _close_vae_tile_runtime(worker)
        # Release the engine's reference to the old pipeline before replacing it.
        if worker.weight_transfer_engine is not None:
            # Upstream shutdown drops the packed consumer without closing it; release
            # an in-flight transfer's IPC mapping here because this worker stays alive.
            packed_consumer = getattr(worker.weight_transfer_engine, "_packed_consumer", None)
            worker.weight_transfer_engine.shutdown()
            if packed_consumer is not None:
                packed_consumer.close()
            worker.weight_transfer_engine = None

        # Clean up old pipeline
        model_runner = cast(DiffusionModelRunner, worker.model_runner)
        if is_unified(worker.od_config):
            if worker.lora_manager is not None:
                worker.lora_manager.close()
                worker.lora_manager = None
            model_runner.close_weight_runtime()
            gc.collect()
            current_omni_platform.empty_cache()
        elif model_runner.pipeline is not None:
            del model_runner.pipeline
            gc.collect()
            torch.accelerator.empty_cache()

        # Get custom pipeline class name
        custom_pipeline_name = custom_pipeline_args["pipeline_class"]

        # Use the DiffusionWorker's load_model method which handles the forward context
        worker.load_model(
            load_format="custom_pipeline",
            custom_pipeline_name=custom_pipeline_name,
        )
        worker._init_weight_transfer_engine()
        worker.init_lora_manager()


@dataclass
class _PendingStepEvent:
    """Device event that gates a non-terminal Step-PP result reply without SHM packing."""

    event: Any


class WorkerProc:
    """Wrapper that runs one Worker in a separate process."""

    _video_shm: StreamingVideoSHM | None = None
    _chunk_video_shm: StreamingVideoSHM | None = None

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        gpu_id: int,
        broadcast_handle,
        wake_event: Event,
        worker_extension_cls: str | None = None,
        custom_pipeline_args: dict[str, Any] | None = None,
    ):
        self.od_config = od_config
        self.gpu_id = gpu_id
        self.wake_event = wake_event

        # Inter-process Communication
        self.context = zmq.Context(io_threads=2)

        # Initialize MessageQueue reader from handle
        self.mq = MessageQueue.create_from_handle(broadcast_handle, gpu_id)

        self.result_mq = None
        self.result_mq_handle = None

        # Each worker creates its own result MessageQueue (as writer).
        # The executor creates one reader per worker to collect responses.
        # This supports DP multi-concurrency where all ranks reply independently.
        self.result_mq = MessageQueue(n_reader=1, n_local_reader=1, local_reader_ranks=[0])
        self.result_mq_handle = self.result_mq.export_handle()
        logger.info(f"Worker {gpu_id} created result MessageQueue")

        assert od_config.master_port is not None

        # Create worker using WorkerWrapperBase for extension support
        self.worker = self._create_worker(gpu_id, od_config, worker_extension_cls, custom_pipeline_args)
        self._running = True

        self._async_output_queue: queue.Queue | None = None
        self._async_output_thread: threading.Thread | None = None
        self._async_output_done = threading.Condition()
        self._video_shm = StreamingVideoSHM() if self.od_config.step_execution else None
        self._async_output_pending = 0
        # CHUNK_READY packs share ``_async_output_pending`` so drain waits for
        # them, and use this counter so COMPUTE_DONE is enqueued only after
        # those packs are already on ``result_mq``.
        self._chunk_output_pending = 0
        # MessageQueue.acquire_write() is single-writer: it reads current_idx,
        # writes that block, then advances the index. The async output thread
        # enqueues OUTPUT_READY while the main loop enqueues COMPUTE_DONE, so
        # unsynchronized writers can target the same block and drop a message.
        self._result_mq_lock = threading.Lock()
        self._async_output_device: torch.device | None = None
        if not self.od_config.step_execution or self.od_config.parallel_config.pipeline_parallel_size > 1:
            self.worker.worker._async_output_drain = self.drain_async_outputs
            self._async_output_device = self._resolve_async_output_device()
            self._async_output_queue = queue.Queue()
            self._async_output_thread = threading.Thread(
                target=self._async_output_loop,
                daemon=True,
                name="DiffusionAsyncOutput",
            )
            self._async_output_thread.start()

    @staticmethod
    def _generate_async_output_id() -> str:
        return uuid.uuid4().hex

    def _create_worker(
        self,
        gpu_id: int,
        od_config: OmniDiffusionConfig,
        worker_extension_cls: str | None,
        custom_pipeline_args: dict[str, Any] | None = None,
    ) -> WorkerWrapperBase:
        """Create a worker instance. Override in subclasses for different worker types."""
        worker_cls_path = current_omni_platform.get_diffusion_worker_cls()
        base_worker_class = resolve_obj_by_qualname(worker_cls_path)
        wrapper = WorkerWrapperBase(
            gpu_id=gpu_id,
            od_config=od_config,
            worker_extension_cls=worker_extension_cls,
            custom_pipeline_args=custom_pipeline_args,
            base_worker_class=base_worker_class,
        )
        return wrapper

    def _enqueue_result(self, msg: Any) -> None:
        """Serialize writes to the single-writer result queue."""
        with self._result_mq_lock:
            assert self.result_mq is not None, "Result queue not initialized"
            self.result_mq.enqueue(msg)

    def _return_result(self, output: Any, rpc_id: str | None = None) -> None:
        """Reply to client, only on rank 0."""
        if self.result_mq is None:
            return
        if isinstance(output, OmniACK):
            self._enqueue_result(output)
            return

        # Async path: enqueue compute_done immediately, bg thread does D2H+SHM.
        # CHUNK_READY packs already queued for this forward must hit result_mq
        # first so the result pump delivers them before the RPC future resolves.
        if not self.od_config.step_execution and isinstance(output, (DiffusionOutput, BatchRunnerOutput)):
            async_output_id = WorkerProc._generate_async_output_id()
            gpu_event = current_omni_platform.record_device_event()
            with self._async_output_done:
                self._async_output_pending += 1
            assert self._async_output_queue is not None, "Async output queue not initialized"
            self._async_output_queue.put((output, async_output_id, gpu_event))
            msg = AsyncDiffusionOutput(
                kind=AsyncOutputKind.COMPUTE_DONE,
                rpc_id=rpc_id,
                async_output_id=async_output_id,
            )
            self._enqueue_result(msg)
            return

        # Sync path (original, or async fallback).
        try:
            if self._video_shm is None:
                pack_diffusion_output_shm(output)
            else:
                pack_diffusion_output_shm(output, video_shm=self._video_shm)
        except (TypeError, ValueError):
            raise
        except Exception as e:
            # Typed media that fails to pack is left unprepared/on device (the
            # pack is failure-atomic and does not mutate it), so enqueueing it
            # would ship a broken payload. Re-raise memory/packing failures here
            # instead of swallowing them for typed media.
            if (isinstance(e, OSError) and e.errno == errno.ENOSPC) or payload_carries_typed_media(output):
                raise
            if hasattr(output, "output"):
                logger.warning("SHM pack failed for model output: %s", e)
        self._enqueue_result(output)

    def _resolve_async_output_device(self) -> torch.device:
        """Resolve the worker's selected device on the worker thread."""
        # init_device() already selected the worker's device. gpu_id is the
        # worker rank, which need not be the device index on every platform.
        # Platforms whose get_torch_device() omits the index (e.g. TPU) use
        # the index that set_device() selected on the worker thread.
        device = self.worker.device
        if device.index is None and device.type != "cpu":
            device = torch.device(device.type, torch.accelerator.current_device_index())
        return device

    def _async_output_loop(self):
        """Background thread: D2H + SHM packing and Step-PP event synchronization.

        Uses a side stream so D2H transfers do not block the default stream
        where the next forward runs.
        """
        try:
            with closing(StreamingVideoSHM()) as video_shm:
                self._chunk_video_shm = video_shm
                self._process_async_outputs(video_shm)
        finally:
            release_pinned_d2h_buffer()

    def _process_async_outputs(self, video_shm: StreamingVideoSHM) -> None:
        output_queue = self._async_output_queue
        assert output_queue is not None, "Async output queue not initialized"
        transport_options: dict[str, Any] = {}
        if self.od_config.video_output_transport.enable_registered_shm is True:
            transport_options["enable_registered_shm"] = True
        d2h_stream: torch.Stream | None = None
        init_error_msg: str | None = None
        try:
            device = getattr(self, "_async_output_device", None)
            if device is None:
                device = self._resolve_async_output_device()
            if device.type != "cpu" and device.index is not None:
                torch.accelerator.set_device_index(device.index)
            d2h_stream = torch.Stream(device=device)
        except Exception as exc:
            logger.exception("Async output thread initialization failed")
            init_error_msg = str(exc) or type(exc).__name__
        while True:
            item = output_queue.get()
            if item is None:
                break
            job = _coerce_async_output_job(item)
            dependency = job.gpu_event
            try:
                if init_error_msg is not None:
                    if isinstance(job.output, RpcReply):
                        self._enqueue_result(
                            RpcReply(
                                rpc_id=job.output.rpc_id,
                                error=f"Background step reply failed: {init_error_msg}",
                            )
                        )
                    else:
                        self._enqueue_result(
                            self._async_output_message(
                                job,
                                output=None,
                                error="Background D2H/SHM packing failed",
                            )
                        )
                    continue
                if isinstance(dependency, _PendingStepEvent):
                    if dependency.event is not None:
                        dependency.event.synchronize()
                    self._enqueue_result(job.output)
                    continue
                assert d2h_stream is not None
                # Cross-stream ordering: wait for default stream to finish
                # writing the output tensors before the side stream reads.
                if dependency is not None:
                    d2h_stream.wait_event(dependency)
                if job.kind == AsyncOutputKind.CHUNK_READY:
                    pack_diffusion_output_shm(
                        job.output, d2h_stream=d2h_stream, video_shm=video_shm, **transport_options
                    )
                else:
                    payload = job.output.result if isinstance(job.output, RpcReply) else job.output
                    pack_diffusion_output_shm(payload, d2h_stream=d2h_stream, **transport_options)
                d2h_stream.synchronize()
                if (
                    not isinstance(job.output, RpcReply)
                    and job.output is not None
                    and hasattr(job.output, "async_output_id")
                    and getattr(job.output, "async_output_id", None) is None
                ):
                    job.output.async_output_id = job.async_output_id

                if isinstance(job.output, RpcReply):
                    # PP step_done still means the final payload is ready. Only
                    # the worker RPC loop is released early, not the Future.
                    self._enqueue_result(job.output)
                else:
                    self._enqueue_result(self._async_output_message(job))
            except Exception as exc:
                logger.exception("Async output or step completion failed for id '%s'", job.async_output_id)
                if isinstance(job.output, RpcReply):
                    self._enqueue_result(
                        RpcReply(rpc_id=job.output.rpc_id, error=f"Background step reply failed: {exc}")
                    )
                else:
                    self._enqueue_result(
                        self._async_output_message(
                            job,
                            output=None,
                            error="Background D2H/SHM packing failed",
                        )
                    )
            finally:
                with self._async_output_done:
                    # Clamped: only items enqueued by _return_result, emit_chunk,
                    # and deferred PP role replies are counted.
                    self._async_output_pending = max(0, self._async_output_pending - 1)
                    if job.kind == AsyncOutputKind.CHUNK_READY:
                        self._chunk_output_pending = max(0, getattr(self, "_chunk_output_pending", 0) - 1)
                    self._async_output_done.notify_all()

    @staticmethod
    def _async_output_message(
        job: _AsyncOutputJob,
        *,
        output: Any | None = None,
        error: str | None = None,
    ) -> AsyncDiffusionOutput:
        """Build the result-queue envelope for one packed async output."""
        if output is None and error is None:
            output = job.output
        message = AsyncDiffusionOutput(
            kind=job.kind,
            async_output_id=job.async_output_id,
            output=output,
            error=error,
        )
        if job.kind == AsyncOutputKind.CHUNK_READY:
            message.request_id = job.request_id
            message.chunk_index = job.chunk_index
        return message

    def _wait_chunk_outputs(self, timeout: float | None = None) -> bool:
        """Block until CHUNK_READY packs from this forward are on ``result_mq``."""
        if timeout is None:
            timeout = _ASYNC_OUTPUT_DRAIN_TIMEOUT_S
        with self._async_output_done:
            if getattr(self, "_chunk_output_pending", 0) == 0:
                return True
            return bool(
                self._async_output_done.wait_for(
                    lambda: getattr(self, "_chunk_output_pending", 0) == 0,
                    timeout=timeout,
                )
            )

    def _make_emit_chunk(self, request_id: str) -> Callable[[DiffusionOutput], None]:
        """Return the media-rank emitter. It never sends ``COMPUTE_DONE``."""

        def emit_chunk(output: DiffusionOutput) -> None:
            if not isinstance(output, DiffusionOutput):
                raise TypeError(f"emit_chunk expected DiffusionOutput, got {type(output).__name__}")
            if output.finished:
                raise ValueError("request chunk emit requires DiffusionOutput.finished=False")
            if self._async_output_queue is None:
                raise RuntimeError("request chunk emit requires the async output queue")
            async_output_id = WorkerProc._generate_async_output_id()
            output.async_output_id = async_output_id
            gpu_event = current_omni_platform.record_device_event()
            with self._async_output_done:
                self._async_output_pending += 1
                self._chunk_output_pending = getattr(self, "_chunk_output_pending", 0) + 1
            self._async_output_queue.put(
                _AsyncOutputJob(
                    output=output,
                    async_output_id=async_output_id,
                    gpu_event=gpu_event,
                    kind=AsyncOutputKind.CHUNK_READY,
                    request_id=request_id,
                    chunk_index=output.chunk_index,
                )
            )

        return emit_chunk

    @contextmanager
    def _request_chunk_transport(self, method: str, should_reply: bool) -> Iterator[None]:
        """Close emits and drain chunks before either success or error RPC return."""
        if method not in _REQUEST_CHUNK_EXECUTE_METHODS or self.od_config.step_execution:
            yield
            return
        factory = self._make_emit_chunk if should_reply and self.result_mq is not None else None
        forward_error: BaseException | None = None
        try:
            with request_chunk_transport(factory):
                yield
        except BaseException as exc:
            forward_error = exc
            raise
        finally:
            if not self._wait_chunk_outputs():
                # Returning an error while old chunks remain queued would allow
                # the same request id to be reused before its output retires.
                # Stop this Worker; the failure monitor tears down the group.
                pending = int(getattr(self, "_chunk_output_pending", 0) or 0)
                logger.error(
                    "Worker %s: request CHUNK_READY drain timed out with %s pack(s) still "
                    "pending (method=%s); shutting down Worker to avoid request-id reuse. "
                    "forward_error=%r",
                    self.gpu_id,
                    pending,
                    method,
                    forward_error,
                )
                raise SystemExit("Request chunk outputs did not drain; refusing to reuse the Worker") from forward_error

            if self._chunk_video_shm is not None:
                self._chunk_video_shm.discard()

    def drain_async_outputs(self, timeout: float | None = None) -> bool:
        """Block until background D2H/SHM packing has no work left.

        Returns False if outputs are still in flight when ``timeout`` expires.
        """
        if timeout is None:
            timeout = _ASYNC_OUTPUT_DRAIN_TIMEOUT_S
        with self._async_output_done:
            if self._async_output_pending == 0:
                return True
            drained = self._async_output_done.wait_for(lambda: self._async_output_pending == 0, timeout=timeout)
            pending = self._async_output_pending
        if not drained:
            logger.warning(
                "Worker %d: %d async output(s) still in flight after %.1fs; "
                "releasing device memory now may drop OUTPUT_READY messages",
                self.gpu_id,
                pending,
                timeout,
            )
        return drained

    def shutdown(self, *, from_signal: bool = False) -> None:
        """Stop background work and release worker-owned IPC resources."""
        self._running = False

        if self._video_shm is not None:
            try:
                self._video_shm.close()
            except Exception:
                logger.warning("Worker %d: Failed to close streaming video SHM", self.gpu_id, exc_info=True)
        if self._async_output_queue is not None:
            self._async_output_queue.put(None)
        if self._async_output_thread is not None:
            join_timeout = (
                _SIGNAL_ASYNC_OUTPUT_THREAD_JOIN_TIMEOUT_S if from_signal else _ASYNC_OUTPUT_THREAD_JOIN_TIMEOUT_S
            )
            self._async_output_thread.join(timeout=join_timeout)
            if self._async_output_thread.is_alive():
                logger.warning(
                    "Worker %d: Async output thread did not stop before shutdown",
                    self.gpu_id,
                )

        try:
            if not from_signal:
                self.worker.shutdown()
        finally:
            if self.mq is not None:
                self.mq.shutdown()
                self.mq = None

            # The worker creates this queue's shared-memory ring buffer.
            # Dropping the final creator reference invokes
            # ShmRingBuffer.__del__, which closes and unlinks it before
            # multiprocessing.resource_tracker exits.
            if self.result_mq is not None and (
                self._async_output_thread is None or not self._async_output_thread.is_alive()
            ):
                result_mq = self.result_mq
                self.result_mq = None
                result_mq.shutdown()
                del result_mq
                gc.collect()

    def _gather_rpc_rank_statuses(self, status: dict[str, Any]) -> list[dict[str, Any]]:
        if not torch.distributed.is_initialized():
            return [status]

        world_size = torch.distributed.get_world_size()
        statuses: list[dict[str, Any] | None] = [None] * world_size
        torch.distributed.all_gather_object(
            statuses,
            status,
            group=get_world_group().cpu_group,
        )
        missing_ranks = [rank for rank, rank_status in enumerate(statuses) if rank_status is None]
        if missing_ranks:
            logger.warning("RPC rank status gather returned missing entries for ranks: %s", missing_ranks)
        return [s for s in statuses if s is not None]

    def _is_stage_leader(self) -> bool:
        """Check if this worker is the leader of its PP stage (tp=sp=cfg=dp=0)."""
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        from vllm_omni.diffusion.distributed.parallel_state import (
            get_classifier_free_guidance_rank,
            get_data_parallel_rank,
            get_sequence_parallel_rank,
        )

        return (
            get_sequence_parallel_rank() == 0
            and get_classifier_free_guidance_rank() == 0
            and get_tensor_model_parallel_rank() == 0
            and get_data_parallel_rank() == 0
        )

    @staticmethod
    def _record_nonblocking_step_event() -> Any | None:
        """Record a non-blocking device event on the current stream.

        Unlike ``current_omni_platform.record_device_event()``, this never
        synchronizes the current stream on the worker thread (for example,
        NPU's D2H helper synchronizes before recording for HCCL writes).
        """
        if not torch.accelerator.is_available():
            return None

        event = torch.Event()
        event.record()
        return event

    def _execute_role_rpc(self, rpc_request: dict) -> None:
        """Execute a role-based RPC and send independent replies per role.

        Two-phase Step-PP protocol: first stage leader replies "entry" (PP0 done),
        last stage leader replies "result" (full step done), middle stages execute
        but don't reply. Errors are fanned out to all reply_roles.
        """
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_pipeline_parallel_rank,
            get_pipeline_parallel_world_size,
        )
        from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

        reply_roles = rpc_request.get("reply_roles", {})
        if not reply_roles:
            logger.warning("_execute_role_rpc called without reply_roles; ignoring")
            return

        # Determine this worker's role
        pp_rank = get_pipeline_parallel_rank()
        pp_size = get_pipeline_parallel_world_size()
        is_leader = self._is_stage_leader()

        is_first_stage_leader = (pp_rank == 0) and is_leader
        is_last_stage_leader = (pp_rank == pp_size - 1) and is_leader

        try:
            # Role selection owns reply routing. Preserve this rank's result;
            # legacy primary-only routing drops the last PP rank's output.
            local_rpc_request = {**rpc_request, "output_rank": self.gpu_id}
            result, _ = self._execute_rpc(local_rpc_request)

            # Send role-based replies
            if is_first_stage_leader and self.result_mq is not None:
                # PP0 done: entry readiness with None result
                self._enqueue_result(RpcReply(rpc_id=reply_roles["entry"], result=None))

            if is_last_stage_leader and self.result_mq is not None:
                reply = RpcReply(rpc_id=reply_roles["result"], result=result)
                batch_outputs = result.runner_outputs if isinstance(result, BatchRunnerOutput) else ()
                is_all_terminal = bool(batch_outputs) and all(item.finished for item in batch_outputs)
                is_non_terminal_step = bool(batch_outputs) and all(
                    not item.finished and item.result is None for item in batch_outputs
                )
                deferred_job: tuple[RpcReply, str, Any] | None = None
                if self._async_output_queue is not None and not self.od_config.streaming_output and is_all_terminal:
                    # Terminal states have been retired by the runner, so their
                    # output tensors cannot be reused by the next input batch.
                    # Streaming/mixed batches keep synchronous transport because
                    # their live states may still own mutable output storage.
                    gpu_event = current_omni_platform.record_device_event()
                    if gpu_event is None and not current_omni_platform.is_cpu() and torch.accelerator.is_available():
                        # Without a cross-stream event, fence producer writes
                        # before the side stream starts D2H.
                        current_omni_platform.synchronize()
                    deferred_job = (reply, reply.rpc_id, gpu_event)
                elif self._async_output_queue is not None and is_non_terminal_step:
                    # Non-terminal steps carry no output tensors to pack, but
                    # their GPU forward and latent send are asynchronous. Wait
                    # on a non-blocking device event in the background thread so
                    # the Engine does not schedule the request's next step
                    # before this stage completes device execution.
                    step_event = self._record_nonblocking_step_event()
                    if step_event is not None:
                        deferred_job = (reply, reply.rpc_id, _PendingStepEvent(step_event))

                if deferred_job is not None:
                    assert self._async_output_queue is not None
                    with self._async_output_done:
                        self._async_output_pending += 1
                    self._async_output_queue.put(deferred_job)
                else:
                    if isinstance(result, BaseRunnerOutput) and not is_non_terminal_step:
                        pack_diffusion_output_shm(result)
                    self._enqueue_result(reply)

        except Exception as exc:
            error_str = str(exc) or type(exc).__name__
            logger.error("Role-based RPC %s failed: %s", rpc_request.get("method"), error_str, exc_info=True)
            _cleanup_after_execution_error(exc)

            # Fan out error to all roles so both futures complete
            if self.result_mq is not None:
                for role_id in reply_roles.values():
                    self._enqueue_result(RpcReply(rpc_id=role_id, error=error_str))

    def _execute_rpc(self, rpc_request: dict) -> tuple[object | None, bool]:
        """Execute an RPC request and indicate whether to reply."""
        method = rpc_request["method"]
        args = rpc_request.get("args", ())
        kwargs = rpc_request.get("kwargs", {})
        output_rank = rpc_request.get("output_rank")
        exec_all_ranks = rpc_request.get("exec_all_ranks", False)
        collect_rank_status = rpc_request.get("collect_rank_status", False)
        wave_id = rpc_request.get("wave_id")

        if collect_rank_status and not exec_all_ranks:
            raise ValueError("collect_rank_status requires exec_all_ranks=True so all ranks enter the status gather")

        should_execute = exec_all_ranks or output_rank is None or output_rank == self.gpu_id
        # For DP multi-concurrency (output_rank=None), only the primary rank
        # within each DP replica should reply.  This prevents SP/TP/CFG/PP
        # ranks from enqueuing extra replies that the executor doesn't drain.
        if output_rank is None and exec_all_ranks:
            from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

            from vllm_omni.diffusion.distributed.parallel_state import (
                get_classifier_free_guidance_rank,
                get_pipeline_parallel_rank,
                get_sequence_parallel_rank,
            )

            is_primary_in_replica = (
                get_sequence_parallel_rank() == 0
                and get_classifier_free_guidance_rank() == 0
                and get_tensor_model_parallel_rank() == 0
                and get_pipeline_parallel_rank() == 0
            )
            should_reply = is_primary_in_replica and self.result_mq is not None
        else:
            should_reply = (output_rank is None or output_rank == self.gpu_id) and self.result_mq is not None

        if not should_execute:
            return None, False

        result = None
        status: dict[str, Any] = {
            "rank": self.gpu_id,
            "ok": True,
            "error": None,
            "error_type": None,
            "traceback": None,
            "bool_result": None,
        }

        rank_vote = collect_rank_status and method in getattr(self.worker, "rank_vote_methods", ())
        try:
            if method == "synchronize_device" and not self.drain_async_outputs(timeout=kwargs.get("timeout")):
                raise TimeoutError("Diffusion async outputs did not drain before pause")
            if method in _MEMORY_RELEASING_METHODS:
                self.drain_async_outputs()
            if method == "release_step_requests" and self._video_shm is not None:
                self._video_shm.discard()
            with self._request_chunk_transport(method, should_reply):
                result = self.worker.execute_method(method, *args, **kwargs)
                if rank_vote and result is not None and not isinstance(result, bool):
                    raise TypeError(f"{method} returned an invalid rank vote: {type(result).__name__}")
            if self._video_shm is not None and isinstance(result, BatchRunnerOutput):
                steps = result.runner_outputs
                if not steps or any(step.finished and step.result is None for step in steps):
                    self._video_shm.discard()
        except Exception as e:
            if method == "execute_stepwise" and self._video_shm is not None:
                self._video_shm.discard()
            logger.error(f"Error executing RPC: {e}", exc_info=True)
            status.update(
                {
                    "ok": False,
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                }
            )
            if not collect_rank_status:
                raise
            _cleanup_after_execution_error(e)

        if isinstance(result, bool):
            status["bool_result"] = result

        if collect_rank_status:
            from vllm_omni.distributed.weight_sharing.runtime import CONTROL_METHOD, RANK_RESULTS_KEY

            if method == CONTROL_METHOD:
                status[RANK_RESULTS_KEY] = result
            rank_statuses = self._gather_rpc_rank_statuses(status)
            if should_reply:
                if rank_vote:
                    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
                    result = [item["bool_result"] for item in rank_statuses] if len(rank_statuses) == world_size else []
                elif method == CONTROL_METHOD:
                    result = {RANK_RESULTS_KEY: [item[RANK_RESULTS_KEY] for item in rank_statuses]}
                return (
                    {
                        "type": DIFFUSION_RPC_RESULT_ENVELOPE,
                        "method": method,
                        "result": result,
                        "rank_statuses": rank_statuses,
                        "wave_id": wave_id,
                    },
                    True,
                )
            return None, False

        if isinstance(result, dict) and wave_id is not None:
            result["wave_id"] = wave_id
        if not should_reply:
            # A rank that will not reply must not hand the result back: the busy
            # loop binds it to a local that stays alive until the next request
            # overwrites it, so a device-resident output -- for diffusion, an
            # entire decoded video -- would occupy accelerator memory for the
            # whole idle period on every rank that did not produce the reply.
            # The `collect_rank_status` branch above already returns None here.
            return None, False
        return result, should_reply

    def recv_message(self) -> Any:
        """Receive one complete broadcast message without dropping overflow data."""
        return self.mq.dequeue(indefinite=True)

    def _worker_busy_loop(self) -> None:
        """Main busy loop for Multiprocessing Workers."""
        logger.info(f"Worker {self.gpu_id} ready to receive requests via shared memory")

        while self._running:
            msg = None
            try:
                msg = self.recv_message()
            except Exception:
                if self.wake_event and self.wake_event.is_set():
                    self.wake_event.clear()
                    logger.info(f"Worker {self.gpu_id} caught OOB POKE, forcing wake-up sequence.")
                    msg = {"type": "wake_up", "task_id": "recovery-task", "tags": None}
                else:
                    continue
            if msg is None:
                continue

            if msg is None or len(msg) == 0:
                logger.warning("Worker %s: Received empty payload, ignoring", self.gpu_id)
                continue

            if isinstance(msg, dict) and msg.get("type") == "sleep":
                self.drain_async_outputs()
                task = OmniSleepTask(level=msg.get("level", 2), task_id=msg.get("task_id", "local"))
                ack = self.worker.handle_sleep_task(task)
                self._return_result(ack)
            elif isinstance(msg, dict) and msg.get("type") == "wake_up":
                wake_task = OmniWakeTask(tags=msg.get("tags"), task_id=msg.get("task_id", "local"))
                ack = self.worker.handle_wake_task(wake_task)
                self._return_result(ack)
            # Route message based on type
            elif isinstance(msg, dict) and msg.get("type") == "rpc":
                try:
                    # Two-phase Step-PP: check for reply_roles first
                    if "reply_roles" in msg:
                        self._execute_role_rpc(msg)
                    else:
                        # Legacy single-reply RPC path
                        rpc_id = msg.get("rpc_id")
                        result, should_reply = self._execute_rpc(msg)
                        if should_reply:
                            self._return_result(result, rpc_id=rpc_id)
                except DistributedExecutionError:
                    logger.exception("Fatal distributed execution failure on worker %s", self.gpu_id)
                    os._exit(1)
                except Exception as e:
                    logger.error(f"Error processing RPC: {e}", exc_info=True)
                    error = str(e)
                    _cleanup_after_execution_error(e)
                    # Apply the same reply gate as the success path so
                    # non-output ranks don't enqueue stale error replies
                    # that compete with the expected responder's message.
                    output_rank = msg.get("output_rank")
                    exec_all_ranks = msg.get("exec_all_ranks", False)
                    wave_id = msg.get("wave_id")
                    if self.result_mq is not None:
                        if rpc_id is not None:
                            # Async RPC: must complete the executor's pending
                            # future so collective_rpc() doesn't hang.
                            self._enqueue_result(
                                AsyncDiffusionOutput(
                                    kind=AsyncOutputKind.RPC_RESULT,
                                    rpc_id=rpc_id,
                                    error=error,
                                )
                            )
                        elif output_rank is None and exec_all_ranks:
                            # DP multi-concurrency: primary ranks reply, tagged
                            from vllm.distributed.parallel_state import (
                                get_tensor_model_parallel_rank,
                            )

                            from vllm_omni.diffusion.distributed.parallel_state import (
                                get_classifier_free_guidance_rank,
                                get_data_parallel_rank,
                                get_pipeline_parallel_rank,
                                get_sequence_parallel_rank,
                            )

                            is_primary = (
                                get_sequence_parallel_rank() == 0
                                and get_classifier_free_guidance_rank() == 0
                                and get_tensor_model_parallel_rank() == 0
                                and get_pipeline_parallel_rank() == 0
                            )
                            if is_primary:
                                try:
                                    dp_rank = get_data_parallel_rank()
                                except Exception:
                                    dp_rank = self.gpu_id
                                self._return_result(
                                    {"status": "error", "error": error, "dp_rank": dp_rank, "wave_id": wave_id}
                                )
                        elif output_rank is None or output_rank == self.gpu_id:
                            # Normal RPC: only the expected rank replies
                            self._return_result({"status": "error", "error": error, "wave_id": wave_id})

            elif isinstance(msg, dict) and msg.get("type") == "shutdown":
                logger.info("Worker %s: Received shutdown message", self.gpu_id)
                self._running = False
                continue

            else:
                # Handle direct generation requests.
                try:
                    if not isinstance(msg, (OmniDiffusionRequest, list)):
                        raise TypeError(f"Unsupported generation request type: {type(msg).__name__}")
                    output = self.worker.execute_model(msg, self.od_config)
                except DistributedExecutionError:
                    logger.exception("Fatal distributed execution failure on worker %s", self.gpu_id)
                    os._exit(1)
                except Exception as e:
                    logger.error(
                        f"Error executing forward in event loop: {e}",
                        exc_info=True,
                    )
                    output = DiffusionOutput.from_exception(e)
                    _cleanup_after_execution_error(e)

                try:
                    self._return_result(output)
                except zmq.ZMQError as e:
                    logger.error(f"ZMQ error sending reply: {e}")
                    continue

        logger.info("event loop terminated.")

    @staticmethod
    def worker_main(
        rank: int,
        od_config: OmniDiffusionConfig,
        pipe_writer: mp.connection.Connection,
        broadcast_handle,
        wake_event: Event,
        worker_extension_cls: str | None = None,
        custom_pipeline_args: dict[str, Any] | None = None,
        *,
        sharing_registry: ConsumerWorkerRegistry | None = None,
        parent_pid: int | None = None,
    ) -> None:
        """Worker initialization and execution loops."""
        if sharing_registry is not None and not sharing_registry.register(rank):
            return  # Parent sealed the sharing group before this worker started.

        # Register first, then catch a parent that exited before registration.
        set_death_signal(signal.SIGKILL)
        if sys.platform == "linux" and parent_pid is not None and os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGKILL)

        from vllm_omni.plugins import load_omni_general_plugins

        # Spawned workers do not inherit the API server's logging setup.
        # Preserve the vLLM environment's logging switch and custom config;
        # an explicit environment level takes precedence over the stage level.
        log_level = os.environ.get("VLLM_LOGGING_LEVEL", od_config.log_level).upper()
        configure_logging(LoggingConfig(log_level=cast("LogLevel", log_level)))

        shutdown_triggered = False

        def signal_handler(signum: int, frame) -> None:
            nonlocal shutdown_triggered
            if not shutdown_triggered:
                shutdown_triggered = True
                raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        _setup_diffusion_worker_proc_title_and_log_prefix(
            enable_ep=od_config.parallel_config.enable_expert_parallel,
            use_hsdp=od_config.parallel_config.use_hsdp,
            hsdp_replicate_size=od_config.parallel_config.hsdp_replicate_size,
        )

        load_omni_general_plugins()
        worker_proc = None
        try:
            worker_proc = WorkerProc(
                od_config,
                gpu_id=rank,
                broadcast_handle=broadcast_handle,
                wake_event=wake_event,
                worker_extension_cls=worker_extension_cls,
                custom_pipeline_args=custom_pipeline_args,
            )
            logger.info(f"Worker {rank}: Scheduler loop started.")
            pipe_writer.send(
                {
                    "status": "ready",
                    "result_handle": worker_proc.result_mq_handle,
                }
            )
            worker_proc._worker_busy_loop()
        except SystemExit:
            logger.info("Worker %d: Shutdown signal received, starting cleanup.", rank)
            raise
        finally:
            if worker_proc is not None:
                try:
                    worker_proc.shutdown(from_signal=shutdown_triggered)
                except Exception as exc:
                    logger.warning("Worker %d: Shutdown encountered an error: %s", rank, exc)
                if shutdown_triggered:
                    worker_proc.context.destroy(linger=0)
                else:
                    worker_proc.context.term()
            elif not shutdown_triggered:
                # In case of signal interrupting worker_proc initialization
                # where distributed env is initialized but worker_proc is still None
                destroy_distributed_env()

        logger.info("Worker %d: Shutdown complete.", rank)


class WorkerWrapperBase:
    """
    Wrapper base class that creates DiffusionWorker with optional worker_extension_cls support.
    This enables dynamic inheritance for DiffusionWorker to extend with custom functionality.
    """

    def __init__(
        self,
        gpu_id: int,
        od_config: OmniDiffusionConfig,
        base_worker_class: type = DiffusionWorker,
        wake_event: Event | None = None,
        worker_extension_cls: str | None = None,
        custom_pipeline_args: dict[str, Any] | None = None,
        rank: int | None = None,
        distributed_init_method: str | None = None,
        set_proc_title: bool = True,
    ):
        """
        Initialize WorkerWrapperBase with support for worker extensions.

        Args:
            gpu_id: Local GPU device ID
            od_config: OmniDiffusionConfig configuration
            worker_extension_cls: Optional qualified name of worker extension class
            custom_pipeline_args: Optional arguments passed to native pipelines.
                A ``pipeline_class`` entry triggers custom pipeline initialization.
            rank: Global distributed rank. Defaults to ``gpu_id`` for local
                multiprocessing.
            distributed_init_method: Explicit rendezvous URL, or None for the
                local launcher's environment-based rendezvous.
            set_proc_title: Whether the worker may rename the current process.
                The UniProc executor (inline worker in the engine/API-server
                process) passes ``False`` so it does not overwrite the serving
                process title.
        """
        self.gpu_id = gpu_id
        self.od_config = od_config
        self.base_worker_class = base_worker_class
        self.worker_extension_cls: str | type | None = worker_extension_cls
        self.custom_pipeline_args = custom_pipeline_args
        self.uses_custom_pipeline = bool(custom_pipeline_args and "pipeline_class" in custom_pipeline_args)
        validate_custom_pipeline_config(custom_pipeline_args, worker_extension_cls)

        # Prepare worker class with extension support
        worker_class = self._prepare_worker_class()

        # Create the actual worker instance. Only dynamic custom pipelines skip
        # initial loading; native pipelines may also use custom_pipeline_args
        # for model-specific component paths.
        worker_init_kwargs: dict[str, Any] = {
            "local_rank": gpu_id,
            "rank": gpu_id if rank is None else rank,
            "od_config": od_config,
            "skip_load_model": self.uses_custom_pipeline,
        }
        if distributed_init_method is not None:
            worker_init_kwargs["distributed_init_method"] = distributed_init_method
        if not set_proc_title:
            worker_init_kwargs["set_proc_title"] = set_proc_title
        worker = worker_class(**worker_init_kwargs)
        try:
            # Re-initialize pipeline with custom pipeline if provided.
            if self.uses_custom_pipeline:
                worker.re_init_pipeline(self.custom_pipeline_args)
        except Exception:
            # The executor never receives a wrapper whose constructor raises.
            # Unwind a successfully created worker here so its distributed
            # groups do not poison the next inline engine initialization.
            try:
                worker.shutdown()
            except Exception:
                logger.exception("Failed to clean up worker after custom pipeline initialization failure")
            raise
        self.worker = worker

    def _prepare_worker_class(self) -> type:
        """
        Prepare the worker class with optional extension.
        Dynamically extends GPUWorker with worker_extension_cls if provided.

        Returns:
            The worker class (potentially extended)
        """
        worker_class = self.base_worker_class

        # If custom pipeline initialization is requested, use CustomPipelineWorkerExtension.
        if self.uses_custom_pipeline:
            # Set worker_extension_cls to CustomPipelineWorkerExtension if not already set
            if self.worker_extension_cls is None:
                self.worker_extension_cls = CustomPipelineWorkerExtension

        if self.worker_extension_cls:
            if isinstance(self.worker_extension_cls, str):
                worker_extension_cls = resolve_obj_by_qualname(self.worker_extension_cls)
            else:
                worker_extension_cls = self.worker_extension_cls
            extended_calls = []

            if worker_extension_cls not in worker_class.__bases__:
                # Check for conflicts between worker and extension
                for attr in dir(worker_extension_cls):
                    if attr.startswith("__"):
                        continue
                    if hasattr(worker_class, attr):
                        logger.warning(
                            f"Worker class {worker_class} already has attribute "
                            f"{attr}, which may conflict with worker extension "
                            f"class {worker_extension_cls}."
                        )
                    if callable(getattr(worker_extension_cls, attr)):
                        extended_calls.append(attr)

                # Dynamically inherit the worker extension class
                class_name = f"{worker_class.__name__}With{worker_extension_cls.__name__}"
                worker_class = type(class_name, (worker_extension_cls, worker_class), {})
                logger.info(
                    "Created extended worker class %s from %s for extended calls %s",
                    class_name,
                    worker_extension_cls,
                    extended_calls,
                )

        return worker_class

    def execute_model(
        self,
        req: OmniDiffusionRequest | list[NewRequestData],
        od_config: OmniDiffusionConfig,
        kv_prefetch_job: KVPrefetchJob | None = None,
        diffusion_kv_metadata: DiffusionKVMetadata | None = None,
    ) -> DiffusionOutput | dict[str, int | DiffusionOutput]:
        """
        Execute a forward pass.

        Args:
            req: Diffusion request.
            od_config: OmniDiffusionConfig configuration
            kv_prefetch_job: Optional next-request KV prefetch descriptor.

        Returns:
            DiffusionOutput with generated results
        """
        kwargs: dict[str, Any] = {"kv_prefetch_job": kv_prefetch_job}
        if diffusion_kv_metadata is not None:
            kwargs["diffusion_kv_metadata"] = diffusion_kv_metadata
        return self.worker.execute_model(req, od_config, **kwargs)

    def execute_stepwise(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Execute one diffusion step."""
        return self.worker.execute_stepwise(scheduler_output)

    def sleep(self, level: int = 1) -> int:
        """
        Put the worker to sleep. The worker should not process any requests.
        The caller should guarantee that no requests are being processed
        during the sleep period, before `wake_up` is called.

        Args:
            level: The sleep level. Level 1 sleep will offload the model
                weights and discard the kv cache. Level 2 also saves buffers.
                Currently only support level 1 and level 2.

        Returns:
            Bytes held by the allocator before sleeping.
        """
        return self.worker.sleep(level)

    def wake_up(self, tags: list[str] | None = None) -> bool:
        """
        Wake up the worker from sleep mode. See the sleep function
        method for more details.

        Args:
            tags: An optional list of tags to reallocate the worker memory
                for specific memory allocations. Values must be in
                `("weights")`. If None, all memory is reallocated.
                wake_up should be called with all tags (or None) before the
                worker is used again.

        Returns:
            True on success
        """
        return self.worker.wake_up(tags)

    def handle_sleep_task(self, task: OmniSleepTask | dict) -> OmniACK | None:
        return self.worker.handle_sleep_task(task)

    def handle_wake_task(self, task: OmniWakeTask | dict) -> OmniACK | None:
        return self.worker.handle_wake_task(task)

    def shutdown(self) -> None:
        """Shutdown the worker and cleanup resources."""
        return self.worker.shutdown()

    def execute_method(self, method: str | bytes, *args, **kwargs) -> Any:
        """
        Execute a method on the worker.

        Args:
            method: Method name (str) or serialized callable (bytes)

        Returns:
            Result of the method execution (type depends on the method)

        Raises:
            Exception: If method execution fails
        """
        try:
            # Method resolution order:
            # 1. If method is defined in this class, it will be called directly
            # 2. Otherwise, since we define `__getattr__` and redirect attribute
            #    query to `self.worker`, the method will be called on the worker
            assert isinstance(method, str), "Method must be str"
            func = getattr(self.worker, method)
            return func(*args, **kwargs)

        except Exception as e:
            msg = f"Error executing method {method!r}. This might cause issues in distributed execution."
            logger.exception(msg)
            raise e

    def __getattr__(self, attr: str):
        """Delegate attribute access to the wrapped worker."""
        return getattr(self.worker, attr)
