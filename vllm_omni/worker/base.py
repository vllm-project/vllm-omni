# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Base worker class for vLLM-Omni with device-level GPU memory profiling."""

from __future__ import annotations

import bisect
import gc
import math
import os
import time
from contextlib import AbstractContextManager, nullcontext

import torch
from vllm import envs
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.logger import init_logger
from vllm.utils.mem_utils import MemoryProfilingResult, format_gib, memory_profiling
from vllm.v1.worker.gpu_worker import Worker as GPUWorker

from vllm_omni.diffusion.data import (
    OmniACK,
    OmniSleepTask,
    OmniWakeTask,
)
from vllm_omni.errors import WeightUpdateConflictError
from vllm_omni.lora.weight_transfer import MergedLoRAIPCWeightTransferEngine
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


def _save_non_parameter_tensors(models: list[torch.nn.Module], allocator) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """CPU copies of the device tensors a level-2 sleep discards and a weight sync does not rewrite.

    Level 2 unmaps the "weights" pool without a host copy. Besides parameters,
    that pool holds module buffers and plain tensor attributes of modules and
    of their ``quant_method`` (rotary caches, for example). Tensors that share
    storage with a parameter, or live outside the pool (the KV cache), are
    skipped. An allocator without ``pointer_to_data`` gets vLLM's behavior:
    every module buffer.
    """
    pointer_to_data = getattr(allocator, "pointer_to_data", None)
    pool = (
        sorted((ptr, data.handle[1]) for ptr, data in pointer_to_data.items() if data.tag == "weights")
        if pointer_to_data is not None
        else None
    )
    starts = [ptr for ptr, _ in pool or ()]

    def in_weights_pool(ptr: int) -> bool:
        if pool is None:
            return True
        i = bisect.bisect_right(starts, ptr) - 1
        return i >= 0 and ptr < pool[i][0] + pool[i][1]

    param_storages = {p.untyped_storage().data_ptr() for m in models for p in m.parameters()}
    seen: set[int] = set()
    saved = []

    def visit(tensor) -> None:
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, torch.nn.Parameter):
            return
        if id(tensor) in seen:
            return
        seen.add(id(tensor))
        storage_ptr = tensor.untyped_storage().data_ptr()
        if storage_ptr in param_storages or not in_weights_pool(storage_ptr):
            return
        saved.append((tensor, tensor.detach().to("cpu", copy=True)))

    for model in models:
        for module in model.modules():
            for buffer in module._buffers.values():
                visit(buffer)
            if pool is None:
                continue
            for owner in (module, getattr(module, "quant_method", None)):
                if owner is not None:
                    for value in vars(owner).values():
                        visit(value)
    return saved


def _restore_non_parameter_tensors(saved: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for tensor, cpu_copy in saved:
        tensor.data.copy_(cpu_copy)


class OmniGPUWorkerBase(GPUWorker):
    """Base GPU worker for vLLM-Omni.

    This class overrides determine_available_memory() to compute the KV cache
    budget from device-level profiling data. Concurrent same-device stage
    initialization is coordinated externally by the parallel-stage-init
    admission control + SH/EX device locks (see
    ``VllmOmniOrchestratorConfig.parallel_stage_init``) instead of per-process
    NVML accounting. Under it, non-torch memory is measured over the locked
    profiling window (``profile_in_quiescent_window``).

    It also replaces vLLM's TorchProfilerWrapper with OmniTorchProfilerWrapper
    for custom trace naming, background gzip, and trace path collection.
    """

    use_v2_model_runner = True
    _weight_update_id: str | None = None

    requested_memory: int
    # Set by profile_in_quiescent_window, consumed by the next profiling.
    _quiescent_profiling_window: bool = False

    def profile_in_quiescent_window(self) -> None:
        """Measure the next profiling's non-torch memory over its own window.

        Called by the parallel-stage-init executor wrapper while it holds the
        exclusive device lock (``engine/stage_phase_lock``).
        """
        self._quiescent_profiling_window = True

    def _capture_auxiliary_graphs(self) -> None:
        """Let opt-in models warm valid inputs before the worker becomes ready."""
        capture = getattr(self.model_runner.model, "capture_auxiliary_graphs", None)
        if callable(capture):
            capture()

    def _profile_auxiliary_graph_memory(self) -> int:
        """Measure the model's ``capture_auxiliary_graphs`` pools for the KV budget.

        Only models that can also ``release_auxiliary_graphs`` are measured: the
        graphs are captured here, measured, and released, and warmup captures
        them for real as before. The model owns these graphs, so the runner's
        throwaway-pool profiling does not apply to them.
        """
        model = getattr(self.model_runner, "model", None)
        capture = getattr(model, "capture_auxiliary_graphs", None)
        release = getattr(model, "release_auxiliary_graphs", None)
        if not callable(capture) or not callable(release):
            return 0
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        free_before = torch.accelerator.get_memory_info()[0]
        try:
            capture()
            torch.accelerator.synchronize()
            # Drop the capture's cached temporaries; the graphs keep their pools.
            torch.accelerator.empty_cache()
            auxiliary_graph_memory = max(free_before - torch.accelerator.get_memory_info()[0], 0)
        finally:
            release()
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()
        logger.info(
            "Estimated auxiliary CUDA graph memory: %s GiB (%s GiB still held after release)",
            format_gib(auxiliary_graph_memory),
            format_gib(max(free_before - torch.accelerator.get_memory_info()[0], 0)),
        )
        return auxiliary_graph_memory

    def _maybe_activate_jit_monitor(self) -> None:
        # vLLM reaches this boundary after kernel and sampler warmup, even
        # when JIT monitoring is disabled. Finish model-owned warmup here so
        # the subsequent extensible KV measurement sees the serving pools.
        self._capture_auxiliary_graphs()
        super()._maybe_activate_jit_monitor()

    def load_model(self, *args, **kwargs):
        weight_transfer = self.vllm_config.weight_transfer_config
        is_merged_lora = weight_transfer is not None and weight_transfer.backend == "omni_lora_ipc"
        if is_merged_lora and self.vllm_config.lora_config is not None:
            raise ValueError("omni_lora_ipc requires enable_lora=False on AR stages")
        with self._maybe_get_memory_pool_context("weights"):
            res = super().load_model(*args, **kwargs)
            if is_merged_lora:
                from vllm_omni.lora.capability import resolve_merged_lora_spec

                model = self.model_runner.get_model()
                if isinstance(model, torch.nn.Module):
                    resolve_merged_lora_spec(model, stage="ar")
            current_omni_platform.synchronize()
            gc.collect()
            return res

    def start_weight_update_with_id(self, update_id: str) -> None:
        """Start an AR weight update session tagged with a caller-supplied ``update_id``."""
        if not isinstance(update_id, str) or not update_id.strip():
            raise ValueError("update_id must be a non-empty string")
        if hasattr(GPUWorker, "_start_weight_update"):
            with set_current_vllm_config(self.vllm_config):
                self._start_weight_update(update_id=update_id)
        else:
            self.start_weight_update()
            self._weight_update_id = update_id
            engine = getattr(self, "weight_transfer_engine", None)
            if isinstance(engine, MergedLoRAIPCWeightTransferEngine):
                engine._update_id = update_id

    def _start_weight_update(self, is_draft: bool = False, update_id: str | None = None) -> None:
        was_active = getattr(self, "_weight_update_active", False)
        incomplete = getattr(self, "_incomplete_weight_updates", None)
        prior_incomplete = isinstance(incomplete, set) and is_draft in incomplete
        try:
            super()._start_weight_update(is_draft=is_draft)
        except BaseException:
            if (
                not was_active
                and not getattr(self, "_weight_update_active", False)
                and not prior_incomplete
                and isinstance(incomplete, set)
                and isinstance(getattr(self, "weight_transfer_engine", None), MergedLoRAIPCWeightTransferEngine)
            ):
                incomplete.discard(is_draft)
            raise
        self._merged_lora_prior_incomplete: bool | None = prior_incomplete
        self._weight_update_id = update_id
        engine = getattr(self, "weight_transfer_engine", None)
        if isinstance(engine, MergedLoRAIPCWeightTransferEngine):
            engine._update_id = update_id

    def _maybe_restore_incomplete_after_non_mutating_abort(self) -> None:
        engine = getattr(self, "weight_transfer_engine", None)
        prior_incomplete = getattr(self, "_merged_lora_prior_incomplete", None)
        self._merged_lora_prior_incomplete = None
        if isinstance(engine, MergedLoRAIPCWeightTransferEngine) and getattr(
            engine, "_last_abort_was_non_mutating", False
        ):
            engine._last_abort_was_non_mutating = False
            if prior_incomplete is False:
                incomplete = getattr(self, "_incomplete_weight_updates", None)
                if isinstance(incomplete, set):
                    incomplete.discard(getattr(self, "_weight_update_is_draft", False))

    def _end_weight_update(self, refresh: bool) -> None:
        engine = getattr(self, "weight_transfer_engine", None)
        if not refresh and engine is not None and getattr(engine, "_skip_next_end_weight_update", False):
            engine._skip_next_end_weight_update = False
            return
        super()._end_weight_update(refresh=refresh)
        self._weight_update_id = None
        if not refresh:
            self._maybe_restore_incomplete_after_non_mutating_abort()
        else:
            self._merged_lora_prior_incomplete = None

    def finish_weight_update(self) -> None:
        """End failed merged sessions so the trainer can publish a new adapter.

        Keep this cleanup on the public worker/engine lifecycle: the vLLM
        version pinned by vLLM-Omni does not provide ``_end_weight_update``.
        """
        try:
            super().finish_weight_update()
            self._weight_update_id = None
        except Exception:
            self._merged_lora_prior_incomplete = None
            self._weight_update_id = None
            if isinstance(self.weight_transfer_engine, MergedLoRAIPCWeightTransferEngine):
                self._weight_update_active = False
                try:
                    self.weight_transfer_engine.reset_weight_update_target()
                except Exception:
                    logger.warning(
                        "Failed to reset weight update target while cleaning up a failed merged LoRA session.",
                        exc_info=True,
                    )
            raise

    def finish_weight_update_with_id(self, update_id: str) -> None:
        """Validate ownership before touching the worker's active session."""
        if not isinstance(update_id, str) or not update_id.strip():
            raise ValueError("update_id must be a non-empty string")
        active = getattr(self, "_weight_update_id", None)
        if not getattr(self, "_weight_update_active", False) or active != update_id:
            raise WeightUpdateConflictError("Weight update_id does not match the active session on this worker")
        self.finish_weight_update()

    def abort_weight_update(self, update_id: str | None = None) -> bool | None:
        """Return False on ID conflict, True for untouched weights, None if uncertain."""
        if update_id is not None and (not isinstance(update_id, str) or not update_id.strip()):
            raise ValueError("update_id must be a non-empty string")
        if not getattr(self, "_weight_update_active", False):
            return None
        if getattr(self, "_weight_update_id", None) != update_id:
            return False
        self._weight_update_active = False
        self._weight_update_id = None
        engine = getattr(self, "weight_transfer_engine", None)
        live_weights_untouched = False
        try:
            if isinstance(engine, MergedLoRAIPCWeightTransferEngine):
                live_weights_untouched = engine.abort_weight_update() is True
            elif engine is not None:
                engine.reset_weight_update_target()
        except Exception:
            logger.warning("Failed to abort weight update.", exc_info=True)
        kv_loan = getattr(self, "_weight_update_kv_cache_loan", None)
        if kv_loan is not None and callable(getattr(kv_loan, "close", None)):
            try:
                kv_loan.close()
            except Exception:
                live_weights_untouched = False
                logger.warning(
                    "Failed to close KV cache loan during abort_weight_update.",
                    exc_info=True,
                )
        self._maybe_restore_incomplete_after_non_mutating_abort()
        return True if live_weights_untouched else None

    def remove_lora(self, lora_id: int) -> bool:
        """Restore the dense base for a merged policy, or remove a runtime adapter.

        Args:
            lora_id: Adapter identifier to remove.

        Returns:
            Whether an adapter was removed.
        """
        engine = self.weight_transfer_engine
        if isinstance(engine, MergedLoRAIPCWeightTransferEngine) and hasattr(engine, "lora_manager"):
            return engine.lora_manager.remove_adapter(lora_id)
        return super().remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        """Return registered merged or runtime adapter identifiers."""
        engine = self.weight_transfer_engine
        if isinstance(engine, MergedLoRAIPCWeightTransferEngine) and hasattr(engine, "lora_manager"):
            return set(engine.lora_manager.list_adapters())
        return super().list_loras()

    def get_stage_post_warmup_memory_stats(self) -> dict[str, int] | None:
        if self.rank != 0:
            return None
        model = self.model_runner.get_model()
        get_stats = getattr(model, "get_stage_post_warmup_memory_stats", None)
        if get_stats is None:
            return None

        stats = get_stats()
        if stats is None:
            return None

        return {
            "allocated_bytes": stats.allocated_bytes,
            "reserved_bytes": stats.reserved_bytes,
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Replace vLLM's profiler with platform-specific profiler
        profiler_config = self.vllm_config.profiler_config
        if profiler_config and profiler_config.profiler == "torch":
            from vllm_omni.profiler import create_omni_profiler

            stage_id = getattr(self.vllm_config.model_config, "stage_id", 0)
            worker_name = f"stage{stage_id}_rank{self.rank}"
            self.profiler = create_omni_profiler(
                profiler_config=profiler_config,
                worker_name=worker_name,
                local_rank=self.local_rank,
            )
        elif profiler_config and profiler_config.profiler == "cuda":
            # OmniGPUWorkerBase replaces vLLM's torch profiler above; keep the
            # native CUDA profiler wrapper available for Nsight Systems capture
            # through the /start_profile and /stop_profile endpoints as well.
            from vllm.profiler.wrapper import CudaProfilerWrapper

            self.profiler = CudaProfilerWrapper(profiler_config)

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
        profiler_kwargs: dict | None = None,
    ):
        """Override to set trace filename before starting the profiler.

        Args:
            is_start: True to start profiling, False to stop.
            profile_prefix: Optional prefix for trace filename (vLLM compat).
            delay_iterations: Optional per-session delayed start (vLLM compat).
            max_iterations: Optional per-session iteration cap (vLLM compat).
            profiler_kwargs: Optional per-session profiler constructor overrides.

        Generate a stage-specific trace filename before delegating the
        lifecycle and iteration controls to the profiler.
        """
        if self.profiler is None:
            raise RuntimeError(
                "Profiling is not enabled. For diffusion models, set --profiler-config via CLI. "
                "For omni models, add profiler_config to the relevant deploy config stage."
            )
        if is_start:
            from vllm_omni.profiler import OmniTorchProfilerWrapper

            if isinstance(self.profiler, OmniTorchProfilerWrapper):
                # Include stage_id and rank in default filename to distinguish
                # traces from different stages profiling on the same local_rank
                stage_id = getattr(self.vllm_config.model_config, "stage_id", 0)
                filename = profile_prefix or f"stage{stage_id}_rank{self.rank}_{int(time.time())}"
                self.profiler.set_trace_filename(filename)
            # WorkerProfiler.start accepts only the iteration bounds.
            # Session kwargs go through set_profiler_kwargs, matching Worker.profile.
            self.profiler.set_profiler_kwargs(profiler_kwargs)
            kwargs: dict[str, int] = {}
            if delay_iterations is not None:
                kwargs["delay_iterations"] = delay_iterations
            if max_iterations is not None:
                kwargs["max_iterations"] = max_iterations
            self.profiler.start(**kwargs)
        else:
            self.profiler.stop()

    @torch.inference_mode()
    def determine_available_memory(self) -> int:
        """Device-level GPU memory profiling for the KV cache budget.

        Algorithm:
            1. requested_memory = total_gpu_memory * gpu_memory_utilization
               (computed in init_device from cache_config)

            2. Measure weights + pre-profiling runner buffers +
               peak_activation + non_torch_increase with ``memory_profiling``
               around ``profile_run()``. Runner buffers allocated before
               profiling are the torch allocations beyond the weights when
               profiling starts; they are part of neither the weights nor the
               profiling-window peak increase. ``non_torch_increase`` is
               device-level, so it reflects whatever else is resident on the
               GPU at profiling time; under ``parallel_stage_init`` it is taken
               over the locked profiling window only, and it is never negative
               (``_profiled_non_torch_increase``). Upstream's
               ``non_kv_cache_memory`` is not used: it also counts memory the
               caching allocator reserves but does not allocate, e.g. graph
               pools captured at model load, which co-located stage budgets are
               tuned without.

            3. Profile the CUDA graphs the runner captures through
               ``cudagraph_dispatcher``, the encoder graph manager and the
               talker MTP wrapper. This has
               to stay outside the ``memory_profiling`` window above, because it
               allocates a minimal KV cache and captures graphs of its own,
               which would otherwise land in ``non_torch_increase`` and be
               counted twice. It runs only when
               VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS is enabled (it is by
               default), and the estimate is clamped at zero: it comes from
               device free-memory deltas, so a release elsewhere on the device
               during capture must not raise the budget above the request.
               Under ``parallel_stage_init`` this runs inside the profiling
               ``LOCK_EX`` (``engine/stage_phase_lock``), so co-located stages
               cannot allocate or capture meanwhile. On CUDA-alike platforms
               while VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS is on, a model that
               implements both ``capture_auxiliary_graphs`` and
               ``release_auxiliary_graphs`` captures its graphs here, whatever
               the cudagraph mode, and releases them once measured as
               auxiliary_graph_memory; warmup captures them for real. Stages
               without a KV cache never reach this method.

            4. profiled_usage = the step 2 measurements +
               cudagraph_memory_estimate + auxiliary_graph_memory

            5. available_kv_cache = requested_memory - profiled_usage

        Note:
            Process-scoped NVML estimation was removed in favour of the
            device-level profiling fallback plus the parallel-stage-init
            admission + SH/EX device locks (see
            ``VllmOmniOrchestratorConfig.parallel_stage_init``): the EX lock
            makes the profiling window quiescent, so the device-level change
            over that window is this stage's own. The NVML helpers in
            ``gpu_memory_utils`` are retained for diffusion memory reporting.
        """
        quiescent_window = self._quiescent_profiling_window
        self._quiescent_profiling_window = False
        prealloc_non_torch = self._connector_prealloc_non_torch_gpu_bytes()
        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            self.model_runner.profile_run()
            if current_omni_platform.is_rocm():
                torch.accelerator.synchronize()
            if prealloc_non_torch > 0:
                self._validate_fixed_kv_cache_memory(
                    kv_cache_memory_bytes, prealloc_non_torch, quiescent_window=quiescent_window
                )
            return kv_cache_memory_bytes

        with memory_profiling(
            self.init_snapshot,
            weights_memory=int(self.model_runner.model_memory_usage),
        ) as profile_result:
            self.model_runner.profile_run()

        cudagraph_memory_estimate = 0
        if (
            envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
            and current_omni_platform.is_cuda_alike()
            and self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            cudagraph_memory_estimate = max(0, self.model_runner.profile_cudagraph_memory())

        auxiliary_graph_memory = 0
        if envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS and current_omni_platform.is_cuda_alike():
            auxiliary_graph_memory = self._profile_auxiliary_graph_memory()

        # Compared with what capture_model() reports, so it leaves out the
        # auxiliary graphs, which warmup captures after it.
        self.cudagraph_memory_estimate = cudagraph_memory_estimate
        non_torch_increase = self._profiled_non_torch_increase(
            profile_result,
            quiescent_window,
            prealloc_non_torch=prealloc_non_torch,
        )
        self.non_torch_memory = non_torch_increase
        # Upstream adds the applied estimate here as well, then adds the actual
        # graph size again when it suggests --kv-cache-memory in
        # compile_or_warm_up_model. Keep the activation peak alone so that
        # suggestion counts the graph pool once.
        self.peak_activation_memory = profile_result.transient_peak_headroom
        # Upstream 58b2012aa2 added `total_consumed` to the profiling result
        # and reads it in GPUWorker.compile_or_warm_up_model() (when
        # kv_cache_memory_bytes is None and peak_activation_memory is set, both
        # true here). Mirror upstream so the omni override keeps it populated.
        # The auxiliary pools persist once warmup captures them, so the
        # --kv-cache-memory suggestion counts them here. Its device-level
        # non-torch part gets the same correction as the budget below.
        weights_memory = int(self.model_runner.model_memory_usage)
        preprofile_buffers = max(0, profile_result.before_profile.torch_allocated - weights_memory)
        # Under pluggable allocators (e.g. CuMemAllocator for sleep mode), weights
        # bypass torch.memory_reserved() and land in non_torch_memory, so subtracting
        # profile_result.non_torch_increase would drop them; keep weights + pre-profile
        # buffers as a floor for this stage's torch consumption.
        torch_consumed = max(
            profile_result.total_consumed - profile_result.non_torch_increase,
            weights_memory + preprofile_buffers,
        )
        self.total_consumed = torch_consumed + non_torch_increase + auxiliary_graph_memory

        post_profile_reserve = profile_result.torch_peak_increase + cudagraph_memory_estimate + auxiliary_graph_memory
        profiled_usage = weights_memory + preprofile_buffers + non_torch_increase + post_profile_reserve
        if quiescent_window:
            self._restore_quiescent_requested_memory(
                profile_result,
                profiled_usage=profiled_usage,
                post_profile_reserve=post_profile_reserve,
            )
        self.available_kv_cache_memory_bytes = max(0, self.requested_memory - profiled_usage)
        logger.debug(
            "Profiling KV budget (PID %d, GPU %d): requested=%s, profiled=%s, available=%s",
            os.getpid(),
            self.local_rank,
            format_gib(self.requested_memory),
            format_gib(profiled_usage),
            format_gib(self.available_kv_cache_memory_bytes),
        )
        logger.info_once(
            "Available KV cache memory: %s GiB (device-level profiling)",
            format_gib(self.available_kv_cache_memory_bytes),
            scope="local",
        )
        self._log_cudagraph_reserve(cudagraph_memory_estimate + auxiliary_graph_memory)

        return int(self.available_kv_cache_memory_bytes)

    def _iter_active_runner_connectors(self) -> list[object]:
        """Collect unique active connectors owned by ``self.model_runner``.

        Reads already-initialized connector attributes without triggering lazy
        connector creation.
        """
        runner = getattr(self, "model_runner", None)
        if runner is None:
            return []

        candidates: list[object] = []

        def _add_connector(conn: object) -> None:
            if conn is not None and conn is not False:
                candidates.append(conn)

        def _add_manager(mgr: object) -> None:
            if mgr is not None:
                _add_connector(getattr(mgr, "_connector", None))

        _add_connector(getattr(runner, "_omni_connector", None))
        _add_manager(getattr(runner, "kv_transfer_manager", None))
        _add_manager(getattr(runner, "_kv_transfer_manager", None))

        plane = getattr(runner, "_omni_data_plane", None)
        if plane is not None:
            _add_connector(getattr(plane, "_omni_connector", None))
            _add_manager(getattr(plane, "kv_transfer_manager", None))
            _add_manager(getattr(plane, "_kv_transfer_manager", None))

        unique: list[object] = []
        seen_ids: set[int] = set()
        for conn in candidates:
            cid = id(conn)
            if cid not in seen_ids:
                seen_ids.add(cid)
                unique.append(conn)
        return unique

    def _connector_prealloc_non_torch_gpu_bytes(self) -> int:
        """Sum raw (non-Torch) GPU memory pre-allocated by active runner connectors."""
        total = 0
        for conn in self._iter_active_runner_connectors():
            fn = getattr(conn, "prealloc_non_torch_gpu_bytes", None)
            if not callable(fn):
                continue
            val = fn()
            if isinstance(val, bool) or not isinstance(val, int):
                continue
            if val > 0:
                total += val
        return total

    def _validate_fixed_kv_cache_memory(
        self, kv_cache_memory_bytes: int, prealloc_non_torch: int, *, quiescent_window: bool = False
    ) -> None:
        """Validate explicit ``kv_cache_memory_bytes`` against pre-allocated connector GPU memory."""
        self.non_torch_memory = prealloc_non_torch
        weights_memory = int(getattr(self.model_runner, "model_memory_usage", 0) or 0)
        needed_total = weights_memory + prealloc_non_torch + kv_cache_memory_bytes

        available_now: int | None = None
        device = getattr(self, "device", None)
        if device is not None and getattr(device, "type", "cpu") != "cpu":
            try:
                free_now = int(torch.accelerator.get_memory_info(device)[0])
            except Exception:
                free_now = None
            if free_now is not None:
                try:
                    reusable_torch = max(
                        0,
                        int(torch.accelerator.memory_reserved(device))
                        - int(torch.accelerator.memory_allocated(device)),
                    )
                except Exception:
                    reusable_torch = 0
                available_now = free_now + reusable_torch
                if kv_cache_memory_bytes > available_now:
                    raise ValueError(
                        f"Configured kv_cache_memory_bytes ({format_gib(kv_cache_memory_bytes)} GiB) "
                        f"exceeds remaining available device memory ({format_gib(available_now)} GiB: "
                        f"driver_free={format_gib(free_now)} GiB + reusable_torch={format_gib(reusable_torch)} GiB) "
                        f"after connector pre-allocated non-Torch GPU memory ({format_gib(prealloc_non_torch)} GiB)."
                    )

        init_free = getattr(getattr(self, "init_snapshot", None), "free_memory", None)
        if (
            not (quiescent_window and available_now is not None)
            and isinstance(init_free, int)
            and init_free > 0
            and needed_total > init_free
        ):
            raise ValueError(
                f"Configured kv_cache_memory_bytes ({format_gib(kv_cache_memory_bytes)} GiB) plus "
                f"connector pre-allocated non-Torch GPU memory ({format_gib(prealloc_non_torch)} GiB) "
                f"and model weights ({format_gib(weights_memory)} GiB) = {format_gib(needed_total)} GiB "
                f"exceeds initial free device memory ({format_gib(init_free)} GiB)."
            )

        requested_memory = getattr(self, "requested_memory", None)
        if isinstance(requested_memory, int) and requested_memory > 0 and needed_total > requested_memory:
            logger.warning(
                "Configured kv_cache_memory_bytes (%s GiB) plus connector pre-allocated non-Torch GPU "
                "memory (%s GiB) and model weights (%s GiB) = %s GiB exceeds requested_memory (%s GiB).",
                format_gib(kv_cache_memory_bytes),
                format_gib(prealloc_non_torch),
                format_gib(weights_memory),
                format_gib(needed_total),
                format_gib(requested_memory),
            )

    @staticmethod
    def _profiled_non_torch_increase(
        profile_result: MemoryProfilingResult,
        quiescent_window: bool,
        *,
        prealloc_non_torch: int = 0,
    ) -> int:
        """Non-torch memory this stage added, from device-level free-memory deltas.

        ``memory_profiling`` measures it from ``init_snapshot``, taken before the
        weights load. Under ``parallel_stage_init`` the co-located stages load
        weights, allocate KV caches and capture graphs between that snapshot and
        this stage's profiling, so the device-level difference counts their
        memory as this stage's. Only the profiling window runs under the
        exclusive device lock (``engine/stage_phase_lock``), so measure over that
        window instead.

        Because ``before_profile`` is taken after runner/connector initialization,
        any raw (non-Torch) GPU memory pre-allocated by connectors cancels out of
        ``after_profile - before_profile`` under ``quiescent_window=True`` and is
        added back explicitly. Under sequential init (``quiescent_window=False``),
        ``init_snapshot`` is taken in ``init_device`` before runner/connector
        construction, so ``profile_result.non_torch_increase`` already includes
        pre-allocated connector memory; flooring with ``prealloc_non_torch``
        avoids both double-counting and under-counting when external frees occur.

        Either way the device delta is clamped at zero, so memory released
        elsewhere on the device (e.g. by a co-located stage that exited) cannot
        raise the budget above the request.
        """
        prealloc = max(0, int(prealloc_non_torch))
        if quiescent_window:
            increase = profile_result.after_profile.non_torch_memory - profile_result.before_profile.non_torch_memory
        else:
            increase = profile_result.non_torch_increase
        if increase < 0:
            logger.warning(
                "Device-level non-torch memory fell by %s GiB over this stage's measurement; "
                "memory was released elsewhere on the device. Counting 0 for this stage.",
                format_gib(-increase),
            )
        clamped = max(0, int(increase))
        if quiescent_window:
            return clamped + prealloc
        return max(clamped, prealloc)

    def _restore_quiescent_requested_memory(
        self,
        profile_result: MemoryProfilingResult,
        *,
        profiled_usage: int,
        post_profile_reserve: int,
    ) -> None:
        """Undo a transient startup cap once the exclusive profiling window is quiescent.

        Under ``parallel_stage_init``, ``init_device`` runs under ``LOCK_SH`` while
        co-located peers may hold transient warmup/capture peaks, so
        ``request_memory_tolerant`` can cap ``self.requested_memory`` below this
        stage's admitted ``gpu_memory_utilization`` share. Inside the ``LOCK_EX``
        profiling window peers are quiescent; restore ``self.requested_memory`` up
        to the admitted share while remaining bounded by the physical free memory
        available after profiling.
        """
        init_free: int | None = getattr(self.init_snapshot, "free_memory", None)
        init_total: int | None = getattr(self.init_snapshot, "total_memory", None)
        free_after: int | None = getattr(profile_result.after_profile, "free_memory", None)
        utilization: float | None = getattr(self.cache_config, "resolved_gpu_memory_utilization", None)
        if init_free is None or init_total is None or free_after is None or utilization is None:
            return
        desired = math.ceil(init_total * utilization)
        if init_free >= desired or self.requested_memory >= desired:
            return
        quiescent_ceiling = profiled_usage + max(0, free_after - post_profile_reserve)
        restored = min(desired, quiescent_ceiling)
        if restored > self.requested_memory:
            logger.info(
                "Restoring requested memory from %s GiB (capped during concurrent startup) "
                "to %s GiB under the quiescent profiling window (desired=%s GiB).",
                format_gib(self.requested_memory),
                format_gib(restored),
                format_gib(desired),
            )
            self.requested_memory = restored

    def _log_cudagraph_reserve(self, cudagraph_memory_estimate: int) -> None:
        """Tell the operator how the graph reserve moved their KV budget.

        Same guidance upstream ``GPUWorker.determine_available_memory`` prints:
        a stage tuned before the reserve existed keeps its effective KV size by
        raising ``gpu_memory_utilization`` by the graph pool's share. That only
        works while the raised budget still fits in the memory free at startup.
        Otherwise ``request_memory_tolerant`` caps it to the free memory, the
        normal case for co-located Omni stages, and the log says the previous
        size cannot be restored.
        """
        if cudagraph_memory_estimate <= 0:
            return
        total = self.init_snapshot.total_memory
        free = self.init_snapshot.free_memory
        current_util = self.cache_config.resolved_gpu_memory_utilization
        # Round up so the suggested value restores at least the reserved amount.
        # (0.8 + 0.1) * 10_000 is 9000.000000000002 in floating point, hence the inner round.
        scaled = round((current_util + cudagraph_memory_estimate / total) * 10_000, 6)
        suggested_util = math.ceil(scaled) / 10_000
        # request_memory_tolerant computes the budget the suggested value would get.
        suggested_memory = math.ceil(total * suggested_util)
        uncapped = self.requested_memory >= math.ceil(total * current_util)
        if uncapped and suggested_memory <= free:
            logger.info_once(
                "Reserved %s GiB for CUDA graphs out of this stage's KV budget; raise "
                "--gpu-memory-utilization from %.4f to %.4f to keep the previous KV size, or set "
                "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 to leave the graph pool unreserved.",
                format_gib(cudagraph_memory_estimate),
                current_util,
                suggested_util,
                scope="local",
            )
            return
        logger.info_once(
            "Reserved %s GiB for CUDA graphs out of this stage's KV budget; no "
            "--gpu-memory-utilization restores the previous KV size, because the budget it needs "
            "(%s GiB) exceeds the %s GiB free on the device at startup. Free memory on the device, "
            "or set VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 to leave the graph pool unreserved.",
            format_gib(cudagraph_memory_estimate),
            format_gib(suggested_memory if uncapped else self.requested_memory + cudagraph_memory_estimate),
            format_gib(free),
            scope="local",
        )

    # Provide memory pool context
    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        v1_config_enabled = False
        if hasattr(self, "vllm_config"):
            model_cfg = getattr(self.vllm_config, "model_config", None)
            v1_config_enabled = getattr(model_cfg, "enable_sleep_mode", False)

        is_sleep_enabled = v1_config_enabled or getattr(self.cache_config, "enable_sleep_mode", False)
        if is_sleep_enabled:
            current_omni_platform.synchronize()
            gc.collect()
            from vllm.device_allocator import get_mem_allocator_instance

            allocator = get_mem_allocator_instance()
            logger.info(f"[LLM Worker {self.rank}] Sleep Mode ENABLED. Activating CuMem pool for tag: {tag}")
            return allocator.use_memory_pool(tag=tag)
        else:
            logger.warning(f"[LLM Worker {self.rank}] Sleep Mode DISABLED.")
            return nullcontext()

    def sleep(self, level: int = 1) -> bool:
        """
        Put the worker to sleep.
        Args:
            level: 1 (Offload weights to CPU), level: 2 (Total Discard; buffers
                and other non-parameter tensors come back on ``wake_up``).
        """
        from vllm.device_allocator import get_mem_allocator_instance

        # Drain in-flight kernels before CuMem unmap. Abort/decode can still
        # have GPU work after the scheduler reports idle; unmapping then
        # returns CUDA_ERROR_INVALID_VALUE (cudaErrorInvalidValue).
        current_omni_platform.synchronize()
        gc.collect()

        mem_before = current_omni_platform.get_current_memory_usage(self.device)
        # V2 keeps block-table pointers and captured inputs in these pools;
        # waking their allocations does not recreate discarded contents.
        offload_tags: tuple[str, ...] = ("runtime", "cudagraph")
        if level == 1:
            offload_tags = ("weights", *offload_tags)
        allocator = get_mem_allocator_instance()
        if level == 2:
            self._sleep_saved_tensors = _save_non_parameter_tensors(self._sleep_models(), allocator)
            logger.info(
                f"[LLM Worker {self.rank}] Level 2 Sleep: saved {len(self._sleep_saved_tensors)} non-parameter "
                f"tensors ({sum(c.nbytes for _, c in self._sleep_saved_tensors) / 1024**2:.1f} MiB)."
            )
        allocator.sleep(offload_tags=offload_tags)
        # allocator.sleep already gc.collects and empty_cache()s. A second
        # empty_cache on the pluggable allocator is a known CUDA invalid
        # argument (pytorch/pytorch#145168). Only sync for the readout.
        current_omni_platform.synchronize()
        mem_after = current_omni_platform.get_current_memory_usage(self.device)
        freed = max(0, mem_before - mem_after)
        remaining_gb = mem_after / 1024**3
        logger.info(
            f"[LLM Worker {self.rank}] Level {level} Sleep: Freed "
            f"{freed / 1024**3:.2f} GiB. {remaining_gb:.2f}GiB memory "
            "is still in use."
        )
        return True

    def wake_up(self, tags: list[str] | None = None) -> bool:
        "Physical video memory reloading logic"
        from vllm.device_allocator import get_mem_allocator_instance

        allocator = get_mem_allocator_instance()
        allocator.wake_up(tags)
        saved = getattr(self, "_sleep_saved_tensors", None)
        if saved and (tags is None or "weights" in tags):
            _restore_non_parameter_tensors(saved)
            self._sleep_saved_tensors = []
        current_omni_platform.synchronize()
        logger.info(f"[LLM Worker {self.rank}] Wake-up complete.")
        return True

    def _sleep_models(self) -> list[torch.nn.Module]:
        runner = getattr(self, "model_runner", None)
        models = [getattr(runner, "model", None)]
        get_draft_model = getattr(runner, "get_draft_model", None)
        if callable(get_draft_model):
            models.append(get_draft_model())
        return [m for m in models if isinstance(m, torch.nn.Module)]

    def handle_sleep_task(self, task: OmniSleepTask) -> OmniACK | None:
        "Handle deterministic Sleep command from the main process"
        try:
            if isinstance(task, dict):
                task = OmniSleepTask(**task)
            logger.info(f"[LLM Worker {self.rank}] Handshake Received: Task {task.task_id}, Level {task.level}")
            if task.level == 2:
                if hasattr(self.model_runner, "graph_runners"):
                    self.model_runner.graph_runners.clear()
                    logger.info(f"[LLM Worker {self.rank}] LLM CUDA Graphs cleared.")
            mem_before = current_omni_platform.get_free_memory(self.device)
            self.sleep(level=task.level)
            mem_after = current_omni_platform.get_free_memory(self.device)
            rank_freed = max(0, mem_after - mem_before)
            if torch.distributed.is_initialized():
                t_freed = torch.tensor([float(rank_freed)], device=self.device)
                torch.distributed.all_reduce(t_freed)
                total_freed = int(t_freed.item())
                torch.distributed.barrier()
            else:
                total_freed = rank_freed
            if self.rank != 0:
                return None
            current_stage_id = getattr(self.vllm_config.model_config, "stage_id", 0)
            try:
                total_mem = current_omni_platform.get_device_total_memory()
            except (NotImplementedError, AttributeError):
                total_mem = torch.cuda.get_device_properties(self.device).total_memory
            residual_gib = (total_mem - mem_after) / 1024**3
            ack = OmniACK(
                task_id=task.task_id,
                status="SUCCESS",
                stage_id=current_stage_id,
                rank=self.rank,
                freed_bytes=total_freed,
                metadata={
                    "source": "omni_platform_audit",
                    "total_freed_gib": f"{total_freed / 1024**3:.2f}",
                    "rank_residual_gib": f"{residual_gib:.2f}",
                },
            )
            if hasattr(self, "result_mq") and self.result_mq:
                self.result_mq.put(ack)
            logger.info(f"[LLM Worker {self.rank}] ACK emitted for Task {task.task_id}")
            return ack
        except Exception as e:
            logger.error(f"[LLM Worker {self.rank}] Sleep Task Failed: {e}", exc_info=True)
            if torch.distributed.is_initialized():
                try:
                    torch.distributed.barrier()
                except Exception:
                    pass
            return OmniACK(task_id=task.task_id, status="ERROR", error_msg=str(e))

    def handle_wake_task(self, task: OmniWakeTask) -> OmniACK | None:
        "Handle deterministic Wakeup command from the main process"
        try:
            if isinstance(task, dict):
                task = OmniWakeTask(**task)
            self.wake_up(tags=task.tags)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            gc.collect()
            current_omni_platform.synchronize()
            free_now = current_omni_platform.get_free_memory(self.device)
            try:
                total_mem = current_omni_platform.get_device_total_memory()
            except (NotImplementedError, AttributeError):
                total_mem = torch.cuda.get_device_properties(self.device).total_memory
            current_used_gib = (total_mem - free_now) / 1024**3
            if self.rank != 0:
                return None
            current_stage_id = getattr(self.vllm_config.model_config, "stage_id", 0)
            ack = OmniACK(
                task_id=task.task_id,
                status="SUCCESS",
                stage_id=current_stage_id,
                rank=self.rank,
                metadata={"state": "WARM", "current_vram_gib": f"{current_used_gib:.2f}"},
            )
            if hasattr(self, "result_mq") and self.result_mq:
                self.result_mq.put(ack)
            logger.info(f"[LLM Worker {self.rank}] Wake-up ACK emitted.")
            return ack
        except Exception as e:
            logger.error(f"[LLM Worker {self.rank}] Wake-up Failed: {e}", exc_info=True)
            if torch.distributed.is_initialized():
                try:
                    torch.distributed.barrier()
                except Exception:
                    pass
            tid = task.task_id if hasattr(task, "task_id") else "unknown"
            return OmniACK(task_id=tid, status="ERROR", error_msg=str(e))

    def encoder_loaded(self) -> bool:
        """Check if encoder weights are loaded in the model.

        This method is exposed via collective_rpc to check encoder availability
        for models that support voice cloning with reference audio.

        Returns:
            bool: True if encoder weights are available, False otherwise.
        """
        if hasattr(self.model_runner, "model") and hasattr(self.model_runner.model, "encoder_loaded"):
            return self.model_runner.model.encoder_loaded()
        return False
