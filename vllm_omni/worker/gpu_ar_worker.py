# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import os

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.tracing import instrument
from vllm.utils.mem_utils import MemorySnapshot, format_gib
from vllm.utils.torch_utils import current_stream, set_random_seed
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_omni.diffusion.data import OmniACK, OmniSleepTask, OmniWakeTask
from vllm_omni.platforms import current_omni_platform
from vllm_omni.worker.base import OmniGPUWorkerBase
from vllm_omni.worker.memory_utils import request_memory_tolerant
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.moe_prefill_warmup import warm_up_moe_prefill_kernels
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.sampler_warmup import register_top_k_top_p_warmup
from vllm_omni.worker.triton_attention_warmup import warm_up_triton_attention_prefill

logger = init_logger(__name__)


class GPUARWorker(OmniWorkerMixin, OmniGPUWorkerBase):
    """GPU worker for autoregressive omni model stages.

    Extends the base GPUWorker to initialize and manage autoregressive
    model runners for text generation stages (e.g., thinker stages).
    """

    model_runner_cls = OmniARModelRunner

    def extend_kv_cache(self, num_blocks: int) -> None:
        from vllm_omni.distributed.kv_transfer.mooncake.config import is_omni_mooncake_connector

        mooncake = is_omni_mooncake_connector(self.vllm_config.kv_transfer_config)
        cache = self.model_runner.omni_prefix_cache
        if mooncake and cache is not None and num_blocks > cache.num_blocks:
            raise ValueError(
                f"extensible KV cache has {num_blocks} blocks; the Mooncake local prefix pool has {cache.num_blocks}"
            )
        super().extend_kv_cache(num_blocks)
        if mooncake and self.model_runner.omni_prefix_cache is not None:
            from vllm_omni.worker.mooncake_capture import bind_mooncake_prefix_cache

            bind_mooncake_prefix_cache(self.model_runner)

    def weight_sharing_control(self, operation: str, messages: tuple[bytes, ...] = ()) -> dict[str, object]:
        from vllm_omni.distributed.weight_sharing.worker_session import control_runner

        return control_runner(self.model_runner, operation, messages)

    @instrument(span_name="Init device")
    def init_device(self):
        from vllm_omni.distributed.weight_sharing.worker_session import resolve_worker_sharing, sharing_memory_request

        sharing = resolve_worker_sharing(self.vllm_config, role="provider", rank=self.rank)
        sharing_budget = sharing[1] if sharing else None
        if self.device_config.device_type in ("cuda", "musa"):
            # This env var set by Ray causes exceptions with graph building.
            os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
            parallel_config = self.parallel_config
            if (
                parallel_config.distributed_executor_backend not in ("ray", "external_launcher")
                and parallel_config.data_parallel_backend != "ray"
                and parallel_config.nnodes_within_dp == 1
            ):
                # Use local DP rank if available, otherwise use global DP rank.
                dp_local_rank = self.parallel_config.data_parallel_rank_local
                if dp_local_rank is None:
                    dp_local_rank = self.parallel_config.data_parallel_index

                tp_pp_world_size = (
                    self.parallel_config.pipeline_parallel_size * self.parallel_config.tensor_parallel_size
                )

                # DP_LOCAL_RANK * TP_PP_WORLD_SIZE + TP_LOCAL_RANK
                self.local_rank += dp_local_rank * tp_pp_world_size

            # Publish the logical-to-physical mapping for topology queries
            # such as NIC affinity and P2P checks (upstream PR #45026).
            assigned_physical_gpu_ids = parallel_config.assigned_physical_gpu_ids
            if assigned_physical_gpu_ids is not None:
                from vllm.platforms.interface import set_assigned_physical_gpu_ids

                set_assigned_physical_gpu_ids(assigned_physical_gpu_ids)
                assert self.local_rank < len(assigned_physical_gpu_ids), (
                    f"local_rank {self.local_rank} is out of bounds for "
                    f"assigned_physical_gpu_ids {assigned_physical_gpu_ids}"
                )
                if parallel_config.distributed_executor_backend not in ("ray", "external_launcher"):
                    assert self.parallel_config.local_world_size <= len(assigned_physical_gpu_ids), (
                        f"local_world_size ({self.parallel_config.local_world_size}) "
                        "exceeds assigned_physical_gpu_ids count "
                        f"({len(assigned_physical_gpu_ids)})"
                    )
            else:
                assert self.local_rank < torch.accelerator.device_count(), (
                    f"DP adjusted local rank {self.local_rank} is out of "
                    f"bounds for {torch.accelerator.device_count()} devices."
                )
            visible_device_index = current_platform.logical_device_id_to_visible_device_id(self.local_rank)
            self.device = current_omni_platform.get_torch_device(visible_device_index)
            torch.accelerator.set_device_index(self.device)
            # Move to the dedicated per-process stream before any work, so streams
            # cached later (e.g. main_stream) are the one the model runs on.
            current_stream()

            current_platform.check_if_supports_dtype(self.model_config.dtype)

            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )

            # Set random seed.
            set_random_seed(self.model_config.seed)

            # Now take memory snapshot after NCCL is initialized
            gc.collect()
            torch.accelerator.empty_cache()

            # take current memory snapshot
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            if self.cache_config.enable_extensible_kv_cache:
                # Upstream GPUWorker reads this back in
                # _compile_or_warm_up_model's extensible-KV-cache sizing; take it
                # here so the attribute always exists when the cache is enabled.
                self.init_free_memory = current_platform.free_device_memory(self.device)
            requested_memory = sharing_memory_request(
                sharing_budget,
                role="provider",
                rank=self.rank,
                kv_cache_bytes=self.cache_config.kv_cache_memory_bytes,
                free_bytes=init_snapshot.free_memory,
            )
            if requested_memory is None:
                requested_memory = request_memory_tolerant(init_snapshot, self.cache_config)
            self.requested_memory = requested_memory
            logger.debug("worker init memory snapshot: %r", self.init_snapshot)
            logger.debug("worker requested memory: %sGiB", format_gib(self.requested_memory))
        else:
            raise RuntimeError(f"Not support device type: {self.device_config.device}")

        # Initialize workspace manager
        num_ubatches = 2 if self.vllm_config.parallel_config.enable_dbo else 1
        init_workspace_manager(self.device, num_ubatches)

        model_stage = getattr(self.model_config, "model_stage", None)
        stage_id = getattr(self.model_config, "stage_id", None)

        logger.info(
            "Using MR v2 OmniARModelRunner for omni AR stage (stage_id=%s model_stage=%s).",
            stage_id,
            model_stage,
        )
        self.model_runner = self.model_runner_cls(self.vllm_config, self.device)

        if self.rank == 0:
            # If usage stat is enabled, collect relevant info.
            report_usage_stats(self.vllm_config)

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        from vllm_omni.distributed.weight_sharing.worker_session import install_runner_session

        install_runner_session(
            self.model_runner,
            self.vllm_config,
            role="provider",
            rank=self.rank,
            device_index=self.device.index,
            detach=lambda: None,
        )
        return result

    def compile_or_warm_up_model(self):
        # Runs before the upstream warmup so the prefill fused-MoE configs, the
        # Triton attention prefill kernel and the seeded-sampling Triton kernel
        # are compiled before vLLM activates its JIT monitor (#9069).
        warm_up_moe_prefill_kernels(self)
        warm_up_triton_attention_prefill(self)
        register_top_k_top_p_warmup(self)
        result = super().compile_or_warm_up_model()
        replica_id = os.environ.get("VLLM_OMNI_REPLICA_ID", "0")
        if (
            replica_id != "0"
            and self.device_config.device_type == "cuda"
            and getattr(self.model_config, "model_stage", None) == "qwen3_tts"
            and getattr(self.model_config, "stage_id", None) == 0
            and getattr(self.model_config, "engine_output_type", None) == "audio"
            and getattr(self.model_config, "final_output", False)
            and self.parallel_config.distributed_executor_backend == "uni"
            and self.parallel_config.world_size == 1
            and self.parallel_config.data_parallel_size == 1
        ):
            set_random_seed(self.model_config.seed, data_parallel_index=int(replica_id))
        return result

    def handle_sleep_task(self, task: OmniSleepTask | dict) -> OmniACK | None:
        """
        Explicitly handle sleep commands.
        Calls the implementation in the base class OmniGPUWorkerBase.
        """
        logger.debug(f"[AR Worker {self.rank}] Resolving handle_sleep_task dispatch")
        if isinstance(task, dict):
            task = OmniSleepTask(**task)
        return super().handle_sleep_task(task)

    def handle_wake_task(self, task: OmniWakeTask | dict) -> OmniACK | None:
        """
        Explicitly handle wake-up commands.
        Calls the implementation in the base class OmniGPUWorkerBase.
        """
        logger.debug(f"[AR Worker {self.rank}] Resolving handle_wake_task dispatch")
        if isinstance(task, dict):
            task = OmniWakeTask(**task)
        return super().handle_wake_task(task)
