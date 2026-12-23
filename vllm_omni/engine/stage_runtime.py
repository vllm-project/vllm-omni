# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Stage Runtime implementations for single-node and distributed omni stages."""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import os
import threading
import time
import uuid as _uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from typing import Any, TypedDict, cast

import janus
from vllm.logger import init_logger

from vllm_omni.config.omni_config import BaseVllmOmniStageConfig, VllmOmniDiffusionStageConfig
from vllm_omni.config.watermarking import WatermarkConfig
from vllm_omni.config.weight_sharing import WeightSharingConfig
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    resolve_omni_kv_config_for_stage,
)
from vllm_omni.distributed.omni_coordinator import (
    LeastQueueLengthBalancer,
    LoadBalancer,
    LoadBalancingPolicy,
    RandomBalancer,
    RoundRobinBalancer,
)
from vllm_omni.distributed.weight_sharing.runtime import SharingRuntime
from vllm_omni.engine.arg_utils import is_frontend_only
from vllm_omni.engine.cuda_mps import (
    CudaMPSServer,
    CudaMPSUnavailableError,
    physical_gpu_uuid,
    resolve_operator_pipe_directory,
)
from vllm_omni.engine.messages import (
    EngineQueueMessage,
    RegisterRemoteReplicaMessage,
)
from vllm_omni.engine.stage_client import StageClient, StagePoolClient
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_engine_startup import (
    ALL_CUDA_GPUS,
    LocalReplicaStartupError,
    MPGroup,
    MPJoin,
    OmniMasterServer,
    StageReplicaResources,
    connect_remote_diffusion_proc,
    connect_remote_engine_cores,
    init_gpu_uuids,
    launch_diffusion_stage_replica,
    launch_stage_replica,
    mp_init_group,
)
from vllm_omni.engine.stage_init_utils import (
    LogicalStageInitPlan,
    ReplicaInitPlan,
    StageMetadata,
    _inject_inferred_kv_tp_topology,
    _resolve_omni_metadata_hook,
    acquire_device_locks,
    build_engine_args_dict,
    build_engine_args_dict_from_omni_stage_config,
    build_llm_stage_output_processor,
    build_vllm_config,
    compute_replica_layout,
    device_overlap_group_keys,
    extract_legacy_stage_metadata,
    extract_stage_metadata_from_omni_stage_config,
    get_stage_connector_spec,
    inject_kv_stage_info,
    inject_omni_kv_connector_config,
    load_omni_transfer_config_for_model,
    parse_physical_device_ids,
    prepare_engine_environment,
    release_device_locks,
    stage_pipeline_hook,
    stage_runtime_env,
)
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.entrypoints.stage_utils import resolve_stage_physical_devices
from vllm_omni.entrypoints.utils import inject_omni_kv_config
from vllm_omni.outputs.output_metadata import FinalOutputModalityType
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class StageRuntimeInfo:
    final_output: bool
    final_output_type: FinalOutputModalityType | None
    stage_type: str
    model_stage: str | None = None
    mrv2_unsupported_sampling_params: tuple[str, ...] = ()


@dataclass
class StageRemoteFactoryContext:
    """Per-stage context for creating head-side clients for remote replicas."""

    stage_id: int
    stage_type: str
    stage_cfg: Any
    base_metadata: Any
    vllm_config: Any | None = None
    executor_class: type | None = None


class OmniClientConfig(TypedDict, total=False):
    """Per-frontend transport/configuration passed across process boundaries."""

    client_count: int
    client_index: int
    stage_addresses: dict[int | str, dict[int | str, dict[str, Any]]]
    first_frame_codec_stages: dict[str, int]
    input_address: str
    output_address: str
    stats_update_address: str
    actual_address_pipe: Any
    tensor_queue: Any


@dataclass
class StageEngineLaunch:
    """Engine resources handed to a local client or the serving parent.

    Successful launch transfers resource ownership to the caller. Startup or
    attachment failures are rolled back by ``launch_stage_engines``.
    """

    client_configs: list[OmniClientConfig]
    resources: list[StageReplicaResources]
    watched_frontend_processes: list[BaseProcess] = field(default_factory=list)

    def shutdown(self) -> None:
        seen: set[int] = set()
        for stage_resources in reversed(self.resources):
            for resource in (stage_resources.manager, stage_resources.coordinator):
                if resource is None or id(resource) in seen:
                    continue
                seen.add(id(resource))
                try:
                    resource.shutdown()
                except Exception:
                    logger.warning("[StageEngineLaunch] resource shutdown failed", exc_info=True)


def _build_load_balancer_factory(policy: str) -> Callable[[], LoadBalancer]:
    try:
        normalized = LoadBalancingPolicy(policy)
    except ValueError as exc:
        valid = ", ".join(p.value for p in LoadBalancingPolicy)
        raise ValueError(f"unknown --omni-lb-policy {policy!r} (valid: {valid})") from exc
    if normalized is LoadBalancingPolicy.RANDOM:
        return RandomBalancer
    if normalized is LoadBalancingPolicy.ROUND_ROBIN:
        return RoundRobinBalancer
    if normalized is LoadBalancingPolicy.LEAST_QUEUE_LENGTH:
        return LeastQueueLengthBalancer
    raise ValueError(f"unhandled load balancing policy {normalized!r}")


# ===========================================================================
# StageRuntime
# ===========================================================================


class StageRuntime:
    """Stage runtime for single-node (non-distributed) mode.

    No coordinator, no master server, no hub. Launches stage processes
    directly and creates StagePool with static clients.
    """

    sharing: SharingRuntime | None = None
    _init_visible_devices_baseline: str | None = None

    async def initialize_shared(self, config: WeightSharingConfig) -> None:
        """Start a sharing group with rank-local loader configuration."""
        from vllm_omni.engine.weight_sharing_runtime import StageSharingHost, resolve_sharing_plan

        if isinstance(self, DistStageRuntime):
            raise ValueError("weight sharing currently requires local stage ownership")
        self._init_visible_devices_baseline = os.environ.get(current_omni_platform.device_control_env_var)
        stage_plans = self._prepare_stage_plans()
        plan = resolve_sharing_plan(self, config, stage_plans)
        host = StageSharingHost(self, plan, stage_plans)
        self.sharing = SharingRuntime(plan, host)
        try:
            await self.sharing.start()
            initialized = {stage.stage_idx: [host.clients[stage.stage_id]] for stage in stage_plans}
            self._finalize_initialized_stages(stage_plans, initialized)
        except BaseException as exc:
            if self.sharing.state != "FAILED":
                self.sharing.fail(f"stage client assembly failed: {exc}")
            await self.sharing.terminate()
            self._cleanup_after_initialize_failure()
            raise

    def __init__(
        self,
        stage_configs: list[Any],
        model: str,
        config_path: str | None,
        *,
        stage_init_timeout: int,
        async_chunk: bool,
        tokenizer: str | None = None,
        parallel_stage_init: bool = False,
        log_stats: bool = False,
        client_config: OmniClientConfig | None = None,
        watermark_config: WatermarkConfig | None = None,
    ) -> None:
        self._stage_configs = stage_configs
        self._model = model
        self._config_path = config_path
        self._stage_init_timeout = stage_init_timeout
        # Set by shutdown()/cancel_initialization(): stop launching further replicas.
        self._init_cancelled = threading.Event()
        self._async_chunk = async_chunk
        self._tokenizer = tokenizer
        # When True, same-device stages initialize concurrently, coordinated by
        # pre-launch admission control + the engine-core-held SH/EX device locks
        # (see VllmOmniOrchestratorConfig.parallel_stage_init). Default False
        # keeps the legacy per-device LOCK_EX serialization.
        self._parallel_stage_init = parallel_stage_init
        self._log_stats = log_stats
        self._watermark_config = watermark_config
        self._num_stages = len(stage_configs)
        self._client_count = int((client_config or {}).get("client_count", 1))
        self._client_index = int((client_config or {}).get("client_index", 0))
        if self._client_count < 1:
            raise ValueError(f"client_count must be >= 1, got {self._client_count}")
        if self._client_index != -1 and not 0 <= self._client_index < self._client_count:
            raise ValueError(f"client_index must be in [0, {self._client_count}), got {self._client_index}")
        self._external_stage_addresses = (client_config or {}).get("stage_addresses")
        self._launched_first_frame_codecs = (client_config or {}).get("first_frame_codec_stages")
        self._api_process_rank = self._client_index

        # Populated by initialize()
        self.stage_pools: list[StagePool] = []
        self.stage_metadata: list[StageMetadata] = []
        self._stage_init_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._spawn_device_lock = threading.Lock()
        # Serialize process spawning and process-global environment overlays.
        # Readiness waits use per-device initialization protection so different
        # device groups can initialize concurrently.
        self._replica_launch_lock = threading.Lock()
        self._init_visible_devices_baseline = None
        self._mps_servers: dict[str, CudaMPSServer] = {}
        # GPU UUID -> operator pipe (None = private) whose MPS startup failed.
        self._mps_unavailable_gpus: dict[str, str | None] = {}

    @staticmethod
    def _client_addresses_from_zmq(addresses: Any) -> dict[str, str]:
        client_addresses = {
            "input_address": addresses.inputs[0],
            "output_address": addresses.outputs[0],
        }
        if addresses.frontend_stats_publish_address is not None:
            client_addresses["stats_update_address"] = addresses.frontend_stats_publish_address
        return client_addresses

    @staticmethod
    def _cleanup_launched_resources(
        *,
        stage_id: int,
        resources: StageReplicaResources | None = None,
    ) -> None:
        """Release launch-only resources when client creation never completed."""
        if resources is None:
            return

        for resource, resource_name in (
            (resources.manager, "manager"),
            (resources.coordinator, "coordinator"),
        ):
            if resource is None:
                continue
            try:
                resource.shutdown()
            except Exception as cleanup_error:
                logger.warning(
                    "[StageRuntime] Failed to cleanup launched %s for stage %s: %s",
                    resource_name,
                    stage_id,
                    cleanup_error,
                )

    @staticmethod
    def _collect_initialized_clients_for_cleanup(
        stage_pools: Sequence[StagePool],
        initialized_clients_by_stage: Mapping[int, Sequence[StagePoolClient | None]],
    ) -> list[StageClient]:
        """Collect initialized clients exactly once for failure cleanup."""
        collected: list[StageClient] = []
        seen: set[int] = set()

        def _add_client(client: StageClient | None) -> None:
            if client is None:
                return
            client_id = id(client)
            if client_id in seen:
                return
            seen.add(client_id)
            collected.append(client)

        for pool in stage_pools:
            for client in getattr(pool, "clients", ()):
                _add_client(client)

        for clients in initialized_clients_by_stage.values():
            for client in clients:
                _add_client(client)

        return collected

    @staticmethod
    def _shutdown_initialized_clients(clients: Sequence[StageClient]) -> None:
        """Best-effort shutdown for attached clients after init failure."""
        for client in reversed(list(clients)):
            if client is None:
                continue
            try:
                client.shutdown()
            except Exception as cleanup_error:
                logger.warning(
                    "[StageRuntime] Failed to shutdown initialized client after init failure: %s",
                    cleanup_error,
                )

    def initialize(self) -> None:
        """Run the full stage initialization sequence."""
        stage_plans = self._prepare_stage_plans()
        initialized_clients_by_stage: dict[int, list[StagePoolClient | None]] = {
            plan.stage_idx: [None] * len(plan.replicas) for plan in stage_plans
        }
        try:
            self._before_initialize_stage_replicas(stage_plans)
            initialized_clients = self._initialize_stage_replicas(stage_plans, self._stage_init_timeout)
            initialized_clients_by_stage = initialized_clients
            self._finalize_initialized_stages(stage_plans, initialized_clients)
        except Exception as exc:
            initialized_clients_by_stage = getattr(
                exc,
                "_initialized_clients_by_stage",
                initialized_clients_by_stage,
            )
            cleanup_clients = self._collect_initialized_clients_for_cleanup(
                self.stage_pools,
                initialized_clients_by_stage,
            )
            logger.exception(
                "[StageRuntime] Stage initialization failed; shutting down %s initialized client(s)",
                len(cleanup_clients),
            )
            self._shutdown_initialized_clients(cleanup_clients)
            self._cleanup_after_initialize_failure()
            raise exc

    @contextmanager
    def launch_stage_engines(
        self,
        num_api_servers: int = 1,
        *,
        stage_plans: Sequence[LogicalStageInitPlan] | None = None,
        stage_init_timeout: int | None = None,
    ) -> Iterator[StageEngineLaunch]:
        """Launch EngineCore stages for local or subprocess client attachment.

        The regular runtime supplies a replica plan from its device-group
        scheduler; the serving parent resolves the whole pipeline here. Both
        use the same device locks, spawn, readiness and rollback machinery.
        One client completes readiness before attachment, preserving the
        existing in-process frontend. Multiple clients attach in the caller's
        ``with`` body before readiness completes on context exit.
        """
        if self._external_stage_addresses is not None:
            raise ValueError("A runtime attached to external stage engines cannot launch engines")
        if num_api_servers < 1:
            raise ValueError(f"num_api_servers must be >= 1, got {num_api_servers}")
        timeout = self._stage_init_timeout if stage_init_timeout is None else stage_init_timeout
        resolve_plans = stage_plans is None
        if stage_plans is None:
            self._client_count = num_api_servers
            self._api_process_rank = -1 if num_api_servers > 1 else self._client_index
            self._init_visible_devices_baseline = os.environ.get(current_omni_platform.device_control_env_var)
            stage_plans = self._prepare_stage_plans()

        unsupported = [
            plan.stage_id
            for plan in stage_plans
            if any(replica.metadata.stage_type == "diffusion" for replica in plan.replicas)
        ]
        if unsupported:
            raise ValueError(
                "--api-server-count currently supports EngineCore stages only; "
                f"diffusion stage(s) are not supported: {unsupported}"
            )
        if any(replica.launch_mode != "local" for plan in stage_plans for replica in plan.replicas):
            raise ValueError("--api-server-count is not supported with remote or headless stages")

        if num_api_servers > 1:
            parallel_configs: list[Any] = []
            for plan in stage_plans:
                for replica in plan.replicas:
                    if replica.stage_vllm_config is None or replica.executor_class is None:
                        raise RuntimeError(f"LLM stage {plan.stage_id} is missing its engine configuration")
                    parallel_configs.append(replica.stage_vllm_config.parallel_config)
            if any(getattr(parallel_config, "enable_fault_tolerance", False) for parallel_config in parallel_configs):
                raise ValueError("--api-server-count > 1 cannot be combined with --enable-fault-tolerance")
            if any(getattr(parallel_config, "enable_elastic_ep", False) for parallel_config in parallel_configs):
                raise ValueError("--api-server-count > 1 cannot be combined with --enable-elastic-ep")
            if any(
                getattr(parallel_config, "data_parallel_size", 1) != 1 or getattr(parallel_config, "use_ray", False)
                for parallel_config in parallel_configs
            ):
                raise ValueError(
                    "--api-server-count > 1 currently supports one local process group per replica; "
                    "intra-replica data parallelism and Ray backends are not supported"
                )

        if resolve_plans and self._parallel_stage_init:
            self._reject_unguardable_executors(stage_plans)
            self._run_stage_admission(stage_plans)
            self._size_shared_device_kv_from_profiling(stage_plans)

        # API frontends attach to these workers and may resolve model refs later.
        first_frame_codec_stages = {
            str(plan.stage_id): replica.stage_connector_spec["first_frame_codec_stage_id"]
            for plan in stage_plans
            for replica in plan.replicas
            if "first_frame_codec_stage_id" in replica.stage_connector_spec
        }
        client_configs: list[OmniClientConfig] = [
            OmniClientConfig(
                client_count=num_api_servers,
                client_index=client_index,
                stage_addresses={},
                first_frame_codec_stages=first_frame_codec_stages,
            )
            for client_index in range(num_api_servers)
        ]
        entered_contexts: list[AbstractContextManager[StageReplicaResources]] = []
        resources: list[StageReplicaResources] = []
        watched_frontend_processes: list[BaseProcess] = []
        # launch_stage_replica performs its readiness handshake in __exit__,
        # after API workers are started, so initialization locks must remain
        # held until all launch contexts have exited.
        lock_fds: list[int] = []
        locked_devices: set[int] = set()
        launch: StageEngineLaunch | None = None
        exited_contexts: set[int] = set()
        handshake_executor: concurrent.futures.ThreadPoolExecutor | None = None
        stop_handshakes = threading.Event()
        # With several API servers every replica is spawned before the first
        # handshake. Replicas sharing devices still initialize in launch
        # order, so keep the conservative wait budget for the longest chain.
        handshake_timeout_s = (
            float(timeout) * sum(len(plan.replicas) for plan in stage_plans) if num_api_servers > 1 else None
        )

        try:
            for plan in stage_plans:
                for replica in plan.replicas:
                    if replica.stage_vllm_config is None or replica.executor_class is None:
                        raise RuntimeError(f"LLM stage {plan.stage_id} is missing its engine configuration")
                    if replica.engine_args_dict is None:
                        raise RuntimeError(f"LLM stage {plan.stage_id} is missing engine args")

                    physical_devices = self._resolve_replica_physical_devices(
                        replica.metadata.stage_id,
                        replica.metadata.runtime_cfg,
                    )
                    if not self._parallel_stage_init:
                        # Never hold the spawn-env lock while waiting for a GPU:
                        # its current holder may need that lock to spawn.
                        lock_fds.extend(
                            acquire_device_locks(
                                replica.metadata.stage_id,
                                replica.engine_args_dict,
                                timeout,
                                locked_devices,
                                visible_devices=physical_devices,
                            )
                        )

                    with self._replica_launch_lock:
                        mps_env = self._mps_environment(physical_devices, replica.metadata.runtime_cfg)
                    launch_context = launch_stage_replica(
                        vllm_config=replica.stage_vllm_config,
                        executor_class=replica.executor_class,
                        log_stats=self._log_stats,
                        stage_id=replica.metadata.stage_id,
                        replica_id=replica.replica_id,
                        stage_config=replica.stage_cfg,
                        omni_master_server=self._get_omni_master_server(),
                        omni_coordinator_address=self._get_coordinator_address(),
                        stage_visible_devices=mps_env.get("CUDA_VISIBLE_DEVICES", physical_devices),
                        spawn_device_lock=self._spawn_device_lock,
                        omni_parallel_stage_init=self._parallel_stage_init,
                        num_api_servers=num_api_servers,
                        watched_frontend_processes=watched_frontend_processes if num_api_servers > 1 else None,
                        stage_init_timeout=timeout,
                        handshake_timeout_s=handshake_timeout_s,
                    )
                    # Environment overlays are process-global. Serialize spawn;
                    # parallel initialization waits for READY outside this lock.
                    with self._replica_launch_lock:
                        with (
                            stage_runtime_env(replica.metadata.stage_id, replica.metadata.runtime_cfg),
                            stage_runtime_env(replica.metadata.stage_id, {"env": mps_env}),
                        ):
                            stage_resources = launch_context.__enter__()
                        entered_contexts.append(launch_context)
                        if stage_resources is None:
                            raise RuntimeError(f"LLM stage {plan.stage_id} launcher returned no resources")
                        resources.append(stage_resources)
                    if num_api_servers == 1:
                        exited_contexts.add(len(entered_contexts) - 1)
                        launch_context.__exit__(None, None, None)
                    addresses = stage_resources.addresses
                    # The generic resource bundle allows no addresses (e.g.
                    # diffusion), but EngineCore attachment requires them.
                    if addresses is None:
                        raise RuntimeError(f"LLM stage {plan.stage_id} launcher returned no addresses")
                    # Unlike the single-client handshake, only stage 0 is
                    # handed to APIServerProcessManager for address updates.
                    # Other stages must already expose connectable endpoints.
                    if num_api_servers > 1 and any(
                        address.startswith("tcp://") and address.rsplit(":", 1)[-1] == "0"
                        for address in (*addresses.inputs, *addresses.outputs)
                    ):
                        raise RuntimeError(
                            f"Stage {plan.stage_id} returned deferred TCP addresses; "
                            "multi-API launch requires fixed ports or IPC addresses"
                        )
                    if len(addresses.inputs) != num_api_servers or len(addresses.outputs) != num_api_servers:
                        raise RuntimeError(
                            f"Stage {plan.stage_id} returned {len(addresses.inputs)} input and "
                            f"{len(addresses.outputs)} output addresses for {num_api_servers} API servers"
                        )

                    if num_api_servers == 1 and lock_fds:
                        release_device_locks(lock_fds)
                        lock_fds.clear()
                        locked_devices.clear()

                    for client_index, client_config in enumerate(client_configs):
                        stage_addresses = client_config["stage_addresses"]
                        replica_addresses = stage_addresses.setdefault(plan.stage_id, {})
                        replica_addresses[replica.replica_id] = {
                            "input_address": addresses.inputs[client_index],
                            "output_address": addresses.outputs[client_index],
                        }
                        if addresses.frontend_stats_publish_address is not None:
                            replica_addresses[replica.replica_id]["stats_update_address"] = (
                                addresses.frontend_stats_publish_address
                            )

            launch = StageEngineLaunch(
                client_configs=client_configs,
                resources=resources,
                watched_frontend_processes=watched_frontend_processes,
            )
            yield launch

            if num_api_servers > 1:
                replicas = [replica for plan in stage_plans for replica in plan.replicas]
                handshake_groups: dict[str, list[int]] = {}
                for index, key in enumerate(self._init_group_keys(replicas)):
                    handshake_groups.setdefault(key, []).append(index)
                handshake_state_lock = threading.Lock()

                def complete_group(indices: list[int]) -> None:
                    for index in indices:
                        with handshake_state_lock:
                            if stop_handshakes.is_set():
                                return
                            # A failed __exit__ also consumes its context.
                            exited_contexts.add(index)
                        try:
                            entered_contexts[index].__exit__(None, None, None)
                        except BaseException:
                            stop_handshakes.set()
                            raise

                # The HELLO reply starts model initialization, so waiting for
                # READY in launch order would serialize even disjoint GPUs.
                # Match the frontend attachment scheduler's device groups.
                if len(handshake_groups) == 1:
                    complete_group(next(iter(handshake_groups.values())))
                elif handshake_groups:
                    handshake_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=len(handshake_groups), thread_name_prefix="stage-handshake"
                    )
                    futures = [handshake_executor.submit(complete_group, group) for group in handshake_groups.values()]
                    for future in concurrent.futures.as_completed(futures):
                        future.result()
        except BaseException as exc:
            stop_handshakes.set()
            # Terminating engines wakes handshake pollers via their process
            # sentinels. Do this before joining any still-running workers.
            if launch is not None:
                launch.shutdown()
            else:
                StageEngineLaunch(client_configs=client_configs, resources=resources).shutdown()
            if handshake_executor is not None:
                handshake_executor.shutdown(wait=True, cancel_futures=True)
                handshake_executor = None
            exc_info = (type(exc), exc, exc.__traceback__)
            for index in reversed(range(len(entered_contexts))):
                if index in exited_contexts:
                    continue
                with contextlib.suppress(BaseException):
                    entered_contexts[index].__exit__(*exc_info)
            raise
        finally:
            if handshake_executor is not None:
                handshake_executor.shutdown(wait=True)
            if lock_fds:
                release_device_locks(lock_fds)

    @staticmethod
    def _mps_enabled(runtime_cfg: Any) -> bool:
        return bool(
            runtime_cfg.get("cuda_mps", False)
            if isinstance(runtime_cfg, Mapping)
            else getattr(runtime_cfg, "cuda_mps", False)
        )

    @staticmethod
    def _disable_cuda_mps(runtime_cfg: Any) -> None:
        if isinstance(runtime_cfg, dict):
            runtime_cfg["cuda_mps"] = False
        elif runtime_cfg is not None:
            runtime_cfg.cuda_mps = False

    def _validate_mps_topology(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        for plan in stage_plans:
            for replica in plan.replicas:
                stage_runtime_cfg = getattr(
                    replica.stage_cfg, "runtime_config", getattr(replica.stage_cfg, "runtime", None)
                )
                # Launch reads metadata.runtime_cfg, which may be a per-replica copy.
                runtime_cfgs = [stage_runtime_cfg]
                if replica.metadata.runtime_cfg is not stage_runtime_cfg:
                    runtime_cfgs.append(replica.metadata.runtime_cfg)
                if not any(self._mps_enabled(cfg) for cfg in runtime_cfgs):
                    continue
                if replica.launch_mode != "local" or replica.metadata.stage_type == "diffusion":
                    logger.warning(
                        "cuda_mps disabled: only local EngineCore stages are supported (launch_mode=%s stage_type=%s)",
                        replica.launch_mode,
                        replica.metadata.stage_type,
                    )
                    for cfg in runtime_cfgs:
                        self._disable_cuda_mps(cfg)
                    continue
                if self._parallel_stage_init:
                    logger.warning(
                        "cuda_mps disabled: parallel_stage_init cannot share the physical GPU initialization lock"
                    )
                    for cfg in runtime_cfgs:
                        self._disable_cuda_mps(cfg)

    def _mps_environment(self, devices: str | None, runtime_cfg: Any) -> dict[str, str]:
        if not self._mps_enabled(runtime_cfg):
            return {}
        if current_omni_platform.is_ppu():
            logger.warning("cuda_mps disabled: NVIDIA CUDA MPS is unavailable on SAIL PPU")
            self._disable_cuda_mps(runtime_cfg)
            return {}
        if not current_omni_platform.is_cuda() or devices is None or len(devices.split(",")) != 1:
            logger.warning("cuda_mps disabled: need exactly one explicit CUDA GPU, got %r", devices)
            self._disable_cuda_mps(runtime_cfg)
            return {}
        runtime_env = runtime_cfg.get("env") if isinstance(runtime_cfg, Mapping) else getattr(runtime_cfg, "env", None)
        pipe_directory = (
            str(runtime_env["CUDA_MPS_PIPE_DIRECTORY"])
            if isinstance(runtime_env, Mapping) and "CUDA_MPS_PIPE_DIRECTORY" in runtime_env
            else None
        )
        uuid = physical_gpu_uuid(devices.strip())
        server = self._mps_servers.get(uuid)
        if server is not None:
            selected_pipe = server.operator_pipe_directory
        elif uuid in self._mps_unavailable_gpus:
            selected_pipe = self._mps_unavailable_gpus[uuid]
        else:
            try:
                server = self._mps_servers[uuid] = CudaMPSServer(uuid, pipe_directory=pipe_directory)
            except CudaMPSUnavailableError as exc:
                logger.warning("cuda_mps disabled for %s: %s", uuid, exc)
                self._mps_unavailable_gpus[uuid] = resolve_operator_pipe_directory(pipe_directory)
                self._disable_cuda_mps(runtime_cfg)
                return {}
            selected_pipe = server.operator_pipe_directory
        if pipe_directory is not None and (pipe_directory or None) != selected_pipe:
            raise ValueError(f"Conflicting CUDA_MPS_PIPE_DIRECTORY settings for stages sharing GPU {uuid}")
        if server is None:
            self._disable_cuda_mps(runtime_cfg)
            return {}
        return server.env

    def _close_mps_servers(self) -> None:
        for uuid, server in list(self._mps_servers.items()):
            try:
                server.close()
            except Exception:
                logger.exception("Failed to close private MPS server for %s; retaining its control directory", uuid)
            else:
                del self._mps_servers[uuid]

    def cancel_initialization(self) -> None:
        """Stop launching replicas that have not started yet (e.g. after an init timeout)."""
        self._init_cancelled.set()

    def shutdown(self) -> None:
        self.cancel_initialization()
        if self.sharing is not None:
            # The orchestrator must finish async, consumer-first teardown.
            # In particular, never bypass an unconfirmed consumer exit here.
            if not self.sharing.termination_complete:
                logger.error("Sharing teardown incomplete; retaining stage processes")
                return
            self._close_mps_servers()
            return
        for pool in self.stage_pools:
            for client in pool.clients:
                if client is not None and hasattr(client, "shutdown"):
                    try:
                        client.shutdown()
                    except Exception:
                        logger.warning("[StageRuntime] client shutdown failed", exc_info=True)
        if self._stage_init_executor is not None:
            self._stage_init_executor.shutdown(wait=True, cancel_futures=True)
            self._stage_init_executor = None
        self._close_mps_servers()

    def create_membership_controller(self) -> Any | None:
        """Return a distributed membership controller, if this runtime needs one."""
        return None

    def _prepare_stage_plans(self) -> list[LogicalStageInitPlan]:
        """Build logical stage plans and cache prompt expansion metadata."""
        replicas_per_stage, replica_devices_map = compute_replica_layout(
            self._stage_configs, local_replica_counts=self._get_local_replica_counts()
        )
        prepare_engine_environment()
        # DistStageRuntime sets one id before this call and the master echoes
        # it to --headless. A local launch has neither and keeps one UUID for
        # the stages this call creates.
        deployment_scope = getattr(self, "_deployment_id", None) or None
        omni_transfer_config = load_omni_transfer_config_for_model(
            self._model,
            self._config_path,
            deployment_scope=deployment_scope,
        )
        stage_plans = self._build_logical_stage_init_plans(
            omni_transfer_config,
            replicas_per_stage,
            replica_devices_map,
        )
        self._validate_mps_topology(stage_plans)
        self._validate_native_kv_topology(stage_plans)
        return stage_plans

    def _get_local_replica_counts(self) -> Mapping[int, int] | None:
        """Use all configured replicas for local device placement by default."""
        return None

    def _finalize_initialized_stages(
        self,
        stage_plans: Sequence[LogicalStageInitPlan],
        initialized_clients: Mapping[int, Sequence[StagePoolClient | None]],
    ) -> None:
        """Populate runtime fields after replica initialization succeeds."""
        self.stage_pools = self._assemble_stage_pools(stage_plans, initialized_clients)
        self.stage_metadata = [plan.metadata for plan in stage_plans]

    def _before_initialize_stage_replicas(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        """Check all colocated stages before any replica starts."""
        if self._external_stage_addresses is not None:
            return
        for plan in stage_plans:
            if not plan.replicas or plan.metadata.stage_type == "diffusion":
                continue
            parallel_config = getattr(plan.stage_vllm_config, "parallel_config", None)
            dp_size = getattr(parallel_config, "data_parallel_size", 1)
            if dp_size > 1:
                raise ValueError(
                    f"LLM stage {plan.stage_id} has data_parallel_size={dp_size}. "
                    "Colocated LLM stages require data_parallel_size=1. "
                    "For independent replicas, set num_replicas or use axis: stage_replica in the strategy YAML."
                )

    def _cleanup_after_initialize_failure(self) -> None:
        """Hook for runtimes that own extra infrastructure during init."""
        self._close_mps_servers()

    def _resolve_replica_physical_devices(self, stage_id: int, runtime_cfg: Any) -> str | None:
        if runtime_cfg is None:
            runtime_cfg = {}
        devices = runtime_cfg.get("devices") if hasattr(runtime_cfg, "get") else getattr(runtime_cfg, "devices", None)
        physical = resolve_stage_physical_devices(
            stage_id,
            devices,
            visible_baseline=self._init_visible_devices_baseline,
        )
        if self._mps_enabled(runtime_cfg) and (physical is None or not physical.isdigit()):
            logger.warning(
                "cuda_mps disabled for stage %s: need one numeric physical GPU, got %r",
                stage_id,
                physical,
            )
            self._disable_cuda_mps(runtime_cfg)
        return physical

    # ---- Internal methods ----

    def _validate_native_kv_topology(self, plans: list[LogicalStageInitPlan]) -> None:
        """Reject unsupported native AR->DiT graphs before launching any Worker."""
        if not any(plan.metadata.stage_type == "diffusion" for plan in plans):
            return  # Native LLM prefill/decode is outside this path.
        # Only stages with replicas on this server have a config to read here.
        local_plans = [plan for plan in plans if plan.replicas]
        roles = {}
        for plan in local_plans:
            replica = plan.replicas[0]
            if replica.stage_vllm_config is not None:
                config = getattr(replica.stage_vllm_config, "kv_transfer_config", None)
            elif isinstance(replica.stage_cfg, VllmOmniDiffusionStageConfig):
                config = (
                    replica.stage_cfg.connector_config.kv_transfer_config
                    or replica.stage_cfg.diffusion_config.kv_transfer_config
                )
            else:
                args = getattr(replica.stage_cfg, "engine_args", {})
                config = (
                    args.get("kv_transfer_config")
                    if isinstance(args, Mapping)
                    else getattr(args, "kv_transfer_config", None)
                )
            if config is not None:
                roles[plan.stage_id] = config.get("kv_role") if isinstance(config, Mapping) else config.kv_role
        if not roles:
            return
        # The producer needs a known receiver for its KV, but if we are running a subset of the
        # pipeline to run inference through /v1/run, downstream calls may go to any server.
        if len(local_plans) < len(plans):
            raise ValueError(
                "Native AR-to-DiT KV transfer needs every stage in one deployment, "
                "so it cannot run with --stage-id and no master"
            )
        if (
            self._async_chunk
            or len(plans) != 2
            or roles != {0: "kv_producer", 1: "kv_consumer"}
            or plans[0].replicas[0].metadata.stage_type != "llm"
            or plans[1].replicas[0].metadata.stage_type != "diffusion"
            or list(plans[1].replicas[0].metadata.engine_input_source or []) != [0]
        ):
            raise ValueError(
                "Native AR-to-DiT KV transfer currently supports only a two-stage "
                "0 (kv_producer) -> 1 (diffusion kv_consumer, engine_input_source=[0]) "
                "pipeline with async_chunk=False"
            )

    @staticmethod
    def _prepare_replica_stage_config(
        stage_cfg: Any,
        *,
        stage_id: int,
        stage_type: str,
        replica_id: int,
        num_replicas: int,
    ) -> tuple[Any, bool]:
        """Isolate replica config and assign the native DiT KV identity."""
        if isinstance(stage_cfg, BaseVllmOmniStageConfig):
            native_kv = stage_cfg.connector_config.kv_transfer_config
            if native_kv is None and isinstance(stage_cfg, VllmOmniDiffusionStageConfig):
                native_kv = stage_cfg.diffusion_config.kv_transfer_config
        else:
            native_kv = (
                stage_cfg.engine_args.get("kv_transfer_config")
                if isinstance(stage_cfg.engine_args, Mapping)
                else getattr(stage_cfg.engine_args, "kv_transfer_config", None)
            )
        # Keep the logical stage's device pool and native KV identity
        # intact; each replica owns its config throughout startup.
        replica_cfg = copy.deepcopy(stage_cfg) if num_replicas > 1 or native_kv else stage_cfg
        if native_kv and stage_type == "diffusion":
            if isinstance(replica_cfg, VllmOmniDiffusionStageConfig):
                kv_config = (
                    replica_cfg.connector_config.kv_transfer_config or replica_cfg.diffusion_config.kv_transfer_config
                )
                assert kv_config is not None
                kv_config.engine_id = f"{kv_config.engine_id}-s{stage_id}-r{replica_id}"
            else:
                kv_config = replica_cfg.engine_args["kv_transfer_config"]
                kv_config["engine_id"] = f"{kv_config['engine_id']}-s{stage_id}-r{replica_id}"
        return replica_cfg, bool(native_kv)

    @staticmethod
    def _prepare_replica_vllm_config(
        stage_vllm_config: Any,
        replica_cfg: Any,
        replica_metadata: StageMetadata,
        *,
        native_kv: bool,
    ) -> Any:
        """Assign native AR KV identity and the producer bootstrap endpoint."""
        if not native_kv or stage_vllm_config is None:
            return stage_vllm_config
        replica_vllm_config = copy.deepcopy(stage_vllm_config)
        kv_config = replica_vllm_config.kv_transfer_config
        kv_config.engine_id = f"{kv_config.engine_id}-s{replica_metadata.stage_id}-r{replica_metadata.replica_id}"
        if kv_config.kv_connector == "MooncakeConnector" and kv_config.kv_role == "kv_producer":
            extra = kv_config.kv_connector_extra_config
            port = int(extra.get("bootstrap_port", 8998)) + replica_metadata.replica_id
            # Upstream removed KVTransferConfig.kv_ip (f700178f90); fall back
            # to its old default like omni_engine_base/pd_utils already do.
            kv_ip = getattr(kv_config, "kv_ip", None) or "127.0.0.1"
            extra["bootstrap_addr"] = f"http://{kv_ip}:{port}"
            if isinstance(replica_cfg, BaseVllmOmniStageConfig):
                runtime_cfg: Any = replica_cfg.runtime_config
                runtime_cfg.env = {
                    **(runtime_cfg.env or {}),
                    "VLLM_MOONCAKE_BOOTSTRAP_PORT": str(port),
                }
            else:
                runtime_cfg = copy.deepcopy(replica_metadata.runtime_cfg or {})
                runtime_cfg["env"] = {
                    **(runtime_cfg.get("env") or {}),
                    "VLLM_MOONCAKE_BOOTSTRAP_PORT": str(port),
                }
                replica_metadata.runtime_cfg = runtime_cfg
        return replica_vllm_config

    def _build_logical_stage_init_plans(
        self,
        omni_transfer_config: Any,
        replicas_per_stage: Sequence[int],
        replica_devices_map: Mapping[int, Sequence[str | None]],
    ) -> list[LogicalStageInitPlan]:
        """Build startup plans for every logical stage and replica."""
        stage_plans: list[LogicalStageInitPlan] = []
        local_replica_counts = self._get_local_replica_counts()

        for stage_idx, stage_cfg in enumerate(self._stage_configs):
            base_metadata = (
                extract_stage_metadata_from_omni_stage_config(stage_cfg)
                if isinstance(stage_cfg, BaseVllmOmniStageConfig)
                else extract_legacy_stage_metadata(stage_cfg)
            )
            stage_id = int(base_metadata.stage_id)
            if stage_id != stage_idx:
                raise ValueError(
                    "stage_id must match its position in stage_configs: "
                    f"stage_configs[{stage_idx}] has stage_id={stage_id}. "
                    "Stage ids must be contiguous and zero-based because the "
                    "orchestrator indexes stage pools by stage_id."
                )

            stage_connector_spec = get_stage_connector_spec(
                omni_transfer_config=omni_transfer_config,
                stage_id=stage_id,
                async_chunk=self._async_chunk,
                stage_config=stage_cfg,
                # A distributed head can register remote replicas even if it
                # initially launches every stage locally.
                local_stages=() if isinstance(self, DistStageRuntime) else self._stage_configs,
            )
            omni_kv_connector = resolve_omni_kv_config_for_stage(omni_transfer_config, stage_id)
            num_replicas = replicas_per_stage[stage_idx]

            replicas: list[ReplicaInitPlan] = []
            stage_vllm_config = None
            executor_class = None
            engine_args_dict = None
            if base_metadata.stage_type != "diffusion":
                engine_args_dict = (
                    build_engine_args_dict_from_omni_stage_config(
                        stage_cfg,
                        self._model,
                        stage_connector_spec=stage_connector_spec,
                        cli_tokenizer=self._tokenizer,
                    )
                    if isinstance(stage_cfg, BaseVllmOmniStageConfig)
                    else build_engine_args_dict(
                        stage_cfg,
                        self._model,
                        stage_connector_spec=stage_connector_spec,
                        cli_tokenizer=self._tokenizer,
                    )
                )
                inject_omni_kv_connector_config(
                    engine_args_dict,
                    omni_kv_connector,
                    stage_id,
                )
                _inject_inferred_kv_tp_topology(
                    engine_args_dict.get("omni_kv_config"),
                    stage_id,
                    self._stage_configs,
                )
                stage_vllm_config, executor_class = build_vllm_config(
                    stage_cfg,
                    self._model,
                    stage_connector_spec=stage_connector_spec,
                    engine_args_dict=engine_args_dict,
                    api_process_count=self._client_count,
                    api_process_rank=self._api_process_rank,
                    watermark_config=self._watermark_config,
                    local_replica_count=(
                        local_replica_counts.get(stage_idx, num_replicas) if local_replica_counts is not None else None
                    ),
                )

            for replica_id in range(num_replicas):
                launch_mode = self._get_replica_launch_mode(stage_id, replica_id)
                replica_cfg, native_kv = self._prepare_replica_stage_config(
                    stage_cfg,
                    stage_id=stage_id,
                    stage_type=base_metadata.stage_type,
                    replica_id=replica_id,
                    num_replicas=num_replicas,
                )
                if stage_idx in replica_devices_map:
                    devices = replica_devices_map[stage_idx][replica_id]
                    runtime_cfg = getattr(replica_cfg, "runtime_config", getattr(replica_cfg, "runtime", None))
                    if runtime_cfg is not None:
                        runtime_cfg.devices = devices

                replica_metadata = (
                    extract_stage_metadata_from_omni_stage_config(replica_cfg)
                    if isinstance(replica_cfg, BaseVllmOmniStageConfig)
                    else extract_legacy_stage_metadata(replica_cfg)
                )
                replica_metadata.replica_id = replica_id
                replica_vllm_config = self._prepare_replica_vllm_config(
                    stage_vllm_config,
                    replica_cfg,
                    replica_metadata,
                    native_kv=native_kv,
                )
                if launch_mode == "remote" and replica_metadata.stage_type != "diffusion":
                    replica_metadata.runtime_cfg = None
                replicas.append(
                    ReplicaInitPlan(
                        replica_id=replica_id,
                        num_replicas=num_replicas,
                        launch_mode=launch_mode,
                        stage_cfg=replica_cfg,
                        metadata=replica_metadata,
                        stage_connector_spec=stage_connector_spec,
                        omni_kv_connector=omni_kv_connector,
                        stage_vllm_config=replica_vllm_config,
                        executor_class=executor_class,
                        engine_args_dict=copy.deepcopy(engine_args_dict) if engine_args_dict is not None else None,
                    )
                )

            stage_plans.append(
                LogicalStageInitPlan(
                    stage_idx=stage_idx,
                    stage_id=stage_id,
                    replicas=replicas,
                    metadata=base_metadata,
                    stage_vllm_config=stage_vllm_config,
                )
            )

        for plan in stage_plans:
            for replica in plan.replicas:
                codec_id = replica.stage_connector_spec.get("first_frame_codec_stage_id")
                if codec_id is not None:
                    finalize = _resolve_omni_metadata_hook(
                        stage_pipeline_hook(replica.stage_cfg, "first_frame_finalize_func")
                    )
                    assert finalize is not None, "first_frame_codec_stage_id requires first_frame_finalize_func"
                    codec_replicas = stage_plans[codec_id].replicas
                    finalize(replica, codec_replicas[0] if codec_replicas else None)
        return stage_plans

    def _get_launch_mode(self, stage_id: int) -> str:
        """Determine launch mode for a stage. Overridden by DistStageRuntime."""
        return "local"

    def _get_replica_launch_mode(self, stage_id: int, replica_id: int) -> str:
        """Determine launch mode for one replica of a stage.

        The distributed runtime overrides this to keep a head-owned stage's
        cluster total while launching only its local share.
        """
        return self._get_launch_mode(stage_id)

    def _initialize_stage_replicas(
        self,
        stage_plans: Sequence[LogicalStageInitPlan],
        stage_init_timeout: int,
    ) -> dict[int, list[StagePoolClient | None]]:
        """Initialize all stage replicas.

        Stages that share any physical GPU — including overlapping-but-unequal
        sets such as ``{0,1}`` and ``{0}`` — initialize sequentially to avoid
        memory profiling interference and same-process ``flock`` self-contention.
        Stages on disjoint GPUs initialize in parallel.
        """
        initialized_clients_by_stage: dict[int, list[StagePoolClient | None]] = {
            plan.stage_idx: [None] * len(plan.replicas) for plan in stage_plans
        }
        replicas_left = {plan.stage_idx: len(plan.replicas) for plan in stage_plans}
        primary_exc: Exception | None = None
        init_state_lock = threading.Lock()
        self._init_visible_devices_baseline = os.environ.get(current_omni_platform.device_control_env_var)

        if self._parallel_stage_init:
            # Refuse executor backends the phase locks cannot cover, then prove
            # every physical device's summed budget fits BEFORE any stage spawns.
            # Both fail fast here rather than OOM at allocation time.
            self._reject_unguardable_executors(stage_plans)
            self._run_stage_admission(stage_plans)
            self._size_shared_device_kv_from_profiling(stage_plans)

        init_groups = self._build_init_groups(stage_plans)

        def _init_group(group: list[tuple[int, ReplicaInitPlan]]) -> None:
            """Initialize replicas in one scheduling group sequentially."""
            nonlocal primary_exc
            for stage_idx, replica in group:
                if self._init_cancelled.is_set():
                    logger.warning(
                        "[StageRuntime] Initialization cancelled; not launching stage-%s replica-%s",
                        stage_idx,
                        replica.replica_id,
                    )
                    # Fail initialization instead of returning a partial set of
                    # replicas, so the caller's cleanup path runs.
                    with init_state_lock:
                        if primary_exc is None:
                            primary_exc = RuntimeError(
                                f"Stage initialization was cancelled before stage-{stage_idx} "
                                f"replica-{replica.replica_id} was launched"
                            )
                    return
                with init_state_lock:
                    if primary_exc is not None:
                        return
                try:
                    client = self._initialize_replica(
                        replica,
                        stage_init_timeout,
                    )
                except Exception as exc:
                    with init_state_lock:
                        if isinstance(exc, LocalReplicaStartupError):
                            replicas_left[stage_idx] -= 1
                            if replicas_left[stage_idx] > 0:
                                logger.warning("[StageRuntime] %s", exc)
                                continue
                        if primary_exc is None:
                            primary_exc = exc
                    return
                with init_state_lock:
                    initialized_clients_by_stage[stage_idx][replica.replica_id] = client

        inline_keys = [key for key in init_groups if key.startswith("inline:")]
        for key in inline_keys:
            _init_group(init_groups.pop(key))

        if primary_exc is None and init_groups:
            if len(init_groups) == 1:
                _init_group(next(iter(init_groups.values())))
            else:
                future_to_group: dict[concurrent.futures.Future[None], str] = {}
                if self._stage_init_executor is None:
                    self._stage_init_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=len(init_groups),
                        thread_name_prefix="stage-init",
                    )
                for group_key, group in init_groups.items():
                    future_to_group[self._stage_init_executor.submit(_init_group, group)] = group_key

                for future in concurrent.futures.as_completed(future_to_group):
                    try:
                        future.result()
                    except Exception as exc:
                        with init_state_lock:
                            if primary_exc is None:
                                primary_exc = exc

        if primary_exc is None and self._init_cancelled.is_set():
            primary_exc = RuntimeError("Stage initialization was cancelled")
        if primary_exc is not None:
            setattr(primary_exc, "_initialized_clients_by_stage", initialized_clients_by_stage)
            raise primary_exc

        return initialized_clients_by_stage

    def _reject_unguardable_executors(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        """Fail closed for executors the SH/EX phase locks cannot actually guard.

        ``DevicePhaseLock`` is a node-local ``flock`` over files on the engine-core
        driver's host, and the admission ledger is built only from this host's
        devices. A Ray executor may place the workers that load weights, profile,
        allocate KV cache and capture graphs on **other** nodes, which participate
        in neither mechanism. Running there would take the parallel path — the
        parent skips its own device lock when ``parallel_stage_init`` is on —
        while only advertising the protection, so refuse before anything spawns.

        Ray detection uses both the executor's ``uses_ray`` class attribute and
        ``ParallelConfig.use_ray``. Multi-node multiprocessing/external-launcher
        configurations are detected through ``ParallelConfig.nnodes``. Both are
        refused because some workers can live outside the driver's host.

        Remote replicas are skipped: they are launched by the runtime owning their
        node and are already ``ADMISSION_EXEMPT`` in this host's ledger.
        """
        offenders: list[str] = []
        for plan in stage_plans:
            for replica in plan.replicas:
                if replica.launch_mode == "remote":
                    continue
                executor_class = replica.executor_class
                parallel_config = getattr(replica.stage_vllm_config, "parallel_config", None)
                uses_ray = bool(getattr(executor_class, "uses_ray", False)) or bool(
                    getattr(parallel_config, "use_ray", False)
                )
                nnodes = int(getattr(parallel_config, "nnodes", 1) or 1)
                reasons: list[str] = []
                if uses_ray:
                    reasons.append("Ray-backed")
                if nnodes > 1:
                    reasons.append(f"multi-node (nnodes={nnodes})")
                if reasons:
                    executor_name = getattr(executor_class, "__name__", "unknown executor")
                    offenders.append(
                        f"stage{replica.metadata.stage_id}/replica{replica.replica_id} "
                        f"({executor_name}; {', '.join(reasons)})"
                    )
        if offenders:
            raise RuntimeError(
                "parallel_stage_init cannot guard Ray-backed or multi-node executors: the SH/EX "
                "phase locks are node-local file locks and the admission ledger only accounts "
                "for this host's devices, so workers placed on other nodes would initialize unprotected. "
                f"Offending replicas: {', '.join(offenders)}. Disable parallel_stage_init for "
                "this deployment, or use a single-node non-Ray executor backend."
            )

    def _size_shared_device_kv_from_profiling(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        """Turn off vLLM's extensible KV cache for LLM stages that share a device.

        The extensible KV cache is sized after warmup from device-level free
        memory, against the snapshot taken before the weights load. Stages that
        share a device initialize concurrently under parallel stage init, so that
        measurement charges each stage for its peers' weights, KV caches and
        graphs, and finds no memory left. Profiling runs under the exclusive
        device lock and is measured over that window, so these stages size their
        KV cache from it instead. Local diffusion replicas finish initializing
        before the LLM stages start, so they are already in that snapshot.
        """
        from vllm.config.kv_transfer import KVCacheAccess

        local = [
            (plan.stage_id, replica)
            for plan in stage_plans
            for replica in plan.replicas
            if replica.launch_mode != "remote" and replica.metadata.stage_type != "diffusion"
        ]
        devices = {
            id(replica): set(
                parse_physical_device_ids(
                    self._resolve_replica_physical_devices(replica.metadata.stage_id, replica.metadata.runtime_cfg)
                )
                or ()
            )
            for _, replica in local
        }
        replicas_on: dict[int, int] = {}
        for ids in devices.values():
            for device in ids:
                replicas_on[device] = replicas_on.get(device, 0) + 1
        for stage_id, replica in local:
            vllm_config = replica.stage_vllm_config
            cache_config = getattr(vllm_config, "cache_config", None)
            if vllm_config is None or cache_config is None or not cache_config.enable_extensible_kv_cache:
                continue
            shared = sorted(device for device in devices[id(replica)] if replicas_on[device] > 1)
            if not shared:
                continue
            kv_transfer_config = vllm_config.kv_transfer_config
            needs_extensible = (replica.engine_args_dict or {}).get("enable_extensible_kv_cache") or (
                kv_transfer_config is not None and KVCacheAccess.EXPORTS_FD in kv_transfer_config.kv_cache_access()
            )
            if needs_extensible:
                raise ValueError(
                    f"Stage {stage_id} needs the extensible KV cache, which parallel_stage_init cannot size on "
                    f"device(s) {shared} shared with other stages. Disable parallel_stage_init or give the stage "
                    "its own device."
                )
            # Replicas of a stage share one stage_vllm_config when native_kv is False;
            # copy before mutating so dedicated-GPU or remote replicas keep theirs.
            replica_vllm_config = copy.copy(vllm_config)
            replica_cache_config = copy.copy(cache_config)
            replica_cache_config.enable_extensible_kv_cache = False
            replica_vllm_config.cache_config = replica_cache_config
            replica.stage_vllm_config = replica_vllm_config
            logger.info(
                "parallel_stage_init: stage %s shares device(s) %s with other stages; turning off the extensible "
                "KV cache, so its KV cache is sized from profiling",
                stage_id,
                shared,
            )

    def _run_stage_admission(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        """Pre-launch per-device admission for parallel stage init (fail-fast)."""
        from vllm_omni.engine.stage_admission import (
            ADMISSION_EXEMPT,
            AdmissionExempt,
            StageAdmissionError,
            check_admission,
        )

        def _resolve(replica: ReplicaInitPlan) -> list[int] | AdmissionExempt | None:
            if replica.launch_mode == "remote":
                # Remote replicas consume a remote node's memory and the ledger
                # is per-LOCAL-device. Remote LLM plans already carry
                # runtime_cfg=None, but remote diffusion replicas keep their
                # cfg — mark both exempt explicitly. Only this exemption may
                # skip the ledger: a LOCAL replica that resolves to None below
                # fails admission (fail-closed in check_admission).
                return ADMISSION_EXEMPT
            resolved = self._resolve_replica_physical_devices(replica.metadata.stage_id, replica.metadata.runtime_cfg)
            parsed = parse_physical_device_ids(resolved)
            return sorted(parsed) if parsed else None

        def _visible_ordinal(physical_id: int) -> int:
            """Translate a physical device id to this process's visible ordinal.

            The ledger is keyed by *physical* id (resolved against the visibility
            baseline captured before any stage narrowed the env), but
            ``get_device_total_memory`` and ``torch.cuda.get_device_properties``
            interpret their argument as an ordinal in the **current** process's
            visible-device namespace. Passing the physical id straight through
            raises an invalid-ordinal error under a restricted
            ``CUDA_VISIBLE_DEVICES`` and, when visibility is reordered, silently
            reads a different GPU — which yields a wrong capacity, and therefore
            an unsafe admission result, on heterogeneous devices.
            """
            baseline = self._init_visible_devices_baseline
            if not baseline:
                # No device-control env captured: ordinals are physical ids.
                return physical_id
            for ordinal, tok in enumerate(baseline.split(",")):
                tok = tok.strip()
                if not tok:
                    continue
                try:
                    candidate = int(tok)
                except ValueError:
                    # UUID/MIG entries cannot be converted to physical integer
                    # ids, but they still occupy an ordinal in the visible list.
                    continue
                if candidate == physical_id:
                    return ordinal
            raise StageAdmissionError(
                f"Physical device {physical_id} is not in the visibility baseline "
                f"{baseline!r} captured at init, so its capacity cannot be measured "
                "from this process. Refusing to admit against an unknown device."
            )

        def _total_memory(device_id: int) -> int:
            ordinal = _visible_ordinal(device_id)
            try:
                mem = current_omni_platform.get_device_total_memory(ordinal)
                if mem:
                    return int(mem)
            except (NotImplementedError, AttributeError, TypeError):
                pass
            import torch

            return int(torch.cuda.get_device_properties(ordinal).total_memory)

        check_admission(
            stage_plans,
            resolve_physical_devices=_resolve,
            device_total_memory=_total_memory,
        )

    def _build_init_groups(
        self,
        stage_plans: Sequence[LogicalStageInitPlan],
    ) -> dict[str, list[tuple[int, ReplicaInitPlan]]]:
        items = [(plan.stage_idx, replica) for plan in stage_plans for replica in plan.replicas]
        groups: dict[str, list[tuple[int, ReplicaInitPlan]]] = {}
        for key, item in zip(self._init_group_keys([replica for _, replica in items]), items, strict=True):
            groups.setdefault(key, []).append(item)
        return groups

    def _init_group_keys(self, replicas: Sequence[ReplicaInitPlan]) -> list[str]:
        """One init-group key per replica: same key -> sequential, distinct -> parallel.

        Diffusion, remote and parallel-stage-init replicas keep fixed per-replica
        keys. Serial local LLM replicas are grouped by connected components of
        their resolved physical-device overlap, so ``{0,1}`` and ``{0}`` share a
        group and never re-``flock`` a device this process already holds.
        """
        keys = [self._init_group_key_override(replica) for replica in replicas]
        pending = [i for i, key in enumerate(keys) if key is None]
        device_sets: list[frozenset[int] | None] = []
        for i in pending:
            replica = replicas[i]
            physical = self._resolve_replica_physical_devices(replica.metadata.stage_id, replica.metadata.runtime_cfg)
            parsed = parse_physical_device_ids(physical)
            if parsed is None:
                logger.warning(
                    "[stage_init] Stage-%s replica %s physical devices %r are not integer GPU ids; "
                    "all serial LLM replicas will share one init group",
                    replica.metadata.stage_id,
                    replica.replica_id,
                    physical,
                )
            device_sets.append(parsed)
        for i, key in zip(pending, device_overlap_group_keys(device_sets), strict=True):
            keys[i] = key
        return cast(list[str], keys)

    def _init_group_key_override(self, replica: ReplicaInitPlan) -> str | None:
        """Key that bypasses device-overlap grouping, or ``None`` to use it."""
        if replica.launch_mode == "local" and replica.metadata.stage_type == "diffusion":
            # Local diffusion process spawning must stay on the orchestrator
            # thread. Keep all local diffusion replicas in one sequential group.
            return "inline:diffusion"
        if replica.launch_mode == "remote":
            return f"remote:{replica.metadata.stage_id}:{replica.replica_id}"
        if self._parallel_stage_init:
            # Same-device concurrency is coordinated by the engine-core SH/EX
            # device locks + pre-launch admission, so give every replica its own
            # group to let them all initialize in parallel.
            return f"parallel:{replica.metadata.stage_id}:{replica.replica_id}"
        return None

    def _initialize_replica(
        self,
        plan: ReplicaInitPlan,
        stage_init_timeout: int,
    ) -> StagePoolClient:
        if plan.launch_mode == "remote":
            return self._initialize_remote_replica(plan, stage_init_timeout)
        if plan.metadata.stage_type == "diffusion":
            return self._initialize_local_diffusion_replica(plan, stage_init_timeout)
        return self._initialize_local_llm_replica(plan, stage_init_timeout)

    def _initialize_remote_replica(
        self,
        plan: ReplicaInitPlan,
        stage_init_timeout: int,
    ) -> StagePoolClient:
        """Initialize a remote replica. Only distributed runtime implements this."""
        raise NotImplementedError("Remote replicas require DistStageRuntime")

    def _initialize_local_llm_replica(
        self,
        plan: ReplicaInitPlan,
        stage_init_timeout: int,
    ) -> StagePoolClient:
        """Initialize one local LLM replica using vLLM's launch/attach pattern."""
        external_addresses = self._get_external_client_addresses(
            plan.metadata.stage_id,
            plan.replica_id,
        )
        if external_addresses is not None:
            if plan.stage_vllm_config is None or plan.executor_class is None:
                raise RuntimeError(f"LLM stage {plan.metadata.stage_id} is missing its engine configuration")
            return cast(
                StagePoolClient,
                StageEngineCoreClientBase.make_async_mp_client(
                    vllm_config=plan.stage_vllm_config,
                    executor_class=plan.executor_class,
                    log_stats=self._log_stats,
                    metadata=plan.metadata,
                    client_addresses=external_addresses,
                    client_count=self._client_count,
                    client_index=self._client_index,
                ),
            )

        if plan.stage_vllm_config is None or plan.executor_class is None:
            raise RuntimeError(f"LLM stage {plan.metadata.stage_id} is missing its engine configuration")
        stage_plan = LogicalStageInitPlan(
            stage_idx=plan.metadata.stage_id,
            stage_id=plan.metadata.stage_id,
            replicas=[plan],
        )
        with self.launch_stage_engines(
            stage_plans=[stage_plan],
            stage_init_timeout=stage_init_timeout,
        ) as launch:
            resources = launch.resources[0]
            return cast(
                StagePoolClient,
                StageEngineCoreClientBase.make_async_mp_client(
                    vllm_config=plan.stage_vllm_config,
                    executor_class=plan.executor_class,
                    log_stats=self._log_stats,
                    metadata=plan.metadata,
                    client_addresses=self._client_addresses_from_zmq(resources.addresses),
                    engine_manager=resources.manager,
                    coordinator=resources.coordinator,
                ),
            )

    def _get_coordinator_address(self) -> str | None:
        """Return coordinator router address. Overridden by DistStageRuntime."""
        return None

    def _get_external_client_addresses(self, stage_id: int, replica_id: int) -> dict[str, Any] | None:
        if self._external_stage_addresses is None:
            return None
        stage_addresses = self._external_stage_addresses.get(stage_id)
        if stage_addresses is None:
            stage_addresses = self._external_stage_addresses.get(str(stage_id))
        if stage_addresses is None:
            raise ValueError(f"Missing external addresses for stage {stage_id}")
        replica_addresses = stage_addresses.get(replica_id)
        if replica_addresses is None:
            replica_addresses = stage_addresses.get(str(replica_id))
        if replica_addresses is None:
            raise ValueError(f"Missing external addresses for stage {stage_id} replica {replica_id}")
        return dict(replica_addresses)

    def _get_omni_master_server(self) -> OmniMasterServer | None:
        """Return the master server for local distributed launches, if any."""
        return None

    def _initialize_local_diffusion_replica(
        self,
        plan: ReplicaInitPlan,
        stage_init_timeout: int,
    ) -> StagePoolClient:
        """Initialize one local diffusion replica end-to-end."""
        client = None
        resources = None
        try:
            physical_devices = self._resolve_replica_physical_devices(plan.metadata.stage_id, plan.metadata.runtime_cfg)
            with stage_runtime_env(plan.metadata.stage_id, plan.metadata.runtime_cfg):
                omni_conn_cfg, omni_from, omni_to = plan.omni_kv_connector
                if omni_conn_cfg:
                    if omni_from is None or omni_to is None:
                        raise RuntimeError("Omni KV connector requires source and destination stages")
                    inject_omni_kv_config(plan.stage_cfg, omni_conn_cfg, omni_from, omni_to)
                inject_kv_stage_info(plan.stage_cfg, plan.metadata.stage_id, self._stage_configs)
                if isinstance(plan.stage_cfg, BaseVllmOmniStageConfig):
                    inline_diffusion = plan.stage_cfg.stage_pipeline_config.inline_diffusion
                    custom_pipeline_args = getattr(
                        getattr(plan.stage_cfg, "diffusion_config", None),
                        "custom_pipeline_args",
                        None,
                    )
                else:
                    engine_args = getattr(plan.stage_cfg, "engine_args", {})
                    inline_diffusion = (
                        engine_args.get("inline_diffusion", False)
                        if hasattr(engine_args, "get")
                        else getattr(engine_args, "inline_diffusion", False)
                    )
                    custom_pipeline_args = (
                        engine_args.get("custom_pipeline_args")
                        if hasattr(engine_args, "get")
                        else getattr(engine_args, "custom_pipeline_args", None)
                    )
                client, resources = launch_diffusion_stage_replica(
                    model=self._model,
                    stage_config=plan.stage_cfg,
                    metadata=plan.metadata,
                    stage_init_timeout=stage_init_timeout,
                    use_inline=plan.num_replicas == 1
                    and bool(self._num_stages == 1 or inline_diffusion or custom_pipeline_args),
                    replica_id=plan.replica_id,
                    omni_master_server=self._get_omni_master_server(),
                    omni_coordinator_address=self._get_coordinator_address(),
                    stage_visible_devices=physical_devices,
                    spawn_device_lock=self._spawn_device_lock,
                )

            logger.info(
                "[StageRuntime] Stage %s replica %s initialized (diffusion)",
                plan.metadata.stage_id,
                plan.replica_id,
            )
            return cast(StagePoolClient, client)
        except Exception:
            if client is not None:
                try:
                    client.shutdown()
                except Exception as cleanup_error:
                    logger.warning(
                        "[StageRuntime] Failed to cleanup stage %s after init failure: %s",
                        plan.metadata.stage_id,
                        cleanup_error,
                    )
            else:
                self._cleanup_launched_resources(
                    stage_id=plan.metadata.stage_id,
                    resources=resources,
                )
            raise
        finally:
            if resources is not None and resources.lock_fds:
                release_device_locks(resources.lock_fds)

    def _assemble_stage_pools(
        self,
        stage_plans: Sequence[LogicalStageInitPlan],
        initialized_clients_by_stage: Mapping[int, Sequence[StagePoolClient | None]],
    ) -> list[StagePool]:
        """Assemble logical stage pools."""
        stage_pools: list[StagePool] = []

        for plan in stage_plans:
            replica_clients = initialized_clients_by_stage[plan.stage_idx]
            # A stage without replicas has no clients and fails only if no replica came up
            if replica_clients and all(client is None for client in replica_clients):
                raise RuntimeError(f"Stage {plan.stage_idx} initialization completed with a missing client")

            stage_vllm_config = None
            output_processor = None
            # Initialize watermarkers based on the output type as needed
            watermarkers = StagePool.initialize_watermarkers(plan.metadata.final_output_type, self._watermark_config)
            if plan.metadata.stage_type != "diffusion":
                stage_vllm_config = plan.stage_vllm_config
                if stage_vllm_config is None:
                    raise RuntimeError(f"Stage {plan.stage_id} is missing vllm_config")
                output_processor = build_llm_stage_output_processor(
                    plan,
                    stage_vllm_config,
                    log_stats=self._log_stats,
                )

            stage_pools.append(
                StagePool(
                    plan.stage_idx,
                    replica_clients,
                    output_processor=output_processor,
                    stage_vllm_config=stage_vllm_config,
                    watermarkers=watermarkers,
                    # Attached API frontends can resolve a moving ref again. Use the
                    # dependency confirmed by the process that spawned the workers.
                    first_frame_codec_stage_id=(
                        self._launched_first_frame_codecs.get(str(plan.stage_id))
                        if self._launched_first_frame_codecs is not None
                        else (
                            plan.replicas[0].stage_connector_spec.get("first_frame_codec_stage_id")
                            if plan.replicas
                            else None
                        )
                    ),
                    strict_watermarking=self._watermark_config is not None and self._watermark_config.strict,
                )
            )

        return stage_pools


# ===========================================================================
# DistStageRuntime
# ===========================================================================


@dataclass
class _MPStartup:
    """Follower reports live only for the duration of a leader's startup."""

    followers: dict[int, tuple[bytes, tuple[str, ...]]] = field(default_factory=dict)
    admitted: bool = False
    permitted: set[int] = field(default_factory=set)


class DistStageRuntime(StageRuntime):
    """Stage runtime for distributed (single_stage_mode) deployment.

    Extends StageRuntime with:
    - OmniCoordinatorRuntime (independent process)
    - OmniMasterServer for replica registration
    - Remote replica support
    - Dynamic membership via MembershipController
    """

    def __init__(
        self,
        stage_configs: list[Any],
        model: str,
        config_path: str | None,
        *,
        stage_init_timeout: int,
        async_chunk: bool,
        single_stage_id_filter: int | None,
        omni_master_address: str,
        omni_master_port: int,
        tokenizer: str | None = None,
        log_stats: bool = False,
        watermark_config: WatermarkConfig | None = None,
        omni_dp_size_local: int = 1,
        omni_heartbeat_timeout: float = 30.0,
        omni_lb_policy: str = "random",
        request_queue: janus.Queue[EngineQueueMessage] | None = None,
        parallel_stage_init: bool = False,
    ) -> None:
        super().__init__(
            stage_configs=stage_configs,
            model=model,
            config_path=config_path,
            stage_init_timeout=stage_init_timeout,
            async_chunk=async_chunk,
            tokenizer=tokenizer,
            parallel_stage_init=parallel_stage_init,
            log_stats=log_stats,
            watermark_config=watermark_config,
        )
        self._single_stage_id_filter = single_stage_id_filter
        self._omni_master_address = omni_master_address
        self._omni_master_port = omni_master_port
        self._omni_heartbeat_timeout = omni_heartbeat_timeout
        self._omni_lb_policy = omni_lb_policy
        self._request_queue = request_queue

        self._omni_master_server: OmniMasterServer | None = None
        self._coordinator_runtime: Any | None = None
        self._omni_dp_size_local = omni_dp_size_local
        self._stage_remote_factory_contexts: dict[int, StageRemoteFactoryContext] = {}
        self._init_condition = threading.Condition()
        self._initializing_gpus: set[str] = set()
        self._unconfirmed_gpus: set[str] = set()
        self._mp_groups: dict[MPGroup, _MPStartup] = {}

    def _record_unconfirmed_init(self, devices: tuple[str, ...]) -> None:
        with self._init_condition:
            self._unconfirmed_gpus.update(devices)

    def cancel_initialization(self) -> None:
        with self._init_condition:
            super().cancel_initialization()
            self._init_condition.notify_all()

    def _join_mp_group(self, join: MPJoin, identity: bytes) -> str:
        """Record each rank once and grant only the original follower permission to spawn."""
        with self._init_condition:
            if self._init_cancelled.is_set() or not 0 < join.rank < join.group.nodes or not join.devices:
                return "rejected"
            startup = self._mp_groups.get(join.group)
            if join.joined and (startup is None or join.rank not in startup.followers):
                return "rejected"
            if startup is None:
                return "waiting"
            report = (identity, join.devices)
            if join.rank not in startup.followers:
                startup.followers[join.rank] = report
                self._init_condition.notify_all()
            elif startup.followers[join.rank] != report:
                return "rejected"
            if not startup.admitted:
                return "joined"
            startup.permitted.add(join.rank)
            self._init_condition.notify_all()
            return "admitted"

    @staticmethod
    def _overlap(devices: tuple[str, ...], occupied: set[str]) -> set[str]:
        """Ray's unknown placement conflicts with any nonempty CUDA reservation."""
        if ALL_CUDA_GPUS in devices:
            return occupied
        if devices and ALL_CUDA_GPUS in occupied:
            return {ALL_CUDA_GPUS}
        return occupied.intersection(devices)

    @contextmanager
    def _reserve_init_gpus(self, devices: tuple[str, ...], group: MPGroup | None = None) -> Iterator[tuple[str, ...]]:
        """Collect follower reports and reserve the entire replica within one deadline."""
        deadline = time.monotonic() + self._stage_init_timeout
        startup = _MPStartup()
        if group is not None:
            with self._init_condition:
                if group in self._mp_groups:
                    raise RuntimeError(f"Duplicate MP leader for {group}")
                self._mp_groups[group] = startup
                self._init_condition.notify_all()
        ready = False
        try:
            with self._init_condition:
                if group is not None:
                    if not self._init_condition.wait_for(
                        lambda: self._init_cancelled.is_set() or len(startup.followers) == group.nodes - 1,
                        timeout=max(0, deadline - time.monotonic()),
                    ):
                        raise TimeoutError(f"Timed out waiting for MP followers for {group}")
                    devices += tuple(gpu for _, gpus in startup.followers.values() for gpu in gpus)
                if not self._init_condition.wait_for(
                    lambda: self._init_cancelled.is_set() or not self._overlap(devices, self._initializing_gpus),
                    timeout=max(0, deadline - time.monotonic()),
                ):
                    raise TimeoutError(f"Timed out waiting for EngineCore initialization on {devices}")
                if self._init_cancelled.is_set():
                    raise RuntimeError("Stage initialization was cancelled while waiting for GPUs")
                if blocked := self._overlap(devices, self._unconfirmed_gpus):
                    raise RuntimeError(
                        f"Remote EngineCore initialization unconfirmed on {sorted(blocked)}. "
                        "Stop the affected workers and restart the Stage CLI head before reusing these GPUs."
                    )
                self._initializing_gpus.update(devices)
                startup.admitted = True
                if group is not None:
                    self._init_condition.notify_all()
                    if not self._init_condition.wait_for(
                        lambda: self._init_cancelled.is_set() or len(startup.permitted) == group.nodes - 1,
                        timeout=max(0, deadline - time.monotonic()),
                    ):
                        raise TimeoutError(f"Timed out waiting for MP followers to collect admission for {group}")
                    if self._init_cancelled.is_set():
                        raise RuntimeError("Stage initialization was cancelled during MP admission")
            yield devices
            ready = True
        finally:
            with self._init_condition:
                if group is not None:
                    del self._mp_groups[group]
                if not ready and startup.permitted:
                    self._unconfirmed_gpus.update(devices)
                if startup.admitted:
                    self._initializing_gpus.difference_update(devices)
                self._init_condition.notify_all()

    def _initialize_local_llm_replica(self, plan: ReplicaInitPlan, stage_init_timeout: int) -> StagePoolClient:
        if plan.stage_vllm_config is None:
            raise RuntimeError(f"LLM stage {plan.metadata.stage_id} is missing its engine configuration")
        cfg = plan.metadata.runtime_cfg
        devices = self._resolve_replica_physical_devices(plan.metadata.stage_id, cfg)
        if devices is None:
            env = cfg.get("env") if isinstance(cfg, Mapping) else getattr(cfg, "env", None)
            key = current_omni_platform.device_control_env_var
            devices = str(env[key]) if isinstance(env, Mapping) and key in env else self._init_visible_devices_baseline
        pc = plan.stage_vllm_config.parallel_config
        with self._reserve_init_gpus(init_gpu_uuids(devices, pc), mp_init_group(plan.metadata.stage_id, pc)):
            return super()._initialize_local_llm_replica(plan, stage_init_timeout)

    def create_membership_controller(self) -> Any | None:
        if self._coordinator_runtime is None:
            return None

        from vllm_omni.engine.membership_controller import MembershipController

        return MembershipController(
            stage_pools=self.stage_pools,
            coordinator_pub_address=self._coordinator_runtime.pub_address,
            load_balancer_factory=_build_load_balancer_factory(self._omni_lb_policy),
            remote_replica_factory=self._build_remote_replica,
        )

    def _get_local_replica_counts(self) -> Mapping[int, int] | None:
        if self._single_stage_id_filter is None:
            return None
        return {
            idx: self._omni_dp_size_local
            if int(getattr(stage_cfg, "stage_id", idx)) == self._single_stage_id_filter
            else 0
            for idx, stage_cfg in enumerate(self._stage_configs)
        }

    def _prepare_stage_plans(self) -> list[LogicalStageInitPlan]:
        self._validate_single_stage_mode_replica_constraints()
        if not getattr(self, "_deployment_id", None):
            self._deployment_id = _uuid.uuid4().hex
        stage_plans = super()._prepare_stage_plans()
        if all(replica.launch_mode == "remote" for plan in stage_plans for replica in plan.replicas):
            logger.info("All stage replicas are remote; running only the frontend (API server + orchestrator)")
        return stage_plans

    def _validate_single_stage_mode_replica_constraints(self) -> None:
        """Keep the configured total, with the CLI local count as its minimum.

        ``stages[].num_replicas`` is the cluster-wide total. The head may launch
        only a subset of that stage (the rest register from headless runtimes), so
        the total must survive into the master pre-allocation. As before, a local
        count above the configured default expands the total. The local count is
        applied per replica by :meth:`_get_replica_launch_mode`.
        """
        target_stage_id = self._single_stage_id_filter
        if target_stage_id is None or is_frontend_only(target_stage_id):
            return

        local_replicas = int(self._omni_dp_size_local)
        if local_replicas < 1:
            raise ValueError(f"--omni-dp-size-local must be >= 1, got {local_replicas}")

        for idx, stage_cfg in enumerate(self._stage_configs):
            stage_id = int(getattr(stage_cfg, "stage_id", idx))
            if stage_id != target_stage_id:
                continue
            runtime_cfg = getattr(stage_cfg, "runtime_config", getattr(stage_cfg, "runtime", None))
            if runtime_cfg is None:
                raise ValueError(f"stage {target_stage_id} has no runtime config for --omni-dp-size-local")
            total_replicas = int(
                runtime_cfg.get("num_replicas", 1)
                if hasattr(runtime_cfg, "get")
                else getattr(runtime_cfg, "num_replicas", 1)
            )
            if total_replicas < 1:
                raise ValueError(
                    f"stage {target_stage_id} must declare at least one replica, got num_replicas={total_replicas}"
                )
            if local_replicas > total_replicas:
                total_replicas = local_replicas
                if hasattr(runtime_cfg, "get"):
                    runtime_cfg["num_replicas"] = total_replicas
                else:
                    runtime_cfg.num_replicas = total_replicas
            logger.info(
                "[DistStageRuntime] stage %s replicas: total=%s local=%s remote=%s",
                target_stage_id,
                total_replicas,
                local_replicas,
                total_replicas - local_replicas,
            )
            return

        raise ValueError(
            f"--stage-id={target_stage_id} is not present in the resolved stage configs; "
            "cannot apply --omni-dp-size-local"
        )

    def _before_initialize_stage_replicas(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        self._start_omni_master_server(stage_plans)
        self._stage_remote_factory_contexts = self._capture_stage_factory_contexts(stage_plans)

    def _cleanup_after_initialize_failure(self) -> None:
        super()._cleanup_after_initialize_failure()
        self._cleanup_distributed_infra()

    def shutdown(self) -> None:
        super().shutdown()
        self._cleanup_distributed_infra()

    def _cleanup_distributed_infra(self) -> None:
        if self._omni_master_server is not None:
            try:
                self._omni_master_server.stop()
            except Exception:
                logger.warning("[DistStageRuntime] master server stop failed", exc_info=True)
            self._omni_master_server = None
        if self._coordinator_runtime is not None:
            try:
                self._coordinator_runtime.close()
            except Exception:
                logger.warning("[DistStageRuntime] coordinator close failed", exc_info=True)
            self._coordinator_runtime = None

    # ---- Distributed overrides ----

    def _get_launch_mode(self, stage_id: int) -> str:
        stage_id_filter = self._single_stage_id_filter
        if is_frontend_only(stage_id_filter) or (stage_id_filter is not None and stage_id != stage_id_filter):
            return "remote"
        return "local"

    def _get_replica_launch_mode(self, stage_id: int, replica_id: int) -> str:
        """Target stage: first ``--omni-dp-size-local`` replicas are local."""
        if self._get_launch_mode(stage_id) == "remote":
            return "remote"
        if self._single_stage_id_filter is None:
            return "local"
        return "local" if replica_id < self._omni_dp_size_local else "remote"

    def _get_coordinator_address(self) -> str | None:
        if self._coordinator_runtime is not None:
            return self._coordinator_runtime.router_address
        return None

    def _get_omni_master_server(self) -> OmniMasterServer | None:
        return self._omni_master_server

    def _initialize_remote_replica(
        self,
        plan: ReplicaInitPlan,
        stage_init_timeout: int,
    ) -> StagePoolClient:
        """Wait for a configured remote replica and create its head-side client."""
        if self._omni_master_server is None:
            raise RuntimeError("OmniMasterServer is not running; cannot initialize remote replica")
        registered_stage_cfg = self._omni_master_server.get_stage_config(
            plan.metadata.stage_id,
            timeout_s=stage_init_timeout,
            replica_id=plan.replica_id,
        )
        if registered_stage_cfg is None:
            raise ValueError(f"Remote stage {plan.metadata.stage_id} registered without stage config")

        # Registration is transport-only: the head-side typed plan remains
        # authoritative for metadata and topology.
        metadata = extract_stage_metadata_from_omni_stage_config(plan.stage_cfg)
        metadata.replica_id = plan.replica_id
        ctx = StageRemoteFactoryContext(
            stage_id=plan.metadata.stage_id,
            stage_type=plan.metadata.stage_type,
            stage_cfg=plan.stage_cfg,
            base_metadata=metadata,
            vllm_config=plan.stage_vllm_config,
            executor_class=plan.executor_class,
        )
        return self._create_remote_replica_client(ctx, plan.replica_id)

    # ---- Distributed infrastructure ----

    def _start_omni_master_server(self, stage_plans: Sequence[LogicalStageInitPlan]) -> None:
        """Start OmniMasterServer and OmniCoordinatorRuntime."""
        if not self._omni_master_address or not self._omni_master_port:
            raise ValueError(
                "AsyncOmniEngine single_stage_mode requires both omni_master_address and omni_master_port to be set."
            )

        from vllm_omni.distributed.omni_coordinator import OmniCoordinatorRuntime

        all_stage_ids: list[int] = []
        stage_replica_counts: dict[int, int] = {}
        head_local_replicas: dict[int, list[int]] = {}
        seen_stage_ids: set[int] = set()
        for plan in stage_plans:
            stage_id = plan.stage_id
            if stage_id in seen_stage_ids:
                raise ValueError(f"Duplicate stage_id {stage_id!r} detected")
            seen_stage_ids.add(stage_id)
            all_stage_ids.append(stage_id)
            stage_replica_counts[stage_id] = len(plan.replicas)
            local_rids = [rep.replica_id for rep in plan.replicas if rep.launch_mode == "local"]
            if local_rids:
                head_local_replicas[stage_id] = local_rids

        self._coordinator_runtime = OmniCoordinatorRuntime(
            host=self._omni_master_address,
            heartbeat_timeout=self._omni_heartbeat_timeout,
        )

        if not getattr(self, "_deployment_id", None):
            self._deployment_id = _uuid.uuid4().hex
        self._omni_master_server = OmniMasterServer(
            master_address=self._omni_master_address,
            master_port=self._omni_master_port,
            stage_ids=all_stage_ids,
            stage_replica_counts=stage_replica_counts,
            coordinator_router_address=self._coordinator_runtime.router_address,
            on_register=self._dispatch_master_register,
            on_mp_join=self._join_mp_group,
            head_local_replicas=head_local_replicas,
            deployment_id=self._deployment_id,
        )
        self._omni_master_server.start()
        logger.info("[DistStageRuntime] OmniMasterServer started for stages %s", all_stage_ids)

    def _capture_stage_factory_contexts(
        self, stage_plans: Sequence[LogicalStageInitPlan]
    ) -> dict[int, StageRemoteFactoryContext]:
        contexts: dict[int, StageRemoteFactoryContext] = {}
        for plan in stage_plans:
            if not plan.replicas:
                continue
            template = plan.replicas[0]
            stage_id = int(plan.stage_id)
            contexts[stage_id] = StageRemoteFactoryContext(
                stage_id=stage_id,
                stage_type=template.metadata.stage_type or "llm",
                stage_cfg=template.stage_cfg,
                base_metadata=template.metadata,
                vllm_config=template.stage_vllm_config,
                executor_class=template.executor_class,
            )
        return contexts

    def _dispatch_master_register(self, stage_id: int, replica_id: int, alloc: Any) -> None:
        """Callback from OmniMasterServer when a headless replica registers."""
        if self._request_queue is None:
            logger.warning("[DistStageRuntime] on_register fired but no request_queue wired")
            return
        try:
            self._request_queue.sync_q.put_nowait(
                RegisterRemoteReplicaMessage(stage_id=stage_id, replica_id=replica_id)
            )
        except Exception:
            logger.exception("[DistStageRuntime] Failed to enqueue register message")

    def _build_remote_replica(self, stage_id: int, replica_id: int) -> StagePoolClient:
        ctx = self._stage_remote_factory_contexts.get(stage_id)
        if ctx is None:
            raise ValueError(f"No factory context for stage {stage_id}")
        return self._create_remote_replica_client(ctx, replica_id)

    def _create_remote_replica_client(
        self,
        ctx: StageRemoteFactoryContext,
        replica_id: int,
    ) -> StagePoolClient:
        """Create the head-side client for a remote replica.

        Used by both initial remote slots and dynamic headless registrations.
        """
        master = self._omni_master_server
        if master is None:
            raise RuntimeError("OmniMasterServer is not running; cannot create remote replica")
        stage_id = ctx.stage_id
        metadata = copy.deepcopy(ctx.base_metadata)
        metadata.replica_id = replica_id

        if ctx.stage_type == "diffusion":
            from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient

            resources = None
            try:
                logger.info(
                    "[DistStageRuntime] Remote diffusion handshake started stage=%d replica=%d",
                    stage_id,
                    replica_id,
                )
                with connect_remote_diffusion_proc(
                    omni_master_server=master,
                    stage_id=stage_id,
                    replica_id=replica_id,
                ) as remote_resources:
                    resources = remote_resources
                if resources is None:
                    raise RuntimeError(f"Remote diffusion stage {stage_id} returned no resources")
                if resources.addresses is None:
                    raise RuntimeError(f"Remote diffusion stage {stage_id} returned no addresses")
            except Exception:
                self._cleanup_launched_resources(
                    stage_id=stage_id,
                    resources=resources,
                )
                raise

            client = StageDiffusionClient.from_addresses(
                metadata,
                request_address=resources.addresses.inputs[0],
                response_address=resources.addresses.outputs[0],
            )
            logger.info(
                "[DistStageRuntime] Remote diffusion replica attached stage=%d replica=%d",
                stage_id,
                replica_id,
            )
            return cast(StagePoolClient, client)

        if ctx.vllm_config is None:
            raise RuntimeError(f"Remote LLM stage {stage_id} is missing vllm_config")
        if ctx.executor_class is None:
            raise RuntimeError(f"Remote LLM stage {stage_id} is missing executor_class")
        vllm_config = copy.deepcopy(ctx.vllm_config)
        vllm_config.parallel_config.data_parallel_size_local = 0
        alloc = master.get_allocation(stage_id, replica_id)
        resources = None
        try:
            logger.info("[DistStageRuntime] Remote LLM handshake started stage=%d replica=%d", stage_id, replica_id)
            hello_deadline = time.monotonic() + self._stage_init_timeout
            with (
                self._reserve_init_gpus(alloc.init_gpu_uuids, alloc.mp_group) as reserved,
                connect_remote_engine_cores(
                    vllm_config=vllm_config,
                    omni_master_server=master,
                    stage_id=stage_id,
                    replica_id=replica_id,
                    hello_deadline=hello_deadline,
                    on_unconfirmed_init=lambda: self._record_unconfirmed_init(reserved),
                    stage_init_timeout=self._stage_init_timeout,
                ) as remote_resources,
            ):
                resources = remote_resources
            if resources is None:
                raise RuntimeError(f"Remote LLM stage {stage_id} returned no resources")
            if resources.addresses is None:
                raise RuntimeError(f"Remote LLM stage {stage_id} returned no addresses")
            client_addresses = self._client_addresses_from_zmq(resources.addresses)
            replica_host = master.get_replica_host(stage_id, replica_id)
            if replica_host:
                client_addresses["replica_host"] = replica_host
            client = StageEngineCoreClientBase.make_async_mp_client(
                vllm_config=vllm_config,
                executor_class=ctx.executor_class,
                log_stats=self._log_stats,
                metadata=metadata,
                client_addresses=client_addresses,
                engine_manager=resources.manager,
                coordinator=resources.coordinator,
            )
            logger.info("[DistStageRuntime] Remote LLM replica attached stage=%d replica=%d", stage_id, replica_id)
            return client
        except Exception:
            if resources is None:
                master.release_route_port_reservations(stage_id, replica_id)
            self._cleanup_launched_resources(
                stage_id=stage_id,
                resources=resources,
            )
            raise


# ===========================================================================
# Factory
# ===========================================================================


def create_stage_runtime(
    stage_configs: list[Any],
    model: str,
    config_path: str | None,
    *,
    single_stage_mode: bool,
    stage_init_timeout: int,
    async_chunk: bool,
    tokenizer: str | None = None,
    parallel_stage_init: bool = False,
    # Distributed-only params:
    single_stage_id_filter: int | None = None,
    omni_master_address: str | None = None,
    omni_master_port: int | None = None,
    omni_dp_size_local: int = 1,
    omni_heartbeat_timeout: float = 30.0,
    omni_lb_policy: str = "random",
    request_queue: janus.Queue[EngineQueueMessage] | None = None,
    log_stats: bool = False,
    client_config: OmniClientConfig | None = None,
    watermark_config: WatermarkConfig | None = None,
) -> StageRuntime:
    """Factory: select StageRuntime or DistStageRuntime."""
    if single_stage_mode:
        if not omni_master_address or not omni_master_port:
            raise ValueError("Distributed mode requires omni_master_address and omni_master_port")
        return DistStageRuntime(
            stage_configs=stage_configs,
            model=model,
            config_path=config_path,
            stage_init_timeout=stage_init_timeout,
            async_chunk=async_chunk,
            tokenizer=tokenizer,
            parallel_stage_init=parallel_stage_init,
            log_stats=log_stats,
            watermark_config=watermark_config,
            single_stage_id_filter=single_stage_id_filter,
            omni_master_address=omni_master_address,
            omni_master_port=omni_master_port,
            omni_dp_size_local=omni_dp_size_local,
            omni_heartbeat_timeout=omni_heartbeat_timeout,
            omni_lb_policy=omni_lb_policy,
            request_queue=request_queue,
        )
    return StageRuntime(
        stage_configs=stage_configs,
        model=model,
        config_path=config_path,
        stage_init_timeout=stage_init_timeout,
        async_chunk=async_chunk,
        tokenizer=tokenizer,
        parallel_stage_init=parallel_stage_init,
        log_stats=log_stats,
        client_config=client_config,
        watermark_config=watermark_config,
    )
